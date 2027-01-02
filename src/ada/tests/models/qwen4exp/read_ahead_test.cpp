// tests/models/qwen4exp/read_ahead_test.cpp - the weights half a layer's read-ahead takes into L2 (read_ahead.hpp): the matrices
// read there, in their order and at their full size in the form decode reads, cut where the room ends (host only).
// From Basalt's read_ahead_list_test.cpp (MIT, robatum).
#include "models/qwen4exp/decode/verify/read_ahead.hpp"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using xolotl::core::WeightTable;
using xolotl::core::verify_detail::read_ahead_half;
using xolotl::kernels::L2Ranges;
using Ranges = std::vector<std::pair<uintptr_t, uint64_t>>;

namespace {

int failures = 0;
constexpr int64_t N = 2048, LAYER = 3;
constexpr uint64_t HC = 8192 * 256, ALL = ~0ull;

const void* at(uintptr_t a) { return reinterpret_cast<const void*>(a); }
void put(WeightTable& wt, const char* name, int64_t ne0, int64_t ne1, uintptr_t a) {
    wt.add_fp8("blk." + std::to_string(LAYER) + "." + name, ne0, ne1, at(a), at(a + 1));
}
void put_native(WeightTable& wt, const char* name, int64_t ne1, uintptr_t a, int type) {
    put(wt, name, N, ne1, a + 0x800);   // the table's own bytes, which decode does not read
    wt.set_native("blk." + std::to_string(LAYER) + "." + name, at(a), type, nullptr);
}
WeightTable layer(bool qsa, int type) {
    WeightTable wt;
    put(wt, "hc_attn_down.weight", 8192, 256, 0x10000); put(wt, "hc_attn_up.weight", 256, 8192, 0x20000);
    put(wt, "hc_attn_inject.weight", 8192, 4, 0x30000);
    if (qsa) {
        put_native(wt, "attn_q.weight", 4096, 0x40000, type); put_native(wt, "attn_k.weight", 1024, 0x50000, type);
        put_native(wt, "attn_v.weight", 1024, 0x60000, type); put_native(wt, "attn_output.weight", 2048, 0x90000, type);
        put(wt, "indexer.q_proj.weight", N, 2048, 0x70000); put(wt, "indexer.k_proj.weight", N, 128, 0x80000);   // (no native rows)
    } else {
        put_native(wt, "attn_qkv.weight", 8192, 0x40000, type); put_native(wt, "attn_gate.weight", 4096, 0x50000, type);
        put_native(wt, "ssm_out.weight", 2048, 0x60000, type);
    }
    put(wt, "hc_ffn_down.weight", 8192, 256, 0xa0000); put(wt, "hc_ffn_up.weight", 256, 8192, 0xb0000);
    put(wt, "hc_ffn_inject.weight", 8192, 4, 0xc0000);
    put(wt, "ffn_gate_inp.weight", N, 256, 0xd0000); put(wt, "ffn_gate_inp_shexp.weight", N, 1, 0xe0000);
    return wt;
}
// the same layer with what only the halves name: the read's norms, the recurrence's vectors and the shared expert
WeightTable whole_layer(bool qsa) {
    WeightTable wt = layer(qsa, 1001);
    put(wt, "hc_attn_norm.weight", N, 1, 0x110000); put(wt, "hc_ffn_norm.weight", N, 1, 0x120000);
    if (!qsa) {
        put(wt, "ssm_conv1d.weight", 4, 1024, 0x130000); put(wt, "ssm_alpha.weight", 64, 1, 0x140000);
        put(wt, "ssm_beta.weight", 64, 1, 0x150000); put(wt, "ssm_norm.weight", 64, 1, 0x160000);
    }
    put_native(wt, "ffn_gate_shexp.weight", 512, 0x170000, 1001); put_native(wt, "ffn_up_shexp.weight", 512, 0x180000, 1001);
    put(wt, "ffn_down_shexp.weight", 512, N, 0x190000);
    return wt;
}
void expect(const char* what, const L2Ranges& r, const Ranges& want) {
    bool ok = r.count == (int) want.size();
    for (int i = 0; ok && i < r.count; ++i) ok = r.p[i] == at(want[(size_t) i].first) && r.n[i] == want[(size_t) i].second;
    if (!ok)
        for (int i = 0; i < r.count; ++i) std::printf("  range %d: %p, %llu bytes\n", i, r.p[i], (unsigned long long) r.n[i]);
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

}  // namespace

int main() {
    const Ranges gdn = {{0x10000, HC}, {0x110000, 2048}, {0x30000, 32768}, {0x20000, HC}, {0x40000, 8192 * 2052},
                        {0x130000, 4096}, {0x140000, 64}, {0x150000, 64}, {0x50000, 4096 * 2052}, {0x160000, 64},
                        {0x60000, 2048 * 2052}};
    const Ranges qsa = {{0x10000, HC}, {0x110000, 2048}, {0x30000, 32768}, {0x20000, HC}, {0x40000, 4096 * 2052},
                        {0x50000, 1024 * 2052}, {0x60000, 1024 * 2052}, {0x70000, 2048 * N}, {0x80000, 128 * N},
                        {0x90000, 2048 * 2052}};
    const Ranges ffn_half = {{0xa0000, HC}, {0x120000, 2048}, {0xc0000, 32768}, {0xb0000, HC}, {0xd0000, 524288},
                             {0x170000, 512 * 2052}, {0x180000, 512 * 2052}, {0x190000, 512 * 2048}};
    expect("GDN mixer", read_ahead_half(whole_layer(false), LAYER, false, false, ALL), gdn);
    expect("QSA mixer", read_ahead_half(whole_layer(true), LAYER, true, false, ALL), qsa);
    expect("FFN", read_ahead_half(whole_layer(true), LAYER, true, true, ALL), ffn_half);
    uint64_t mixer = 0;
    for (const auto& [p, n] : gdn) mixer += n;
    expect("FFN, in the room its mixer leaves", read_ahead_half(whole_layer(false), LAYER, false, true, mixer + HC + 1001),
           {{0xa0000, HC}, {0x120000, 1000}});
    expect("FFN, no room left by its mixer", read_ahead_half(whole_layer(false), LAYER, false, true, mixer), {});
    expect("the room ends inside a half's second matrix", read_ahead_half(whole_layer(false), LAYER, false, false, HC + 1001),
           {{0x10000, HC}, {0x110000, 1000}});
    return failures == 0 ? 0 : 1;
}
