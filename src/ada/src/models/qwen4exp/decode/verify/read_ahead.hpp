#pragma once

#include "xolotl/core/weights.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/models/qwen4exp/decode/layout.hpp"
#include "xolotl/models/qwen4exp/kernels/hc_fused.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <initializer_list>

namespace xolotl::core::verify_detail {

// Hands `add` the bytes decode reads of each named matrix: a hyper-connection's int8 copy (codes and scales are one
// range), a projection's native blocks or int8 rows, or the table's own bytes (of an FP8 copy the codes, without its one
// scale a row).
template <class Add>
inline void each_weight(const LayerView& v, std::initializer_list<const char*> names, Add&& add) {
    for (const char* nm : names) {
        const WeightRef* w = v.get(nm);
        xolotl::kernels::Hc8View hv;
        if (w == nullptr) continue;
        if (xolotl::kernels::hc8_view(w->data, hv)) add(hv.q, hv.bytes);
        else if (w->native_data != nullptr)
            add(w->native_data, xolotl::kernels::native_mmvq_weight_bytes(w->native_type, (int) w->ne0, (int) w->ne1));
        else add(w->data, w->bytes);
    }
}

// The matrices one half of layer `l` reads whatever is routed, in its order, as far as `room` bytes hold them: the mixer
// behind its hyper-connection read, or (`ffn`) the router and the shared expert behind theirs, in the room the mixer's
// leave, which are still to be read then.  Vectors of a few KiB stay out.
inline xolotl::kernels::L2Ranges read_ahead_half(const WeightTable& wt, int64_t l, bool qsa, bool ffn, uint64_t room) {
    const LayerView v(wt, l);
    xolotl::kernels::L2Ranges r;
    auto add = [&](const void* p, uint64_t b) {
        b = std::min(b, room) & ~3ull;
        if (p == nullptr || b == 0 || r.count == xolotl::kernels::L2Ranges::kMost) return;
        r.p[r.count] = p; r.n[r.count++] = b;
        room -= b;
    };
    if (ffn) {
        const xolotl::kernels::L2Ranges mixer = read_ahead_half(wt, l, qsa, false, room);
        for (int i = 0; i < mixer.count; ++i) room -= mixer.n[i];
        each_weight(v, {"hc_ffn_down.weight", "hc_ffn_norm.weight", "hc_ffn_inject.weight", "hc_ffn_up.weight",
                        "ffn_gate_inp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}, add);
        return r;
    }
    each_weight(v, {"hc_attn_down.weight", "hc_attn_norm.weight", "hc_attn_inject.weight", "hc_attn_up.weight"}, add);
    if (qsa) each_weight(v, {"attn_q.weight", "attn_k.weight", "attn_v.weight", "indexer.q_proj.weight",
                             "indexer.k_proj.weight", "attn_output.weight"}, add);
    else each_weight(v, {"attn_qkv.weight", "ssm_conv1d.weight", "ssm_alpha.weight", "ssm_beta.weight", "attn_gate.weight",
                         "ssm_norm.weight", "ssm_out.weight"}, add);
    return r;
}

}  // namespace xolotl::core::verify_detail
