// Grouped output parity: attn_out's wo_a stage as one launch against one native single-column MMVQ launch per
// (token, group) (bitwise, with an output hash) and against a double-precision CPU reference on dequantised weights.
// Also the token's independence of the call's width. Prints a microbench line.
#include "xolotl/artifact/dequant.hpp"
#include "xolotl/kernels/ablation.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/models/deepseek41/attn.hpp"
#include "attn_out_grouped.hpp"
#include "test_util.hpp"

#include <cuda_fp16.h>

using namespace xolotl::models::deepseek41;
using dstest::Dev;
namespace K = xolotl::kernels;

namespace {

constexpr int kRows = kAttnGroups * kAttnOutRank;

const char* type_name(int type) { return type == 46 ? "mxfp8" : type == 14 ? "q6_k" : type == 13 ? "q5_k" : "q8_0"; }

double e4m3_val(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 0x7;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (b & 0x80) ? -v : v;
}

double ue8m0_val(uint8_t u) { return u == 255 ? 0.0 : std::ldexp(1.0, (int) u - 127); }

void put_half(uint8_t* p, float v) {
    const __half h = __float2half(v);
    std::memcpy(p, &h, 2);
}

uint64_t fnv(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    for (float f : v) { uint32_t u; std::memcpy(&u, &f, 4); h = (h ^ u) * 1099511628211ull; }
    return h;
}

cudaStream_t g_stream;

int run(int type, int T, bool bench, dstest::Verdict& v) {
    const size_t bsz = type == 46 ? 132 : type == 14 ? 210 : type == 13 ? 176 : 34;
    const int elems = type == 46 ? 128 : type == 8 ? 32 : 256, kBlocks = kAttnGroupIn / elems;
    std::vector<uint8_t> w((size_t) kRows * kBlocks * bsz);
    std::mt19937 g(1234 + type);
    for (auto& b : w) b = (uint8_t) g();
    for (size_t i = 0; i < (size_t) kRows * kBlocks; ++i) {
        uint8_t* b = &w[i * bsz];
        if (type == 46) {
            for (int s = 0; s < 4; ++s) b[s] = (uint8_t) (116 + g() % 8);
            for (int k = 0; k < 128; ++k)
                if ((b[4 + k] & 0x7F) == 0x7F) b[4 + k] = 0x38;
        } else if (type == 14) put_half(b + 208, 0.003f + 0.001f * (float) (g() % 7));
        else if (type == 13) { put_half(b, 0.004f); put_half(b + 2, 0.002f); }
        else put_half(b, 0.0002f + 0.0001f * (float) (g() % 7));
    }
    const std::vector<float> attn = dstest::randn((size_t) T * kAttnHeads * kAttnHeadDim, 77 + T);
    Dev<uint8_t> dw(w.size());
    dw.up(w);
    Dev<float> da(attn);
    const size_t xq_bytes = attn_out_scratch_bytes(T);
    Dev<uint8_t> xq(xq_bytes);
    Dev<float> oa_new((size_t) T * kAttnGroups * kAttnOutRank), oa_ref((size_t) T * kAttnGroups * kAttnOutRank);
    K::native_quantize_q8_1(da.p, xq.p, kAttnHeads * kAttnHeadDim, T, g_stream);
    if (!wo_a_grouped(type, dw.p, xq.p, oa_new.p, T, g_stream)) { std::printf("FAIL: type unsupported\n"); return 1; }
    const size_t col_q8 = K::native_q8_1_bytes(kAttnGroupIn, 1);
    const size_t group_w = K::native_mmvq_weight_bytes(type, kAttnGroupIn, kAttnOutRank);
    for (int t = 0; t < T; ++t)
        for (int gi = 0; gi < kAttnGroups; ++gi)
            K::native_mmvq(type, (const char*) dw.p + (size_t) gi * group_w, (const char*) xq.p + (size_t) (t * kAttnGroups + gi) * col_q8,
                           oa_ref.p + (size_t) t * kAttnGroups * kAttnOutRank + (size_t) gi * kAttnOutRank, kAttnGroupIn, kAttnOutRank, 1, g_stream);
    dstest::check(cudaStreamSynchronize(g_stream), "sync");
    const auto got = oa_new.down(), ref = oa_ref.down();
    const bool same = std::memcmp(got.data(), ref.data(), got.size() * 4) == 0;
    std::printf("type %d T=%d: bitwise vs native mmvq %s, hash %016llx\n", type, T, same ? "yes" : "NO", (unsigned long long) fnv(got));
    v.expect(same, "grouped wo_a equals native mmvq bitwise");
    // CPU reference on a row subset, unquantised activations
    double se = 0, sr = 0;
    std::vector<float> wrow(256);
    for (int t = 0; t < T; ++t)
        for (int gi = 0; gi < kAttnGroups; ++gi)
            for (int r = 0; r < kAttnOutRank; r += 61) {
                double acc = 0;
                for (int kb = 0; kb < kBlocks; ++kb) {
                    const uint8_t* b = &w[((size_t) (gi * kAttnOutRank + r) * kBlocks + kb) * bsz];
                    if (type == 46) {
                        for (int e = 0; e < 128; ++e) wrow[e] = (float) (e4m3_val(b[4 + e]) * ue8m0_val(b[e / 32]));
                    } else if (type == 14) xolotl::dequantize_q6_K(b, wrow.data());
                    else if (type == 13) xolotl::dequantize_q5_K(b, wrow.data());
                    else xolotl::dequantize_q8_0(b, wrow.data());
                    for (int e = 0; e < elems; ++e) acc += (double) wrow[e] * attn[(size_t) (t * kAttnGroups + gi) * kAttnGroupIn + kb * elems + e];
                }
                const double o = got[(size_t) t * kAttnGroups * kAttnOutRank + (size_t) gi * kAttnOutRank + r];
                se += (o - acc) * (o - acc);
                sr += acc * acc;
            }
    const double rel = std::sqrt(se / sr);
    std::printf("  CPU reference rel RMS %.4f (q8_1 activation)\n", rel);
    v.expect(rel < 0.03, "CPU reference");
    if (bench && T > 1) {
        const double us_t = dstest::bench_stream_us([&](void* s) { wo_a_grouped(type, dw.p, xq.p, oa_new.p, T, s); });
        char name[64];
        std::snprintf(name, sizeof name, "wo_a grouped %s T=%d", type_name(type), T);
        dstest::bench_line(name, us_t, (double) w.size());
    }
    if (bench && T == 1) {
        const double us_new = dstest::bench_stream_us([&](void* s) { wo_a_grouped(type, dw.p, xq.p, oa_new.p, T, s); });
        const double us_old = dstest::bench_stream_us([&](void* s) {
            for (int gi = 0; gi < kAttnGroups; ++gi)
                K::native_mmvq(type, (const char*) dw.p + (size_t) gi * group_w, (const char*) xq.p + (size_t) gi * col_q8,
                               oa_ref.p + (size_t) gi * kAttnOutRank, kAttnGroupIn, kAttnOutRank, 1, s);
        });
        const double bytes = (double) w.size();
        char name[64];
        std::snprintf(name, sizeof name, "wo_a grouped %s T=1", type_name(type));
        dstest::bench_line(name, us_new, bytes);
        std::snprintf(name, sizeof name, "wo_a 8x native %s T=1", type_name(type));
        dstest::bench_line(name, us_old, bytes);
    }
    return 0;
}

// The 1214 release's FP8 rounding before wo_a against the CPU reference (bitwise), over scales, zeros and tiny values.
void run_round(dstest::Verdict& v) {
    std::vector<float> x = dstest::randn((size_t) 3 * kAttnHeads * kAttnHeadDim, 5);
    for (size_t i = 0; i < x.size(); ++i) x[i] *= std::ldexp(1.0f, (int) (i / 32 % 61) - 40);
    std::fill(x.begin(), x.begin() + 40, 0.0f);
    std::vector<float> want = x;
    dstest::ref_round(want.data(), want.size(), dstest::Round::Fp8Pow2);
    Dev<float> d(x);
    round_attn_fp8(d.p, (int64_t) x.size(), g_stream);
    dstest::check(cudaStreamSynchronize(g_stream), "sync");
    const auto got = d.down();
    size_t bad = 0;
    for (size_t i = 0; i < got.size(); ++i) bad += got[i] != want[i];
    std::printf("FP8 rounding of the attention output: %zu of %zu values differ\n", bad, got.size());
    v.expect(bad == 0, "round_attn_fp8 equals the reference");
}

// y - s Q (Q^T y) against doubles.
void run_ablation(dstest::Verdict& v) {
    const int n = kAttnEmbd, k = 2, rows = 5;
    const auto y = dstest::randn((size_t) rows * n, 9), q = dstest::randn((size_t) n * k, 10, 1.0f / std::sqrt((float) n));
    Dev<float> dy(y), dq(q);
    K::abl_project(dy.p, nullptr, rows, n, dq.p, k, 1.6f, g_stream);
    dstest::check(cudaStreamSynchronize(g_stream), "sync");
    const auto got = dy.down();
    double worst = 0;
    for (int r = 0; r < rows; ++r) {
        double c[k] = {};
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < k; ++j) c[j] += (double) q[(size_t) i * k + j] * y[(size_t) r * n + i];
        for (int i = 0; i < n; ++i) {
            double want = y[(size_t) r * n + i];
            for (int j = 0; j < k; ++j) want -= 1.6f * c[j] * q[(size_t) i * k + j];
            worst = std::max(worst, std::fabs(got[(size_t) r * n + i] - want));
        }
    }
    std::printf("ablation: largest difference %.2e\n", worst);
    v.expect(worst < 2e-6, "abl_project equals the reference");
}

}  // namespace

int main() {
    dstest::check(cudaStreamCreate(&g_stream), "stream");
    dstest::Verdict v;
    for (int type : {14, 13, 8, 46})
        for (int T : {1, 2, 3, 4, 6, 8}) run(type, T, true, v);
    run(46, 16, true, v);
    run_round(v);
    run_ablation(v);
    std::printf(v.failures ? "FAILED\n" : "PASS\n");
    return v.failures ? 1 : 0;
}
