// tests/cuda/dense_attn_tc_check.cu - the tensor-core split decode (STRATA_DENSE_TC_ATTN) against the scalar
// attn_partial_multi_kernel on random caches, every KV format, GQA groups of 6 and 12, 1..8 columns.
// Build + run (needs a GPU):
//   nvcc -O2 -std=c++17 -arch=sm_89 -Iinclude tests/cuda/dense_attn_tc_check.cu -o /tmp/dense_attn_tc_check
//   /tmp/dense_attn_tc_check [bench | prefill]
// prefill: the tensor-core chunk (prompt) attention attn_chunk_tc_kernel (G 6 and 12) against attn_chunk_kernel.
#include "../../src/kernels/cuda/dense_kernels.cu"

#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

static long window_bits_off = 0;

struct Case { int n_head, n_kv, n_ctx0, n, kf, vf, max_ctx = 4096; };

static double run_case(const Case& cs, bool bench) {
    const int max_ctx = cs.max_ctx;
    const int D = 256, H = cs.n_head, HK = cs.n_kv;
    std::mt19937 rng(1234 + cs.n_ctx0 * 7 + cs.n);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int fill = cs.n_ctx0 + cs.n - 1;
    std::vector<float> hk((size_t) fill * HK * D), hv(hk.size()), hq((size_t) cs.n * H * D);
    for (auto& x : hk) x = nd(rng);
    for (auto& x : hv) x = nd(rng);
    for (auto& x : hq) x = 2.0f * nd(rng);
    const size_t kcb = (size_t) HK * max_ctx * (size_t) cell_bytes(cs.kf, D);
    const size_t vcb = (size_t) HK * max_ctx * (size_t) cell_bytes(cs.vf, D);
    void *kc, *vc;
    float *dk, *dv, *dq, *scr, *o0, *o1;
    CK(cudaMalloc(&kc, kcb)); CK(cudaMalloc(&vc, vcb));
    CK(cudaMemset(kc, 0xff, kcb)); CK(cudaMemset(vc, 0xff, vcb));   // NaN garbage past the filled cells
    CK(cudaMalloc(&dk, hk.size() * 4)); CK(cudaMalloc(&dv, hv.size() * 4)); CK(cudaMalloc(&dq, hq.size() * 4));
    const size_t scb = (size_t) cs.n * dense_attn_scratch_bytes(H, D, max_ctx);
    CK(cudaMalloc(&scr, scb));
    CK(cudaMalloc(&o0, hq.size() * 4)); CK(cudaMalloc(&o1, hq.size() * 4));
    CK(cudaMemcpy(dk, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    // rows are [T][n_kv][D]
    for (int t0 = 0; t0 < fill; t0 += 32768)                 // grid y <= 65535 rows per launch
        dense_kv_append_rows_fmt(kc, vc, cs.kf, cs.vf, dk + (size_t) t0 * HK * D, dv + (size_t) t0 * HK * D,
                                 std::min(32768, fill - t0), t0, HK, D, max_ctx, nullptr);
    const float scale = 1.0f / 16.0f;
    g_dense_tc_attn = 0;
    dense_attn_decode_multi_fmt(dq, kc, vc, cs.kf, cs.vf, o0, scr, H, HK, D, cs.n_ctx0, cs.n, max_ctx, scale, nullptr);
    g_dense_tc_attn = 1;
    dense_attn_decode_multi_fmt(dq, kc, vc, cs.kf, cs.vf, o1, scr, H, HK, D, cs.n_ctx0, cs.n, max_ctx, scale, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> r0(hq.size()), r1(hq.size());
    CK(cudaMemcpy(r0.data(), o0, r0.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r1.data(), o1, r1.size() * 4, cudaMemcpyDeviceToHost));
    double num = 0, den = 0, mx = 0;
    bool nan = false;
    for (size_t i = 0; i < r0.size(); ++i) {
        if (!std::isfinite(r1[i]) || !std::isfinite(r0[i])) nan = true;
        num += (double) (r1[i] - r0[i]) * (r1[i] - r0[i]);
        den += (double) r0[i] * r0[i];
        mx = std::max(mx, (double) std::fabs(r1[i] - r0[i]));
    }
    const double rel = nan ? 1e9 : std::sqrt(num / std::max(den, 1e-30));
    std::printf("H %2d HK %d n_ctx0 %6d n %d kv %d%d : rel_l2 %.2e max_abs %.2e%s", H, HK, cs.n_ctx0, cs.n, cs.kf,
                cs.vf, rel, mx, nan ? " NaN!" : "");
    if (cs.n > 1 && !bench) {                              // window column c == the same step alone, bit for bit?
        long off = 0;
        for (int c = 0; c < cs.n; ++c) {
            dense_attn_decode_multi_fmt(dq + (size_t) c * H * D, kc, vc, cs.kf, cs.vf, o0, scr, H, HK, D, cs.n_ctx0 + c, 1,
                                        max_ctx, scale, nullptr);
            std::vector<float> one((size_t) H * D);
            CK(cudaMemcpy(one.data(), o0, one.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < one.size(); ++i)
                off += std::memcmp(&one[i], &r1[(size_t) c * H * D + i], 4) != 0;
        }
        std::printf("  window-vs-alone bits off %ld", off);
        if (off) window_bits_off += off;
    }
    if (bench) {
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        float t[2];
        for (int m = 0; m < 2; ++m) {
            g_dense_tc_attn = m;
            for (int w = 0; w < 3; ++w)
                dense_attn_decode_multi_fmt(dq, kc, vc, cs.kf, cs.vf, o1, scr, H, HK, D, cs.n_ctx0, cs.n, max_ctx, scale, nullptr);
            cudaEventRecord(a);
            for (int w = 0; w < 20; ++w)
                dense_attn_decode_multi_fmt(dq, kc, vc, cs.kf, cs.vf, o1, scr, H, HK, D, cs.n_ctx0, cs.n, max_ctx, scale, nullptr);
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            cudaEventElapsedTime(&t[m], a, b);
            t[m] /= 20;
        }
        std::printf("  | scalar %.3f ms  tc %.3f ms  (x%.1f)", t[0], t[1], t[0] / t[1]);
    }
    std::printf("\n");
    cudaFree(kc); cudaFree(vc); cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(scr); cudaFree(o0); cudaFree(o1);
    return rel;
}

static double worst_flash = 0;
// Prompt attention: T query tokens at positions pos0.. over a cache holding cells [0, pos0 + T).
static double run_prefill(int H, int HK, int pos0, int T, int kf, int vf, bool timeit) {
    const int D = 256, max_ctx = pos0 + T + 64, fill = pos0 + T;
    std::mt19937 rng(77 + pos0 + T);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hk((size_t) fill * HK * D), hv(hk.size()), hq((size_t) T * H * D);
    for (auto& x : hk) x = nd(rng);
    for (auto& x : hv) x = nd(rng);
    for (auto& x : hq) x = 2.0f * nd(rng);
    void *kc, *vc;
    float *dk, *dv, *dq, *o0, *o1;
    CK(cudaMalloc(&kc, (size_t) HK * max_ctx * cell_bytes(kf, D))); CK(cudaMalloc(&vc, (size_t) HK * max_ctx * cell_bytes(vf, D)));
    CK(cudaMalloc(&dk, hk.size() * 4)); CK(cudaMalloc(&dv, hv.size() * 4)); CK(cudaMalloc(&dq, hq.size() * 4));
    CK(cudaMalloc(&o0, hq.size() * 4)); CK(cudaMalloc(&o1, hq.size() * 4));
    CK(cudaMemcpy(dk, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    for (int t0 = 0; t0 < fill; t0 += 32768)
        dense_kv_append_rows_fmt(kc, vc, kf, vf, dk + (size_t) t0 * HK * D, dv + (size_t) t0 * HK * D,
                                 std::min(32768, fill - t0), t0, HK, D, max_ctx, nullptr);
    const float scale = 1.0f / 16.0f;
    const uint8_t *K = (const uint8_t*) kc, *V = (const uint8_t*) vc;
    auto scalar = [&] {
#define SC(A, B) attn_chunk_kernel<A, B><<<dim3(H, T), kWarps * 32>>>(dq, K, V, o0, H, HK, D, pos0, max_ctx, scale)
        switch (kf * 3 + vf) { case 0: SC(kF16, kF16); break; case 1: SC(kF16, kQ8); break; case 2: SC(kF16, kQ4); break;
            case 3: SC(kQ8, kF16); break; case 4: SC(kQ8, kQ8); break; case 5: SC(kQ8, kQ4); break;
            case 6: SC(kQ4, kF16); break; case 7: SC(kQ4, kQ8); break; default: SC(kQ4, kQ4); }
#undef SC
    };
    auto tc = [&] {
#define TC(A, B) (H / HK == 12 ? launch_attn_chunk_tc<A, B, 12>(dq, K, V, o1, T, H, HK, pos0, max_ctx, scale, nullptr) \
                               : launch_attn_chunk_tc<A, B, 6>(dq, K, V, o1, T, H, HK, pos0, max_ctx, scale, nullptr))
        switch (kf * 3 + vf) { case 0: TC(kF16, kF16); break; case 1: TC(kF16, kQ8); break; case 2: TC(kF16, kQ4); break;
            case 3: TC(kQ8, kF16); break; case 4: TC(kQ8, kQ8); break; case 5: TC(kQ8, kQ4); break;
            case 6: TC(kQ4, kF16); break; case 7: TC(kQ4, kQ8); break; default: TC(kQ4, kQ4); }
#undef TC
    };
    scalar(); tc();
    CK(cudaDeviceSynchronize());
    std::vector<float> r0(hq.size()), r1(hq.size());
    CK(cudaMemcpy(r0.data(), o0, r0.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r1.data(), o1, r1.size() * 4, cudaMemcpyDeviceToHost));
    double num = 0, den = 0;
    bool nan = false;
    for (size_t i = 0; i < r0.size(); ++i) {
        if (!std::isfinite(r1[i])) nan = true;
        num += (double) (r1[i] - r0[i]) * (r1[i] - r0[i]);
        den += (double) r0[i] * r0[i];
    }
    const double rel = nan ? 1e9 : std::sqrt(num / std::max(den, 1e-30));
    std::printf("prefill H %2d HK %d pos0 %6d T %4d kv %d%d : rel_l2 %.2e%s", H, HK, pos0, T, kf, vf, rel, nan ? " NaN!" : "");
    // the flash decode kernel with the T tokens as columns (token t sees cells [0, pos0 + t]): the prompt path
    float* o2;
    CK(cudaMalloc(&o2, hq.size() * 4));
    auto flash = [&] {                                     // the prompt path: one split, direct output
#define FL(A, B) launch_attn_decode_tc_mt<A, B>(dq, K, V, nullptr, 0, 1, H, HK, pos0 + 1, T, max_ctx, scale, nullptr, o2)
        switch (kf * 3 + vf) { case 0: FL(kF16, kF16); break; case 1: FL(kF16, kQ8); break; case 2: FL(kF16, kQ4); break;
            case 3: FL(kQ8, kF16); break; case 4: FL(kQ8, kQ8); break; case 5: FL(kQ8, kQ4); break;
            case 6: FL(kQ4, kF16); break; case 7: FL(kQ4, kQ8); break; default: FL(kQ4, kQ4); }
#undef FL
    };
    float* o3;
    CK(cudaMalloc(&o3, hq.size() * 4));
    auto fa = [&] {
#define FA(A, B) launch_attn_prompt_fa<A, B>(dq, K, V, o3, T, H, HK, pos0, max_ctx, scale, nullptr)
        switch (kf * 3 + vf) { case 0: FA(kF16, kF16); break; case 1: FA(kF16, kQ8); break; case 2: FA(kF16, kQ4); break;
            case 3: FA(kQ8, kF16); break; case 4: FA(kQ8, kQ8); break; case 5: FA(kQ8, kQ4); break;
            case 6: FA(kQ4, kF16); break; case 7: FA(kQ4, kQ8); break; default: FA(kQ4, kQ4); }
#undef FA
    };
    fa();
    CK(cudaDeviceSynchronize());
    {
        std::vector<float> r3(hq.size());
        CK(cudaMemcpy(r3.data(), o3, r3.size() * 4, cudaMemcpyDeviceToHost));
        double nm = 0;
        bool bad = false;
        for (size_t i = 0; i < r0.size(); ++i) {
            if (!std::isfinite(r3[i])) bad = true;
            nm += (double) (r3[i] - r0[i]) * (r3[i] - r0[i]);
        }
        const double rel3 = bad ? 1e9 : std::sqrt(nm / std::max(den, 1e-30));
        std::printf(" fa rel_l2 %.2e", rel3);
        worst_flash = std::max(worst_flash, rel3);
    }
    flash();
    CK(cudaDeviceSynchronize());
    {
        std::vector<float> r2(hq.size());
        CK(cudaMemcpy(r2.data(), o2, r2.size() * 4, cudaMemcpyDeviceToHost));
        double nm = 0;
        for (size_t i = 0; i < r0.size(); ++i) nm += (double) (r2[i] - r0[i]) * (r2[i] - r0[i]);
        const double rel2 = std::sqrt(nm / std::max(den, 1e-30));
        std::printf(" flash rel_l2 %.2e", rel2);
        worst_flash = std::max(worst_flash, rel2);
    }
    if (timeit) {
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        float t[4];
        for (int m = 0; m < 4; ++m) {
            cudaEventRecord(a);
            for (int w = 0; w < 3; ++w) m == 3 ? fa() : m == 2 ? flash() : m ? tc() : scalar();
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            cudaEventElapsedTime(&t[m], a, b);
            t[m] /= 3;
        }
        std::printf("  | scalar %.2f ms  tc %.2f ms  flash %.2f ms  fa %.2f ms", t[0], t[1], t[2], t[3]);
    }
    std::printf("\n");
    cudaFree(o2); cudaFree(o3);
    cudaFree(kc); cudaFree(vc); cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(o0); cudaFree(o1);
    return rel;
}

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "bench";
    if (const char* e = std::getenv("DTC_SPL")) g_dtc_spl = std::atoi(e);   // 0 = auto (default: kChunk)
    if (argc > 1 && std::string(argv[1]) == "prefill") {
        double worst = 0;
        for (int f = 0; f < 9; ++f)
            for (int g : {2, 4}) {
                worst = std::max(worst, run_prefill(24, g, 0, 37, f / 3, f % 3, false));
                worst = std::max(worst, run_prefill(24, g, 1000, 300, f / 3, f % 3, false));
            }
        for (int pos0 : {0, 32768, 100000})
            for (int T : {512, 2048}) worst = std::max(worst, run_prefill(24, 2, pos0, T, 1, 2, true));
        worst = std::max(worst, run_prefill(24, 4, 32768, 2048, 1, 2, true));
        for (int pos0 : {0, 32768, 100000}) worst = std::max(worst, run_prefill(24, 4, pos0, 512, 1, 2, true));
        std::printf("flash worst rel_l2 %.2e\n", worst_flash);
        worst = std::max(worst, worst_flash);
        std::printf("worst rel_l2 %.2e -> %s\n", worst, worst < 5e-3 ? "PASS" : "FAIL");
        return worst < 5e-3 ? 0 : 1;
    }
    std::vector<Case> cases;
    if (bench) {
        for (int ctx : {1024, 4096, 8192, 32768, 115000})
            for (int n : {1, 4}) cases.push_back({24, 4, ctx, n, 1, 2, 131072});
        cases.push_back({24, 2, 115000, 4, 2, 2, 131072});
        cases.push_back({24, 2, 115000, 4, 0, 0, 131072});
    } else {
        for (int f = 0; f < 9; ++f)
            for (int ctx : {1, 37, 300, 2049})
                for (int n : {1, 2, 3, 4, 8}) cases.push_back({24, 2, ctx, n, f / 3, f % 3});
        for (int ctx : {5, 700})
            for (int n : {1, 4, 8}) cases.push_back({24, 4, ctx, n, 1, 2});
        for (int f = 0; f < 9; ++f)                       // long splits (many tiles per block, online rescale)
            for (int n : {1, 3, 8}) cases.push_back({24, 2, 40000 + 13 * n, n, f / 3, f % 3, 65536});
    }
    double worst = 0;
    for (const auto& c : cases) worst = std::max(worst, run_case(c, bench));
    std::printf("window columns differing from the same step alone: %ld values%s\n", window_bits_off,
                g_dtc_spl == 0 ? " (split auto: expected)" : "");
    std::printf("worst rel_l2 %.2e -> %s\n", worst, worst < 5e-3 ? "PASS" : "FAIL");
    return worst < 5e-3 && (g_dtc_spl == 0 || window_bits_off == 0) ? 0 : 1;
}
