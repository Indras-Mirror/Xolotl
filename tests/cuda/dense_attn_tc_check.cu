// tests/cuda/dense_attn_tc_check.cu - the tensor-core split decode (STRATA_DENSE_TC_ATTN) against the scalar
// attn_partial_multi_kernel on random caches, every KV format, GQA groups of 6 and 12, 1..8 columns.
// Build + run (needs a GPU):
//   nvcc -O2 -std=c++17 -arch=sm_89 -Iinclude tests/cuda/dense_attn_tc_check.cu -o /tmp/dense_attn_tc_check
//   /tmp/dense_attn_tc_check [bench]
#include "../../src/kernels/cuda/dense_kernels.cu"

#include <random>
#include <vector>

using namespace strata::kernels;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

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

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "bench";
    std::vector<Case> cases;
    if (bench) {
        for (int ctx : {1024, 4096, 8192, 32768, 115000})
            for (int n : {1, 4}) cases.push_back({24, 2, ctx, n, 1, 2, 131072});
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
    std::printf("worst rel_l2 %.2e -> %s\n", worst, worst < 5e-3 ? "PASS" : "FAIL");
    return worst < 5e-3 ? 0 : 1;
}
