// src/core/dflash2_q4_check.cpp - the DFlash2 drafter's Q4 GEMM (df2_q4_tile + df2_gemm bits 4) against a CPU reference on random weights:
// the same Q4_0 blocks dequantized, times the same planar int8 activations (df2_quant_rows) dequantized.  Exits 1 on a mismatch.
//   cmake --build <dir> --target dflash2_q4_check && <dir>/dflash2_q4_check
#include "strata/kernels/dflash2.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static uint16_t f2h(float f) { __half h = __float2half(f); uint16_t u; std::memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { __half h; std::memcpy(&h, &u, 2); return __half2float(h); }

// ggml's reference Q4_0: d = max / -8 (max = the value of largest magnitude), q = min(15, (int) (x / d + 8.5))
static void quant_q4_0(const float* x, int n, uint8_t* out) {
    for (int b = 0; b < n / 32; ++b) {
        const float* v = x + b * 32;
        float amax = 0.0f, mx = 0.0f;
        for (int i = 0; i < 32; ++i) if (std::fabs(v[i]) > amax) { amax = std::fabs(v[i]); mx = v[i]; }
        const float d = mx / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* o = out + b * 18;
        const uint16_t dh = f2h(d);
        o[0] = (uint8_t) (dh & 255); o[1] = (uint8_t) (dh >> 8);
        for (int j = 0; j < 16; ++j) {
            const int q0 = std::min(15, (int) (v[j] * id + 8.5f)), q1 = std::min(15, (int) (v[j + 16] * id + 8.5f));
            o[2 + j] = (uint8_t) (q0 | (q1 << 4));
        }
    }
}
static float deq_q4_0(const uint8_t* blocks, int i) {
    const uint8_t* o = blocks + (i / 32) * 18;
    const int k = i % 32;
    const int q = k < 16 ? (o[2 + k] & 15) : (o[2 + k - 16] >> 4);
    return (float) (q - 8) * h2f((uint16_t) (o[0] | (o[1] << 8)));
}

int main() {
    using namespace strata::kernels;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int n_in = 2048, ncols = 8;
    const int outs[3] = {256, 6144, 16};   // a 3-matrix launch (rows % 32 != 0 -> the 16-row kernel), then each alone
    int bad = 0;
    std::vector<float> x((size_t) ncols * n_in);
    for (float& v : x) v = nd(rng);
    float *dx = nullptr, *dxd = nullptr;
    int8_t* dxq = nullptr;
    cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dxq, x.size() + 4096); cudaMalloc(&dxd, x.size() / 32 * 4 + 256);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    df2_quant_rows(dx, n_in, ncols, dxq, dxd, nullptr);
    std::vector<int8_t> xq(x.size());
    std::vector<float> xd(x.size() / 32);
    cudaMemcpy(xq.data(), dxq, xq.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(xd.data(), dxd, xd.size() * 4, cudaMemcpyDeviceToHost);
    std::vector<std::vector<uint8_t>> blocks(3);
    std::vector<void*> dw(3);
    std::vector<float*> dy(3);
    for (int m = 0; m < 3; ++m) {
        std::vector<float> w((size_t) outs[m] * n_in);
        for (float& v : w) v = nd(rng) * 0.02f;
        blocks[m].resize(w.size() / 32 * 18);
        for (int r = 0; r < outs[m]; ++r) quant_q4_0(w.data() + (size_t) r * n_in, n_in, blocks[m].data() + (size_t) r * n_in / 32 * 18);
        void* tmp = nullptr;
        cudaMalloc(&tmp, blocks[m].size()); cudaMalloc(&dw[m], blocks[m].size()); cudaMalloc(&dy[m], (size_t) ncols * outs[m] * 4);
        cudaMemcpy(tmp, blocks[m].data(), blocks[m].size(), cudaMemcpyHostToDevice);
        df2_q4_tile(tmp, dw[m], (uint8_t*) dw[m] + (size_t) outs[m] * n_in / 2, n_in, (int64_t) outs[m] * n_in / 32, nullptr);
        cudaDeviceSynchronize();
        cudaFree(tmp);
    }
    auto check = [&](int m) {
        std::vector<float> y((size_t) ncols * outs[m]);
        cudaMemcpy(y.data(), dy[m], y.size() * 4, cudaMemcpyDeviceToHost);
        double maxe = 0.0, maxv = 0.0;
        for (int c = 0; c < ncols; ++c)
            for (int r = 0; r < outs[m]; ++r) {
                double ref = 0.0;
                for (int i = 0; i < n_in; ++i)
                    ref += (double) deq_q4_0(blocks[m].data() + (size_t) r * n_in / 32 * 18, i) * (double) xq[(size_t) c * n_in + i] * xd[(size_t) c * n_in / 32 + i / 32];
                maxe = std::max(maxe, std::fabs(ref - y[(size_t) c * outs[m] + r]));
                maxv = std::max(maxv, std::fabs(ref));
            }
        const bool ok = maxe <= 1e-4 * std::max(1.0, maxv);
        std::printf("q4 gemm %5d x %d, %d cols: max |err| %.3g (max |y| %.3g) %s\n", outs[m], n_in, ncols, maxe, maxv, ok ? "OK" : "MISMATCH");
        bad += !ok;
    };
    Df2Mat mats[3];
    for (int m = 0; m < 3; ++m) mats[m] = Df2Mat{dw[m], dy[m], outs[m], 4};
    df2_gemm(mats, 3, dxq, dxd, n_in, ncols, nullptr);
    cudaDeviceSynchronize();
    for (int m = 0; m < 3; ++m) check(m);
    for (int m = 0; m < 2; ++m) {   // alone: 256 rows -> the 32-row kernel, 6144 -> the 32-row kernel
        cudaMemset(dy[m], 0, (size_t) ncols * outs[m] * 4);
        df2_gemm(&mats[m], 1, dxq, dxd, n_in, ncols, nullptr);
        cudaDeviceSynchronize();
        check(m);
    }
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
