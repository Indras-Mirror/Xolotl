// src/kernels/cuda/ablation.cu - the ablation of a write into the residual stream (ablation.hpp).
#include "xolotl/kernels/ablation.hpp"
#include "xolotl/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace xolotl::kernels {

namespace {
constexpr int kAblK = 8;
__global__ void __launch_bounds__(256) abl_project_kernel(float* __restrict__ u, const float* __restrict__ u2, int rows, int n,
                                                          const float* __restrict__ q, int k, float s) {
    __shared__ float red[8][kAblK];
    __shared__ float c[kAblK];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    pdl_wait();
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        float* y = u + (size_t) r * n;
        const float* y2 = u2 ? u2 + (size_t) r * n : nullptr;
        float acc[kAblK] = {};
        for (int h = tid; h < n; h += 256) {
            const float v = y2 ? y[h] + y2[h] : y[h];
#pragma unroll
            for (int j = 0; j < kAblK; ++j)
                if (j < k) acc[j] = fmaf(q[(size_t) h * k + j], v, acc[j]);
        }
#pragma unroll
        for (int j = 0; j < kAblK; ++j) {
            float a = acc[j];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) red[warp][j] = a;
        }
        __syncthreads();
        if (tid < kAblK) {
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) a += red[w][tid];
            c[tid] = a * s;
        }
        __syncthreads();
        for (int h = tid; h < n; h += 256) {
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < kAblK; ++j)
                if (j < k) d = fmaf(q[(size_t) h * k + j], c[j], d);
            y[h] -= d;
        }
        __syncthreads();
    }
}
}  // namespace

void abl_project(float* u, const float* u2, int rows, int n, const float* q, int k, float s, void* stream) {
    if (rows <= 0 || k <= 0 || s == 0.0f || !q) return;
    launch_pdl(abl_project_kernel, dim3((unsigned) std::min(rows, 65535)), dim3(256), 0, (cudaStream_t) stream, u, u2, rows, n, q,
                   std::min(k, kAblK), s);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("abl_project: ") + cudaGetErrorString(e));
}

}  // namespace xolotl::kernels
