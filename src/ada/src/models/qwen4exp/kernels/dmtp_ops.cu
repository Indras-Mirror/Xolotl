// src/models/qwen4exp/kernels/dmtp_ops.cu - see include/xolotl/models/qwen4exp/kernels/dmtp_ops.hpp.
#include "xolotl/models/qwen4exp/kernels/dmtp_ops.hpp"

#include "xolotl/log.hpp"

#include <cuda_runtime.h>

#include <cstdlib>

namespace xolotl::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kHeld = 16;   // values a thread holds of a row: rows up to 4096 wide
constexpr int kMaxHc = 64;

__host__ __device__ __forceinline__ int blocks_for(int64_t n) { return (int) ((n + kThreads - 1) / kThreads); }

// A row's sum of squares: thread ti holds the values ti + j * kThreads (j < kHeld), returned in `v`; the block's
// reduction: warp butterflies, then the lanes' sums added in warp order.
__device__ __forceinline__ float row_sum_sq(const float* row, int n, float (&v)[kHeld]) {
    __shared__ float red[kThreads / 32];
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int j = 0; j < kHeld; ++j) {
        v[j] = j * kThreads + tid < n ? row[j * kThreads + tid] : 0.0f;
        ss = fmaf(v[j], v[j], ss);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float t = 0.0f;
    for (int w = 0; w < kThreads / 32; ++w) t += red[w];
    return t;
}

__device__ __forceinline__ void block_init_stage(const float* emb, const float* delta, int t1_slot, int hc, int64_t N, float* x,
                                                 int bi, int ti) {
    const int cols = (int) ((N + kThreads - 1) / kThreads);
    const int64_t row = bi / (hc * cols), i = (bi / cols) % hc, c0 = (int64_t) (bi % cols) * kThreads + ti;
    if (c0 >= N) return;
    x[row * (int64_t) hc * N + (int64_t) i * N + c0] = emb[row * N + c0] + (row == t1_slot ? delta[c0] : 0.0f);
}

__global__ void __launch_bounds__(kThreads) block_init_kernel(const float* emb, const float* delta, int t1_slot, int hc,
                                                               int64_t N, float* x) {
    block_init_stage(emb, delta, t1_slot, hc, N, x, (int) blockIdx.x, (int) threadIdx.x);
}

__device__ __forceinline__ void hc_norm_stage(const float* x, const float* gamma, float eps, int hc, int64_t N, float* xhat,
                                              int s, int ti) {
    const int64_t base = (int64_t) s * N, gb = (int64_t) (s % hc) * N;   // gamma: per stream column, every row the same
    float v[kHeld];
    const float inv = rsqrtf(row_sum_sq(x + base, (int) N, v) / (float) N + eps);
    for (int j = 0; j < kHeld; ++j)
        if (j * kThreads + ti < N) xhat[base + j * kThreads + ti] = v[j] * inv * (1.0f + gamma[gb + j * kThreads + ti]);
}

__global__ void __launch_bounds__(kThreads) hc_norm_kernel(const float* x, const float* gamma, float eps, int hc,
                                                           int64_t N, float* xhat) {
    hc_norm_stage(x, gamma, eps, hc, N, xhat, (int) blockIdx.x, (int) threadIdx.x);
}

__device__ __forceinline__ void gate_pre_stage(const float* z, int hc, float* out, int64_t i) {
    const float v = z[i] / (float) hc;
    out[i] = v / (1.0f + expf(-v));
}

__global__ void gate_pre_kernel(const float* z, int hc, float* out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gate_pre_stage(z, hc, out, i);
}

__device__ __forceinline__ void mix_mean_stage(const float* w, const float* xhat, int hc, int64_t N, float* mixed, int64_t i) {
    const int64_t t = i / N, c = i % N;
    float s = 0.0f;
    for (int k = 0; k < hc; ++k) {
        const int64_t j = t * (int64_t) hc * N + (int64_t) k * N + c;
        const float v = w[j];
        s = fmaf(1.0f / (1.0f + expf(-v)), xhat[j], s);
    }
    mixed[i] = s / (float) hc;
}

__global__ void mix_mean_kernel(const float* w, const float* xhat, int hc, int64_t N, float* mixed, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) mix_mean_stage(w, xhat, hc, N, mixed, i);
}

__device__ __forceinline__ float bf16f(uint16_t u) { return __uint_as_float((uint32_t) u << 16); }

// One block a row.  inj null: the hc inject products are formed here, B's stream i against xhat[t] (a thread's strided
// share, a warp's butterfly, the warps in order); else they are inj[t].
__device__ __forceinline__ void hc_combine_stage(float* x, const float* y, const float* xhat, const float* inj,
                                                 const uint16_t* b, int hc, int64_t N, float clamp_abs, int64_t t, int ti) {
    __shared__ float gate[kMaxHc];
    __shared__ float red[kThreads / 32];
    const float* xr = xhat + t * (int64_t) hc * N;
    if (inj == nullptr) {
        for (int i = 0; i < hc; ++i) {
            float s = 0.0f;
            for (int64_t c = ti; c < N; c += kThreads) s = fmaf(bf16f(b[(int64_t) i * N + c]), xr[i * N + c], s);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
            if ((ti & 31) == 0) red[ti >> 5] = s;
            __syncthreads();
            if (ti == 0) {
                float u = 0.0f;
                for (int w = 0; w < kThreads / 32; ++w) u += red[w];
                gate[i] = u;
            }
            __syncthreads();
        }
    } else if (ti < hc) {
        gate[ti] = inj[t * hc + ti];
    }
    __syncthreads();
    for (int64_t c = ti; c < N; c += kThreads) {
        float yv = y[t * N + c];
        if (clamp_abs > 0.0f) yv = fminf(fmaxf(yv, -clamp_abs), clamp_abs);
        for (int i = 0; i < hc; ++i) {
            const float g = 2.0f / (1.0f + expf(-gate[i] / (float) hc));
            float* p = x + t * (int64_t) hc * N + (int64_t) i * N + c;
            *p = fmaf(g, yv, *p);
        }
    }
}

__global__ void __launch_bounds__(kThreads) hc_combine_kernel(float* x, const float* y, const float* xhat, const float* inj,
                                                               const uint16_t* b, int hc, int64_t N, float clamp_abs) {
    hc_combine_stage(x, y, xhat, inj, b, hc, N, clamp_abs, (int64_t) blockIdx.x, (int) threadIdx.x);
}

__device__ __forceinline__ void conditioner_norm_stage(const float* h, const float* gamma, float eps, int64_t N, float* out,
                                                       int ti) {
    float v[kHeld];
    const float inv = rsqrtf(row_sum_sq(h, (int) N, v) / (float) N + eps);
    for (int j = 0; j < kHeld; ++j)
        if (j * kThreads + ti < N) out[j * kThreads + ti] = v[j] * inv * gamma[j * kThreads + ti];
}

__global__ void __launch_bounds__(kThreads) conditioner_norm_kernel(const float* h, const float* gamma, float eps, int64_t N,
                                                                    float* out) {
    conditioner_norm_stage(h, gamma, eps, N, out, (int) threadIdx.x);
}

void shape(bool ok) {
    if (!ok) {
        xolotl::log::error("xolotl", "dmtp_ops: a row wider than 4096, or more than 64 streams");
        std::abort();
    }
}

}  // namespace

void dmtp_block_init(const float* emb, const float* delta, int t1_slot, int T, int hc, int64_t N, float* x, void* stream) {
    shape(N >= kThreads && N % kThreads == 0 && hc >= 1 && hc <= kMaxHc);
    if (T <= 0) return;
    block_init_kernel<<<dim3((unsigned) (T * hc * (unsigned) ((N + kThreads - 1) / kThreads))), kThreads, 0, (cudaStream_t) stream>>>(
        emb, delta, t1_slot, hc, N, x);
}

void dmtp_hc_norm(const float* x, const float* gamma, float eps, int T, int hc, int64_t N, float* xhat, void* stream) {
    shape(N >= 1 && N <= kHeld * kThreads && hc >= 1 && hc <= kMaxHc);
    if (T <= 0) return;
    hc_norm_kernel<<<dim3((unsigned) (T * hc)), kThreads, 0, (cudaStream_t) stream>>>(x, gamma, eps, hc, N, xhat);
}

void dmtp_gate_pre(const float* z, int T, int64_t lowrank, int hc, float* out, void* stream) {
    const int64_t n = (int64_t) T * lowrank;
    if (n <= 0) return;
    gate_pre_kernel<<<blocks_for(n), kThreads, 0, (cudaStream_t) stream>>>(z, hc, out, n);
}

void dmtp_mix_mean(const float* w, const float* xhat, int T, int hc, int64_t N, float* mixed, void* stream) {
    shape(hc >= 1 && hc <= kMaxHc);
    const int64_t n = (int64_t) T * N;
    if (n <= 0) return;
    mix_mean_kernel<<<blocks_for(n), kThreads, 0, (cudaStream_t) stream>>>(w, xhat, hc, N, mixed, n);
}

void dmtp_hc_combine(float* x, const float* y, const float* xhat, const uint16_t* b_inject, int T, int hc, int64_t N,
                     float clamp_abs, void* stream) {
    shape(N >= 1 && N <= kHeld * kThreads && hc >= 1 && hc <= kMaxHc);
    if (T <= 0) return;
    hc_combine_kernel<<<dim3((unsigned) T), kThreads, 0, (cudaStream_t) stream>>>(x, y, xhat, nullptr, b_inject, hc, N,
                                                                                  clamp_abs);
}

void dmtp_hc_combine_inj(float* x, const float* y, const float* inj, int T, int hc, int64_t N, float clamp_abs,
                         void* stream) {
    shape(hc >= 1 && hc <= kMaxHc);
    if (T <= 0) return;
    hc_combine_kernel<<<dim3((unsigned) T), kThreads, 0, (cudaStream_t) stream>>>(x, y, nullptr, inj, nullptr, hc, N, clamp_abs);
}

void dmtp_conditioner_norm(const float* h, const float* gamma, float eps, int64_t N, float* out, void* stream) {
    shape(N >= 1 && N <= kHeld * kThreads);
    conditioner_norm_kernel<<<1, kThreads, 0, (cudaStream_t) stream>>>(h, gamma, eps, N, out);
}

}  // namespace xolotl::kernels
