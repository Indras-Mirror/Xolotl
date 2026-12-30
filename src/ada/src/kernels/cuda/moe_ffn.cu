// src/kernels/cuda/moe_ffn.cu - the routed-expert FFN steps of moe_ffn.hpp (the decode experts' products: moe_tile.cu).
#include "xolotl/kernels/moe_ffn.hpp"

#include "xolotl/kernels/pdl.hpp"
#include "xolotl/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

namespace xolotl::kernels::moe {
namespace {

constexpr int kMaxExperts = 512;       // top_k's shared probabilities
constexpr int kMaxUsed = 16;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// softmax and the n_used largest of a token's logits (a block of 256 threads per token)
__global__ void top_k_kernel(const float* __restrict__ logits, int ld, int n_expert, int n_used, int32_t* __restrict__ idx,
                             float* __restrict__ wgt) {
    __shared__ float p[kMaxExperts];
    __shared__ float red[32];
    __shared__ float top_v[kMaxUsed];
    __shared__ int top_i[kMaxUsed];
    pdl_wait();
    pdl_launch_dependents();
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    const float* l = logits + (size_t) t * ld;
    float m = -INFINITY;
    for (int i = tid; i < n_expert; i += blockDim.x) m = fmaxf(m, l[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
    for (int w = 1; w < nwarps; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float z = 0.0f;
    for (int i = tid; i < n_expert; i += blockDim.x) {
        const float v = __expf(l[i] - m);
        p[i] = v;
        z += v;
    }
    z = warp_sum(z);
    if (lane == 0) red[warp] = z;
    __syncthreads();
    z = 0.0f;
    for (int w = 0; w < nwarps; ++w) z += red[w];
    __syncthreads();
    for (int i = tid; i < n_expert; i += blockDim.x) p[i] /= z;
    __syncthreads();
    if (tid < 32) {   // n_used rounds of arg-max over the warp's slice of the probabilities, ties to the lower expert
        float sum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            float bv = -1.0f;
            int bi = 0x7FFFFFFF;
            for (int i = lane; i < n_expert; i += 32)
                if (p[i] > bv) { bv = p[i]; bi = i; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { top_v[k] = bv; top_i[k] = bi; p[bi] = -2.0f; }
            sum += bv;
            __syncwarp();
        }
        if (lane == 0) {
            const float inv = 1.0f / fmaxf(sum, 6.103515625e-5f);
            for (int k = 0; k < n_used; ++k) {
                idx[(size_t) t * n_used + k] = top_i[k];
                wgt[(size_t) t * n_used + k] = top_v[k] * inv;
            }
        }
    }
}

// the pairs grouped by expert (one block: a prompt chunk's pairs are few)
__global__ void __launch_bounds__(1024) group_kernel(const int32_t* __restrict__ idx, int pairs, int n_used, int n_expert,
                                                     int32_t* __restrict__ bounds, int32_t* __restrict__ tok,
                                                     int32_t* __restrict__ dst, int32_t* __restrict__ exp) {
    __shared__ int32_t cnt[kMaxExperts], cur[kMaxExperts];
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) atomicAdd(&cnt[idx[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int run = 0;
        for (int e = 0; e < n_expert; ++e) {
            bounds[e] = run;
            cur[e] = run;
            run += cnt[e];
        }
        bounds[n_expert] = run;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
        const int e = idx[i], at = atomicAdd(&cur[e], 1);
        tok[at] = i / n_used;
        dst[at] = i;
        exp[at] = e;
    }
}

// logits[t][r] = x_t . w_r for the router's rows: a warp a row, its weights in registers while it walks the tokens
template <int NC>
__global__ void __launch_bounds__(256) router_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, int T, int rows,
                                                     float* __restrict__ logits, int ld) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    constexpr int K = NC * 256;
    float wr[NC * 8];
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const uint4 u = reinterpret_cast<const uint4*>(w + (size_t) r * K)[i * 32 + lane];
        const uint32_t v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wr[8 * i + 2 * j] = __uint_as_float(v[j] << 16);
            wr[8 * i + 2 * j + 1] = __uint_as_float(v[j] & 0xFFFF0000u);
        }
    }
    pdl_wait();
    pdl_launch_dependents();
    // block row y takes tokens y, y + gridDim.y, ...: a token's sum is the same whatever the split
    for (int t = blockIdx.y; t < T; t += gridDim.y) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const float4* xp = reinterpret_cast<const float4*>(x + (size_t) t * K) + (size_t) (i * 32 + lane) * 2;
            const float4 a = xp[0], b = xp[1];
            acc += wr[8 * i] * a.x + wr[8 * i + 1] * a.y + wr[8 * i + 2] * a.z + wr[8 * i + 3] * a.w;
            acc += wr[8 * i + 4] * b.x + wr[8 * i + 5] * b.y + wr[8 * i + 6] * b.z + wr[8 * i + 7] * b.w;
        }
        acc = warp_sum(acc);
        if (lane == 0) logits[(size_t) t * ld + r] = acc;
    }
}

__device__ __forceinline__ float load_y(const float* y, size_t i) { return y[i]; }
__device__ __forceinline__ float load_y(const __half* y, size_t i) { return __half2float(y[i]); }

template <typename Y>
__global__ void combine_kernel(uint16_t* __restrict__ resid, const Y* __restrict__ y, const float* __restrict__ wgt,
                               const float* __restrict__ sgate, int ld, const float* __restrict__ shared, int n_used, int hidden) {
    const int t = blockIdx.x;
    const float sg = 1.0f / (1.0f + __expf(-sgate[(size_t) t * ld]));
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
        float routed = 0.0f;
        for (int k = 0; k < n_used; ++k) routed += wgt[(size_t) t * n_used + k] * load_y(y, ((size_t) t * n_used + k) * hidden + c);
        const size_t at = (size_t) t * hidden + c;
        const float r = __uint_as_float((uint32_t) resid[at] << 16);
        resid[at] = __bfloat16_as_ushort(__float2bfloat16_rn((r + routed) + sg * shared[at]));
    }
}

// Whether row t has a pair whose expert the table holds (held) or lacks.
__device__ __forceinline__ bool row_has(const int32_t* idx, const unsigned long long* blobs, int t, int n_used, bool held) {
    bool any = false;
    for (int k = 0; k < n_used; ++k) any |= (blobs[idx[(size_t) t * n_used + k]] != 0) == held;
    return any;
}

__global__ void share_rows_kernel(const volatile float4* x, const volatile int32_t* idx, const volatile float* wgt,
                                  const unsigned long long* __restrict__ blobs, bool held, int n_used, int hidden, float4* dst_x, int32_t* dst_idx,
                                  float* dst_wgt) {
    const int t = blockIdx.x;
    __shared__ int32_t ids[kMaxUsed];
    if (threadIdx.x < n_used) {
        const size_t at = (size_t) t * n_used + threadIdx.x;
        const int32_t e = idx[at];
        ids[threadIdx.x] = e;
        dst_idx[at] = e;
        dst_wgt[at] = wgt[at];
    }
    __syncthreads();
    if (!row_has(ids, blobs, 0, n_used, held)) return;
    const int n4 = hidden / 4;
    for (int c = threadIdx.x; c < n4; c += blockDim.x) {
        const float4 v = const_cast<const float4*>(x)[(size_t) t * n4 + c];
        dst_x[(size_t) t * n4 + c] = v;
    }
}

__global__ void share_sum_kernel(float* sum, const float* __restrict__ y, const float* __restrict__ wgt, const int32_t* __restrict__ idx,
                                 const unsigned long long* __restrict__ blobs, int n_used, int hidden) {
    const int t = blockIdx.x;
    if (!row_has(idx, blobs, t, n_used, true)) return;
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
        float r = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            const size_t p = (size_t) t * n_used + k;
            if (blobs[idx[p]]) r += wgt[p] * y[p * hidden + c];
        }
        sum[(size_t) t * hidden + c] = r;
    }
}

__global__ void share_wait_kernel(const volatile uint32_t* flag, uint32_t value, const int32_t* __restrict__ idx,
                                  const unsigned long long* __restrict__ blobs, int pairs) {
    int far = 0;
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) far |= blobs[idx[i]] == 0;
    far = __syncthreads_or(far);
    if (threadIdx.x != 0 || !far) return;
    while (*flag < value) __nanosleep(200);
    __threadfence_system();
}

__global__ void combine_share_kernel(uint16_t* __restrict__ resid, const float* __restrict__ y, const float* __restrict__ wgt,
                                     const int32_t* __restrict__ idx, const unsigned long long* __restrict__ blobs, const volatile float* sum,
                                     const float* __restrict__ sgate, int ld, const float* __restrict__ shared, int n_used, int hidden) {
    const int t = blockIdx.x;
    const float sg = 1.0f / (1.0f + __expf(-sgate[(size_t) t * ld]));
    const bool far = row_has(idx, blobs, t, n_used, false);
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
        float routed = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            const size_t p = (size_t) t * n_used + k;
            if (blobs[idx[p]]) routed += wgt[p] * y[p * hidden + c];
        }
        const size_t at = (size_t) t * hidden + c;
        if (far) routed += sum[at];
        const float r = __uint_as_float((uint32_t) resid[at] << 16);
        resid[at] = __bfloat16_as_ushort(__float2bfloat16_rn((r + routed) + sg * shared[at]));
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

}  // namespace

size_t tail_offset(int hidden, int ff) {
    return 2 * (size_t) ff * (size_t) (hidden / 64) * 36 + (size_t) hidden * (size_t) (ff / 64) * 36;
}

size_t blob_bytes(int hidden, int ff) { return (tail_offset(hidden, ff) + 16 + 143) / 144 * 144; }

void router(const float* x, const uint16_t* w, int T, int hidden, int rows, float* logits, int ld, void* stream) {
    if (T <= 0) return;
    if (hidden != 2048) {
        xolotl::log::error("xolotl", "moe router: hidden %d (the kernel is built for 2048)", hidden);
        std::abort();
    }
    // a window's tokens over block rows of about four each, so many rows do not walk one block's tokens in turn
    launch_pdl(router_kernel<8>, dim3((unsigned) ((rows + 7) / 8), (unsigned) ((T + 3) / 4)), dim3(256), 0, (cudaStream_t) stream, x, w, T,
               rows, logits, ld);
    check("moe router");
}

void top_k(const float* logits, int ld, int T, int n_expert, int n_used, int32_t* idx, float* wgt, void* stream) {
    if (T <= 0) return;
    if (n_expert > kMaxExperts || n_used > kMaxUsed || n_used > n_expert) {
        xolotl::log::error("xolotl", "moe top_k: %d experts, %d used", n_expert, n_used);
        std::abort();
    }
    launch_pdl(top_k_kernel, dim3(T), dim3(256), 0, (cudaStream_t) stream, logits, ld, n_expert, n_used, idx, wgt);
    check("moe top_k");
}

void group(const int32_t* idx, int T, int n_used, int n_expert, int32_t* bounds, int32_t* tok, int32_t* dst, int32_t* exp, void* stream) {
    if (T <= 0) return;
    if (n_expert > kMaxExperts || (size_t) T * n_used > 32768) {
        xolotl::log::error("xolotl", "moe group: %d experts, %d pairs", n_expert, T * n_used);
        std::abort();
    }
    group_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(idx, T * n_used, n_used, n_expert, bounds, tok, dst, exp);
    check("moe group");
}

void combine(uint16_t* resid, const float* y, const float* wgt, const float* sgate, int ld, const float* shared, int T, int n_used,
             int hidden, void* stream) {
    if (T <= 0) return;
    combine_kernel<float><<<T, 256, 0, (cudaStream_t) stream>>>(resid, y, wgt, sgate, ld, shared, n_used, hidden);
    check("moe combine");
}

void share_rows(const float* x, const int32_t* idx, const float* wgt, const unsigned long long* blobs, bool held, int T, int n_used, int hidden,
                float* dst_x, int32_t* dst_idx, float* dst_wgt, void* stream) {
    if (T <= 0) return;
    share_rows_kernel<<<T, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const volatile float4*>(x), idx, wgt, blobs, held, n_used, hidden,
                                                            reinterpret_cast<float4*>(dst_x), dst_idx, dst_wgt);
    check("moe share_rows");
}

void share_sum(float* sum, const float* y, const float* wgt, const int32_t* idx, const unsigned long long* blobs, int T, int n_used, int hidden,
               void* stream) {
    if (T <= 0) return;
    share_sum_kernel<<<T, 256, 0, (cudaStream_t) stream>>>(sum, y, wgt, idx, blobs, n_used, hidden);
    check("moe share_sum");
}

void share_wait(const uint32_t* flag, uint32_t value, const int32_t* idx, const unsigned long long* blobs, int pairs, void* stream) {
    share_wait_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(flag, value, idx, blobs, pairs);
    check("moe share_wait");
}

void combine_share(uint16_t* resid, const float* y, const float* wgt, const int32_t* idx, const unsigned long long* blobs, const float* sum,
                   const float* sgate, int ld, const float* shared, int T, int n_used, int hidden, void* stream) {
    if (T <= 0) return;
    combine_share_kernel<<<T, 256, 0, (cudaStream_t) stream>>>(resid, y, wgt, idx, blobs, sum, sgate, ld, shared, n_used, hidden);
    check("moe combine_share");
}

void combine_f16(uint16_t* resid, const uint16_t* y, const float* wgt, const float* sgate, int ld, const float* shared, int T,
                 int n_used, int hidden, void* stream) {
    if (T <= 0) return;
    combine_kernel<__half><<<T, 256, 0, (cudaStream_t) stream>>>(resid, reinterpret_cast<const __half*>(y), wgt, sgate, ld, shared, n_used, hidden);
    check("moe combine");
}

}  // namespace xolotl::kernels::moe
