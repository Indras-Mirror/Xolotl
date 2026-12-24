// src/models/deepseek41/prefill_ffn.cu - the clamped SwiGLU between the routed experts' two MMQ products.
#include "models/deepseek41/prefill_ffn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace xolotl::models::deepseek41 {
namespace {

// h[r][k] = silu(min(gate, limit)) * clamp(up, -limit, limit); gate = gu[r][k], up = gu[r][n_ff + k]. TAILS: gate and up
// times row r's expert's s_gate and s_up first, h times its s_down.
template <bool TAILS>
__global__ void k_swiglu_split(const float* gu, float* h, int64_t n, int n_ff, float limit, ExpertTails t) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t r = i / n_ff;
    const int k = (int) (i - r * n_ff);
    float g = gu[r * 2 * n_ff + k], u = gu[r * 2 * n_ff + n_ff + k];
    float sd = 1.f;
    if constexpr (TAILS) {
        int q = 0;   // the row's expert: the last q with bounds[q] <= r
        while (q + 1 < t.n && t.bounds[q + 1] <= r) ++q;
        const float* s = (const float*) (t.blobs + (size_t) q * t.stride + t.tail_off);
        g *= s[0];
        u *= s[1];
        sd = s[2];
    }
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
    if constexpr (TAILS) h[i] = g / (1.f + __expf(-g)) * u * sd;
    else h[i] = g / (1.f + __expf(-g)) * u;
}

__global__ void k_wsum_tokens(const float* rows, const int32_t* map, const float* w, int n_rows, int n, float* out,
                              const float* extra) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t t = blockIdx.y;
    const int32_t* mt = map + t * n_rows;
    const float* wt = w + t * n_rows;
    float s = extra ? extra[t * n + i] : 0.f;
    for (int k = 0; k < n_rows; ++k) {
        const int32_t r = mt[k];
        if (r >= 0) s += wt[k] * rows[(size_t) r * n + i];
    }
    out[t * n + i] = s;
}

__global__ void k_cast_f32_to_bf16(const uint32_t* __restrict__ x, uint16_t* __restrict__ dst, int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t b = x[i];
    dst[i] = (uint16_t) ((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}

__global__ void k_add_weighted_rows(const float* __restrict__ rows, const int32_t* __restrict__ tok, const int32_t* __restrict__ pair,
                                    const float* __restrict__ w, int n4, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const size_t r = blockIdx.y;
    const float a = w[pair[r]];
    const float4 v = ((const float4*) rows)[r * n4 + i];
    float4* const o = (float4*) out + (size_t) tok[r] * n4 + i;
    float4 s = *o;
    s.x += a * v.x;
    s.y += a * v.y;
    s.z += a * v.z;
    s.w += a * v.w;
    *o = s;
}

__global__ void k_read_word(const volatile uint32_t* src, uint32_t* dst) { *dst = *src; }

__global__ void k_gather_f32_to_f16(const float* __restrict__ x, const int32_t* __restrict__ tok,
                                    uint16_t* __restrict__ dst, int64_t total, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t r = i / n;
    const int c = (int) (i - r * n);
    dst[i] = __half_as_ushort(__float2half_rn(x[(size_t) tok[r] * (size_t) n + (size_t) c]));
}

__global__ void k_cast_f32_to_f16_vec4(const float4* __restrict__ x, uint2* __restrict__ dst, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = x[i];
    const __half2 h01 = __float22half2_rn(make_float2(v.x, v.y));
    const __half2 h23 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h01);
    out.y = *reinterpret_cast<const uint32_t*>(&h23);
    dst[i] = out;
}

__global__ void k_cast_f32_to_f16(const float* __restrict__ x, uint16_t* __restrict__ dst, int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    dst[i] = __half_as_ushort(__float2half_rn(x[i]));
}

__global__ void k_gather_f16_vec8(const uint4* __restrict__ x, const int32_t* __restrict__ tok,
                                  uint4* __restrict__ dst, int64_t rows, int n8) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n8) return;
    const int64_t r = blockIdx.y;
    if (r >= rows) return;
    dst[(size_t) r * (size_t) n8 + (size_t) c] = x[(size_t) tok[r] * (size_t) n8 + (size_t) c];
}

__global__ void k_gather_f16_scalar(const uint16_t* __restrict__ x, const int32_t* __restrict__ tok,
                                    uint16_t* __restrict__ dst, int64_t total, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t r = i / n;
    const int c = (int) (i - r * n);
    dst[i] = x[(size_t) tok[r] * (size_t) n + (size_t) c];
}

__global__ void k_swiglu_interleaved_clamped_f16(const float* __restrict__ gu, uint16_t* __restrict__ h, int64_t n,
                                                 float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gu[2 * i], u = gu[2 * i + 1];
    if (limit > 0.f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    const float v = g / (1.f + expf(-g)) * u;
    h[i] = __half_as_ushort(__float2half_rn(v));
}

}  // namespace

void weighted_sum_tokens(const float* rows, const int32_t* map, const float* w, int n_tokens, int n_rows, int n, float* out,
                         void* stream, const float* extra) {
    if (n_tokens <= 0) return;
    k_wsum_tokens<<<dim3((n + 255) / 256, n_tokens), 256, 0, (cudaStream_t) stream>>>(rows, map, w, n_rows, n, out, extra);
}

void gather_f32_to_f16(const float* x, const int32_t* tok, uint16_t* dst, int64_t rows, int n, void* stream) {
    const int64_t total = rows * n;
    if (total <= 0) return;
    k_gather_f32_to_f16<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, tok, dst, total, n);
}

void cast_f32_to_f16(const float* x, uint16_t* dst, int64_t total, void* stream) {
    if (total <= 0) return;
    if ((total & 3) == 0 && (((uintptr_t) x & 15) == 0) && (((uintptr_t) dst & 7) == 0)) {
        const int64_t n4 = total >> 2;
        k_cast_f32_to_f16_vec4<<<(unsigned) ((n4 + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
            (const float4*) x, (uint2*) dst, n4);
    } else {
        k_cast_f32_to_f16<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, dst, total);
    }
}

void cast_f32_to_bf16(const float* x, uint16_t* dst, int64_t total, void* stream) {
    if (total <= 0) return;
    k_cast_f32_to_bf16<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>((const uint32_t*) x, dst, total);
}

void add_weighted_rows(const float* rows, const int32_t* tok, const int32_t* pair, const float* w, int64_t n_rows, int n, float* out, void* stream) {
    if (n_rows <= 0) return;
    const int n4 = n / 4;
    k_add_weighted_rows<<<dim3((unsigned) ((n4 + 255) / 256), (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>(rows, tok, pair, w, n4, out);
}

void read_word(const void* src, uint32_t* dst, void* stream) {
    k_read_word<<<1, 1, 0, (cudaStream_t) stream>>>((const volatile uint32_t*) src, dst);
}

void gather_f16(const uint16_t* x_f16, const int32_t* tok, uint16_t* dst, int64_t rows, int n, void* stream) {
    if (rows <= 0 || n <= 0) return;
    if ((n & 7) == 0 && (((uintptr_t) x_f16 & 15) == 0) && (((uintptr_t) dst & 15) == 0)) {
        const int n8 = n >> 3;
        k_gather_f16_vec8<<<dim3((unsigned) ((n8 + 255) / 256), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(
            (const uint4*) x_f16, tok, (uint4*) dst, rows, n8);
    } else {
        const int64_t total = rows * (int64_t) n;
        k_gather_f16_scalar<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x_f16, tok, dst, total, n);
    }
}

void swiglu_interleaved_clamped_f16(const float* gu, uint16_t* h, int64_t rows, int n_ff, float limit, void* stream) {
    const int64_t n = rows * n_ff;
    if (n <= 0) return;
    k_swiglu_interleaved_clamped_f16<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(gu, h, n, limit);
}

void swiglu_split_clamped(const float* gu, float* h, int64_t rows, int n_ff, float limit, void* stream,
                          const ExpertTails* tails) {
    const int64_t n = rows * n_ff;
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    if (tails && tails->n > 0)
        k_swiglu_split<true><<<blocks, 256, 0, (cudaStream_t) stream>>>(gu, h, n, n_ff, limit, *tails);
    else
        k_swiglu_split<false><<<blocks, 256, 0, (cudaStream_t) stream>>>(gu, h, n, n_ff, limit, ExpertTails{});
}

}  // namespace xolotl::models::deepseek41
