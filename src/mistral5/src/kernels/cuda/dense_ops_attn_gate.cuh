// src/kernels/cuda/dense_ops_attn_gate.cuh - the attention output gate kernels of dense_ops.cu: the sigmoid gate in
// FP32 and the per-token gate that writes E4M3 codes or BF16.
#pragma once

#include "dense_ops_common.cuh"

#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

__global__ void attn_gate_kernel(const float* __restrict__ attn, const float* __restrict__ q_full, float* __restrict__ out,
                                 int64_t n, int n_head) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t th = i / HD, d = i % HD;
    const float g = q_full[th * 2 * HD + HD + d];
    out[i] = attn[i] / (1.0f + expf(-g));
}

// attn_gate_kernel's values of one token's row (block per token) for the out projection.  E4M3: rounded with scale
// amax / 448 as prefill::fp8::quantize rounds them (bitwise).  Else rounded to BF16 (out16) with the token's largest
// |value| as stored (rowmax, for prefill::fp4_dense::quantize_amax).
template <class Q, class A = float, bool E4M3 = true>
__global__ void __launch_bounds__(256) attn_gate_token_kernel(const A* __restrict__ attn, const Q* __restrict__ q_full,
                                                              int n_head, uint8_t* __restrict__ codes, float* __restrict__ scales,
                                                              __nv_bfloat16* __restrict__ out16 = nullptr,
                                                              float* __restrict__ rowmax = nullptr) {
    constexpr int kPer = 8;   // values a thread keeps: n_head * HD <= 256 * 4 * kPer
    __shared__ float red[8];
    const int64_t t = blockIdx.x;
    const int cols = n_head * HD;
    float4 v[kPer];
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int i = (j * 256 + (int) threadIdx.x) * 4;
        if (i >= cols) break;
        const int h = i / HD, d = i % HD;
        float4 a;
        if constexpr (sizeof(A) == 4) {
            a = *reinterpret_cast<const float4*>(attn + t * cols + i);
        } else {
            const uint2 u = *reinterpret_cast<const uint2*>(attn + t * cols + i);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            a = make_float4(x0.x, x0.y, x1.x, x1.y);
        }
        float4 g;
        if constexpr (sizeof(Q) == 4) {
            g = *reinterpret_cast<const float4*>(q_full + (t * n_head + h) * 2 * HD + HD + d);
        } else {
            const uint2 u = *reinterpret_cast<const uint2*>(q_full + (t * n_head + h) * 2 * HD + HD + d);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            g = make_float4(a.x, a.y, b.x, b.y);
        }
        const float4 val = make_float4(a.x / (1.0f + expf(-g.x)), a.y / (1.0f + expf(-g.y)),
                                       a.z / (1.0f + expf(-g.z)), a.w / (1.0f + expf(-g.w)));
        if constexpr (E4M3) {
            v[j] = val;
            m = fmaxf(m, fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w))));
        } else {
            const __nv_bfloat162 lo = __floats2bfloat162_rn(val.x, val.y);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(val.z, val.w);
            *reinterpret_cast<uint2*>(out16 + t * cols + i) =
                make_uint2(*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi));
            m = fmaxf(m, fmaxf(fmaxf(fabsf(__low2float(lo)), fabsf(__high2float(lo))),
                               fmaxf(fabsf(__low2float(hi)), fabsf(__high2float(hi)))));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, red[i]);
    if constexpr (E4M3) {
        if (threadIdx.x == 0) scales[t] = amax / 448.0f;
        const float q = amax > 0.0f ? 448.0f / amax : 0.0f;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const int i = (j * 256 + (int) threadIdx.x) * 4;
            if (i >= cols) break;
            const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v[j].x * q, v[j].y * q), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v[j].z * q, v[j].w * q), __NV_SATFINITE, __NV_E4M3);
            *reinterpret_cast<uint32_t*>(codes + t * cols + i) = (uint32_t) lo | ((uint32_t) hi << 16);
        }
    } else {
        if (threadIdx.x == 0 && rowmax) rowmax[t] = amax;
    }
}

}  // namespace
}  // namespace basalt::kernels
