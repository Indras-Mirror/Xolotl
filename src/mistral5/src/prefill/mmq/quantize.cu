// SPDX-License-Identifier: MIT
// Quantizes float activation rows to the block_q8_1_mmq layout, gathering rows through an index map.
// llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d (https://github.com/ggml-org/llama.cpp),
// ggml/src/ggml-cuda/quantize.cu.  Copyright (c) 2023-2026 The ggml authors.  MIT licence: see THIRD_PARTY_LICENSES.
#include "quantize.cuh"
#include "basalt/kernels/q8_1_finite.hpp"
#include <cstdint>
#include <type_traits>

static __device__ __forceinline__ signed char mmq_q8_clamp(const float v) {
    const float r = roundf(v);
    return (signed char) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : isnan(r) ? 0.0f : r);
}

// One thread quantizes 4 consecutive floats; the 8 threads of a 32-value block share one scale (and, for DS4, the
// sum of its rounded values times the scale); for D2S6 the 16 threads of 64 values share one scale, and each 16 values
// keep the sum of their rounded values times it.  Row i of the output is row ids[i] of the input (row i without `ids`).
template <mmq_q8_1_ds_layout ds_layout>
static __global__ void quantize_mmq_q8_1(
        const float * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int ne1, const int ne2) {

    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i00 = i0;
    ggml_cuda_pdl_sync();

    const int64_t i2  = blockIdx.z % ne2;
    const int64_t i3  = blockIdx.z / ne2;
    const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
    const int64_t base_idx = i3*s03 + i2*s02 + i01*s01;

    const float4 * x4 = (const float4 *) x;
    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t k_block = i0 / QK8_1_MMQ; // column block in the channel
    const int64_t iqs     = i0 % QK8_1_MMQ; // quant index in block

    // Load 4 floats per thread and calculate max. abs. value between them:
    const float4 xi = i0 < ne00 ? x4[(base_idx + i00)/4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    // Exchange max. abs. value between vals_per_scale/4 threads.
#pragma unroll
    for (int offset = vals_per_scale/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }

    float d = 0.0f;
    char4 q = make_char4(0, 0, 0, 0);
    if (amax > 0.0f) {
        float d_inv = 127.0f / amax;
        d = 1.0f / d_inv;
        if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
            if (d > basalt::kernels::kHalfMax) {
                d = basalt::kernels::kHalfMax;
                d_inv = 1.0f / d;
            }
        }
        q.x = mmq_q8_clamp(xi.x * d_inv);
        q.y = mmq_q8_clamp(xi.y * d_inv);
        q.z = mmq_q8_clamp(xi.z * d_inv);
        q.w = mmq_q8_clamp(xi.w * d_inv);
    }

    // DS4: the block's sum of the rounded values times d, so the minimum's term meets the same activations as the codes
    float sum = 0.0f;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int isum = (int) q.x + (int) q.y + (int) q.z + (int) q.w;
#pragma unroll
        for (int offset = vals_per_sum/8; offset > 0; offset >>= 1) {
            isum += __shfl_xor_sync(0xFFFFFFFF, isum, offset, WARP_SIZE);
        }
        sum = d * (float) isum;
    }

    const int64_t ib0 = blockIdx.z*((int64_t)gridDim.x*gridDim.y*blockDim.x/QK8_1); // first block of channel
    const int64_t ib  = ib0 + k_block*ne1 + blockIdx.x;

    // Write back 4 int8 values as a single 32 bit value for better memory bandwidth:
    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs/4] = q;

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 == 0 && iqs < 96) {
            y[ib].d2s6[2 + iqs/16] = __float2half(basalt::kernels::q8_1_finite(sum));
            if (iqs % 64 == 0) {
                y[ib].d2s6[iqs/64] = __float2half(basalt::kernels::q8_1_finite(d));
            }
        }
    } else if (iqs % 32 == 0) {
        if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
            y[ib].ds4[iqs/32] = basalt::kernels::q8_1_ds(d, sum);
        } else {
            y[ib].d4[iqs/32]  = d;
        }
    }
}

void quantize_mmq_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy, const ggml_type type_x,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % QK8_1_MMQ == 0);

    // ne1 tends to assume the highest values, therefore use it as the "x" dimension of the CUDA grid:
    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_x)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4><<<num_blocks, block_size, 0, stream>>>(
                x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4><<<num_blocks, block_size, 0, stream>>>(
                x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6><<<num_blocks, block_size, 0, stream>>>(
                x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
            break;
    }
}

static __device__ __forceinline__ float clamped_swiglu_val(float g, float u, float limit, float sg, float su, float sd, bool has_tails) {
    if (has_tails) {
        g *= sg;
        u *= su;
    }
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
    const float h = __fdiv_rn(g, 1.0f + __expf(-g)) * u;
    return has_tails ? h * sd : h;
}

template <mmq_q8_1_ds_layout ds_layout, bool kTails>
static __global__ void swiglu_clamped_quantize_mmq_q8_1(
        const float * __restrict__ gate, const float * __restrict__ up, void * __restrict__ vy,
        const int64_t ne00, const int64_t ne0, const int ne1, const float limit,
        const uint8_t * const * __restrict__ tail_ptrs, const uint8_t * __restrict__ tail_blobs,
        const size_t tail_stride, const size_t tail_off, const int32_t * __restrict__ tail_bounds, const int tail_n) {

    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= ne0) return;

    const int64_t r = blockIdx.x;
    float sg = 1.0f, su = 1.0f, sd = 1.0f;
    if constexpr (kTails) {
        int q = 0;
        while (q + 1 < tail_n && tail_bounds[q + 1] <= r) ++q;
        const uint8_t * base = tail_ptrs ? tail_ptrs[q] : (tail_blobs + (size_t) q * tail_stride);
        const float * s = (const float *) (base + tail_off);
        sg = s[0];
        su = s[1];
        sd = s[2];
    }

    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i0 < ne00) {
        float4 gv, uv;
        if (up == nullptr) {
            const float4 * row4 = (const float4 *) (gate + r * 2 * ne00);
            gv = row4[i0 / 4];
            uv = row4[(ne00 + i0) / 4];
        } else {
            gv = ((const float4 *) (gate + r * ne00))[i0 / 4];
            uv = ((const float4 *) (up + r * ne00))[i0 / 4];
        }
        xi.x = clamped_swiglu_val(gv.x, uv.x, limit, sg, su, sd, kTails);
        xi.y = clamped_swiglu_val(gv.y, uv.y, limit, sg, su, sd, kTails);
        xi.z = clamped_swiglu_val(gv.z, uv.z, limit, sg, su, sd, kTails);
        xi.w = clamped_swiglu_val(gv.w, uv.w, limit, sg, su, sd, kTails);
    }

    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

#pragma unroll
    for (int offset = vals_per_scale / 8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }

    float d = 0.0f;
    char4 q = make_char4(0, 0, 0, 0);
    if (amax > 0.0f) {
        float d_inv = 127.0f / amax;
        d = 1.0f / d_inv;
        if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
            if (d > basalt::kernels::kHalfMax) {
                d = basalt::kernels::kHalfMax;
                d_inv = 1.0f / d;
            }
        }
        q.x = mmq_q8_clamp(xi.x * d_inv);
        q.y = mmq_q8_clamp(xi.y * d_inv);
        q.z = mmq_q8_clamp(xi.z * d_inv);
        q.w = mmq_q8_clamp(xi.w * d_inv);
    }

    float sum = 0.0f;
    if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int isum = (int) q.x + (int) q.y + (int) q.z + (int) q.w;
#pragma unroll
        for (int offset = vals_per_sum / 8; offset > 0; offset >>= 1) {
            isum += __shfl_xor_sync(0xFFFFFFFF, isum, offset, WARP_SIZE);
        }
        sum = d * (float) isum;
    }

    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;
    const int64_t k_block = i0 / QK8_1_MMQ;
    const int64_t iqs     = i0 % QK8_1_MMQ;
    const int64_t ib      = k_block * ne1 + r;

    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs / 4] = q;

    if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 == 0 && iqs < 96) {
            y[ib].d2s6[2 + iqs / 16] = __float2half(basalt::kernels::q8_1_finite(sum));
            if (iqs % 64 == 0) {
                y[ib].d2s6[iqs / 64] = __float2half(basalt::kernels::q8_1_finite(d));
            }
        }
    } else if (iqs % 32 == 0) {
        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
            y[ib].ds4[iqs / 32] = basalt::kernels::q8_1_ds(d, sum);
        } else {
            y[ib].d4[iqs / 32]  = d;
        }
    }
}

void swiglu_clamped_quantize_mmq_q8_1_cuda(
        const float * gate, const float * up, void * vy, const ggml_type type_x,
        const int64_t ne00, const int64_t ne0, const int64_t rows, const float limit,
        const uint8_t * const * tail_ptrs, const uint8_t * tail_blobs, const size_t tail_stride, const size_t tail_off,
        const int32_t * tail_bounds, const int tail_n, cudaStream_t stream) {
    if (rows <= 0 || ne00 <= 0) return;
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % QK8_1_MMQ == 0);
    const int64_t block_num_y = (ne0 + 4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks((unsigned) rows, (unsigned) block_num_y, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    const bool has_tails = tail_n > 0 && (tail_n == 1 || tail_bounds != nullptr) &&
                           (tail_ptrs != nullptr || tail_blobs != nullptr);
    auto launch = [&](auto layout_tag) {
        constexpr mmq_q8_1_ds_layout L = decltype(layout_tag)::value;
        if (has_tails)
            swiglu_clamped_quantize_mmq_q8_1<L, true><<<num_blocks, block_size, 0, stream>>>(
                gate, up, vy, ne00, ne0, (int) rows, limit, tail_ptrs, tail_blobs, tail_stride, tail_off, tail_bounds, tail_n);
        else
            swiglu_clamped_quantize_mmq_q8_1<L, false><<<num_blocks, block_size, 0, stream>>>(
                gate, up, vy, ne00, ne0, (int) rows, limit, nullptr, nullptr, 0, 0, nullptr, 0);
    };
    switch (mmq_get_q8_1_ds_layout(type_x)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:   launch(std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D4>{}); break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:  launch(std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_DS4>{}); break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6: launch(std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D2S6>{}); break;
    }
}
