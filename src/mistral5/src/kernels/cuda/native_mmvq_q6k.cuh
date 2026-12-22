// src/kernels/cuda/native_mmvq_q6k.cuh - the Q6_K kernels of native_mmvq.cu, with the shared expert's launches.
//
// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include "native_mmvq_single.cuh"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

// Exact pinned vec_dot_q6_K_q8_1: keep signed per-16-element scales,
// signed-byte subtraction, DP4A order, and the float accumulation sequence.
// sc[i] is the block's scales[4 * i] at the lane's scale offset.
__device__ __forceinline__ float q6_q8_dot_sc(int vl, int vh, const int* __restrict__ u, const int (&sc)[2], float d,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (DP4A(vi, u[i], 0) * sc[i]);
    }
    return d * sumf;
}

__device__ __forceinline__ float q6_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const int8_t* __restrict__ scales,
                                              float d, const float* __restrict__ d8) {
    const int sc[2] = {scales[0], scales[4]};
    return q6_q8_dot_sc(vl, vh, u, sc, d, d8);
}

__device__ __forceinline__ float q6_q8_dot(const Q6KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = load_int_b2(w->ql, iqs);
    const int vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    int u[2];
    float d8[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + 2 * i].ds);
    }
    return q6_q8_dot_impl(vl, vh, u, w->scales + scale_offset, w->d, d8);
}

// Q6_K generic MMVQ: QK=256, QI=32, VDR=1, four blocks per iteration.  Mapped: output row r is weight row rows[r].
template<bool SmallK, bool Mapped>
__device__ __forceinline__ void q6_k_mmvq_body(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                               float* __restrict__ y, int n_in, int n_out,
                                               const int32_t* __restrict__ rows,
                                               const float* __restrict__ gate = nullptr) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    pdl_wait();
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 32; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 32;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const int wr = Mapped ? __ldg(rows + row0 + i) : row0 + i;
                const std::size_t block = std::size_t(wr) * blocks_per_row + kbx;
                tmp[i] += q6_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) {
            // the shared expert's scalar gate: sigmoid_scale_rows_kernel's expression on the stored row
            if (gate != nullptr) y[row0 + i] = tmp[i] * __fdividef(1.0f, 1.0f + __expf(-gate[0]));
            else y[row0 + i] = tmp[i];
        }
    }
}
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q6_k_mmvq_kernel(const Q6KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    q6_k_mmvq_body<SmallK, false>(w, x, y, n_in, n_out, nullptr);
}
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q6_k_mmvq_rows_kernel(const Q6KBlock* __restrict__ w, const int32_t* __restrict__ rows,
                                             const Q81Block* __restrict__ x, float* __restrict__ y, int n_in,
                                             int n_out) {
    q6_k_mmvq_body<SmallK, true>(w, x, y, n_in, n_out, rows);
}

// The shared expert of one token on Q6_K projections in three launches, every value the bits of the unfused chain
// (native_quantize_q8_1, gate and up MMVQ, native_swiglu_quantize_q8_1, down MMVQ, the scalar gate's MMVF and
// sigmoid_scale_rows_kernel).
// One warp quantizes 32 values of x into q8_1 block ib: native_quantize_q8_1_kernel's arithmetic.
__device__ __forceinline__ void q8_1_block_store(float xi, Q81Block* __restrict__ y, int ib, int lane) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    y[ib].qs[lane] = q8_1_quant(xi, d, amax);
    if (lane == 0) y[ib].ds = q8_1_ds(d, sum);
}

// blockIdx.y 0: gate rows, 1: up rows (one row a block, the Q6_K MMVQ's large-K body on xq); 2: block 0 dots x with the scalar gate's BF16 row, bf16_f32_mmvf_kernel<GBS>'s pairs and
// reductions with each of its GBS threads' work done by one of these 128.
template<int GBS>
__launch_bounds__(WARPS * WARP, 1)
__global__ void shexp_q6k_gu_kernel(const float* __restrict__ x, const Q81Block* __restrict__ xq,
                                    const Q6KBlock* __restrict__ wg, const Q6KBlock* __restrict__ wu,
                                    const uint16_t* __restrict__ wgi, float* __restrict__ gate, float* __restrict__ up,
                                    float* __restrict__ g, int n_embd, int n_ff) {
    pdl_wait();   // x and xq are earlier launches'
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    if (blockIdx.y == 2) {
        if (blockIdx.x != 0) return;
        constexpr int NV = (GBS + WARPS * WARP - 1) / (WARPS * WARP);
        __shared__ float partials[32];
        if (tid < 32) partials[tid] = 0.0f;
        __syncthreads();
        const uint32_t* w2 = reinterpret_cast<const uint32_t*>(wgi);
        const float2* x2 = reinterpret_cast<const float2*>(x);
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            const int v = tid + j * WARPS * WARP;   // whole warps: GBS is a multiple of 32
            if (v >= GBS) break;
            float acc = 0.0f;
            for (int pair = v; pair < n_embd / 2; pair += GBS) {
                const uint32_t weight = w2[pair];
                const float2 input = x2[pair];
                acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
                acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
            }
            acc = warp_sum(acc);
            if (GBS == 32) {
                if (v == 0) g[0] = acc;
            } else if ((v & 31) == 0) {
                partials[v / 32] = acc;
            }
        }
        if (GBS > 32) {
            __syncthreads();
            if (tid < 32) {
                const float acc = warp_sum(partials[tid]);
                if (tid == 0) g[0] = acc;
            }
        }
        return;
    }
    q6_k_mmvq_body<false, false>(blockIdx.y == 0 ? wg : wu, xq, blockIdx.y == 0 ? gate : up, n_embd, n_ff, nullptr);
}

// The down projection: every block makes the whole SwiGLU q8_1 row in shared memory (native_swiglu_quantize_q8_1's
// arithmetic), then the Q6_K MMVQ body, the scalar gate applied as each row is stored.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void shexp_q6k_down_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                      const Q6KBlock* __restrict__ wd, const float* __restrict__ g,
                                      float* __restrict__ y, int n_ff, int n_embd) {
    extern __shared__ Q81Block hs[];
    pdl_wait();   // gate and up are the previous launch's
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    for (int i = tid; i < n_ff; i += WARPS * WARP) {
        const float gi = gate[i];
        const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), up[i]);
        q8_1_block_store(xi, hs, i / 32, i & 31);
    }
    __syncthreads();
    q6_k_mmvq_body<SmallK, false>(wd, hs, y, n_ff, n_embd, nullptr, g);
}

}  // namespace
}  // namespace basalt::kernels
