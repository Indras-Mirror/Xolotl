// src/models/deepseek41/kernels/attn_index_batch.cuh - the batched prompt kernels of attn_index.cu: the bf16 GEMM, the
// window stage and copy, the batched compressor, and the launch helpers of the score and top-k kernels.
// Structure and numerics follow build_attention41 of the llama.cpp DeepSeek-V4.1 support (src/models/deepseek41.cpp).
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

#include "attn_index_common.cuh"
#include "attn_index_score.cuh"
#include "attn_index_topk.cuh"
#include "attn_index_window.cuh"

#include "xolotl/models/deepseek41/attn_index.hpp"
#include "xolotl/models/deepseek41/prefill_index.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace xolotl::models::deepseek41 {
namespace {

// ---- batched prompt entry points: kernels ---------------------------------------------------------------------

namespace wmma = nvcuda::wmma;

constexpr int kGemmM = 64, kGemmN = 64, kGemmK = 32, kGemmLd = kGemmK + 8, kGemmCLd = kGemmN + 4;

// y[T][out] = x . w^T. Block tile 64 tokens x 64 outputs; each warp owns 16 tokens. x is split into three bf16 parts
// (24 bits) so the product keeps fp32 accuracy; the weights are exact bf16.
__global__ void __launch_bounds__(128) gemm_bf16_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                                                        int T, int in, int out, float* __restrict__ y) {
    __shared__ __align__(128) __nv_bfloat16 xh[kGemmM * kGemmLd];
    __shared__ __align__(128) __nv_bfloat16 xl[kGemmM * kGemmLd];
    __shared__ __align__(128) __nv_bfloat16 xm[kGemmM * kGemmLd];
    __shared__ __align__(128) __nv_bfloat16 ws[kGemmN * kGemmLd];
    __shared__ __align__(128) float cs[kGemmM * kGemmCLd];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m0 = blockIdx.y * kGemmM, n0 = blockIdx.x * kGemmN;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) wmma::fill_fragment(acc[u], 0.f);
    for (int k0 = 0; k0 < in; k0 += kGemmK) {
        {
            const int row = tid >> 1, c0 = (tid & 1) * 16;
            const int m = m0 + row;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (m < T) v = *reinterpret_cast<const float4*>(x + (size_t) m * in + k0 + c0 + 4 * q);
                const float f[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const __nv_bfloat16 hi = __float2bfloat16(f[i]);
                    const float r1 = f[i] - __bfloat162float(hi);
                    const __nv_bfloat16 mid = __float2bfloat16(r1);
                    xh[row * kGemmLd + c0 + 4 * q + i] = hi;
                    xm[row * kGemmLd + c0 + 4 * q + i] = mid;
                    xl[row * kGemmLd + c0 + 4 * q + i] = __float2bfloat16(r1 - __bfloat162float(mid));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int idx = tid + 128 * j, row = idx >> 2, c = (idx & 3) * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (n0 + row < out) v = *reinterpret_cast<const uint4*>(w + (size_t) (n0 + row) * in + k0 + c);
            *reinterpret_cast<uint4*>(ws + row * kGemmLd + c) = v;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kGemmK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fh, fm, fl;
            wmma::load_matrix_sync(fh, xh + 16 * warp * kGemmLd + kk, kGemmLd);
            wmma::load_matrix_sync(fm, xm + 16 * warp * kGemmLd + kk, kGemmLd);
            wmma::load_matrix_sync(fl, xl + 16 * warp * kGemmLd + kk, kGemmLd);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fw;
                wmma::load_matrix_sync(fw, ws + 16 * u * kGemmLd + kk, kGemmLd);
                // a fresh accumulator per k16 step, added in fp32, keeps the long sums at fp32 accuracy
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> part;
                wmma::fill_fragment(part, 0.f);
                wmma::mma_sync(part, fl, fw, part);
                wmma::mma_sync(part, fm, fw, part);
                wmma::mma_sync(part, fh, fw, part);
#pragma unroll
                for (int i = 0; i < part.num_elements; ++i) acc[u].x[i] += part.x[i];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int u = 0; u < 4; ++u)
        wmma::store_matrix_sync(cs + 16 * warp * kGemmCLd + 16 * u, acc[u], kGemmCLd, wmma::mem_row_major);
    __syncwarp();
    for (int r = 0; r < 16; ++r) {
        const int m = m0 + 16 * warp + r;
        if (m >= T) break;
        for (int c = lane; c < kGemmN; c += 32)
            if (n0 + c < out) y[(size_t) m * out + n0 + c] = cs[(16 * warp + r) * kGemmCLd + c];
    }
}

// A row of blockDim.x 16-byte words per block.
__global__ void window_copy_kernel(const uint4* __restrict__ ring, uint4* __restrict__ stage, int stage_cap, int64_t p_lo) {
    const int words = blockDim.x;
    const int64_t p = p_lo + blockIdx.x;
    stage[(size_t) (p % stage_cap) * words + threadIdx.x] = ring[(size_t) (p % kWindowSlots) * words + threadIdx.x];
}

__global__ void kv_window_stage_kernel(const float* __restrict__ raw, const float* __restrict__ norm_w,
                                       const int32_t* __restrict__ pos, float eps, const float* __restrict__ freq,
                                       uint8_t* __restrict__ stage, int stage_cap, uint8_t* __restrict__ ring,
                                       int ring_from, bool packed) {
    __shared__ float sh[kLatent];
    __shared__ float red[32];
    const int t = blockIdx.x, c = threadIdx.x;
    const float v = raw[(size_t) t * kLatent + c];
    const float ss = block_sum(v * v, red);
    const float r = 1.0f / sqrtf(ss / kLatent + eps);
    const float y = v * r * norm_w[c];
    sh[c] = y;
    __syncthreads();
    float o = y;
    if (c >= kLatent - kRopeDim) {
        const int p = (c - (kLatent - kRopeDim)) >> 1;
        float x0 = sh[kLatent - kRopeDim + 2 * p], x1 = sh[kLatent - kRopeDim + 2 * p + 1];
        rotate_pair(x0, x1, (float) pos[t], freq[p]);
        o = (c & 1) ? x1 : x0;
    }
    put_win(o, c, stage, (size_t) (pos[t] % stage_cap), packed);
    if (t >= ring_from) put_win(o, c, ring, (size_t) (pos[t] % kWindowSlots), packed);
}

// One block per token; a token closing a group reads its group's rows from the call, or from the carried state for
// the part of the group before the call. Same arithmetic as compress_kernel.
__global__ void compress_batch_kernel(const float* __restrict__ ckv, const float* __restrict__ csc,
                                      const int32_t* __restrict__ pos, int ratio, float eps,
                                      const float* __restrict__ norm_w, const float* __restrict__ freq,
                                      const float* __restrict__ state_kv, const float* __restrict__ state_score,
                                      uint8_t* __restrict__ comp_kv, float* __restrict__ comp_pre,
                                      int32_t* __restrict__ row_of, bool packed) {
    __shared__ float sh[kLatent];
    __shared__ float red[32];
    const int t = blockIdx.x, c = threadIdx.x;
    const int p = pos[t];
    const bool close = (p + 1) % ratio == 0;
    if (c == 0) row_of[t] = close ? p / ratio : kNoRow;
    if (!close) return;
    float kv[2] = {0.f, 0.f}, sc[2] = {0.f, 0.f};
    for (int j = 0; j < ratio; ++j) {
        const int tj = t - (ratio - 1 - j);
        if (tj >= 0) {
            kv[j] = ckv[(size_t) tj * kLatent + c];
            sc[j] = csc ? csc[(size_t) tj * kLatent + c] : 0.f;
        } else {
            kv[j] = state_kv[j * kLatent + c];
            sc[j] = state_score[j * kLatent + c];
        }
    }
    float m = sc[0];
    if (ratio > 1) m = fmaxf(m, sc[1]);
    float den = 0.f, num = 0.f;
    for (int j = 0; j < ratio; ++j) {
        const float e = expf(sc[j] - m);
        den += e;
        num += kv[j] * e;
    }
    const float comp = num / den;
    const float ss = block_sum(comp * comp, red);
    const float y = comp * (1.0f / sqrtf(ss / kLatent + eps)) * norm_w[c];
    comp_pre[(size_t) t * kLatent + c] = y;
    sh[c] = y;
    __syncthreads();
    float o = y;
    if (c >= kLatent - kRopeDim) {
        const int pr = (c - (kLatent - kRopeDim)) >> 1;
        float x0 = sh[kLatent - kRopeDim + 2 * pr], x1 = sh[kLatent - kRopeDim + 2 * pr + 1];
        rotate_pair(x0, x1, (float) (p + 1 - ratio), freq[pr]);
        o = (c & 1) ? x1 : x0;
    }
    put_comp(o, c, comp_kv, (size_t) (p / ratio), packed);
}

// The carried state after the call: the last token of each slot.
__global__ void compress_state_kernel(const float* __restrict__ ckv, const float* __restrict__ csc,
                                      const int32_t* __restrict__ pos, int n_tokens, int ratio,
                                      float* __restrict__ state_kv, float* __restrict__ state_score) {
    const int c = threadIdx.x;
    for (int d = 0; d < ratio; ++d) {
        const int tj = n_tokens - 1 - d;
        if (tj < 0) break;
        const int slot = pos[tj] % ratio;
        state_kv[slot * kLatent + c] = ckv[(size_t) tj * kLatent + c];
        state_score[slot * kLatent + c] = csc ? csc[(size_t) tj * kLatent + c] : 0.f;
    }
}

int device_sms() {
    static std::atomic<int> sms[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64) {
        int n = sms[dev].load(std::memory_order_acquire);
        if (n > 0) return n;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && n > 0) {
            sms[dev].store(n, std::memory_order_release);
            return n;
        }
    }
    return 128;
}

#if XOLOTL_CUDA_CC >= 100
template <int kTok>
void launch_idx_score_tc(dim3 g, cudaStream_t s, const float* iq, const float* iw, const int32_t* pos, int n_tokens,
                         const uint8_t* ik, int n_comp, int ratio, float w_scale, float* scores) {
    constexpr size_t kSmem = tc_smem_bytes<kTok>();
    static_assert(kSmem <= 49152, "MXFP4 indexer smem fits in default 48 KB dynamic shared memory");
    idx_score_tc_kernel<kTok><<<g, kTok * 64, kSmem, s>>>(iq, iw, pos, n_tokens, ik, n_comp, ratio, w_scale, scores);
}

void run_level2_tc(const IndexerArgs& a, const float* iq, const float* iw, const int32_t* pos, int n_tokens,
                   float w_scale, float* scores, cudaStream_t s) {
    const int max_cand = std::min(a.n_comp, std::min(a.cand_blocks, kMaxCandBlocks) * a.block_size);
    const int n_tiles = (max_cand + kTcRows - 1) / kTcRows;
    const int target = std::max(kL2Blocks, (6 * device_sms()) / n_tokens);
    const dim3 g(std::max(1, std::min(n_tiles, target)), n_tokens);
    idx_score_l2_tc_kernel<<<g, kL2Threads, kL2Smem, s>>>(
        iq, iw, pos, a.comp_ik, a.n_comp, a.ratio, a.block_size, a.cand_ids, a.cand_n, w_scale, scores);
    check_launch("idx_score_l2_tc");
    topk_l2_kernel<<<n_tokens, kTopkThreads, 0, s>>>(
        scores, a.n_comp, kTopK, a.out_ids, kTopK, a.out_n, pos, a.ratio, a.block_size, a.cand_ids, a.cand_n);
    check_launch("idx_topk_l2");
}
#endif  // XOLOTL_CUDA_CC >= 100


}  // namespace
}  // namespace xolotl::models::deepseek41
