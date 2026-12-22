// src/models/deepseek41/kernels/attn_index_window.cuh - the window and compressor kernels of attn_index.cu: the bf16
// gemv, the cache-row writers, the window ring and the KV compressor with its index key.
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

#include "xolotl/models/deepseek41/attn_index.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace xolotl::models::deepseek41 {
namespace {

// ---- gemv -----------------------------------------------------------------------------------------------------

constexpr int kGemvWarps = 4;   // warps per block
constexpr int kGemvAhead = 4;   // weight chunks a lane loads before it sums them

// Stage: output `row` of token `t`, one warp. Lane l sums the 8-wide chunks l, l + 32, ... in order and the warp then
// sums the lanes, so a (row, token) pair has the same sum whichever warp computes it.
__device__ __forceinline__ void gemv_bf16_row(const uint16_t* __restrict__ w, const float* __restrict__ x, int in,
                                              int out, int row, int t, float* __restrict__ y) {
    const int lane = threadIdx.x & 31, n8 = in / 8;
    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t) row * in);
    const float* xt = x + (size_t) t * in;
    float acc = 0.f;
    for (int c0 = lane; c0 < n8; c0 += 32 * kGemvAhead) {
        uint4 q[kGemvAhead];
        float4 a[kGemvAhead], b[kGemvAhead];
#pragma unroll
        for (int k = 0; k < kGemvAhead; ++k) {
            const int c = c0 + 32 * k;
            if (c < n8) {
                q[k] = wr[c];
                a[k] = *reinterpret_cast<const float4*>(xt + c * 8);
                b[k] = *reinterpret_cast<const float4*>(xt + c * 8 + 4);
            }
        }
#pragma unroll
        for (int k = 0; k < kGemvAhead; ++k) {
            if (c0 + 32 * k >= n8) break;
            const uint32_t u[4] = {q[k].x, q[k].y, q[k].z, q[k].w};
            float wf[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wf[2 * i] = __uint_as_float(u[i] << 16);
                wf[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
            }
            acc += wf[0] * a[k].x + wf[1] * a[k].y + wf[2] * a[k].z + wf[3] * a[k].w + wf[4] * b[k].x +
                   wf[5] * b[k].y + wf[6] * b[k].z + wf[7] * b[k].w;
        }
    }
    const float s = warp_sum(acc);
    if (lane == 0) y[(size_t) t * out + row] = s;
}

// A warp per (output row, token): the tokens of a row run on neighbouring warps and share its weight reads in cache.
__global__ void __launch_bounds__(32 * kGemvWarps)
gemv_bf16_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x, int n_tokens, int in, int out,
                 float* __restrict__ y) {
    const int g = blockIdx.x * kGemvWarps + (threadIdx.x >> 5);
    const int row = g / n_tokens;
    if (row >= out) return;
    gemv_bf16_row(w, x, in, out, row, g - row * n_tokens, y);
}

inline cudaStream_t as_stream(void* s) { return static_cast<cudaStream_t>(s); }

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// ---- cache rows -----------------------------------------------------------------------------------------------

// Value c of row r in the cache format: packed (a full warp per group, cache_rows.cuh) or fp16 as it is.
__device__ __forceinline__ void put_win(float o, int c, uint8_t* rows0, size_t r, bool packed) {
    if (packed) rows::put_fp8(o, c, kLatent, rows0 + r * kWinRowBytes);
    else reinterpret_cast<__half*>(rows0)[r * kLatent + c] = __float2half(o);
}
__device__ __forceinline__ void put_comp(float o, int c, uint8_t* rows0, size_t r, bool packed) {
    if (packed) rows::put_fp4(o, c, kLatent, rows0 + r * kCompRowBytes);
    else reinterpret_cast<__half*>(rows0)[r * kLatent + c] = __float2half(o);
}
__device__ __forceinline__ void put_idx(float o, int c, uint8_t* rows0, size_t r, bool packed) {
    if (!packed) {
        reinterpret_cast<__half*>(rows0)[r * kIdxDim + c] = __float2half(o);
        return;
    }
    uint8_t* dst = rows0 + r * kIdxRowBytes;
    rows::put_fp4p(o, c, kIdxDim, dst);
    if (c < kIdxRowBytes - kIdxDim / 2 - kIdxDim / 32) dst[kIdxDim / 2 + kIdxDim / 32 + c] = 0;   // the padding
}

// ---- window ring ----------------------------------------------------------------------------------------------

__device__ __forceinline__ void kv_window_row(const float* __restrict__ raw, const float* __restrict__ norm_w,
                                              int32_t p, float eps, const float* __restrict__ freq,
                                              float* __restrict__ kv_out, uint8_t* __restrict__ ring, bool packed) {
    __shared__ float sh[kLatent];
    __shared__ float red[32];
    const int c = threadIdx.x;
    const float v = raw[c];
    const float ss = block_sum(v * v, red);
    const float r = 1.0f / sqrtf(ss / kLatent + eps);
    const float y = v * r * norm_w[c];
    sh[c] = y;
    __syncthreads();
    float o = y;
    if (c >= kLatent - kRopeDim) {
        const int pair = (c - (kLatent - kRopeDim)) >> 1;
        float x0 = sh[kLatent - kRopeDim + 2 * pair], x1 = sh[kLatent - kRopeDim + 2 * pair + 1];
        rotate_pair(x0, x1, (float) p, freq[pair]);
        o = (c & 1) ? x1 : x0;
    }
    if (kv_out) kv_out[c] = o;
    put_win(o, c, ring, (size_t) (p % kWindowSlots), packed);
}

__global__ void kv_window_kernel(const float* __restrict__ raw, const float* __restrict__ norm_w,
                                 const int32_t* __restrict__ pos, float eps, const float* __restrict__ freq,
                                 float* __restrict__ kv_out, uint8_t* __restrict__ ring, bool packed) {
    const int t = blockIdx.x;
    kv_window_row(raw + (size_t) t * kLatent, norm_w, pos[t], eps, freq,
                  kv_out ? kv_out + (size_t) t * kLatent : nullptr, ring, packed);
}

__global__ void kv_window_batch_kernel(const float* __restrict__ raw, const float* __restrict__ norm_w,
                                       const int32_t* __restrict__ pos, float eps, const float* __restrict__ freq,
                                       KvWindowBatch batch, bool packed) {
    const int t = blockIdx.x;
    kv_window_row(raw + (size_t) t * kLatent, norm_w, pos[t], eps, freq, nullptr, batch.ring[batch.row_seg[t]], packed);
}

// ---- compressor -----------------------------------------------------------------------------------------------

// One block, 512 threads (a channel each); tokens run in order so a group closed inside the call sees the rows of
// the call and of earlier calls alike.
__global__ void compress_kernel(const float* __restrict__ ckv, const float* __restrict__ csc,
                                const int32_t* __restrict__ pos, int n_tokens, int ratio, float eps,
                                const float* __restrict__ norm_w, const float* __restrict__ freq,
                                float* __restrict__ state_kv, float* __restrict__ state_score,
                                uint8_t* __restrict__ comp_kv, float* __restrict__ comp_pre,
                                int32_t* __restrict__ row_of, bool packed) {
    __shared__ float sh[kLatent];
    __shared__ float red[32];
    const int c = threadIdx.x;
    float kv[2], sc[2];
    kv[0] = state_kv[c];
    sc[0] = state_score[c];
    kv[1] = ratio > 1 ? state_kv[kLatent + c] : 0.f;
    sc[1] = ratio > 1 ? state_score[kLatent + c] : 0.f;
    for (int t = 0; t < n_tokens; ++t) {
        const int p = pos[t];
        const int slot = p % ratio;
        const float nkv = ckv[(size_t) t * kLatent + c];
        const float nsc = csc ? csc[(size_t) t * kLatent + c] : 0.f;
        if (slot == 0) { kv[0] = nkv; sc[0] = nsc; } else { kv[1] = nkv; sc[1] = nsc; }
        const bool close = (p + 1) % ratio == 0;
        if (c == 0) row_of[t] = close ? p / ratio : kNoRow;
        if (!close) continue;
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
        __syncthreads();
    }
    state_kv[c] = kv[0];
    state_score[c] = sc[0];
    if (ratio > 1) {
        state_kv[kLatent + c] = kv[1];
        state_score[kLatent + c] = sc[1];
    }
}

constexpr int kKeyBlocks = 8;                     // a cluster per token
constexpr int kKeyRows = kIdxDim / kKeyBlocks;     // rows of the key per block, a warp each

// Stage: row `o` of the key's projection, one warp; lane l sums the inputs l, l + 32, ... in order.
__device__ __forceinline__ float index_key_row(const uint16_t* __restrict__ w, const float* x, int o) {
    const int lane = threadIdx.x & 31;
    uint16_t q[kLatent / 32];
#pragma unroll
    for (int k = 0; k < kLatent / 32; ++k) q[k] = w[(size_t) o * kLatent + lane + 32 * k];
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < kLatent / 32; ++k) acc += bf16_to_f32(q[k]) * x[lane + 32 * k];
    return warp_sum(acc);
}

#if XOLOTL_CUDA_CC >= 90
// Index key of a closed group: rms_norm(w_idx_k . comp) * norm_w, rotated at the group's first position. A cluster
// of kKeyBlocks blocks per token splits the projection's rows; block 0 gathers them and finishes the key.
__global__ void __cluster_dims__(kKeyBlocks, 1, 1) __launch_bounds__(32 * kKeyRows)
index_key_kernel(const float* __restrict__ comp_pre, const int32_t* __restrict__ row_of,
                 const int32_t* __restrict__ pos, int ratio, float eps,
                 const uint16_t* __restrict__ w, const float* __restrict__ norm_w,
                 const float* __restrict__ freq, uint8_t* __restrict__ comp_ik, bool packed) {
    const int t = blockIdx.y;
    const int row = row_of[t];
    if (row < 0) return;   // the whole cluster: it is one token's
    cg::cluster_group cl = cg::this_cluster();
    const int rank = (int) cl.block_rank();
    __shared__ float x[kLatent];
    __shared__ float part[kKeyRows];
    __shared__ float y[kIdxDim];
    __shared__ float red[32];
    for (int i = threadIdx.x; i < kLatent; i += blockDim.x) x[i] = comp_pre[(size_t) t * kLatent + i];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const float p = index_key_row(w, x, rank * kKeyRows + warp);
    if ((threadIdx.x & 31) == 0) part[warp] = p;
    cl.sync();
    if (rank == 0 && threadIdx.x < kIdxDim) y[threadIdx.x] = cl.map_shared_rank(part, threadIdx.x / kKeyRows)[threadIdx.x % kKeyRows];
    cl.sync();   // the other blocks' rows are read: they may go
    if (rank != 0) return;
    const float v = threadIdx.x < kIdxDim ? y[threadIdx.x] : 0.f;
    const float ss = block_sum(v * v, red);   // the threads past the key add zeros
    const float r = 1.0f / sqrtf(ss / kIdxDim + eps);
    if (threadIdx.x < kIdxDim) y[threadIdx.x] = v * r * norm_w[threadIdx.x];
    __syncthreads();
    if (threadIdx.x < kIdxDim) {
        const int c = threadIdx.x;
        float o = y[c];
        if (c >= kIdxDim - kRopeDim) {
            const int p = (c - (kIdxDim - kRopeDim)) >> 1;
            float x0 = y[kIdxDim - kRopeDim + 2 * p], x1 = y[kIdxDim - kRopeDim + 2 * p + 1];
            rotate_pair(x0, x1, (float) (pos[t] + 1 - ratio), freq[p]);
            o = (c & 1) ? x1 : x0;
        }
        put_idx(o, c, comp_ik, (size_t) row, packed);
    }
}
#else
// Non-cluster fallback (sm_89): one block per token loops over kKeyBlocks row groups.
__global__ void __launch_bounds__(32 * kKeyRows)
index_key_kernel(const float* __restrict__ comp_pre, const int32_t* __restrict__ row_of,
                 const int32_t* __restrict__ pos, int ratio, float eps,
                 const uint16_t* __restrict__ w, const float* __restrict__ norm_w,
                 const float* __restrict__ freq, uint8_t* __restrict__ comp_ik, bool packed) {
    const int t = blockIdx.x;
    const int row = row_of[t];
    if (row < 0) return;
    __shared__ float x[kLatent];
    __shared__ float y[kIdxDim];
    __shared__ float red[32];
    for (int i = threadIdx.x; i < kLatent; i += blockDim.x) x[i] = comp_pre[(size_t) t * kLatent + i];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    for (int rank = 0; rank < kKeyBlocks; ++rank) {
        const float p = index_key_row(w, x, rank * kKeyRows + warp);
        if ((threadIdx.x & 31) == 0) y[rank * kKeyRows + warp] = p;
    }
    __syncthreads();
    const float v = threadIdx.x < kIdxDim ? y[threadIdx.x] : 0.f;
    const float ss = block_sum(v * v, red);
    const float r = 1.0f / sqrtf(ss / kIdxDim + eps);
    if (threadIdx.x < kIdxDim) y[threadIdx.x] = v * r * norm_w[threadIdx.x];
    __syncthreads();
    if (threadIdx.x < kIdxDim) {
        const int c = threadIdx.x;
        float o = y[c];
        if (c >= kIdxDim - kRopeDim) {
            const int p = (c - (kIdxDim - kRopeDim)) >> 1;
            float x0 = y[kIdxDim - kRopeDim + 2 * p], x1 = y[kIdxDim - kRopeDim + 2 * p + 1];
            rotate_pair(x0, x1, (float) (pos[t] + 1 - ratio), freq[p]);
            o = (c & 1) ? x1 : x0;
        }
        put_idx(o, c, comp_ik, (size_t) row, packed);
    }
}
#endif

}  // namespace
}  // namespace xolotl::models::deepseek41
