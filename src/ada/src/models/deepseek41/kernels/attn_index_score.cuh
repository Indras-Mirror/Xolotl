// src/models/deepseek41/kernels/attn_index_score.cuh - the indexer scoring kernels of attn_index.cu: the query
// rotation, the score kernels (generic, tensor-core and two-level) and the block maxima.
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

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace xolotl::models::deepseek41 {
namespace {

// ---- indexer --------------------------------------------------------------------------------------------------

// Rotates the last kRopeDim dims of every query head, then (`round`) rounds the head as an index key, in place.
// Block (token, head), a thread per dim.
__global__ void idx_rope_round_kernel(float* __restrict__ iq, const int32_t* __restrict__ pos, const float* __restrict__ freq,
                                      bool round) {
    const int t = blockIdx.x, c = threadIdx.x;
    float* v = iq + ((size_t) t * kIdxHeads + blockIdx.y) * kIdxDim;
    float o = v[c];
    const float other = __shfl_xor_sync(0xffffffffu, o, 1);
    if (c >= kIdxDim - kRopeDim) {
        float x0 = (c & 1) ? other : o, x1 = (c & 1) ? o : other;
        rotate_pair(x0, x1, (float) pos[t], freq[(c - (kIdxDim - kRopeDim)) >> 1]);
        o = (c & 1) ? x1 : x0;
    }
    v[c] = round ? rows::round_fp4p(o) : o;
}

// Rows any token of the call can see: positions ascend, so the last token sees the most. `cap` bounds the buffers.
__device__ __forceinline__ int eff_rows(const int32_t* pos, int n_tokens, int ratio, int cap) {
    return min(cap, (pos[n_tokens - 1] + 1) / ratio);
}

// score[t][j] over j < n_comp (only rows visible to a token of the call are written);
// -inf where the row is not visible to the token or its block is not a candidate.
template <CacheFormat Format, int Stride = idx_row_bytes(Format)>
__global__ void idx_score_kernel(const float* __restrict__ iq, const float* __restrict__ iw,
                                 const int32_t* __restrict__ pos, const uint8_t* __restrict__ ik, int n_comp,
                                 int ratio, int block_size, const uint8_t* __restrict__ blk_ok, int blk_ld,
                                 float w_scale, float* __restrict__ scores) {
    __shared__ __align__(16) float q[kIdxHeads * kIdxDim];
    __shared__ float w[kIdxHeads];
    const int t = blockIdx.y;
    const int n_eff = eff_rows(pos, gridDim.y, ratio, n_comp);
    if (blockIdx.x * blockDim.x >= n_eff) return;
    for (int i = threadIdx.x; i < kIdxHeads * kIdxDim; i += blockDim.x) q[i] = iq[(size_t) t * kIdxHeads * kIdxDim + i];
    if (threadIdx.x < kIdxHeads) w[threadIdx.x] = iw[t * kIdxHeads + threadIdx.x];
    __syncthreads();
    // the grid is capped, so a block walks the row groups gridDim.x apart
    for (int base = blockIdx.x * blockDim.x; base < n_eff; base += gridDim.x * blockDim.x) {
        const int j = base + threadIdx.x;
        if (j >= n_eff) continue;
        const int nv = (pos[t] + 1) / ratio;
        float* out = scores + (size_t) t * n_comp + j;
        if (j >= nv || (blk_ok && !blk_ok[(size_t) t * blk_ld + j / block_size])) {
            *out = -INFINITY;
            continue;
        }
        float acc[kIdxHeads];
    #pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) acc[h] = 0.f;
        const uint8_t* row = ik + (size_t) j * Stride;
        for (int c = 0; c < kIdxDim / 8; ++c) {
            float k[8];
            if constexpr (Format == CacheFormat::Fp8) {
                // Four groups of eight E2M1 values share one exponent byte.
                rows::fp4p_values<8>(reinterpret_cast<const uint32_t*>(row)[c], row[kIdxDim / 2 + c / 4], k);
            } else {
                const uint4 u = reinterpret_cast<const uint4*>(row)[c];
                const __half2* hp = reinterpret_cast<const __half2*>(&u);
    #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __half22float2(hp[i]);
                    k[2 * i] = f.x;
                    k[2 * i + 1] = f.y;
                }
            }
    #pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                const float4 a = *reinterpret_cast<const float4*>(&q[h * kIdxDim + c * 8]);
                const float4 b = *reinterpret_cast<const float4*>(&q[h * kIdxDim + c * 8 + 4]);
                acc[h] += k[0] * a.x + k[1] * a.y + k[2] * a.z + k[3] * a.w + k[4] * b.x + k[5] * b.y + k[6] * b.z +
                          k[7] * b.w;
            }
        }
        float s = 0.f;
    #pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) s += fmaxf(acc[h], 0.f) * (w[h] * w_scale);
        *out = s;
    }
}

// Block-scaled MXFP4 tensor-core indexer scoring for CacheFormat::Fp8: queries (already rounded to E2M1 with
// power-of-two UE8M0 scales per 32 by idx_rope_round_kernel) are packed once per warp directly into MMA operand
// registers, and the 80-byte FP4p key rows (64 B E2M1 codes + 4 B UE8M0 scales + 12 B pad) stream via 2-stage
// cp.async.cg into conflict-free smem (stride 20 u32) for two m16n8k64.ue8m0 MMAs per 8-key tile.
constexpr int kTcTok = 8, kTcRows = 64, kTcScoreBlocks = 128;
constexpr int kIdxRowWords = kIdxRowBytes / 4;   // 20 u32: [0..15] E2M1 codes, [16] UE8M0 scales, [17..19] pad
constexpr int kIdxRowChunks = kIdxRowBytes / 16; // 5 x 16 B aligned chunks per key row
constexpr int kBsStages = 2;
static_assert(kIdxRowBytes == 80 && kIdxRowBytes % 16 == 0, "index key row is 80 B (5 x 16 B)");
static_assert(kIdxDim == 128, "MXFP4 indexer assumes kIdxDim == 128 (two m16n8k64 steps)");

template <int kTok>
constexpr size_t tc_smem_bytes() {
    return (size_t) kBsStages * kTcRows * kIdxRowBytes + (size_t) kTok * kTcRows * sizeof(float);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void cp_async16_z(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

#if XOLOTL_CUDA_CC >= 100
// c += A (16 heads x 64 dims, E2M1 + UE8M0 scale per 32) * B (64 dims x 8 keys, same format).
// sfa / sfb carry the step's two UE8M0 scale bytes in bits [15:0].
__device__ __forceinline__ void mma16864_mxfp4(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1,
                                               uint32_t sfa, uint32_t sfb) {
    constexpr uint16_t kId = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId), "r"(sfb), "h"(kId), "h"(kId));
}

// Pack 8 scaled floats into 8 consecutive E2M1 nibbles (even index in the low nibble, matching cache_rows.cuh).
__device__ __forceinline__ uint32_t pack_e2m1x8(float4 f0, float4 f1, float inv_s) {
    uint32_t out;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(out)
        : "f"(f0.x * inv_s), "f"(f0.y * inv_s), "f"(f0.z * inv_s), "f"(f0.w * inv_s),
          "f"(f1.x * inv_s), "f"(f1.y * inv_s), "f"(f1.z * inv_s), "f"(f1.w * inv_s));
    return out;
}

// Pack one 32-dim group of a pre-rounded query head across the 4 consecutive lanes `tig = 0..3` of `group = lane >> 2`.
// Returns this lane's 8 E2M1 nibbles and sets `sb` to the group's UE8M0 scale byte (identical across tig 0..3).
__device__ __forceinline__ uint32_t pack_q_group32(const float* q_g32, int tig, uint32_t& sb) {
    const float4 f0 = *reinterpret_cast<const float4*>(q_g32 + tig * 8);
    const float4 f1 = *reinterpret_cast<const float4*>(q_g32 + tig * 8 + 4);
    float a = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    a = fmaxf(a, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    const float s = rows::pow2_ceil(fmaxf(a, 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
    sb = (__float_as_uint(s) >> 23) & 0xffu;
    const float inv_s = sb < 254u ? __uint_as_float((254u - sb) << 23) : 0.f;
    return pack_e2m1x8(f0, f1, inv_s);
}

// Load a warp's 16 query heads [half * 16 .. half * 16 + 15] of `tok_idx` directly into m16n8k64 operand registers.
// `valid` must be warp-uniform.
__device__ __forceinline__ void load_q_mxfp4(const float* iq, int tok_idx, int half, bool valid,
                                             uint32_t a0[4], uint32_t a1[4], uint32_t& sfa0, uint32_t& sfa1) {
    if (!valid) {
        a0[0] = a0[1] = a0[2] = a0[3] = 0u;
        a1[0] = a1[1] = a1[2] = a1[3] = 0u;
        sfa0 = 0x7f7fu;
        sfa1 = 0x7f7fu;
        return;
    }
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const float* q_lo = iq + ((size_t) tok_idx * kIdxHeads + half * 16 + group) * kIdxDim;
    const float* q_hi = q_lo + 8 * kIdxDim;
    uint32_t sb_lo[4], sb_hi[4];
    a0[0] = pack_q_group32(q_lo + 0,  tig, sb_lo[0]);
    a0[1] = pack_q_group32(q_hi + 0,  tig, sb_hi[0]);
    a0[2] = pack_q_group32(q_lo + 32, tig, sb_lo[1]);
    a0[3] = pack_q_group32(q_hi + 32, tig, sb_hi[1]);
    a1[0] = pack_q_group32(q_lo + 64, tig, sb_lo[2]);
    a1[1] = pack_q_group32(q_hi + 64, tig, sb_hi[2]);
    a1[2] = pack_q_group32(q_lo + 96, tig, sb_lo[3]);
    a1[3] = pack_q_group32(q_hi + 96, tig, sb_hi[3]);
    // SFALayout: (lane & 1) == 0 holds row `group`; (lane & 1) == 1 holds row `group + 8`.
    const bool hi = (lane & 1) != 0;
    sfa0 = (hi ? sb_hi[0] : sb_lo[0]) | ((hi ? sb_hi[1] : sb_lo[1]) << 8);
    sfa1 = (hi ? sb_hi[2] : sb_lo[2]) | ((hi ? sb_hi[3] : sb_lo[3]) << 8);
}

template <int kTok>
__global__ void __launch_bounds__(kTok * 64, kTok == 2 ? 6 : kTok == 4 ? 4 : 2)
idx_score_tc_kernel(const float* __restrict__ iq, const float* __restrict__ iw,
                    const int32_t* __restrict__ pos, int n_tokens,
                    const uint8_t* __restrict__ ik, int n_comp, int ratio,
                    float w_scale, float* __restrict__ scores) {
    constexpr int kThreads = kTok * 64;
    extern __shared__ __align__(128) unsigned char tc_smem[];
    uint32_t* Bs = reinterpret_cast<uint32_t*>(tc_smem);
    float* part = reinterpret_cast<float*>(Bs + (size_t) kBsStages * kTcRows * kIdxRowWords);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int tok = warp >> 1;
    const int half = warp & 1;

    const int t0 = blockIdx.y * kTok;
    const int nt = min(kTok, n_tokens - t0);
    const int n_eff = eff_rows(pos, n_tokens, ratio, n_comp);
    if (blockIdx.x * kTcRows >= n_eff) return;

    uint32_t a0[4], a1[4], sfa0, sfa1;
    load_q_mxfp4(iq, t0 + tok, half, tok < nt, a0, a1, sfa0, sfa1);
    const float w0 = tok < nt ? (iw[(t0 + tok) * kIdxHeads + half * 16 + group] * w_scale) : 0.f;
    const float w1 = tok < nt ? (iw[(t0 + tok) * kIdxHeads + half * 16 + group + 8] * w_scale) : 0.f;
    const int nv_tok = (tok < nt) ? ((pos[t0 + tok] + 1) / ratio) : 0;

    auto load_b = [&](int stage_idx, int tile_base) {
        constexpr int kLoadIters = (kTcRows * kIdxRowChunks + kThreads - 1) / kThreads;
        uint8_t* dst = reinterpret_cast<uint8_t*>(Bs + stage_idx * (kTcRows * kIdxRowWords));
#pragma unroll
        for (int u = 0; u < kLoadIters; ++u) {
            const int i = tid + u * kThreads;
            if (i < kTcRows * kIdxRowChunks) {
                const int r = i / kIdxRowChunks;
                const int c = i - r * kIdxRowChunks;
                const int j = tile_base + r;
                const bool ok = j < n_eff;
                cp_async16_z(dst + r * kIdxRowBytes + c * 16,
                             ik + (size_t) (ok ? j : 0) * kIdxRowBytes + c * 16,
                             ok ? 16 : 0);
            }
        }
    };

    const int tile_stride = gridDim.x * kTcRows;
    load_b(0, blockIdx.x * kTcRows);
    cp_commit();
    int stage = 0;

    for (int base = blockIdx.x * kTcRows; base < n_eff; base += tile_stride) {
        const int cur = stage;
        const int nxt = stage ^ 1;
        const int next_base = base + tile_stride;
        if (next_base < n_eff) load_b(nxt, next_base);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        float s_even[8], s_odd[8];
        if (tok < nt) {
            float acc[8][4];
#pragma unroll
            for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;

            const uint32_t* Bcur = Bs + cur * (kTcRows * kIdxRowWords);
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const uint32_t* br = Bcur + (n * 8 + group) * kIdxRowWords;
                const uint32_t sfb = br[16];
                const uint32_t b0 = br[tig];
                const uint32_t b1 = br[4 + tig];
                mma16864_mxfp4(acc[n], a0, b0, b1, sfa0, sfb & 0xffffu);
                const uint32_t b2 = br[8 + tig];
                const uint32_t b3 = br[12 + tig];
                mma16864_mxfp4(acc[n], a1, b2, b3, sfa1, sfb >> 16);
            }

            // In-register ReLU * w_scaled reduction across the 16 heads owned by this warp.
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                float se = fmaxf(acc[n][0], 0.f) * w0 + fmaxf(acc[n][2], 0.f) * w1;
                float so = fmaxf(acc[n][1], 0.f) * w0 + fmaxf(acc[n][3], 0.f) * w1;
                se += __shfl_xor_sync(0xffffffffu, se, 16);
                so += __shfl_xor_sync(0xffffffffu, so, 16);
                se += __shfl_xor_sync(0xffffffffu, se, 8);
                so += __shfl_xor_sync(0xffffffffu, so, 8);
                se += __shfl_xor_sync(0xffffffffu, se, 4);
                so += __shfl_xor_sync(0xffffffffu, so, 4);
                s_even[n] = se;
                s_odd[n] = so;
            }
            if (half == 0 && lane < 4) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    part[tok * kTcRows + n * 8 + lane * 2] = s_even[n];
                    part[tok * kTcRows + n * 8 + lane * 2 + 1] = s_odd[n];
                }
            }
        }
        __syncthreads();
        if (half == 1 && tok < nt && lane < 4) {
            float* out_row = scores + (size_t) (t0 + tok) * n_comp;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int jj0 = n * 8 + lane * 2;
                const int j0 = base + jj0;
                if (j0 < n_eff) out_row[j0] = j0 < nv_tok ? (part[tok * kTcRows + jj0] + s_even[n]) : -INFINITY;
                const int j1 = j0 + 1;
                if (j1 < n_eff) out_row[j1] = j1 < nv_tok ? (part[tok * kTcRows + jj0 + 1] + s_odd[n]) : -INFINITY;
            }
        }
        stage ^= 1;
    }
    cp_wait<0>();
}

// Level-2 (or single-token full when cand_ids == nullptr) tensor-core scorer: scores token blockIdx.y's visible or
// candidate rows into scores[t * n_comp + 0..n_cand), bitwise identical to idx_score_tc_kernel.
constexpr int kL2Threads = 128;  // 4 warps: 2 head-halves x 2 N-halves of 32 keys
constexpr int kL2Blocks = 64;
constexpr size_t kL2Smem = (size_t) kBsStages * kTcRows * kIdxRowBytes + (size_t) kTcRows * sizeof(float);

__global__ void __launch_bounds__(kL2Threads, 6) idx_score_l2_tc_kernel(
    const float* __restrict__ iq, const float* __restrict__ iw, const int32_t* __restrict__ pos,
    const uint8_t* __restrict__ ik, int n_comp, int ratio, int block_size,
    const int32_t* __restrict__ cand_ids, const int32_t* __restrict__ cand_n, float w_scale,
    float* __restrict__ scores) {
    extern __shared__ __align__(128) unsigned char l2_smem[];
    uint32_t* Bs = reinterpret_cast<uint32_t*>(l2_smem);
    float* part = reinterpret_cast<float*>(Bs + (size_t) kBsStages * kTcRows * kIdxRowWords);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int half = warp & 1;
    const int n_half = warp >> 1;  // 0: keys 0..31, 1: keys 32..63
    const int t = blockIdx.y;

    const int nv = min(n_comp, (pos[t] + 1) / ratio);
    const int n_blk = (n_comp + block_size - 1) / block_size;
    const int cn = cand_ids ? cand_n[t] : n_blk;
    const bool all_blks = !cand_ids || cn >= n_blk;
    const int n_cand = all_blks ? nv : (cn * block_size);
    if (blockIdx.x * kTcRows >= n_cand) return;

    const int32_t* cids = cand_ids ? cand_ids + (size_t) t * kMaxCandBlocks : nullptr;
    uint32_t a0[4], a1[4], sfa0, sfa1;
    load_q_mxfp4(iq, t, half, true, a0, a1, sfa0, sfa1);
    const float w0 = iw[t * kIdxHeads + half * 16 + group] * w_scale;
    const float w1 = iw[t * kIdxHeads + half * 16 + group + 8] * w_scale;

    float* out_row = scores + (size_t) t * n_comp;

    auto load_b = [&](int stage_idx, int tile_base) {
        constexpr int kLoadIters = (kTcRows * kIdxRowChunks + kL2Threads - 1) / kL2Threads;
        uint8_t* dst = reinterpret_cast<uint8_t*>(Bs + stage_idx * (kTcRows * kIdxRowWords));
#pragma unroll
        for (int u = 0; u < kLoadIters; ++u) {
            const int i = tid + u * kL2Threads;
            if (i < kTcRows * kIdxRowChunks) {
                const int r = i / kIdxRowChunks;
                const int c = i - r * kIdxRowChunks;
                const int ci = tile_base + r;
                int j = -1;
                if (ci < n_cand) j = all_blks ? ci : (cids[ci / block_size] * block_size + (ci % block_size));
                const bool ok = (j >= 0 && j < nv);
                cp_async16_z(dst + r * kIdxRowBytes + c * 16,
                             ik + (size_t) (ok ? j : 0) * kIdxRowBytes + c * 16,
                             ok ? 16 : 0);
            }
        }
    };

    const int tile_stride = gridDim.x * kTcRows;
    load_b(0, blockIdx.x * kTcRows);
    cp_commit();
    int stage = 0;

    for (int base = blockIdx.x * kTcRows; base < n_cand; base += tile_stride) {
        const int cur = stage;
        const int nxt = stage ^ 1;
        const int next_base = base + tile_stride;
        if (next_base < n_cand) load_b(nxt, next_base);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;

        const int n_base = n_half * 32;
        const uint32_t* Bcur = Bs + cur * (kTcRows * kIdxRowWords);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const uint32_t* br = Bcur + (n_base + n * 8 + group) * kIdxRowWords;
            const uint32_t sfb = br[16];
            const uint32_t b0 = br[tig];
            const uint32_t b1 = br[4 + tig];
            mma16864_mxfp4(acc[n], a0, b0, b1, sfa0, sfb & 0xffffu);
            const uint32_t b2 = br[8 + tig];
            const uint32_t b3 = br[12 + tig];
            mma16864_mxfp4(acc[n], a1, b2, b3, sfa1, sfb >> 16);
        }

        float s_even[4], s_odd[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            float se = fmaxf(acc[n][0], 0.f) * w0 + fmaxf(acc[n][2], 0.f) * w1;
            float so = fmaxf(acc[n][1], 0.f) * w0 + fmaxf(acc[n][3], 0.f) * w1;
            se += __shfl_xor_sync(0xffffffffu, se, 16);
            so += __shfl_xor_sync(0xffffffffu, so, 16);
            se += __shfl_xor_sync(0xffffffffu, se, 8);
            so += __shfl_xor_sync(0xffffffffu, so, 8);
            se += __shfl_xor_sync(0xffffffffu, se, 4);
            so += __shfl_xor_sync(0xffffffffu, so, 4);
            s_even[n] = se;
            s_odd[n] = so;
        }
        if (half == 0 && lane < 4) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                part[n_base + n * 8 + lane * 2] = s_even[n];
                part[n_base + n * 8 + lane * 2 + 1] = s_odd[n];
            }
        }
        __syncthreads();
        if (half == 1 && lane < 4) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int jj0 = n_base + n * 8 + lane * 2;
                const int ci0 = base + jj0;
                if (ci0 < n_cand) {
                    const int j0 = all_blks ? ci0 : (cids[ci0 / block_size] * block_size + (ci0 % block_size));
                    out_row[ci0] = (j0 >= 0 && j0 < nv) ? (part[jj0] + s_even[n]) : -INFINITY;
                }
                const int ci1 = ci0 + 1;
                if (ci1 < n_cand) {
                    const int j1 = all_blks ? ci1 : (cids[ci1 / block_size] * block_size + (ci1 % block_size));
                    out_row[ci1] = (j1 >= 0 && j1 < nv) ? (part[jj0 + 1] + s_odd[n]) : -INFINITY;
                }
            }
        }
        stage ^= 1;
    }
    cp_wait<0>();
}
#endif  // XOLOTL_CUDA_CC >= 100

// Best score per block, plus 1e30 on the block holding the newest visible row.
__global__ void block_max_kernel(const float* __restrict__ scores, const int32_t* __restrict__ pos, int n_comp,
                                 int ratio, int block_size, float* __restrict__ bscore) {
    const int t = blockIdx.y;
    const int n_blk = (n_comp + block_size - 1) / block_size;
    const int n_eff = eff_rows(pos, gridDim.y, ratio, n_comp);
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= (n_eff + block_size - 1) / block_size) return;
    float m = -INFINITY;
    for (int j = b * block_size; j < min(n_eff, (b + 1) * block_size); ++j) m = fmaxf(m, scores[(size_t) t * n_comp + j]);
    const int nv = (pos[t] + 1) / ratio;
    if (nv > 0 && (nv - 1) / block_size == b) m += 1e30f;
    bscore[(size_t) t * n_blk + b] = m;
}

__global__ void mark_blocks_kernel(const int32_t* __restrict__ cand, const int32_t* __restrict__ cand_n, int n_blk,
                                   const int32_t* __restrict__ pos, int n_comp, int ratio, int block_size,
                                   uint8_t* __restrict__ ok) {
    const int t = blockIdx.x;
    const int n_eff = (eff_rows(pos, gridDim.x, ratio, n_comp) + block_size - 1) / block_size;
    for (int i = threadIdx.x; i < n_eff; i += blockDim.x) ok[(size_t) t * n_blk + i] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < cand_n[t]; i += blockDim.x) {
        const int b = cand[(size_t) t * kMaxCandBlocks + i];
        if (b >= 0 && b < n_eff) ok[(size_t) t * n_blk + b] = 1;
    }
}

}  // namespace
}  // namespace xolotl::models::deepseek41
