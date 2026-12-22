// Sparse MQA with an attention sink, the inverse RoPE of its output, and the RoPE tables: adapted from the
// DeepSeek-V4.1 attention graph (build_attention41) and ggml's rope_ext / rope_ext_back in the llama.cpp
// DeepSeek-V4.1 support.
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
#include "xolotl/models/deepseek41/attn.hpp"
#include "xolotl/models/deepseek41/attn_index.hpp"
#include "xolotl/kernels/mqa_chunk.cuh"
#include "cache_rows.cuh"
#include "mqa_tc_helpers.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>

namespace xolotl::models::deepseek41 {

// ---- RoPE tables ------------------------------------------------------------------------------------------------

namespace {

float yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * std::log((float) n_ctx_orig / (n_rot * 2.0f * 3.14159265358979323846f)) / (2.0f * std::log(base));
}

}  // namespace

RopeTable make_rope_table(float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast,
                          float beta_slow, int n_ctx_orig) {
    constexpr int n_dims = kAttnRopeDim;
    const float lo = std::max(0.0f, std::floor(yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base)));
    const float hi = std::min((float) (n_dims - 1), std::ceil(yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base)));
    const float theta_scale = std::pow(freq_base, -2.0f / n_dims);
    RopeTable t{};
    float extrap = 1.0f;
    for (int i = 0; i < n_dims / 2; ++i) {
        float step = freq_scale * extrap;
        if (ext_factor != 0.0f) {
            const float y = ((float) i - lo) / std::max(0.001f, hi - lo);
            const float ramp = (1.0f - std::min(1.0f, std::max(0.0f, y))) * ext_factor;
            step = step * (1.0f - ramp) + extrap * ramp;
        }
        t.step[i] = step;
        extrap *= theta_scale;
    }
    t.mscale = attn_factor;
    if (ext_factor != 0.0f) t.mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);
    return t;
}

RopeTable rope_table_window() { return make_rope_table(10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0); }

RopeTable rope_table_compressed(float freq_base, float factor, float beta_fast, float beta_slow, int n_ctx_orig) {
    const float freq_scale = 1.0f / factor;
    // the YaRN magnitude correction is cancelled, as the model's reference applies none
    const float attn_factor = 1.0f / (1.0f + 0.1f * std::log(1.0f / freq_scale));
    return make_rope_table(freq_base, freq_scale, 1.0f, attn_factor, beta_fast, beta_slow, n_ctx_orig);
}

namespace {

constexpr int kBlockThreads = 256;

__device__ __forceinline__ void rotate_pair(float& x0, float& x1, float pos, float step, float mscale, bool inverse) {
    float s, c;
    sincosf(pos * step, &s, &c);
    c *= mscale;
    s *= mscale;
    if (inverse) s = -s;
    const float a = x0 * c - x1 * s;
    const float b = x0 * s + x1 * c;
    x0 = a;
    x1 = b;
}

// One warp per row: the rope pairs of the last 64 dims.
__global__ void rope_rows_kernel(float* rows, int n_rows, int row_stride, int rows_per_pos, const int32_t* pos,
                                 RopeTable rope, bool inverse) {
    const int row = blockIdx.x;
    const int i = threadIdx.x;  // pair
    if (row >= n_rows || i >= kAttnRopeDim / 2) return;
    float* p = rows + (size_t) row * row_stride + (row_stride - kAttnRopeDim) + 2 * i;
    float x0 = p[0], x1 = p[1];
    rotate_pair(x0, x1, (float) pos[row / rows_per_pos], rope.step[i], rope.mscale, inverse);
    p[0] = x0;
    p[1] = x1;
}

// ---- partial attention: one block per (chunk of 64 keys, group of HB heads, token) ---------------------------

// How a row type is read (mqa_chunk.cuh): Raw4 values 4i..4i+3 (i < 128) and Raw2 values 2i, 2i+1 (i < 256) as loaded, with
// their scale where the row has one; converted to float at use.
namespace mqa = xolotl::kernels::mqa;
using mqa::NoScales;
static_assert(mqa::kChunk == kAttnChunk && mqa::kLatent == kAttnHeadDim && mqa::kThreads == kBlockThreads, "the shared chunk stage");
struct RowF32 {
    using Raw4 = float4;
    using Raw2 = float2;
    using Scales = NoScales;
    static __device__ __forceinline__ Scales scales(const uint8_t*) { return {}; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, const Scales&, int, float k[4]) { cvt4(v, k); }
    static constexpr int kRowBytes = kAttnHeadDim * 4;
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) { return reinterpret_cast<const float4*>(r)[i]; }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) { return reinterpret_cast<const float2*>(r)[i]; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, float k[4]) { k[0] = v.x; k[1] = v.y; k[2] = v.z; k[3] = v.w; }
    static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) { k[0] = v.x; k[1] = v.y; }
};
struct RowF16 {
    using Raw4 = uint2;
    using Raw2 = uint32_t;
    using Scales = NoScales;
    static __device__ __forceinline__ Scales scales(const uint8_t*) { return {}; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, const Scales&, int, float k[4]) { cvt4(v, k); }
    static constexpr int kRowBytes = kAttnHeadDim * 2;
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) { return reinterpret_cast<const uint2*>(r)[i]; }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) { return reinterpret_cast<const uint32_t*>(r)[i]; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, float k[4]) {
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        k[0] = a.x; k[1] = a.y; k[2] = b.x; k[3] = b.y;
    }
    static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v));
        k[0] = f.x; k[1] = f.y;
    }
};
// ---- Split-K FP16 Tensor Core chunk (16 heads x 64 keys in 4x16 sub-chunks) ----
using mqa_tc::e4m3x2_to_h2;
using mqa_tc::fp4x8_to_h8;
using mqa_tc::ldsm4;
using mqa_tc::ldsm4t;
using mqa_tc::mma16816_hacc;

constexpr int kTcHeads = 16;
constexpr int kTcTile = 16;
constexpr int kTcLd = kAttnHeadDim + 8;   // 520 halves (zero bank conflicts for ldmatrix)
constexpr int kTcPLd = kTcTile + 8;       // 24 halves (48 bytes = 16-byte aligned, zero bank conflicts)

// Single-read Split-K TC chunk: loads each FP8/FP4/F16 KV row once into FP16 smem, runs FP16-accumulating MMA
// (flushed to FP32 every 32 dims for QK^T and every 16 keys for PV) with online softmax across 4x16 sub-chunks.
template <bool kPacked>
__device__ __forceinline__ void mqa_tc_chunk(bool kWindow, const uint8_t* base, const float* q_ptr, float scale,
                                             const int* rowid, float* mlp0, size_t ml_head, float* o0, size_t o_head) {
    __shared__ alignas(128) uint16_t qh[kTcHeads * kTcLd];
    __shared__ alignas(128) uint16_t ks[kTcTile * kTcLd];
    __shared__ alignas(128) uint16_t ph[kTcHeads * kTcPLd];
    __shared__ float sp[4 * kTcHeads * kTcTile];
    __shared__ float alpha_s[kTcHeads];
    __shared__ int row_ok[kTcTile];

    const int tid = (int) threadIdx.x;
    const int w = tid >> 5, lane = tid & 31;
    const int id = lane >> 3, r8 = lane & 7;
    const int cp = w & 1;       // 0..1: 8 keys/warp in QK^T
    const int kh = w >> 1;      // 0..3: 128 dims/warp in QK^T
    const int dq = w;           // 0..7: 64 output dims/warp in PV
    const int c_load = tid >> 4, l16 = tid & 15;   // 16 threads per key row

    // Load scaled Q [16, 512] -> FP16 smem (8 float4/thread).
    const float4* qg4 = reinterpret_cast<const float4*>(q_ptr);
#pragma unroll
    for (int i = tid; i < kTcHeads * (kAttnHeadDim / 4); i += kBlockThreads) {
        const float4 v = qg4[i];
        const __half2 h01 = __floats2half2_rn(v.x * scale, v.y * scale);
        const __half2 h23 = __floats2half2_rn(v.z * scale, v.w * scale);
        const int h = i >> 7, e4 = i & 127;
        *reinterpret_cast<uint2*>(qh + h * kTcLd + e4 * 4) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }

    // Half-warp online softmax state: lanes 0..15 own head 2*w, lanes 16..31 own head 2*w + 1.
    const int h_sm = w * 2 + (lane >> 4), k16 = lane & 15;
    float m_reg = -INFINITY, l_reg = 0.f;

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

#pragma unroll 1
    for (int sub = 0; sub < kAttnChunk / kTcTile; ++sub) {
        const int r = rowid[sub * kTcTile + c_load];
        const bool any_sub = __syncthreads_or(r >= 0);
        if (!any_sub) continue;

        if (l16 == 0) row_ok[c_load] = r >= 0 ? 1 : 0;
        uint16_t* dst = ks + c_load * kTcLd + l16 * 32;
        if constexpr (kPacked) {
            if (r >= 0) {
                if (kWindow) {
                    const uint8_t* row = base + (size_t) r * kWinRowBytes;
                    const uint4 u0 = reinterpret_cast<const uint4*>(row)[l16 * 2];
                    const uint4 u1 = reinterpret_cast<const uint4*>(row)[l16 * 2 + 1];
                    const __half2 hs = __float2half2_rn(rows::ue8m0_value(row[kLatent + l16]));
                    *reinterpret_cast<uint4*>(dst) = make_uint4(
                        e4m3x2_to_h2(u0.x & 0xffffu, hs), e4m3x2_to_h2(u0.x >> 16, hs),
                        e4m3x2_to_h2(u0.y & 0xffffu, hs), e4m3x2_to_h2(u0.y >> 16, hs));
                    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(
                        e4m3x2_to_h2(u0.z & 0xffffu, hs), e4m3x2_to_h2(u0.z >> 16, hs),
                        e4m3x2_to_h2(u0.w & 0xffffu, hs), e4m3x2_to_h2(u0.w >> 16, hs));
                    *reinterpret_cast<uint4*>(dst + 16) = make_uint4(
                        e4m3x2_to_h2(u1.x & 0xffffu, hs), e4m3x2_to_h2(u1.x >> 16, hs),
                        e4m3x2_to_h2(u1.y & 0xffffu, hs), e4m3x2_to_h2(u1.y >> 16, hs));
                    *reinterpret_cast<uint4*>(dst + 24) = make_uint4(
                        e4m3x2_to_h2(u1.z & 0xffffu, hs), e4m3x2_to_h2(u1.z >> 16, hs),
                        e4m3x2_to_h2(u1.w & 0xffffu, hs), e4m3x2_to_h2(u1.w >> 16, hs));
                } else {
                    const uint8_t* row = base + (size_t) r * kCompRowBytes;
                    const uint4 q = reinterpret_cast<const uint4*>(row)[l16];
                    const uint16_t sc16 = reinterpret_cast<const uint16_t*>(row + kLatent / 2)[l16];
                    const __half2 hs0 =
                        __half2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc16 & 0xffu), __NV_E4M3)));
                    const __half2 hs1 =
                        __half2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc16 >> 8), __NV_E4M3)));
                    *reinterpret_cast<uint4*>(dst) = fp4x8_to_h8(q.x, hs0);
                    *reinterpret_cast<uint4*>(dst + 8) = fp4x8_to_h8(q.y, hs0);
                    *reinterpret_cast<uint4*>(dst + 16) = fp4x8_to_h8(q.z, hs1);
                    *reinterpret_cast<uint4*>(dst + 24) = fp4x8_to_h8(q.w, hs1);
                }
            } else {
                const uint4 z = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst) = z;
                *reinterpret_cast<uint4*>(dst + 8) = z;
                *reinterpret_cast<uint4*>(dst + 16) = z;
                *reinterpret_cast<uint4*>(dst + 24) = z;
            }
        } else {
            if (r >= 0) {
                const uint4* src = reinterpret_cast<const uint4*>(base + (size_t) r * kAttnHeadDim * 2) + l16 * 4;
                *reinterpret_cast<uint4*>(dst) = src[0];
                *reinterpret_cast<uint4*>(dst + 8) = src[1];
                *reinterpret_cast<uint4*>(dst + 16) = src[2];
                *reinterpret_cast<uint4*>(dst + 24) = src[3];
            } else {
                const uint4 z = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst) = z;
                *reinterpret_cast<uint4*>(dst + 8) = z;
                *reinterpret_cast<uint4*>(dst + 16) = z;
                *reinterpret_cast<uint4*>(dst + 24) = z;
            }
        }
        __syncthreads();

        // S = Q K^T (4 K-quarters x 2 key-halves across 8 warps; FP16-accumulating MMA flushed every 32 dims).
        {
            float cf[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int kb = kh * 128 + kk * 32;
                uint32_t b[4], ah0[4], ah1[4];
                ldsm4(b, ks + (cp * 8 + r8) * kTcLd + kb + id * 8);
                ldsm4(ah0, qh + ((id & 1) * 8 + r8) * kTcLd + kb + (id >> 1) * 8);
                ldsm4(ah1, qh + ((id & 1) * 8 + r8) * kTcLd + kb + 16 + (id >> 1) * 8);
                uint32_t ch[2] = {0u, 0u};
                mma16816_hacc(ch, ah0, b[0], b[1]);
                mma16816_hacc(ch, ah1, b[2], b[3]);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&ch[0]));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&ch[1]));
                cf[0] += f0.x; cf[1] += f0.y; cf[2] += f1.x; cf[3] += f1.y;
            }
            const int row = lane >> 2;
            const int col = cp * 8 + (lane & 3) * 2;
            sp[(kh * kTcHeads + row) * kTcTile + col] = cf[0];
            sp[(kh * kTcHeads + row) * kTcTile + col + 1] = cf[1];
            sp[(kh * kTcHeads + row + 8) * kTcTile + col] = cf[2];
            sp[(kh * kTcHeads + row + 8) * kTcTile + col + 1] = cf[3];
        }
        __syncthreads();

        // Online softmax: 16 heads x 16 keys across all 256 threads in parallel (half-warp per head).
        {
            const bool valid = row_ok[k16] != 0;
            const float sc = valid ? ((sp[h_sm * kTcTile + k16] + sp[(kTcHeads + h_sm) * kTcTile + k16]) +
                                      (sp[(2 * kTcHeads + h_sm) * kTcTile + k16] +
                                       sp[(3 * kTcHeads + h_sm) * kTcTile + k16]))
                                   : -INFINITY;
            float mx = sc;
#pragma unroll
            for (int o = 8; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float nm = fmaxf(m_reg, mx);
            const float alpha = m_reg == -INFINITY ? 0.f : __expf(m_reg - nm);
            const float p = valid ? __expf(sc - nm) : 0.f;
            float sum = p;
#pragma unroll
            for (int o = 8; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            l_reg = l_reg * alpha + sum;
            m_reg = nm;
            ph[h_sm * kTcPLd + k16] = __half_as_ushort(__float2half_rn(p));
            if (k16 == 0) alpha_s[h_sm] = alpha;
        }
        __syncthreads();

        // O = O * alpha + P V (8 warps x 64 dims, k = 16 single step).
        {
            const float a0 = alpha_s[lane >> 2], a1 = alpha_s[(lane >> 2) + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] *= a0; acc[j][1] *= a0;
                acc[j][2] *= a1; acc[j][3] *= a1;
            }
            uint32_t ah[4];
            ldsm4(ah, ph + ((id & 1) * 8 + r8) * kTcPLd + (id >> 1) * 8);
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                uint32_t b[4];
                ldsm4t(b, ks + ((id & 1) * 8 + r8) * kTcLd + dq * 64 + jj * 16 + (id >> 1) * 8);
                uint32_t d0[2] = {0u, 0u}, d1[2] = {0u, 0u};
                mma16816_hacc(d0, ah, b[0], b[1]);
                mma16816_hacc(d1, ah, b[2], b[3]);
                const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&d0[0]));
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&d0[1]));
                acc[2 * jj][0] += f00.x; acc[2 * jj][1] += f00.y;
                acc[2 * jj][2] += f01.x; acc[2 * jj][3] += f01.y;
                const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&d1[0]));
                const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&d1[1]));
                acc[2 * jj + 1][0] += f10.x; acc[2 * jj + 1][1] += f10.y;
                acc[2 * jj + 1][2] += f11.x; acc[2 * jj + 1][3] += f11.y;
            }
        }
    }

    if (k16 == 0) {
        float* mlp = mlp0 + (size_t) h_sm * ml_head;
        mlp[0] = m_reg;
        mlp[1] = l_reg;
    }
    const int row0 = lane >> 2, row1 = row0 + 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = dq * 64 + j * 8 + (lane & 3) * 2;
        *reinterpret_cast<float2*>(o0 + (size_t) row0 * o_head + col) = make_float2(acc[j][0], acc[j][1]);
        *reinterpret_cast<float2*>(o0 + (size_t) row1 * o_head + col) = make_float2(acc[j][2], acc[j][3]);
    }
}

template <bool kPacked>
__global__ void __launch_bounds__(kBlockThreads, 2)
mqa_tc_partial_kernel(MqaArgs a, int n_win, int n_chunks_total, float* o_part, float* ml) {
    const int slot = (int) blockIdx.x;
    const bool kWindow = slot < n_win;
    const int c = kWindow ? slot : slot - n_win;
    const int g = (int) blockIdx.y;
    const int t = (int) blockIdx.z;
    const int tid = (int) threadIdx.x;

    __shared__ int rowid[kAttnChunk];
    int r = -1;
    if (tid < kAttnChunk) {
        const int j = c * kAttnChunk + tid;
        if (kWindow) {
            if (j < a.win_n[t]) {
                const int cap = a.win_cap;
                r = (int) (((int64_t) a.win_start[t] + j) % cap);
                if (r < 0) r += cap;
            }
        } else if (j < a.n_sel) {
            const int id = a.sel[(size_t) t * a.n_sel + j];
            if (id >= 0 && id < a.comp_limit[t]) r = id;
        }
        rowid[tid] = r;
    }
    const bool any = __syncthreads_or(tid < kAttnChunk && r >= 0);
    const int head0 = g * kTcHeads;
    float* mlp0 = ml + (((size_t) t * kAttnHeads + head0) * n_chunks_total + slot) * 2;
    if (!any) {
        if (tid < kTcHeads) {
            float* m = mlp0 + (size_t) tid * n_chunks_total * 2;
            m[0] = -INFINITY;
            m[1] = 0.f;
        }
        return;
    }
    const float* q_ptr = a.q + ((size_t) t * kAttnHeads + head0) * kAttnHeadDim;
    float* o0 = o_part + (((size_t) t * kAttnHeads + head0) * n_chunks_total + slot) * kAttnHeadDim;
    mqa_tc_chunk<kPacked>(kWindow, static_cast<const uint8_t*>(kWindow ? a.win : a.comp), q_ptr, a.scale, rowid, mlp0,
                          (size_t) n_chunks_total * 2, o0, (size_t) n_chunks_total * kAttnHeadDim);
}

template <bool kPacked>
__global__ void __launch_bounds__(kBlockThreads, 2)
mqa_tc_partial_batch_kernel(MqaBatchArgs a, int row0, int n_win, int n_chunks_total, float* o_part, float* ml) {
    const int slot = (int) blockIdx.x;
    const bool kWindow = slot < n_win;
    const int c = kWindow ? slot : slot - n_win;
    const int g = (int) blockIdx.y;
    const int local_r = (int) blockIdx.z;
    const int gr = row0 + local_r;
    const int tid = (int) threadIdx.x;
    const MqaBatchSeg& sg = a.seg[a.row_seg[gr]];
    const int lt = a.row_local[gr];

    __shared__ int rowid[kAttnChunk];
    int r = -1;
    if (tid < kAttnChunk) {
        const int j = c * kAttnChunk + tid;
        if (kWindow) {
            const int wn = sg.dpos[2 * a.pos_stride + lt];
            if (j < wn) {
                const int ws = sg.dpos[a.pos_stride + lt];
                const int cap = a.win_cap;
                r = (int) (((int64_t) ws + j) % cap);
                if (r < 0) r += cap;
            }
        } else if (j < a.n_sel) {
            const int id = a.sel[(size_t) gr * a.n_sel + j];
            const int lim = sg.dpos[3 * a.pos_stride + lt];
            if (id >= 0 && id < lim) r = id;
        }
        rowid[tid] = r;
    }
    const bool any = __syncthreads_or(tid < kAttnChunk && r >= 0);
    const int head0 = g * kTcHeads;
    float* mlp0 = ml + (((size_t) local_r * kAttnHeads + head0) * n_chunks_total + slot) * 2;
    if (!any) {
        if (tid < kTcHeads) {
            float* m = mlp0 + (size_t) tid * n_chunks_total * 2;
            m[0] = -INFINITY;
            m[1] = 0.f;
        }
        return;
    }
    const float* q_ptr = a.q + ((size_t) gr * kAttnHeads + head0) * kAttnHeadDim;
    float* o0 = o_part + (((size_t) local_r * kAttnHeads + head0) * n_chunks_total + slot) * kAttnHeadDim;
    mqa_tc_chunk<kPacked>(kWindow, static_cast<const uint8_t*>(kWindow ? sg.win : sg.comp), q_ptr, a.scale, rowid, mlp0,
                          (size_t) n_chunks_total * 2, o0, (size_t) n_chunks_total * kAttnHeadDim);
}

// Blocks [0, n_win) are window chunks (rows of type W, indexing the ring), the rest compressed chunks (rows of type C,
// indexing the selected ids).
template <class W, class C, int HB>
__global__ void __launch_bounds__(kBlockThreads) mqa_partial_kernel(MqaArgs a, int n_win, int n_chunks_total, float* o_part,
                                                                    float* ml) {
    const int slot = blockIdx.x;
    const bool kWindow = slot < n_win;
    const int c = kWindow ? slot : slot - n_win;
    const int g = blockIdx.y;
    const int t = blockIdx.z;
    const int tid = threadIdx.x;

    __shared__ float4 qs[HB * kAttnHeadDim / 4];
    __shared__ float sc[HB][kAttnChunk];
    __shared__ int rowid[kAttnChunk];

    int r = -1;
    if (tid < kAttnChunk) {
        const int j = c * kAttnChunk + tid;
        if (kWindow) {
            if (j < a.win_n[t]) {
                const int cap = a.win_cap;
                r = (int) (((int64_t) a.win_start[t] + j) % cap);
                if (r < 0) r += cap;
            }
        } else if (j < a.n_sel) {
            const int id = a.sel[(size_t) t * a.n_sel + j];
            if (id >= 0 && id < a.comp_limit[t]) r = id;
        }
        rowid[tid] = r;
    }
    const bool any = __syncthreads_or(tid < kAttnChunk && r >= 0);
    const int head0 = g * HB;
    float* mlp0 = ml + (((size_t) t * kAttnHeads + head0) * n_chunks_total + slot) * 2;
    if (!any) {
        if (tid < HB) {
            float* m = mlp0 + (size_t) tid * n_chunks_total * 2;
            m[0] = -INFINITY;
            m[1] = 0.f;
        }
        return;
    }

    const float4* qg = reinterpret_cast<const float4*>(a.q + ((size_t) t * kAttnHeads + head0) * kAttnHeadDim);
    for (int i = tid; i < HB * kAttnHeadDim / 4; i += kBlockThreads) qs[i] = qg[i];
    __syncthreads();

    float* o0 = o_part + (((size_t) t * kAttnHeads + head0) * n_chunks_total + slot) * kAttnHeadDim;
    mqa::chunk<W, C, HB, 0>(kWindow, static_cast<const uint8_t*>(kWindow ? a.win : a.comp), a.scale, qs, sc, rowid, mlp0,
                    (size_t) n_chunks_total * 2, o0, (size_t) n_chunks_total * kAttnHeadDim);
}

template <class W, class C, int HB>
__global__ void __launch_bounds__(kBlockThreads) mqa_partial_batch_kernel(MqaBatchArgs a, int row0, int n_win,
                                                                          int n_chunks_total, float* o_part, float* ml) {
    const int slot = blockIdx.x;
    const bool kWindow = slot < n_win;
    const int c = kWindow ? slot : slot - n_win;
    const int g = blockIdx.y;
    const int local_r = blockIdx.z;
    const int gr = row0 + local_r;
    const int tid = threadIdx.x;
    const MqaBatchSeg& sg = a.seg[a.row_seg[gr]];
    const int lt = a.row_local[gr];

    __shared__ float4 qs[HB * kAttnHeadDim / 4];
    __shared__ float sc[HB][kAttnChunk];
    __shared__ int rowid[kAttnChunk];

    int r = -1;
    if (tid < kAttnChunk) {
        const int j = c * kAttnChunk + tid;
        if (kWindow) {
            const int wn = sg.dpos[2 * a.pos_stride + lt];
            if (j < wn) {
                const int ws = sg.dpos[a.pos_stride + lt];
                const int cap = a.win_cap;
                r = (int) (((int64_t) ws + j) % cap);
                if (r < 0) r += cap;
            }
        } else if (j < a.n_sel) {
            const int id = a.sel[(size_t) gr * a.n_sel + j];
            const int lim = sg.dpos[3 * a.pos_stride + lt];
            if (id >= 0 && id < lim) r = id;
        }
        rowid[tid] = r;
    }
    const bool any = __syncthreads_or(tid < kAttnChunk && r >= 0);
    const int head0 = g * HB;
    float* mlp0 = ml + (((size_t) local_r * kAttnHeads + head0) * n_chunks_total + slot) * 2;
    if (!any) {
        if (tid < HB) {
            float* m = mlp0 + (size_t) tid * n_chunks_total * 2;
            m[0] = -INFINITY;
            m[1] = 0.f;
        }
        return;
    }

    const float4* qg = reinterpret_cast<const float4*>(a.q + ((size_t) gr * kAttnHeads + head0) * kAttnHeadDim);
    for (int i = tid; i < HB * kAttnHeadDim / 4; i += kBlockThreads) qs[i] = qg[i];
    __syncthreads();

    float* o0 = o_part + (((size_t) local_r * kAttnHeads + head0) * n_chunks_total + slot) * kAttnHeadDim;
    mqa::chunk<W, C, HB, 0>(kWindow, static_cast<const uint8_t*>(kWindow ? sg.win : sg.comp), a.scale, qs, sc, rowid, mlp0,
                    (size_t) n_chunks_total * 2, o0, (size_t) n_chunks_total * kAttnHeadDim);
}

// ---- merge of the chunks with the sink, then the inverse RoPE -------------------------------------------------

__global__ void __launch_bounds__(256) mqa_merge_kernel(const float* o_part, const float* ml, int n_chunks,
                                                        const float* sinks, const int32_t* pos, RopeTable rope,
                                                        float* out) {
    const int h = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t head = (size_t) t * kAttnHeads + h;
    float2 o[1];
    mqa::merge<1, false>(o_part + head * n_chunks * kAttnHeadDim, 0, ml + head * n_chunks * 2, 0, n_chunks, sinks + h, nullptr, o);
    float acc0 = o[0].x, acc1 = o[0].y;
    const int d = 2 * tid;
    if (d >= kAttnNopeDim) rotate_pair(acc0, acc1, (float) pos[t], rope.step[(d - kAttnNopeDim) / 2], rope.mscale, true);
    reinterpret_cast<float2*>(out + head * kAttnHeadDim)[tid] = make_float2(acc0, acc1);
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

int sm_count_dev() {
    static std::atomic<int> cached[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64) {
        int s = cached[dev].load(std::memory_order_relaxed);
        if (s > 0) return s;
        cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev);
        if (s > 0) cached[dev].store(s, std::memory_order_relaxed);
        return s > 0 ? s : 1;
    }
    int s = 0;
    cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev);
    return s > 0 ? s : 1;
}

// 8 heads a block where the launch still fits one block per SM (the short windows: twice the blocks, each half the
// work), else 16; the heads of a block share no sums, so both give the same bits
template <class W, class C>
void launch_partial(const MqaArgs& a, int n_win, int n_total, float* o_part, float* ml, cudaStream_t s) {
    const int sms = sm_count_dev();
    if (n_total * (kAttnHeads / 8) * a.n_tokens <= sms)
        mqa_partial_kernel<W, C, 8><<<dim3(n_total, kAttnHeads / 8, a.n_tokens), kBlockThreads, 0, s>>>(a, n_win, n_total, o_part, ml);
    else
        mqa_partial_kernel<W, C, 16><<<dim3(n_total, kAttnHeads / 16, a.n_tokens), kBlockThreads, 0, s>>>(a, n_win, n_total, o_part,
                                                                                                         ml);
    check_launch("mqa_partial");
}

template <class W, class C>
void launch_partial_batch(const MqaBatchArgs& a, int row0, int tile_rows, int n_win, int n_total, float* o_part,
                          float* ml, cudaStream_t s) {
    const int sms = sm_count_dev();
    if (n_total * (kAttnHeads / 8) * tile_rows <= sms)
        mqa_partial_batch_kernel<W, C, 8><<<dim3(n_total, kAttnHeads / 8, tile_rows), kBlockThreads, 0, s>>>(
            a, row0, n_win, n_total, o_part, ml);
    else
        mqa_partial_batch_kernel<W, C, 16><<<dim3(n_total, kAttnHeads / 16, tile_rows), kBlockThreads, 0, s>>>(
            a, row0, n_win, n_total, o_part, ml);
    check_launch("mqa_partial_batch");
}

}  // namespace

void rope_rows(float* rows, int n_rows, int row_stride, int rows_per_pos, const int32_t* pos, const RopeTable& rope,
               bool inverse, void* stream) {
    rope_rows_kernel<<<n_rows, 32, 0, (cudaStream_t) stream>>>(rows, n_rows, row_stride, rows_per_pos, pos, rope,
                                                                inverse);
    check_launch("rope_rows");
}

namespace {
int win_chunks() { return (kAttnWindow + kAttnChunk - 1) / kAttnChunk; }
int sel_chunks(int n_sel) { return (n_sel + kAttnChunk - 1) / kAttnChunk; }
}  // namespace

size_t sparse_mqa_workspace_floats(int n_tokens, int n_sel) {
    const size_t n_chunks = (size_t) win_chunks() + sel_chunks(n_sel);
    return (size_t) n_tokens * kAttnHeads * n_chunks * (kAttnHeadDim + 2);
}

void sparse_mqa(const MqaArgs& a, float* workspace, void* stream) {
    if (a.n_tokens < 1 || a.n_tokens > kAttnMaxTokens) throw std::invalid_argument("sparse_mqa: n_tokens");
    if (a.n_sel > 512 || a.n_sel < 0) throw std::invalid_argument("sparse_mqa: n_sel");
    cudaStream_t s = (cudaStream_t) stream;
    const bool sparse = a.sel != nullptr && a.n_sel > 0;
    const int nw = win_chunks();
    const int n_chunks = nw + sel_chunks(sparse ? a.n_sel : 0);
    float* o_part = workspace;
    float* ml = workspace + (size_t) a.n_tokens * kAttnHeads * n_chunks * kAttnHeadDim;

    // window and compressed chunks share one launch
    const LatentType w = a.win_type,
                     c = sparse ? a.comp_type : w == LatentType::Fp8 ? LatentType::Fp4 : w == LatentType::F16 ? LatentType::F16 : LatentType::F32;
    if (w == LatentType::Fp8 && c == LatentType::Fp4) {
        mqa_tc_partial_kernel<true><<<dim3(n_chunks, kAttnHeads / kTcHeads, a.n_tokens), kBlockThreads, 0, s>>>(
            a, nw, n_chunks, o_part, ml);
        check_launch("mqa_tc_partial");
    } else if (w == LatentType::F16 && c == LatentType::F16) {
        mqa_tc_partial_kernel<false><<<dim3(n_chunks, kAttnHeads / kTcHeads, a.n_tokens), kBlockThreads, 0, s>>>(
            a, nw, n_chunks, o_part, ml);
        check_launch("mqa_tc_partial");
    } else if (w == LatentType::F16 && c == LatentType::F32) launch_partial<RowF16, RowF32>(a, nw, n_chunks, o_part, ml, s);
    else if (w == LatentType::F32 && c == LatentType::F32) launch_partial<RowF32, RowF32>(a, nw, n_chunks, o_part, ml, s);
    else throw std::invalid_argument("sparse_mqa: latent types");
    mqa_merge_kernel<<<dim3(kAttnHeads, a.n_tokens), 256, 0, s>>>(o_part, ml, n_chunks, a.sinks, a.pos, a.rope, a.out);
    check_launch("mqa_merge");
}

void sparse_mqa_batch(const MqaBatchArgs& a, int ws_cap, float* workspace, void* stream) {
    if (a.n_rows < 1 || a.n_rows > kAttnMaxRows) throw std::invalid_argument("sparse_mqa_batch: n_rows");
    if (a.n_segs < 1 || a.n_segs > kAttnMaxRows) throw std::invalid_argument("sparse_mqa_batch: n_segs");
    if (a.n_sel > 512 || a.n_sel < 0) throw std::invalid_argument("sparse_mqa_batch: n_sel");
    if (a.win_cap < 1 || a.pos_stride < 1 || ws_cap < 1) throw std::invalid_argument("sparse_mqa_batch: bad stride/cap");
    const bool sparse = a.sel != nullptr && a.n_sel > 0;
    for (int r = 0; r < a.n_rows; ++r) {
        const int si = a.row_seg[r];
        if (si >= a.n_segs || a.row_local[r] >= a.pos_stride || a.seg[si].win == nullptr || a.seg[si].dpos == nullptr ||
            (sparse && a.seg[si].comp == nullptr))
            throw std::invalid_argument("sparse_mqa_batch: bad segment");
    }
    cudaStream_t s = (cudaStream_t) stream;
    const int nw = win_chunks();
    const int n_chunks = nw + sel_chunks(sparse ? a.n_sel : 0);
    const LatentType w = a.win_type,
                     c = sparse ? a.comp_type : w == LatentType::Fp8 ? LatentType::Fp4 : w == LatentType::F16 ? LatentType::F16 : LatentType::F32;

    for (int r0 = 0; r0 < a.n_rows; r0 += ws_cap) {
        const int tr = std::min(ws_cap, a.n_rows - r0);
        float* o_part = workspace;
        float* ml = workspace + (size_t) tr * kAttnHeads * n_chunks * kAttnHeadDim;
        if (w == LatentType::Fp8 && c == LatentType::Fp4) {
            mqa_tc_partial_batch_kernel<true><<<dim3(n_chunks, kAttnHeads / kTcHeads, tr), kBlockThreads, 0, s>>>(
                a, r0, nw, n_chunks, o_part, ml);
            check_launch("mqa_tc_partial_batch");
        } else if (w == LatentType::F16 && c == LatentType::F16) {
            mqa_tc_partial_batch_kernel<false><<<dim3(n_chunks, kAttnHeads / kTcHeads, tr), kBlockThreads, 0, s>>>(
                a, r0, nw, n_chunks, o_part, ml);
            check_launch("mqa_tc_partial_batch");
        } else if (w == LatentType::F16 && c == LatentType::F32) launch_partial_batch<RowF16, RowF32>(a, r0, tr, nw, n_chunks, o_part, ml, s);
        else if (w == LatentType::F32 && c == LatentType::F32) launch_partial_batch<RowF32, RowF32>(a, r0, tr, nw, n_chunks, o_part, ml, s);
        else throw std::invalid_argument("sparse_mqa_batch: latent types");
        mqa_merge_kernel<<<dim3(kAttnHeads, tr), 256, 0, s>>>(
            o_part, ml, n_chunks, a.sinks, a.qpos + r0, a.rope, a.out + (size_t) r0 * kAttnHeads * kAttnHeadDim);
        check_launch("mqa_merge");
    }
}

}  // namespace xolotl::models::deepseek41
