// Hyper-connections: adapted from build_hc_mixes, build_hc_sinkhorn, build_hc_pre and build_hc_post in the llama.cpp
// support for a model with hyper-connections (src/models/ of llama.cpp).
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
#include "basalt/kernels/mhc.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kSlots = kHcCoef + 1;    // per partial: 24 dot products and the sum of squares

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Block sum in a fixed order; every thread gets the result.
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) r += red[i];
    __syncthreads();
    return r;
}

// Stage: partial dot of one hc_fn row slice with one token's flattened streams (and, for mix 0, the sum of squares).
__device__ void hc_partial(const float* __restrict__ x, const float* __restrict__ fn, int flat, int split, int mix,
                           float* __restrict__ part, float* red) {
    const int len = flat / kHcSplits;
    const int base = split * len;
    const float4* xv = reinterpret_cast<const float4*>(x + base);
    const float4* wv = reinterpret_cast<const float4*>(fn + (size_t) mix * flat + base);
    float dot = 0.f, ss = 0.f;
    for (int i = threadIdx.x; i < len / 4; i += kThreads) {
        const float4 a = xv[i], w = wv[i];
        dot = fmaf(a.x, w.x, dot); dot = fmaf(a.y, w.y, dot); dot = fmaf(a.z, w.z, dot); dot = fmaf(a.w, w.w, dot);
        if (mix == 0) { ss = fmaf(a.x, a.x, ss); ss = fmaf(a.y, a.y, ss); ss = fmaf(a.z, a.z, ss); ss = fmaf(a.w, a.w, ss); }
    }
    dot = block_sum(dot, red);
    if (mix == 0) ss = block_sum(ss, red);
    if (threadIdx.x == 0) {
        part[mix] = dot;
        if (mix == 0) part[kHcCoef] = ss;
    }
}

__global__ void hc_partial_kernel(const float* __restrict__ x, const float* __restrict__ fn, int flat,
                                  float* __restrict__ ws) {
    __shared__ float red[kThreads / 32];
    const int split = blockIdx.x, mix = blockIdx.y, t = blockIdx.z;
    hc_partial(x + (size_t) t * flat, fn, flat, split, mix, ws + ((size_t) t * kHcSplits + split) * kSlots, red);
}

// The same partials as hc_partial_kernel, every mix and kHcTok tokens a block: a thread's x float4s are read once for
// all the mixes and its fn float4s once for the tokens. Each (token, split, mix) sum keeps hc_partial's order (a thread's
// columns in order, the warp tree, then the warps in order from 0), so the bits are the same.
constexpr int kHcTok = 8;
constexpr int kHcMaxV = 3;   // float4 a thread holds per token: flat / kHcSplits / 4 <= kHcMaxV * kThreads
constexpr int kHcTokMin = 64;  // tokens from which hc_mixes takes this kernel
__global__ void __launch_bounds__(kThreads) hc_partial_tok_kernel(const float* __restrict__ x, const float* __restrict__ fn,
                                                                  int flat, float* __restrict__ ws) {
    __shared__ float red[kSlots][kHcTok][kThreads / 32];
    const int split = blockIdx.x, t0 = blockIdx.y * kHcTok;
    const int len = flat / kHcSplits, base = split * len, n4 = len / 4;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float4 xv[kHcTok][kHcMaxV];
    float ss[kHcTok];
#pragma unroll
    for (int t = 0; t < kHcTok; ++t) {
        ss[t] = 0.f;
#pragma unroll
        for (int c = 0; c < kHcMaxV; ++c) {
            const int i = threadIdx.x + c * kThreads;
            if (i < n4) {
                const float4 a = reinterpret_cast<const float4*>(x + (size_t) (t0 + t) * flat + base)[i];
                xv[t][c] = a;
                ss[t] = fmaf(a.x, a.x, ss[t]); ss[t] = fmaf(a.y, a.y, ss[t]); ss[t] = fmaf(a.z, a.z, ss[t]); ss[t] = fmaf(a.w, a.w, ss[t]);
            }
        }
        const float s = warp_sum(ss[t]);
        if (lane == 0) red[kHcCoef][t][warp] = s;
    }
    for (int mix = 0; mix < kHcCoef; ++mix) {
        const float4* wv = reinterpret_cast<const float4*>(fn + (size_t) mix * flat + base);
        float4 w[kHcMaxV];
#pragma unroll
        for (int c = 0; c < kHcMaxV; ++c) {
            const int i = threadIdx.x + c * kThreads;
            if (i < n4) w[c] = wv[i];
        }
#pragma unroll
        for (int t = 0; t < kHcTok; ++t) {
            float dot = 0.f;
#pragma unroll
            for (int c = 0; c < kHcMaxV; ++c) {
                const int i = threadIdx.x + c * kThreads;
                if (i < n4) {
                    const float4 a = xv[t][c];
                    dot = fmaf(a.x, w[c].x, dot); dot = fmaf(a.y, w[c].y, dot); dot = fmaf(a.z, w[c].z, dot); dot = fmaf(a.w, w[c].w, dot);
                }
            }
            dot = warp_sum(dot);
            if (lane == 0) red[mix][t][warp] = dot;
        }
    }
    __syncthreads();
    for (int k = threadIdx.x; k < kSlots * kHcTok; k += kThreads) {
        const int t = k / kSlots, mix = k % kSlots;
        float r = 0.f;
#pragma unroll
        for (int i = 0; i < kThreads / 32; ++i) r += red[mix][t][i];
        ws[((size_t) (t0 + t) * kHcSplits + split) * kSlots + mix] = r;
    }
}

// Decode-width partials (2..12 tokens): one CTA per (split, mix) keeps 192 CTAs (one full wave) while reading each
// hc_fn slice once for all tokens instead of n_tokens times. Preserves hc_partial's exact per-thread/warp sum order.
constexpr int kHcDec1MaxT = 12;
__global__ void __launch_bounds__(kThreads)
hc_partial_decode_1mix_kernel(const float* __restrict__ x, const float* __restrict__ fn, int flat, int n_tokens,
                              float* __restrict__ ws) {
    __shared__ float red[kHcDec1MaxT][kThreads / 32];
    __shared__ float red_ss[kHcDec1MaxT][kThreads / 32];
    const int tid = (int) threadIdx.x;
    const int split = (int) blockIdx.x, mix = (int) blockIdx.y;
    const int len = flat / kHcSplits, base = split * len, n4 = len / 4;
    const int lane = tid & 31, warp = tid >> 5;
    const float4* wv = reinterpret_cast<const float4*>(fn + (size_t) mix * flat + base);
    float4 w[kHcMaxV];
#pragma unroll
    for (int c = 0; c < kHcMaxV; ++c) {
        const int i = tid + c * kThreads;
        if (i < n4) w[c] = wv[i];
    }
    for (int t = 0; t < n_tokens; ++t) {
        const float4* xv = reinterpret_cast<const float4*>(x + (size_t) t * flat + base);
        float dot = 0.f, ss = 0.f;
#pragma unroll
        for (int c = 0; c < kHcMaxV; ++c) {
            const int i = tid + c * kThreads;
            if (i < n4) {
                const float4 a = xv[i];
                dot = fmaf(a.x, w[c].x, dot); dot = fmaf(a.y, w[c].y, dot);
                dot = fmaf(a.z, w[c].z, dot); dot = fmaf(a.w, w[c].w, dot);
                if (mix == 0) {
                    ss = fmaf(a.x, a.x, ss); ss = fmaf(a.y, a.y, ss);
                    ss = fmaf(a.z, a.z, ss); ss = fmaf(a.w, a.w, ss);
                }
            }
        }
        dot = warp_sum(dot);
        if (lane == 0) red[t][warp] = dot;
        if (mix == 0) {
            ss = warp_sum(ss);
            if (lane == 0) red_ss[t][warp] = ss;
        }
    }
    __syncthreads();
    if (tid < n_tokens) {
        const int t = tid;
        float r = 0.f;
#pragma unroll
        for (int i = 0; i < kThreads / 32; ++i) r += red[t][i];
        float* part = ws + ((size_t) t * kHcSplits + split) * kSlots;
        part[mix] = r;
        if (mix == 0) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < kThreads / 32; ++i) s += red_ss[t][i];
            part[kHcCoef] = s;
        }
    }
}

// Batched decode partials (13..63 tokens): 3 mixes x up to 8 tokens per CTA (128..512 CTAs) cuts hc_fn reads 8x and
// x reads 3x with ~54 regs/thread while keeping hc_partial's exact summation order (bitwise identical).
constexpr int kHcDec3Mix = 3;
constexpr int kHcDec3Tok = 8;
__global__ void __launch_bounds__(kThreads)
hc_partial_decode_3mix_kernel(const float* __restrict__ x, const float* __restrict__ fn, int flat, int n_tokens,
                              float* __restrict__ ws) {
    static_assert(kHcCoef % kHcDec3Mix == 0, "kHcCoef must divide by kHcDec3Mix");
    __shared__ float red[kHcDec3Mix + 1][kHcDec3Tok][kThreads / 32];
    const int tid = (int) threadIdx.x;
    const int split = (int) blockIdx.x, mix0 = (int) blockIdx.y * kHcDec3Mix, t0 = (int) blockIdx.z * kHcDec3Tok;
    const int nt = min(kHcDec3Tok, n_tokens - t0);
    const int len = flat / kHcSplits, base = split * len, n4 = len / 4;
    const int lane = tid & 31, warp = tid >> 5;
    float4 w[kHcDec3Mix][kHcMaxV];
#pragma unroll
    for (int m = 0; m < kHcDec3Mix; ++m) {
        const float4* wv = reinterpret_cast<const float4*>(fn + (size_t) (mix0 + m) * flat + base);
#pragma unroll
        for (int c = 0; c < kHcMaxV; ++c) {
            const int i = tid + c * kThreads;
            if (i < n4) w[m][c] = wv[i];
        }
    }
    for (int t = 0; t < nt; ++t) {
        const float4* xv = reinterpret_cast<const float4*>(x + (size_t) (t0 + t) * flat + base);
        float4 a[kHcMaxV];
        float ss = 0.f;
#pragma unroll
        for (int c = 0; c < kHcMaxV; ++c) {
            const int i = tid + c * kThreads;
            if (i < n4) {
                a[c] = xv[i];
                if (mix0 == 0) {
                    ss = fmaf(a[c].x, a[c].x, ss); ss = fmaf(a[c].y, a[c].y, ss);
                    ss = fmaf(a[c].z, a[c].z, ss); ss = fmaf(a[c].w, a[c].w, ss);
                }
            }
        }
        if (mix0 == 0) {
            ss = warp_sum(ss);
            if (lane == 0) red[kHcDec3Mix][t][warp] = ss;
        }
#pragma unroll
        for (int m = 0; m < kHcDec3Mix; ++m) {
            float dot = 0.f;
#pragma unroll
            for (int c = 0; c < kHcMaxV; ++c) {
                const int i = tid + c * kThreads;
                if (i < n4) {
                    dot = fmaf(a[c].x, w[m][c].x, dot); dot = fmaf(a[c].y, w[m][c].y, dot);
                    dot = fmaf(a[c].z, w[m][c].z, dot); dot = fmaf(a[c].w, w[m][c].w, dot);
                }
            }
            dot = warp_sum(dot);
            if (lane == 0) red[m][t][warp] = dot;
        }
    }
    __syncthreads();
    const int n_out = mix0 == 0 ? (kHcDec3Mix + 1) : kHcDec3Mix;
    const int total = nt * n_out;
    if (tid < total) {
        const int t = tid / n_out, m = tid % n_out;
        float r = 0.f;
#pragma unroll
        for (int i = 0; i < kThreads / 32; ++i) r += red[m][t][i];
        float* part = ws + ((size_t) (t0 + t) * kHcSplits + split) * kSlots;
        part[m < kHcDec3Mix ? (mix0 + m) : kHcCoef] = r;
    }
}

__device__ __forceinline__ void hc_cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src));
}

// Prompt-chunk mHC partials: 3-stage cp.async 2D-tiled FP32 GEMM (BT x 24) + fused sum-of-squares per split.
// Every (token, split, mix) sums k in exact sequential order and ss reduces across 8 tc lanes in fixed order,
// so outputs are bitwise identical across BT in {16, 32} and independent of n_tokens and token position.
template <int BT, int BK, int ST, int THR_T, int THR_N>
__global__ void __launch_bounds__(THR_T * THR_N)
hc_partial_tiled_kernel(const float* __restrict__ x, const float* __restrict__ fn, int flat, int n_tokens,
                        float* __restrict__ ws) {
    constexpr int BN = kHcCoef;
    constexpr int LD = BK + 4;
    constexpr int RT = BT / THR_T, RN = BN / THR_N;
    constexpr int NTHR = THR_T * THR_N;
    static_assert(BN % THR_N == 0 && BT % THR_T == 0 && BK == THR_N * 4, "hc_partial_tiled_kernel geometry");
    __shared__ __align__(16) float xs[ST][BT][LD];
    __shared__ __align__(16) float fs[ST][BN][LD];

    const int tid = (int) threadIdx.x;
    const int tr = tid / THR_N, tc = tid % THR_N;
    const int split = (int) blockIdx.x, t0 = (int) blockIdx.y * BT;
    const int len = flat / kHcSplits, base = split * len;
    const int n_stages = len / BK;

    const auto issue_stage = [&](int s, int stg) {
        const int k0 = base + stg * BK;
#pragma unroll
        for (int q = tid; q < BT * (BK / 4); q += NTHR) {
            const int r = q / (BK / 4), k4 = (q % (BK / 4)) * 4;
            hc_cp16(&xs[s][r][k4], x + (size_t) min(t0 + r, n_tokens - 1) * flat + k0 + k4);
        }
#pragma unroll
        for (int q = tid; q < BN * (BK / 4); q += NTHR) {
            const int r = q / (BK / 4), k4 = (q % (BK / 4)) * 4;
            hc_cp16(&fs[s][r][k4], fn + (size_t) r * flat + k0 + k4);
        }
    };

    const int preload = min(ST - 1, n_stages);
    for (int stg = 0; stg < preload; ++stg) {
        issue_stage(stg, stg);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    float acc[RT][RN] = {};
    float ss[RT] = {};
    for (int stg = 0; stg < n_stages; ++stg) {
        const int cur = stg % ST;
        const int rem_after = min(ST - 2, (n_stages - 1) - stg);
        if (rem_after == 1) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        if (stg + (ST - 1) < n_stages) {
            const int nxt = (stg + ST - 1) % ST;
            issue_stage(nxt, stg + ST - 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

#pragma unroll
        for (int i = 0; i < RT; ++i) {
            const float4 a = *reinterpret_cast<const float4*>(&xs[cur][tr + i * THR_T][tc * 4]);
            ss[i] = fmaf(a.x, a.x, ss[i]);
            ss[i] = fmaf(a.y, a.y, ss[i]);
            ss[i] = fmaf(a.z, a.z, ss[i]);
            ss[i] = fmaf(a.w, a.w, ss[i]);
        }

#pragma unroll
        for (int k4 = 0; k4 < BK; k4 += 4) {
            float4 av[RT], bv[RN];
#pragma unroll
            for (int i = 0; i < RT; ++i) av[i] = *reinterpret_cast<const float4*>(&xs[cur][tr + i * THR_T][k4]);
#pragma unroll
            for (int j = 0; j < RN; ++j) bv[j] = *reinterpret_cast<const float4*>(&fs[cur][tc + j * THR_N][k4]);
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j) {
                    acc[i][j] = fmaf(av[i].x, bv[j].x, acc[i][j]);
                    acc[i][j] = fmaf(av[i].y, bv[j].y, acc[i][j]);
                    acc[i][j] = fmaf(av[i].z, bv[j].z, acc[i][j]);
                    acc[i][j] = fmaf(av[i].w, bv[j].w, acc[i][j]);
                }
        }
    }

#pragma unroll
    for (int i = 0; i < RT; ++i) {
        ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], 1);
        ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], 2);
        ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], 4);
    }

#pragma unroll
    for (int i = 0; i < RT; ++i) {
        const int t = t0 + tr + i * THR_T;
        if (t < n_tokens) {
            float* part = ws + ((size_t) t * kHcSplits + split) * kSlots;
#pragma unroll
            for (int j = 0; j < RN; ++j) part[tc + j * THR_N] = acc[i][j];
            if (tc == 0) part[kHcCoef] = ss[i];
        }
    }
}

__device__ __forceinline__ float sigmoidf(float v) { return 1.f / (1.f + expf(-v)); }

// Stage: one token, one warp. Lanes 0..23 own a mix each; lanes 0..15 (mirrored on 16..31) run the Sinkhorn on comb.
__device__ void hc_coef_token(const float* __restrict__ ws, const float* __restrict__ scale,
                              const float* __restrict__ base, int flat, float rms_eps, float hc_eps, int iters,
                              float* __restrict__ coef, float* mix_s) {
    const int lane = threadIdx.x & 31;
    float ss = 0.f;
    for (int s = 0; s < kHcSplits; ++s) ss += ws[(size_t) s * kSlots + kHcCoef];
    const float rs = rsqrtf(ss / (float) flat + rms_eps);
    float m = 0.f;
    if (lane < kHcCoef) {
        for (int s = 0; s < kHcSplits; ++s) m += ws[(size_t) s * kSlots + lane];
        m *= rs;
    }
    mix_s[lane] = m;
    __syncwarp();
    const float sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
    if (lane < 4) coef[lane] = sigmoidf(mix_s[lane] * sc0 + base[lane]) + hc_eps;
    else if (lane < 8) coef[lane] = 2.f * sigmoidf(mix_s[lane] * sc1 + base[lane]);
    // comb element e = src*4 + dst
    const int e = lane & 15;
    float v = mix_s[8 + e] * sc2 + base[8 + e];
    float mx = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    v = expf(v - mx);
    float sm = v + __shfl_xor_sync(0xffffffffu, v, 1);
    sm += __shfl_xor_sync(0xffffffffu, sm, 2);
    v = v / sm + hc_eps;
    for (int it = 0; it < iters; ++it) {
        if (it > 0) {
            float r = v + __shfl_xor_sync(0xffffffffu, v, 1);
            r += __shfl_xor_sync(0xffffffffu, r, 2);
            v = v / (r + hc_eps);
        }
        float c = v + __shfl_xor_sync(0xffffffffu, v, 4);
        c += __shfl_xor_sync(0xffffffffu, c, 8);
        v = v / (c + hc_eps);
    }
    if (lane < 16) coef[8 + e] = v;
}

__global__ void __launch_bounds__(128)
hc_coef_kernel(const float* __restrict__ ws, const float* __restrict__ scale, const float* __restrict__ base,
               int flat, int n_tokens, float rms_eps, float hc_eps, int iters, float* __restrict__ coef) {
    __shared__ float mix_s[4][32];
    const int warp = (int) (threadIdx.x >> 5);
    const int t = (int) blockIdx.x * 4 + warp;
    if (t >= n_tokens) return;
    hc_coef_token(ws + (size_t) t * kHcSplits * kSlots, scale, base, flat, rms_eps, hc_eps, iters,
                  coef + (size_t) t * kHcCoef, mix_s[warp]);
}

// Stage: one float4 column of one token.
__device__ __forceinline__ void hc_pre_col(const float* __restrict__ x, const float* __restrict__ pre, int n_embd,
                                           int i, float* __restrict__ out) {
    const float4* xv = reinterpret_cast<const float4*>(x);
    const int n4 = n_embd >> 2;
    float4 acc = xv[i];
    acc.x *= pre[0]; acc.y *= pre[0]; acc.z *= pre[0]; acc.w *= pre[0];
#pragma unroll
    for (int s = 1; s < kHcMult; ++s) {
        const float4 v = xv[(size_t) s * n4 + i];
        acc.x = fmaf(v.x, pre[s], acc.x); acc.y = fmaf(v.y, pre[s], acc.y);
        acc.z = fmaf(v.z, pre[s], acc.z); acc.w = fmaf(v.w, pre[s], acc.w);
    }
    reinterpret_cast<float4*>(out)[i] = acc;
}

__global__ void hc_pre_kernel(const float* __restrict__ x, const float* __restrict__ pre, int pre_stride, int n_embd,
                              float* __restrict__ out) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (n_embd >> 2)) return;
    float p[kHcMult];
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) p[s] = pre[(size_t) t * pre_stride + s];
    hc_pre_col(x + (size_t) t * kHcMult * n_embd, p, n_embd, i, out + (size_t) t * n_embd);
}

// Stage: one float4 column of one token, all four destination streams.
__device__ __forceinline__ void hc_post_col(const float* __restrict__ f, const float* __restrict__ x,
                                            const float* __restrict__ coef, int n_embd, int i,
                                            float* __restrict__ out) {
    const int n4 = n_embd >> 2;
    const float4 fv = reinterpret_cast<const float4*>(f)[i];
    float4 xs[kHcMult];
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) xs[s] = reinterpret_cast<const float4*>(x)[(size_t) s * n4 + i];
#pragma unroll
    for (int d = 0; d < kHcMult; ++d) {
        const float post = coef[4 + d];
        float4 o = make_float4(fv.x * post, fv.y * post, fv.z * post, fv.w * post);
#pragma unroll
        for (int s = 0; s < kHcMult; ++s) {
            const float c = coef[8 + s * 4 + d];
            o.x = fmaf(xs[s].x, c, o.x); o.y = fmaf(xs[s].y, c, o.y);
            o.z = fmaf(xs[s].z, c, o.z); o.w = fmaf(xs[s].w, c, o.w);
        }
        reinterpret_cast<float4*>(out)[(size_t) d * n4 + i] = o;
    }
}

__global__ void hc_post_kernel(const float* __restrict__ f, const float* __restrict__ x,
                               const float* __restrict__ coef, int coef_stride, int n_embd, float* __restrict__ out) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (n_embd >> 2)) return;
    hc_post_col(f + (size_t) t * n_embd, x + (size_t) t * kHcMult * n_embd, coef + (size_t) t * coef_stride, n_embd,
                i, out + (size_t) t * kHcMult * n_embd);
}

}  // namespace

void hc_mixes(const float* x, const float* hc_fn, const float* hc_scale, const float* hc_base, int n_tokens,
              const HcArgs& a, float* workspace, float* coef, void* stream) {
    if (n_tokens <= 0) return;
    const int flat = kHcMult * a.n_embd;
    if (flat % (kHcSplits * 4) || a.sinkhorn_iters < 1) throw std::invalid_argument("hc_mixes: geometry");
    cudaStream_t st = (cudaStream_t) stream;
    if (n_tokens >= kHcTokMin && flat / kHcSplits / 4 <= kHcMaxV * kThreads) {
        const int full = n_tokens / kHcTok, rem = n_tokens - full * kHcTok;   // whole blocks, then the tail
        hc_partial_tok_kernel<<<dim3(kHcSplits, full), kThreads, 0, st>>>(x, hc_fn, flat, workspace);
        if (rem)
            hc_partial_decode_1mix_kernel<<<dim3(kHcSplits, kHcCoef), kThreads, 0, st>>>(
                x + (size_t) full * kHcTok * flat, hc_fn, flat, rem,
                workspace + (size_t) full * kHcTok * kHcSplits * kSlots);
    } else if (n_tokens >= 2 && flat / kHcSplits / 4 <= kHcMaxV * kThreads) {
        if (n_tokens <= kHcDec1MaxT) {
            hc_partial_decode_1mix_kernel<<<dim3(kHcSplits, kHcCoef), kThreads, 0, st>>>(x, hc_fn, flat, n_tokens,
                                                                                         workspace);
        } else {
            hc_partial_decode_3mix_kernel<<<dim3(kHcSplits, kHcCoef / kHcDec3Mix, (n_tokens + kHcDec3Tok - 1) / kHcDec3Tok),
                                            kThreads, 0, st>>>(x, hc_fn, flat, n_tokens, workspace);
        }
    } else {
        hc_partial_kernel<<<dim3(kHcSplits, kHcCoef, n_tokens), kThreads, 0, st>>>(x, hc_fn, flat, workspace);
    }
    hc_coef_kernel<<<(n_tokens + 3) / 4, 128, 0, st>>>(workspace, hc_scale, hc_base, flat, n_tokens, a.rms_eps, a.hc_eps,
                                                       a.sinkhorn_iters, coef);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void hc_mixes_prompt(const float* x, const float* hc_fn, const float* hc_scale, const float* hc_base, int n_tokens,
                     const HcArgs& a, float* workspace, float* coef, void* stream) {
    if (n_tokens <= 0) return;
    const int flat = kHcMult * a.n_embd;
    if (flat % (kHcSplits * 4) || a.sinkhorn_iters < 1) throw std::invalid_argument("hc_mixes_prompt: geometry");
    if (n_tokens < 128 || flat % (kHcSplits * 32) != 0 || (((uintptr_t) x | (uintptr_t) hc_fn) & 15) != 0) {
        hc_mixes(x, hc_fn, hc_scale, hc_base, n_tokens, a, workspace, coef, stream);
        return;
    }
    cudaStream_t st = (cudaStream_t) stream;
    if (n_tokens < 512) {
        hc_partial_tiled_kernel<16, 32, 3, 8, 8>
            <<<dim3(kHcSplits, (n_tokens + 15) / 16), 64, 0, st>>>(x, hc_fn, flat, n_tokens, workspace);
    } else {
        hc_partial_tiled_kernel<32, 32, 3, 16, 8>
            <<<dim3(kHcSplits, (n_tokens + 31) / 32), 128, 0, st>>>(x, hc_fn, flat, n_tokens, workspace);
    }
    hc_coef_kernel<<<(n_tokens + 3) / 4, 128, 0, st>>>(workspace, hc_scale, hc_base, flat, n_tokens, a.rms_eps, a.hc_eps,
                                                       a.sinkhorn_iters, coef);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void hc_pre(const float* x, const float* pre, int pre_stride, int n_tokens, int n_embd, float* out, void* stream) {
    const int n4 = n_embd / 4;
    hc_pre_kernel<<<dim3((n4 + 127) / 128, n_tokens), 128, 0, (cudaStream_t) stream>>>(x, pre, pre_stride, n_embd,
                                                                                         out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void hc_post(const float* f, const float* x, const float* coef, int coef_stride, int n_tokens, int n_embd,
             float* out, void* stream) {
    const int n4 = n_embd / 4;
    hc_post_kernel<<<dim3((n4 + 127) / 128, n_tokens), 128, 0, (cudaStream_t) stream>>>(f, x, coef, coef_stride,
                                                                                         n_embd, out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

}  // namespace basalt::kernels
