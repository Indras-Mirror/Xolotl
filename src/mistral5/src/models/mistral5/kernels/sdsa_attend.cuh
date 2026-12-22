// src/models/mistral5/kernels/sdsa_attend.cuh - pipelined BF16 MMA attention stages (chunked decode and whole-row
// prompt) and parallel (head, row) merge stage (fp32 and bit-exact fused Q8_1) for Mistral 5 sparse MQA.
#pragma once

#include "basalt/kernels/q8_1_fm.cuh"
#include "basalt/models/mistral5/kernels.hpp"
#include "kernels/cuda/fp4_cvt.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

constexpr int kAttnThreads = 256;
constexpr int kAttnKeys = 32;
constexpr int kAttnChunk = 64;
constexpr int kAttnSlice = 128;           // rows a scratch holds
constexpr int kKvLd = kSdsaHeadDim + 8;   // bf16 a staged row: 528 B, so ldmatrix's 8 rows hit 32 banks
constexpr int kPLd = kAttnKeys + 8;
constexpr int kMaxCachedChunks = 64;

struct Part {
    float m, l;
};

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2_t(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint2 e4m3x4_to_bf16x4(uint32_t c4) {
    uint32_t h0, h1;
    ::basalt::kernels::e4m3x4_f16x2(c4, h0, h1);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    return make_uint2(pack_bf16(f0.x, f0.y), pack_bf16(f1.x, f1.y));
}

__device__ __forceinline__ uint2 int8x4_to_bf16x4(uint32_t c4) {
    const uint32_t u4 = c4 ^ 0x80808080u;
    const uint32_t h0u = __byte_perm(u4, 0x00006400u, 0x5150u);
    const uint32_t h1u = __byte_perm(u4, 0x00006400u, 0x5352u);
    const __half2 bias = __float2half2_rn(-1152.0f);
    const float2 f0 = __half22float2(__hadd2(*reinterpret_cast<const __half2*>(&h0u), bias));
    const float2 f1 = __half22float2(__hadd2(*reinterpret_cast<const __half2*>(&h1u), bias));
    return make_uint2(pack_bf16(f0.x, f0.y), pack_bf16(f1.x, f1.y));
}

template <KvFmt F>
__device__ __forceinline__ void unpack16_to_smem(uint4 raw, __nv_bfloat16* dst) {
    const uint2 p0 = F == KvFmt::Fp8 ? e4m3x4_to_bf16x4(raw.x) : int8x4_to_bf16x4(raw.x);
    const uint2 p1 = F == KvFmt::Fp8 ? e4m3x4_to_bf16x4(raw.y) : int8x4_to_bf16x4(raw.y);
    *reinterpret_cast<uint4*>(dst) = make_uint4(p0.x, p0.y, p1.x, p1.y);
    const uint2 p2 = F == KvFmt::Fp8 ? e4m3x4_to_bf16x4(raw.z) : int8x4_to_bf16x4(raw.z);
    const uint2 p3 = F == KvFmt::Fp8 ? e4m3x4_to_bf16x4(raw.w) : int8x4_to_bf16x4(raw.w);
    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(p2.x, p2.y, p3.x, p3.y);
}

// Single K/V staging buffer plus unioned s/p keeps static block smem below half of the 48 KiB carveout for 2 blocks/SM.
struct AttnSmem {
    __nv_bfloat16 kv[kAttnKeys][kKvLd];
    union {
        float s[2][kSdsaMaxHeads][kAttnKeys];
        __nv_bfloat16 p[2][kSdsaMaxHeads][kPLd];
    };
    float ks[2][kAttnKeys], vs[2][kAttnKeys];
    float m[kSdsaMaxHeads], l[kSdsaMaxHeads], alpha[kSdsaMaxHeads];
};
static_assert(sizeof(AttnSmem) <= 22528, "AttnSmem must fit 2 blocks per SM in 48 KiB static smem");

template <KvFmt F>
struct RawTile {
    uint4 a0, a1;
};
template <>
struct RawTile<KvFmt::Bf16> {
    uint4 a0, a0b, a1, a1b;
};

__device__ __forceinline__ uint4 load_u4_checked(const uint8_t* p, bool aligned16) {
    if (aligned16) return *reinterpret_cast<const uint4*>(p);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(p);
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ float4 load_f4_checked(const uint8_t* p, bool aligned16) {
    if (aligned16) return *reinterpret_cast<const float4*>(p);
    const float* f = reinterpret_cast<const float*>(p);
    return make_float4(f[0], f[1], f[2], f[3]);
}

template <KvFmt F>
__device__ __forceinline__ RawTile<F> load_raw_part(const uint8_t* __restrict__ cache, size_t rb, bool aligned16,
                                                    int32_t k_idx0, int32_t k_idx1, int part, int e_off) {
    RawTile<F> r{};
    if constexpr (F == KvFmt::Bf16) {
        const size_t boff = (size_t) (part * kSdsaHeadDim + e_off) * 2;
        if (k_idx0 >= 0) {
            const uint8_t* p = cache + (size_t) k_idx0 * rb + boff;
            r.a0 = load_u4_checked(p, aligned16);
            r.a0b = load_u4_checked(p + 16, aligned16);
        }
        if (k_idx1 >= 0) {
            const uint8_t* p = cache + (size_t) k_idx1 * rb + boff;
            r.a1 = load_u4_checked(p, aligned16);
            r.a1b = load_u4_checked(p + 16, aligned16);
        }
    } else {
        const size_t boff = (size_t) (part * kSdsaHeadDim + e_off);
        if (k_idx0 >= 0) r.a0 = load_u4_checked(cache + (size_t) k_idx0 * rb + boff, aligned16);
        if (k_idx1 >= 0) r.a1 = load_u4_checked(cache + (size_t) k_idx1 * rb + boff, aligned16);
    }
    return r;
}

template <KvFmt F>
__device__ __forceinline__ void store_raw_tile(const RawTile<F>& r, AttnSmem& sm, int kk0, int kk1, int e_off) {
    if constexpr (F == KvFmt::Bf16) {
        *reinterpret_cast<uint4*>(&sm.kv[kk0][e_off]) = r.a0;
        *reinterpret_cast<uint4*>(&sm.kv[kk0][e_off + 8]) = r.a0b;
        *reinterpret_cast<uint4*>(&sm.kv[kk1][e_off]) = r.a1;
        *reinterpret_cast<uint4*>(&sm.kv[kk1][e_off + 8]) = r.a1b;
    } else {
        unpack16_to_smem<F>(r.a0, &sm.kv[kk0][e_off]);
        unpack16_to_smem<F>(r.a1, &sm.kv[kk1][e_off]);
    }
}

// Warps 0-3 take dims 0-127 (scale group 0), 4-7 dims 128-255; K and V global gathers overlap with PV and QK^T MMAs.
// WHOLE_ROW == false: chunk c of row r0 + blockIdx.y into parts/outs; WHOLE_ROW == true: all keys of row r0 + blockIdx.x
// normalised directly into out.
template <KvFmt F, bool WHOLE_ROW>
__device__ void attend_tiles_stage(const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos,
                                   const int32_t* __restrict__ sel, int heads, int top_k, float scale,
                                   const uint8_t* __restrict__ cache, size_t rb, int chunks, Part* __restrict__ parts,
                                   float* __restrict__ outs, float* __restrict__ out, int r0) {
    const int rs = WHOLE_ROW ? (int) blockIdx.x : (int) blockIdx.y;
    const int r = r0 + rs;
    const int c = WHOLE_ROW ? 0 : (int) blockIdx.x;
    const int32_t n = pos[r] + 1;
    const int32_t nk = n > top_k ? top_k : n;
    const int32_t k0 = WHOLE_ROW ? 0 : c * kAttnChunk;
    if (k0 >= nk) return;
    const int32_t k1 = WHOLE_ROW ? nk : min(nk, k0 + kAttnChunk);
    const bool aligned16 = ((((uintptr_t) cache) | rb) & 15u) == 0u;
    __shared__ __align__(16) AttnSmem sm;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int grp = warp >> 2, wq = warp & 3;
    const int kk0 = tid >> 4, kk1 = kk0 + 16;
    const int e_off = (tid & 15) * 16;
    const bool use_sel = n > top_k;
    const int32_t* sel_r = sel + (size_t) r * top_k;

    auto key_at = [&](int32_t t_base, int kk) -> int32_t {
        return use_sel ? __ldg(sel_r + t_base + kk) : t_base + kk;
    };
    auto load_scales = [&](int32_t t_base, int nt_cur) -> float4 {
        if (tid >= kAttnKeys || tid >= nt_cur) return make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (F == KvFmt::Bf16) return make_float4(1.f, 1.f, 1.f, 1.f);
        const int32_t key = key_at(t_base, tid);
        return load_f4_checked(cache + (size_t) key * rb + 2 * kSdsaHeadDim, aligned16);
    };

    uint32_t qa[8][4];
    {
        const float* qr = q + (size_t) r * ld_q;
        auto at = [&](int h, int d) { return h < heads ? qr[(size_t) h * kSdsaHeadDim + d] : 0.f; };
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d = grp * 128 + ks * 16 + 2 * t;
            qa[ks][0] = pack_bf16(at(g, d), at(g, d + 1));
            qa[ks][1] = pack_bf16(at(g + 8, d), at(g + 8, d + 1));
            qa[ks][2] = pack_bf16(at(g, d + 8), at(g, d + 9));
            qa[ks][3] = pack_bf16(at(g + 8, d + 8), at(g + 8, d + 9));
        }
    }
    if (tid < kSdsaMaxHeads) {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.f;
    }

    int nt = min(kAttnKeys, k1 - k0);
    int32_t k_idx0 = kk0 < nt ? key_at(k0, kk0) : -1;
    int32_t k_idx1 = kk1 < nt ? key_at(k0, kk1) : -1;
    RawTile<F> rk = load_raw_part<F>(cache, rb, aligned16, k_idx0, k_idx1, 0, e_off);
    float4 sc_reg = load_scales(k0, nt);

    float o[4][4] = {};
    for (int32_t t0 = k0; t0 < k1; t0 += kAttnKeys) {
        store_raw_tile<F>(rk, sm, kk0, kk1, e_off);
        if (tid < kAttnKeys) {
            sm.ks[0][tid] = sc_reg.x;
            sm.ks[1][tid] = sc_reg.y;
            sm.vs[0][tid] = sc_reg.z;
            sm.vs[1][tid] = sc_reg.w;
        }
        __syncthreads();

        // Issue V global loads into registers so memory latency overlaps with QK^T MMA.
        const RawTile<F> rv = load_raw_part<F>(cache, rb, aligned16, k_idx0, k_idx1, 1, e_off);

        {
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0, b1;
                ldsm_x2(b0, b1, &sm.kv[wq * 8 + (lane & 7)][grp * 128 + ks * 16 + ((lane >> 3) & 1) * 8]);
                mma_bf16(acc, qa[ks], b0, b1);
            }
            const int kk = wq * 8 + 2 * t;
            sm.s[grp][g][kk] = acc[0] * sm.ks[grp][kk];
            sm.s[grp][g][kk + 1] = acc[1] * sm.ks[grp][kk + 1];
            sm.s[grp][g + 8][kk] = acc[2] * sm.ks[grp][kk];
            sm.s[grp][g + 8][kk + 1] = acc[3] * sm.ks[grp][kk + 1];
        }
        __syncthreads();

        {
            const int h = tid >> 4, kp = (tid & 15) * 2;
            float sv[2], mx = -INFINITY;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                sv[e] = h < heads && kp + e < nt ? (sm.s[0][h][kp + e] + sm.s[1][h][kp + e]) * scale : -INFINITY;
                mx = fmaxf(mx, sv[e]);
            }
            __syncthreads();   // sm.s is read by all threads before sm.p reuses its union storage
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
            const float mo = sm.m[h], mn = fmaxf(mo, mx);
            float ps = 0.f;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float pv = sv[e] == -INFINITY ? 0.f : expf(sv[e] - mn);
                ps += pv;
                sm.p[0][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[0][kp + e]);
                sm.p[1][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[1][kp + e]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
            __syncwarp();
            if ((tid & 15) == 0) {
                const float a = mo == -INFINITY ? 0.f : expf(mo - mn);
                sm.alpha[h] = a;
                sm.l[h] = sm.l[h] * a + ps;
                sm.m[h] = mn;
            }
        }
        store_raw_tile<F>(rv, sm, kk0, kk1, e_off);
        __syncthreads();

        const int32_t t_next = t0 + kAttnKeys;
        const bool has_next = t_next < k1;
        if (has_next) {
            nt = min(kAttnKeys, k1 - t_next);
            k_idx0 = kk0 < nt ? key_at(t_next, kk0) : -1;
            k_idx1 = kk1 < nt ? key_at(t_next, kk1) : -1;
            rk = load_raw_part<F>(cache, rb, aligned16, k_idx0, k_idx1, 0, e_off);
            sc_reg = load_scales(t_next, nt);
        }

        {
            const float a0 = sm.alpha[g], a1 = sm.alpha[g + 8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[j][0] *= a0; o[j][1] *= a0; o[j][2] *= a1; o[j][3] *= a1;
            }
#pragma unroll
            for (int ks = 0; ks < kAttnKeys / 16; ++ks) {
                uint32_t pa[4];
                ldsm_x4(pa, &sm.p[grp][lane & 15][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1;
                    ldsm_x2_t(b0, b1, &sm.kv[ks * 16 + (lane & 15)][grp * 128 + wq * 32 + j * 8]);
                    mma_bf16(o[j], pa, b0, b1);
                }
            }
        }
        if (has_next) __syncthreads();
    }

    if constexpr (WHOLE_ROW) {
        const float l0 = sm.l[g], l1 = g + 8 < kSdsaMaxHeads ? sm.l[g + 8] : 1.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
            if (g < heads)
                *reinterpret_cast<float2*>(out + ((size_t) r * heads + g) * kSdsaHeadDim + d) =
                    make_float2(o[j][0] / l0, o[j][1] / l0);
            if (g + 8 < heads)
                *reinterpret_cast<float2*>(out + ((size_t) r * heads + g + 8) * kSdsaHeadDim + d) =
                    make_float2(o[j][2] / l1, o[j][3] / l1);
        }
    } else {
        const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
            if (g < heads) *reinterpret_cast<float2*>(outs + (pi + g) * kSdsaHeadDim + d) = make_float2(o[j][0], o[j][1]);
            if (g + 8 < heads)
                *reinterpret_cast<float2*>(outs + (pi + g + 8) * kSdsaHeadDim + d) = make_float2(o[j][2], o[j][3]);
        }
        if (tid < heads) parts[pi + tid] = {sm.m[tid], sm.l[tid]};
    }
}

// Block per (head, row), 256 threads (1 per head dim): computes per-head chunk weights once in smem, reduces coalesced,
// and writes fp32 (Q8 == false) or bit-exact Q8_1 blocks (Q8 == true, 1 warp = 32 values = 1 block).
template <bool Q8>
__device__ void merge_stage(const int32_t* __restrict__ pos, int heads, int top_k, int chunks,
                            const Part* __restrict__ parts, const float* __restrict__ outs, float* __restrict__ out,
                            ::basalt::kernels::Q81Fm* __restrict__ out_q8, int r0) {
    const int h = (int) blockIdx.x, rs = (int) blockIdx.y, r = r0 + rs;
    const int d = (int) threadIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    const int64_t nk = n > top_k ? top_k : n;
    const int nc = (int) ((nk + kAttnChunk - 1) / kAttnChunk);
    __shared__ float s_a[kMaxCachedChunks];
    __shared__ float s_M, s_L;
    if (d == 0) {
        float M = -INFINITY;
        for (int c = 0; c < nc; ++c) M = fmaxf(M, parts[((size_t) rs * chunks + c) * kSdsaMaxHeads + h].m);
        float L = 0.f;
        for (int c = 0; c < nc; ++c) {
            const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads + h;
            const float a = expf(parts[pi].m - M);
            if (c < kMaxCachedChunks) s_a[c] = a;
            L += parts[pi].l * a;
        }
        s_M = M;
        s_L = L;
    }
    __syncthreads();
    const float M = s_M, L = s_L;
    float O = 0.f;
    if (nc <= kMaxCachedChunks) {
        for (int c = 0; c < nc; ++c) {
            const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads + h;
            O += outs[pi * kSdsaHeadDim + d] * s_a[c];
        }
    } else {
        for (int c = 0; c < nc; ++c) {
            const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads + h;
            O += outs[pi * kSdsaHeadDim + d] * expf(parts[pi].m - M);
        }
    }
    const float val = O / L;
    if constexpr (Q8) {
        const size_t blk_idx = ((size_t) r * heads + h) * (kSdsaHeadDim / 32) + (size_t) (d >> 5);
        ::basalt::kernels::q8_1_store_fm(val, out_q8, blk_idx, d & 31);
    } else {
        out[((size_t) r * heads + h) * kSdsaHeadDim + d] = val;
    }
}

}  // namespace
}  // namespace basalt::models::mistral5
