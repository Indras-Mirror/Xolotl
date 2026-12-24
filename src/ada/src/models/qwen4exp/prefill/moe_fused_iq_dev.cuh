// src/models/qwen4exp/prefill/moe_fused_iq_dev.cuh - the device helpers of moe_fused_iq.cu: the activation quantizer,
// the cp.async and ldmatrix wrappers, the load stage that decodes a sub-block into int8 and scales, and v2's raw-byte
// decoders.
#pragma once

#include "moe_fused_iq_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "xolotl/ggml/ggml_common.h"

#include <cstdint>

namespace xolotl::prefill::fused {
namespace {

// ---- activations in natural order: one warp per 64 values
__global__ void quant_act_nat_kernel(const float* __restrict__ x, int64_t nblk, uint8_t* __restrict__ xa) {
    const int64_t w = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (w >= nblk) return;
    const float v0 = x[w * 64 + lane], v1 = x[w * 64 + 32 + lane];
    float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
        a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
    }
    const int q0 = a0 > 0.0f ? __float2int_rn(v0 * (127.0f / a0)) : 0;
    const int q1 = a1 > 0.0f ? __float2int_rn(v1 * (127.0f / a1)) : 0;
    int s0 = q0, s1 = q1;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    }
    uint8_t* out = xa + w * AB;
    out[lane] = (uint8_t) (int8_t) q0;
    out[32 + lane] = (uint8_t) (int8_t) q1;
    const float d0 = a0 / 127.0f, d1 = a1 / 127.0f;
    if (lane == 0) *(float4*) (out + 64) = make_float4(d0, d1, d0 * (float) s0, d1 * (float) s1);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
// d = MAGIC + A (16 x 32 s8, row) * B (32 x 8 s8, col): the int32 dot with the magic bias already added (the C
// operand), so as_float(d) - 1.5 * 2^23 is the dot as a float
__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MAGIC));
}
// the same at m16n8k16 (A 16 x 16, B 16 x 8)
__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(MAGIC));
}
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
// four 8 x 16-byte matrices, row addresses from lanes 0-7, 8-15, 16-23, 24-31: lane (g, t) gets bytes 4t..4t+3 of row g
// of each - an mma fragment
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}

// ---- the load stage: a 32-value sub-block's bytes into registers, then int8 and scales
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return ld16(p) | (ld16(p + 2) << 16); }
__device__ __forceinline__ float half_at(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }
// llama.cpp's sign unpacking: 7 bits of signs, the 8th their parity (bit 7 of v may be anything)
__device__ __forceinline__ uint32_t unpack_ksigns(uint32_t v) {
    v &= 0xFF;
    const uint32_t p = __popc(v) & 1;
    return (v ^ p << 7) * 0x01010101u;
}
// 8 bytes of a codebook entry with the sign byte `s` (broadcast) applied: bits 0-3 to .x, 4-7 to .y
__device__ __forceinline__ void signed8(uint32_t gx, uint32_t gy, uint32_t s, uint32_t& qx, uint32_t& qy) {
    const uint32_t m0 = __vcmpne4(s & 0x08040201u, 0), m1 = __vcmpne4(s & 0x80402010u, 0);
    qx = __vsub4(gx ^ m0, m0);
    qy = __vsub4(gy ^ m1, m1);
}
// 8 nibbles of q4 through a 16-entry int8 table (4 words): the low nibbles' values in .x, the high ones' in .y
__device__ __forceinline__ void table16(uint32_t q4, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t l = __byte_perm(t[0], t[1], q4 >> sh), h = __byte_perm(t[2], t[3], q4 >> sh);
        tmp[i] = __byte_perm(l, h, sel >> sh);
    }
    lo = __byte_perm(tmp[0], tmp[1], 0x6420);
    hi = __byte_perm(tmp[0], tmp[1], 0x7531);
}

// Raw bytes of sub-block `ib` of the block at `bp` (IQ: the 256-value super-block, ib 0..7; Q2_0: the 64-value block,
// ib 0..1; IQ4_NL: the 32-value block).
template <int T> __device__ __forceinline__ void load_unit(const uint8_t* bp, int ib, uint32_t (&w)[5]) {
    if constexpr (T == T_IQ2_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp);
    } else if constexpr (T == T_IQ2_XS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16);
    } else if constexpr (T == T_IQ2_S) {
        w[0] = ld32(bp + 2 + 4 * ib); w[1] = ld32(bp + 34 + 4 * ib);
        w[2] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) | ((uint32_t) bp[74 + ib] << 24);
    } else if constexpr (T == T_IQ3_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld32(bp + 66 + 4 * ib); w[3] = ld16(bp);
    } else if constexpr (T == T_IQ3_S) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld32(bp + 74 + 4 * ib);
        w[3] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) | ((uint32_t) ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 15) << 24);
    } else if constexpr (T == T_IQ4_XS) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32(bp + 8 + 16 * ib + 4 * k);
        const uint32_t ls = ((bp[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((ld16(bp + 2) >> (2 * ib)) & 3) << 4);
        w[4] = ld16(bp) | (ls << 16);
    } else if constexpr (T == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32(bp + 2 + 4 * k);
        w[4] = ld16(bp);
    } else {   // Q2_0
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp);
    }
}

// The sub-block as 32 int8 (q[0..7], natural order) and its scales (s0: values 0-15, s1: 16-31).
template <int T>
__device__ __forceinline__ void convert(const uint32_t (&w)[5], const uint8_t* grid, const uint32_t (&kv)[4],
                                        uint32_t (&q)[8], float& s0, float& s1) {
    if constexpr (T == T_IQ2_XXS) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[(w[0] >> (8 * l)) & 255];
            signed8(e.x, e.y, unpack_ksigns(w[1] >> (7 * l)), q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = half_at(w[2]) * (float) ((w[1] >> 27) | 1) * 0.125f;
    } else if constexpr (T == T_IQ2_XS) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t c = (w[l >> 1] >> (16 * (l & 1))) & 0xFFFF;
            const uint2 e = g[c & 511];
            signed8(e.x, e.y, unpack_ksigns(c >> 9), q[2 * l], q[2 * l + 1]);
        }
        const float d = half_at(w[2]);
        const uint32_t sc = w[2] >> 16;
        s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
        s1 = d * (float) (2 * ((sc >> 4) & 15) + 1) * 0.125f;
    } else if constexpr (T == T_IQ2_S) {
        const uint2* g = (const uint2*) grid;
        const uint32_t qh = (w[2] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[((w[0] >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
            signed8(e.x, e.y, ((w[1] >> (8 * l)) & 255) * 0x01010101u, q[2 * l], q[2 * l + 1]);
        }
        const float d = half_at(w[2]);
        const uint32_t sc = w[2] >> 24;
        s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
        s1 = d * (float) (2 * (sc >> 4) + 1) * 0.125f;
    } else if constexpr (T == T_IQ3_XXS) {
        const uint32_t* g = (const uint32_t*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
            signed8(g[i0], g[i1], unpack_ksigns(w[2] >> (7 * l)), q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = half_at(w[3]) * (float) (2 * (w[2] >> 28) + 1) * 0.25f;
    } else if constexpr (T == T_IQ3_S) {
        const uint32_t* g = (const uint32_t*) grid;
        const uint32_t qh = (w[3] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
            signed8(g[i0 | ((qh << (8 - 2 * l)) & 256)], g[i1 | ((qh << (7 - 2 * l)) & 256)],
                    ((w[2] >> (8 * l)) & 255) * 0x01010101u, q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = half_at(w[3]) * (float) (1 + 2 * (w[3] >> 24));
    } else if constexpr (T == T_IQ4_XS || T == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 4; ++k) table16(w[k], kv, q[k], q[4 + k]);
        s0 = s1 = T == T_IQ4_XS ? half_at(w[4]) * (float) ((int) (w[4] >> 16) - 32) : half_at(w[4]);
    } else {   // Q2_0: code - 1 via a byte table {-1, 0, 1, 2}
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t c = (w[h >> 1] >> (16 * (h & 1))) & 0xFFFF;
            const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777);
            const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777);
            q[2 * h] = __byte_perm(qe, qo, 0x5140);
            q[2 * h + 1] = __byte_perm(qe, qo, 0x7362);
        }
        s0 = s1 = half_at(w[2]);
    }
}

template <int T> __device__ __forceinline__ const void* grid_src() {
    if constexpr (T == T_IQ2_XXS) return iq2xxs_grid;
    else if constexpr (T == T_IQ2_XS) return iq2xs_grid;
    else if constexpr (T == T_IQ2_S) return iq2s_grid;
    else if constexpr (T == T_IQ3_XXS) return iq3xxs_grid;
    else if constexpr (T == T_IQ3_S) return iq3s_grid;
    else return nullptr;
}

// ---- v2's helpers
__device__ __forceinline__ void cp4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
}
// 32 bits at an even offset of shared memory
__device__ __forceinline__ uint32_t lds32_2a(const uint8_t* sm, uint32_t off) {
    const uint32_t* q = (const uint32_t*) (sm + (off & ~3u));
    return __byte_perm(q[0], q[1], (off & 2u) ? 0x5432u : 0x3210u);
}
__device__ __forceinline__ uint32_t lds16(const uint8_t* sm, uint32_t off) { return *(const uint16_t*) (sm + off); }
// four codebook bytes with sign bits `nib` (bit k: byte k negative); the codebooks' bytes are 1..62, so the
// per-byte negation (b ^ 0xFF) + 1 never carries into the next byte
__device__ __forceinline__ uint32_t signed4(uint32_t gw, uint32_t nib) {
    const uint32_t s01 = (nib * 0x00204081u) & 0x01010101u;
    return (gw ^ (s01 * 0xFFu)) + s01;
}
// the sign bits of 4-value entry `hn` (0, 1) of an 8-value group with 7 stored sign bits `s7` (the 8th their parity)
__device__ __forceinline__ uint32_t ksign_nib(uint32_t s7, uint32_t hn) {
    return ((s7 >> (4 * hn)) & 15u) | (((uint32_t) __popc(s7) & hn) << 3);
}
// Lane t's part of an A fragment row for 32-value sub-block `ib` of the raw unit at shared offset `ro`: `lo` the
// values 4t..4t+3, `hi` the values 16 + 4t.., and the scales of the sub-block's two halves (for Q4_K, `dw0` is d*sc
// and `dw1` is -dmin*m).  For split super-blocks (IQ4_XS, Q4_K), `hro` is the super-block header offset in shared
// memory and `ro` is the current half's qs offset (64 bytes, sub-blocks j = ib & 3).  For Q8_0, `ro` is a 64-value
// pair of 34-byte blocks (sub-block ib & 1).
template <int WT>
__device__ __forceinline__ void v2_dec(const uint8_t* sm, uint32_t ro, uint32_t hro, int ib, uint32_t t,
                                       const uint32_t* grid, const uint32_t (&kv)[4], float ds, uint32_t& lo,
                                       uint32_t& hi, float& dw0, float& dw1) {
    const uint32_t l = t >> 1, hn = t & 1;   // the 8-value group of the 16 values, the entry's half of it
    if constexpr (WT == T_IQ3_XXS) {
        const uint32_t qa = sm[ro + 2 + 8 * ib + t], qb = sm[ro + 6 + 8 * ib + t];
        const uint32_t w2 = lds32_2a(sm, ro + 66 + 4 * ib);
        lo = signed4(grid[qa], ksign_nib((w2 >> (7 * l)) & 127u, hn));
        hi = signed4(grid[qb], ksign_nib((w2 >> (7 * l + 14)) & 127u, hn));
        dw0 = dw1 = ds * (float) (2 * (w2 >> 28) + 1);
    } else if constexpr (WT == T_IQ3_S) {
        const uint32_t qa = sm[ro + 2 + 8 * ib + t], qb = sm[ro + 6 + 8 * ib + t], qh = sm[ro + 66 + ib];
        const uint32_t sa = sm[ro + 74 + 4 * ib + l], sb = sm[ro + 76 + 4 * ib + l];
        lo = signed4(grid[qa | (((qh >> t) & 1u) << 8)], (sa >> (4 * hn)) & 15u);
        hi = signed4(grid[qb | (((qh >> (4 + t)) & 1u) << 8)], (sb >> (4 * hn)) & 15u);
        const uint32_t sc = (sm[ro + 106 + (ib >> 1)] >> (4 * (ib & 1))) & 15u;
        dw0 = dw1 = ds * (float) (2 * sc + 1);
    } else if constexpr (WT == T_IQ2_XXS) {
        const uint32_t qa = sm[ro + 2 + 8 * ib + l], qb = sm[ro + 4 + 8 * ib + l];
        const uint32_t w1 = lds32_2a(sm, ro + 6 + 8 * ib);
        lo = signed4(grid[2 * qa + hn], ksign_nib((w1 >> (7 * l)) & 127u, hn));
        hi = signed4(grid[2 * qb + hn], ksign_nib((w1 >> (7 * l + 14)) & 127u, hn));
        dw0 = dw1 = ds * (float) (2 * (w1 >> 28) + 1);
    } else if constexpr (WT == T_IQ2_XS) {
        const uint32_t ca = lds16(sm, ro + 2 + 8 * ib + 2 * l), cb = lds16(sm, ro + 6 + 8 * ib + 2 * l);
        lo = signed4(grid[2 * (ca & 511u) + hn], ksign_nib(ca >> 9, hn));
        hi = signed4(grid[2 * (cb & 511u) + hn], ksign_nib(cb >> 9, hn));
        const uint32_t sc = sm[ro + 66 + ib];
        dw0 = ds * (float) (2 * (sc & 15u) + 1);
        dw1 = ds * (float) (2 * (sc >> 4) + 1);
    } else if constexpr (WT == T_IQ2_S) {
        const uint32_t qh = sm[ro + 66 + ib];
        const uint32_t qa = sm[ro + 2 + 4 * ib + l] | (((qh >> (2 * l)) & 3u) << 8);
        const uint32_t qb = sm[ro + 4 + 4 * ib + l] | (((qh >> (2 * l + 4)) & 3u) << 8);
        const uint32_t sa = sm[ro + 34 + 4 * ib + l], sb = sm[ro + 36 + 4 * ib + l];
        lo = signed4(grid[2 * qa + hn], (sa >> (4 * hn)) & 15u);
        hi = signed4(grid[2 * qb + hn], (sb >> (4 * hn)) & 15u);
        const uint32_t sc = sm[ro + 74 + ib];
        dw0 = ds * (float) (2 * (sc & 15u) + 1);
        dw1 = ds * (float) (2 * (sc >> 4) + 1);
    } else if constexpr (WT == T_IQ4_XS) {
        const uint32_t j = (uint32_t) ib & 3u;
        table16(lds32_2a(sm, ro + 16 * j + 4 * t), kv, lo, hi);
        const uint32_t sh = lds16(sm, hro + 2);
        const uint32_t sl = (sm[hro + 4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u;
        const int ls = (int) (sl | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        dw0 = dw1 = ds * (float) ls;
    } else if constexpr (WT == T_Q4_K) {
        const uint32_t j = (uint32_t) ib & 3u;
        const uint32_t qo = ro + 32 * (j >> 1);
        const uint32_t w0 = lds32_2a(sm, qo + 4 * t), w1 = lds32_2a(sm, qo + 16 + 4 * t);
        if (j & 1u) {
            lo = (w0 >> 4) & 0x0F0F0F0Fu;
            hi = (w1 >> 4) & 0x0F0F0F0Fu;
        } else {
            lo = w0 & 0x0F0F0F0Fu;
            hi = w1 & 0x0F0F0F0Fu;
        }
        const uint32_t so = hro + 4;
        int sc, m;
        if (ib < 4) {
            sc = sm[so + ib] & 63;
            m = sm[so + ib + 4] & 63;
        } else {
            sc = (sm[so + ib + 4] & 15) | ((sm[so + ib - 4] >> 6) << 4);
            m = (sm[so + ib + 4] >> 4) | ((sm[so + ib] >> 6) << 4);
        }
        dw0 = half_at(lds16(sm, hro)) * (float) sc;
        dw1 = -half_at(lds16(sm, hro + 2)) * (float) m;
    } else if constexpr (WT == T_Q8_0) {
        const uint32_t bo = ro + 34 * ((uint32_t) ib & 1u);
        lo = lds32_2a(sm, bo + 2 + 4 * t);
        hi = lds32_2a(sm, bo + 18 + 4 * t);
        dw0 = dw1 = half_at(lds16(sm, bo));
    } else if constexpr (WT == T_IQ4_NL) {
        const uint32_t bo = ro + 18 * ib;
        table16(lds32_2a(sm, bo + 2 + 4 * t), kv, lo, hi);
        dw0 = dw1 = half_at(lds16(sm, bo));
    } else {   // Q2_0: a byte is four codes; code - 1 through a byte table
        const uint32_t bo = ro + 18 * (ib >> 1), co = bo + 2 + 8 * (ib & 1) + t;
        auto four = [](uint32_t c) {
            c = (c | (c << 4)) & 0x0F0Fu;
            return __byte_perm(0x020100FFu, 0u, (c | (c << 2)) & 0x3333u);
        };
        lo = four(sm[co]);
        hi = four(sm[co + 4]);
        dw0 = dw1 = half_at(lds16(sm, bo));
    }
}
#endif
}  // namespace
}  // namespace xolotl::prefill::fused
