// ncx_codec.cuh - device-side decoders for the .strata v3.1 weight codecs (S2_E8P, S3_K, S4_K, S6_K, S8_K, MXFP4).
// Layout follows 02_BINARY_CONTAINER_AND_CODEC_WIRE_SPEC.md and is checked against the pack's Section 5
// golden vectors (ncx s5check).
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(STRATA_USE_HIP)
// HIP has no __ldcs(uint4): streaming (non-temporal) 16-byte load through the builtin on a native vector type
__device__ __forceinline__ uint4 ncx_ldcs_u4(const uint4* p) {
    typedef unsigned int ncx_u32x4 __attribute__((ext_vector_type(4)));
    const ncx_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const ncx_u32x4*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}
#else
__device__ __forceinline__ uint4 ncx_ldcs_u4(const uint4* p) { return __ldcs(p); }
#endif
#include <cstdint>

namespace ncx {

enum : int { DC_S3 = 3, DC_S4 = 4, DC_S6 = 6, DC_E8P = 7, DC_S8 = 8, DC_MX = 9 };
// UE8M0 block scale: 2^(e-127); the pack defines e == 255 as 0 (not NaN / inf)
__device__ __forceinline__ float ue8m0_f(int e) { return e == 255 ? 0.0f : ldexpf(1.0f, e - 127); }

__device__ __constant__ float kE2M1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                           -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// E2M1 nibble -> value without a data-dependent constant-memory lookup (that serialises across a warp)
__device__ __forceinline__ float e2m1_val(uint32_t nib) {
    const uint32_t e = (nib >> 1) & 3u, m = nib & 1u;
    // e == 0: 0.5*m (subnormal), else (1 + 0.5 m) * 2^(e-1)
    const float mag = e ? (1.0f + 0.5f * (float)m) * (float)(1u << (e - 1u)) : 0.5f * (float)m;
    return (nib & 8u) ? -mag : mag;
}

__host__ __device__ __forceinline__ int sb_bytes(int code) {
    switch (code) {
        case DC_E8P: return 70;
        case DC_S3: return 102;
        case DC_S4: return 134;
        case 5: return 166;
        case DC_S6: return 198;
        case DC_S8: return 262;
        default: return 0;
    }
}

__device__ __forceinline__ float ld_half_le(const uint8_t* p) {
    uint16_t u = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return __half2float(__ushort_as_half(u));
}

// weight t (0..255) of one 256-weight superblock
__device__ __forceinline__ float sb_dec(int code, const uint8_t* sb, int t, const uint8_t* e8p) {
    const float D = ld_half_le(sb);
    const float eff = D * ((float)sb[2 + (t >> 6)] * (1.0f / 255.0f));
    switch (code) {
        case DC_S8: return eff * (float)(int8_t)sb[6 + t];
        case DC_S6: {
            const int q = ((sb[6 + (t >> 1)] >> (4 * (t & 1))) & 0xF) | (((sb[134 + (t >> 2)] >> (2 * (t & 3))) & 3) << 4);
            return eff * ((float)q - 31.5f);
        }
        case DC_S4: {
            const int q = (sb[6 + (t >> 1)] >> (4 * (t & 1))) & 0xF;
            return eff * ((float)q - 7.5f);
        }
        case DC_S3: {
            const int q = ((sb[6 + (t >> 2)] >> (2 * (t & 3))) & 3) | (((sb[70 + (t >> 3)] >> (t & 7)) & 1) << 2);
            return eff * ((float)q - 3.5f);
        }
        case DC_E8P: {
            const int b = t >> 3, k = t & 7;
            const uint8_t idx = sb[6 + 2 * b], sg = sb[7 + 2 * b];
            const float mag = (float)e8p[idx * 8 + k];
            if (mag == 0.f) return 0.f;
            return eff * (((sg >> k) & 1) ? -mag : mag);
        }
        default: return 0.f;
    }
}

// element (row, col) of a [rows, cols] matrix in `code` (base = start of the matrix bytes)
__device__ __forceinline__ float mat_dec(int code, const uint8_t* base, int rows, int cols, int row, int col,
                                         const uint8_t* e8p) {
    if (code == DC_MX) {
        const uint8_t* w = base;
        const uint8_t* s = base + (size_t)rows * (cols >> 1);
        const uint8_t byte = w[(size_t)row * (cols >> 1) + (col >> 1)];
        const int nib = (col & 1) ? (byte >> 4) : (byte & 15);
        const int e = s[(size_t)row * (cols >> 5) + (col >> 5)];
        return kE2M1[nib] * ue8m0_f(e);
    }
    const size_t el = (size_t)row * (size_t)cols + (size_t)col;
    const uint8_t* sb = base + (el >> 8) * (size_t)sb_bytes(code);
    return sb_dec(code, sb, (int)(el & 255), e8p);
}

// Warp-cooperative dot of one 256-weight superblock slice of a matrix row with x[0..255] (smem/global float, indexed
// from the slice start): lane l owns weights 8l..8l+7, so every code reads a few contiguous bytes per lane.
//   rowbase: SK codes -> start of the row's superblocks; MXFP4 -> (base, rows, K) are used instead
__device__ __forceinline__ float lane_dot_sb(int code, const uint8_t* base, int rows, int K, int row, int sbi, const float* xs, int lane,
                                             const uint8_t* e8p) {
    const float4 xa = *reinterpret_cast<const float4*>(xs + lane * 8);
    const float4 xb = *reinterpret_cast<const float4*>(xs + lane * 8 + 4);
    const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    float acc = 0.f;
    if (code == DC_MX) {
        const uint8_t* p0 = base + (size_t)row * (K >> 1) + (size_t)sbi * 128;
        const uint8_t* sc = base + (size_t)rows * (K >> 1) + (size_t)row * (K >> 5) + (size_t)sbi * 8;
        const uint32_t nb = *reinterpret_cast<const uint32_t*>(p0 + lane * 4);
        const float m = ue8m0_f((int)sc[lane >> 2]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = (nb >> (8 * j)) & 0xFFu;
            acc = fmaf(e2m1_val(byte & 15), xv[2 * j], acc);
            acc = fmaf(e2m1_val(byte >> 4), xv[2 * j + 1], acc);
        }
        return acc * m;
    }
    const uint8_t* sb = base + ((size_t)row * (K >> 8) + (size_t)sbi) * (size_t)sb_bytes(code);
    const float eff = ld_half_le(sb) * ((float)sb[2 + (lane >> 3)] * (1.0f / 255.0f));
    if (code == DC_E8P) {
        const uint16_t v = *reinterpret_cast<const uint16_t*>(sb + 6 + 2 * lane);
        const uint2 tv = *reinterpret_cast<const uint2*>(e8p + (v & 255u) * 8);
        const uint32_t sg = v >> 8;
        const uint32_t mw[2] = {tv.x, tv.y};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float mag = (float)((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
            acc = fmaf(((sg >> k) & 1u) ? -mag : mag, xv[k], acc);
        }
        return acc * eff;
    }
    if (code == DC_S3) {
        const uint16_t lo = *reinterpret_cast<const uint16_t*>(sb + 6 + 2 * lane);
        const uint32_t hi = sb[70 + lane];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q = ((lo >> (2 * k)) & 3u) | (((hi >> k) & 1u) << 2);
            acc = fmaf((float)q - 3.5f, xv[k], acc);
        }
        return acc * eff;
    }
    // generic fallback (other codes): per element
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc = fmaf(sb_dec(code, sb, lane * 8 + k, e8p), xv[k], acc);
    return acc;
}

// ---- the same dot split into explicit load phases so that many independent chains can be in flight at once ----
struct SbRaw {
    float eff;
    uint32_t a, b, c;
};
// phase 1: header + payload (independent global loads)
__device__ __forceinline__ void sb_load1(int code, const uint8_t* base, int rows, int K, int row, int sbi, int lane, SbRaw& r) {
    if (code == DC_MX) {
        const uint8_t* p0 = base + (size_t)row * (K >> 1) + (size_t)sbi * 128;
        const uint8_t* sc = base + (size_t)rows * (K >> 1) + (size_t)row * (K >> 5) + (size_t)sbi * 8;
        r.a = *reinterpret_cast<const uint32_t*>(p0 + lane * 4);
        r.eff = ue8m0_f((int)sc[lane >> 2]);
        return;
    }
    const uint8_t* sb = base + ((size_t)row * (K >> 8) + (size_t)sbi) * (size_t)sb_bytes(code);
    r.eff = ld_half_le(sb) * ((float)sb[2 + (lane >> 3)] * (1.0f / 255.0f));
    r.a = *reinterpret_cast<const uint16_t*>(sb + 6 + 2 * lane);
    r.b = (code == DC_S3) ? (uint32_t)sb[70 + lane] : 0u;
}
// phase 2: dependent gather (E8P magnitude table)
__device__ __forceinline__ void sb_load2(int code, SbRaw& r, const uint8_t* e8p) {
    if (code == DC_E8P) {
        const uint2 tv = *reinterpret_cast<const uint2*>(e8p + (r.a & 255u) * 8);
        r.b = tv.x;
        r.c = tv.y;
    }
}
// phase 3: arithmetic
__device__ __forceinline__ void load_x8(const float* xs, int lane, float (&xv)[8]) {
    const float4 xa = *reinterpret_cast<const float4*>(xs + lane * 8);
    const float4 xb = *reinterpret_cast<const float4*>(xs + lane * 8 + 4);
    xv[0] = xa.x; xv[1] = xa.y; xv[2] = xa.z; xv[3] = xa.w; xv[4] = xb.x; xv[5] = xb.y; xv[6] = xb.z; xv[7] = xb.w;
}
__device__ __forceinline__ float sb_dot_x(int code, const SbRaw& r, const float (&xv)[8]) {
    float acc = 0.f;
    if (code == DC_MX) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = (r.a >> (8 * j)) & 0xFFu;
            acc = fmaf(e2m1_val(byte & 15), xv[2 * j], acc);
            acc = fmaf(e2m1_val(byte >> 4), xv[2 * j + 1], acc);
        }
        return acc * r.eff;
    }
    if (code == DC_E8P) {
        const uint32_t sg = r.a >> 8;
        const uint32_t mw[2] = {r.b, r.c};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float mag = (float)((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
            acc = fmaf(((sg >> k) & 1u) ? -mag : mag, xv[k], acc);
        }
        return acc * r.eff;
    }
    // S3_K
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t q = ((r.a >> (2 * k)) & 3u) | (((r.b >> k) & 1u) << 2);
        acc = fmaf((float)q - 3.5f, xv[k], acc);
    }
    return acc * r.eff;
}
// ---- int8 activation path (the pack's recipe: signed int8 weights x int8 activations with dp4a) ----
// per-byte mask 0xFF where the sign bit i (0..3) of s4 is set
__device__ __forceinline__ uint32_t sign_mask4(uint32_t s4) { return ((s4 * 0x00204081u) & 0x01010101u) * 0xFFu; }
// -mag where m = 0xFF, mag where m = 0 (per byte, no cross-byte carry; -0 stays 0)
__device__ __forceinline__ uint32_t neg_bytes(uint32_t mag, uint32_t m) { return __vsub4(mag ^ m, m); }
// 4 E2M1 nibbles (low 16 bits of nb) -> 4 signed int8 holding 2 x value
__device__ __forceinline__ uint32_t e2m1x2_4(uint32_t nb) {
    const uint32_t mag = __byte_perm(0x03020100u, 0x0C080604u, nb & 0x7777u);
    const uint32_t s = (nb >> 3) & 0x1111u;
    const uint32_t m = ((s & 1u) | ((s << 4) & 0x100u) | ((s << 8) & 0x10000u) | ((s << 12) & 0x1000000u)) * 0xFFu;
    return neg_bytes(mag, m);
}
// lane contribution of one 256-weight superblock slice: x given as two int32 (8 int8) and the float scale of its 64-group
__device__ __forceinline__ float sb_dot_q(int code, const SbRaw& r, int xq0, int xq1, float xs) {
    if (code == DC_E8P) {
        const uint32_t sg = r.a >> 8;
        const uint32_t w0 = neg_bytes(r.b, sign_mask4(sg & 0xFu));
        const uint32_t w1 = neg_bytes(r.c, sign_mask4((sg >> 4) & 0xFu));
        const int dp = __dp4a((int)w1, xq1, __dp4a((int)w0, xq0, 0));
        return (float)dp * (r.eff * xs);
    }
    if (code == DC_MX) {
        const int dp = __dp4a((int)e2m1x2_4(r.a >> 16), xq1, __dp4a((int)e2m1x2_4(r.a & 0xFFFFu), xq0, 0));
        return (float)dp * (0.5f * r.eff * xs);
    }
    // S3_K: q in 0..7, value q - 3.5 = (2q - 7) / 2
    uint32_t w0 = 0, w1 = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t qa = ((r.a >> (2 * k)) & 3u) | (((r.b >> k) & 1u) << 2);
        const uint32_t qb = ((r.a >> (2 * (k + 4))) & 3u) | (((r.b >> (k + 4)) & 1u) << 2);
        w0 |= (uint32_t)((int)(2 * qa) - 7 & 0xFF) << (8 * k);
        w1 |= (uint32_t)((int)(2 * qb) - 7 & 0xFF) << (8 * k);
    }
    const int dp = __dp4a((int)w1, xq1, __dp4a((int)w0, xq0, 0));
    return (float)dp * (0.5f * r.eff * xs);
}
// quantise 4 floats held by a lane of a 16-lane group (group = 64 values) to int8 with a per-group scale; returns the packed word
__device__ __forceinline__ uint32_t quant4_group(const float (&v)[4], int lane, float* scale_out) {
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float sc = am > 0.f ? am * (1.0f / 127.0f) : 1.0f;
    const float inv = 1.0f / sc;
    uint32_t w = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(v[i] * inv);
        q = max(-127, min(127, q));
        w |= (uint32_t)(q & 0xFF) << (8 * i);
    }
    *scale_out = sc;
    (void)lane;
    return w;
}

__device__ __forceinline__ float sb_dot(int code, const SbRaw& r, const float* xs, int lane) {
    float xv[8];
    load_x8(xs, lane, xv);
    return sb_dot_x(code, r, xv);
}

}  // namespace ncx
