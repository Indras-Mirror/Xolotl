// src/prefill/moe_fp4_quant.cuh - the planning kernels (tile offsets, block offsets, rebase) and the FP4
// quantizers (FP32, FP16 and BF16 rows to two-term FP4 tiles) of moe_fp4.cu.
#pragma once

#include "moe_fp4_common.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::prefill::fp4 {
namespace {
// ------------------------------------------------------------------------------------------ planning

__global__ void plan_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ tile_off) {
    if (threadIdx.x != 0) return;
    int t = 0;
    for (int j = 0; j < n; ++j) {
        tile_off[j] = t;
        t += (bounds[j + 1] - bounds[j] + kTileTokens - 1) / kTileTokens;
    }
    tile_off[n] = t;
}

// tile_off and blk_off of n experts (n <= 1024): one block, a scan of each expert's tiles and blocks
__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ tile_off,
                                   int32_t* __restrict__ blk_off, int32_t* __restrict__ blk_gate, int gate_tiles) {
    __shared__ int32_t ts[1024], bs[1024], gs[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    ts[j] = (cnt + kTileTokens - 1) / kTileTokens;
    bs[j] = (cnt + kBlockTiles * kTileTokens - 1) / (kBlockTiles * kTileTokens);
    gs[j] = (cnt + gate_tiles * kTileTokens - 1) / (gate_tiles * kTileTokens);
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {   // inclusive scans
        const int32_t a = j >= o ? ts[j - o] : 0, b = j >= o ? bs[j - o] : 0, c = j >= o ? gs[j - o] : 0;
        __syncthreads();
        ts[j] += a;
        bs[j] += b;
        gs[j] += c;
        __syncthreads();
    }
    if (j < n) {
        tile_off[j + 1] = ts[j];
        blk_off[j + 1] = bs[j];
        if (blk_gate) blk_gate[j + 1] = gs[j];
    }
    if (j == 0) {
        tile_off[0] = 0;
        blk_off[0] = 0;
        if (blk_gate) blk_gate[0] = 0;
    }
}

__global__ void rebase_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ out) {
    const int i = threadIdx.x;
    if (i <= n) out[i] = bounds[i] - bounds[0];
}

// ---------------------------------------------------------------------------------------- quantizer

// The widths built: rows of 2560 / 640 values (an MoE's expert input and output), 5120 / 17408 (a dense MLP's); NBL = the
// 16-value blocks per lane.
// One warp per row: token scale g = amax / (6 * 448); per 16 values a UE4M3 scale of block amax / (6 g); codes
// round to nearest even on x / (scale * g).  A sub-block's 8 bytes hold value j in the low nibble of byte j and value
// j + 8 in the high one (the layout of an NVFP4 weight sub-block).  TOKENS: row r goes to the token planes (codes
// [rows][cols / 2], then scales [rows][cols / 16], gs[r]), else to its expert's tile.  The arithmetic is the same.
// An E2M1 code's magnitude (the low three bits)
__device__ __forceinline__ float e2m1_mag(unsigned c) {
    const unsigned m = c & 7u;
    if (m < 2u) return 0.5f * (float) m;
    return ((m & 1u) ? 1.5f : 1.0f) * (float) (1u << ((m >> 1) - 1u));
}

// 16 values times inv into E2M1 codes (the sub-block layout below)
__device__ __forceinline__ void e2m1_block(const float* x, float inv, uint32_t* w) {
    w[0] = w[1] = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned short c;
        asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
            : "=h"(c) : "f"(x[j] * inv), "f"(x[j + 8] * inv));
        w[j >> 2] |= (uint32_t) (c & 0xff) << (8 * (j & 3));
    }
}

// A sub-block's 16 dequantized values (codes w, scale sd_g) subtracted from x: the residual the second term rounds
__device__ __forceinline__ float e2m1_residual(float* x, const uint32_t* w, float sd_g) {
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned c = (w[(j & 7) >> 2] >> (8 * (j & 3) + (j >= 8 ? 4 : 0))) & 15u;
        const float d = e2m1_mag(c) * sd_g;
        x[j] -= (c & 8u) ? -d : d;
        m = fmaxf(m, fabsf(x[j]));
    }
    return m;
}

// TWO: each row as two terms, its FP4 rounding and the FP4 rounding of what that leaves (one token scale): the planes
// hold 2 * cols values a row, the k-tiles alternating first term / second term of the same 128 columns, so a product
// over them with each weight k-tile used twice is the product with x to about 8 bits.
// 16 consecutive values of a row as floats: FP32, or FP16 (uint16_t bits)
__device__ __forceinline__ void ld16(const float* p, float (&v)[16]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 t = reinterpret_cast<const float4*>(p)[q];
        v[4 * q] = t.x; v[4 * q + 1] = t.y; v[4 * q + 2] = t.z; v[4 * q + 3] = t.w;
    }
}
__device__ __forceinline__ void ld16(const uint16_t* p, float (&v)[16]) {
    const uint4 u0 = reinterpret_cast<const uint4*>(p)[0], u1 = reinterpret_cast<const uint4*>(p)[1];
    const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&words[q]));
        v[2 * q] = f.x; v[2 * q + 1] = f.y;
    }
}

template <int NBL, bool TOKENS, bool TWO = false, class XT = float>
__global__ void quantize_kernel(const XT* __restrict__ x, const int32_t* __restrict__ ids,
                                const int32_t* __restrict__ bounds, const int32_t* __restrict__ tile_off, int n,
                                uint8_t* __restrict__ a4, float* __restrict__ gs, int cols, int64_t ld, int64_t rows) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    int64_t pos = r, tile = 0;
    int rr = 0;
    if (!TOKENS) {
        int lo = 0, hi = n;   // the segment: last j with bounds[j] <= r
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (bounds[mid] <= r) lo = mid; else hi = mid;
        }
        pos = (int64_t) tile_off[lo] * kTileTokens + (r - bounds[lo]);
        tile = pos / kTileTokens;
        rr = (int) (pos % kTileTokens);
    }
    const int nkt = (cols + kKTile - 1) / kKTile * (TWO ? 2 : 1), nb = cols / 16;
    const XT* xr = x + (ids ? ids[r] : r) * ld;
    float bm[NBL];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        float m = 0.0f;
        if (b < nb) {
            float v[16];
            ld16(xr + 16 * b, v);
#pragma unroll
            for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(v[j]));
        }
        bm[i] = m;
        amax = fmaxf(amax, m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[pos] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    uint8_t* tbase = a4 + tile * ((int64_t) nkt * kAStage);
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        if (b >= nb) continue;
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(bm[i] * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
        const float sd_g = sd * g;
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
        if constexpr (TWO) {
            float x[16];
            ld16(xr + 16 * b, x);
            e2m1_block(x, inv, w);
            {   // the second term: the residual, its own E4M3 scale per 16 (largest |value| to 6)
                const float m2 = e2m1_residual(x, w, sd_g);
                const __nv_fp8_storage_t sb2 = __nv_cvt_float_to_fp8(m2 * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                const float sd2 = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb2, __NV_E4M3)));
                const float sd2_g = sd2 * g;
                const float raw_inv2 = sd2_g > 0.0f ? 1.0f / sd2_g : 0.0f;
                const float inv2 = isfinite(raw_inv2) ? raw_inv2 : 0.0f;
                uint32_t w2[2];
                e2m1_block(x, inv2, w2);
                // logical block (2 kt + t) * 8 + b % 8 of 2 nb
                const int b1 = (b / 8) * 16 + (b % 8), b2 = b1 + 8;
                if (TOKENS) {
                    *(uint2*) (a4 + r * cols + 8 * b1) = make_uint2(w[0], w[1]);
                    *(uint2*) (a4 + r * cols + 8 * b2) = make_uint2(w2[0], w2[1]);
                    a4[rows * cols + r * 2 * nb + b1] = (uint8_t) sb;
                    a4[rows * cols + r * 2 * nb + b2] = (uint8_t) sb2;
                } else {
                    const int lb = (b % 8) * 8;
                    uint8_t* k1 = tbase + (int64_t) (2 * (b / 8)) * kAStage;
                    uint8_t* k2 = k1 + kAStage;
                    *(uint2*) (k1 + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
                    k1[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb;
                    *(uint2*) (k2 + rr * 64 + swz(rr, lb)) = make_uint2(w2[0], w2[1]);
                    k2[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb2;
                }
                continue;
            }
        } else {
            float v[16];
            ld16(xr + 16 * b, v);
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] *= inv;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned short c;
                asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
                    : "=h"(c) : "f"(v[j]), "f"(v[j + 8]));
                w[j >> 2] |= (uint32_t) (c & 0xff) << (8 * (j & 3));
            }
        }
        if (TOKENS) {
            *(uint2*) (a4 + r * (cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
            a4[rows * (cols / 2) + r * nb + b] = (uint8_t) sb;
            continue;
        }
        const int kt = b / 8, lb = (b % 8) * 8;
        uint8_t* ktp = tbase + (int64_t) kt * kAStage;
        *(uint2*) (ktp + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
        ktp[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb;
    }
}

// ----------------------------------------------------------------------------------------------- GEMM

// Single-pass fp16 -> two-term FP4 quantizer for small NBL (e.g. cols = 1152 -> NBL = 3): loads each 16-value sub-block
// once as two uint4s (32 B) into registers, finds row amax, then quantizes both FP4 terms without re-reading global memory.
template <int NBL>
__global__ void quantize_f16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ bounds,
                                    const int32_t* __restrict__ tile_off, int n, uint8_t* __restrict__ a4,
                                    float* __restrict__ gs, int cols, int64_t ld, int64_t rows) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows || r >= bounds[n]) return;   // rows past the sorted ones belong to no expert (pairs left out)
    int lo = 0, hi = n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (bounds[mid] <= r) lo = mid; else hi = mid;
    }
    const int64_t pos = (int64_t) tile_off[lo] * kTileTokens + (r - bounds[lo]);
    const int64_t tile = pos / kTileTokens;
    const int rr = (int) (pos % kTileTokens);
    const int nkt = cols / kKTile * 2, nb = cols / 16;
    const uint16_t* xr = x + r * ld;

    float xv[NBL][16];
    float bm[NBL];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        float m = 0.0f;
        if (b < nb) {
            const uint4* p = (const uint4*) (xr + 16 * b);
            const uint4 u0 = p[0], u1 = p[1];
            const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&words[q]));
                xv[i][2 * q] = fv.x;
                xv[i][2 * q + 1] = fv.y;
                m = fmaxf(m, fmaxf(fabsf(fv.x), fabsf(fv.y)));
            }
        }
        bm[i] = m;
        amax = fmaxf(amax, m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[pos] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    uint8_t* tbase = a4 + tile * ((int64_t) nkt * kAStage);
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        if (b >= nb) continue;
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(bm[i] * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
        const float sd_g = sd * g;
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
        e2m1_block(xv[i], inv, w);
        const float m2 = e2m1_residual(xv[i], w, sd_g);
        const __nv_fp8_storage_t sb2 = __nv_cvt_float_to_fp8(m2 * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd2 = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb2, __NV_E4M3)));
        const float sd2_g = sd2 * g;
        const float raw_inv2 = sd2_g > 0.0f ? 1.0f / sd2_g : 0.0f;
        const float inv2 = isfinite(raw_inv2) ? raw_inv2 : 0.0f;
        uint32_t w2[2];
        e2m1_block(xv[i], inv2, w2);
        const int lb = (b % 8) * 8;
        uint8_t* k1 = tbase + (int64_t) (2 * (b / 8)) * kAStage;
        uint8_t* k2 = k1 + kAStage;
        *(uint2*) (k1 + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
        k1[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb;
        *(uint2*) (k2 + rr * 64 + swz(rr, lb)) = make_uint2(w2[0], w2[1]);
        k2[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb2;
    }
}

}  // namespace
}  // namespace basalt::prefill::fp4
