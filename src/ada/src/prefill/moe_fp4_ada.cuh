// src/prefill/moe_fp4_ada.cuh - Ada (sm_89) NVFP4 MoE prefill fallback.
#pragma once

#include "xolotl/core/progress.hpp"
#include "xolotl/log.hpp"
#include "xolotl/prefill/moe_fp4.hpp"

namespace xolotl::prefill::fp4 {
namespace {
// Ada Lovelace (sm_89): native mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 over in-place NVFP4 blobs.
// Activations are stored row-major as FP16 (no FP4 double-term quantization); weights unpack E2M1 * UE4M3 directly
// into FP16 pairs per 16-value sub-block in registers, matching NVFP4 precision with full FP32 accumulation.
constexpr int kAdaBT = 128;          // 2 x kTileTokens (matches plan_blocks_kernel / max_blocks)
constexpr int kAdaBR = 128;          // 128 weight rows per CTA (64 gate + 64 up for SWIGLU)
constexpr int kAdaBK = 64;           // 64 K per stage (1 NVFP4 block = 36 B = 4 x k16 MMA steps)
constexpr int kAdaThreads = 256;
constexpr int kAdaNS = 2;
constexpr int kAdaAStride = kAdaBK * 2;                   // 128 B
constexpr int kAdaAStage = kAdaBT * kAdaAStride;          // 16384 B
constexpr int kAdaBBlockBytes = 36;                       // 4 E4M3 scales + 32 B E2M1 codes per 64 K
constexpr int kAdaBRowStride = 64;                        // covers up to 12 B align pad + 36 B = 48 B
constexpr int kAdaBStage = kAdaBR * kAdaBRowStride;       // 8192 B
constexpr int kAdaSmem = kAdaNS * (kAdaAStage + kAdaBStage);  // 49152 B

__device__ __forceinline__ void mma16816(float* c, const unsigned* a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t e2m1_f16_bits(uint32_t q) {
    const uint32_t s = (q & 8u) << 12;
    const uint32_t m = q & 7u;
    const uint32_t mag = (m == 0u) ? 0u : (m == 1u ? 0x3800u : (0x3800u + (m << 9)));
    return s | mag;
}

__device__ __forceinline__ uint32_t ue4m3_f16x2(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t d;
    asm("{ .reg .b32 r, z; .reg .b16 t; prmt.b32 r, %1, 0, 0x4400; cvt.u16.u32 t, r; cvt.rn.f16x2.e4m3x2 %0, t;"
        " and.b32 %0, %0, 0x7FFF7FFF; mov.b32 z, 0; max.f16x2 %0, %0, z; }" : "=r"(d) : "r"(x));
    return d;
#else
    return xolotl::kernels::ue4m3_f16x2_sm86(x);
#endif
}

__device__ __forceinline__ uint32_t hmul2_u(uint32_t a, uint32_t b) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ int swa_ada(int rr, int lb) { return rr * kAdaAStride + (lb ^ ((rr & 7) << 4)); }

__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ tile_off,
                                   int32_t* __restrict__ blk_off) {
    __shared__ int32_t ts[1024], bs[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    ts[j] = (cnt + kTileTokens - 1) / kTileTokens;
    bs[j] = (cnt + kAdaBT - 1) / kAdaBT;
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int32_t a = j >= o ? ts[j - o] : 0, b = j >= o ? bs[j - o] : 0;
        __syncthreads();
        ts[j] += a;
        bs[j] += b;
        __syncthreads();
    }
    if (j < n) {
        tile_off[j + 1] = ts[j];
        blk_off[j + 1] = bs[j];
    }
    if (j == 0) {
        tile_off[0] = 0;
        blk_off[0] = 0;
    }
}

__global__ void plan_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ tile_off) {
    if (threadIdx.x != 0) return;
    int t = 0;
    for (int j = 0; j < n; ++j) {
        tile_off[j] = t;
        t += (bounds[j + 1] - bounds[j] + kTileTokens - 1) / kTileTokens;
    }
    tile_off[n] = t;
}

__global__ void rebase_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ out) {
    const int i = threadIdx.x;
    if (i <= n) out[i] = bounds[i] - bounds[0];
}

__global__ void f32_to_f16_rows_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                       int64_t rows, int cols, int64_t ld, uint16_t* __restrict__ out,
                                       float* __restrict__ gs) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int n4 = cols >> 2;
    const int64_t sr = ids ? ids[r] : r;
    const float4* src = reinterpret_cast<const float4*>(x + sr * ld);
    uint2* dst = reinterpret_cast<uint2*>(out + r * cols);

    float amax = 0.0f;
    for (int c4 = tid; c4 < n4; c4 += 256) {
        const float4 v = src[c4];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float smax[8];
    if (lane == 0) smax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float w = lane < 8 ? smax[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, o));
        if (lane == 0) smax[0] = w;
    }
    __syncthreads();
    const float row_amax = smax[0];
    const bool extreme = gs != nullptr && (row_amax > 1024.0f || (row_amax > 0.0f && row_amax < 1e-3f));
    const float g = extreme ? row_amax : 1.0f;
    if (tid == 0 && gs) gs[r] = g;
    const float raw_inv = extreme ? 1.0f / g : 1.0f;
    const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
    for (int c4 = tid; c4 < n4; c4 += 256) {
        const float4 v = src[c4];
        const __half2 h0 = __float22half2_rn(make_float2(v.x * inv, v.y * inv));
        const __half2 h1 = __float22half2_rn(make_float2(v.z * inv, v.w * inv));
        dst[c4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
}

__global__ void fill_ones_kernel(float* __restrict__ gs, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gs[i] = 1.0f;
}

struct AdaGemmArgs {
    const uint8_t* blob[kMaxExperts];
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off, tail_off;
    const uint16_t* a16;
    const float* gs;
    const int32_t *bounds, *blk_off, *ids, *dst_ids;
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    int n, w_cols, half;
    float cg, cu, swiglu_limit;
    bool gelu;
};

template <bool SWIGLU>
__device__ __forceinline__ int ada_b_row(int rb, int sr, int half) {
    return SWIGLU ? (sr < 64 ? rb * 64 + sr : half + rb * 64 + (sr - 64)) : rb * kAdaBR + sr;
}
template <bool SWIGLU>
__device__ __forceinline__ int ada_b_tile_row(int warp_n, int r) {
    return SWIGLU ? (r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8) : warp_n * 32 + r * 8;
}

__device__ __forceinline__ float ada_fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float ada_fast_sigmoid(float x) {
    float t, e, d, r;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(x));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}
__device__ __forceinline__ float ada_gelu_gate(float g, float u, float4 s) {
    g *= s.x;
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * (u * s.y) * s.z;
}
__device__ __forceinline__ float ada_swiglu_cap(float g, float u, float4 s, float cg, float cu, float inv_cg, float inv_cu) {
    g *= s.x;
    u *= s.y;
    const float tg = cg > 0.0f ? cg * ada_fast_tanh(g * inv_cg) : g;
    const float tu = cu > 0.0f ? cu * ada_fast_tanh(u * inv_cu) : u;
    const float sig = ada_fast_sigmoid(g);
    return __fmul_rn(__fmul_rn(tg, sig), tu) * s.z;
}
__device__ __forceinline__ float ada_swiglu_clamped(float g, float u, float4 s, float limit) {
    g *= s.x;
    u *= s.y;
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
    return __fmul_rn(__fdividef(g, 1.0f + expf(-g)), u) * s.z;
}
__device__ __forceinline__ float ada_swiglu_plain(float g, float u, float4 s) {
    float g1, u1, t, e, d, rc, q, p, h;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(g1) : "f"(g), "f"(s.x));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(u1) : "f"(u), "f"(s.y));
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g1));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rc) : "f"(d));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(g1), "f"(rc));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(p) : "f"(u1), "f"(q));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(h) : "f"(s.z), "f"(p));
    return h;
}

__global__ void ada_tails_kernel(AdaGemmArgs a, size_t tail_off, int n, float* dst) {
    const int j = threadIdx.x;
    if (j < n) *(float4*) (dst + 4 * j) = *(const float4*) (a.blob[j] + tail_off);
}

template <bool GATHER, bool SWIGLU>
__device__ __forceinline__ void ada_load_stage(int stage, int kt, uint8_t* smem, const int32_t* tok_s, int ntiles,
                                               int brow0, int cnt, int first, const uint16_t* a16, int w_cols,
                                               const uint8_t* w_src, size_t row_bytes, int rb, int half) {
    uint8_t* as = smem + stage * kAdaAStage;
    uint8_t* bs = smem + kAdaNS * kAdaAStage + stage * kAdaBStage;
    const int n_rows = ntiles * kTileTokens;
    // A: 64 FP16 elements per row = 128 B = 8 x 16 B chunks
    for (int i = threadIdx.x; i < n_rows * 8; i += kAdaThreads) {
        const int r = i >> 3, q = i & 7;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async16(as + swa_ada(r, q << 4), a16 + (size_t) src_row * (size_t) w_cols + (size_t) kt * kAdaBK + (q << 3));
    }
    // B: 128 weight rows x 36 B block (aligned 16B copy of 3 x 16 = 48 B covers any 4-byte offset)
    for (int i = threadIdx.x; i < kAdaBR * 3; i += kAdaThreads) {
        const int row = i / 3, part = i - row * 3;
        const uint8_t* src = w_src + (size_t) ada_b_row<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kAdaBBlockBytes;
        const uint8_t* src_al = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~(uintptr_t) 15);
        cp_async16(bs + row * kAdaBRowStride + part * 16, src_al + part * 16);
    }
}

template <bool GATHER, bool SWIGLU>
__global__ __launch_bounds__(kAdaThreads, 2) void ada_gemm_kernel(const AdaGemmArgs a) {
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kAdaBT];

    int j, tp;
    if (a.blk_off) {
        const int y = blockIdx.y;
        if (y >= a.blk_off[a.n]) return;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        tp = y - a.blk_off[lo];
    } else {
        j = blockIdx.z;
        tp = blockIdx.y;
    }
    const int rb = blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j], first = tp * kAdaBT;
    if (first >= cnt) return;
    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int nkt = a.w_cols / kAdaBK;
    const size_t row_bytes = (size_t) nkt * kAdaBBlockBytes;
    const uint8_t* blob = a.blobs ? (const uint8_t*) a.blobs[j]
                        : a.base  ? a.base + (size_t) j * a.stride
                                  : a.blob[j];
    const uint8_t* w_src = blob + a.w_off;
    const int brow0 = a.bounds[j] + first;

    if constexpr (GATHER) {
        if ((int) threadIdx.x < ntiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;

    unsigned b_base_mod16[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sr = ada_b_tile_row<SWIGLU>(warp_n, r) + group;
        const uint8_t* base_row = w_src + (size_t) ada_b_row<SWIGLU>(rb, sr, a.half) * row_bytes;
        b_base_mod16[r] = (unsigned) (reinterpret_cast<uintptr_t>(base_row) & 15u);
    }

    float acc[4][4][4] = {};

    if (0 < nkt)
        ada_load_stage<GATHER, SWIGLU>(0, 0, smem, tok_s, ntiles, brow0, cnt, first, a.a16, a.w_cols,
                                       w_src, row_bytes, rb, a.half);
    cp_commit();

    for (int kt = 0; kt < nkt; ++kt) {
        if (kt + 1 < nkt)
            ada_load_stage<GATHER, SWIGLU>((kt + 1) & 1, kt + 1, smem, tok_s, ntiles, brow0, cnt, first, a.a16,
                                           a.w_cols, w_src, row_bytes, rb, a.half);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        if (live) {
            const int st = kt & 1;
            const uint8_t* as = smem + st * kAdaAStage;
            const uint8_t* bs = smem + kAdaNS * kAdaAStage + st * kAdaBStage;

            const uint8_t* bp[4];
            const unsigned kt_pad = (unsigned) (kt * kAdaBBlockBytes);
            uint32_t s2[4][4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = ada_b_tile_row<SWIGLU>(warp_n, r) + group;
                const int pad = (int) ((b_base_mod16[r] + kt_pad) & 15u);
                const uint8_t* blk = bs + sr * kAdaBRowStride + pad;
                bp[r] = blk + 4;
                const uint32_t sc = *reinterpret_cast<const uint32_t*>(blk);
#pragma unroll
                for (int sb = 0; sb < 4; ++sb) s2[r][sb] = ue4m3_f16x2((sc >> (sb * 8)) & 0xFFu);
            }

            auto step = [&](int sb) {
                unsigned af[4][4];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt)
                    ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                                smem_addr(as + swa_ada(warp_m * 64 + mt * 16 + a_row, sb * 32 + a_col)));
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint16_t raw = *reinterpret_cast<const uint16_t*>(bp[r] + sb * 8 + tig * 2);
                    const uint32_t w_lo = e2m1_f16_bits(raw & 0xFu) | (e2m1_f16_bits((raw >> 8) & 0xFu) << 16);
                    const uint32_t w_hi = e2m1_f16_bits((raw >> 4) & 0xFu) | (e2m1_f16_bits((raw >> 12) & 0xFu) << 16);
                    const uint32_t b0 = hmul2_u(w_lo, s2[r][sb]);
                    const uint32_t b1 = hmul2_u(w_hi, s2[r][sb]);
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) mma16816(acc[mt][r], af[mt], b0, b1);
                }
            };
            step(0);
            step(1);
            step(2);
            step(3);
        }
        __syncthreads();
    }
    cp_wait<0>();

    if (!live) return;

    const int base_m = warp_m * 64 + group;
    if constexpr (SWIGLU) {
        const float4 tail = *reinterpret_cast<const float4*>(blob + a.tail_off);
        const bool sc = a.cg > 0.0f || a.cu > 0.0f;
        const float inv_cg = a.cg > 0.0f ? 1.0f / a.cg : 0.0f, inv_cu = a.cu > 0.0f ? 1.0f / a.cu : 0.0f;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                const int64_t sc_row = GATHER ? (int64_t) tok_s[lr] : (int64_t) (brow0 + lr);
                const float gscale = a.gs ? a.gs[sc_row] : 1.0f;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int col = rb * 64 + warp_n * 16 + r * 8 + 2 * tig;
                    const float g0 = acc[mt][r][2 * h] * gscale, g1 = acc[mt][r][2 * h + 1] * gscale;
                    const float u0 = acc[mt][r + 2][2 * h] * gscale, u1 = acc[mt][r + 2][2 * h + 1] * gscale;
                    float v0, v1;
                    if (a.gelu) {
                        v0 = ada_gelu_gate(g0, u0, tail);
                        v1 = ada_gelu_gate(g1, u1, tail);
                    } else if (a.swiglu_limit > 0.0f) {
                        v0 = ada_swiglu_clamped(g0, u0, tail, a.swiglu_limit);
                        v1 = ada_swiglu_clamped(g1, u1, tail, a.swiglu_limit);
                    } else if (sc) {
                        v0 = ada_swiglu_cap(g0, u0, tail, a.cg, a.cu, inv_cg, inv_cu);
                        v1 = ada_swiglu_cap(g1, u1, tail, a.cg, a.cu, inv_cg, inv_cu);
                    } else {
                        v0 = ada_swiglu_plain(g0, u0, tail);
                        v1 = ada_swiglu_plain(g1, u1, tail);
                    }
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                const int64_t sc_row = GATHER ? (int64_t) tok_s[lr] : (int64_t) (brow0 + lr);
                const float gscale = a.gs ? a.gs[sc_row] : 1.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kAdaBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = acc[mt][r][2 * h] * gscale, v1 = acc[mt][r][2 * h + 1] * gscale;
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    }
}

}  // namespace

size_t a4_bytes(int64_t rows, int64_t cols, int) { return (size_t) rows * (size_t) cols * sizeof(uint16_t); }
size_t scale_count(int64_t rows, int experts) { return (size_t) ((rows + kTileTokens - 1) / kTileTokens + experts) * kTileTokens; }
size_t token_bytes(int64_t tokens, int64_t cols) { return (size_t) tokens * (size_t) cols * sizeof(uint16_t); }

void plan(const int32_t* bounds, int n, int32_t* tile_off, void* stream) {
    if (n <= 0) return;
    plan_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(bounds, n, tile_off);
    ck(cudaGetLastError(), "plan");
}
void plan_blocks(const int32_t* bounds, int n, int32_t* tile_off, int32_t* blk_off, void* stream, int32_t* blk_gate) {
    (void) blk_gate;
    if (n <= 0 || n > 1024) {
        xolotl::log::error("xolotl", "prefill fp4: plan_blocks supports 1..1024 experts (got %d)", n);
        std::exit(1);
    }
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    plan_blocks_kernel<<<1, p2, 0, (cudaStream_t) stream>>>(bounds, n, tile_off, blk_off);
    ck(cudaGetLastError(), "plan_blocks");
}
void rebase(const int32_t* bounds, int n, int32_t* out, void* stream) {
    rebase_kernel<<<1, n + 1, 0, (cudaStream_t) stream>>>(bounds, n, out);
    ck(cudaGetLastError(), "rebase");
}
void quantize(const float* x, const int32_t* ids, const int32_t*, const int32_t*, int, void* a4, float* gs,
              int64_t cols, int64_t ld, int64_t rows, void* stream, bool) {
    if (rows <= 0) return;
    f32_to_f16_rows_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, ids, rows, (int) cols, ld, static_cast<uint16_t*>(a4), gs);
    ck(cudaGetLastError(), "quantize");
}
void quantize_f16(const uint16_t* x, const int32_t*, const int32_t*, int, void* a4, float* gs,
                  int64_t cols, int64_t ld, int64_t rows, void* stream) {
    if (rows <= 0) return;
    if (ld == cols) {
        ck(cudaMemcpyAsync(a4, x, (size_t) rows * (size_t) cols * 2, cudaMemcpyDeviceToDevice, (cudaStream_t) stream),
           "quantize_f16 copy");
    } else {
        ck(cudaMemcpy2DAsync(a4, (size_t) cols * 2, x, (size_t) ld * 2, (size_t) cols * 2, (size_t) rows,
                             cudaMemcpyDeviceToDevice, (cudaStream_t) stream),
           "quantize_f16 2d");
    }
    if (gs) {
        fill_ones_kernel<<<(unsigned) ((rows + 255) / 256), 256, 0, (cudaStream_t) stream>>>(gs, rows);
        ck(cudaGetLastError(), "quantize_f16 scales");
    }
}
void quantize_tokens(const float* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream, bool) {
    if (tokens <= 0) return;
    f32_to_f16_rows_kernel<<<(unsigned) tokens, 256, 0, (cudaStream_t) stream>>>(
        x, nullptr, tokens, (int) cols, ld, static_cast<uint16_t*>(a4), gs);
    ck(cudaGetLastError(), "quantize tokens");
}
void gather_tails(const Product& p, size_t tail_off, float* dst, void* stream) {
    if (p.n <= 0) return;
    if (p.n > kMaxExperts) {
        xolotl::log::error("xolotl", "prefill fp4: gather_tails supports 1..%d experts (got %d)", kMaxExperts, p.n);
        std::exit(1);
    }
    AdaGemmArgs a{};
    for (int j = 0; j < p.n; ++j) a.blob[j] = p.blob[j];
    ada_tails_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(a, tail_off, p.n, dst);
    ck(cudaGetLastError(), "tails");
}
void run(const Product& p, void* stream) {
    const bool flat = p.base != nullptr || p.blobs != nullptr;
    if (flat) {
        if (p.n <= 0 || p.blocks <= 0) return;
        if (p.w_rows % kAdaBR != 0 || p.w_cols % kAdaBK != 0 || p.n > 1024 || (p.ids != nullptr) != p.swiglu || !p.blk_off) {
            xolotl::log::error("xolotl", "prefill fp4: bad Ada shape [%lld x %lld] n=%d",
                               (long long) p.w_rows, (long long) p.w_cols, p.n);
            std::exit(1);
        }
    } else {
        if (p.n <= 0 || p.max_rows <= 0) return;
        if (p.w_rows % kAdaBR != 0 || p.w_cols % kAdaBK != 0 || p.n > kMaxExperts || (p.ids != nullptr) != p.swiglu) {
            xolotl::log::error("xolotl", "prefill fp4: bad Ada blob shape [%lld x %lld] n=%d",
                               (long long) p.w_rows, (long long) p.w_cols, p.n);
            std::exit(1);
        }
    }
    static std::atomic<bool> raised[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (!raised[dev].load(std::memory_order_acquire)) {
        auto opt = [](auto fn) {
            ck(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kAdaSmem), "smem");
        };
        opt(ada_gemm_kernel<true, true>);
        opt(ada_gemm_kernel<false, true>);
        opt(ada_gemm_kernel<true, false>);
        opt(ada_gemm_kernel<false, false>);
        raised[dev].store(true, std::memory_order_release);
    }
    AdaGemmArgs a{};
    if (!flat) {
        for (int j = 0; j < p.n; ++j) a.blob[j] = p.blob[j];
    }
    a.base = p.base;
    a.blobs = p.blobs;
    a.stride = p.stride;
    a.w_off = p.w_off;
    a.tail_off = p.tail_off;
    a.a16 = static_cast<const uint16_t*>(p.a4);
    a.gs = p.gs;
    a.bounds = p.bounds;
    a.blk_off = flat ? p.blk_off : nullptr;
    a.ids = p.ids;
    a.dst_ids = p.dst_ids;
    a.dst = p.dst;
    a.dst_f16 = p.dst_f16;
    a.ld_dst = p.ld_dst;
    a.n = p.n;
    a.w_cols = (int) p.w_cols;
    a.half = (int) (p.w_rows / 2);
    a.cg = p.gate_softcap;
    a.cu = p.up_softcap;
    a.swiglu_limit = p.swiglu_limit;
    a.gelu = p.gelu;
    const dim3 grid = flat ? dim3((unsigned) (p.w_rows / kAdaBR), (unsigned) p.blocks)
                           : dim3((unsigned) (p.w_rows / kAdaBR), (unsigned) ((p.max_rows + kAdaBT - 1) / kAdaBT),
                                  (unsigned) p.n);
    cudaStream_t s = (cudaStream_t) stream;
    if (p.ids && p.swiglu)       ada_gemm_kernel<true, true><<<grid, kAdaThreads, kAdaSmem, s>>>(a);
    else if (!p.ids && p.swiglu) ada_gemm_kernel<false, true><<<grid, kAdaThreads, kAdaSmem, s>>>(a);
    else if (p.ids && !p.swiglu) ada_gemm_kernel<true, false><<<grid, kAdaThreads, kAdaSmem, s>>>(a);
    else                         ada_gemm_kernel<false, false><<<grid, kAdaThreads, kAdaSmem, s>>>(a);
    ck(cudaGetLastError(), "ada gemm");
}
int run_length(const Group& g, int i0, int64_t row_cap) {
    int n = 1;
    int64_t rows = g.bounds_host[i0 + 1] - g.bounds_host[i0];
    while (i0 + n < g.n && rows + (g.bounds_host[i0 + n + 1] - g.bounds_host[i0 + n]) <= row_cap) {
        rows += g.bounds_host[i0 + n + 1] - g.bounds_host[i0 + n];
        ++n;
    }
    return n;
}
void run_experts(const Group& g, int i0, int n, void* stream) {
    const int64_t kN = g.n_embd > 0 ? g.n_embd : 2560, kFF = g.ff > 0 ? g.ff : 640;
    const int32_t* bh = g.bounds_host + i0;
    const int64_t r0 = bh[0];
    int64_t maxr = 0;
    for (int i = 0; i < n; ++i) maxr = std::max<int64_t>(maxr, bh[i + 1] - bh[i]);
    Product gu;
    for (int i = 0; i < n; ++i) gu.blob[i] = g.blob[i0 + i];
    gu.w_off = 0; gu.w_rows = 2 * kFF; gu.w_cols = kN; gu.n = n;
    gu.a4 = g.a4x; gu.gs = g.gsx; gu.ids = g.ids; gu.tokens = g.tokens; gu.bounds = g.bounds_dev + i0;
    gu.swiglu = true; gu.tail_off = g.tail_off;
    gu.dst_f16 = static_cast<uint16_t*>(g.a4h) - r0 * kFF; gu.ld_dst = kFF; gu.max_rows = maxr;
    run(gu, stream);
    rebase(g.bounds_dev + i0, n, g.rel, stream);
    Product dn;
    for (int i = 0; i < n; ++i) dn.blob[i] = gu.blob[i];
    dn.w_off = g.down_off; dn.w_rows = kN; dn.w_cols = kFF; dn.n = n;
    dn.a4 = g.a4h; dn.gs = nullptr; dn.bounds = g.rel;
    dn.dst = g.dm + r0 * kN; dn.ld_dst = kN; dn.max_rows = maxr;
    run(dn, stream);
}
int run_group(const Group& g, int64_t row_cap, void* stream) {
    int runs = 0;
    for (int i0 = 0; i0 < g.n;) {
        const int n = run_length(g, i0, row_cap);
        run_experts(g, i0, n, stream);
        i0 += n;
        ++runs;
    }
    return runs;
}


bool batch_supported() { return false; }
bool tma_fits(int, int) { return false; }
void quantize_tokens_f16(const uint16_t* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream) {
    if (tokens <= 0) return;
    if (gs) {
        fill_ones_kernel<<<(unsigned) ((tokens + 255) / 256), 256, 0, (cudaStream_t) stream>>>(gs, tokens);
        ck(cudaGetLastError(), "ada quantize_tokens_f16 scales");
    }
    if (ld == cols) {
        ck(cudaMemcpyAsync(a4, x, (size_t) tokens * (size_t) cols * 2, cudaMemcpyDeviceToDevice, (cudaStream_t) stream),
           "ada quantize_tokens_f16 copy");
    } else {
        ck(cudaMemcpy2DAsync(a4, (size_t) cols * 2, x, (size_t) ld * 2, (size_t) cols * 2, (size_t) tokens,
                             cudaMemcpyDeviceToDevice, (cudaStream_t) stream),
           "ada quantize_tokens_f16 2d");
    }
}
void run_batch(const Batch&, void*) {
    xolotl::log::error("xolotl", "prefill fp4: run_batch requires sm_100+");
    std::exit(1);
}
void warm() {}

}  // namespace xolotl::prefill::fp4
