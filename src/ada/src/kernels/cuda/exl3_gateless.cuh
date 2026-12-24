// src/kernels/cuda/exl3_gateless.cuh - gateless EXL3 experts ([up | down], h = relu(c tanh(u / c))^2) of mixed bitrates in
// one device-planned call, and the prompt path's dequantizer from the trellis straight to MXFP8 blocks.
//
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).
//
// A group's bitrates come from its expert's descriptor on the device, one switch a block, so a window's launches do not
// depend on which experts it routes to and a captured graph replays them.
#pragma once

#include "exl3_dequant.cuh"
#include "exl3_in_out.cuh"
#include "exl3_rows.cuh"

#include <cuda_fp8.h>

namespace xolotl::kernels {
namespace {

#define EXL3_GATELESS_RATES(X) X(3) X(4) X(5) X(6) X(7) X(8) X(10) X(12)

struct GatelessArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    const int32_t* ent_dst;
    const int32_t* ent_expert;       // [pairs] the expert of output row i (the window's choices)
    const Exl3ExpertDesc* descs;     // [n_expert]
    ActRef x;                        // [cap][n_in] split
    float* out;                      // [cap][n_out]
    int n_in, n_out;
    bool down;
};

__device__ __forceinline__ const Exl3ExpertDesc& gateless_desc(const GatelessArgs& a, int g) {
    return a.descs[a.ent_expert[a.ent_dst[a.grp_start[g]]]];
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP) exl3_gateless_rows_kernel(GatelessArgs a) {
    __shared__ float part[NWARP][8][16];
    const int band = blockIdx.x, kt_n = a.n_in / 16;
    pdl_launch_dependents();
    pdl_wait();
    const int ng = *a.n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const Exl3ExpertDesc& d = gateless_desc(a, g);
        const uint32_t* w = (const uint32_t*) (a.grp_ptr[g] + (a.down ? d.down_off : d.up_off));
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        switch (a.down ? d.d_n : d.gu_n) {
#define X(K2)                                                                                                        \
    case K2: {                                                                                                       \
        const uint32_t* tiles = w + band_words<K2, 0>(band, kt_n);                                                   \
        for (int e = e0; e < e1; e += 8)                                                                             \
            band_entries<K2, 0, NWARP>(tiles, a.x, (size_t) e, min(8, e1 - e), a.n_in, a.out + (size_t) e * a.n_out, \
                                       a.n_out, band, part);                                                         \
        break;                                                                                                       \
    }
            EXL3_GATELESS_RATES(X)
#undef X
            default: break;   // refused when the pack opens (exl3_gateless_supported)
        }
    }
}

// x[e] = H (suh_u * x[tok[e]]), split.  Grid (n_embd / 128, cap).
__global__ void __launch_bounds__(kHad) exl3_gateless_in_kernel(GatelessArgs a, const int32_t* __restrict__ ent_tok,
                                                                const float* __restrict__ x) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    const int e = blockIdx.y, g = group_of(a.grp_start, *a.n_groups, e);
    if (g < 0) return;
    const int i = blockIdx.x * kHad + threadIdx.x;
    const __half* suh = (const __half*) (a.grp_ptr[g] + gateless_desc(a, g).vec_off);
    const float v = fwht128(x[(size_t) ent_tok[e] * a.n_in + i] * __half2float(suh[i]), sm, threadIdx.x);
    split128(v, smax, a.x, (size_t) e, a.n_in, blockIdx.x, threadIdx.x);
}

// h[e] = H (suh_d * relu2(u)), split,  u = H (up inner) * svh_u.  a: the down product's (x = h).  Grid (n_ff / 128, cap).
__global__ void __launch_bounds__(kHad) exl3_gateless_mid_kernel(GatelessArgs a, const float* __restrict__ up, int n_embd,
                                                                 float cap2) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    pdl_launch_dependents();
    pdl_wait();
    const int e = blockIdx.y, g = group_of(a.grp_start, *a.n_groups, e);
    if (g < 0) return;
    const int nf = a.n_in, i = blockIdx.x * kHad + threadIdx.x;
    const __half* vec = (const __half*) (a.grp_ptr[g] + gateless_desc(a, g).vec_off);
    const float u = fwht128(up[(size_t) e * nf + i], sm, threadIdx.x) * __half2float(vec[n_embd + i]);
    const float r = fmaxf(cap2 * tanhf(u / cap2), 0.0f);
    split128(fwht128(r * r * __half2float(vec[n_embd + nf + i]), sm, threadIdx.x), smax, a.x, (size_t) e, nf, blockIdx.x,
             threadIdx.x);
}

// out[dst[e]] = H (down inner) * svh_d.  Grid (n_embd / 128, cap).
__global__ void __launch_bounds__(kHad) exl3_gateless_out_kernel(GatelessArgs a, float* __restrict__ out) {
    __shared__ float sm[kHad];
    pdl_wait();
    const int e = blockIdx.y, g = group_of(a.grp_start, *a.n_groups, e);
    if (g < 0) return;
    const int ne = a.n_out, nf = a.n_in, i = blockIdx.x * kHad + threadIdx.x;
    const __half* svh = (const __half*) (a.grp_ptr[g] + gateless_desc(a, g).vec_off) + ne + 2 * nf;
    out[(size_t) a.ent_dst[e] * ne + i] = fwht128(a.out[(size_t) e * ne + i], sm, threadIdx.x) * __half2float(svh[i]);
}

// The rows products of gated experts ([gate | up | down]) whose mul1 bitrates differ inside a layer: PairV8DevArgs's plan
// and grid (exl3_pair_rows_v8_dev_kernel), the rate a block's switch as above.
template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP) exl3_mul1_rows_v8_dev_kernel(PairV8DevArgs a) {
    __shared__ float part[NWARP][8][16];
    const int bands = a.n_out / 16, m = (int) blockIdx.x / bands, band = (int) blockIdx.x % bands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const auto expert = [&](int g) {   // group g's expert, or -1
        const int e0 = a.grp_start[g];
        return e0 < a.grp_start[g + 1] ? a.ent_expert_ids[a.ent_dst[e0]] : -1;
    };
    const auto matrix = [&](const Exl3ExpertDesc& d, int g) {
        return (const uint32_t*) (a.grp_ptr[g] + (a.is_down ? (size_t) d.down_off : (size_t) m * (size_t) d.up_off));
    };
    pdl_launch_dependents();
    // the first group's band into L2 while the input stage finishes; the plan and the descriptors stand by then
    if ((int) blockIdx.y < *a.n_groups) {
        const int ex = expert((int) blockIdx.y);
        if (ex >= 0) {
            const Exl3ExpertDesc& d = a.descs[ex];
            const int bytes = kt_n * 16 * (a.is_down ? d.d_n : d.gu_n);   // 256 weights a tile, k2 / 2 bits each
            const char* t0 = (const char*) matrix(d, (int) blockIdx.y) + (size_t) band * (size_t) bytes;
            for (int o = 128 * threadIdx.x; o < bytes; o += 128 * blockDim.x)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
        }
    }
    pdl_wait();
    const int ng = *a.n_groups;
    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int ex = expert(g);
        if (ex < 0) continue;
        const Exl3ExpertDesc& d = a.descs[ex];
        const uint32_t* w = matrix(d, g);
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        switch (a.is_down ? d.d_n : d.gu_n) {
#define X(K2)                                                                                                         \
    case K2: {                                                                                                        \
        const uint32_t* tiles = w + band_words<K2, 0>(band, kt_n);                                                    \
        for (int e = e0; e < e1; e += 8)                                                                              \
            band_entries<K2, 0, NWARP>(tiles, xm, (size_t) e, min(8, e1 - e), a.n_in, om + (size_t) e * a.n_out,      \
                                       a.n_out, band, part);                                                          \
        break;                                                                                                        \
    }
            EXL3_GATELESS_RATES(X)
#undef X
            default: break;   // refused when the pack opens (exl3_gateless_supported)
        }
    }
}

// ---- the prompt path: trellis -> MXFP8 ------------------------------------------------------------------------------

// The power-of-two scale (UE8M0 byte) of 32 values of largest magnitude m: the smallest that brings m within 448.
__device__ __forceinline__ int mx_scale(float m) {
    const uint32_t b = __float_as_uint(m);
    int e = (int) (b >> 23) - 8 + ((b & 0x7fffffu) > 0x600000u);   // m = f 2^E: f <= 1.75 takes 2^(E - 8)
    return max(1, min(254, e));
}

constexpr int kMxBlock = 132;    // 4 UE8M0 scales, 128 E4M3 codes
constexpr int kMxMats = 64;      // matrices a launch takes

struct MxMat {
    const uint32_t* w;
    const __half* vec;     // suh, then svh
    uint8_t* dst;          // [n_out][n_in / 128] MXFP8 blocks
    int k2;
};
struct MxArgs {
    MxMat m[kMxMats];
    int nm, n_in, n_out;
};

// exl3_dequant_stage's passes up to the last, whose values stay in shared memory: a warp then takes 8 of the tile's 128 rows,
// a lane 4 of a row's 128 values, 8 lanes a scale's 32.
template<int K2>
__device__ void exl3_mx_stage(const MxMat& M, int n_in, int kb, int nb) {
    extern __shared__ float sm[];   // [output of the tile][input], rows kDqRow apart
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, kt_n = n_in / 16;
    const __half* suh = M.vec;
    const __half* svh = M.vec + n_in;
    {
        const int r0 = (lane & 3) * 2;
#pragma unroll 1
        for (int j = warp; j < 64; j += kDqT / 32) {
            const int kt = j & 7, n8 = j >> 3;
            const uint32_t* tp = M.w + band_words<K2, 0>(8 * nb + n8, kt_n) + (size_t) (8 * kb + kt) * tile_stride<K2, 0>();
            uint32_t st[8];
            states8<K2, 0>(tp, lane, st);
            float* o = sm + (16 * n8 + (lane >> 2)) * kDqRow + 16 * kt + r0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = mul1(st[2 * i]), c = mul1(st[2 * i + 1]);
                float* e = o + (i >> 1) * 8 * kDqRow + (i & 1) * 8;
                e[0] = a + c;
                e[1] = a - c;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = t + kDqT * u, g = idx >> 7;
        float* e = sm + (idx & 127) * kDqRow + (g & 1) + ((g >> 1) << 5);
        float v[16];
#pragma unroll
        for (int m = 0; m < 16; ++m) v[m] = e[2 * m];
        dq_bfly<16>(v);
#pragma unroll
        for (int m = 0; m < 16; ++m) e[2 * m] = v[m];
    }
    __syncthreads();
    {
        float* e = sm + (t >> 5) * 8 * kDqRow + (t & 31);
        float v[32];
#pragma unroll
        for (int m = 0; m < 32; ++m) v[m] = e[(m & 7) * kDqRow + (m >> 3) * 32];
#pragma unroll
        for (int r = 0; r < 8; ++r) dq_bfly<4>(v + r, 8);
#pragma unroll
        for (int c = 0; c < 4; ++c) dq_bfly<8>(v + 8 * c);
#pragma unroll
        for (int m = 0; m < 32; ++m) e[(m & 7) * kDqRow + (m >> 3) * 32] = v[m];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = t + kDqT * i, k = idx & 127, j = idx >> 7;
        float v[16];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            v[m] = sm[(8 * m + j) * kDqRow + k];
            v[8 + m] = sm[(kDqHalf + 8 * m + j) * kDqRow + k];
        }
        dq_bfly<8>(v);
        dq_bfly<8>(v + 8);
        const float sc = 0.0078125f * __half2float(suh[kb * kHad + k]);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = 8 * m + j;
            const float a = v[m], b = v[8 + m];
            sm[r * kDqRow + k] = (a + b) * sc * __half2float(svh[nb * kHad + r]);
            sm[(r + kDqHalf) * kDqRow + k] = (a - b) * sc * __half2float(svh[nb * kHad + r + kDqHalf]);
        }
    }
    __syncthreads();
    const size_t row_b = (size_t) (n_in / kHad) * kMxBlock;
#pragma unroll 1
    for (int q = 0; q < kHad / (kDqT / 32); ++q) {
        const int r = warp * (kHad / (kDqT / 32)) + q;
        const float* s = sm + r * kDqRow + 4 * lane;
        const float v0 = s[0], v1 = s[1], v2 = s[2], v3 = s[3];
        float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const int e = mx_scale(m);
        const float inv = e < 254 ? __uint_as_float((uint32_t) (254 - e) << 23) : 0x1p-127f;   // 2^(127 - e)
        const uint32_t lo = (uint32_t) __nv_cvt_float2_to_fp8x2(make_float2(v0 * inv, v1 * inv), __NV_SATFINITE, __NV_E4M3);
        const uint32_t hi = (uint32_t) __nv_cvt_float2_to_fp8x2(make_float2(v2 * inv, v3 * inv), __NV_SATFINITE, __NV_E4M3);
        uint8_t* blk = M.dst + (size_t) (nb * kHad + r) * row_b + (size_t) kb * kMxBlock;
        ((uint32_t*) blk)[1 + lane] = (lo & 0xffffu) | (hi << 16);
        if ((lane & 7) == 0) blk[lane >> 3] = (uint8_t) e;
    }
}

__global__ void __launch_bounds__(kDqT) exl3_mx_kernel(MxArgs a) {
    const int nkb = a.n_in / kHad, tiles = nkb * (a.n_out / kHad);
    const int i = blockIdx.x / tiles, idx = blockIdx.x % tiles;
    const MxMat& M = a.m[i];
    switch (M.k2) {
#define X(K2) case K2: exl3_mx_stage<K2>(M, a.n_in, idx % nkb, idx / nkb); break;
        EXL3_GATELESS_RATES(X)
#undef X
        default: break;
    }
}

}  // namespace
}  // namespace xolotl::kernels
