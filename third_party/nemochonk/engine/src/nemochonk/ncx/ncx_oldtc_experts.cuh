// ncx_oldtc_experts.cuh - grouped routed-expert prefill on FP16 tensor cores (wmma 16x16x16, FP32 accumulate) for Volta sm_70 and Turing sm_75
// (sp-pp-old lane). Included by ncx_kernels.cu after ncx_expert_grouped.inc; it only uses that file's sb_decode8 and k_expert_act, and has its own
// work-item builder. Sits beside the TF32 kernels of sm_80+ (which need cvt.tf32 / m16n8k8 tf32 and so cannot run here).
//
// Why: on sm_70/75 the prefill of a 1024-row chunk ran the per-pair dp4a kernels (ncx_sm86_experts.cuh): every (token, expert) pair re-reads and
// re-decodes the 6.3 M weights of its expert, ~20x redundant at 10 pairs per token over 512 experts. Here
//   k_group_pairs_h  counting-sorts the pairs by expert into work items of up to NCX_MTH (32) pairs of one expert;
//   k_expert_w1_h    block = 4 warps, 64 weight rows x 32 pairs, K tiles of 128: the tile of weights is decoded once (MXFP4 / E8P / S3K -> value * scale
//                    -> FP16) into shared memory, the 32 activation rows (latent z, FWHT128 when the expert is rotated) go to shared memory as FP16,
//                    each warp runs 2 (pairs) x 1 (16 weight rows) wmma tiles per k16 step;
//   k_expert_act     (existing) clamped relu^2 and the optional H-transform of the w1 output (FP32 buffer);
//   k_expert_w2_h    the same for w2 (768 rows, K = 4096, activation tile read from the FP32 buffer and rounded to FP16).
// FP16 operands (11 significant bits, the same as the TF32 path of sm_80+) with FP32 accumulation: not bit-identical to the dp4a kernels, checked by the
// prefill-path golden. The choice depends only on the token rows of the call (g_cur_T >= 32), like the TF32 path (plain vs drafted prefill identical).
// Selected by the arch table (grouped_f16: Turing, Volta); NCX_GROUPED_F16=0/1 overrides.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#include <mma.h>

// sm_61 (Pascal, the CUDA 12 package): nvcuda::wmma is declared only for __CUDA_ARCH__ >= 700, and the arch table selects this path for Volta / Turing only:
// below 700 the device pass gets stubs with the same names (the launcher returns false: no grouped f16 path).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
static int g_grouped_h_on = 0;
static bool launch_expert_pairs_grouped_h(const ExpDesc*, const int*, const int*, int, int, float, const uint8_t*, ExpertScratch&, cudaStream_t) { return false; }
#else

#define NCX_MTH 32  // pairs per work item (two 16-row wmma tiles)

__global__ void k_group_pairs_h(const int* __restrict__ ids, const int* __restrict__ pl, int np, int* __restrict__ order, int* __restrict__ wl_e,
                                int* __restrict__ wl_s, int* __restrict__ wl_c, int* __restrict__ ng_out) {
    __shared__ int cnt[512], start[512], fill[512], gstart[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) atomicAdd(&cnt[ids[pl ? pl[i] : i]], 1);
    __syncthreads();
    if (tid == 0) {
        int s = 0, g = 0;
        for (int e = 0; e < 512; ++e) {
            start[e] = s;
            s += cnt[e];
            gstart[e] = g;
            g += (cnt[e] + NCX_MTH - 1) / NCX_MTH;
        }
        *ng_out = g;
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int p = pl ? pl[i] : i;
        const int e = ids[p];
        order[start[e] + atomicAdd(&fill[e], 1)] = p;
    }
    for (int e = tid; e < 512; e += blockDim.x) {
        const int c = cnt[e];
        for (int k = 0; k * NCX_MTH < c; ++k) {
            const int g = gstart[e] + k;
            wl_e[g] = e;
            wl_s[g] = start[e] + k * NCX_MTH;
            wl_c[g] = min(NCX_MTH, c - k * NCX_MTH);
        }
    }
}

namespace oldtc {
using namespace nvcuda;
constexpr int LDT = 128 + 8;          // smem row stride (halves) of a K tile (16 B multiple, rows start 32 B apart in the fragments)
constexpr int BROWS = 64;             // weight rows per block
constexpr int SMEM_A = NCX_MTH * LDT * 2;
constexpr int SMEM_B = BROWS * LDT * 2;
constexpr int SMEM_TOTAL = SMEM_A + SMEM_B;

// 8 values -> 8 halves (one 16-byte smem store)
__device__ __forceinline__ void store8_h(__half* dst, const float (&w)[8]) {
    __half2 h0 = __floats2half2_rn(w[0], w[1]), h1 = __floats2half2_rn(w[2], w[3]), h2 = __floats2half2_rn(w[4], w[5]), h3 = __floats2half2_rn(w[6], w[7]);
    uint4 u;
    u.x = *reinterpret_cast<uint32_t*>(&h0);
    u.y = *reinterpret_cast<uint32_t*>(&h1);
    u.z = *reinterpret_cast<uint32_t*>(&h2);
    u.w = *reinterpret_cast<uint32_t*>(&h3);
    *reinterpret_cast<uint4*>(dst) = u;
}

// one k16 step of the block tile: warp `wn` owns weight rows 16*wn .. +15 and both 16-pair tiles
__device__ __forceinline__ void mma_tile(const __half* sA, const __half* sB, int wn, wmma::fragment<wmma::accumulator, 16, 16, 16, float> (&acc)[2]) {
    #pragma unroll
    for (int ks = 0; ks < 128; ks += 16) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::load_matrix_sync(fb, sB + (size_t)(wn * 16) * LDT + ks, LDT);
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, sA + (size_t)(mt * 16) * LDT + ks, LDT);
            wmma::mma_sync(acc[mt], fa, fb, acc[mt]);
        }
    }
}

// accumulators -> smem (reusing the B tile) -> out[p][row]; `ncols` = row length of out
__device__ __forceinline__ void write_out(float* sC, wmma::fragment<wmma::accumulator, 16, 16, 16, float> (&acc)[2], int wn, int cnt, const int* __restrict__ order, int s0,
                                          float* __restrict__ out, int ncols, int rowbase) {
    const int lane = threadIdx.x & 31;
    float* mine = sC + wn * (2 * 256);
    wmma::store_matrix_sync(mine, acc[0], 16, wmma::mem_row_major);
    wmma::store_matrix_sync(mine + 256, acc[1], 16, wmma::mem_row_major);
    __syncwarp();
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int m = mt * 16 + (lane >> 1);  // pair row of this half-warp pair
        if (m < cnt) {
            const float4* src = reinterpret_cast<const float4*>(mine + mt * 256 + (lane >> 1) * 16 + (lane & 1) * 8);
            float4* dst = reinterpret_cast<float4*>(out + (size_t)order[s0 + m] * ncols + rowbase + wn * 16 + (lane & 1) * 8);
            dst[0] = src[0];
            dst[1] = src[1];
        }
    }
}
}  // namespace oldtc

// W1: h[p][r] = dot(row r of w1 (4096 x 768), x_p); grid (4096 / 64, work items), 128 threads, dynamic smem oldtc::SMEM_TOTAL
__global__ void __launch_bounds__(128) k_expert_w1_h(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                     const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                     const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10, float* __restrict__ h) {
    using namespace oldtc;
    constexpr int ROWS = 4096, COLS = 768;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;  // expert not resident (pool mode): another launch computes this group
    extern __shared__ __align__(128) uint8_t smem_raw[];
    __half* sA = reinterpret_cast<__half*>(smem_raw);
    __half* sB = reinterpret_cast<__half*>(smem_raw + SMEM_A);
    const int cnt = wl_c[it], s0 = wl_s[it];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int uu = tid & 15, rb = tid >> 4;  // unit within the half superblock, first of 8 rows (rb + 8 i)
    const int rowblk = blockIdx.x * BROWS;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.f);
    wmma::fill_fragment(acc[1], 0.f);
    SbRaw rr[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) sb_load1(d.c1, d.base, ROWS, COLS, rowblk + rb + 8 * i, 0, uu, rr[i]);
    #pragma unroll 1
    for (int kt = 0; kt < COLS / 128; ++kt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) sb_load2(d.c1, rr[i], e8p);
        __syncthreads();  // the previous tile's MMAs are done with sA / sB
        // weights of this tile -> sB
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float w[8];
            sb_decode8(d.c1, rr[i], w);
            store8_h(sB + (size_t)(rb + 8 * i) * LDT + uu * 8, w);
        }
        // activations of this tile: warp w takes pairs w, w+4, ... (8 pairs each), lane owns 4 of the 128 latent values
        #pragma unroll
        for (int j = 0; j < NCX_MTH / 4; ++j) {
            const int q = warp + 4 * j;
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                const __nv_bfloat16* zr = zb + (size_t)tok * COLS + kt * 128 + lane * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                if (d.flags & 1) warp_fwht128(v, lane);
            }
            __half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
            uint2 u;
            u.x = *reinterpret_cast<uint32_t*>(&h0);
            u.y = *reinterpret_cast<uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(sA + (size_t)q * LDT + lane * 4) = u;
        }
        // next tile's raw words are requested before the MMAs
        if (kt + 1 < COLS / 128) {
            const int sbi = (kt + 1) >> 1, uo = ((kt + 1) & 1) * 16 + uu;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sb_load1(d.c1, d.base, ROWS, COLS, rowblk + rb + 8 * i, sbi, uo, rr[i]);
        }
        __syncthreads();
        mma_tile(sA, sB, warp, acc);
    }
    __syncthreads();
    write_out(reinterpret_cast<float*>(sB), acc, warp, cnt, order, s0, h, ROWS, rowblk);
}

// W2: y[p][r] = dot(row r of w2 (768 x 4096), a_p), a from k_expert_act (FP32); grid (768 / 64, work items), 128 threads
__global__ void __launch_bounds__(128) k_expert_w2_h(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                     const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                     const float* __restrict__ abuf, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
    using namespace oldtc;
    constexpr int ROWS = 768, COLS = 4096;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    extern __shared__ __align__(128) uint8_t smem_raw[];
    __half* sA = reinterpret_cast<__half*>(smem_raw);
    __half* sB = reinterpret_cast<__half*>(smem_raw + SMEM_A);
    const uint8_t* base = d.base + d.w2off;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int uu = tid & 15, rb = tid >> 4;
    const int rowblk = blockIdx.x * BROWS;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.f);
    wmma::fill_fragment(acc[1], 0.f);
    SbRaw rr[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) sb_load1(d.c2, base, ROWS, COLS, rowblk + rb + 8 * i, 0, uu, rr[i]);
    #pragma unroll 1
    for (int kt = 0; kt < COLS / 128; ++kt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) sb_load2(d.c2, rr[i], e8p);
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float w[8];
            sb_decode8(d.c2, rr[i], w);
            store8_h(sB + (size_t)(rb + 8 * i) * LDT + uu * 8, w);
        }
        // activations: warp w takes pairs w, w+4, ...; lane reads 4 consecutive floats of the 128-wide tile
        #pragma unroll
        for (int j = 0; j < NCX_MTH / 4; ++j) {
            const int q = warp + 4 * j;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q < cnt) v = *reinterpret_cast<const float4*>(abuf + (size_t)order[s0 + q] * COLS + kt * 128 + lane * 4);
            __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
            uint2 u;
            u.x = *reinterpret_cast<uint32_t*>(&h0);
            u.y = *reinterpret_cast<uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(sA + (size_t)q * LDT + lane * 4) = u;
        }
        if (kt + 1 < COLS / 128) {
            const int sbi = (kt + 1) >> 1, uo = ((kt + 1) & 1) * 16 + uu;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sb_load1(d.c2, base, ROWS, COLS, rowblk + rb + 8 * i, sbi, uo, rr[i]);
        }
        __syncthreads();
        mma_tile(sA, sB, warp, acc);
    }
    __syncthreads();
    write_out(reinterpret_cast<float*>(sB), acc, warp, cnt, order, s0, y, ROWS, rowblk);
}

struct GroupedScratchH {
    int* order = nullptr;
    int* wl = nullptr;  // wl_e | wl_s | wl_c, each cap2 ints
    int* ng = nullptr;
    int cap = 0, cap2 = 0;
};
static GroupedScratchH g_gsh;
static bool g_grouped_h_attr = false;
static int g_grouped_h_on = 0;  // arch table grouped_f16 / NCX_GROUPED_F16

// true when the FP16 grouped path ran (same preconditions as launch_expert_pairs_grouped)
static bool launch_expert_pairs_grouped_h(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale, const uint8_t* e8p,
                                          ExpertScratch& sc, cudaStream_t st) {
    if (!g_grouped_h_on || g_cur_T < NCX_GROUPED_MIN_T || np < 1 || np > (1 << 20) || g_expert_mode != 0 || sc.a == nullptr) return false;
    const int need2 = 512 + (np + NCX_MTH - 1) / NCX_MTH;
    if (np > g_gsh.cap || need2 > g_gsh.cap2) {
        if (g_gsh.order) { cudaFree(g_gsh.order); cudaFree(g_gsh.wl); cudaFree(g_gsh.ng); }
        const int cap = std::max(np, 1 << 15), cap2 = 512 + (cap + NCX_MTH - 1) / NCX_MTH;
        if (cudaMalloc(&g_gsh.order, (size_t)cap * 4) != cudaSuccess || cudaMalloc(&g_gsh.wl, (size_t)cap2 * 12) != cudaSuccess ||
            cudaMalloc(&g_gsh.ng, 4) != cudaSuccess) {
            (void)cudaGetLastError();
            g_gsh = GroupedScratchH{};
            return false;
        }
        g_gsh.cap = cap;
        g_gsh.cap2 = cap2;
    }
    if (!g_grouped_h_attr) {
        cudaFuncSetAttribute(k_expert_w1_h, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)oldtc::SMEM_TOTAL);
        cudaFuncSetAttribute(k_expert_w2_h, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)oldtc::SMEM_TOTAL);
        g_grouped_h_attr = true;
    }
    const int* wl_e = g_gsh.wl;
    const int* wl_s = g_gsh.wl + g_gsh.cap2;
    const int* wl_c = g_gsh.wl + 2 * g_gsh.cap2;
    if (g_probe) g_probe("x_prep");
    k_group_pairs_h<<<1, 1024, 0, st>>>(d_ids, d_pairs, np, g_gsh.order, g_gsh.wl, g_gsh.wl + g_gsh.cap2, g_gsh.wl + 2 * g_gsh.cap2, g_gsh.ng);
    k_expert_w1_h<<<dim3(4096 / oldtc::BROWS, need2), 128, oldtc::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, sc.z, e8p, K10, sc.h);
    if (g_probe) g_probe("x_w1");
    k_expert_act<<<dim3(4096 / 128, np), 128, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.a);
    k_expert_w2_h<<<dim3(768 / oldtc::BROWS, need2), 128, oldtc::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, sc.a, e8p, sc.y);
    if (g_probe) g_probe("x_w2");
    return true;
}
#endif  // __CUDA_ARCH__ >= 700 (or the host pass)
