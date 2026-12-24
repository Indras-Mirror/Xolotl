// src/models/qwen4exp/prefill/moe_fused_iq_v2.cuh - the v2 kernel of moe_fused_iq.cu:
// raw weight bytes by cp.async, decoded straight into the MMA fragments, items from an atomic counter.
#pragma once

#include "moe_fused_iq_dev.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "xolotl/ggml/ggml_common.h"

#include <cstdint>

namespace xolotl::prefill::fused {
namespace {
// ---- v2 (see the top of moe_fused_iq.cu).  A work item: 256 weight rows (gate/up: 128 features, the gate and up rows
// of 8 features per m16 tile as above; down: 256 outputs) x up to 128 routed rows of one expert (group()'s 64-row tiles
// in pairs).  8 warps, warp w: weight rows 32 w.. (two m16 tiles) x all the item's routed rows (16 n8 tiles).  Along
// K: chunks of 128 values (the activations: codes, d_x and for Q4_K s_x per 32, two stages) and units of raw weight
// bytes (a 256-value super-block = two chunks; split half-super-blocks for IQ4_XS/Q4_K = one chunk; two 34-byte Q8_0
// blocks = half a chunk; or 18-byte Q2_0/IQ4_NL blocks = one chunk, two buffers).
constexpr int V2_THREADS = 256;
constexpr int V2_WR = 256;                                  // weight rows per item
constexpr int V2_NR = 128;                                  // routed rows per item
constexpr int V2_CSTR = 144;                                // bytes per routed row of a chunk: 128 codes + 16
constexpr int V2_PF = 2;                                    // raw units into L2 ahead
static_assert(V2_THREADS == V2_WR, "a thread per weight row for the L2 prefetches");
constexpr int V2_SMEM_MAX = 99 * 1024;                      // dynamic shared memory a block may opt into
// gate/up: d_w's factor on the super-block's d
__host__ __device__ constexpr float v2_dsf(int t) {
    return t == T_IQ3_XXS ? 0.25f : (t == T_IQ3_S || t == T_IQ4_XS || t == T_Q4_K || t == T_Q8_0) ? 1.0f : 0.125f;
}
template <int WT, bool GU> struct V2 {
    static constexpr bool SPLIT_SB = (WT == T_IQ4_XS || WT == T_Q4_K);
    static constexpr bool HALF_CHUNK = (WT == T_Q8_0);
    static constexpr bool HAS_MIN = (WT == T_Q4_K);
    static constexpr int HDR_BYTES = WT == T_Q4_K ? 16 : WT == T_IQ4_XS ? 8 : 0;
    // max raw bytes per row transferred in one unit
    static constexpr int RB = SPLIT_SB ? (HDR_BYTES + 64)
                            : HALF_CHUNK ? 68
                            : (GU ? block_bytes(WT) : (WT == T_Q2_0 ? 2 : 4) * 18);
    static constexpr int CPR = (SPLIT_SB || HALF_CHUNK) ? 1 : (GU ? 2 : 1);   // chunks per unit (HALF_CHUNK uses 2 units/chunk)
    // the raw copies' granularity: 16 bytes, or 4 where a unit and its offset within 16 would not fit a slot
    static constexpr int CG = RB + 14 <= 112 ? 16 : 4;
    // bytes per row of a raw buffer: >= RB + CG - 2 (the blobs are 2-byte aligned), a multiple of 16
    static constexpr int SLOT = WT == T_Q4_K ? 96 : (RB + CG - 2 <= 80 ? 80 : 112);
    static constexpr int NP = SLOT / CG;
    static constexpr bool P16 = GU && per16(WT);            // a scale per 16 values: two m16n8k16 per sub-block
    static constexpr int ACT_BYTES = V2_NR * V2_CSTR + (HAS_MIN ? 8 : 4) * V2_NR * 4;
    static constexpr int ACT_CP = HAS_MIN ? 16 : 12;        // 8x cp16 codes + 4x cp4 d_x (+ 4x cp4 s_x for Q4_K)
    static constexpr int OFF_RAW = 2 * ACT_BYTES;
    static constexpr int RAWBUF = V2_WR * SLOT;
    static constexpr int OFF_SROW = OFF_RAW + 2 * RAWBUF;
    static constexpr int OFF_HDR = OFF_SROW + V2_NR * 4;
    static constexpr int HDR_SMEM = V2_WR * HDR_BYTES;
    static constexpr int OFF_GRID = OFF_HDR + HDR_SMEM;
    // the codebook in shared memory when it fits, else read from global memory
    static constexpr int GSM = GU && grid_bytes(WT) > 0 && OFF_GRID + grid_bytes(WT) + 16 <= V2_SMEM_MAX ? grid_bytes(WT) : 0;
    static constexpr int OFF_MISC = OFF_GRID + GSM;
    static constexpr int SMEM = OFF_MISC + 16;
    static_assert(SLOT >= RB + CG - 2 && SLOT % 16 == 0 && SMEM <= V2_SMEM_MAX, "v2 layout");
    static_assert(V2_WR * NP % V2_THREADS == 0 && V2_NR * ACT_CP % V2_THREADS == 0, "v2 copy loops");
    static_assert(16 * V2_NR * 4 <= ACT_BYTES, "the H scale and sum exchange fits in a chunk stage");
};

// GU: gate/up rows of format WT against the tokens' activations, SwiGLU, H to int8 per 32 features into `out`.  !GU:
// down rows of format WT against H, FP32 into `dm`.  `ctr`: the launch's item counter, zero at the start.
template <int WT, bool GU>
__global__ void __launch_bounds__(V2_THREADS, 1)
v2_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
          const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm, int* __restrict__ ctr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = V2<WT, GU>;
    extern __shared__ __align__(16) uint8_t smem[];
    int* srow = (int*) (smem + C::OFF_SROW);                   // the activation row of each routed row
    int* misc = (int*) (smem + C::OFF_MISC);                   // [0] an item, [1] the next item
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2;
    const uint32_t t = lane & 3;
    [[maybe_unused]] const uint32_t* sgrid = nullptr;
    if constexpr (GU && grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        if constexpr (C::GSM > 0) {
            for (int i = tid; i < C::GSM / 4; i += V2_THREADS) ((uint32_t*) (smem + C::OFF_GRID))[i] = gs[i];
            sgrid = (const uint32_t*) (smem + C::OFF_GRID);
        } else {
            sgrid = gs;
        }
    }
    [[maybe_unused]] uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_NL || WT == T_IQ4_XS) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    const int k_dim = GU ? geo.n_embd : geo.n_ff;
    const int nc = k_dim / 128;
    const int nu = C::HALF_CHUNK ? 2 * nc : nc / C::CPR;
    const int nfb = (GU ? 2 * geo.n_ff : geo.n_embd) / V2_WR;
    const int act_ld = (k_dim / 64) * AB;
    const int n_h_blk = geo.n_ff / 64;
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * nfb;
    // ldsm4 of a pair of n8 tiles: lanes 0-7 tile 2p bytes 0-15, 8-15 tile 2p bytes 16-31, 16-31 the same of 2p + 1
    const int b_lane = ((lane & 7) + 8 * (lane >> 4)) * V2_CSTR + 16 * ((lane >> 3) & 1);
    // local weight row r of item block f: gate/up - feature 128 f + 8 (r >> 4) + (r & 7), its up row when bit 3 is set
    auto row_ptr = [&](const uint8_t* bl, int f, int r) -> const uint8_t* {
        if constexpr (GU)
            return bl + ((r & 8) ? geo.up_off : 0) + (size_t) (128 * f + 8 * (r >> 4) + (r & 7)) * geo.gu_row;
        else
            return bl + geo.down_off + (size_t) (V2_WR * f + r) * geo.d_row;
    };
    auto unit_off = [](int u) -> int {
        if constexpr (C::SPLIT_SB) return (u >> 1) * block_bytes(WT) + ((u & 1) ? (C::HDR_BYTES + 64) : 0);
        else return u * C::RB;
    };
    auto unit_len = [](int u) -> int {
        if constexpr (C::SPLIT_SB) return (u & 1) ? 64 : (C::HDR_BYTES + 64);
        else return C::RB;
    };
    auto prefetch_unit = [&](const uint8_t* p, int u) {   // a unit spans at most two lines
        const int off = unit_off(u), len = unit_len(u);
        pf_l2(p + off);
        pf_l2(p + off + len - 1);
    };

    if (tid == 0) misc[0] = atomicAdd(ctr, 1);
    __syncthreads();                                            // misc[0], the codebook
    int w = misc[0];
    while (w < nwork) {
        const int2 tl = tb.tiles[t0 + w / nfb];
        const int fb = w % nfb, e = tl.x, row0 = tl.y;
        if (((row0 - tb.off[e]) & (V2_NR - 1)) != 0) {          // the second tile of an item: the next one
            __syncthreads();                                    // every thread has read misc[0]
            if (tid == 0) misc[0] = atomicAdd(ctr, 1);
            __syncthreads();
            w = misc[0];
            continue;
        }
        const int nrows = min(V2_NR, tb.off[e + 1] - row0), npairs = (nrows + 15) >> 4;
        const uint8_t* blob = b.blob[e - b.e0];
        int nxt = 0;
        if (tid == 0) nxt = atomicAdd(ctr, 1);                  // the next item, read after the first chunk
        if (tid < V2_NR) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : 0;
        // this lane's weight rows (m tile i, half hh: local row 32 warp + 16 i + 8 hh + g): their offset within CG
        uint32_t lo4[2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh)
                lo4[i][hh] = (uint32_t) (uintptr_t) row_ptr(blob, fb, 32 * warp + 16 * i + 8 * hh + g) & (C::CG - 1u);
        const uint8_t* myrow = row_ptr(blob, fb, tid);
        [[maybe_unused]] const uint32_t lo_tid = (uint32_t) (uintptr_t) myrow & (C::CG - 1u);
        __syncthreads();                                        // srow

        auto load_raw = [&](int u) {                            // unit u of every row into buffer u & 1
            const int dst = C::OFF_RAW + (u & 1) * C::RAWBUF;
            const int off = unit_off(u), len = unit_len(u);
#pragma unroll
            for (int k = 0; k < V2_WR * C::NP / V2_THREADS; ++k) {
                const int idx = tid + k * V2_THREADS, r = idx / C::NP, p = idx - r * C::NP;
                const uint8_t* a = row_ptr(blob, fb, r) + off;
                const uint32_t mis = (uint32_t) (uintptr_t) a & (C::CG - 1u);
                if (p < (int) ((mis + len + C::CG - 1) / C::CG)) {
                    if constexpr (C::CG == 16) cp16(smem + dst + r * C::SLOT + 16 * p, a - mis + 16 * p);
                    else cp4(smem + dst + r * C::SLOT + C::CG * p, a - mis + C::CG * p);
                }
            }
        };
        auto load_act = [&](int c) {                            // chunk c of every routed row into stage c & 1
            const int so = (c & 1) * C::ACT_BYTES;
#pragma unroll
            for (int k = 0; k < V2_NR * C::ACT_CP / V2_THREADS; ++k) {
                const int idx = tid + k * V2_THREADS, r = idx / C::ACT_CP, p = idx - r * C::ACT_CP;
                if (r >= nrows) break;
                const uint8_t* s = act + (size_t) srow[r] * act_ld + (size_t) (2 * c) * AB;
                if (p < 8) cp16(smem + so + r * V2_CSTR + 16 * p, s + (p >> 2) * AB + 16 * (p & 3));
                else if (p < 12) cp4(smem + so + V2_NR * V2_CSTR + 4 * ((p - 8) * V2_NR + r),
                                     s + ((p - 8) >> 1) * AB + 64 + 4 * (p & 1));
                else if constexpr (C::HAS_MIN)
                    cp4(smem + so + V2_NR * V2_CSTR + 4 * ((4 + (p - 12)) * V2_NR + r),
                        s + ((p - 12) >> 1) * AB + 72 + 4 * (p & 1));
            }
        };
        auto prefetch_next_item = [&]() {
            const int wn = misc[1];
            if (wn < nwork) {
                const int2 tn = tb.tiles[t0 + wn / nfb];
                if (((tn.y - tb.off[tn.x]) & (V2_NR - 1)) == 0) {
                    const uint8_t* nrow = row_ptr(b.blob[tn.x - b.e0], wn % nfb, tid);
#pragma unroll
                    for (int u = 0; u < V2_PF; ++u)
                        if (u < nu) prefetch_unit(nrow, u);
                }
            }
        };
        load_raw(0);
        load_act(0);
        cp_commit();
#pragma unroll
        for (int u = 1; u <= V2_PF; ++u)
            if (u < nu) prefetch_unit(myrow, u);

        float acc[2][16][4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;
        uint32_t pr[2][2];                                      // the unit's rows in shared memory
        [[maybe_unused]] uint32_t hro[2][2];                    // SPLIT_SB: the super-block header offset
        [[maybe_unused]] float dd[2][2];                        // gate/up: the super-block's d times v2_dsf
        auto run_subblock = [&](int so, int c, int j) {
            // A fragments: {row g lo, row g + 8 lo, row g hi, row g + 8 hi}; per row d_w and -1.5 * 2^23 * d_w
            // (P16: dw / nm values 0-15, dw2 / nm2 values 16-31; HAS_MIN: dw2 is -dmin * m)
            uint32_t a[2][4];
            float dw[2][2], nm[2][2];
            [[maybe_unused]] float dw2[2][2], nm2[2][2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    uint32_t lo, hi;
                    float d0, d1;
                    const int ib = (GU || C::SPLIT_SB) ? 4 * (c & 1) + j : j;
                    const uint32_t qro = C::SPLIT_SB && ((c & 1) == 0) ? pr[i][hh] + C::HDR_BYTES : pr[i][hh];
                    v2_dec<WT>(smem, qro, C::SPLIT_SB ? hro[i][hh] : pr[i][hh], ib, t, sgrid, kv,
                               (GU && !C::HAS_MIN && !C::HALF_CHUNK) ? dd[i][hh] : 0.0f, lo, hi, d0, d1);
                    a[i][hh] = lo;
                    a[i][2 + hh] = hi;
                    dw[i][hh] = d0;
                    nm[i][hh] = -MAGICF * d0;
                    if constexpr (C::P16) {
                        dw2[i][hh] = d1;
                        nm2[i][hh] = -MAGICF * d1;
                    } else if constexpr (C::HAS_MIN) {
                        dw2[i][hh] = d1;
                    }
                }
            const float* sdx = (const float*) (smem + so + V2_NR * V2_CSTR) + j * V2_NR;
            [[maybe_unused]] const float* ssx = (const float*) (smem + so + V2_NR * V2_CSTR) + (4 + j) * V2_NR;
#pragma unroll
            for (int np = 0; np < 8; ++np) {
                if (np >= npairs) break;
                uint32_t bq[4];                                 // {tile 2np b0, b1, tile 2np + 1 b0, b1}
                ldsm4(bq, smem + so + b_lane + np * 16 * V2_CSTR + 32 * j);
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
                    const float2 dx = *(const float2*) (sdx + 16 * np + 8 * nn + 2 * t);
                    [[maybe_unused]] float2 sx{};
                    if constexpr (C::HAS_MIN) sx = *(const float2*) (ssx + 16 * np + 8 * nn + 2 * t);
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float* ac = acc[i][2 * np + nn];
                        if constexpr (C::P16) {
                            // the halves' dots each times their d_w, their sum times d_x
                            int d[4], e[4];
                            mma16(d, a[i][0], a[i][1], bq[2 * nn]);
                            mma16(e, a[i][2], a[i][3], bq[2 * nn + 1]);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const int h = q >> 1;
                                const float v = __fmaf_rn(__int_as_float(d[q]), dw[i][h], nm[i][h]) +
                                                __fmaf_rn(__int_as_float(e[q]), dw2[i][h], nm2[i][h]);
                                ac[q] = __fmaf_rn(v, (q & 1) ? dx.y : dx.x, ac[q]);
                            }
                            continue;
                        }
                        int d[4];
                        mma32(d, a[i], bq[2 * nn], bq[2 * nn + 1]);
                        // D = 1.5 * 2^23 + dot (rows g, g + 8 x columns 2t, 2t + 1)
                        if constexpr (C::HAS_MIN) {
                            ac[0] = __fmaf_rn(dw2[i][0], sx.x, __fmaf_rn(__fmaf_rn(__int_as_float(d[0]), dw[i][0], nm[i][0]), dx.x, ac[0]));
                            ac[1] = __fmaf_rn(dw2[i][0], sx.y, __fmaf_rn(__fmaf_rn(__int_as_float(d[1]), dw[i][0], nm[i][0]), dx.y, ac[1]));
                            ac[2] = __fmaf_rn(dw2[i][1], sx.x, __fmaf_rn(__fmaf_rn(__int_as_float(d[2]), dw[i][1], nm[i][1]), dx.x, ac[2]));
                            ac[3] = __fmaf_rn(dw2[i][1], sx.y, __fmaf_rn(__fmaf_rn(__int_as_float(d[3]), dw[i][1], nm[i][1]), dx.y, ac[3]));
                        } else {
                            ac[0] = __fmaf_rn(__fmaf_rn(__int_as_float(d[0]), dw[i][0], nm[i][0]), dx.x, ac[0]);
                            ac[1] = __fmaf_rn(__fmaf_rn(__int_as_float(d[1]), dw[i][0], nm[i][0]), dx.y, ac[1]);
                            ac[2] = __fmaf_rn(__fmaf_rn(__int_as_float(d[2]), dw[i][1], nm[i][1]), dx.x, ac[2]);
                            ac[3] = __fmaf_rn(__fmaf_rn(__int_as_float(d[3]), dw[i][1], nm[i][1]), dx.y, ac[3]);
                        }
                    }
                }
            }
        };

#pragma unroll 1
        for (int c = 0; c < nc; ++c) {
            const int so = (c & 1) * C::ACT_BYTES;
            if constexpr (C::HALF_CHUNK) {
                // Q8_0: two 68-byte raw units (64 values each) per 128-value activation chunk
                cp_wait<0>();
                __syncthreads();
                load_raw(2 * c + 1);
                if (2 * c + 1 + V2_PF < nu) prefetch_unit(myrow, 2 * c + 1 + V2_PF);
                cp_commit();
                if (c == 1) prefetch_next_item();
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh)
                        pr[i][hh] = C::OFF_RAW + (32 * warp + 16 * i + 8 * hh + g) * C::SLOT +
                                    ((lo4[i][hh] + (2 * c) * C::RB) & (C::CG - 1u));
                run_subblock(so, c, 0);
                run_subblock(so, c, 1);
                if (c == 0 && tid == 0) misc[1] = nxt;
                cp_wait<0>();
                __syncthreads();
                if (c + 1 < nc) {
                    load_act(c + 1);
                    load_raw(2 * (c + 1));
                    if (2 * (c + 1) + V2_PF < nu) prefetch_unit(myrow, 2 * (c + 1) + V2_PF);
                }
                cp_commit();
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh)
                        pr[i][hh] = C::OFF_RAW + C::RAWBUF + (32 * warp + 16 * i + 8 * hh + g) * C::SLOT +
                                    ((lo4[i][hh] + (2 * c + 1) * C::RB) & (C::CG - 1u));
                run_subblock(so, c, 2);
                run_subblock(so, c, 3);
            } else {
                cp_wait<0>();
                __syncthreads();                                // chunk c landed; chunk c - 1 is done everywhere
                if constexpr (C::SPLIT_SB) {
                    // Save the super-block header into OFF_HDR during the even chunk (read on the odd chunk after its
                    // barrier, after buffer 0 is reused by chunk c + 2).
                    if ((c & 1) == 0) {
                        const uint32_t src_off = C::OFF_RAW + tid * C::SLOT + ((lo_tid + unit_off(c)) & (C::CG - 1u));
                        uint32_t* hdst = (uint32_t*) (smem + C::OFF_HDR + tid * C::HDR_BYTES);
#pragma unroll
                        for (int k = 0; k < C::HDR_BYTES / 4; ++k) hdst[k] = lds32_2a(smem, src_off + 4 * k);
                    }
                }
                if (c + 1 < nc) {
                    load_act(c + 1);
                    if ((c + 1) % C::CPR == 0) {
                        const int u = (c + 1) / C::CPR;
                        load_raw(u);
                        if (u + V2_PF < nu) prefetch_unit(myrow, u + V2_PF);
                    }
                }
                cp_commit();
                if (c == 1) prefetch_next_item();
                if (c % C::CPR == 0) {
                    const int u = c / C::CPR;
                    const int uoff = unit_off(u);
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int hh = 0; hh < 2; ++hh) {
                            const int ridx = 32 * warp + 16 * i + 8 * hh + g;
                            pr[i][hh] = C::OFF_RAW + (u & 1) * C::RAWBUF + ridx * C::SLOT +
                                        ((lo4[i][hh] + uoff) & (C::CG - 1u));
                            if constexpr (C::SPLIT_SB) {
                                hro[i][hh] = (c & 1) ? (C::OFF_HDR + ridx * C::HDR_BYTES) : pr[i][hh];
                                if constexpr (GU && !C::HAS_MIN) {
                                    if ((c & 1) == 0) dd[i][hh] = half_at(lds16(smem, pr[i][hh])) * v2_dsf(WT);
                                }
                            } else if constexpr (GU) {
                                dd[i][hh] = half_at(lds16(smem, pr[i][hh])) * v2_dsf(WT);
                            }
                        }
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) run_subblock(so, c, j);
                if (c == 0 && tid == 0) misc[1] = nxt;
            }
        }

        // columns past nrows hold garbage: they are never written, and no reduction below mixes columns
        if constexpr (GU) {
            // SwiGLU of feature 128 fb + 16 warp + 8 i + g; H per routed row and 32 features (warps 2k and 2k + 1):
            // each warp's max and quantized sum over its 16, exchanged through the chunk stage the last chunk did not use
            float* sam = (float*) (smem + (nc & 1) * C::ACT_BYTES);   // [warp][routed row]
            int* ssum = (int*) (sam + 8 * V2_NR);                     // [warp][routed row]
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    float am = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float gt = acc[i][n][cc], up = acc[i][n][2 + cc];
                        const float h = gt / (1.0f + __expf(-gt)) * up;
                        acc[i][n][cc] = h;
                        am = fmaxf(am, fabsf(h));
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    acc[0][n][2 + cc] = am;
                    if (g == 0) sam[warp * V2_NR + 8 * n + 2 * t + cc] = am;
                }
            __syncthreads();
            const int blk = 4 * fb + (warp >> 1), hh = blk & 1;
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int r = 8 * n + 2 * (int) t + cc;
                    const float am = fmaxf(acc[0][n][2 + cc], sam[(warp ^ 1) * V2_NR + r]);
                    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                    int sq = 0;
                    uint8_t* o = out + (size_t) (row0 + r) * ((size_t) n_h_blk * AB) + (blk >> 1) * AB;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int qv = __float2int_rn(acc[i][n][cc] * inv);
                        sq += qv;
                        if (r < nrows) o[32 * hh + 16 * (warp & 1) + 8 * i + g] = (uint8_t) (int8_t) qv;
                    }
#pragma unroll
                    for (int o_sh = 4; o_sh < 32; o_sh <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o_sh);
                    if (g == 0) ssum[warp * V2_NR + r] = sq;
                    if (r < nrows && (warp & 1) == 0 && g == 0) *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                }
            __syncthreads();
            if ((warp & 1) == 0 && g == 0) {
#pragma unroll
                for (int n = 0; n < 16; ++n)
#pragma unroll
                    for (int cc = 0; cc < 2; ++cc) {
                        const int r = 8 * n + 2 * (int) t + cc;
                        if (r < nrows) {
                            const float am = fmaxf(acc[0][n][2 + cc], sam[(warp ^ 1) * V2_NR + r]);
                            uint8_t* o = out + (size_t) (row0 + r) * ((size_t) n_h_blk * AB) + (blk >> 1) * AB;
                            const int stot = ssum[warp * V2_NR + r] + ssum[(warp ^ 1) * V2_NR + r];
                            *(float*) (o + 72 + 4 * hh) = (am / 127.0f) * (float) stot;
                        }
                    }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int n = 0; n < 16; ++n)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = 8 * n + 2 * (int) t + (q & 1);
                        if (r < nrows)
                            dm[(size_t) (row0 + r) * geo.n_embd + V2_WR * fb + 32 * warp + 16 * i + 8 * (q >> 1) + g] =
                                acc[i][n][q];
                    }
        }
        __syncthreads();                                        // the item is done with every buffer; misc[1]
        w = misc[1];
    }
#endif
}
}  // namespace
}  // namespace xolotl::prefill::fused
