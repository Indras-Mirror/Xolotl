// src/models/qwen4exp/kernels/dense_tc_ring.cuh - the ring, tile and one-block kernels of dense_tc.cu: the persistent
// ring kernel, the 16-row tile kernel (one bulk copy per tile) and the one-column-group kernel with its smem size.
#pragma once

#include "dense_tc_dot.cuh"

#include "xolotl/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "xolotl/ggml/ggml_common.h"

#include <algorithm>
#include <cstdint>

namespace xolotl::kernels {
namespace {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// block blk of nblk; smem: smem_bytes<TYPE, S, MT, KS>() bytes, 128-byte aligned: the ring, the warp sums and, for
// IQ3_S, the codebook
template<int TYPE, int S, int MT, int KS>
__device__ __forceinline__ void dense_tc_block(int blk, int nblk, uint8_t* smem, const uint8_t* __restrict__ w,
                                               const uint8_t* __restrict__ x, float* __restrict__ y, int n_in,
                                               int n_out, int ncols) {
    constexpr int SB = Fmt<TYPE>::SB, CB = 2 * KS * SB, RS = row_stride(KS * SB), R = 16 * MT, SLOT = R * RS;
    constexpr int NU = RS / 16, NT = MT * KS * 128;
    uint8_t* ring = smem;
    float* red = reinterpret_cast<float*>(smem + S * SLOT);   // [warp][row][column]
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mt = (wp >> 2) % MT, ks = wp / (4 * MT), hb = wp & 3, sbi = 2 * ks + (hb >> 1), n = hb & 1;
    const int nchunk = n_in / (512 * KS), nb32 = n_in / 32;
    const size_t row_bytes = (size_t) (n_in / 256) * SB;
    const int ntiles = (n_out + R - 1) / R;
    const int mine = blk < ntiles ? (ntiles - 1 - blk) / nblk + 1 : 0;
    const int nunits = mine * nchunk;
    auto issue = [&](int u) {   // unit u = (tile, chunk) into slot u % S
        const int tile = blk + (u / nchunk) * nblk, c = u % nchunk;
        uint8_t* dst = ring + (u % S) * SLOT;
        for (int q = tid; q < R * NU; q += NT) {
            const int r = q / NU, k = q - r * NU;
            const int row = min(tile * R + r, n_out - 1);
            const uintptr_t src = (uintptr_t) (w + (size_t) row * row_bytes + (size_t) c * CB);
            const uintptr_t a0 = src & ~(uintptr_t) 15;
            if (k * 16 < (int) (src - a0) + CB)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             ::"r"((unsigned) __cvta_generic_to_shared(dst + r * RS + 16 * k)), "l"(a0 + 16 * k)
                             : "memory");
        }
    };
    auto commit = [] { asm volatile("cp.async.commit_group;\n" ::: "memory"); };
#pragma unroll
    for (int q = 0; q < S - 1; ++q) {
        if (q < nunits) issue(q);
        commit();
    }
    // IQ3_S: the codebook after the warp sums; in for every thread at the first unit's __syncthreads
    const uint32_t* grid = nullptr;
    if constexpr (TYPE == 21) {
        uint32_t* gw = reinterpret_cast<uint32_t*>(red + (NT / 32) * 16 * kMaxCols);
        for (int i = tid; i < 512; i += NT) gw[i] = iq3s_grid[i];
        grid = gw;
    }
    pdl_wait();
    const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if constexpr (TYPE == 23) { t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3]; }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int u = 0; u < nunits; ++u) {
        const int tile = blk + (u / nchunk) * nblk, c = u % nchunk;
        XFrag xf;   // read before the wait: it does not depend on the slot
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = 16 * (KS * c + ks) + 4 * hb + i;   // the 32-value block of the columns
            xf.b0[i] = xf.b1[i] = 0;
            if (g < ncols) {
                const uint8_t* xb = x + ((size_t) g * nb32 + k) * kQ81;
                xf.b0[i] = __ldg(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                xf.b1[i] = __ldg(reinterpret_cast<const unsigned int*>(xb + 20) + t);
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int col = 2 * t + e;
                xf.d8[i][e] = col < ncols ? __low2float(__ldg(reinterpret_cast<const half2*>(
                                                x + ((size_t) col * nb32 + k) * kQ81)))
                                          : 0.0f;
            }
        }
        asm volatile("cp.async.wait_group %0;\n" ::"n"(S - 2) : "memory");
        __syncthreads();   // unit u is in for every thread; the slot of unit u - 1 is free
        if (u + S - 1 < nunits) issue(u + S - 1);
        commit();
        const int row0 = tile * R;
        const int rA = min(row0 + 16 * mt + g, n_out - 1), rB = min(row0 + 16 * mt + g + 8, n_out - 1);
        const uint8_t* slot = ring + (u % S) * SLOT;
        const uint8_t* const p[2] = {
            slot + (16 * mt + g) * RS + ((uintptr_t) (w + (size_t) rA * row_bytes + (size_t) c * CB) & 15) + sbi * SB,
            slot + (16 * mt + g + 8) * RS + ((uintptr_t) (w + (size_t) rB * row_bytes + (size_t) c * CB) & 15) +
                sbi * SB};
        half_sb_terms<TYPE>(acc, p, n, t, xf, t0, t1, t2, t3, grid);
        if (c == nchunk - 1) {   // the tile: each m-tile's warp sums, added in warp order (hb, then ks)
            float* rw = red + wp * 16 * kMaxCols;
            rw[g * kMaxCols + 2 * t] = acc[0];
            rw[g * kMaxCols + 2 * t + 1] = acc[1];
            rw[(g + 8) * kMaxCols + 2 * t] = acc[2];
            rw[(g + 8) * kMaxCols + 2 * t + 1] = acc[3];
            acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
            if (u == nunits - 1) pdl_launch_dependents();
            __syncthreads();
            const int row = tid / kMaxCols, col = tid % kMaxCols;   // R * kMaxCols threads
            if (tid < R * kMaxCols && col < ncols && row0 + row < n_out) {
                float v = 0.0f;
#pragma unroll
                for (int q = 0; q < KS; ++q) {
                    const float* rr = red + ((4 * (q * MT + row / 16)) * 16 + row % 16) * kMaxCols + col;
                    const float vq = ((rr[0] + rr[16 * kMaxCols]) + rr[32 * kMaxCols]) + rr[48 * kMaxCols];
                    v = q == 0 ? vq : v + vq;
                }
                y[(size_t) col * n_out + row0 + row] = dtc_out<TYPE>(v, w, n_out, row_bytes, row0 + row);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
#endif

template<int TYPE, int S, int MT, int KS>
__global__ void __launch_bounds__(MT * KS * 128) dense_tc_kernel(const uint8_t* __restrict__ w,
                                                                 const uint8_t* __restrict__ x, float* __restrict__ y,
                                                                 int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t smem[];
    dense_tc_block<TYPE, S, MT, KS>((int) blockIdx.x, (int) gridDim.x, smem, w, x, y, n_in, n_out, ncols);
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

// Whole tiles: a 16-row tile is contiguous in memory, so it lands in one of two shared-memory slots with one bulk
// copy (the first two before the grid dependency wait).  Warp w takes half super-block w % 4 of the chunks
// w / 4, w / 4 + 2, ... in order; a row's eight warp sums are added as
// ((w0 + w4) + (w1 + w5)) + ((w2 + w6) + (w3 + w7)).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// block blk of nblk (256 threads); smem: tile_smem_bytes<TYPE>(rs) = 128 + 4096 (+ 2048: the IQ3_S codebook) + 2 tiles
// of 16 rs bytes, 128-byte aligned.  rs: the staged rows' stride - the row's bytes (one bulk copy per tile) or more
// (one per row, DEC_DTC2 & 32: one_row_stride)
template<int TYPE>
__device__ __forceinline__ void dense_tc_tile_block(int blk, int nblk, uint8_t* smem, const uint8_t* __restrict__ w,
                                                    const uint8_t* __restrict__ x, float* __restrict__ y, int n_in,
                                                    int n_out, int ncols, int rs) {
    constexpr int SB = Fmt<TYPE>::SB, CB = 2 * SB;
    uint64_t* bar = reinterpret_cast<uint64_t*>(smem);
    float* red = reinterpret_cast<float*>(smem + 128);   // [warp][row][column]
    uint32_t* gw = reinterpret_cast<uint32_t*>(smem + 128 + 8 * 16 * kMaxCols * 4);   // IQ3_S: the codebook
    uint8_t* slots = reinterpret_cast<uint8_t*>(gw) + (TYPE == 21 ? 2048 : 0);
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hb = wp & 3, sbi = hb >> 1, n = hb & 1;
    const int nchunk = n_in / 512, nb32 = n_in / 32;
    const int row_bytes = (n_in / 256) * SB, tb = 16 * row_bytes, ts = 16 * rs;
    const int ntiles = (n_out + 15) / 16;
    // the whole rounds of tiles (tile blk + i nblk), then the tiles left over split by rows into parts, a part a block,
    // so the last round does not leave most SMs idle: a row's dots are its own in the mma (the other rows of the tile
    // only stale bytes never stored), so a part's rows have the bits of the whole tile's. Parts need 16-byte rows.
    const int full = ntiles >= nblk ? ntiles / nblk : 0, left = ntiles - full * nblk;
    int split = 1;
    if (left > 0 && rs == row_bytes && row_bytes % 16 == 0)
        while (split < 16 && left * split * 2 <= nblk) split *= 2;
    const int prow = 16 / split, part_tile = full * nblk + blk / split, part_lo = (blk % split) * prow;
    const bool has_part = left > 0 && blk < left * split && part_tile * 16 + part_lo < n_out;
    const int mine = full + (has_part ? 1 : 0);
    // item i: the tile, its first row and its rows (the rows past n_out are not copied, and never stored)
    auto item = [&](int i, int& tile, int& lo, int& rows) {
        if (i < full) { tile = blk + i * nblk; lo = 0; rows = min(16, n_out - tile * 16); return; }
        tile = part_tile; lo = part_lo; rows = min(prow, n_out - tile * 16 - lo);
    };
    // item i into slot i & 1 by warp 0, its rows at their places in the tile
    auto issue = [&](int i) {
        int tile, lo, rows;
        item(i, tile, lo, rows);
        const uint32_t sb = (uint32_t) __cvta_generic_to_shared(slots + (size_t) (i & 1) * ts);
        const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i & 1));
        if (rs == row_bytes) {
            const uint32_t bytes = (uint32_t) ((rows * row_bytes + 15) & ~15);
            if (lane == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bb), "r"(bytes) : "memory");
                asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             ::"r"(sb + (uint32_t) (lo * row_bytes)), "l"(w + (size_t) tile * tb + (size_t) lo * row_bytes),
                             "r"(bytes), "r"(bb) : "memory");
            }
        } else {
            if (lane == 0)
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bb),
                             "r"((uint32_t) (rows * row_bytes)) : "memory");
            __syncwarp();
            if (lane < rows)
                asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             ::"r"(sb + (uint32_t) (lane * rs)), "l"(w + (size_t) tile * tb + (size_t) lane * row_bytes),
                             "r"((uint32_t) row_bytes), "r"(bb) : "memory");
        }
    };
    const uint32_t* grid = nullptr;
    if constexpr (TYPE == 21) {   // in for every thread at the __syncthreads below
        for (int i = tid; i < 512; i += 256) gw[i] = iq3s_grid[i];
        grid = gw;
    }
    if (wp == 0) {
        if (lane == 0) {
            for (int q = 0; q < 2; ++q)
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"((uint32_t) __cvta_generic_to_shared(bar + q)));
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncwarp();
            for (int i = 0; i < 2 && i < mine; ++i) issue(i);
    }
    __syncthreads();
    pdl_wait();
    const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if constexpr (TYPE == 23) { t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3]; }
    for (int i = 0; i < mine; ++i) {
        int tile, lo, rows;
        item(i, tile, lo, rows);
        const int row0 = tile * 16;
        {
            uint32_t done = 0;
            const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i & 1)), par = (uint32_t) (i >> 1) & 1u;
            do {
                asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                             " selp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bb), "r"(par) : "memory");
            } while (!done);
        }
        const uint8_t* slot = slots + (size_t) (i & 1) * ts;
        // rows past n_out read the slot's stale bytes: finite or not, they are never stored
        const uint8_t* rowA = slot + g * rs + sbi * SB;
        const uint8_t* rowB = slot + (g + 8) * rs + sbi * SB;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = wp >> 2; c < nchunk; c += 2) {
            XFrag xf;
#pragma unroll
            for (int k4 = 0; k4 < 4; ++k4) {
                const int k = 16 * c + 4 * hb + k4;
                xf.b0[k4] = xf.b1[k4] = 0;
                if (g < ncols) {
                    const uint8_t* xb = x + ((size_t) g * nb32 + k) * kQ81;
                    xf.b0[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                    xf.b1[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 20) + t);
                }
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int col = 2 * t + e;
                    xf.d8[k4][e] = col < ncols ? __low2float(__ldg(reinterpret_cast<const half2*>(
                                                     x + ((size_t) col * nb32 + k) * kQ81)))
                                               : 0.0f;
                }
            }
            const uint8_t* const p[2] = {rowA + c * CB, rowB + c * CB};
            half_sb_terms<TYPE>(acc, p, n, t, xf, t0, t1, t2, t3, grid);
        }
        float* rw = red + wp * 16 * kMaxCols;
        rw[g * kMaxCols + 2 * t] = acc[0];
        rw[g * kMaxCols + 2 * t + 1] = acc[1];
        rw[(g + 8) * kMaxCols + 2 * t] = acc[2];
        rw[(g + 8) * kMaxCols + 2 * t + 1] = acc[3];
        if (i == mine - 1) pdl_launch_dependents();
        __syncthreads();   // the slot is read and the warp sums are in
        if (wp == 0 && i + 2 < mine) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + 2);
        }
        if (tid < 16 * kMaxCols) {
            const int row = tid / kMaxCols, col = tid % kMaxCols;
            if (col < ncols && row >= lo && row < lo + rows) {
                const float* rr = red + row * kMaxCols + col;
                constexpr int WS = 16 * kMaxCols;   // one warp's sums
                const float v = ((rr[0] + rr[4 * WS]) + (rr[WS] + rr[5 * WS])) +
                                ((rr[2 * WS] + rr[6 * WS]) + (rr[3 * WS] + rr[7 * WS]));
                y[(size_t) col * n_out + row0 + row] = dtc_out<TYPE>(v, w, n_out, row_bytes, row0 + row);
            }
        }
        __syncthreads();   // the sums are read
    }
}
#endif

template<int TYPE>
__global__ void __launch_bounds__(256) dense_tc_tile_kernel(const uint8_t* __restrict__ w,
                                                           const uint8_t* __restrict__ x, float* __restrict__ y,
                                                           int n_in, int n_out, int ncols, int rs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    dense_tc_tile_block<TYPE>((int) blockIdx.x, (int) gridDim.x, smem, w, x, y, n_in, n_out, ncols, rs);
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

// One tile per block (DEC_DTC2 & 2, where every tile has a block of its own): the 16 rows land by one bulk copy
// each, issued before the grid dependency wait, and NW warps share its chunks: warp w takes half super-block
// w % 4 of the chunks w / 4, w / 4 + NW / 4, ...  A row's sums: per half super-block the warp groups in order, then
// (hb0 + hb1) + (hb2 + hb3).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// tile blk / split, its rows (blk % split) 16 / split on (a row's dots are its own in the mma, the tile's other rows
// stale bytes never stored, so a part's rows have the whole tile's bits); smem: one_smem_bytes<TYPE, NW>(n_in) bytes,
// 128-byte aligned
template<int TYPE, int NW>
__device__ __forceinline__ void dense_tc_one_block(int blk, int split, uint8_t* smem, const uint8_t* __restrict__ w,
                                                   const uint8_t* __restrict__ x, float* __restrict__ y, int n_in,
                                                   int n_out, int ncols) {
    constexpr int SB = Fmt<TYPE>::SB, CB = 2 * SB, NG = NW / 4;
    uint64_t* bar = reinterpret_cast<uint64_t*>(smem);
    uint8_t* slot = smem + 128;
    float* red = reinterpret_cast<float*>(slot);   // [warp][row][column], over the rows once they are read
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hb = wp & 3, sbi = hb >> 1, n = hb & 1;
    const int nchunk = n_in / 512, nb32 = n_in / 32;
    const int row_bytes = (n_in / 256) * SB, rs = one_row_stride(row_bytes);
    const int row0 = blk / split * 16, lo = blk % split * (16 / split), rows = min(16 / split, n_out - row0 - lo);
    const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar);
    uint32_t* grid = reinterpret_cast<uint32_t*>(slot + max(NW * 16 * kMaxCols * 4, 16 * rs));   // IQ3_S: the codebook
    if constexpr (TYPE == 21)
        for (int i = tid; i < 512; i += NW * 32) grid[i] = iq3s_grid[i];
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bb));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        // rows past n_out are not copied (and never stored)
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bb),
                         "r"((uint32_t) (max(rows, 0) * row_bytes)) : "memory");
    }
    __syncthreads();
    if (tid >= lo && tid < lo + rows)   // one bulk copy per row, at a stride that spreads the rows over the banks
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     ::"r"((uint32_t) __cvta_generic_to_shared(slot + tid * rs)),
                     "l"(w + (size_t) (row0 + tid) * row_bytes), "r"((uint32_t) row_bytes), "r"(bb) : "memory");
    pdl_wait();
    const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if constexpr (TYPE == 23) { t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3]; }
    // the first chunk's column data while the tile lands
    auto load_x = [&](XFrag& xf, int c) {
#pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
            const int k = 16 * c + 4 * hb + k4;
            xf.b0[k4] = xf.b1[k4] = 0;
            if (g < ncols) {
                const uint8_t* xb = x + ((size_t) g * nb32 + k) * kQ81;
                xf.b0[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                xf.b1[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 20) + t);
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int col = 2 * t + e;
                xf.d8[k4][e] = col < ncols ? __low2float(__ldg(reinterpret_cast<const half2*>(
                                                 x + ((size_t) col * nb32 + k) * kQ81)))
                                           : 0.0f;
            }
        }
    };
    XFrag xf;
    int c = wp >> 2;
    if (c < nchunk) load_x(xf, c);
    {
        uint32_t done = 0;
        do {
            asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                         " selp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bb), "r"(0u) : "memory");
        } while (!done);
    }
    pdl_launch_dependents();
    // rows past n_out read the slot's stale bytes: finite or not, they are never stored
    const uint8_t* rowA = slot + g * rs + sbi * SB;
    const uint8_t* rowB = slot + (g + 8) * rs + sbi * SB;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (; c < nchunk; c += NG) {
        XFrag xn;
        if (c + NG < nchunk) load_x(xn, c + NG);
        const uint8_t* const p[2] = {rowA + c * CB, rowB + c * CB};
        half_sb_terms<TYPE>(acc, p, n, t, xf, t0, t1, t2, t3, grid);
        xf = xn;
    }
    __syncthreads();   // the rows are read
    float* rw = red + wp * 16 * kMaxCols;
    rw[g * kMaxCols + 2 * t] = acc[0];
    rw[g * kMaxCols + 2 * t + 1] = acc[1];
    rw[(g + 8) * kMaxCols + 2 * t] = acc[2];
    rw[(g + 8) * kMaxCols + 2 * t + 1] = acc[3];
    __syncthreads();
    if (tid < 16 * kMaxCols) {
        const int row = tid / kMaxCols, col = tid % kMaxCols;
        if (col < ncols && row >= lo && row < lo + rows) {
            constexpr int WS = 16 * kMaxCols;   // one warp's sums
            const float* rr = red + row * kMaxCols + col;
            float h[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float v = rr[q * WS];
#pragma unroll
                for (int j = 1; j < NG; ++j) v += rr[(4 * j + q) * WS];
                h[q] = v;
            }
            y[(size_t) col * n_out + row0 + row] = dtc_out<TYPE>((h[0] + h[1]) + (h[2] + h[3]), w, n_out, row_bytes, row0 + row);
        }
    }
}
#endif

template<int TYPE, int NW>
__global__ void __launch_bounds__(NW * 32) dense_tc_one_kernel(const uint8_t* __restrict__ w,
                                                              const uint8_t* __restrict__ x, float* __restrict__ y,
                                                              int n_in, int n_out, int ncols, int split) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    dense_tc_one_block<TYPE, NW>((int) blockIdx.x, split, smem, w, x, y, n_in, n_out, ncols);
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

template<int TYPE, int NW>
constexpr int one_smem_bytes(int n_in) {
    return 128 + std::max(NW * 16 * kMaxCols * 4, 16 * one_row_stride((n_in / 256) * Fmt<TYPE>::SB)) +
           (TYPE == 21 ? 2048 : 0);
}

// Two matrices of one input in one launch (dense_tc_pair): whole 16-row tiles as in dense_tc_tile_block, the first
// matrix's tiles then the second's, each tile with its own format; a tile's arithmetic is dense_tc_tile_block's.
}  // namespace
}  // namespace xolotl::kernels
