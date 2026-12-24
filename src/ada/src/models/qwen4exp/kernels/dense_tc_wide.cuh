// src/models/qwen4exp/kernels/dense_tc_wide.cuh - the wide-window kernels of dense_tc.cu: the int8-row form for more
// columns than one mma takes, in a launch of its own and over a matrix pair, with the partial-sum trees.
#pragma once

#include "dense_tc_dot.cuh"
#include "dense_tc_pair.cuh"

#include "xolotl/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace xolotl::kernels {
namespace {
// The int8-row form for a window of more columns than one mma takes: one launch, each 16-row tile (or a matrix pair's
// tiles) read once into shared memory, and every column group of 8 over it by a warp of its own. A warp keeps the
// partial sums of all the roles of the layout the window's shape takes alone (dense_tc_tile_block's eight warps,
// dense_tc_one_block's 24, dense_tc_block's 4 or 8) - role (hb, q) takes the 32-value blocks 16 u + 4 hb + i of the
// 512-value chunks u = q mod Q, in order - and adds them in that layout's order, so every column has the bits of a
// launch of its columns alone (and of one column alone).
enum WideTree { kWideTile = 0, kWideOne = 1, kWideS1 = 2, kWideS2 = 3 };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
template<int Q, int TREE>
__device__ __forceinline__ float wide_tree(const float (&r)[4][Q]) {
    if constexpr (TREE == kWideTile) {
        return ((r[0][0] + r[0][1]) + (r[1][0] + r[1][1])) + ((r[2][0] + r[2][1]) + (r[3][0] + r[3][1]));
    } else if constexpr (TREE == kWideOne) {
        float h[4];
#pragma unroll
        for (int hb = 0; hb < 4; ++hb) {
            float v = r[hb][0];
#pragma unroll
            for (int q = 1; q < Q; ++q) v += r[hb][q];
            h[hb] = v;
        }
        return (h[0] + h[1]) + (h[2] + h[3]);
    } else if constexpr (TREE == kWideS1) {
        return ((r[0][0] + r[1][0]) + r[2][0]) + r[3][0];
    } else {
        const float v0 = ((r[0][0] + r[1][0]) + r[2][0]) + r[3][0];
        const float v1 = ((r[0][1] + r[1][1]) + r[2][1]) + r[3][1];
        return v0 + v1;
    }
}
#endif
// The same contract as dense_tc_wide_kernel without the partial-sum exchange: a warp is one column group and keeps all four
// hb lane groups' sums of the layout's Q roles itself, so its tree runs on its own registers and a tile's warps never wait on
// each other. Faster where the layout has many roles (kWideOne's 24: 2.1x on the 4096-in shape, 2.1x on the 512-out one); the
// layouts of two roles keep the exchange form, whose four times as many warps hide the weight reads better.
template<int Q, int TREE, int NW>
__global__ void __launch_bounds__(NW * 32) dense_tc_wide_nb_kernel(PairMat m0, PairMat m1, const uint8_t* __restrict__ x,
                                                               int n_in, int ncols, int nslot) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* bar = reinterpret_cast<uint64_t*>(smem);
    uint8_t* slots = smem + 128;
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int blk = (int) blockIdx.x, nblk = (int) gridDim.x;
    const int nchunk = n_in / 512, nb32 = n_in / 32, row_bytes = n_in, stride = n_in + 16, tb = 16 * stride;
    const int nt0 = (m0.n_out + 15) / 16, ntiles = nt0 + (m1.n_out + 15) / 16;
    const int mine = blk < ntiles ? (ntiles - 1 - blk) / nblk + 1 : 0;
    const size_t xrow = (size_t) nb32 * kQ81;
    const int ngroups = (ncols + 7) / 8;
    auto issue = [&](int i) {   // tile i of the block into slot i % nslot (the rows past n_out not copied)
        const int tile = blk + i * nblk;
        const bool second = tile >= nt0;
        const PairMat& m = second ? m1 : m0;
        const int lt = second ? tile - nt0 : tile;
        const int nr = min(16, m.n_out - lt * 16);
        const uint32_t sb = (uint32_t) __cvta_generic_to_shared(slots + (size_t) (i % nslot) * tb);
        const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i % nslot));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bb), "r"((uint32_t) (nr * row_bytes)) : "memory");
        // a row each into a padded stride: the eight rows a fragment read takes sit in different banks
        for (int r = 0; r < nr; ++r)
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         ::"r"(sb + (uint32_t) (r * stride)), "l"(m.w + (size_t) (lt * 16 + r) * row_bytes), "r"((uint32_t) row_bytes), "r"(bb) : "memory");
    };
    if (tid == 0) {
        for (int q = 0; q < nslot; ++q)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"((uint32_t) __cvta_generic_to_shared(bar + q)));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < nslot && i < mine; ++i) issue(i);
    }
    __syncthreads();
    pdl_wait();
    for (int i = 0; i < mine; ++i) {
        const int tile = blk + i * nblk;
        const bool second = tile >= nt0;
        const PairMat& m = second ? m1 : m0;
        const int row0 = (second ? tile - nt0 : tile) * 16;
        {
            uint32_t done = 0;
            const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i % nslot)), par = (uint32_t) (i / nslot) & 1u;
            do {
                asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                             " selp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bb), "r"(par) : "memory");
            } while (!done);
        }
        // rows past n_out read the slot's stale bytes: finite or not, they are never stored
        const uint8_t* rowA = slots + (size_t) (i % nslot) * tb + g * stride;
        const uint8_t* rowB = rowA + 8 * stride;
        const float* scale = reinterpret_cast<const float*>(m.w + (size_t) m.n_out * row_bytes);
        // a warp is a column group of 8: it keeps the partial sums of all four 32-value block lane groups hb of each of
        // the layout's Q chunk roles, so the tree runs in its own registers and the warps never wait on each other
        for (int cg = wp; cg < ngroups; cg += NW) {
            const int nc = min(8, ncols - cg * 8);
            const int gcl = min(g, nc - 1);
            const uint8_t* xg = x + (size_t) cg * 8 * xrow;
            float acc[4][Q][4];
#pragma unroll
            for (int h = 0; h < 4; ++h)
#pragma unroll
                for (int q = 0; q < Q; ++q)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[h][q][e] = 0.0f;
            for (int u0 = 0; u0 < nchunk; u0 += Q) {
#pragma unroll
                for (int q = 0; q < Q; ++q) {
                    const int u = u0 + q;
                    if (u >= nchunk) break;
#pragma unroll
                    for (int hb = 0; hb < 4; ++hb)
#pragma unroll
                        for (int i4 = 0; i4 < 4; ++i4) {
                            const int k = 16 * u + 4 * hb + i4;
                            // columns past nc read the last column's data: they only feed output columns that are not stored
                            const uint8_t* xb = xg + ((size_t) gcl * nb32 + k) * kQ81;
                            const uint32_t b0 = __ldg(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                            const uint32_t b1 = __ldg(reinterpret_cast<const unsigned int*>(xb + 20) + t);
                            float d8[2];
#pragma unroll
                            for (int e = 0; e < 2; ++e)
                                d8[e] = __low2float(__ldg(reinterpret_cast<const half2*>(
                                    xg + ((size_t) min(2 * t + e, nc - 1) * nb32 + k) * kQ81)));
                            int d[4];
                            mma_k32(d, ld32(rowA + 32 * k + 4 * t), ld32(rowB + 32 * k + 4 * t),
                                    ld32(rowA + 32 * k + 16 + 4 * t), ld32(rowB + 32 * k + 16 + 4 * t), b0, b1);
#pragma unroll
                            for (int e = 0; e < 4; ++e) acc[hb][q][e] = fmaf(d8[e & 1], (float) d[e], acc[hb][q][e]);
                        }
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float r[4][Q];
#pragma unroll
                for (int h = 0; h < 4; ++h)
#pragma unroll
                    for (int q = 0; q < Q; ++q) r[h][q] = acc[h][q][e];
                const int row = row0 + g + (e >= 2 ? 8 : 0), col = 2 * t + (e & 1);
                if (col < nc && row < m.n_out)
                    m.y[(size_t) (cg * 8 + col) * m.n_out + row] = __fmul_rn(wide_tree<Q, TREE>(r), __ldg(scale + row));
            }
        }
        if (i == mine - 1) pdl_launch_dependents();
        __syncthreads();   // every warp is done with the slot
        if (tid == 0 && i + nslot < mine) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + nslot);
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

template<int Q, int TREE, int NW>
__global__ void __launch_bounds__(NW * 32) dense_tc_wide_kernel(PairMat m0, PairMat m1, const uint8_t* __restrict__ x,
                                                               int n_in, int ncols, int nslot) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* bar = reinterpret_cast<uint64_t*>(smem);
    float* part = reinterpret_cast<float*>(smem + 128);
    uint8_t* slots = smem + 128 + NW * Q * 512;
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int blk = (int) blockIdx.x, nblk = (int) gridDim.x;
    const int nchunk = n_in / 512, nb32 = n_in / 32, row_bytes = n_in, stride = n_in + 16, tb = 16 * stride;
    const int nt0 = (m0.n_out + 15) / 16, ntiles = nt0 + (m1.n_out + 15) / 16;
    const int mine = blk < ntiles ? (ntiles - 1 - blk) / nblk + 1 : 0;
    const size_t xrow = (size_t) nb32 * kQ81;
    const int ngroups = (ncols + 7) / 8;
    auto issue = [&](int i) {   // tile i of the block into slot i % nslot (the rows past n_out not copied)
        const int tile = blk + i * nblk;
        const bool second = tile >= nt0;
        const PairMat& m = second ? m1 : m0;
        const int lt = second ? tile - nt0 : tile;
        const int nr = min(16, m.n_out - lt * 16);
        const uint32_t sb = (uint32_t) __cvta_generic_to_shared(slots + (size_t) (i % nslot) * tb);
        const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i % nslot));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bb), "r"((uint32_t) (nr * row_bytes)) : "memory");
        // a row each into a padded stride: the eight rows a fragment read takes sit in different banks
        for (int r = 0; r < nr; ++r)
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         ::"r"(sb + (uint32_t) (r * stride)), "l"(m.w + (size_t) (lt * 16 + r) * row_bytes), "r"((uint32_t) row_bytes), "r"(bb) : "memory");
    };
    if (tid == 0) {
        for (int q = 0; q < nslot; ++q)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"((uint32_t) __cvta_generic_to_shared(bar + q)));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < nslot && i < mine; ++i) issue(i);
    }
    __syncthreads();
    pdl_wait();
    for (int i = 0; i < mine; ++i) {
        const int tile = blk + i * nblk;
        const bool second = tile >= nt0;
        const PairMat& m = second ? m1 : m0;
        const int row0 = (second ? tile - nt0 : tile) * 16;
        {
            uint32_t done = 0;
            const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i % nslot)), par = (uint32_t) (i / nslot) & 1u;
            do {
                asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                             " selp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bb), "r"(par) : "memory");
            } while (!done);
        }
        // rows past n_out read the slot's stale bytes: finite or not, they are never stored
        const uint8_t* rowA = slots + (size_t) (i % nslot) * tb + g * stride;
        const uint8_t* rowB = rowA + 8 * stride;
        const float* scale = reinterpret_cast<const float*>(m.w + (size_t) m.n_out * row_bytes);
        // a warp is one 32-value block lane group hb of one column group; the four hb warps of a group hand their
        // partial sums over shared memory and each finishes one of the four values a thread holds
        const int hb = wp & 3, gslot = wp >> 2;
        for (int cg0 = 0; cg0 < ngroups; cg0 += NW / 4) {
            const int cg = cg0 + gslot;
            const bool act = cg < ngroups;
            const int nc = min(8, ncols - cg * 8);
            if (act) {
                const uint8_t* xg = x + (size_t) cg * 8 * xrow;
                float acc[Q][4];
#pragma unroll
                for (int q = 0; q < Q; ++q)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[q][e] = 0.0f;
                for (int u0 = 0; u0 < nchunk; u0 += Q) {
#pragma unroll
                    for (int q = 0; q < Q; ++q) {
                        const int u = u0 + q;
                        if (u >= nchunk) break;
#pragma unroll
                        for (int i4 = 0; i4 < 4; ++i4) {
                            const int k = 16 * u + 4 * hb + i4;
                            uint32_t b0 = 0, b1 = 0;
                            if (g < nc) {
                                const uint8_t* xb = xg + ((size_t) g * nb32 + k) * kQ81;
                                b0 = __ldg(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                                b1 = __ldg(reinterpret_cast<const unsigned int*>(xb + 20) + t);
                            }
                            float d8[2];
#pragma unroll
                            for (int e = 0; e < 2; ++e) {
                                const int col = 2 * t + e;
                                d8[e] = col < nc ? __low2float(__ldg(reinterpret_cast<const half2*>(
                                                       xg + ((size_t) col * nb32 + k) * kQ81)))
                                                 : 0.0f;
                            }
                            int d[4];
                            mma_k32(d, ld32(rowA + 32 * k + 4 * t), ld32(rowB + 32 * k + 4 * t),
                                    ld32(rowA + 32 * k + 16 + 4 * t), ld32(rowB + 32 * k + 16 + 4 * t), b0, b1);
#pragma unroll
                            for (int e = 0; e < 4; ++e) acc[q][e] = fmaf(d8[e & 1], (float) d[e], acc[q][e]);
                        }
                    }
                }
#pragma unroll
                for (int q = 0; q < Q; ++q)
#pragma unroll
                    for (int e = 0; e < 4; ++e) part[((wp * Q + q) * 4 + e) * 32 + lane] = acc[q][e];
            }
            __syncthreads();
            if (act) {
                const int e = hb;   // this warp finishes value e
                float r[4][Q];
#pragma unroll
                for (int h = 0; h < 4; ++h)
#pragma unroll
                    for (int q = 0; q < Q; ++q) r[h][q] = part[((((gslot * 4 + h) * Q + q) * 4) + e) * 32 + lane];
                const int row = row0 + g + (e >= 2 ? 8 : 0), col = 2 * t + (e & 1);
                if (col < nc && row < m.n_out)
                    m.y[(size_t) (cg * 8 + col) * m.n_out + row] = __fmul_rn(wide_tree<Q, TREE>(r), __ldg(scale + row));
            }
            __syncthreads();   // the partial sums are free again
        }
        if (i == mine - 1) pdl_launch_dependents();
        __syncthreads();   // every warp is done with the slot
        if (tid == 0 && i + nslot < mine) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + nslot);
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

}  // namespace
}  // namespace xolotl::kernels
