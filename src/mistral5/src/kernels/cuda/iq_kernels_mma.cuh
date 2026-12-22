// src/kernels/cuda/iq_kernels_mma.cuh - the IQ3_XXS gate/up kernel and the IQ3_S mmvq kernel of iq_kernels.cu, both
// on the int8 tensor cores.
#pragma once

#include "iq_kernels_multi.cuh"

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstdint>

namespace basalt::kernels {
namespace {

// ---------------------------------------------------------------- IQ3_XXS gate/up on int8 tensor cores
// Per 32-value sub-block k the integer dot of a weight row and an entry's q8_1 block is exact in int32 whichever
// instruction computes it, so mma.sync m16n8k32 s8 takes it for 16 rows x 8 entries at once (A: the signed grid
// values, decoded once per row and sub-block straight into fragments; B: the entries' q8_1 codes; C starts at 0).
// The rest is Split<18>::apply's arithmetic on that integer, and the float terms are summed in row_dot_multi's
// order: the reference's lane L adds the terms k = L, L + 32, L + 64 in turn and the warp butterfly then adds the
// lanes' sums.  Here warp w holds lanes L = w, w + 8, w + 16, w + 24 (the sub-blocks k with k % 8 == w), adds each
// lane's terms in the same order with the same expression, and does the butterfly's first two steps; the block does
// the last three.  So the output is BITWISE native_gu_multi_kernel's (native_grouped_parity checks it).
//
// A block owns 32 consecutive gate or up rows of one group at a time and walks K in chunks of two 256-value blocks
// (196 bytes per row), cp.async'd kGmStages - 1 chunks ahead; the group's entries are staged 8 at a time with each
// q8_1 scale already a float.
constexpr int kGmRows = 32;                           // gate or up rows per block: two m16 tiles
constexpr int kGmCols = 8;                            // entries per pass: the mma's n8
constexpr int kGmStages = 3;                          // weight chunks in the ring
constexpr int kGmSeg = 2 * 98;                        // bytes of a row per chunk: two IQ3_XXS blocks
constexpr int kGmChunk = kGmRows * kGmSeg;            // bytes per ring slot
static_assert(sizeof(block_iq3_xxs) == 98, "the IQ3_XXS block this decodes");
static_assert(kGmCols * kGmRows * 9 * 4 <= kGmStages * kGmChunk, "the partial sums reuse the ring");

// shared memory: the ring, the grid, then kGmCols entries of 9 * n_embd / 32 words each + 4 (no bank conflicts on
// the B fragment loads: the entries' strides fall 4 banks apart)
size_t gu_mma_smem(int64_t n_embd) {
    return (size_t) kGmStages * kGmChunk + 256 * sizeof(uint32_t) +
           (size_t) kGmCols * (size_t) (9 * (n_embd / 32) + 4) * sizeof(uint32_t);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gm_cp4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
}
__device__ __forceinline__ void gm_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template<int N> __device__ __forceinline__ void gm_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
// d = A (16 x 32 s8, row) * B (32 x 8 s8, col), C = 0: the exact int32 dots
__device__ __forceinline__ void gm_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
// the 4 sign bits of grid word w (0..7) of a sub-block: group w / 2's 7 bits with their parity as bit 7
// (unpack_ksigns), bits 4 (w & 1) .. 4 (w & 1) + 3
__device__ __forceinline__ uint32_t gm_sign_nib(uint32_t aux, int w) {
    const uint32_t v = (aux >> (7 * (w >> 1))) & 127u;
    const uint32_t s = v ^ ((__popc(v) & 1u) << 7);
    return (s >> (4 * (w & 1))) & 15u;
}
// a grid word with byte j negated where bit j of `nib` is set: (g ^ 0xff) + 1 per byte, no carry out of a byte as
// every grid value is >= 1 - the bytes __vsub4(g ^ m, m) gives
__device__ __forceinline__ uint32_t gm_signed(uint32_t g, uint32_t nib) {
    const uint32_t b = (nib * 0x204081u) & 0x01010101u;   // bit j of nib to bit 0 of byte j
    const uint32_t m = (b << 8) - b;                      // 0xff in those bytes
    return (g ^ m) + b;
}
// Row `bp` (an IQ3_XXS block in shared memory, 2-byte aligned), sub-block ib: grid words t and 4 + t (values
// 4t..4t+3 and 16+4t..16+4t+3, the A fragment's), the 4-bit scale and the block scale
__device__ __forceinline__ void gm_decode(const uint8_t* bp, int ib, int t, const uint32_t* grid, uint32_t& lo,
                                          uint32_t& hi, int& ls, float& dw) {
    const uint16_t* a16 = (const uint16_t*) (bp + 66 + 4 * ib);
    const uint32_t aux = (uint32_t) a16[0] | ((uint32_t) a16[1] << 16);
    lo = gm_signed(grid[bp[2 + 8 * ib + t]], gm_sign_nib(aux, t));
    hi = gm_signed(grid[bp[6 + 8 * ib + t]], gm_sign_nib(aux, 4 + t));
    ls = (int) (aux >> 28);
    dw = __half2float(*(const __half*) bp);
}
// Chunk c (ring slot `ring`) for warp w: sub-blocks k = 16c + w and 16c + 8 + w, i.e. the reference lanes
// L = k % 32 = w + 8 ((2c + s) % 4), held in acc[.][IIB + s] (IIB = 2 (c & 1)).
template<int IIB>
__device__ __forceinline__ void gm_chunk(float (&acc)[2][4][4], const uint8_t* ring, const uint32_t* s_grid,
                                         const uint32_t* s_x, int xs, int c, int ne, int w, int g, int t) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int k = 16 * c + 8 * s + w;
        uint32_t b0 = 0, b1 = 0;
        if (g < ne) {
            const uint32_t* xp = s_x + g * xs + 9 * k;
            b0 = xp[1 + t];
            b1 = xp[5 + t];
        }
        const float d8a = 2 * t < ne ? __uint_as_float(s_x[(2 * t) * xs + 9 * k]) : 0.0f;
        const float d8b = 2 * t + 1 < ne ? __uint_as_float(s_x[(2 * t + 1) * xs + 9 * k]) : 0.0f;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            uint32_t a[4];
            int ls[2];
            float dw[2];
#pragma unroll
            for (int h = 0; h < 2; ++h)
                gm_decode(ring + (16 * mt + 8 * h + g) * kGmSeg + 98 * s, w, t, s_grid, a[h], a[2 + h], ls[h], dw[h]);
            int si[4];
            gm_mma(si, a, b0, b1);
#pragma unroll
            for (int q = 0; q < 4; ++q) {   // C: rows g (q < 2) and g + 8, entries 2t + (q & 1)
                int sumi = si[q];
                sumi = (ls[q >> 1] * sumi + sumi / 2) / 2;
                const float d = dw[q >> 1] * ((q & 1) ? d8b : d8a);
                acc[mt][IIB + s][q] += d * sumi;
            }
        }
    }
}
#endif

__global__ void __launch_bounds__(256, 2) native_gu_mma_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                               const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups,
                                                               const int32_t* __restrict__ ent_tok,
                                                               const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                               float* __restrict__ gate, float* __restrict__ up) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    extern __shared__ __align__(16) uint8_t s_gm[];
    uint8_t* s_ring = s_gm;
    uint32_t* s_grid = (uint32_t*) (s_gm + kGmStages * kGmChunk);
    uint32_t* s_x = s_grid + 256;
    float* s_part = (float*) s_gm;   // after a pass's K loop: [entry][row][9] (warp w's sum at w)
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    s_grid[tid] = iq3xxs_grid[tid];  // visible from the first barrier of the K loop
    const int row0 = blockIdx.x * kGmRows;                   // 0 .. 2*n_ff, a tile of gate or of up rows
    const bool is_up = row0 >= (int) L.n_ff;
    const int r0 = is_up ? row0 - (int) L.n_ff : row0;
    float* dst = is_up ? up : gate;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r0 * L.gu_row;
    const int xb = (int) (L.n_embd / 32), xw = 9 * xb, xs = xw + 4;
    const int nch = (int) (L.n_embd / 512);
    for (int gi = blockIdx.y; gi < ng; gi += gridDim.y) {   // the group stride, as native_gu_kernel
        const uint8_t* wbase = (const uint8_t*) grp_ptr[gi] + w_off;
        const bool al4 = ((size_t) wbase & 3) == 0;
        const int e0 = grp_start[gi], e1 = grp_start[gi + 1];
        for (int e = e0; e < e1; e += kGmCols) {
            const int ne = min(kGmCols, e1 - e);
            // chunk c into its ring slot: 4-byte cp.async (the rows are 4-byte aligned when the blob is), else
            // 2-byte copies
            auto issue = [&](int c) {
                uint8_t* d = s_ring + (c % kGmStages) * kGmChunk;
                const uint8_t* src = wbase + (size_t) c * kGmSeg;
                if (al4) {
                    for (int q = tid; q < kGmRows * (kGmSeg / 4); q += 256) {
                        const int rr = q / (kGmSeg / 4), wq = q - rr * (kGmSeg / 4);
                        gm_cp4(d + rr * kGmSeg + 4 * wq, src + (size_t) rr * L.gu_row + 4 * wq);
                    }
                } else {
                    for (int q = tid; q < kGmRows * (kGmSeg / 2); q += 256) {
                        const int rr = q / (kGmSeg / 2), wq = q - rr * (kGmSeg / 2);
                        *(uint16_t*) (d + rr * kGmSeg + 2 * wq) =
                            *(const uint16_t*) (src + (size_t) rr * L.gu_row + 2 * wq);
                    }
                }
            };
#pragma unroll
            for (int c = 0; c < kGmStages - 1; ++c) {
                if (c < nch) issue(c);
                gm_commit();
            }
            for (int c = 0; c < ne; ++c) {   // the entries' q8_1 rows, the scale word as the float __low2float gives
                const uint32_t* xsrc = (const uint32_t*) (xq + (size_t) ent_tok[e + c] * xb);
                uint32_t* xd = s_x + c * xs;
                for (int i = tid; i < xw; i += 256) {
                    uint32_t v = xsrc[i];
                    if (i % 9 == 0) v = __float_as_uint(__half2float(__ushort_as_half((unsigned short) (v & 0xFFFFu))));
                    xd[i] = v;
                }
            }
            float acc[2][4][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int q = 0; q < 4; ++q) acc[mt][i][q] = 0.0f;
            for (int c = 0; c < nch; ++c) {
                gm_wait<kGmStages - 2>();   // chunk c is here (this thread's copies) ...
                __syncthreads();            // ... and everyone's; slot (c - 1) % kGmStages is free again
                if (c + kGmStages - 1 < nch) issue(c + kGmStages - 1);
                gm_commit();
                const uint8_t* ring = s_ring + (c % kGmStages) * kGmChunk;
                if (c & 1) gm_chunk<2>(acc, ring, s_grid, s_x, xs, c, ne, w, g, t);
                else gm_chunk<0>(acc, ring, s_grid, s_x, xs, c, ne, w, g, t);
            }
            gm_wait<0>();
            __syncthreads();
            // the butterfly's first two steps in the warp: (L + (L + 16)) for L = w and L = w + 8, then their sum
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int row = 16 * mt + 8 * (q >> 1) + g, col = 2 * t + (q & 1);
                    const float lo = acc[mt][0][q] + acc[mt][2][q];
                    const float hi = acc[mt][1][q] + acc[mt][3][q];
                    s_part[(col * kGmRows + row) * 9 + w] = lo + hi;
                }
            __syncthreads();
            {   // its last three: lanes 0..7 -> 0..3 -> 0..1 -> 0
                const int row = tid & (kGmRows - 1), col = tid / kGmRows;
                if (col < ne) {
                    const float* p = s_part + (col * kGmRows + row) * 9;
                    const float c0 = p[0] + p[4], c1 = p[1] + p[5], c2 = p[2] + p[6], c3 = p[3] + p[7];
                    const float d0 = c0 + c2, d1 = c1 + c3;
                    dst[(size_t) (e + col) * L.n_ff + r0 + row] = d0 + d1;
                }
            }
            __syncthreads();   // the ring and the entries are free for the next pass
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();   // the host launches it only where device code for the tensor-core instructions was built
#endif
}

// ---------------------------------------------------------------- IQ3_S mmvq columns on int8 tensor cores
// mmvq_multi_kernel<21> with the 32-value integer dots on mma.sync m16n8k32 s8, as native_gu_mma_kernel does for
// IQ3_XXS: Split<21>::apply's arithmetic on each integer, the float terms summed in row_dot_multi's order (lane L adds
// k = L, L + 32, ... in turn, then warp_sum).  Warp w takes sub-block w of every block, i.e. the lanes
// L = 8 (kbx % 4) + w; walking the blocks in order it keeps one sum per such lane (acc[.][kbx % 4]), does the
// butterfly's first two steps, and the block does the last three.  So every column is BITWISE mmvq_multi_kernel's
// (iq_multi_parity checks it).
//
// A block owns 16 MT consecutive rows and walks K two blocks (220 bytes per row) at a time; a ring slot holds those
// and the columns' sixteen q8_1 blocks, cp.async'd STAGES - 1 slots ahead.
constexpr int kM3Seg = 2 * 110;    // bytes of a row per slot: two IQ3_S blocks
constexpr int kM3ColWords = 148;   // a staged column: sixteen 9-word q8_1 blocks, padded (conflict-free B loads)
template<int MT> struct M3Cfg {
    static constexpr int R = 16 * MT;                              // rows per block
    static constexpr int STAGES = MT == 1 ? 5 : 3;
    static constexpr int WBYTES = R * kM3Seg;                      // weight bytes of a slot
    static constexpr int SLOT = WBYTES + kGmCols * kM3ColWords * 4;
    static constexpr int RING = STAGES * SLOT;
    static constexpr int SMEM = RING + 512 * 4;                    // and the grid
};
static_assert(sizeof(block_iq3_s) == 110 && sizeof(block_q8_1) == 36, "the blocks this stages");
static_assert(M3Cfg<1>::SMEM <= 48 * 1024 && M3Cfg<2>::SMEM <= 48 * 1024, "static shared memory");
static_assert(M3Cfg<1>::SLOT % 16 == 0 && M3Cfg<2>::SLOT % 16 == 0 && M3Cfg<1>::WBYTES % 16 == 0 &&
              M3Cfg<2>::WBYTES % 16 == 0, "16-byte copies into the column part");
static_assert(kGmCols * M3Cfg<1>::R * 9 * 4 <= M3Cfg<1>::RING && kGmCols * M3Cfg<2>::R * 9 * 4 <= M3Cfg<2>::RING,
              "the partial sums reuse the ring");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gm_cp16(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src) : "memory");
}
// Row `bp` (an IQ3_S block in shared memory, 2-byte aligned), sub-block ib: the signed grid words t and 4 + t (values
// 4t..4t+3 and 16+4t..16+4t+3, the A fragment's; sign bit v of the sub-block's 32 is value v's), the integer scale
// and the block scale
__device__ __forceinline__ void m3_decode(const uint8_t* bp, int ib, int t, const uint32_t* grid, uint32_t& lo,
                                          uint32_t& hi, int& ls, float& dw) {
    const uint32_t qh = bp[66 + ib];
    const uint16_t* s16 = (const uint16_t*) (bp + 74 + 4 * ib);
    const uint32_t sg = (uint32_t) s16[0] | ((uint32_t) s16[1] << 16);
    lo = gm_signed(grid[bp[2 + 8 * ib + t] | (((qh >> t) & 1u) << 8)], (sg >> (4 * t)) & 15u);
    hi = gm_signed(grid[bp[6 + 8 * ib + t] | (((qh >> (4 + t)) & 1u) << 8)], (sg >> (16 + 4 * t)) & 15u);
    ls = 1 + 2 * ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
    dw = __half2float(*(const __half*) bp);
}
// One slot for warp w: blocks 2c and 2c + 1, sub-block w of each, i.e. the lanes L = w + 8 (kbx % 4) held in
// acc[.][IIB + s] (IIB = 2 (c & 1)).  C fragment q: row 16 mt + g (q < 2) or + 8, column 2 t + (q & 1).
template<int MT, int IIB>
__device__ __forceinline__ void m3_slot(float (&acc)[MT][4][4], const uint8_t* slot, const uint32_t* s_grid,
                                        int ncols, int w, int g, int t) {
    const uint32_t* sx = (const uint32_t*) (slot + M3Cfg<MT>::WBYTES);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int k = 8 * s + w;   // the slot's q8_1 block
        uint32_t b0 = 0, b1 = 0;
        if (g < ncols) {
            const uint32_t* xp = sx + g * kM3ColWords + 9 * k;
            b0 = xp[1 + t];
            b1 = xp[5 + t];
        }
        const float d8a = 2 * t < ncols ? __low2float(*(const half2*) (sx + (2 * t) * kM3ColWords + 9 * k)) : 0.0f;
        const float d8b =
            2 * t + 1 < ncols ? __low2float(*(const half2*) (sx + (2 * t + 1) * kM3ColWords + 9 * k)) : 0.0f;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            uint32_t a[4];
            int ls[2];
            float dw[2];
#pragma unroll
            for (int h = 0; h < 2; ++h)
                m3_decode(slot + (16 * mt + 8 * h + g) * kM3Seg + 110 * s, w, t, s_grid, a[h], a[2 + h], ls[h], dw[h]);
            int si[4];
            gm_mma(si, a, b0, b1);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int sumi = si[q];
                sumi *= ls[q >> 1];
                const float d = dw[q >> 1] * ((q & 1) ? d8b : d8a);
                acc[mt][IIB + s][q] += d * sumi;
            }
        }
    }
}
#endif

template<int MT>
__global__ void __launch_bounds__(256, 2) mmvq_iq3s_mma_kernel(const uint8_t* __restrict__ W, size_t rb,
                                                               const block_q8_1* __restrict__ X, float* __restrict__ y,
                                                               int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = M3Cfg<MT>;
    __shared__ __align__(16) uint8_t s_m3[C::SMEM];
    uint32_t* s_grid = (uint32_t*) (s_m3 + C::RING);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    for (int i = tid; i < 512; i += 256) s_grid[i] = iq3s_grid[i];   // visible from the first barrier of the K loop
    const int row0 = blockIdx.x * C::R;
    const int nch = n_in / 512;
    const int last = n_out - 1;   // rows past n_out stage a valid row, never stored
    const uint8_t* xb = (const uint8_t*) X;
    const size_t col_bytes = (size_t) (n_in / 32) * 36;
    const bool w4 = (((size_t) W | rb) & 3) == 0;   // every row 4-byte aligned (rb is a multiple of 4 here)
    const bool x16 = ((size_t) xb & 15) == 0;      // then so is every run of 16 q8_1 blocks
    auto issue_w = [&](int c) {
        uint8_t* d = s_m3 + (c % C::STAGES) * C::SLOT;
        const uint8_t* src = W + (size_t) c * kM3Seg;
        if (w4) {
            for (int q = tid; q < C::R * (kM3Seg / 4); q += 256) {
                const int rr = q / (kM3Seg / 4), wq = q - rr * (kM3Seg / 4);
                gm_cp4(d + rr * kM3Seg + 4 * wq, src + (size_t) min(row0 + rr, last) * rb + 4 * wq);
            }
        } else {
            for (int q = tid; q < C::R * (kM3Seg / 2); q += 256) {
                const int rr = q / (kM3Seg / 2), wq = q - rr * (kM3Seg / 2);
                *(uint16_t*) (d + rr * kM3Seg + 2 * wq) =
                    *(const uint16_t*) (src + (size_t) min(row0 + rr, last) * rb + 2 * wq);
            }
        }
    };
    auto issue_x = [&](int c) {
        uint8_t* d = s_m3 + (c % C::STAGES) * C::SLOT + C::WBYTES;
        const uint8_t* src = xb + (size_t) c * 576;
        if (x16) {
            for (int q = tid; q < ncols * 36; q += 256) {
                const int cc = q / 36, wq = q - cc * 36;
                gm_cp16(d + cc * (kM3ColWords * 4) + 16 * wq, src + cc * col_bytes + 16 * wq);
            }
        } else {
            for (int q = tid; q < ncols * 144; q += 256) {
                const int cc = q / 144, wq = q - cc * 144;
                gm_cp4(d + cc * (kM3ColWords * 4) + 4 * wq, src + cc * col_bytes + 4 * wq);
            }
        }
    };
    // weights (constant) before pdl_wait, activations after it; group 0 holds all of the first weights
#pragma unroll
    for (int c = 0; c < C::STAGES - 1; ++c)
        if (c < nch) issue_w(c);
    pdl_wait();
#pragma unroll
    for (int c = 0; c < C::STAGES - 1; ++c) {
        if (c < nch) issue_x(c);
        gm_commit();
    }
    float acc[MT][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][i][q] = 0.0f;
    for (int c = 0; c < nch; ++c) {
        gm_wait<C::STAGES - 2>();   // slot c is here (this thread's copies) ...
        __syncthreads();            // ... and everyone's; slot (c - 1) % STAGES is free again
        if (c + C::STAGES - 1 < nch) {
            issue_w(c + C::STAGES - 1);
            issue_x(c + C::STAGES - 1);
        }
        gm_commit();
        const uint8_t* slot = s_m3 + (c % C::STAGES) * C::SLOT;
        if (c & 1) m3_slot<MT, 2>(acc, slot, s_grid, ncols, w, g, t);
        else m3_slot<MT, 0>(acc, slot, s_grid, ncols, w, g, t);
    }
    gm_wait<0>();
    __syncthreads();
    float* s_part = (float*) s_m3;   // [column][row][9]: warp w's sum at w
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int q = 0; q < 4; ++q) {   // the butterfly's steps 16 (L and L + 16) and 8
            const int row = 16 * mt + 8 * (q >> 1) + g, col = 2 * t + (q & 1);
            const float lo = acc[mt][0][q] + acc[mt][2][q];
            const float hi = acc[mt][1][q] + acc[mt][3][q];
            s_part[(col * C::R + row) * 9 + w] = lo + hi;
        }
    __syncthreads();
    {   // steps 4, 2 and 1: lanes 0..7 -> 0..3 -> 0..1 -> 0
        const int row = tid % C::R, col = tid / C::R;
        if (col < ncols && row0 + row < n_out) {
            const float* p = s_part + (col * C::R + row) * 9;
            const float c0 = p[0] + p[4], c1 = p[1] + p[5], c2 = p[2] + p[6], c3 = p[3] + p[7];
            const float d0 = c0 + c2, d1 = c1 + c3;
            y[(size_t) col * n_out + row0 + row] = d0 + d1;
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();   // the host launches it only where device code for the tensor-core instructions was built
#endif
}

}  // namespace
}  // namespace basalt::kernels
