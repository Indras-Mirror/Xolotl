// src/kernels/cuda/exl3_rows.cuh - the rows kernels of exl3_kernels.cu: the trellis rows products on tensor cores for
// the EXL3 rates and the multi-rate PAIR1 kernels.
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Xolotl's own.
#pragma once

#include "exl3_in_out.cuh"

#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace xolotl::kernels {
namespace {

struct RowsArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    ActRef x;            // [n_mat][cap][n_in] split: the entries' transformed inputs
    float* out;          // [n_mat][cap][n_out]: their inner products
    size_t mat_off;      // the first matrix in the blob
    size_t mat_stride;   // bytes from one matrix to the next
    long long cap;
    int n_mat, n_in, n_out;
    const int32_t* grp_idx = nullptr;      // null: groups 0..*n_groups-1; non-null: bucket indices
    const uint32_t* grp_mat_off = nullptr; // null: scalar mat_off; non-null: per-group byte offset
    int bucket_n = 0;                      // count of groups in grp_idx when grp_idx != nullptr
};

// d += A B on the tensor cores: A 16 x 16 fp16 (four registers of the A fragment), B 16 x 8 fp16, d 16 x 8 fp32.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
__device__ __noinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#else
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
    // Reconstruct m16n8k16 fragments from warp lanes for Volta.
    unsigned lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    for (int k = 0; k < 8; ++k) {
        for (int row = 0; row < 2; ++row) {
            unsigned av = __shfl_sync(0xffffffffu, a[2*(k/4)+row], (lane & 28)+(k%4));
            for (int col = 0; col < 2; ++col) {
                unsigned bv = __shfl_sync(0xffffffffu, k<4 ? b0 : b1, ((lane%4)*2+col)*4+(k%4));
                for (int h = 0; h < 32; h += 16)
                    d[2*row+col] += __half2float(__ushort_as_half((unsigned short)(av>>h))) *
                                    __half2float(__ushort_as_half((unsigned short)(bv>>h)));
            }
        }
    }
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// One tile's A fragment from lane l's eight states.  mul1: lane l's eight steps are outputs l / 4 (steps 0..3) and
// l / 4 + 8 (steps 4..7) against inputs 2 (l % 4) + {0, 1, 8, 9}, the fragment's rows g, g + 8 and columns 2 t,
// 2 t + 1, 2 t + 8, 2 t + 9.  A weight is the mul1 codebook's fp16 value, two to an hfma2.  PAIR1: lane l's pairs
// 4 l .. 4 l + 3 are its odd steps 8 l + 1, + 3, + 5, + 7; pair 4 l + i decodes to inputs 2 (l % 4) + 8 (i % 2) and
// + 1 at output l / 4 + 8 (i / 2), so register r holds the pair's two weights at the same fragment slot.
template<int K2, int N = 0>
__device__ __forceinline__ void tile_frag(const uint32_t (&st)[8], uint32_t (&a)[4]) {
    if constexpr (N) {
        constexpr PairRow p = pair_row(N);
        constexpr uint32_t m1 = pair_mask1_rot3(p);
        constexpr int kPair[4] = {0, 2, 1, 3};   // the pair of A register r
#pragma unroll
        for (int r = 0; r < 4; ++r) a[r] = pair_bits_rot3(st[2 * kPair[r] + 1], p.mult, p.mask0, m1);
    } else {
        uint32_t s[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __dp4a(st[j] * cpu::kExl3Mul1, 0x01010101u, 0x6400u);
        const __half2 k_inv = __halves2half2(__ushort_as_half((unsigned short) 0x1eee), __ushort_as_half((unsigned short) 0x1eee));
        const __half2 k_bias = __halves2half2(__ushort_as_half((unsigned short) 0xc931), __ushort_as_half((unsigned short) 0xc931));
        constexpr int kStep[4] = {0, 4, 2, 6};   // the first of the two steps in A register r
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t p = __byte_perm(s[kStep[r]], s[kStep[r] + 1], 0x5410);
            const __half2 w = __hfma2(*(const __half2*) &p, k_inv, k_bias);
            a[r] = *(const uint32_t*) &w;
        }
    }
}

#include "fast.cuh"
// One warp, blocks [b0, b1) of 128 inputs of one band of 16 outputs, entries row0 .. row0 + nc - 1 (nc <= 8) of
// one expert: a block's tile words and activations are loaded first, then the tensor cores sum its hi and lo parts,
// and each block's hi and lo sums are scaled into running sums, added at the end.  Up to four entries (NARROW) share
// one mma, columns 0..3 their hi parts and 4..7 their lo parts; five to eight take an mma for the hi parts and one
// for the lo parts, with the same sums in the same order, so an entry's result does not depend on the others.  A
// column past the entries reads the last entry's row and is never written.  The warp's sums go to
// part[entry][output].
template<int K2, int N, bool NARROW>
__device__ __forceinline__ void band_rows(const uint32_t* __restrict__ tiles, int b0, int b1, const ActRef& x,
                                          size_t row0, int nc, int n_in, float (*part)[16], int lane) {
    constexpr int W = tile_words<K2, N>();
    using LW = LaneWin<K2, N>;
    const LW lw(lane);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    // the entry of B column gid, and of C columns 2 tig, 2 tig + 1
    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int b = b0; b < b1; ++b) {
        const uint32_t* __restrict__ tb = tiles + (size_t) (8 * b) * tile_stride<K2, N>();
        const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
        float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
        if constexpr (N > 0) {
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const uint32_t* __restrict__ th = tb + (size_t) (4 * half) * tile_stride<K2, N>();
                uint32_t w[4][LW::NW];
                uint2 h[4], l[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w[i][j] = __ldg(th + i * tile_stride<K2, N>() + lw.idx[j]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                    if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 16 * half + 4 * i);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t st[8], a[4];
                    lw.states(w[i], st);
                    tile_frag<K2, N>(st, a);
                    mma16816(dh, a, h[i].x, h[i].y);
                    if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
                }
            }
        } else {
            uint32_t w[8][LW::NW];
            uint2 h[8], l[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < LW::NW; ++j) w[i][j] = __ldg(tb + i * tile_stride<K2, N>() + lw.idx[j]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                h[i] = __ldg(xh + 32 * b + 4 * i);
                if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 4 * i);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t st[8], a[4];
                lw.states(w[i], st);
                tile_frag<K2, N>(st, a);
                mma16816(dh, a, h[i].x, h[i].y);
                if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
            if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
        }
    }
    float run[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)   // NARROW: columns 4..7 (lanes with tig 2, 3) are the lo parts of columns 0..3
        run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
    if (NARROW && tig >= 2) return;
    if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
    if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
}

// Up to 8 entries of one expert on one band: each of the block's NWARP warps takes a run of the band's 128-input
// blocks, and their sums are added in warp order.
template<int K2, int N, int NWARP>
__device__ __forceinline__ void band_entries(const uint32_t* __restrict__ tiles, const ActRef& x, size_t row0, int nc,
                                             int n_in, float* __restrict__ out, int n_out, int band,
                                             float (*part)[8][16]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n_in / kHad;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    if constexpr(N==0 && K2>=3 && K2<=7){
        switch(nc){
#define V(C) case C: volta_rows<K2,C>(tiles,warp*nb/NWARP,(warp+1)*nb/NWARP,x,row0,n_in,part[warp],lane);break;
        V(1) V(2) V(3) V(4)
#undef V
        default: band_rows<K2,N,false>(tiles,warp*nb/NWARP,(warp+1)*nb/NWARP,x,row0,nc,n_in,part[warp],lane);
        }
    }else
#endif
    if (nc <= 4) band_rows<K2, N, true>(tiles, warp * nb / NWARP, (warp + 1) * nb / NWARP, x, row0, nc, n_in, part[warp], lane);
    else band_rows<K2, N, false>(tiles, warp * nb / NWARP, (warp + 1) * nb / NWARP, x, row0, nc, n_in, part[warp], lane);
    __syncthreads();
    if (threadIdx.x < 16 * nc) {
        const int c = threadIdx.x >> 4, o = threadIdx.x & 15;
        float v = part[0][c][o];
#pragma unroll
        for (int w = 1; w < NWARP; ++w) v += part[w][c][o];
        out[(size_t) c * n_out + 16 * band + o] = v;
    }
    __syncthreads();
}

// The tile words of output band `band` of a matrix of kt_n input tiles: mul1 stores [OT][IT][tile]; PAIR1 stores
// [OT/2][IT][2][tile], so a band is half of an output tile pair.
template<int K2, int N>
__host__ __device__ constexpr size_t band_words(int band, int kt_n) {
    constexpr int W = tile_words<K2, N>();
    return N ? (size_t) ((band / 2) * kt_n * 2 * W + (band % 2) * W) : (size_t) band * kt_n * W;
}

// Grid (bands of every matrix, groups side by side), 32 NWARP threads: a block per band; a block row strides over
// the groups past the grid's.
template<int K2, int N, int NWARP>
__device__ __forceinline__ void exl3_rows_stage(const RowsArgs& a, unsigned bx, unsigned by,
                                                float (*part)[8][16]) {
    constexpr int W = tile_words<K2, N>();
    const int bands = a.n_out / 16, m = bx / bands, band = bx % bands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int ng = a.grp_idx ? a.bucket_n : *a.n_groups;
    pdl_launch_dependents();
    if ((int) by < ng && (N == 0 || (band & 1) == 0)) {   // PAIR1 pair-row (2*W) covers bands 2k and 2k+1 together
        const int g0 = a.grp_idx ? a.grp_idx[by] : (int) by;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : a.mat_off;
        const char* t0 = (const char*) (a.grp_ptr[g0] + moff + m * a.mat_stride) +
                         band_words<K2, N>(band, kt_n) * sizeof(uint32_t);
        for (int o = 128 * threadIdx.x; o < kt_n * tile_stride<K2, N>() * 4; o += 128 * blockDim.x)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
    }
    pdl_wait();
    for (int bi = by; bi < ng; bi += gridDim.y) {
        const int g = a.grp_idx ? a.grp_idx[bi] : bi;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : a.mat_off;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff + m * a.mat_stride) +
                                band_words<K2, N>(band, kt_n);
        const int e1 = a.grp_start[g + 1];
        for (int e = a.grp_start[g]; e < e1; e += 8)
            band_entries<K2, N, NWARP>(tiles, xm, (size_t) e, min(8, e1 - e), a.n_in, om + (size_t) e * a.n_out, a.n_out,
                                       band, part);
    }
}

template<int K2, int N, int NWARP>
__global__ void __launch_bounds__(32 * NWARP) exl3_rows_kernel(RowsArgs a) {
    __shared__ float part[NWARP][8][16];
    exl3_rows_stage<K2, N, NWARP>(a, blockIdx.x, blockIdx.y, part);
}

// Single-dispatch multi-rate PAIR1 kernel for exl3_expert_grouped_v8: fuses all PAIR1 rate buckets of one
// matrix pass (GU or Down) into one grid (n_mat * bands, total_groups). Every block owns one expert `g`, so
// rate N and PairRow are block-uniform (0% warp divergence); N <= 42 (KIND=1, NW=2) and N >= 44 (KIND=2, NW=4)
// execute concurrently across different SMs.
constexpr int kMaxPairV8Buckets = 21;

struct PairV8Bucket {
    int32_t off;       // cumulative group start in [0 .. total_groups)
    int32_t end;       // cumulative group end in [0 .. total_groups)
    int32_t idx_off;   // start offset in grp_idx[] (= Exl3RateBucket::off)
    int32_t n;         // PAIR1 rate N in 24..64 (even)
    size_t up_off;     // gate->up byte stride (GU only; 0 for Down)
    uint32_t mult;     // pre-resolved PAIR1 multiplier
    uint32_t mask0;    // pre-resolved PAIR1 mask0
    uint32_t mask1;    // pre-resolved PAIR1 mask1 (half-swapped for rot == 19 -> always rot == 3)
};

struct PairV8Args {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* grp_idx;
    const uint32_t* grp_mat_off;   // nullptr for GU, grp_down_off for Down
    ActRef x;
    float* out;
    long long cap;
    int n_mat, n_in, n_out;
    int total_groups;
    int n_buckets;
    PairV8Bucket buckets[kMaxPairV8Buckets];
};

__device__ __forceinline__ uint32_t bfe16(uint32_t v, uint32_t pos) { return (v >> pos) & 0xffffu; }

template<int KIND>
struct PairLaneWin {
    static constexpr int NW = KIND == 1 ? 2 : 4;
    int idx[NW];
    int sh[KIND];
    uint32_t d[KIND == 1 ? 3 : 2];
    __device__ __forceinline__ PairLaneWin(int lane, int n) {
        const int W = n >> 1;
        const int e0 = pair_step_end(n, 8 * lane - 1);
        const int e1 = pair_step_end(n, 1), e3 = pair_step_end(n, 3);
        const int e5 = pair_step_end(n, 5), e7 = pair_step_end(n, 7);
        if constexpr (KIND == 1) {
            const int e = e0 + e7;
            const int hi = (e - 1) >> 5;
            idx[0] = hi;
            idx[1] = hi == 0 ? W - 1 : hi - 1;
            sh[0] = ((hi + 1) << 5) - e;
            d[0] = (uint32_t) (e7 - e1);
            d[1] = (uint32_t) (e7 - e3);
            d[2] = (uint32_t) (e7 - e5);
        } else {
            const int ea = e0 + e3, eb = e0 + e7;
            const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
            idx[0] = hi0;
            idx[1] = hi0 == 0 ? W - 1 : hi0 - 1;
            idx[2] = hi1;
            idx[3] = hi1 == 0 ? W - 1 : hi1 - 1;
            sh[0] = ((hi0 + 1) << 5) - ea;
            sh[1] = ((hi1 + 1) << 5) - eb;
            d[0] = (uint32_t) (e3 - e1);
            d[1] = (uint32_t) (e7 - e5);
        }
    }
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t mult, uint32_t mask0, uint32_t mask1,
                                         uint32_t (&a)[4]) const {
        if constexpr (KIND == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
            a[0] = pair_bits_rot3(bfe16(v, d[0]), mult, mask0, mask1);
            a[1] = pair_bits_rot3(bfe16(v, d[2]), mult, mask0, mask1);
            a[2] = pair_bits_rot3(bfe16(v, d[1]), mult, mask0, mask1);
            a[3] = pair_bits_rot3(v & 0xffffu, mult, mask0, mask1);
        } else {
            const uint32_t v0 = __funnelshift_r(w[0], w[1], sh[0]);
            const uint32_t v1 = __funnelshift_r(w[2], w[3], sh[1]);
            a[0] = pair_bits_rot3(bfe16(v0, d[0]), mult, mask0, mask1);
            a[1] = pair_bits_rot3(bfe16(v1, d[1]), mult, mask0, mask1);
            a[2] = pair_bits_rot3(v0 & 0xffffu, mult, mask0, mask1);
            a[3] = pair_bits_rot3(v1 & 0xffffu, mult, mask0, mask1);
        }
    }
};

template<int KIND, bool NARROW>
__device__ __forceinline__ void band_rows_pair_dyn(const uint32_t* __restrict__ tiles, int n, uint32_t mult,
                                                   uint32_t mask0, uint32_t mask1, int b0, int b1, const ActRef& x,
                                                   size_t row0, int nc, int n_in, float (*part)[16], int lane) {
    using LW = PairLaneWin<KIND>;
    const LW lw(lane, n);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int b = b0; b < b1; ++b) {
        const uint32_t* __restrict__ tb = tiles + (size_t) (8 * b) * (size_t) n;
        float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const uint32_t* __restrict__ th = tb + (size_t) (4 * half) * (size_t) n;
            uint32_t w[4][LW::NW];
            uint2 h[4], l[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < LW::NW; ++j) w[i][j] = __ldg(th + (size_t) i * (size_t) n + lw.idx[j]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 16 * half + 4 * i);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t a[4];
                lw.frag(w[i], mult, mask0, mask1, a);
                mma16816(dh, a, h[i].x, h[i].y);
                if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
            }
        }
        const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
            if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
        }
    }
    float run[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
    if (NARROW && tig >= 2) return;
    if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
    if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
}

template<int KIND, int NWARP>
__device__ __forceinline__ void band_entries_pair_dyn(const uint32_t* __restrict__ tiles, int n, uint32_t mult,
                                                      uint32_t mask0, uint32_t mask1, const ActRef& x, size_t row0,
                                                      int nc, int n_in, float* __restrict__ out, int n_out, int band,
                                                      float (*part)[8][16], bool more) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n_in / kHad;
    if (nc <= 4)
        band_rows_pair_dyn<KIND, true>(tiles, n, mult, mask0, mask1, warp * nb / NWARP, (warp + 1) * nb / NWARP, x,
                                       row0, nc, n_in, part[warp], lane);
    else
        band_rows_pair_dyn<KIND, false>(tiles, n, mult, mask0, mask1, warp * nb / NWARP, (warp + 1) * nb / NWARP, x,
                                        row0, nc, n_in, part[warp], lane);
    __syncthreads();
    if (threadIdx.x < 16 * nc) {
        const int c = threadIdx.x >> 4, o = threadIdx.x & 15;
        float v = part[0][c][o];
#pragma unroll
        for (int w = 1; w < NWARP; ++w) v += part[w][c][o];
        out[(size_t) c * n_out + 16 * band + o] = v;
    }
    if (more) __syncthreads();
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 8 : (NWARP == 5 ? 6 : 4)) exl3_pair_rows_v8_kernel(PairV8Args a) {
    __shared__ float part[NWARP][8][16];
    const int bands = a.n_out / 16, m = (int) blockIdx.x / bands, band = (int) blockIdx.x % bands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    pdl_launch_dependents();
    if ((int) blockIdx.y < a.total_groups && (band & 1) == 0) {
        int b0 = 0;
        while (b0 + 1 < a.n_buckets && (int) blockIdx.y >= a.buckets[b0].end) ++b0;
        const PairV8Bucket& bk0 = a.buckets[b0];
        const int g0 = a.grp_idx[bk0.idx_off + ((int) blockIdx.y - bk0.off)];
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : (size_t) 0;
        const char* t0 = (const char*) (a.grp_ptr[g0] + moff + (size_t) m * bk0.up_off) +
                         ((size_t) (band >> 1) * (size_t) kt_n * (size_t) bk0.n) * sizeof(uint32_t);
        for (int o = 128 * threadIdx.x; o < kt_n * bk0.n * 4; o += 128 * blockDim.x)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
    }
    pdl_wait();
    for (int gi = (int) blockIdx.y; gi < a.total_groups; gi += (int) gridDim.y) {
        int bi = 0;
        while (bi + 1 < a.n_buckets && gi >= a.buckets[bi].end) ++bi;
        const PairV8Bucket& bk = a.buckets[bi];
        const int g = a.grp_idx[bk.idx_off + (gi - bk.off)];
        const int n = bk.n;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : (size_t) 0;
        const size_t bwords = (size_t) (band >> 1) * (size_t) kt_n * (size_t) n + (size_t) (band & 1) * (size_t) (n >> 1);
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff + (size_t) m * bk.up_off) + bwords;
        const int e1 = a.grp_start[g + 1];
        const bool more_groups = gi + (int) gridDim.y < a.total_groups;
        if (n <= 42) {
            for (int e = a.grp_start[g]; e < e1; e += 8)
                band_entries_pair_dyn<1, NWARP>(tiles, n, bk.mult, bk.mask0, bk.mask1, xm, (size_t) e, min(8, e1 - e),
                                                a.n_in, om + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        } else {
            for (int e = a.grp_start[g]; e < e1; e += 8)
                band_entries_pair_dyn<2, NWARP>(tiles, n, bk.mult, bk.mask0, bk.mask1, xm, (size_t) e, min(8, e1 - e),
                                                a.n_in, om + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        }
    }
}

struct PairV8DevArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    const int32_t* ent_dst;
    const int32_t* ent_expert_ids;
    const Exl3ExpertDesc* descs;
    ActRef x;
    float* out;
    long long cap;
    int n_mat, n_in, n_out;
    int is_down;
};

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 8 : (NWARP == 5 ? 6 : 4)) exl3_pair_rows_v8_dev_kernel(
    PairV8DevArgs a) {
    __shared__ float part[NWARP][8][16];
    const int bands = a.n_out / 16, m = (int) blockIdx.x / bands, band = (int) blockIdx.x % bands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    pdl_launch_dependents();
    // Prefetch the first active group's band weights into L2 while waiting for exl3_in / exl3_mid to finish; the plan
    // arrays (n_groups, grp_start, ent_dst, ent_expert_ids, grp_ptr) and descriptors are immutable during the chain.
    if ((band & 1) == 0) {
        const int ng0 = *a.n_groups;
        if ((int) blockIdx.y < ng0) {
            const int e0 = a.grp_start[blockIdx.y];
            if (e0 < a.grp_start[blockIdx.y + 1]) {
                const int ex0 = a.ent_expert_ids[a.ent_dst[e0]];
                if (ex0 >= 0) {
                    const Exl3ExpertDesc& d0 = a.descs[ex0];
                    const int n0 = a.is_down ? (int) d0.d_n : (int) d0.gu_n;
                    const size_t moff0 = a.is_down ? (size_t) d0.down_off : (size_t) m * (size_t) d0.up_off;
                    const char* t0 = (const char*) (a.grp_ptr[blockIdx.y] + moff0) +
                                     ((size_t) (band >> 1) * (size_t) kt_n * (size_t) n0) * sizeof(uint32_t);
                    for (int o = 128 * threadIdx.x; o < kt_n * n0 * 4; o += 128 * blockDim.x)
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
                }
            }
        }
    }
    pdl_wait();
    const int ng = *a.n_groups;
    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const Exl3ExpertDesc& d = a.descs[ex];
        const int n = a.is_down ? (int) d.d_n : (int) d.gu_n;
        const uint32_t mult = a.is_down ? d.d_mult : d.gu_mult;
        const uint32_t mask0 = a.is_down ? d.d_mask0 : d.gu_mask0;
        const uint32_t mask1 = a.is_down ? d.d_mask1 : d.gu_mask1;
        const size_t moff = a.is_down ? (size_t) d.down_off : (size_t) m * (size_t) d.up_off;
        const size_t bwords = (size_t) (band >> 1) * (size_t) kt_n * (size_t) n + (size_t) (band & 1) * (size_t) (n >> 1);
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff) + bwords;
        const bool more_groups = g + (int) gridDim.y < ng;
        if (n <= 42) {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn<1, NWARP>(tiles, n, mult, mask0, mask1, xm, (size_t) e, min(8, e1 - e),
                                                a.n_in, om + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        } else {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn<2, NWARP>(tiles, n, mult, mask0, mask1, xm, (size_t) e, min(8, e1 - e),
                                                a.n_in, om + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        }
    }
}

}  // namespace
}  // namespace xolotl::kernels
