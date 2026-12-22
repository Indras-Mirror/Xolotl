// src/kernels/cuda/exl3_band_pair.cuh - fused band-pair cp.async.cg multi-rate PAIR1 kernel for exl3_kernels.cu.
// Processes contiguous even/odd band pairs (2k, 2k+1) in one block, streams 16-byte chunks into warp-private SMEM
// with a 2-stage cp.async.cg pipeline, reuses transformed activations 2x across both bands, and stays zero-spill
// (STACK:0) across both NARROW (nc <= 4) and 1-pass WIDE (nc = 5..8) paths.
#pragma once

#include "exl3_rows.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem_addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *(uint4*) smem_ptr = __ldg((const uint4*) glob_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template<int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// Compile-time PAIR1 bit-window extractor using LOP3/SHF (with PRMT only for byte-aligned offset 8).
template<int N>
struct FastPairLaneWin {
    static constexpr int W = N >> 1;
    static constexpr int kind = LaneWin<0, N>::kind;
    static constexpr int NW = LaneWin<0, N>::NW;
    int idx[NW];
    int sh[2];
    __device__ __forceinline__ explicit FastPairLaneWin(int lane) {
        const int e0 = pair_step_end(N, 8 * lane - 1);
#pragma unroll
        for (int g = 0; g < (kind == 1 ? 1 : 2); ++g) {
            const int e = e0 + (kind == 1 ? pair_step_end(N, 7) : pair_step_end(N, 4 * g + 3));
            const int hi = (e - 1) >> 5, m1 = hi == 0 ? W - 1 : hi - 1;
            sh[g] = ((hi + 1) << 5) - e;
            idx[2 * g] = hi;
            idx[2 * g + 1] = m1;
        }
    }
    static __device__ __forceinline__ uint32_t ext16(uint32_t v, int o) {
        if (o == 0) return v & 0xffffu;
        if (o == 8) return __byte_perm(v, 0u, 0x4421);
        if (o == 16) return v >> 16;
        return (v >> o) & 0xffffu;
    }
    __device__ __forceinline__ void states(const uint32_t (&w)[NW], uint32_t (&st)[8]) const {
        if constexpr (kind == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
#pragma unroll
            for (int i = 1; i < 8; i += 2) st[i] = ext16(v, pair_step_end(N, 7) - pair_step_end(N, i));
        } else {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t v = __funnelshift_r(w[2 * g], w[2 * g + 1], sh[g]);
                st[4 * g + 1] = ext16(v, pair_step_end(N, 4 * g + 3) - pair_step_end(N, 4 * g + 1));
                st[4 * g + 3] = v & 0xffffu;
            }
        }
    }
};

// 2-stage cp.async.cg band-pair inner loop (NARROW: nc <= 4, compile-time rate N).
template<int N>
__device__ __forceinline__ void band_pair_cpasync_narrow_static(
    const uint32_t* __restrict__ pair_tiles, int b0, int b1, const ActRef& x,
    size_t row0, int nc, int n_in, float (*part0)[16], float (*part1)[16],
    uint32_t (*wsmem)[256], int lane, bool preloaded_stage0) {
    constexpr int W = N >> 1;
    using LW = FastPairLaneWin<N>;
    const LW lw(lane);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = gid & 3, ec0 = (2 * tig) & 3, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;

    float rh0[4] = {0.f, 0.f, 0.f, 0.f};
    float rh1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
        auto issue_half = [&](int stage, int hidx) {
            const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) N);
            uint4* dst4 = (uint4*) wsmem[stage];
            if (lane < N) cp_async_cg_16(dst4 + lane, src4 + lane);
            if constexpr (N > 32) {
                if (lane + 32 < N) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
            }
            cp_async_commit();
        };
        if (!preloaded_stage0) issue_half(0, 2 * b0);
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                uint2 h[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = wsmem[stage];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t* t0 = cur + i * N;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], st[8], a[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    lw.states(w0, st);
                    tile_frag<0, N>(st, a);
                    mma16816(dh0, a, h[i].x, h[i].y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    lw.states(w0, st);
                    tile_frag<0, N>(st, a);
                    mma16816(dh1, a, h[i].x, h[i].y);
                }
                __syncwarp();
                stage ^= 1;
            }
            const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rh0[j] = fmaf(dh0[j], j & 1 ? s1 : s0, rh0[j]);
                rh1[j] = fmaf(dh1[j], j & 1 ? s1 : s0, rh1[j]);
            }
        }
    }
    float run0[4], run1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        run0[j] = rh0[j] + __shfl_xor_sync(0xffffffffu, rh0[j], 2);
        run1[j] = rh1[j] + __shfl_xor_sync(0xffffffffu, rh1[j], 2);
    }
    if (tig >= 2) return;
    if (ec0 < nc) {
        part0[ec0][gid] = run0[0]; part0[ec0][gid + 8] = run0[2];
        part1[ec0][gid] = run1[0]; part1[ec0][gid + 8] = run1[2];
    }
    if (ec1 < nc) {
        part0[ec1][gid] = run0[1]; part0[ec1][gid + 8] = run0[3];
        part1[ec1][gid] = run1[1]; part1[ec1][gid + 8] = run1[3];
    }
}

// 2-stage cp.async.cg band-pair inner loop (NARROW: nc <= 4, dynamic rate N for non-specialized rates).
template<int KIND>
__device__ __forceinline__ void band_pair_cpasync_narrow_dyn(
    const uint32_t* __restrict__ pair_tiles, int n, uint32_t mult, uint32_t mask0, uint32_t mask1,
    int b0, int b1, const ActRef& x, size_t row0, int nc, int n_in,
    float (*part0)[16], float (*part1)[16], uint32_t (*wsmem)[256], int lane, bool preloaded_stage0) {
    using LW = PairLaneWin<KIND>;
    const LW lw(lane, n);
    const int W = n >> 1;
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = gid & 3, ec0 = (2 * tig) & 3, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;

    float rh0[4] = {0.f, 0.f, 0.f, 0.f};
    float rh1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
        auto issue_half = [&](int stage, int hidx) {
            const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
            uint4* dst4 = (uint4*) wsmem[stage];
            if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane);
            if (lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
            cp_async_commit();
        };
        if (!preloaded_stage0) issue_half(0, 2 * b0);
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = wsmem[stage];
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    const uint2 hv = __ldg(xh + 32 * b + 16 * half + 4 * i);
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], a[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    lw.frag(w0, mult, mask0, mask1, a);
                    mma16816(dh0, a, hv.x, hv.y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    lw.frag(w0, mult, mask0, mask1, a);
                    mma16816(dh1, a, hv.x, hv.y);
                }
                __syncwarp();
                stage ^= 1;
            }
            const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rh0[j] = fmaf(dh0[j], j & 1 ? s1 : s0, rh0[j]);
                rh1[j] = fmaf(dh1[j], j & 1 ? s1 : s0, rh1[j]);
            }
        }
    }
    float run0[4], run1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        run0[j] = rh0[j] + __shfl_xor_sync(0xffffffffu, rh0[j], 2);
        run1[j] = rh1[j] + __shfl_xor_sync(0xffffffffu, rh1[j], 2);
    }
    if (tig >= 2) return;
    if (ec0 < nc) {
        part0[ec0][gid] = run0[0]; part0[ec0][gid + 8] = run0[2];
        part1[ec0][gid] = run1[0]; part1[ec0][gid + 8] = run1[2];
    }
    if (ec1 < nc) {
        part0[ec1][gid] = run0[1]; part0[ec1][gid + 8] = run0[3];
        part1[ec1][gid] = run1[1]; part1[ec1][gid + 8] = run1[3];
    }
}

// 2-stage cp.async.cg band-pair inner loop (WIDE: nc = 5..8, 1-pass for all PAIR1 rates).
// Stashes band-1 running sums rh1/rl1 in part0/part1 (8 floats/lane, bank-conflict-free) across b iterations
// so live register count stays strictly STACK:0 with zero extra shared memory.
template<int KIND>
__device__ __forceinline__ void band_pair_cpasync_wide_dyn(
    const uint32_t* __restrict__ pair_tiles, int n, uint32_t mult, uint32_t mask0, uint32_t mask1,
    int b0, int b1, const ActRef& x, size_t row0, int nc, int n_in,
    float (*part0)[16], float (*part1)[16], uint32_t (*wsmem)[256], int lane, bool preloaded_stage0) {
    using LW = PairLaneWin<KIND>;
    const LW lw(lane, n);
    const int W = n >> 1;
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = gid, ec0 = 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) (x.hi + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const size_t inv_off0 = (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const size_t inv_off1 = (row0 + min(ec1, nc - 1)) * (size_t) nb;

    float run0[4] = {0.f, 0.f, 0.f, 0.f};
    float run1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
        float rh0[4] = {0.f, 0.f, 0.f, 0.f};
        float rl0[4] = {0.f, 0.f, 0.f, 0.f};
        float* p0 = &part0[0][0];
        float* p1 = &part1[0][0];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p0[j * 32 + lane] = 0.f;
            p1[j * 32 + lane] = 0.f;
        }
        auto issue_half = [&](int stage, int hidx) {
            const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
            uint4* dst4 = (uint4*) wsmem[stage];
            if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane);
            if (lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
            cp_async_commit();
        };
        if (!preloaded_stage0) issue_half(0, 2 * b0);
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f};
            float dl0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f};
            float dl1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = wsmem[stage];
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    const uint2 hv = __ldg(xh + 32 * b + 16 * half + 4 * i);
                    const uint2 lv = __ldg(xl + 32 * b + 16 * half + 4 * i);
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], a[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    lw.frag(w0, mult, mask0, mask1, a);
                    mma16816(dh0, a, hv.x, hv.y);
                    mma16816(dl0, a, lv.x, lv.y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    lw.frag(w0, mult, mask0, mask1, a);
                    mma16816(dh1, a, hv.x, hv.y);
                    mma16816(dl1, a, lv.x, lv.y);
                }
                __syncwarp();
                stage ^= 1;
            }
            const float s0 = __ldg(x.inv + inv_off0 + b), s1 = __ldg(x.inv + inv_off1 + b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = j & 1 ? s1 : s0;
                rh0[j] = fmaf(dh0[j], sc, rh0[j]);
                rl0[j] = fmaf(dl0[j], sc, rl0[j]);
                p0[j * 32 + lane] = fmaf(dh1[j], sc, p0[j * 32 + lane]);
                p1[j * 32 + lane] = fmaf(dl1[j], sc, p1[j * 32 + lane]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            run0[j] = rh0[j] + rl0[j];
            run1[j] = p0[j * 32 + lane] + p1[j * 32 + lane];
        }
        __syncwarp();
    }
    if (ec0 < nc) {
        part0[ec0][gid] = run0[0]; part0[ec0][gid + 8] = run0[2];
        part1[ec0][gid] = run1[0]; part1[ec0][gid + 8] = run1[2];
    }
    if (ec1 < nc) {
        part0[ec1][gid] = run0[1]; part0[ec1][gid + 8] = run0[3];
        part1[ec1][gid] = run1[1]; part1[ec1][gid + 8] = run1[3];
    }
}

// Band-pair multi-rate kernel: compile-time shifts & masks for core PAIR1 rates (with dynamic cp.async fallback
// covering all 21 PAIR1 rates), 2-stage cp.async.cg into warp-private SMEM, 2x activation reuse, 1-pass NARROW
// (nc <= 4) and WIDE (nc = 5..8), and strictly zero register spills (STACK:0 across all NWARP). Preloads stage 0
// of the first active group ahead of pdl_wait().
template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 6 : (NWARP == 5 ? 4 : 3))
exl3_pair_bands_v8_kernel(PairV8Args a) {
    __shared__ float part[2][NWARP][8][16];
    alignas(16) __shared__ uint32_t wsmem[NWARP][2][256];
    const int pbands = a.n_out / 32, m = (int) blockIdx.x / pbands, pb = (int) blockIdx.x % pbands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    pdl_launch_dependents();
    bool preloaded = false;
    if ((int) blockIdx.y < a.total_groups && b0 < b1) {
        int b_i = 0;
        while (b_i + 1 < a.n_buckets && (int) blockIdx.y >= a.buckets[b_i].end) ++b_i;
        const PairV8Bucket& bk0 = a.buckets[b_i];
        const int g0 = a.grp_idx[bk0.idx_off + ((int) blockIdx.y - bk0.off)];
        if (a.grp_start[g0] < a.grp_start[g0 + 1]) {
            const int n0 = bk0.n;
            const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : (size_t) 0;
            const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[g0] + moff + (size_t) m * bk0.up_off) +
                                 (size_t) pb * (size_t) kt_n * (size_t) n0 + (size_t) (8 * b0) * (size_t) n0;
            const uint4* src4 = (const uint4*) t0;
            uint4* dst4 = (uint4*) wsmem[warp][0];
            if (lane < n0) cp_async_cg_16(dst4 + lane, src4 + lane);
            if (lane + 32 < n0) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
            cp_async_commit();
            preloaded = true;
        }
    }
    pdl_wait();
    for (int gi = (int) blockIdx.y; gi < a.total_groups; gi += (int) gridDim.y) {
        int bi = 0;
        while (bi + 1 < a.n_buckets && gi >= a.buckets[bi].end) ++bi;
        const PairV8Bucket& bk = a.buckets[bi];
        const int g = a.grp_idx[bk.idx_off + (gi - bk.off)];
        const int n = bk.n;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : (size_t) 0;
        const size_t bwords = (size_t) pb * (size_t) kt_n * (size_t) n;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff + (size_t) m * bk.up_off) + bwords;
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        const bool more_groups = gi + (int) gridDim.y < a.total_groups;
        for (int e = e0; e < e1; e += 8) {
            const int nc = min(8, e1 - e);
            const bool pre = preloaded && (gi == (int) blockIdx.y) && (e == e0);
            if (nc <= 4) {
                switch (n) {
                    case 24: band_pair_cpasync_narrow_static<24>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre); break;
                    case 26: band_pair_cpasync_narrow_static<26>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre); break;
                    case 32: band_pair_cpasync_narrow_static<32>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre); break;
                    case 40: band_pair_cpasync_narrow_static<40>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre); break;
                    case 42: band_pair_cpasync_narrow_static<42>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre); break;
                    case 44: band_pair_cpasync_narrow_static<44>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre); break;
                    case 46: band_pair_cpasync_narrow_static<46>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre); break;
                    case 48: band_pair_cpasync_narrow_static<48>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre); break;
                    case 52: band_pair_cpasync_narrow_static<52>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre); break;
                    case 54: band_pair_cpasync_narrow_static<54>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre); break;
                    case 56: band_pair_cpasync_narrow_static<56>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre); break;
                    case 64: band_pair_cpasync_narrow_static<64>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre); break;
                    default:
                        if (n <= 42) band_pair_cpasync_narrow_dyn<1>(tiles, n, bk.mult, bk.mask0, bk.mask1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre);
                        else band_pair_cpasync_narrow_dyn<2>(tiles, n, bk.mult, bk.mask0, bk.mask1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre);
                        break;
                }
            } else {
                if (n <= 42) band_pair_cpasync_wide_dyn<1>(tiles, n, bk.mult, bk.mask0, bk.mask1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre);
                else band_pair_cpasync_wide_dyn<2>(tiles, n, bk.mult, bk.mask0, bk.mask1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre);
            }
            __syncthreads();
            for (int idx = (int) threadIdx.x; idx < 32 * nc; idx += 32 * NWARP) {
                const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
                float v = part[s2][0][c][o16];
#pragma unroll
                for (int w = 1; w < NWARP; ++w) v += part[s2][w][c][o16];
                om[(size_t) (e + c) * a.n_out + 32 * pb + o] = v;
            }
            if (e + 8 < e1 || more_groups) __syncthreads();
        }
    }
}

}  // namespace
}  // namespace basalt::kernels
