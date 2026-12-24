// src/models/qwen4exp/kernels/dec_moe_share.cuh - CUDA0's VRAM share: the one-launch kernel, the copy-engine
// (TMA) kernel and the three-launch form with NR rows a warp.
// A section of dec_moe.cuh; it stands on the shared expert kernels' device code that dec_moe_prelude.cuh
// brings before it.
#pragma once

#include "dec_moe_ring.cuh"

#include "xolotl/models/qwen4exp/kernels/dec_moe.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace xolotl::kernels {
namespace {

// CUDA0's VRAM share in one launch over the device plan (a co-resident grid; `sync`: [0] arrivals, [1..] per group).
template<int TG, int TD>
__global__ void __launch_bounds__(kDmThreads) dm_vram_kernel(const DmPlan* __restrict__ plan,
                                                             const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                             float* gate, float* up, float* out, unsigned int* sync) {
    __shared__ DmShared sm;
    const int tid = threadIdx.x;
    const int ng = plan->counts[0];
    for (int i = tid; i <= ng; i += kDmThreads) {
        sm.start[i] = plan->start[i];
        if (i < ng) sm.gptr[i] = plan->ptr[i];
    }
    for (int i = tid; i < kDmCap; i += kDmThreads) {
        sm.tok[i] = plan->tok[i];
        sm.dst[i] = plan->dst[i];
    }
    if (tid == 0) sm.ng = ng;
    __syncthreads();
    dm_experts<TG, TD>(sm, xq, L, gate, up, out, sync + 1, blockIdx.x, gridDim.x);
    if (dm_arrive(sync, gridDim.x, sync + 1, ng)) sync[0] = 0u;
}

// ---------------------------------------------------------------- the VRAM share through the copy engine (TMA)
// Each block walks its work items (b, b + nb, ...: gate/up items of 8 rows, then down items of 32 rows) with every
// item's weight rows brought into shared memory by a bulk copy issued kTmaStages - 1 items ahead, so a block keeps
// several items in flight whatever its warps are doing; the rows are then read from shared memory by the same row
// dots (the same bits).  A down item waits for its group's gate/up items (counters, as dm_experts).
constexpr int kTmaStages = 3;
constexpr int kTmaStage = 11776;          // bytes: the largest item (32 IQ4_NL down rows, 8 IQ4_XS gate/up rows)
// The TMA bulk-copy pipeline (mbarrier + cp.async.bulk + the cluster fence) needs sm_90: a build for an
// older peer card compiles none of it, and the host side must not choose kind 1 there (the plain kernel
// path below covers the same formats).
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
constexpr int kTmaGuRows = 8, kTmaDownRows = 32;

constexpr int kDmTmaCap = 128;   // static shared-memory budget keeps TMA tables at 128 entries

struct DmTmaShared {
    alignas(128) uint8_t stage[kTmaStages][kTmaStage];
    alignas(8) unsigned long long bar[kTmaStages];
    alignas(16) block_q8_1 hq[kDmTileEnt * 20];
    alignas(16) float out[kDmTileEnt * kTmaDownRows];
    int32_t start[kDmTmaCap + 1], tok[kDmTmaCap], dst[kDmTmaCap];
    unsigned long long gptr[kDmTmaCap];
};

__device__ __forceinline__ uint32_t dm_smem(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void dm_bulk(void* dst, const void* src, uint32_t bytes, unsigned long long* bar) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(dm_smem(bar)), "r"(bytes) : "memory");
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dm_smem(dst)), "l"(src), "r"(bytes), "r"(dm_smem(bar)) : "memory");
}
__device__ __forceinline__ void dm_bar_wait(unsigned long long* bar, uint32_t parity) {
    uint32_t ok = 0;
    while (!ok)
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(ok) : "r"(dm_smem(bar)), "r"(parity) : "memory");
}

// sm's groups (ng, start, gptr, tok, dst set) through the bulk-copy pipeline: block b of nb takes items b, b + nb, ...
// (gate/up items of 8 rows, then down items of 32 rows); `base` counts the block's earlier items on these barriers
// (their phases).  Returns the items it took.
template<int TG, int TD>
__device__ int dm_experts_tma(DmTmaShared& sm, int ng, const block_q8_1* __restrict__ xq, const NativeExpertLayout& L,
                              float* gate, float* up, float* out, unsigned int* done, int b, int nb, int base) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nga = (int) (2 * L.n_ff / kTmaGuRows), ndn = (int) (L.n_embd / kTmaDownRows);
    const int na = ng * nga, total = na + ng * ndn;
    auto issue = [&](int k) {
        const int it = b + k * nb;
        if (it >= total) return;
        const uint8_t* src;
        uint32_t bytes;
        if (it < na) {
            const int g = it / nga, c = it - g * nga;
            bytes = (uint32_t) (kTmaGuRows * L.gu_row);
            src = (const uint8_t*) sm.gptr[g] + (size_t) c * bytes;
        } else {
            const int j = it - na, g = j / ndn, c = j - g * ndn;
            bytes = (uint32_t) (kTmaDownRows * L.d_row);
            src = (const uint8_t*) sm.gptr[g] + L.down_off + (size_t) c * bytes;
        }
        const int st = (base + k) % kTmaStages;
        dm_bulk(sm.stage[st], src, bytes, &sm.bar[st]);
    };
    __syncthreads();                             // the stages' earlier contents are consumed
    if (tid == 0)
        for (int k = 0; k < kTmaStages - 1; ++k) issue(k);
    int g_staged = -1, k = 0;
    for (; b + k * nb < total; ++k) {
        const int it = b + k * nb;
        if (k > 0) __syncthreads();              // stage (k - 1) is consumed: refill it
        if (tid == 0) {
            // the warps read the stage with generic loads; the refill is an async-proxy write
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(k + kTmaStages - 1);
        }
        const int st = (base + k) % kTmaStages;
        const uint32_t parity = (uint32_t) (((base + k) / kTmaStages) & 1);
        const uint8_t* rows = sm.stage[st];
        if (it < na) {
            const int g = it / nga, c = it - g * nga;
            dm_bar_wait(&sm.bar[st], parity);
            dm_gu_row<TG, false>(rows + (size_t) warp * L.gu_row, c * kTmaGuRows + warp, sm.start[g], sm.start[g + 1],
                                 sm.tok, xq, L, gate, up, nullptr, lane, sm.gptr[g]);
            __threadfence();
            __syncthreads();
            if (tid == 0) atomicAdd(done + g, 1u);
        } else {
            const int j = it - na, g = j / ndn, c = j - g * ndn;
            const int e0 = sm.start[g], e1 = sm.start[g + 1];
            if (g != g_staged) {
                if (tid == 0) {
                    while (*(volatile unsigned int*) (done + g) < (unsigned int) nga) __nanosleep(20);
                    __threadfence();
                }
                __syncthreads();
                dm_swiglu_q8(gate, up, e0, e1, (int) L.n_ff, sm.hq, tid);
                g_staged = g;
                __syncthreads();
            }
            dm_bar_wait(&sm.bar[st], parity);
            constexpr int R = dm_down_rows<TD>();
#pragma unroll
            for (int sb = 0; sb < kTmaDownRows / R; ++sb)
                dm_down_item<TD>(rows + (size_t) (sb * R) * L.d_row, e0, e1, sm.hq, L, c * (kTmaDownRows / R) + sb,
                                 sm.out + sb * R, tid, kTmaDownRows, sm.gptr[g]);
            __syncthreads();
            constexpr int q = kTmaDownRows / 4;
            const int nq = (e1 - e0) * q;
            for (int i = tid; i < nq; i += kDmThreads) {
                const int e = i / q, cc = i - e * q;
                *(float4*) (out + (size_t) sm.dst[e0 + e] * L.n_embd + c * kTmaDownRows + cc * 4) =
                    *(const float4*) &sm.out[e * kTmaDownRows + cc * 4];
            }
        }
    }
    return k;
}

__device__ __forceinline__ void dm_bars_init(DmTmaShared& sm) {
    if (threadIdx.x == 0) {
        for (int i = 0; i < kTmaStages; ++i)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(dm_smem(&sm.bar[i])) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
}

template<int TG, int TD>
__global__ void __launch_bounds__(kDmThreads) dm_vram_tma_kernel(const DmPlan* __restrict__ plan,
                                                                 const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                                 float* gate, float* up, float* out, unsigned int* sync) {
    __shared__ DmTmaShared sm;
    const int tid = threadIdx.x;
    const int ng = min(plan->counts[0], kDmTmaCap);
    for (int i = tid; i <= ng; i += kDmThreads) {
        sm.start[i] = plan->start[i];
        if (i < ng) sm.gptr[i] = plan->ptr[i];
    }
    for (int i = tid; i < kDmTmaCap; i += kDmThreads) {
        sm.tok[i] = plan->tok[i];
        sm.dst[i] = plan->dst[i];
    }
    dm_bars_init(sm);
    dm_experts_tma<TG, TD>(sm, ng, xq, L, gate, up, out, sync + 1, blockIdx.x, gridDim.x, 0);
    if (dm_arrive(sync, gridDim.x, sync + 1, ng)) sync[0] = 0u;
}
#endif  // sm_90+ (the TMA pipeline)

// ---------------------------------------------------------------- the VRAM share as three launches, NR rows a warp
// row_dot_multi over NR rows at once: each row's sums are row_dot_multi's (the same calls, k lane-strided, added in the
// same order, the same warp_sum); the rows only share the loop, so a warp has NR rows' loads in flight.
template<int TY, int NC, int NR, bool EXACT_N, bool STAGE_GRID>
__device__ __forceinline__ void rows_dot_multi(const uint8_t* const (&rows)[NR], const block_q8_1* x, const int (&off)[NC],
                                               int n, int nb, int lane, float (&s)[NR][NC],
                                               const uint32_t* __restrict__ s_grid) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s[r][c] = 0.0f;
    const int nk = nb * F::ipb;
    if (nk <= 3 * 32) {   // every weight part of the lane loaded first (up to 3 per row), then the same adds in k order
        typename S::W w[3][NR];
#pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int k = lane + 32 * it;
            if (k < nk) {
                const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
#pragma unroll
                for (int r = 0; r < NR; ++r) w[it][r] = S::template load<STAGE_GRID>(rows[r], kbx, iqs, s_grid);
            }
        }
#pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int k = lane + 32 * it;
            if (k < nk) {
                const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
#pragma unroll
                for (int r = 0; r < NR; ++r)
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (EXACT_N || c < n) s[r][c] += S::apply(w[it][r], x + off[c] + kbx * (F::qk / 32), iqs);
            }
        }
    } else
    for (int k = lane; k < nk; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        typename S::W w[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) w[r] = S::template load<STAGE_GRID>(rows[r], kbx, iqs, s_grid);
#pragma unroll
        for (int r = 0; r < NR; ++r)
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (EXACT_N || c < n) s[r][c] += S::apply(w[r], x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[r][c] = warp_sum(s[r][c]);
}

// native_gu_multi_kernel with NR rows a warp (rows row0 + 8 i): block x covers 8 NR rows, block row y a group
template<int TG, int NR, bool STAGE_GRID = kStageIqGrid<TG>>
__global__ void __launch_bounds__(256) dm_gu_kernel(const DmPlan* __restrict__ plan, const block_q8_1* __restrict__ xq,
                                                    NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) {
    const int ng = plan->counts[0];
    if ((int) blockIdx.y >= ng) return;
    __shared__ alignas(16) uint32_t s_grid_buf[IqGridWords<TG, STAGE_GRID>::value];
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE_GRID>(s_grid_buf, threadIdx.x, 256);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * (GU_ROWS * NR) + warp;
    const int nrow = 2 * (int) L.n_ff;
    if (row0 >= nrow) return;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int g = blockIdx.y;
    const uint8_t* blob = (const uint8_t*) plan->ptr[g];
    const uint8_t* rows[NR];
    int rr[NR];
#pragma unroll
    for (int i = 0; i < NR; ++i) {
        rr[i] = row0 + GU_ROWS * i < nrow ? row0 + GU_ROWS * i : row0;
        rows[i] = blob + (size_t) rr[i] * L.gu_row;
    }
    [[maybe_unused]] float sc[NR];
#pragma unroll
    for (int i = 0; i < NR; ++i) sc[i] = expert_out_scale<TG>(plan->ptr[g], L, rr[i] >= L.n_ff ? 1 : 0);
    auto put = [&](int i, int e, float v) {
        if (row0 + GU_ROWS * i >= nrow) return;
        if constexpr (TG == 40) v *= sc[i];
        const int row = rr[i];
        if (row >= L.n_ff) up[(size_t) e * L.n_ff + row - (int) L.n_ff] = v;
        else gate[(size_t) e * L.n_ff + row] = v;
    };
    const int32_t* ent_tok = plan->tok;
    const int e0 = plan->start[g], e1 = plan->start[g + 1];
    for (int e = e0; e < e1; e += GRP_NC) {
        const int n = min(GRP_NC, e1 - e);
        if (n == 1) {
            const int off1[1] = { ent_tok[e] * xb };
            float s1[NR][1];
            rows_dot_multi<TG, 1, NR, true, STAGE_GRID>(rows, xq, off1, 1, nb, lane, s1, s_grid);
            if (lane == 0)
#pragma unroll
                for (int i = 0; i < NR; ++i) put(i, e, s1[i][0]);
        } else if (n == 2) {
            const int off2[2] = { ent_tok[e] * xb, ent_tok[e + 1] * xb };
            float s2[NR][2];
            rows_dot_multi<TG, 2, NR, true, STAGE_GRID>(rows, xq, off2, 2, nb, lane, s2, s_grid);
            if (lane < 2)
#pragma unroll
                for (int i = 0; i < NR; ++i) put(i, e + lane, s2[i][lane]);
        } else {
            int off[GRP_NC];
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
            float sm[NR][GRP_NC];
            rows_dot_multi<TG, GRP_NC, NR, false, STAGE_GRID>(rows, xq, off, n, nb, lane, sm, s_grid);
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c)
                if (c < n && lane == c)
#pragma unroll
                    for (int i = 0; i < NR; ++i) put(i, e + c, sm[i][c]);
        }
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900  // the TMA kernel exists on this build
template<int TG, int TD>
int dm_vram_tma_blocks() {
    static int known[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (known[dev] == 0) {
        int sms = 0, per = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, dm_vram_tma_kernel<TG, TD>, kDmThreads, 0) != cudaSuccess) {
            cudaGetLastError();
            per = 0;
        }
        known[dev] = per > 0 ? sms * per : -1;
    }
    return known[dev];
}
#endif  // the TMA kernel exists on this build

template<int TG, int TD>
int dm_vram_blocks() {
    static int known[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (known[dev] == 0) {
        int sms = 0, per = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, dm_vram_kernel<TG, TD>, kDmThreads, 0) != cudaSuccess) {
            cudaGetLastError();
            per = 0;
        }
        known[dev] = per > 0 ? sms * per : -1;
    }
    return known[dev];
}

}  // namespace
}  // namespace xolotl::kernels
