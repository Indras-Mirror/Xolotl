// src/models/qwen4exp/kernels/qsa_select_seg.cuh - the block scores of qsa_select.cu over rows of different
// sequences: the seg kernel and the rg kernel.
#pragma once

#include "qsa_select_common.cuh"

#include "xolotl/kernels/pdl.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_seg.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace xolotl::kernels {
namespace {
constexpr int MQS = 16;   // queries of one CTA row
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_seg_kernel(QsaSegTable tab,
                                                                            const float* __restrict__ q_idx,
                                                                            const int32_t* __restrict__ steps, int nq,
                                                                            int64_t max_blocks, float* __restrict__ out,
                                                                            int skip_identity) {
    __shared__ __align__(16) float qs[MQS * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[MQS], s_nbid[MQS];
    __shared__ const float* s_pooled[MQS];
    __shared__ int s_ps[MQS];
    __shared__ const float* s_dead[MQS];
    pdl_launch_dependents();
    pdl_wait();
    {   // this CTA row's queries: rows [y MQS, y MQS + MQS) of the call (a launch of gridDim.y rows scores gridDim.y MQS)
        const int q0 = (int) blockIdx.y * MQS;
        if (q0 >= nq) return;
        tab.rows += q0;
        q_idx += (size_t) q0 * IDX_HEADS * IDX_DIM;
        steps += (size_t) q0 * kStepCount;
        out += (size_t) q0 * max_blocks;
        nq = nq - q0 < MQS ? nq - q0 : MQS;
    }
    if (skip_identity) {
        bool all = true;
        for (int q = 0; q < nq; ++q) all = all && steps[q * kStepCount + kStepNKv] <= steps[q * kStepCount + kStepWidth];
        if (all) return;
    }
    if (threadIdx.x < nq) {
        const int slot = tab.rows[threadIdx.x].slot;
        if (slot < 0) {
            s_nkv[threadIdx.x] = 0;
            s_nbid[threadIdx.x] = -1;
            s_pooled[threadIdx.x] = nullptr;
            s_ps[threadIdx.x] = 0;
            s_dead[threadIdx.x] = nullptr;
        } else {
            const QsaSegSlot& sl = tab.slots[slot];
            s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
            s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
            s_pooled[threadIdx.x] = sl.pooled;
            s_ps[threadIdx.x] = sl.pooled_stride;
            s_dead[threadIdx.x] = sl.dead;
        }
    }
    __syncthreads();
    int64_t top = -1;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;
    for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const float4 k4 = *reinterpret_cast<const float4*>((b == n_bid ? s_dead[qi] : s_pooled[qi] + b * s_ps[qi]) + lane * 4);
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
                float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                score += d > 0.0f ? d : 0.0f;
            }
            if (lane == 0) {
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

// The xor butterfly's sums (pairing O = 16, 8, 4, 2, 1) of the C values a lane holds, transposed: while C > 1 the lane
// with bit O set keeps the upper half and sends the lower one, so an exchange moves only what the partner keeps; at C = 1
// it is the plain butterfly. Every partial sum is the butterfly's bit for bit (an add commutes). Of C0 starting values,
// lane l ends with the total of value (l / (32 / C0)) % C0 in x[0].
template <int C, int O>
struct XorTree {
    static __device__ __forceinline__ void run(float* x, int lane) {
        if constexpr (C > 1) {
            const bool up = (lane & O) != 0;
#pragma unroll
            for (int j = 0; j < C / 2; ++j) {
                const float r = __shfl_xor_sync(0xffffffffu, up ? x[j] : x[j + C / 2], O);
                x[j] = (up ? x[j + C / 2] : x[j]) + r;
            }
        } else {
            x[0] += __shfl_xor_sync(0xffffffffu, x[0], O);
        }
        XorTree<(C > 1 ? C / 2 : 1), O / 2>::run(x, lane);
    }
};
template <int C>
struct XorTree<C, 0> {
    static __device__ __forceinline__ void run(float*, int) {}
};

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

// Block scores with the queries in registers (a lane holds its four dims of every head and query), a warp per key
// block: the dot products of all NQ queries go through one transposed butterfly (XorTree) with no branch between the
// queries, so their shuffles overlap. D = 0 loads the next block's key row into registers; D > 0 keeps D rows in flight a
// lane through shared memory (cp.async), for a launch whose CTAs share the SMs' key reads with another CTA row. Per
// (block, query) the sums are block_scores_kernel's bit for bit. CTA row y takes the call's queries [y NQ, y NQ + NQ),
// so a launch of gridDim.y rows scores up to gridDim.y NQ queries.
template <int NQ, int D>
__global__ void __launch_bounds__(SCORE_WARPS * 32, 2) block_scores_rg_kernel(const float* __restrict__ pooled, int64_t ps,
                                                                              const float* __restrict__ dead,
                                                                              const float* __restrict__ q_idx,
                                                                              const int32_t* __restrict__ steps, int nq,
                                                                              int64_t max_blocks, float* __restrict__ out,
                                                                              int skip_identity) {
    constexpr int V = NQ * IDX_HEADS;   // values a lane reduces a block
    constexpr int STEP = 32 / V;        // lanes between consecutive values after the reduction
    __shared__ __align__(16) float4 ring[(D > 0 ? D : 1) * SCORE_WARPS * 32];
    pdl_launch_dependents();
    pdl_wait();
    if (skip_identity) {
        bool all = true;
        for (int q = 0; q < nq; ++q) all = all && steps[q * kStepCount + kStepNKv] <= steps[q * kStepCount + kStepWidth];
        if (all) return;
    }
    {   // this CTA row's queries
        const int q0 = (int) blockIdx.y * NQ;
        if (q0 >= nq) return;
        q_idx += (size_t) q0 * IDX_HEADS * IDX_DIM;
        steps += (size_t) q0 * kStepCount;
        out += (size_t) q0 * max_blocks;
        nq = nq - q0 < NQ ? nq - q0 : NQ;
    }
    int64_t top = 0, low = INT64_MAX;   // the largest and the smallest n_bid
    for (int q = 0; q < nq; ++q) {
        const int64_t nb = steps[q * kStepCount + kStepNBid];
        top = nb > top ? nb : top;
        low = nb < low ? nb : low;
    }
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
    const int64_t lim = top < max_blocks - 1 ? top : max_blocks - 1;
    if (b > lim) return;
    float4 qr[NQ][IDX_HEADS];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        const int qc = qi < nq ? qi : nq - 1;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
            qr[qi][h] = *reinterpret_cast<const float4*>(q_idx + (qc * IDX_HEADS + h) * IDX_DIM + lane * 4);
    }
    // after the reduction lane mine * 4 STEP holds query mine's head 0: it writes that query's score
    const int mine = lane / (4 * STEP);
    const bool writer = lane % (4 * STEP) == 0 && mine < nq;
    const int64_t my_nbid = writer ? steps[mine * kStepCount + kStepNBid] : -1;
    const bool my_tail = writer && steps[mine * kStepCount + kStepNKv] % R != 0;
    // block b's scores against key row `key`; with `tail` (block `low` on) a query whose n_bid is b reads the dead row
    const auto score_as = [&](const float4 key, auto tail) {
        float x[V];
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            float4 k4 = key;
            if constexpr (decltype(tail)::value) {
                if (qi < nq && b == steps[qi * kStepCount + kStepNBid]) k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
            }
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = qr[qi][h];
                x[qi * IDX_HEADS + h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
        }
        XorTree<V, 16>::run(x, lane);
        const float r = x[0] > 0.0f ? x[0] : 0.0f;
        const float g1 = __shfl_down_sync(0xffffffffu, r, STEP), g2 = __shfl_down_sync(0xffffffffu, r, 2 * STEP),
                    g3 = __shfl_down_sync(0xffffffffu, r, 3 * STEP);
        float sc = ((r + g1) + g2) + g3;
        if (writer && b <= my_nbid) {
            if (b == my_nbid && my_tail) sc += 1e9f;
            out[(size_t) mine * max_blocks + b] = sc;
        }
    };
    const auto score = [&](const float4 key) {
        if (b < low) score_as(key, std::false_type{});
        else score_as(key, std::true_type{});
    };
    if constexpr (D > 0) {
        float4* my = ring + threadIdx.x;   // slot i at my[i * SCORE_WARPS * 32]
#pragma unroll
        for (int i = 0; i < D; ++i) {
            if (b + i * wstride <= lim) cp_async16(my + i * SCORE_WARPS * 32, pooled + (b + i * wstride) * ps + lane * 4);
            cp_async_commit();
        }
        for (int slot = 0; b <= lim; b += wstride, slot = slot + 1 == D ? 0 : slot + 1) {
            cp_async_wait<D - 1>();   // this block's row has landed
            score(my[slot * SCORE_WARPS * 32]);
            // the slot is refilled after the score's store, which waits for the row read from it
            if (b + D * wstride <= lim) cp_async16(my + slot * SCORE_WARPS * 32, pooled + (b + D * wstride) * ps + lane * 4);
            cp_async_commit();
        }
        cp_async_wait<0>();
    } else {
        float4 kp = *reinterpret_cast<const float4*>(pooled + b * ps + lane * 4);
        for (; b <= lim; b += wstride) {
            const float4 cur = kp;
            if (b + wstride <= lim) kp = *reinterpret_cast<const float4*>(pooled + (b + wstride) * ps + lane * 4);
            score(cur);
        }
    }
}

}  // namespace
}  // namespace xolotl::kernels
