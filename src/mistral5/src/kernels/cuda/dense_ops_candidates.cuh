// src/kernels/cuda/dense_ops_candidates.cuh - the candidate kernels of dense_ops.cu: the candidate score, the path,
// the pairs and the walk.
#pragma once

#include "dense_ops_common.cuh"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/pdl.hpp"
#include "philox.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace basalt::kernels {
namespace {

// candidate k's score at position p: its log probability plus the selector's dot v (0 without a predecessor)
__device__ __forceinline__ float candidate_score(const float* row, int k, float v, int p, const float* u_scale,
                                                 const float* c_scale) {
    const int32_t cand = __float_as_int(row[2 + 2 * k]);
    const float us = u_scale ? u_scale[p] : 1.0f;
    const float cs = c_scale ? c_scale[p] : 1.0f;
    return cand >= 0 ? us * row[3 + 2 * k] + cs * v : -INFINITY;
}

// token id's selector row: its shortlisted row, else the whole table's (SelectorRows)
__device__ __forceinline__ const uint16_t* selector_row(const uint16_t* rows, const uint16_t* all, const int32_t* col_of,
                                                        int32_t id, int rank) {
    if (col_of == nullptr) return rows + (size_t) id * rank;
    const int32_t c = __ldg(col_of + id);
    return c >= 0 ? rows + (size_t) c * rank : all + (size_t) id * rank;
}

// the selector's dot of candidate `cand` after `prev` at position p, on one warp: lane L adds its ranks L, L + 32, ..
// in order (ph = pred * h rounded, then one FMA), then the warp's xor tree
__device__ __forceinline__ float candidate_dot(const float* h, const uint16_t* pred, const uint16_t* succ, int rank,
                                               int32_t prev, int32_t cand, int p, int lane, const SelectorRows& sel) {
    const uint16_t* pr = selector_row(pred, sel.pred_all, sel.col_of, prev, rank);
    const uint16_t* sr = selector_row(succ, sel.succ_all, sel.col_of, cand, rank);
    float v = 0.0f;
    for (int i = lane; i < rank; i += 32) {
        const float ph = __fmul_rn(__uint_as_float((uint32_t) pr[i] << 16), h[(size_t) p * rank + i]);
        v = __fmaf_rn(ph, __uint_as_float((uint32_t) sr[i] << 16), v);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One thread's pick at position p from the scores: the best score (temperature <= 0), or a draw from
// softmax(score / temperature) on Philox's draft stream at (seed, pos0 + p).  q gets that softmax (one-hot at the best
// for an argmax pick), conf the best entry's share (*id and *conf: the position's outputs).  Returns the picked
// candidate's index, -1 when the row has none.
__device__ int candidate_pick(const float* row, const float* score, int top, int p, const CandidateDraw& draw,
                              int32_t* id, float* conf) {
    int best = -1;
    int first_valid = -1;
    float best_s = -INFINITY;
    for (int k = 0; k < top; ++k) {
        const int32_t ck = __float_as_int(row[2 + 2 * k]);
        if (ck < 0) continue;
        if (first_valid < 0) first_valid = k;
        if (!isnan(score[k]) && (best < 0 || score[k] > best_s)) { best = k; best_s = score[k]; }
    }
    if (draw.q_ids)
        for (int k = 0; k < top; ++k) draw.q_ids[(size_t) p * top + k] = __float_as_int(row[2 + 2 * k]);
    if (first_valid < 0) {
        if (draw.q_p)
            for (int k = 0; k < top; ++k) draw.q_p[(size_t) p * top + k] = 0.0f;
        *id = 0;
        *conf = 0.0f;
        return -1;
    }
    if (best < 0) best = first_valid;
    const bool finite_best = isfinite(best_s);
    float z = 0.0f;
    if (finite_best) {
        for (int k = 0; k < top; ++k)
            if (score[k] > -INFINITY) z += expf(score[k] - best_s);
    } else {
        z = 1.0f;
    }
    int pick = best;
    if (draw.temperature > 0.0f && finite_best) {
        const float inv_t = 1.0f / draw.temperature;
        float zt = 0.0f;
        for (int k = 0; k < top; ++k) {
            if (score[k] > -INFINITY)
                zt += (score[k] == best_s) ? 1.0f : expf((score[k] - best_s) * inv_t);
        }
        const float u = philox_uniform(draw.seed, (uint64_t) (draw.pos0 + p), kPhiloxDraft) * zt;
        float cum = 0.0f;
        bool found = false;
        for (int k = 0; k < top; ++k) {
            const float e = score[k] > -INFINITY
                                ? ((score[k] == best_s) ? 1.0f : expf((score[k] - best_s) * inv_t))
                                : 0.0f;
            if (draw.q_p) draw.q_p[(size_t) p * top + k] = e / zt;
            cum += e;
            if (!found && e > 0.0f && u < cum) { pick = k; found = true; }
        }
    } else if (draw.q_p) {
        for (int k = 0; k < top; ++k) draw.q_p[(size_t) p * top + k] = k == best ? 1.0f : 0.0f;
    }
    *id = __float_as_int(row[2 + 2 * pick]);
    *conf = z > 0.0f ? 1.0f / z : 0.0f;
    return pick;
}

// One block of `rank` threads walks the positions: each warp scores its candidates after the pick before (a warp sum
// over the rank), then one thread picks.  Two barriers a position.
__global__ void candidate_path_kernel(const float* __restrict__ lp_rows, int stride, int top, const float* __restrict__ h,
                                      const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ, int rank,
                                      const int32_t* __restrict__ anchor, int n, int32_t* __restrict__ ids,
                                      float* __restrict__ conf, CandidateDraw draw,
                                      const float* __restrict__ u_scale, const float* __restrict__ c_scale,
                                      int64_t lp_slot, int64_t h_slot, int64_t anchor_slot, int64_t out_slot,
                                      SelectorRows sel, const CandidateDraw* __restrict__ draws = nullptr) {
    __shared__ float score[64];
    __shared__ int32_t prev_s;
    const int r = threadIdx.x, lane = r & 31, warp = r >> 5, warps = blockDim.x >> 5;
    if (draws != nullptr) draw = draws[blockIdx.x];
    lp_rows += (size_t) blockIdx.x * lp_slot;   // a launch of several slots: this block's
    h += (size_t) blockIdx.x * h_slot;
    anchor += (size_t) blockIdx.x * anchor_slot;
    ids += (size_t) blockIdx.x * out_slot;
    conf += (size_t) blockIdx.x * out_slot;
    if (r == 0) prev_s = *anchor;
    __syncthreads();
    for (int p = 0; p < n; ++p) {
        const float* row = lp_rows + (size_t) p * stride;
        const int32_t prev = prev_s;
        for (int k = warp; k < top; k += warps) {
            const int32_t cand = __float_as_int(row[2 + 2 * k]);
            const float v = cand >= 0 && prev >= 0 ? candidate_dot(h, pred, succ, rank, prev, cand, p, lane, sel) : 0.0f;
            if (lane == 0) score[k] = candidate_score(row, k, v, p, u_scale, c_scale);
        }
        __syncthreads();
        if (r == 0) {
            const int pick = candidate_pick(row, score, top, p, draw, ids + p, conf + p);
            prev_s = pick >= 0 ? __float_as_int(row[2 + 2 * pick]) : -1;
        }
        __syncthreads();
    }
}

// The walk's selector dots for every predecessor it could take, all at once: block (k', p) takes the predecessor
// row p - 1's candidate k' (the anchor at p = 0), warp k candidate k of row p; pairs[p][k'][k] (unset where either
// is missing).  The walk then only reads them.
__global__ void candidate_pairs_kernel(const float* __restrict__ lp_rows, int stride, int top, const float* __restrict__ h,
                                       const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ, int rank,
                                       const int32_t* __restrict__ anchor, float* __restrict__ pairs, SelectorRows sel) {
    pdl_wait();
    const int kp = blockIdx.x, p = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    if (p == 0 && kp > 0) return;
    const int32_t prev = p == 0 ? *anchor : __float_as_int(lp_rows[(size_t) (p - 1) * stride + 2 + 2 * kp]);
    if (prev < 0) return;
    const float* row = lp_rows + (size_t) p * stride;
    float* out = pairs + ((size_t) p * top + kp) * top;
    for (int k = warp; k < top; k += warps) {
        const int32_t cand = __float_as_int(row[2 + 2 * k]);
        if (cand < 0) continue;
        const float v = candidate_dot(h, pred, succ, rank, prev, cand, p, lane, sel);
        if (lane == 0) out[k] = v;
    }
}

// candidate_path_kernel's walk over the pair scores, in chunks of positions: (1) every position's pick for every state
// the walk can reach it in (after candidate k' of the position before, or with no predecessor), each by its own thread;
// (2) one thread follows the picks from the chunk's first state; (3) the walked states' picks again, with their outputs.
// A pick is candidate_pick of the same scores as the serial walk's, so the same bits.
constexpr int kWalkThreads = 512, kWalkStates = 4096;
__device__ __forceinline__ int walk_pick(const float* __restrict__ lp_rows, int stride, int top, const float* __restrict__ pairs,
                                         int p, int state, const CandidateDraw& draw, const float* __restrict__ u_scale,
                                         const float* __restrict__ c_scale, int32_t* id, float* conf) {
    const float* row = lp_rows + (size_t) p * stride;
    const bool has_prev = state < top;   // state top: no predecessor
    const float* pr = pairs + ((size_t) p * top + (has_prev ? state : 0)) * top;
    float score[64];
    for (int k = 0; k < top; ++k) {
        const int32_t cand = __float_as_int(row[2 + 2 * k]);
        score[k] = candidate_score(row, k, cand >= 0 && has_prev ? pr[k] : 0.0f, p, u_scale, c_scale);
    }
    return candidate_pick(row, score, top, p, draw, id, conf);
}

__global__ void __launch_bounds__(kWalkThreads) candidate_walk_kernel(const float* __restrict__ lp_rows, int stride, int top,
                                                                     const int32_t* __restrict__ anchor, int n,
                                                                     const float* __restrict__ pairs, int32_t* __restrict__ ids,
                                                                     float* __restrict__ conf, CandidateDraw draw,
                                                                     const float* __restrict__ u_scale,
                                                                     const float* __restrict__ c_scale) {
    pdl_wait();
    __shared__ int8_t picks[kWalkStates];   // [position in the chunk][state]: the pick, -1 none
    __shared__ uint8_t walked[kWalkStates / 2];
    __shared__ int state0;
    const int tid = threadIdx.x, states = top + 1, chunk = kWalkStates / 2 / states;
    CandidateDraw quiet = draw;
    quiet.q_ids = nullptr;
    quiet.q_p = nullptr;
    if (tid == 0) state0 = *anchor >= 0 ? 0 : top;
    for (int p0 = 0; p0 < n; p0 += chunk) {
        const int np = min(chunk, n - p0);
        for (int i = tid; i < np * states; i += kWalkThreads) {
            int32_t id;
            float c;
            picks[i] = (int8_t) walk_pick(lp_rows, stride, top, pairs, p0 + i / states, i % states, quiet, u_scale, c_scale, &id, &c);
        }
        __syncthreads();
        if (tid == 0) {
            int st = state0;
            for (int j = 0; j < np; ++j) {
                walked[j] = (uint8_t) st;
                const int pick = picks[j * states + st];
                st = pick >= 0 ? pick : top;
            }
            state0 = st;
        }
        __syncthreads();
        for (int j = tid; j < np; j += kWalkThreads)
            (void) walk_pick(lp_rows, stride, top, pairs, p0 + j, walked[j], draw, u_scale, c_scale, ids + p0 + j, conf + p0 + j);
        __syncthreads();
    }
}

}  // namespace
}  // namespace basalt::kernels
