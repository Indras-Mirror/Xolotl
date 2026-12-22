// src/kernels/cuda/sampler_tail.cuh - the sampled list of sampler.cu: the selection order, the list filters, the
// XTC and temperature stages and the tail that draws the token.
#pragma once

#include "sampler_common.cuh"

#include "basalt/kernels/sampler.hpp"
#include "philox.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace basalt::kernels {
namespace {

// ---- the sampled list, in selection order ----
//
// THE SELECTION ORDER.  The rounds rank a candidate (value, id) before (value', id') when value > value', or value ==
// value' and id < id' - each thread's ascending scan keeps the first maximum it meets (strict `>`), and the reductions
// resolve a tie to the lower id.  That is a strict total order (-0 and +0 compare equal and fall to the id), so round
// i picks the i-th logit of the order.  NaN and -inf are never picked (`s > bv` from -inf fails); a round that finds
// nothing yields the SENTINEL (-inf, n_vocab), stored as id 0.

constexpr int kSelMax = kSamplerNarrowMax;   // the widest list the top_k kernels keep; a longer one takes the wide path
constexpr unsigned kFullMask = 0xFFFFFFFFu;

// the list length: top_k as given, 0 (off) the whole vocabulary, never more than the vocabulary
__host__ __device__ __forceinline__ int sampled_k(int top_k, int n_vocab) {
    return (top_k > 0 && top_k < n_vocab) ? top_k : n_vocab;
}

// (bv, bi) <- the first of (bv, bi) and (ov, oi) in the selection order
__device__ __forceinline__ void take_first(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

// The first of the warp's 32 candidates, left in EVERY lane.  An XOR butterfly is exact here: "the first of two" is
// associative and commutative in a strict total order (two lanes never hold different candidates that compare
// equal - an id is in one lane at most, and two sentinels are the same pair), so every lane ends with the same pair.
__device__ __forceinline__ void warp_first(float& bv, int& bi) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(kFullMask, bv, off);
        const int oi = __shfl_xor_sync(kFullMask, bi, off);
        take_first(bv, bi, ov, oi);
    }
}

/// Row t's token under a drawn draft (one thread, after the row's final distribution: prob(i) for ids[0 .. n), n > 0):
/// the draft kept with probability min(1, p(d) / q(d)) on the keep stream, else the residual max(p - q, 0) drawn with the
/// row's own uniform.  `pick`, the plain draw, stands when the residual has no mass left (only by rounding: an empty
/// residual means p <= q everywhere, which keeps the draft).
template <class Prob>
__device__ int drawn_pick(const int* ids, Prob prob, int n, const SamplerParams& p, int t, int pick) {
    const int d = p.drafts[t];
    const int* qi = p.q_ids + (size_t) t * p.q_n;
    const float* qp = p.q_p + (size_t) t * p.q_n;
    const auto q_of = [&](int v) {
        for (int j = 0; j < p.q_n; ++j)
            if (qi[j] == v) return (double) qp[j];
        return 0.0;
    };
    double pd = 0.0;
    for (int i = 0; i < n; ++i)
        if (ids[i] == d) { pd = prob(i); break; }
    const double qd = q_of(d);
    const float keep = philox_uniform(p.seed, row_counter(p, t), kPhiloxKeep);
    if (qd > 0.0 && (pd >= qd || (double) keep * qd < pd)) return d;
    double mass = 0.0;
    for (int i = 0; i < n; ++i) mass += fmax(prob(i) - q_of(ids[i]), 0.0);
    if (!(mass > 0.0)) return pick;
    const double thr = (double) philox_uniform(p.seed, row_counter(p, t)) * mass;
    double cum = 0.0;
    int last = -1;
    for (int i = 0; i < n; ++i) {
        const double r = fmax(prob(i) - q_of(ids[i]), 0.0);
        if (r <= 0.0) continue;
        cum += r;
        last = i;
        if (thr < cum) return ids[i];
    }
    return last >= 0 ? ids[last] : pick;
}

// The horde/koboldcpp list filters, after top_k and before top_p (koboldcpp's default order: top_k, top_a,
// tfs, typical, top_p).  `x` holds the list's logits in selection order (sorted descending) and the filters
// only NARROW n_keep.  Each softmaxes the surviving list into `scr` (k doubles, the caller's top_p terms are
// free until top_p runs).  One warp: lane 0 runs every ordered sum exactly like the tail's top_p, so both
// tails and all narrow variants agree bitwise.  The semantics are koboldcpp's (gpttype_adapter.cpp):
// top_a keeps p >= top_a * p_max^2 (sample_top_a); tfs cuts where the normalized second-derivative mass
// exceeds z - koboldcpp compares against z, llama.cpp against 1 - z (sample_tail_free); typical re-orders by
// |shifted score| and keeps the smallest set holding typical_p of the original mass (sampler_typical): that set
// is not a prefix of the list, so its tokens are moved to the front of x / ids, in their list order.
// xtc is not here: koboldcpp runs it after the temperature step, on that step's probabilities.
__device__ __forceinline__ int tail_list_filters(float* x, int* ids, int k, int n_keep, const SamplerParams& p,
                                                 double* scr) {
    const int lane = (int) (threadIdx.x & 31);
    auto softmax_into = [&](int n) {
        float mx = x[0];
        for (int i = 1; i < n; ++i) mx = fmaxf(mx, x[i]);
        for (int i = lane; i < n; i += 32) scr[i] = exp((double) (x[i] - mx));
        __syncwarp();
        double sum = 0.0;
        if (lane == 0) for (int i = 0; i < n; ++i) sum += scr[i];
        sum = __shfl_sync(kFullMask, sum, 0);
        __syncwarp();
        for (int i = lane; i < n; i += 32) scr[i] = scr[i] / sum;
        __syncwarp();
    };
    if (p.top_a > 0.0f && n_keep > 1) {
        softmax_into(n_keep);
        if (lane == 0) {
            const float thresh = p.top_a * (float) scr[0] * (float) scr[0];
            for (int i = p.min_keep; i < n_keep; ++i)
                if ((float) scr[i] < thresh) { n_keep = i; break; }
        }
        n_keep = __shfl_sync(kFullMask, n_keep, 0);
    }
    if (p.tfs_z > 0.0f && p.tfs_z < 1.0f && n_keep > 2) {
        softmax_into(n_keep);
        if (lane == 0) {
            double dsum = 0.0;
            for (int i = 0; i + 2 < n_keep; ++i)
                dsum += fabs((scr[i] - scr[i + 1]) - (scr[i + 1] - scr[i + 2]));
            if (dsum > 1e-6) {
                double cum = 0.0;
                for (int i = 0; i + 2 < n_keep; ++i) {
                    cum += fabs((scr[i] - scr[i + 1]) - (scr[i + 1] - scr[i + 2])) / dsum;
                    if (cum > (double) p.tfs_z && i >= p.min_keep) { n_keep = i; break; }
                }
            }
        }
        n_keep = __shfl_sync(kFullMask, n_keep, 0);
    }
    if (p.typical_p > 0.0f && p.typical_p < 1.0f && n_keep > 1) {
        softmax_into(n_keep);
        if (lane == 0) {
            double entropy = 0.0;
            for (int i = 0; i < n_keep; ++i) entropy += -(double) scr[i] * ::log((double) scr[i]);
            float score[64];
            int idx[64];
            for (int i = 0; i < n_keep; ++i) {
                score[i] = fabsf(-logf((float) scr[i]) - (float) entropy);
                idx[i] = i;
            }
            for (int i = 1; i < n_keep; ++i) {              // insertion sort by score, ascending
                const float s = score[i];
                const int d = idx[i];
                int j = i - 1;
                while (j >= 0 && score[j] > s) { score[j + 1] = score[j]; idx[j + 1] = idx[j]; --j; }
                score[j + 1] = s;
                idx[j + 1] = d;
            }
            float cum = 0.0f;
            int last = n_keep;
            for (int i = 0; i < n_keep; ++i) {
                cum += (float) scr[idx[i]];
                if (cum > p.typical_p && (p.min_keep == 0 || i >= p.min_keep - 1)) { last = i + 1; break; }
            }
            bool kept[64] = {};
            for (int i = 0; i < last; ++i) kept[idx[i]] = true;
            int j = 0;                                     // the kept tokens, in their list order, to the front
            for (int i = 0; i < n_keep; ++i)
                if (kept[i]) { x[j] = x[i]; ids[j] = ids[i]; ++j; }
            n_keep = j;
        }
        n_keep = __shfl_sync(kFullMask, n_keep, 0);
    }
    return n_keep;
}

// XTC (llama_sample_xtc_apply): with chance xtc_prob, drop the top tokens at or above xtc_thresh and keep the
// tail below it (an anti-repetition cut; the survivors stay in the list's order).  koboldcpp/llama.cpp draw
// this from the sampler's own stream - here it is a Philox stream tagged apart from the pick's, so toggling
// xtc does not shift the pick draws.  Returns the new n_keep, the survivors moved to the front of x / ids.
__device__ __forceinline__ int tail_xtc(float* x, int* ids, int n_keep, const SamplerParams& p, int t, double* scr) {
    const int lane = (int) (threadIdx.x & 31);
    if (p.xtc_prob <= 0.0f || p.xtc_thresh > 0.5f || n_keep < 2) return n_keep;
    const float u = philox_uniform(p.seed, row_counter(p, t), kPhiloxXtc);
    if (u > p.xtc_prob) return n_keep;
    float mx = x[0];
    for (int i = 1; i < n_keep; ++i) mx = fmaxf(mx, x[i]);
    for (int i = lane; i < n_keep; i += 32) scr[i] = exp((double) (x[i] - mx));
    __syncwarp();
    double sum = 0.0;
    if (lane == 0) for (int i = 0; i < n_keep; ++i) sum += scr[i];
    sum = __shfl_sync(kFullMask, sum, 0);
    __syncwarp();
    for (int i = lane; i < n_keep; i += 32) scr[i] = scr[i] / sum;
    __syncwarp();
    if (lane == 0) {
        int pos_last = 0;
        for (int i = 0; i < n_keep; ++i)
            if ((float) scr[i] >= p.xtc_thresh) pos_last = i; else break;
        if (n_keep - pos_last >= p.min_keep && pos_last > 0) {
            for (int i = 0; i < n_keep - pos_last; ++i) { x[i] = x[i + pos_last]; ids[i] = ids[i + pos_last]; }
            n_keep -= pos_last;
        }
    }
    n_keep = __shfl_sync(kFullMask, n_keep, 0);
    __syncwarp();
    return n_keep;
}

// The temperature stage: the survivors' logits divided by the temperature in place - the same float multiply
// the pick's inv_t applied, so with dynatemp and smoothing off the pick sees the old arithmetic bitwise - then
// koboldcpp's dynamic temperature replacing that scale when its range is set (temp' = low + (high - low) *
// (the survivors' normalized softmax entropy)^exp, sample_entropy), then the smoothing transform
// (sample_temperature's tail: l' = -(k*sf*(l-h)^2) + (s*sf*(l-h)^3) + h, h the divided maximum,
// k = (3 - curve)/2, s = (curve - 1)/2).  The pick softmaxes the transformed logits.
__device__ __forceinline__ void tail_temp_stage(float* x, int n_keep, const SamplerParams& p, double* scr) {
    const int lane = (int) (threadIdx.x & 31);
    if (n_keep <= 1) return;
    float scale = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    if (p.dyna_low != p.dyna_high) {
        float mx = x[0];
        for (int i = 1; i < n_keep; ++i) mx = fmaxf(mx, x[i]);
        for (int i = lane; i < n_keep; i += 32) scr[i] = exp((double) (x[i] - mx));
        __syncwarp();
        double sum = 0.0;
        if (lane == 0) for (int i = 0; i < n_keep; ++i) sum += scr[i];
        sum = __shfl_sync(kFullMask, sum, 0);
        __syncwarp();
        double entropy = 0.0;
        if (lane == 0)
            for (int i = 0; i < n_keep; ++i) {
                const double q = scr[i] / sum;
                entropy -= q * ::log(q);
            }
        entropy = __shfl_sync(kFullMask, entropy, 0);
        const float normalized = (float) entropy / logf((float) n_keep);   // max_entropy = -log(1/n_keep)
        const float dyn = p.dyna_low + (p.dyna_high - p.dyna_low) * powf(normalized, p.dyna_exp);
        scale = 1.0f / fmaxf(dyn, 1e-6f);
    }
    if (scale != 1.0f)
        for (int i = 0; i < n_keep; ++i) x[i] *= scale;
    if (p.smooth_factor > 0.0f) {
        const float h = x[0];
        const float kq = (3.0f - p.smooth_curve) * 0.5f, sq = (p.smooth_curve - 1.0f) * 0.5f;
        for (int i = 0; i < n_keep; ++i) {
            const float d = x[i] - h;
            x[i] = -(kq * p.smooth_factor * d * d) + (sq * p.smooth_factor * d * d * d) + h;
        }
    }
}


/// /// **THE TAIL ON ONE WARP.**  `sel_ids` / `sel_logit` (shared, `k` entries) are the top_k list in selection order;
/// /// the 32 lanes of one warp call this and lane 0 writes `out[t]`.  The tail's doubles run on one warp (FP64 issues
/// /// at a small fraction of FP32): the lanes share the `exp`s (one per entry, into `ex`) and then the quotients, and
/// /// lane 0 alone runs the two ORDERED sums and the two cumulative scans: the same `exp` of the same argument, the
/// /// sums in the same order, `cum += e / sum` with the same correctly rounded quotient.  (`n_keep == 0`, reachable
/// /// only with min_p > 1, which the callers clamp, reads `sel_ids[0]`.)
/// /// `qprob` (optional): for t < nq, qprob[t] <- the final probability of token query[t] (0 outside the kept list),
/// /// written after the pick, which it does not touch.
template <bool kProb = false>
__device__ void sampled_tail_warp(int* sel_ids, float* sel_logit, int k, const SamplerParams& p, int t,
                                  int* __restrict__ out, double* ex, float* prob_out = nullptr,
                                  const int* query = nullptr, int nq = 0, float* qprob = nullptr) {
    const int lane = (int) (threadIdx.x & 31);
    int n_keep = tail_list_filters(sel_logit, sel_ids, k, k, p, ex);
    if (p.top_p < 1.0f) {
        float mx = sel_logit[0];
        for (int i = 1; i < n_keep; ++i) mx = fmaxf(mx, sel_logit[i]);
        for (int i = lane; i < n_keep; ++i) ex[i] = exp((double) sel_logit[i] - (double) mx);
        __syncwarp();
        double sum = 0.0;
        if (lane == 0)
            for (int i = 0; i < n_keep; ++i) sum += ex[i];
        sum = __shfl_sync(kFullMask, sum, 0);
        __syncwarp();
        for (int i = lane; i < n_keep; i += 32) ex[i] = ex[i] / sum;
        __syncwarp();
        int cut = k;
        if (lane == 0) {
            double cum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if (cum >= (double) p.top_p) { cut = i + 1; break; }
            }
        }
        cut = __shfl_sync(kFullMask, cut, 0);
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut < n_keep ? cut : n_keep;
        __syncwarp();                            // `ex` is written again below
    }
   // min_p on top_p's survivors (every lane, the same float arithmetic)
    if (p.min_p > 0.0f) {
        const float thresh = sel_logit[0] + logf(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel_logit[i] < thresh) { n_keep = i; break; }
    }
    tail_temp_stage(sel_logit, n_keep, p, ex);          // koboldcpp's xtc reads the temperatures' probabilities
    n_keep = tail_xtc(sel_logit, sel_ids, n_keep, p, t, ex);
    if (p.top_ids != nullptr)
        for (int i = lane; i < p.n_top; i += 32) p.top_ids[(size_t) t * p.n_top + i] = i < n_keep ? sel_ids[i] : -1;
    // one Philox draw over the transformed survivors
    float smx = sel_logit[0];
    for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, sel_logit[i]);
    for (int i = lane; i < n_keep; i += 32) ex[i] = exp((double) sel_logit[i] - (double) smx);
    __syncwarp();
    double sum = 0.0;
    if (lane == 0)
        for (int i = 0; i < n_keep; ++i) sum += ex[i];
    sum = __shfl_sync(kFullMask, sum, 0);
    __syncwarp();
    for (int i = lane; i < n_keep; i += 32) ex[i] = ex[i] / sum;
    __syncwarp();
    if (lane == 0) {
        const float u = philox_uniform(p.seed, row_counter(p, t));
        double cum = 0.0;
        int pi = n_keep > 0 ? n_keep - 1 : 0;
        int pick = sel_ids[pi];
        for (int i = 0; i < n_keep; ++i) {
            cum += ex[i];
            if ((double) u < cum) { pick = sel_ids[i]; pi = i; break; }
        }
        if (t < p.n_drawn && n_keep > 0) {
            pick = drawn_pick(sel_ids, [&](int i) { return ex[i]; }, n_keep, p, t, pick);
            for (int i = 0; i < n_keep; ++i)
                if (sel_ids[i] == pick) { pi = i; break; }
        }
        out[t] = pick;
        if constexpr (kProb) *prob_out = n_keep > 0 ? (float) ex[pi] : 1.0f;
        if (qprob != nullptr && t < nq) {
            const int q = query[t];
            float pq = 0.0f;
            for (int i = 0; i < n_keep; ++i)
                if (sel_ids[i] == q) { pq = (float) ex[i]; break; }
            if (n_keep == 0 && sel_ids[0] == q) pq = 1.0f;
            qprob[t] = pq;
        }
    }
}

}  // namespace
}  // namespace basalt::kernels
