// src/kernels/cuda/sampler_common.cuh - what the parts of sampler.cu share: the row's counter, the penalty count and
// the token mask applied to a logit.
#pragma once

#include "xolotl/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace xolotl::kernels {
namespace {

__device__ __forceinline__ uint64_t row_counter(const SamplerParams& p, int t) {
    if (p.row_counters) return p.row_counters[t];
    return p.counter + (uint64_t) (p.row_offsets ? p.row_offsets[t] : t);
}

__device__ __forceinline__ uint64_t row_seed(const SamplerParams& p, int t) {
    return p.row_seeds ? p.row_seeds[t] : p.seed;
}

// `count_in_history` and the penalty application, transcribed from `llama_sampler_penalties_apply`.
// The repeat penalty MULTIPLIES for non-positive logits and DIVIDES for positive ones - dividing
// unconditionally is the natural reading of the source paper and it INVERTS the penalty on half the
// vocabulary.  The presence penalty is `float(count > 0)`, a boolean, not the count.
__device__ __forceinline__ int history_count(const int* __restrict__ h, int n, int v) {
    int c = 0;
    for (int i = 0; i < n; ++i) if (h[i] == v) ++c;
    return c;
}

__device__ __forceinline__ float apply_penalties(float logit, int count, const SamplerParams& p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else               logit /= p.penalty_repeat;
    logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

__device__ __forceinline__ bool token_allowed(const SamplerParams& p, int v) {
    return !p.allow_mask || ((p.allow_mask[v >> 5] >> (v & 31)) & 1u) != 0u;
}

__device__ __forceinline__ float masked_logit(const float* l, int v, const SamplerParams& p) {
    if (!token_allowed(p, v)) return __int_as_float(0xff800000);
    return p.logit_bias ? l[v] + p.logit_bias[v] : l[v];
}

}  // namespace
}  // namespace xolotl::kernels
