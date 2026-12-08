// xolotl (8 Dec): continuous top-k boundary post-pass, see include/strata/kernels/soft_route.hpp
#include "strata/kernels/soft_route.hpp"
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdlib>
namespace strata::kernels {
namespace {
__global__ void soft_route_kernel(const float* __restrict__ logits, const int32_t* __restrict__ ids,
                                  float* __restrict__ w, int64_t T, int n_expert, int k, float inv_eps) {
    const int64_t t = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float* lg = logits + t * (int64_t) n_expert;
    const int32_t* id = ids + t * (int64_t) k;
    float* wt = w + t * (int64_t) k;
    // the boundary: lowest logit among the k chosen (lanes < k each hold one slot)
    float mine = FLT_MAX; int slot = lane;
    if (lane < k) { const int e = id[lane]; mine = (e >= 0 && e < n_expert) ? lg[e] : FLT_MAX; }
    float lo = mine; int lo_slot = slot;
    for (int m = 16; m; m >>= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, lo, m); const int os = __shfl_xor_sync(0xffffffffu, lo_slot, m);
        if (o < lo || (o == lo && os < lo_slot)) { lo = o; lo_slot = os; }
    }
    // the best expert NOT chosen
    float hi = -FLT_MAX;
    for (int e = lane; e < n_expert; e += 32) {
        bool chosen = false;
        for (int j = 0; j < k; ++j) chosen |= (id[j] == e);
        if (!chosen) hi = fmaxf(hi, lg[e]);
    }
    for (int m = 16; m; m >>= 1) hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, m));
    float x = (lo - hi) * inv_eps; x = fminf(fmaxf(x, 0.0f), 1.0f);
    const float taper = x * x * (3.0f - 2.0f * x);                // smoothstep: 0 at a tie, 1 at gap >= eps
    float wv = lane < k ? wt[lane] : 0.0f, sum = wv;
    for (int m = 16; m; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
    const float wb = __shfl_sync(0xffffffffu, wv, lo_slot);
    const float nsum = sum - wb * (1.0f - taper);
    if (lane < k && nsum > 0.0f) {
        const float nw = lane == lo_slot ? wv * taper : wv;
        wt[lane] = nw * (sum / nsum);                             // the original sum (renormalised softmax: 1)
    }
}
}  // namespace
float soft_route_eps() {
    static const float eps = [] { const char* e = std::getenv("XOLOTL_SOFT_ROUTE_EPS"); return e ? (float) std::atof(e) : 0.0f; }();
    return eps;
}
void soft_route_boundary(const float* logits, const int32_t* ids, float* weights, int64_t T, int n_expert, int k,
                         float eps, void* stream) {
    if (eps <= 0.0f || T <= 0 || k <= 0 || k > 32) return;
    soft_route_kernel<<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T, n_expert, k, 1.0f / eps);
}
}  // namespace strata::kernels
