// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "xolotl/models/qwen4exp/kernels/native_router.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "resident_plan.cuh"
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace xolotl::kernels {
namespace {
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
// a float's bits as an unsigned key in the floats' order
__device__ __forceinline__ uint32_t ordered_bits(float v) {
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) != 0 ? ~b : (b | 0x80000000u);
}
// the float of ordered_bits' key
__device__ __forceinline__ float ordered_float(uint32_t k) { return __uint_as_float((k & 0x80000000u) != 0 ? k ^ 0x80000000u : ~k); }
// REG = experts / 32 (16: 512 experts, 8: 256), KT = experts picked
// one token's selection by one warp (`lane` its lane)
template <int REG, int KT, bool NORM>
__device__ __forceinline__ int route_row(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                         float* __restrict__ weights, int lane) {
    float values[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) maximum = max(maximum, values[i]);
    // the warp's largest logit as one integer reduction over the ordered bits (a lane's maximum is never a NaN; +0 and -0
    // subtract alike below)
    maximum = ordered_float(__reduce_max_sync(0xffffffffu, ordered_bits(maximum)));
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
    // the lane's experts sorted once, largest probability first and the lower expert first on a tie: a key holds the
    // value's ordered bits over the expert's complement, so the picks below only pop the winning lane's head
    unsigned long long key[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
        key[i] = (unsigned long long) ordered_bits(values[i]) << 32 | (uint32_t) ~(lane + i * 32);
    }
#pragma unroll
    for (int k = 2; k <= REG; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
            for (int i = 0; i < REG; ++i) {
                const int l = i ^ j;
                if (l > i) {
                    const unsigned long long a = key[i], b = key[l];
                    const bool swap = (i & k) == 0 ? a < b : a > b;
                    key[i] = swap ? b : a;
                    key[l] = swap ? a : b;
                }
            }
        }
    }
    float selected = 0.0f, selected_sum = 0.0f;
    int mine = 0;   // lane < KT: the expert of rank `lane`
    for (int rank = 0; rank < KT; ++rank) {
        // the warp's largest value, the lowest expert on a tie: two integer reductions on the heads' ordered bits (a value
        // here is a softmax probability or -FLT_MAX, never a NaN or a denormal, so the bits order as the floats)
        const uint32_t head = (uint32_t) (key[0] >> 32);
        const uint32_t top = __reduce_max_sync(0xffffffffu, head);
        const int expert = (int) __reduce_min_sync(0xffffffffu, head == top ? ~(uint32_t) key[0] : 0xffffffffu);
        const float best = ordered_float(top);
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i + 1 < REG; ++i) key[i] = key[i + 1];
            key[REG - 1] = 0ull;   // below every value: a drained lane never wins
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) { selected = best; mine = expert; }
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < KT) weights[lane] = NORM ? selected * inverse_selected_sum : selected;   // !NORM: the softmax probabilities as they are
    return mine;
}
template <int REG, int KT, bool NORM>
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    pdl_wait();
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    if (threadIdx.y != 0) return;
    route_row<REG, KT, NORM>(logits + (size_t) blockIdx.x * (REG * 32), ids + (size_t) blockIdx.x * KT,
                             weights + (size_t) blockIdx.x * KT, threadIdx.x);
}
// The window's rows routed by the warps of one block (warp w takes rows w, w + 32, ...), then the block plans them
// (resident_plan's kernel, the same plan): one launch where there were two
template <int REG, int KT, bool NORM>
__launch_bounds__(kResidentPlanMax, 1)
__global__ void route_plan(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                           int n_tok, ResidentPlanArgs p) {
    pdl_wait();
    for (int t = (int) threadIdx.y; t < n_tok; t += (int) blockDim.y)
        route_row<REG, KT, NORM>(logits + (size_t) t * (REG * 32), ids + (size_t) t * KT, weights + (size_t) t * KT,
                                 threadIdx.x);
    __syncthreads();   // the ids the block wrote, read back by other threads of the block
    resident_plan_block((int) (threadIdx.y * blockDim.x + threadIdx.x), ids, n_tok * KT, KT, p.res, p.n_expert,
                        p.cache_base, p.slot_off, p.blob, p.plan, p.capx, nullptr, 0, p.plan_err, p.tally);
}
// One token: route_plan's output for n_tok == 1 from one warp. The picks are distinct experts, so every expert has one entry
// and one group: entry j is group j (pointer of its slot, start j), dst j, token 0; the same bits as resident_plan_block's
// plan, with no block barrier and no shared memory
template <int REG, int KT, bool NORM>
__launch_bounds__(32, 1)
__global__ void route_plan1(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                            ResidentPlanArgs p) {
    pdl_wait();
    // the dependent launch is released here, not at this kernel's exit: the expert gate/up's blocks are resident and wait
    // for this plan in their own pdl_wait (which also waits for this grid's memory), instead of launching a few us late
    pdl_launch_dependents();
    const int lane = (int) threadIdx.x;
    const int expert = route_row<REG, KT, NORM>(logits, ids, weights, lane);
    const int32_t slot = lane < KT && expert >= 0 && expert < p.n_expert ? p.res[expert] : -1;
    if (p.tally != nullptr && slot >= 0) atomicAdd(&p.tally[expert], 1u);   // the expert map's routed counts
    if (__ballot_sync(0xffffffffu, lane < KT && slot < 0) != 0u) {   // an expert not in VRAM: the empty plan, and the host is told
        if (lane == 0) {
            p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
            if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    const long long capx = p.capx;
    int32_t* counts = p.plan;
    int32_t* start = p.plan + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
    int32_t* start2 = p.plan + ptr_off + 4 * capx;
    if (lane < KT) {
        ptr[lane] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
        start[lane] = lane;
        dst[lane] = lane;
        tok[lane] = 0;
    }
    if (lane == 0) {
        start[KT] = KT;
        start2[0] = KT;
        counts[0] = KT;
        counts[1] = KT;
        counts[2] = 0;
    }
}
// A few tokens (every entry in one warp's lanes): route_plan's output with a warp a token routing, then warp 0 planning.
// Fewer entries than a group holds, so each expert has one group; groups follow their experts' first entries and an
// expert's entries keep their order: the same plan as resident_plan_block's, with one block barrier
template <int REG, int KT, bool NORM>
__launch_bounds__(128, 1)
__global__ void route_plan_few(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                               int n_tok, ResidentPlanArgs p) {
    pdl_wait();
    pdl_launch_dependents();   // as route_plan1: the experts' blocks wait for this grid in their own pdl_wait
    const int lane = (int) threadIdx.x, w = (int) threadIdx.y;
    route_row<REG, KT, NORM>(logits + (size_t) w * (REG * 32), ids + (size_t) w * KT, weights + (size_t) w * KT, lane);
    __syncthreads();   // the ids the warps wrote, read back by warp 0
    if (w != 0) return;
    const int n = n_tok * KT;
    const int x = lane < n ? ids[lane] : -1;
    const int32_t slot = lane < n && x >= 0 && x < p.n_expert ? p.res[x] : -1;
    if (p.tally != nullptr && slot >= 0) atomicAdd(&p.tally[x], 1u);   // the expert map's routed counts
    if (__ballot_sync(0xffffffffu, lane < n && slot < 0) != 0u) {   // an expert not in VRAM: the empty plan, and the host is told
        if (lane == 0) {
            p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
            if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    unsigned same = __ballot_sync(0xffffffffu, lane < n);   // the lanes of x (resident_plan_block's ballots)
#pragma unroll
    for (int bit = 0; bit < 10; ++bit) {
        const unsigned set = __ballot_sync(0xffffffffu, (x >> bit) & 1);
        same &= (x >> bit) & 1 ? set : ~set;
    }
    const int first = lane < n ? __ffs(same) - 1 : 32;
    const bool is_first = lane < n && first == lane;
    const unsigned firsts = __ballot_sync(0xffffffffu, is_first);
    int ent = 0;   // the entries of the experts whose first entry comes earlier
    for (int i = 0; i < 32; ++i) {
        const int fi = __shfl_sync(0xffffffffu, first, i);
        ent += i < n && fi < first ? 1 : 0;
    }
    const long long capx = p.capx;
    int32_t* counts = p.plan;
    int32_t* start = p.plan + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
    int32_t* start2 = p.plan + ptr_off + 4 * capx;
    if (is_first) {
        const int grp = __popc(firsts & ((1u << lane) - 1u));
        ptr[grp] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
        start[grp] = ent;
    }
    if (lane < n) {
        const int at = ent + __popc(same & ((1u << lane) - 1u));
        dst[at] = lane;
        tok[at] = lane / KT;
    }
    if (lane == 0) {
        const int groups = __popc(firsts);
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
    }
}
// The residency-biased router: the weights are `route`'s, the selection ranks the resident experts' probabilities times
// `boost`. One warp a token.  `logits` (the router kernel's output) is not __restrict__: nvcc may hoist a restrict
// const pointer's loads (ld.global.nc) above pdl_wait.
__launch_bounds__(32, 1)
__global__ void route_prior(const float* logits, ResidentTabs held, float boost, int32_t* __restrict__ ids,
                            float* __restrict__ weights, unsigned long long* counts) {
    pdl_wait();
    logits += (size_t) blockIdx.x * 512; ids += (size_t) blockIdx.x * 10; weights += (size_t) blockIdx.x * 10;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
    float score[16];
    uint32_t resident = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
        const bool in = held.held(lane + i * 32);
        resident |= (uint32_t) in << i;
        score[i] = in ? values[i] * boost : values[i];
    }
    // the tenth largest probability of the unbiased router, to count the picks the bias changed
    float tenth = 0.0f;
    if (counts != nullptr) {
        float u[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) u[i] = values[i];
        for (int rank = 0; rank < 10; ++rank) {
            float best = u[0];
#pragma unroll
            for (int i = 1; i < 16; ++i) best = max(best, u[i]);
            best = warp_max(best);
            tenth = best;
            int hit = 16;
#pragma unroll
            for (int i = 15; i >= 0; --i) if (u[i] == best) hit = i;
            const unsigned lanes = __ballot_sync(0xffffffffu, hit < 16);
            if (lane == __ffs(lanes) - 1) {
#pragma unroll
                for (int i = 0; i < 16; ++i) if (i == hit) u[i] = -INFINITY;
            }
        }
    }
    float selected = 0.0f, selected_sum = 0.0f;
    int selected_res = 0;
    for (int rank = 0; rank < 10; ++rank) {
        float best = score[0], prob = values[0];
        int expert = lane, in = (int) (resident & 1u);
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (score[i] > best) { best = score[i]; prob = values[i]; expert = lane + i * 32; in = (int) (resident >> i & 1u); }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const float other_prob = __shfl_xor_sync(0xffffffffu, prob, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            const int other_in = __shfl_xor_sync(0xffffffffu, in, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; prob = other_prob; expert = other_id; in = other_in; }
        }
        if ((expert & 31) == lane) {
            score[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += prob;
        }
        if (rank == lane) { selected = prob; selected_res = in; }
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
    if (counts != nullptr) {
        const unsigned changed = __ballot_sync(0xffffffffu, lane < 10 && selected < tenth);
        const unsigned outside = __ballot_sync(0xffffffffu, lane < 10 && selected_res == 0);
        if (lane == 0) {
            atomicAdd(&counts[3], 10ull);
            atomicAdd(&counts[4], (unsigned long long) __popc(changed));
            atomicAdd(&counts[5], (unsigned long long) __popc(outside));
        }
    }
}
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
// the kernel for (experts, picks, normalised); null when it is not built
using RouteFn = void (*)(const float*, int32_t*, float*);
RouteFn route_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route<16, 10, true> : route<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route<8, 8, true> : route<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route<16, 8, true> : route<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route<8, 10, true> : route<8, 10, false>;
    return nullptr;
}
using RoutePlanFn = void (*)(const float*, int32_t*, float*, int, ResidentPlanArgs);
RoutePlanFn route_plan_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route_plan<16, 10, true> : route_plan<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route_plan<8, 8, true> : route_plan<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route_plan<16, 8, true> : route_plan<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route_plan<8, 10, true> : route_plan<8, 10, false>;
    return nullptr;
}
RoutePlanFn route_plan_few_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route_plan_few<16, 10, true> : route_plan_few<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route_plan_few<8, 8, true> : route_plan_few<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route_plan_few<16, 8, true> : route_plan_few<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route_plan_few<8, 10, true> : route_plan_few<8, 10, false>;
    return nullptr;
}
using RoutePlan1Fn = void (*)(const float*, int32_t*, float*, ResidentPlanArgs);
RoutePlan1Fn route_plan1_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route_plan1<16, 10, true> : route_plan1<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route_plan1<8, 8, true> : route_plan1<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route_plan1<16, 8, true> : route_plan1<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route_plan1<8, 10, true> : route_plan1<8, 10, false>;
    return nullptr;
}
}
bool native_router_supported(int64_t n_expert, int64_t k) { return route_fn((int) n_expert, (int) k, true) != nullptr; }
void native_router(const float* logits, int32_t* ids, float* weights, int n_expert, int k, void* stream) {
    const size_t lb = (size_t) n_expert * 4, kb = (size_t) k * 4;
    const RouteFn fn = route_fn(n_expert, k, true);
    if (fn == nullptr) throw std::invalid_argument("native router: not built for these experts and picks");
    if (!stream || !valid(logits, lb) || !valid(ids, kb) || !valid(weights, kb)
        || overlap(logits, lb, ids, kb) || overlap(logits, lb, weights, kb)
        || overlap(ids, kb, weights, kb))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    fn<<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_multi(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, void* stream, bool norm) {
    const RouteFn fn = route_fn(n_expert, k, norm);
    if (fn == nullptr) throw std::invalid_argument("native router (multi): not built for these experts and picks");
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,experts]/[n,k] buffers");
    launch_pdl(fn, dim3((unsigned) n_tok), dim3(32, 8), 0, static_cast<cudaStream_t>(stream), logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_plan(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, bool norm,
                        const ResidentPlanArgs& plan, void* stream) {
    const RoutePlanFn fn = route_plan_fn(n_expert, k, norm);
    if (fn == nullptr) throw std::invalid_argument("native router (plan): not built for these experts and picks");
    if (!stream || n_tok < 1 || n_tok * k > kResidentPlanMax || !valid(logits, (size_t) n_tok * n_expert * 4) ||
        !valid(ids, (size_t) n_tok * k * 4) || !valid(weights, (size_t) n_tok * k * 4) || plan.plan == nullptr ||
        plan.res == nullptr)
        throw std::invalid_argument("native router (plan) requires a stream, aligned buffers, a plan and at most 1024 entries");
    if (n_tok == 1) {   // one warp, no block barrier: the same plan
        launch_pdl(route_plan1_fn(n_expert, k, norm), dim3(1), dim3(32), 0, static_cast<cudaStream_t>(stream), logits, ids,
                   weights, plan);
    } else if (n_tok * k <= 32) {   // every entry in one warp: one block barrier, the same plan
        launch_pdl(route_plan_few_fn(n_expert, k, norm), dim3(1), dim3(32, (unsigned) n_tok), 0,
                   static_cast<cudaStream_t>(stream), logits, ids, weights, n_tok, plan);
    } else {
        launch_pdl(fn, dim3(1), dim3(32, kResidentPlanMax / 32), 0, static_cast<cudaStream_t>(stream), logits, ids, weights,
                   n_tok, plan);
    }
    static_assert(kRoutePlanMax == kResidentPlanMax, "the router's plan is resident_plan's block");
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void route_prior_top10(const float* logits, const ResidentTabs& held, float lambda, int32_t* ids, float* weights, int n_tok,
                       unsigned long long* counts, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 512 * 4) || !valid(ids, (size_t) n_tok * 10 * 4) ||
        !valid(weights, (size_t) n_tok * 10 * 4))
        throw std::invalid_argument("route prior requires a stream and aligned [n,512]/[n,10] buffers");
    launch_pdl(route_prior, dim3((unsigned) n_tok), dim3(32), 0, static_cast<cudaStream_t>(stream), logits, held,
               std::exp(lambda), ids, weights, counts);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
