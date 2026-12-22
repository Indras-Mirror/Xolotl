// src/kernels/cuda/sampler_sort.cuh - the sorted split of sampler.cu: the bitonic networks, the tail that runs beside
// the merge, the sort kernel, the capture check and the split scratch it needs.
#pragma once

#include "sampler_split.cuh"

#include "basalt/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace basalt::kernels {
namespace {

// ---- THE SORTED SPLIT (top_k <= 32).  The same first k of the selection order, found with bitonic networks instead of
// k argmax rounds: a pair (value, id) that no round could pick (-inf, NaN) becomes the sentinel (-inf, n_vocab), which
// is what a round that finds nothing yields; every other pair sorts by the selection order.  The order is strict on
// the selectable pairs and every sentinel is the same pair, so each network's output is exactly the ordered list.
constexpr int kSortSpan = 32;                         // entries per sorted list (one per lane)
constexpr int kSortPer = 8;                           // logits per lane
constexpr int kSortWarps = 16;
constexpr int kSortBlockSpan = kSortWarps * 32 * kSortPer;   // 4,096: the split's block span

struct Cand {
    float v;
    int id;
};

// branch-free: a short-circuit `||` compiles to a divergent branch around every compare-exchange
__device__ __forceinline__ bool cand_first(const Cand& a, const Cand& b) {
    return (a.v > b.v) | ((a.v == b.v) & (a.id < b.id));
}

__device__ __forceinline__ Cand cand_shfl_xor(const Cand& c, int m) {
    return {__shfl_xor_sync(kFullMask, c.v, m), __shfl_xor_sync(kFullMask, c.id, m)};
}

// one compare-exchange step against the lane `stride` away: the lane keeps the first of the pair when `keep_first`
__device__ __forceinline__ Cand cand_exchange(const Cand& c, int stride, bool keep_first) {
    const Cand o = cand_shfl_xor(c, stride);
    return (cand_first(o, c) == keep_first) ? o : c;
}

// the warp's 32 pairs (one per lane) sorted in the selection order: lane i holds the i-th
__device__ __forceinline__ Cand warp_sort32(Cand c) {
    const int lane = (int) (threadIdx.x & 31);
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const bool lower = (lane & stride) == 0;
            const bool up = size == 32 || (lane & size) == 0;
            c = cand_exchange(c, stride, lower == up);
        }
    }
    return c;
}

// the first 32 of two sorted lists, sorted: the first of a[i] and b[31 - i] keeps the union's first 32 as a bitonic
// sequence, which the half-cleaners then sort
__device__ __forceinline__ Cand warp_merge32(const Cand& a, const Cand& b) {
    const int lane = (int) (threadIdx.x & 31);
    const Cand rb = {__shfl_sync(kFullMask, b.v, 31 - lane), __shfl_sync(kFullMask, b.id, 31 - lane)};
    Cand c = cand_first(rb, a) ? rb : a;
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) c = cand_exchange(c, stride, (lane & stride) == 0);
    return c;
}

// the first 32 of `n` (a power of two, <= 16) sorted lists, by a tree of merges
template <int n>
__device__ __forceinline__ Cand warp_merge_tree(Cand (&c)[n]) {
#pragma unroll
    for (int w = 1; w < n; w <<= 1) {
#pragma unroll
        for (int i = 0; i + w < n; i += 2 * w) c[i] = warp_merge32(c[i], c[i + w]);
    }
    return c[0];
}

// The two warps of `sampled_tail_pair`, and the 64 threads of its named barrier.
//
// `barrier.sync`, NOT `bar.sync`: PTX defines `bar.sync` as `barrier.sync.aligned`, which requires every thread of a
// warp to execute the same barrier instruction together.  The lanes reach this barrier straight from per-lane work
// (the `top_ids` loop, lane 0's `ordered_scan`), and nothing reconverges them first; compute-sanitizer's synccheck
// reports lanes of warp 0 arriving apart.  The non-aligned form is defined for divergent lanes and orders memory
// the same way.
constexpr int kTailBarrier = 1;
__device__ __forceinline__ void tail_pair_sync() { asm volatile("barrier.sync %0, 64;" ::"n"(kTailBarrier) : "memory"); }

struct TailShared {
    double e1[kSortSpan];                    // top_p's terms, then its quotients
    double e2[kSortSpan];                    // the temperature pass's terms, then its quotients
    double pre2[kSortSpan];                  // the ordered prefix sums of e2
    float x[kSortSpan];
    int id[kSortSpan];
    int nk;                                  // the list stage's survivors (warp 0 -> warp 1)
};

// the warp's 32 values sorted, largest first (values only: no NaN reaches here)
__device__ __forceinline__ float warp_sort32_values(float v) {
    const int lane = (int) (threadIdx.x & 31);
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const float o = __shfl_xor_sync(kFullMask, v, stride);
            const bool keep_max = ((lane & stride) == 0) == (size == 32 || (lane & size) == 0);
            v = keep_max ? fmaxf(v, o) : fminf(v, o);
        }
    }
    return v;
}

__device__ __forceinline__ bool cand_live(const Cand& c, float tau) {
    return (c.v >= tau) & (c.v > __int_as_float(0xff800000));
}

/// The warp's first k (k <= 32) of its 8 x 32 pairs, sorted, one per lane; the entries past k are sorted too but may
/// leave pairs out, which no caller reads (the first k of a union are within the first k of each part).  With the
/// lane maxima sorted, the smallest j whose maximum has at least k live pairs at or above it bounds the warp's k-th
/// value from below, so the first k are among the pairs at or above it: when at most 32 are, one sort of them is the
/// answer; otherwise each set of 32 is sorted and the sets are merged.
__device__ __forceinline__ Cand warp_first_k(Cand (&c)[kSortPer], int k, int n_vocab, Cand* buf) {
    const int lane = (int) (threadIdx.x & 31);
    float m = c[0].v;
#pragma unroll
    for (int j = 1; j < kSortPer; ++j) m = fmaxf(m, c[j].v);
    const float sm = warp_sort32_values(m);
    auto live_count = [&](float tau) {
        int n = 0;
#pragma unroll
        for (int j = 0; j < kSortPer; ++j) n += __popc(__ballot_sync(kFullMask, cand_live(c[j], tau)));
        return n;
    };
    int lo = 0, hi = k - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (live_count(__shfl_sync(kFullMask, sm, mid)) >= k) hi = mid;
        else lo = mid + 1;
    }
    const float tau = __shfl_sync(kFullMask, sm, lo);
    unsigned bal[kSortPer];
    int total = 0;
#pragma unroll
    for (int j = 0; j < kSortPer; ++j) {
        bal[j] = __ballot_sync(kFullMask, cand_live(c[j], tau));
        total += __popc(bal[j]);
    }
    if (total <= kSortSpan) {
        const unsigned below = (1u << lane) - 1u;
        if (lane >= total) buf[lane] = Cand{__int_as_float(0xff800000), n_vocab};
        int base = 0;
#pragma unroll
        for (int j = 0; j < kSortPer; ++j) {
            if ((bal[j] >> lane) & 1u) buf[base + __popc(bal[j] & below)] = c[j];
            base += __popc(bal[j]);
        }
        __syncwarp();
        const Cand r = buf[lane];
        __syncwarp();
        return warp_sort32(r);
    }
#pragma unroll
    for (int j = 0; j < kSortPer; ++j) c[j] = warp_sort32(c[j]);
    return warp_merge_tree(c);
}

// The ordered running sum acc_i = (..((0 + a[0]) + a[1]) ..) + a[i] over i < n (n <= 32), each term added in turn:
// `at(i, acc_i)` sees every value, and a true return stops the scan after it.  The terms are read eight at a time
// ahead of the adds, so the adds wait only on each other.
template <typename At>
__device__ __forceinline__ void ordered_scan(const double* a, int n, At&& at) {
    double acc = 0.0;
#pragma unroll
    for (int c = 0; c < kSortSpan; c += 8) {
        if (c >= n) break;
        double v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = a[c + j];
        bool stop = false;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (c + j < n) {
                acc += v[j];
                stop |= at(c + j, acc);
            }
        if (stop) break;
    }
}

/// **THE TAIL ON TWO WARPS** (k <= 32): the sorted list's first 32 entries are in `ts.x` / `ts.id` (the ids mapped as
/// `sampled_tail_warp` reads them), and warps 0 and 1 of the block call this.  The arithmetic is
/// `sampled_tail_warp`'s, value for value: the same list filters, the same `exp` arguments, every ordered sum and
/// cumulative scan in the same order (on lane 0 of warp 0), the same correctly rounded quotients.  Only where the
/// work waits changes: warp 0 alone runs the list filters, top_p, min_p, the temperature stage and xtc (the
/// transformed survivors land in ts.x), publishes n_keep in ts.nk, and warp 1 then runs the temperature pass's
/// `exp`s and its ordered prefix sums over the survivors before the pick.
__device__ void sampled_tail_pair(TailShared& ts, int k, const SamplerParams& p, int t, int* __restrict__ out,
                                  const int* query, int nq, float* qprob) {
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const bool mine = lane < k;
    if (warp == 1) {
        tail_pair_sync();                    // warp 0's list stage
        const int nk = ts.nk;
        if (nk > 0) {
            float mx = ts.x[0];
            for (int i = 1; i < nk; ++i) mx = fmaxf(mx, ts.x[i]);
            if (lane < nk) ts.e2[lane] = exp((double) ts.x[lane] - (double) mx);
            __syncwarp();
            if (lane == 0) ordered_scan(ts.e2, nk, [&](int i, double acc) { ts.pre2[i] = acc; return false; });
        }
        tail_pair_sync();
        return;
    }
    int n_keep = tail_list_filters(ts.x, ts.id, k, k, p, ts.e1);
    if (p.top_p < 1.0f) {
        float mx = ts.x[0];
        for (int i = 1; i < n_keep; ++i) mx = fmaxf(mx, ts.x[i]);
        if (mine) ts.e1[lane] = exp((double) ts.x[lane] - (double) mx);
        __syncwarp();
        double sum = 0.0;
        if (lane == 0) ordered_scan(ts.e1, n_keep, [&](int, double acc) { sum = acc; return false; });
        sum = __shfl_sync(kFullMask, sum, 0);
        if (mine) ts.e1[lane] = ts.e1[lane] / sum;
        __syncwarp();
        int cut = k;
        if (lane == 0)
            ordered_scan(ts.e1, n_keep, [&](int i, double cum) {
                if (cut == k && cum >= (double) p.top_p) cut = i + 1;
                return cut != k;
            });
        cut = __shfl_sync(kFullMask, cut, 0);
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut < n_keep ? cut : n_keep;
    }
    if (p.min_p > 0.0f) {
        const float thresh = ts.x[0] + logf(p.min_p);
        const unsigned below = __ballot_sync(kFullMask, mine && lane < n_keep && ts.x[lane] < thresh);
        const int first = below ? __ffs(below) - 1 : k;
        if (first < n_keep) n_keep = first;
    }
    tail_temp_stage(ts.x, n_keep, p, ts.e1);            // koboldcpp's xtc reads the temperature's probabilities
    n_keep = tail_xtc(ts.x, ts.id, n_keep, p, t, ts.e1);
    if (p.top_ids != nullptr)
        for (int i = lane; i < p.n_top; i += 32) p.top_ids[(size_t) t * p.n_top + i] = i < n_keep ? ts.id[i] : -1;
    ts.nk = n_keep;
    tail_pair_sync();                        // release warp 1: it computes e2/pre2 over the transformed survivors
    tail_pair_sync();                        // and re-joins us when they are written (both warps arrive twice)
    const double sum2 = n_keep > 0 ? ts.pre2[n_keep - 1] : 0.0;
    if (lane < n_keep) ts.e2[lane] = ts.e2[lane] / sum2;
    __syncwarp();
    if (lane == 0) {
        const float u = philox_uniform(p.seed, row_counter(p, t));
        int pi = n_keep > 0 ? n_keep - 1 : 0;
        bool found = false;
        ordered_scan(ts.e2, n_keep, [&](int i, double cum) {
            if (!found && (double) u < cum) { pi = i; found = true; }
            return found;
        });
        out[t] = t < p.n_drawn && n_keep > 0 ? drawn_pick(ts.id, [&](int i) { return ts.e2[i]; }, n_keep, p, t, ts.id[pi])
                                              : ts.id[pi];
        if (qprob != nullptr && t < nq) {
            const int q = query[t];
            float pq = 0.0f;
            for (int i = 0; i < n_keep; ++i)
                if (ts.id[i] == q) { pq = (float) ts.e2[i]; break; }
            if (n_keep == 0 && ts.id[0] == q) pq = 1.0f;
            qprob[t] = pq;
        }
    }
}

/// **THE SORTED SPLIT IN ONE LAUNCH.**  Grid (blocks per row, rows), 16 warps.  Each warp finds the first k of its
/// 256 penalised logits (`warp_first_k`), warp 0 merges the 16 warp lists into the block's and writes it to `cand`
/// (32 entries per block).  The row's last block (counted in `done[t]`, reset by it) merges the row's lists, 16 warps
/// four lists each and then warp 0 the 16 results, and runs the tail on two warps: the first k that
/// `sampler_split_merge_kernel` finds, so the same token and probabilities, bit for bit.
__global__ void __launch_bounds__(kSortWarps * 32)
sampler_sort_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history, int history_len,
                    const SamplerParams pv, int k, int n_blocks, int2* __restrict__ cand, unsigned* __restrict__ done,
                    int* __restrict__ out, const int* __restrict__ query, int nq, float* __restrict__ qprob,
                    const SamplerParams* __restrict__ prow = nullptr) {
    // Rows of one launch with a SamplerParams each (prow, a device array over the rows): row t is a one-row call of its
    // own, so its draw index, history and output are the one-row launch's (tl = 0, out + t).  A greedy row is not sampled
    // here; its slot is the caller's.
    const int t = blockIdx.y;
    const SamplerParams& p = prow != nullptr ? prow[t] : pv;
    if (prow != nullptr) {
        if (p.greedy || p.temperature <= 0.0f) return;
        k = sampled_k(p.top_k, n_vocab);
        out += t;
    }
    const int tl = prow != nullptr ? 0 : t;
    const float* l = logits + (size_t) t * n_vocab;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int blo = (int) blockIdx.x * kSortBlockSpan;

    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;          // the window is the TAIL
    }
    __shared__ unsigned int bits[kSortBlockSpan / 32];
    const bool use_bits = hrow != nullptr && hlen > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < kSortBlockSpan / 32; w += blockDim.x) bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x) {
            const int h = hrow[i];
            if (h >= 0 && h < n_vocab && h >= blo && h - blo < kSortBlockSpan)
                atomicOr(&bits[(h - blo) >> 5], 1u << ((h - blo) & 31));
        }
        __syncthreads();
    }

    const int lo = blo + warp * 32 * kSortPer;
    Cand c[kSortPer];
#pragma unroll
    for (int j = 0; j < kSortPer; ++j) {
        const int v = lo + 32 * j + lane;
        float s = v < n_vocab ? masked_logit(l, v, p) : __int_as_float(0xff800000);
        if (use_bits) {
            const int b = v - blo;
            if (v < n_vocab && (bits[b >> 5] & (1u << (b & 31))) && token_allowed(p, v)) s = apply_penalties(s, history_count(hrow, hlen, v), p);
        }
        c[j] = s > __int_as_float(0xff800000) ? Cand{s, v} : Cand{__int_as_float(0xff800000), n_vocab};
    }
    __shared__ Cand wl[kSortWarps][kSortSpan];
    __shared__ Cand lists[kSplitMaxBlocks * kSortSpan];
    __shared__ TailShared ts;
    __shared__ int last;
    wl[warp][lane] = warp_first_k(c, k, n_vocab, wl[warp]);
    __syncthreads();
    if (warp == 0) {
        Cand w[kSortWarps];
#pragma unroll
        for (int i = 0; i < kSortWarps; ++i) w[i] = wl[i][lane];
        const Cand b = warp_merge_tree(w);
        cand[((size_t) t * n_blocks + blockIdx.x) * kSortSpan + lane] = make_int2(b.id, __float_as_int(b.v));
        __threadfence();                     // the list is visible device-wide before the count that publishes it
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned prior = atomicAdd(&done[t], 1u);
        last = prior == (unsigned) (n_blocks - 1);
        if (last) done[t] = 0u;              // every block of the row has counted: ready for the next launch
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int2* src = cand + (size_t) t * n_blocks * kSortSpan;
    for (int e = threadIdx.x; e < kSplitMaxBlocks * kSortSpan; e += blockDim.x) {
        const int2 x = e < n_blocks * kSortSpan ? __ldcg(src + e) : make_int2(n_vocab, (int) 0xff800000u);
        lists[e] = Cand{__int_as_float(x.y), x.x};
    }
    __syncthreads();
    {   // 64 lists: warp w merges lists 4w .. 4w + 3 into wl[w]
        Cand m[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) m[i] = lists[(warp * 4 + i) * kSortSpan + lane];
        wl[warp][lane] = warp_merge_tree(m);
    }
    __syncthreads();
    if (warp > 1) return;
    if (warp == 0) {
        Cand w[kSortWarps];
#pragma unroll
        for (int i = 0; i < kSortWarps; ++i) w[i] = wl[i][lane];
        const Cand r = warp_merge_tree(w);
        ts.x[lane] = r.v;
        ts.id[lane] = r.id < n_vocab ? r.id : 0;
    }
    tail_pair_sync();
    sampled_tail_pair(ts, k, p, tl, out, query, nq, qprob);
}

// A stream being captured into a graph must not reach `split_scratch` (cudaMalloc): it
// gets the one-block kernel, which needs no memory of its own.  The legacy stream cannot be captured.
bool stream_capturing(void* stream) {
    if (stream == nullptr) return false;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing((cudaStream_t) stream, &st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    return st != cudaStreamCaptureStatusNone;
}

// The split's block lists, one buffer per (device, stream): launches on one stream run in order, so a stream reuses
// its buffer with no sync, and two streams never share one.  Grown on demand (at least doubling, up to the size of
// `kSplitMaxRows` rows at the widest vocabulary), never shrunk.  A grown-out buffer is retired, not freed: a
// pointer handed out earlier (to another host thread on the same stream, say) may still be waiting for its launch,
// and freeing it would need a sync that proves nothing about that thread.  Doubling keeps a slot's retired buffers
// smaller than its live one, so a slot holds twice the cap at most.  nullptr
// when the memory cannot be had, and the caller falls back to the one-block kernel; a failed grow is remembered, so
// later calls of that size do not retry cudaMalloc each time.
int2* split_scratch(void* stream, size_t entries, unsigned** done) {
    struct Slot {
        int device;
        void* stream;
        int2* ptr;
        size_t entries;
        size_t failed;                       // the smallest size cudaMalloc refused (0: none)
        unsigned* done;                      // the one-launch split's per-row block counters, zero between launches
    };
    static std::mutex mu;
    static std::vector<Slot> slots;
    static std::vector<int2*> retired;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mu);
    Slot* slot = nullptr;
    for (Slot& s : slots)
        if (s.device == device && s.stream == stream) slot = &s;
    if (slot == nullptr) {
        slots.push_back({device, stream, nullptr, 0, 0, nullptr});
        slot = &slots.back();
    }
    if (slot->done == nullptr) {
        unsigned* d = nullptr;
        // zeroed in the stream's own order: a non-blocking stream does not wait for the legacy stream
        if (cudaMalloc(&d, kSplitMaxRows * sizeof(unsigned)) != cudaSuccess ||
            cudaMemsetAsync(d, 0, kSplitMaxRows * sizeof(unsigned), (cudaStream_t) stream) != cudaSuccess) {
            (void) cudaGetLastError();
            if (d != nullptr) cudaFree(d);
            return nullptr;
        }
        slot->done = d;
    }
    *done = slot->done;
    if (slot->entries >= entries) return slot->ptr;
    if (slot->failed != 0 && entries >= slot->failed) return nullptr;
    constexpr size_t kCap = (size_t) kSplitMaxRows * kSplitMaxBlocks * kSelMax;
    size_t want = 2 * slot->entries < kCap ? 2 * slot->entries : kCap;
    if (want < entries) want = entries;
    int2* ptr = nullptr;
    if (cudaMalloc(&ptr, want * sizeof(int2)) != cudaSuccess) {
        (void) cudaGetLastError();
        want = entries;
        if (cudaMalloc(&ptr, want * sizeof(int2)) != cudaSuccess) {
            (void) cudaGetLastError();
            slot->failed = entries;
            return nullptr;
        }
    }
    if (slot->ptr != nullptr) retired.push_back(slot->ptr);
    slot->ptr = ptr;
    slot->entries = want;
    return ptr;
}

}  // namespace
}  // namespace basalt::kernels
