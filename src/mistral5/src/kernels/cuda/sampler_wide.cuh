// src/kernels/cuda/sampler_wide.cuh - the wide path of sampler.cu: the radix-sorted keys, the terms, the prefix scan,
// the search and the output kernels, the buffers they use and the host that runs them.
#pragma once

#include "sampler_sort.cuh"

#include "xolotl/core/diag.hpp"
#include "xolotl/kernels/sampler.hpp"
#include "xolotl/log.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace xolotl::kernels {
namespace {

// ---- THE WIDE PATH: a list longer than 64 entries (top_k 0 = the whole vocabulary).  A row's penalised logits become
// sort keys in the selection order, the ids their values, and a stable radix sort orders them: the key of a value is
// the complement of its order-preserving bit map, with -0 read as +0 (they compare equal, so a tie falls to the lower
// id, which the stable sort keeps) and NaN and -inf as -inf, the sentinel no round picks (its terms are 0).  Then the
// chain of `sampled_tail_warp` over the sorted list - top_p over the list's softmax, min_p, temperature over the kept
// prefix, one Philox draw at (seed, counter + row) - with the same exp arguments, its sums CHUNKED so that every SM
// takes a part: chunk c of a length n is [c C, (c + 1) C), C = ceil(n / 1024), summed in order by one thread; the
// chunk sums are combined by a fixed tree (an inclusive scan of 32 per warp, shuffles up by 1, 2, 4, 8, 16, then the
// same over the 32 warp totals), and a cumulative value is its chunk's prefix plus its run in the chunk.  A crossing is
// tested against the threshold times the total (top_p: cum >= top_p S; the draw: u S < cum), so no quotient is formed
// per entry.  The same chain at every launch, so a seed replays its draws; sampler_parity's mirror runs the same order.
constexpr int kWideBlockSpan = 4096;   // logits per block of the key pass (its penalty bitmap: 512 bytes)
constexpr int kWideKeyThreads = 256;
constexpr int kWideChunks = 1024;      // chunks of a list's sums, each summed in order by one thread
constexpr int kWideTermChunks = 8;     // chunks one block of the terms pass takes: all its threads compute their terms
constexpr int kWideTermThreads = 256;
constexpr int kWideRows = 8;           // rows of one pass (their buffers); more rows take several passes

// a row's scan state between the wide path's launches
constexpr int kWideMaxQ = 64;
struct WideRow {
    double total1, total2;   // top_p's sum over the list, the temperature pass's over the kept prefix
    int cut, below;          // the first entry meeting top_p, the first under min_p's threshold (k: none)
    int n_keep, pick, qpos;  // the kept prefix, the first entry the draw meets, the query's place (INT_MAX: none)
    int dpos;                // the drafted token's place in the kept prefix (INT_MAX: none)
    int qpos_arr[kWideMaxQ]; // each proposal token's place in the kept prefix (-1: absent)
};

__device__ __forceinline__ unsigned wide_key(float x) {
    unsigned u = __float_as_uint(x);
    if (!(x > __int_as_float(0xff800000))) u = 0xff800000u;   // NaN and -inf: the sentinel
    else if (x == 0.0f) u = 0u;
    const unsigned asc = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ~asc;
}

__device__ __forceinline__ float wide_value(unsigned key) {
    const unsigned asc = ~key;
    return __uint_as_float((asc & 0x80000000u) ? (asc & 0x7fffffffu) : ~asc);
}

/// Each row's penalised logits as sort keys, and their ids: grid (blocks of 4,096 logits, rows), the penalties and the
/// bias as the split kernels apply them.  Block 0 of a row also clears its scan state.
__global__ void __launch_bounds__(kWideKeyThreads)
sampler_wide_keys_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history, int history_len,
                         const SamplerParams p, int k, unsigned* __restrict__ keys, int* __restrict__ ids,
                         WideRow* __restrict__ st) {
    const int t = blockIdx.y;
    const float* l = logits + (size_t) t * n_vocab;
    const int blo = (int) blockIdx.x * kWideBlockSpan;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        st[t].total1 = 0.0;
        st[t].total2 = 0.0;
        st[t].cut = k;
        st[t].below = k;
        st[t].n_keep = k;
        st[t].pick = INT_MAX;
        st[t].qpos = INT_MAX;
        st[t].dpos = INT_MAX;
    }
    if (blockIdx.x == 0 && threadIdx.x < kWideMaxQ) st[t].qpos_arr[threadIdx.x] = -1;
    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;          // the window is the TAIL
    }
    __shared__ unsigned int bits[kWideBlockSpan / 32];
    const bool use_bits = hrow != nullptr && hlen > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < kWideBlockSpan / 32; w += blockDim.x) bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x) {
            const int h = hrow[i];
            if (h >= 0 && h < n_vocab && h >= blo && h - blo < kWideBlockSpan)
                atomicOr(&bits[(h - blo) >> 5], 1u << ((h - blo) & 31));
        }
        __syncthreads();
    }
    unsigned* kr = keys + (size_t) t * n_vocab;
    int* ir = ids + (size_t) t * n_vocab;
    for (int b = threadIdx.x; b < kWideBlockSpan && blo + b < n_vocab; b += blockDim.x) {
        const int v = blo + b;
        float s = masked_logit(l, v, p);
        if (use_bits && (bits[b >> 5] & (1u << (b & 31))) && token_allowed(p, v)) s = apply_penalties(s, history_count(hrow, hlen, v), p);
        kr[v] = wide_key(s);
        ir[v] = v;
    }
}

__device__ __forceinline__ int wide_kept(const WideRow& r, int k, int min_keep) {
    int cut = r.cut < k ? r.cut + 1 : k;
    if (cut < min_keep) cut = min_keep < k ? min_keep : k;
    return cut < r.below ? cut : r.below;
}

/// One pass's terms and chunk sums: grid (kWideChunks / kWideTermChunks, rows) x kWideTermThreads, block b the chunks
/// b * kWideTermChunks.. of the pass's length (pass 1: the list, k; pass 2: the kept prefix).  The block's threads compute
/// the terms of those chunks' entries together; then one thread per chunk sums its terms in order.  Pass 1 holds
/// exp(x - x0), pass 2 exp(x / T - x0 / T); pass 2's block 0 records the kept prefix.
__global__ void __launch_bounds__(kWideTermThreads)
sampler_wide_terms_kernel(const unsigned* __restrict__ keys, int n_vocab, int k, const SamplerParams p, int pass,
                          double* __restrict__ e, double* __restrict__ part, WideRow* __restrict__ st) {
    const int t = blockIdx.y, c0 = (int) blockIdx.x * kWideTermChunks;
    const unsigned* kr = keys + (size_t) t * n_vocab;
    double* er = e + (size_t) t * n_vocab;
    const float x0 = wide_value(kr[0]);
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    const float smx = x0 * inv_t;            // the list is sorted: its first product is the largest
    const int n = pass == 1 ? k : wide_kept(st[t], k, p.min_keep);
    if (pass == 2 && c0 == 0 && threadIdx.x == 0) st[t].n_keep = n;
    const int C = (n + kWideChunks - 1) / kWideChunks;
    const int lo = min(n, c0 * C), hi = min(n, (c0 + kWideTermChunks) * C);
    for (int i = lo + (int) threadIdx.x; i < hi; i += kWideTermThreads) {
        const float x = wide_value(kr[i]);
        er[i] = pass == 1 ? exp((double) x - (double) x0) : exp((double) (x * inv_t) - (double) smx);
    }
    __syncthreads();
    if (threadIdx.x >= kWideTermChunks) return;
    const int c = c0 + (int) threadIdx.x;
    const int clo = min(n, c * C), chi = min(n, clo + C);
    double s = 0.0;
    for (int i = clo; i < chi; ++i) s += er[i];
    part[(size_t) t * kWideChunks + c] = s;
}

/// The chunk sums' fixed tree: grid (rows) x 1024 threads; each chunk's prefix (the chunk sums before it) into `pre`,
/// the total into the row's state.
__global__ void __launch_bounds__(kWideChunks)
sampler_wide_scan_kernel(const double* __restrict__ part, double* __restrict__ pre, int pass, WideRow* __restrict__ st) {
    __shared__ double warp_incl[32];
    const int t = blockIdx.x, c = (int) threadIdx.x, lane = c & 31, w = c >> 5;
    const double v = part[(size_t) t * kWideChunks + c];
    double incl = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const double o = __shfl_up_sync(kFullMask, incl, off);
        if (lane >= off) incl = incl + o;
    }
    const double lane_excl = __shfl_up_sync(kFullMask, incl, 1);
    if (lane == 31) warp_incl[w] = incl;
    __syncthreads();
    if (w == 0) {
        double x = warp_incl[lane];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const double o = __shfl_up_sync(kFullMask, x, off);
            if (lane >= off) x = x + o;
        }
        warp_incl[lane] = x;
    }
    __syncthreads();
    const double warp_excl = w > 0 ? warp_incl[w - 1] : 0.0;
    pre[(size_t) t * kWideChunks + c] = warp_excl + (lane > 0 ? lane_excl : 0.0);
    if (c == 0) {
        if (pass == 1) st[t].total1 = warp_incl[31];
        else st[t].total2 = warp_incl[31];
    }
}

/// One pass's search: grid (32, rows) x 32 threads over the same chunks as its terms.  Pass 1: the first entry whose
/// cumulative value reaches top_p S, and (min_p) the first entry under the threshold; pass 2: the first entry whose
/// cumulative value exceeds u S, and the query's place in the kept prefix.
__global__ void __launch_bounds__(32)
sampler_wide_search_kernel(const unsigned* __restrict__ keys, const int* __restrict__ ids, int n_vocab, int k,
                           const SamplerParams p, int pass, const double* __restrict__ e, const double* __restrict__ pre,
                           const int* __restrict__ query, int nq, WideRow* __restrict__ st) {
    const int t = blockIdx.y, c = (int) (blockIdx.x * 32 + threadIdx.x);
    const unsigned* kr = keys + (size_t) t * n_vocab;
    const double* er = e + (size_t) t * n_vocab;
    WideRow& r = st[t];
    const int n = pass == 1 ? k : r.n_keep;
    const int C = (n + kWideChunks - 1) / kWideChunks;
    const int lo = min(n, c * C), hi = min(n, lo + C);
    if (pass == 1) {
        if (p.min_p > 0.0f) {
            const float thresh = wide_value(kr[0]) + logf(p.min_p);
            for (int i = lo; i < hi; ++i)
                if (wide_value(kr[i]) < thresh) { atomicMin(&r.below, i); break; }
        }
        if (p.top_p < 1.0f) {
            const double thr = (double) p.top_p * r.total1;
            double cum = pre[(size_t) t * kWideChunks + c];
            for (int i = lo; i < hi; ++i) {
                cum += er[i];
                if (cum >= thr) { atomicMin(&r.cut, i); break; }
            }
        }
        return;
    }
    const double thr = (double) philox_uniform(row_seed(p, t), row_counter(p, t)) * r.total2;
    double cum = pre[(size_t) t * kWideChunks + c];
    for (int i = lo; i < hi; ++i) {
        cum += er[i];
        if (thr < cum) { atomicMin(&r.pick, i); break; }
    }
    if (query != nullptr && t < nq) {
        const int q = query[t];
        const int* irow = ids + (size_t) t * n_vocab;
        for (int i = lo; i < hi; ++i)
            if (irow[i] == q) { r.qpos = i; break; }
    }
    if (t < p.n_drawn && p.drafts != nullptr && p.q_ids != nullptr && p.q_n > 0) {
        const int d = p.drafts[t];
        const int* qi = p.q_ids + (size_t) t * p.q_n;
        const int qn = p.q_n < kWideMaxQ ? p.q_n : kWideMaxQ;
        const int* irow = ids + (size_t) t * n_vocab;
        for (int i = lo; i < hi; ++i) {
            const int v = irow[i];
            if (v == d) r.dpos = i;
            for (int j = 0; j < qn; ++j)
                if (qi[j] == v) { r.qpos_arr[j] = i; break; }
        }
    }
}

/// The picks and the query probabilities: one thread per row.
__global__ void sampler_wide_out_kernel(const unsigned* __restrict__ keys, const int* __restrict__ ids, int n_vocab,
                                        int n_rows, const double* __restrict__ e, const double* __restrict__ pre,
                                        const WideRow* __restrict__ st, const SamplerParams p,
                                        int t0, int* __restrict__ out, int nq, float* __restrict__ qprob) {
    const int t = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= n_rows) return;
    const unsigned* kr = keys + (size_t) t * n_vocab;
    const float ninf = __int_as_float(0xff800000);
    const WideRow& r = st[t];
    const bool live = wide_value(kr[0]) > ninf;   // else no selectable logit: the sentinel, id 0
    const int pi = r.pick < r.n_keep ? r.pick : (r.n_keep > 0 ? r.n_keep - 1 : 0);
    int pick_id = live && wide_value(kr[pi]) > ninf ? ids[(size_t) t * n_vocab + pi] : 0;
    if (live && t < p.n_drawn && r.n_keep > 0 && r.total2 > 0.0 &&
        p.drafts != nullptr && p.q_ids != nullptr && p.q_p != nullptr) {
        const int d = p.drafts[t];
        const int qn = p.q_n < kWideMaxQ ? p.q_n : kWideMaxQ;
        const int* qi = p.q_ids + (size_t) t * p.q_n;
        const float* qp = p.q_p + (size_t) t * p.q_n;
        const double* er = e + (size_t) t * n_vocab;
        const int* irow = ids + (size_t) t * n_vocab;
        double qd = 0.0;
        for (int j = 0; j < qn; ++j)
            if (qi[j] == d) { qd = (double) qp[j]; break; }
        const double pd = (r.dpos < r.n_keep) ? (er[r.dpos] / r.total2) : 0.0;
        const float keep = philox_uniform(row_seed(p, t), row_counter(p, t), kPhiloxKeep);
        if (qd > 0.0 && r.dpos < r.n_keep && (pd >= qd || (double) keep * qd < pd)) {
            pick_id = irow[r.dpos];
        } else {
            double overlap = 0.0;
            for (int j = 0; j < qn; ++j) {
                const int pos = r.qpos_arr[j];
                if (pos >= 0 && pos < r.n_keep) overlap += fmin(er[pos] / r.total2, (double) qp[j]);
            }
            const double mass = 1.0 - overlap;
            if (mass > 0.0) {
                const double thr = (double) philox_uniform(row_seed(p, t), row_counter(p, t)) * mass;
                const int C = (r.n_keep + kWideChunks - 1) / kWideChunks;
                auto cum_before_chunk = [&](int c) {
                    const int clo = min(r.n_keep, c * C);
                    double ov = 0.0;
                    for (int j = 0; j < qn; ++j) {
                        const int pos = r.qpos_arr[j];
                        if (pos >= 0 && pos < clo) ov += fmin(er[pos] / r.total2, (double) qp[j]);
                    }
                    return pre[(size_t) t * kWideChunks + c] / r.total2 - ov;
                };
                int lo_c = 0, hi_c = kWideChunks - 1;
                while (lo_c < hi_c) {
                    const int mid = (lo_c + hi_c + 1) >> 1;
                    if (mid * C < r.n_keep && cum_before_chunk(mid) <= thr) lo_c = mid;
                    else hi_c = mid - 1;
                }
                double cum = cum_before_chunk(lo_c);
                const int ilo = min(r.n_keep, lo_c * C), ihi = min(r.n_keep, ilo + C);
                int last_i = -1;
                for (int i = ilo; i < ihi; ++i) {
                    const double pi_v = er[i] / r.total2;
                    double qi_v = 0.0;
                    for (int j = 0; j < qn; ++j)
                        if (r.qpos_arr[j] == i) { qi_v = (double) qp[j]; break; }
                    const double rv = fmax(pi_v - qi_v, 0.0);
                    if (rv <= 0.0) continue;
                    cum += rv;
                    last_i = i;
                    if (thr < cum) { pick_id = irow[i]; last_i = -2; break; }
                }
                if (last_i >= 0) pick_id = irow[last_i];
            }
        }
    }
    out[t0 + t] = pick_id;
    if (qprob != nullptr && t0 + t < nq)
        qprob[t0 + t] = live && r.qpos < r.n_keep ? (float) (e[(size_t) t * n_vocab + r.qpos] / r.total2) : 0.0f;
}

// The wide path's buffers, one set per device, for kWideRows rows of the vocabulary:
// the keys and ids in, which the passes then reuse as their terms (8 bytes an entry), the sorted keys and ids, the
// chunk sums and prefixes, the rows' scan state and the sorts' own storage, one per row: the rows' sorts run on streams
// of their own (`side`, forked at `fork` and joined at `join`), since one row's sort leaves most of the card idle.
// Every stream of the device shares the set (a batch's sessions each have a stream; a set is ~50 MB at a 200K
// vocabulary): a pass records `done` on its stream, and a pass on another stream waits for it first.
// Grown (a grown-out set is retired, as the split's), never shrunk; false when the memory cannot be had.
struct WideBuffers {
    unsigned* keys_in;
    int* ids_in;
    double* terms;
    unsigned* keys;
    int* ids;
    double* part;
    double* pre;
    WideRow* rows;
    char* temp;             // kWideRows sorts' storage, `temp_stride` bytes apart
    size_t temp_bytes, temp_stride;
    cudaStream_t side[kWideRows - 1];   // rows 1.. sort there, row 0 on the caller's stream
    cudaEvent_t fork;
    cudaEvent_t join[kWideRows - 1];
    cudaEvent_t done;       // recorded on the caller's stream after the pass
};

// A set's bytes for `n_vocab` entries; `temp`: one sort's storage (256-byte rounded). 0 when the sort cannot size itself.
size_t wide_set_bytes(int n_vocab, size_t& temp) {
    temp = 0;
    if (cub::DeviceRadixSort::SortPairs(nullptr, temp, (const unsigned*) nullptr, (unsigned*) nullptr, (const int*) nullptr,
                                        (int*) nullptr, n_vocab, 0, 32) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    temp = (temp + 255) / 256 * 256;
    const size_t chunks = (size_t) kWideRows * kWideChunks * sizeof(double);
    const size_t state = ((size_t) kWideRows * sizeof(WideRow) + 255) / 256 * 256;
    const size_t row = (size_t) kWideRows * n_vocab * 4;
    return 4 * row + 2 * chunks + state + temp * kWideRows;
}

bool wide_buffers(void* stream, int n_vocab, WideBuffers& out) {
    struct Slot {
        int device;
        int n_vocab;
        void* base;
        size_t temp_bytes;
        cudaStream_t side[kWideRows - 1];
        cudaEvent_t fork;
        cudaEvent_t join[kWideRows - 1];
        cudaEvent_t done;
        void* last;          // the stream of the last pass (nullptr: none yet)
    };
    static std::mutex mu;
    static std::vector<Slot> slots;
    static std::vector<void*> retired;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    std::lock_guard<std::mutex> lock(mu);
    Slot* slot = nullptr;
    for (Slot& s : slots)
        if (s.device == device) slot = &s;
    if (slot == nullptr) {
        if (stream_capturing(stream)) return false;
        Slot ns{device, 0, nullptr, 0, {}, nullptr, {}, nullptr, nullptr};
        bool ok = cudaEventCreateWithFlags(&ns.fork, cudaEventDisableTiming) == cudaSuccess &&
                  cudaEventCreateWithFlags(&ns.done, cudaEventDisableTiming) == cudaSuccess;
        for (int i = 0; ok && i < kWideRows - 1; ++i)
            ok = cudaStreamCreateWithFlags(&ns.side[i], cudaStreamNonBlocking) == cudaSuccess &&
                 cudaEventCreateWithFlags(&ns.join[i], cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            return false;
        }
        slots.push_back(ns);
        slot = &slots.back();
    }
    const size_t chunks = (size_t) kWideRows * kWideChunks * sizeof(double);
    const size_t state = ((size_t) kWideRows * sizeof(WideRow) + 255) / 256 * 256;
    if (slot->n_vocab < n_vocab) {
        size_t temp = 0;
        const size_t bytes = wide_set_bytes(n_vocab, temp);
        void* base = nullptr;
        if (bytes == 0 || stream_capturing(stream) || cudaMalloc(&base, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (slot->base != nullptr) retired.push_back(slot->base);
        slot->base = base;
        slot->n_vocab = n_vocab;
        slot->temp_bytes = temp;
    }
    char* b = (char*) slot->base;
    const size_t have = (size_t) kWideRows * slot->n_vocab * 4;
    out.keys_in = (unsigned*) b;
    out.ids_in = (int*) (b + have);
    out.terms = (double*) b;                 // row t's terms at t * n_vocab doubles: within keys_in and ids_in
    out.keys = (unsigned*) (b + 2 * have);
    out.ids = (int*) (b + 3 * have);
    out.part = (double*) (b + 4 * have);
    out.pre = (double*) (b + 4 * have + chunks);
    out.rows = (WideRow*) (b + 4 * have + 2 * chunks);
    out.temp = b + 4 * have + 2 * chunks + state;
    out.temp_bytes = slot->temp_bytes;
    out.temp_stride = slot->temp_bytes;
    for (int i = 0; i < kWideRows - 1; ++i) {
        out.side[i] = slot->side[i];
        out.join[i] = slot->join[i];
    }
    out.fork = slot->fork;
    out.done = slot->done;
    // after the last pass, which ran on another stream (in a capture: as an external event's wait node)
    const bool capturing = stream_capturing(stream);
    if (slot->last != nullptr && slot->last != stream &&
        cudaStreamWaitEvent((cudaStream_t) stream, slot->done, capturing ? cudaEventWaitExternal : 0) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    slot->last = stream;
    return true;
}

void sample_wide(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                 const SamplerParams& p, int k, int* out, const int* query, int n_query, float* qprob, void* stream) {
    WideBuffers w{};
    if (!wide_buffers(stream, n_vocab, w)) {
        xolotl::log::error("xolotl", "sample_tokens: no memory for a %d-entry list (top_k %d)", k, p.top_k);
        std::exit(1);
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    const int nb = (n_vocab + kWideBlockSpan - 1) / kWideBlockSpan;
    const bool hist = history != nullptr && history_len > 0 && p.penalty_last_n > 0;
    for (int t0 = 0; t0 < n_tokens; t0 += kWideRows) {
        const int R = n_tokens - t0 < kWideRows ? n_tokens - t0 : kWideRows;
        SamplerParams pr = p;
        if (p.row_offsets) pr.row_offsets = p.row_offsets + t0;
        else pr.counter = p.counter + (uint64_t) t0;   // row t0 + t draws Philox(seed, counter + t0 + t)
        if (p.row_seeds) pr.row_seeds = p.row_seeds + t0;
        if (p.row_counters) pr.row_counters = p.row_counters + t0;
        pr.n_drawn = p.n_drawn > t0 ? (p.n_drawn - t0) : 0;
        if (pr.n_drawn > 0) {
            pr.drafts = p.drafts + t0;
            pr.q_ids = p.q_ids + (size_t) t0 * p.q_n;
            pr.q_p = p.q_p + (size_t) t0 * p.q_n;
        }
        sampler_wide_keys_kernel<<<dim3((unsigned) nb, (unsigned) R), kWideKeyThreads, 0, cs>>>(
            logits + (size_t) t0 * n_vocab, n_vocab, hist ? history + (size_t) t0 * history_len : nullptr, history_len,
            pr, k, w.keys_in, w.ids_in, w.rows);
        // each row's sort on a stream of its own, joined before the terms
        if (R > 1 && cudaEventRecord(w.fork, cs) != cudaSuccess) {
            xolotl::log::error("xolotl", "sample_tokens sort: cannot fork the rows' sorts");
            std::exit(1);
        }
        for (int t = 0; t < R; ++t) {
            size_t temp = w.temp_bytes;
            const size_t o = (size_t) t * n_vocab;
            const cudaStream_t ss = t == 0 ? cs : w.side[t - 1];
            cudaError_t se = t == 0 ? cudaSuccess : cudaStreamWaitEvent(ss, w.fork, 0);
            if (se == cudaSuccess)
                se = cub::DeviceRadixSort::SortPairs(w.temp + (size_t) t * w.temp_stride, temp, w.keys_in + o, w.keys + o,
                                                     w.ids_in + o, w.ids + o, n_vocab, 0, 32, ss);
            if (se == cudaSuccess && t > 0) se = cudaEventRecord(w.join[t - 1], ss);
            if (se != cudaSuccess) {
                xolotl::log::error("xolotl", "sample_tokens sort: %s", cudaGetErrorString(se));
                std::exit(1);
            }
        }
        for (int t = 1; t < R; ++t)
            if (cudaStreamWaitEvent(cs, w.join[t - 1], 0) != cudaSuccess) {
                xolotl::log::error("xolotl", "sample_tokens sort: cannot join the rows' sorts");
                std::exit(1);
            }
        const dim3 grid(kWideChunks / 32, (unsigned) R), tgrid(kWideChunks / kWideTermChunks, (unsigned) R);
        if (p.top_p < 1.0f) {
            sampler_wide_terms_kernel<<<tgrid, kWideTermThreads, 0, cs>>>(w.keys, n_vocab, k, pr, 1, w.terms, w.part, w.rows);
            sampler_wide_scan_kernel<<<(unsigned) R, kWideChunks, 0, cs>>>(w.part, w.pre, 1, w.rows);
        }
        if (p.top_p < 1.0f || p.min_p > 0.0f)
            sampler_wide_search_kernel<<<grid, 32, 0, cs>>>(w.keys, w.ids, n_vocab, k, pr, 1, w.terms, w.pre, nullptr, 0,
                                                            w.rows);
        sampler_wide_terms_kernel<<<tgrid, kWideTermThreads, 0, cs>>>(w.keys, n_vocab, k, pr, 2, w.terms, w.part, w.rows);
        sampler_wide_scan_kernel<<<(unsigned) R, kWideChunks, 0, cs>>>(w.part, w.pre, 2, w.rows);
        // the query rows of this pass (row t0 + t asks for query[t0 + t])
        const int nq = n_query - t0 > 0 ? n_query - t0 : 0;
        sampler_wide_search_kernel<<<grid, 32, 0, cs>>>(w.keys, w.ids, n_vocab, k, pr, 2, w.terms, w.pre,
                                                        query != nullptr && nq > 0 ? query + t0 : nullptr, nq, w.rows);
        sampler_wide_out_kernel<<<1, 32, 0, cs>>>(w.keys, w.ids, n_vocab, R, w.terms, w.pre, w.rows, pr, t0, out,
                                                  qprob != nullptr ? n_query : 0, qprob);
    }
    if (cudaEventRecordWithFlags(w.done, cs, stream_capturing(stream) ? cudaEventRecordExternal : 0) != cudaSuccess) {
        xolotl::log::error("xolotl", "sample_tokens: cannot mark the wide pass done");
        std::exit(1);
    }
}


}  // namespace
}  // namespace xolotl::kernels
