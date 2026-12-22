// src/models/deepseek41/kernels/attn_index_topk.cuh - the top-k kernels of attn_index.cu: the single-block radix top-k
// and the multi-block select (begin, passes, mask, final).
// Structure and numerics follow build_attention41 of the llama.cpp DeepSeek-V4.1 support (src/models/deepseek41.cpp).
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
#pragma once

#include "attn_index_common.cuh"
#include "attn_index_score.cuh"

#include "xolotl/models/deepseek41/attn_index.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cstddef>
#include <cstdint>

namespace xolotl::models::deepseek41 {
namespace {

// ---- top-k ----------------------------------------------------------------------------------------------------

constexpr int kScoreBlocks = 1360;   // score blocks per token; each walks the row groups beyond the grid
constexpr int kTopkThreads = 1024;
constexpr int kTopkMax = 2048;

__device__ __forceinline__ uint32_t order_key(float f) {
    if (f == 0.f) f = 0.f;  // -0 and +0 tie
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exclusive scan of a 0/1 flag over the block; `total` is the block sum. wsum >= 32 ints.
__device__ int block_scan(int flag, int& total, int* wsum) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const uint32_t b = __ballot_sync(0xffffffffu, flag);
    const int rank = __popc(b & ((1u << lane) - 1u));
    __syncthreads();
    if (lane == 0) wsum[warp] = __popc(b);
    __syncthreads();
    int base = 0, tot = 0;
    for (int i = 0; i < nw; ++i) {
        if (i < warp) base += wsum[i];
        tot += wsum[i];
    }
    total = tot;
    return base + rank;
}

// Stage: one token's top-k from one block over its first n scores s[0..n). Keeps the K highest finite scores (ties to
// the lower index), sorted by index ascending, and pads out[0..out_ld) with -1; *out_n gets the count. A score of
// -inf is never kept. Uses 2-pass coalesced float4 scans with 11-bit (2048-bin) histogram + smem compaction.
__device__ void topk_block_impl(const float* __restrict__ s, int n, int K, int32_t* __restrict__ out, int out_ld,
                                int32_t* __restrict__ out_n, const int32_t* __restrict__ cids = nullptr,
                                int block_size = 1) {
    constexpr int kHistBins = 2048;  // top 11 bits of order_key (shift 21)
    __shared__ uint32_t hist[kHistBins];
    __shared__ int ids[kTopkMax];
    __shared__ uint32_t eq_keys[kTopkMax];
    __shared__ int eq_ids[kTopkMax];
    __shared__ int wsum[32];
    __shared__ uint32_t s_prefix;
    __shared__ int s_nvalid, s_thr_bin, s_need, s_gt_cnt, s_eq_cnt, s_base;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int i = tid; i < kHistBins; i += kTopkThreads) hist[i] = 0;
    __syncthreads();

    const int misalign = (int) ((((uintptr_t) s) >> 2) & 3u);
    const int head = min(n, (4 - misalign) & 3);
    const int n4 = (n - head) >> 2;
    const int tail_start = head + (n4 << 2);
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s + head);

    auto hist_add_warp = [&](bool valid, uint32_t bin) {
        const uint32_t key = valid ? bin : 0xffffffffu;
        const uint32_t m = __match_any_sync(0xffffffffu, key);
        if (valid && lane == (__ffs(m) - 1)) atomicAdd(&hist[bin], (uint32_t) __popc(m));
    };

    // Pass 1: coalesced float4 scan -> count valid rows + 11-bit coarse histogram.
    int local_valid = 0;
    if (tid < head) {
        const float v = s[tid];
        if (v > -INFINITY) {
            ++local_valid;
            atomicAdd(&hist[order_key(v) >> 21], 1u);
        }
    }
    for (int base = 0; base < n4; base += kTopkThreads) {
        const int i4 = base + tid;
        const bool in_b = i4 < n4;
        float4 fv = in_b ? s4[i4] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok = in_b && (vals[q] > -INFINITY);
            if (ok) ++local_valid;
            hist_add_warp(ok, ok ? (order_key(vals[q]) >> 21) : 0u);
        }
    }
    if (tid < (n - tail_start)) {
        const float v = s[tail_start + tid];
        if (v > -INFINITY) {
            ++local_valid;
            atomicAdd(&hist[order_key(v) >> 21], 1u);
        }
    }

    // Block-sum local_valid -> s_nvalid.
    int lv = local_valid;
#pragma unroll
    for (int o = 16; o; o >>= 1) lv += __shfl_xor_sync(0xffffffffu, lv, o);
    if (lane == 0) wsum[warp] = lv;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int w = 0; w < 32; ++w) tot += wsum[w];
        s_nvalid = tot;
        s_gt_cnt = 0;
        s_eq_cnt = 0;
        s_base = 0;
        s_thr_bin = 0;
        s_need = K;
    }
    __syncthreads();

    const int nvalid = s_nvalid;
    const bool all = nvalid <= K;
    if (!all) {
        // Parallel reverse suffix scan over 2048 bins (2 bins/thread).
        const int b0 = tid * 2, b1 = b0 + 1;
        const int c0 = (int) hist[b0], c1 = (int) hist[b1];
        int pair_above = c0 + c1;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_down_sync(0xffffffffu, pair_above, o);
            if (lane + o < 32) pair_above += y;
        }
        if (lane == 0) wsum[warp] = pair_above;
        __syncthreads();
        int hi_warps = 0;
#pragma unroll
        for (int w = 0; w < 32; ++w) {
            if (w > warp) hi_warps += wsum[w];
        }
        const int above_b0 = pair_above + hi_warps;
        const int above_b1 = above_b0 - c0;
        const int strict_b1 = above_b1 - c1;
        if (above_b1 >= K && strict_b1 < K) {
            s_thr_bin = b1;
            s_need = K - strict_b1;
        } else if (above_b0 >= K && above_b1 < K) {
            s_thr_bin = b0;
            s_need = K - above_b1;
        }
        __syncthreads();
    }

    const uint32_t thr_bin = (uint32_t) s_thr_bin;

    // Pass 2: coalesced float4 compaction of strictly-above (> thr_bin) and boundary (== thr_bin) entries.
    auto emit_val = [&](float v, int idx) {
        if (!(v > -INFINITY)) return;
        if (all) {
            const int p = atomicAdd(&s_gt_cnt, 1);
            if (p < kTopkMax) ids[p] = idx;
            return;
        }
        const uint32_t key = order_key(v);
        const uint32_t bin = key >> 21;
        if (bin > thr_bin) {
            const int p = atomicAdd(&s_gt_cnt, 1);
            if (p < kTopkMax) ids[p] = idx;
        } else if (bin == thr_bin) {
            const int p = atomicAdd(&s_eq_cnt, 1);
            if (p < kTopkMax) {
                eq_keys[p] = key;
                eq_ids[p] = idx;
            }
        }
    };

    if (tid < head) emit_val(s[tid], tid);
    for (int i4 = tid; i4 < n4; i4 += kTopkThreads) {
        const float4 fv = s4[i4];
        const int idx0 = head + (i4 << 2);
        emit_val(fv.x, idx0);
        emit_val(fv.y, idx0 + 1);
        emit_val(fv.z, idx0 + 2);
        emit_val(fv.w, idx0 + 3);
    }
    if (tid < (n - tail_start)) emit_val(s[tail_start + tid], tail_start + tid);
    __syncthreads();

    int cnt = s_gt_cnt;
    if (!all) {
        const int need_in_bin = s_need;
        const int eq_cnt = s_eq_cnt;
        if (eq_cnt <= kTopkMax) {
            if (eq_cnt > need_in_bin) {
                // Bitonic sort (eq_keys, eq_ids) by descending key, ascending id.
                int N = 1;
                while (N < eq_cnt) N <<= 1;
                for (int i = eq_cnt + tid; i < N; i += kTopkThreads) {
                    eq_keys[i] = 0u;
                    eq_ids[i] = INT32_MAX;
                }
                __syncthreads();
                for (int k = 2; k <= N; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        for (int i = tid; i < N; i += kTopkThreads) {
                            const int ix = i ^ j;
                            if (ix > i) {
                                const bool up = (i & k) == 0;
                                const uint32_t ka = eq_keys[i], kb = eq_keys[ix];
                                const int ia = eq_ids[i], ib = eq_ids[ix];
                                const bool a_worse = (ka < kb) || (ka == kb && ia > ib);
                                if (a_worse == up) {
                                    eq_keys[i] = kb; eq_keys[ix] = ka;
                                    eq_ids[i] = ib; eq_ids[ix] = ia;
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }
            const int take = min(eq_cnt, need_in_bin);
            for (int i = tid; i < take; i += kTopkThreads) ids[cnt + i] = eq_ids[i];
            cnt += take;
            __syncthreads();
        } else {
            // Rare fallback (>2048 entries fell in the exact same 11-bit bin): refine remaining 21 bits (3 x 7-bit passes).
            if (tid == 0) s_prefix = thr_bin << 21;
            __syncthreads();
            for (int pass = 0; pass < 3; ++pass) {
                const int shift = 14 - 7 * pass;
                if (tid < 128) hist[tid] = 0;
                __syncthreads();
                const uint32_t prefix = s_prefix;
                for (int i = tid; i < n; i += kTopkThreads) {
                    const float v = s[i];
                    if (!(v > -INFINITY)) continue;
                    const uint32_t key = order_key(v);
                    if ((key >> (shift + 7)) == (prefix >> (shift + 7))) atomicAdd(&hist[(key >> shift) & 127u], 1u);
                }
                __syncthreads();
                if (tid == 0) {
                    int need = s_need, cum = 0, sel = 0;
                    for (int b = 127; b >= 0; --b) {
                        if (cum + (int) hist[b] >= need) { sel = b; break; }
                        cum += (int) hist[b];
                    }
                    s_need = need - cum;
                    s_prefix = prefix | ((uint32_t) sel << shift);
                }
                __syncthreads();
            }
            const uint32_t thr = s_prefix;
            const int need_eq = s_need;
            for (int i0 = 0; i0 < n; i0 += kTopkThreads) {
                const int i = i0 + tid;
                const bool ok = i < n && s[i] > -INFINITY && (order_key(s[i]) >> 21) == thr_bin && order_key(s[i]) > thr;
                int tot;
                const int r = block_scan(ok ? 1 : 0, tot, wsum);
                if (ok) ids[s_gt_cnt + r] = i;
                __syncthreads();
                if (tid == 0) s_gt_cnt += tot;
                __syncthreads();
            }
            for (int i0 = 0; i0 < n && s_base < need_eq; i0 += kTopkThreads) {
                const int i = i0 + tid;
                const bool eq = i < n && s[i] > -INFINITY && order_key(s[i]) == thr;
                int tot;
                const int r = block_scan(eq ? 1 : 0, tot, wsum);
                if (eq && s_base + r < need_eq) ids[s_gt_cnt + s_base + r] = i;
                __syncthreads();
                if (tid == 0) s_base += min(tot, need_eq - s_base);
                __syncthreads();
            }
            if (tid == 0) s_gt_cnt += s_base;
            __syncthreads();
            cnt = s_gt_cnt;
        }
    }

    if (cids) {
        for (int i = tid; i < cnt; i += kTopkThreads) {
            const int ci = ids[i];
            ids[i] = cids[ci / block_size] * block_size + (ci % block_size);
        }
        __syncthreads();
    }

    // Bitonic sort ids[0..cnt) ascending by index.
    int N = 1;
    while (N < cnt) N <<= 1;
    for (int i = cnt + tid; i < N; i += kTopkThreads) ids[i] = INT32_MAX;
    __syncthreads();
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < N; i += kTopkThreads) {
                const int ix = i ^ j;
                if (ix > i) {
                    const bool up = (i & k) == 0;
                    const int a = ids[i], b = ids[ix];
                    if ((a > b) == up) { ids[i] = b; ids[ix] = a; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < out_ld; i += kTopkThreads) out[i] = i < cnt ? ids[i] : -1;
    if (tid == 0) *out_n = cnt;
}

__device__ void topk_block(const float* __restrict__ s, int n, int K, int32_t* __restrict__ out, int out_ld,
                           int32_t* __restrict__ out_n) {
    topk_block_impl(s, n, K, out, out_ld, out_n);
}

// One block per token: topk_block over the rows the call's last position sees (all of n without `pos`).
__global__ void __launch_bounds__(kTopkThreads) topk_kernel(const float* __restrict__ scores, int n, int K,
                                                            int32_t* __restrict__ out, int out_ld,
                                                            int32_t* __restrict__ out_n, const int32_t* __restrict__ pos,
                                                            int ratio, int block_size) {
    const int t = blockIdx.x;
    const float* s = scores + (size_t) t * n;   // rows are n apart; the call may see fewer
    if (pos) {
        n = eff_rows(pos, gridDim.x, ratio, n * (block_size ? block_size : 1));
        if (block_size) n = (n + block_size - 1) / block_size;
    }
    topk_block(s, n, K, out + (size_t) t * out_ld, out_ld, out_n + t);
}

// Level-2 compact top-k: reads compact scores[t * n_comp + 0..n_cand) and maps winning indices back to row IDs.
__global__ void __launch_bounds__(kTopkThreads) topk_l2_kernel(
    const float* __restrict__ scores, int n_comp, int K, int32_t* __restrict__ out, int out_ld,
    int32_t* __restrict__ out_n, const int32_t* __restrict__ pos, int ratio, int block_size,
    const int32_t* __restrict__ cand_ids, const int32_t* __restrict__ cand_n) {
    const int t = blockIdx.x;
    const int nv = (pos[t] + 1) / ratio;
    const int n_blk = (n_comp + block_size - 1) / block_size;
    const int cn = cand_n[t];
    const float* s = scores + (size_t) t * n_comp;
    const bool all_blks = cn >= n_blk;
    topk_block_impl(s, all_blks ? min(nv, n_comp) : (cn * block_size), K,
                    out + (size_t) t * out_ld, out_ld, out_n + t,
                    all_blks ? nullptr : (cand_ids + (size_t) t * kMaxCandBlocks), block_size);
}


// ---- top-k of each token over many blocks ----------------------------------------------------------------------
//
// Stage: the same list as topk_block (the K highest finite scores, ties to the lower index, by index ascending, -1
// after them) from one block of kOneThreads, faster: the four 8-bit passes count in a histogram per warp, so no warp
// waits on another's atomics; a scan of the 256 counts picks each pass's bin as topk_block's walk from the top does; then
// each thread lists its own run of rows in index order, placed by a scan of the runs' counts, so the list needs no sort.
constexpr int kOneThreads = 1024;
constexpr int kOneWarps = kOneThreads / 32;
static_assert(kOneThreads == kTopkThreads, "select_begin_kernel runs topk_one with kTopkThreads");

// Exclusive scan of `v` over the block in thread order; `total` gets the sum. ws >= kOneWarps ints.
__device__ __forceinline__ int one_scan(int v, int& total, int* ws) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    __syncthreads();
    if (lane == 31) ws[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < kOneWarps ? ws[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += y;
        }
        if (lane < kOneWarps) ws[lane] = w;
    }
    __syncthreads();
    total = ws[kOneWarps - 1];
    return (warp ? ws[warp - 1] : 0) + x - v;
}

// A pass's bin from its 256 counts, a thread a bin (c: bin threadIdx.x's count, 0 past bin 255): the highest bin whose
// count from the top reaches `need` (the bins up to it all reach it); its thread adds it to the prefix at `shift` and
// leaves the rows still needed within it. With none, the walk from the top ends at bin 0 having counted every bin.
// Returns the sum of the counts in every thread. ws: 8 ints.
__device__ __forceinline__ int pick_bin(int c, int need, uint32_t prefix, int shift, uint32_t& s_prefix, int& s_need,
                                        int* ws) {
    const int b = threadIdx.x, lane = b & 31, warp = b >> 5;
    int above = c;
    if (b < 256) {
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_down_sync(0xffffffffu, above, o);
            if (lane + o < 32) above += y;
        }
        if (lane == 0) ws[warp] = above;
    }
    __syncthreads();
    int total = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (b < 256 && w > warp) above += ws[w];
        total += ws[w];
    }
    const int n_hit = __syncthreads_count(b < 256 && above >= need);
    if (b < 256 && (n_hit == 0 ? b == 0 : b == n_hit - 1)) {
        s_prefix = prefix | ((uint32_t) (n_hit == 0 ? 0 : b) << shift);
        s_need = need - (n_hit == 0 ? above : above - c);
    }
    __syncthreads();
    return total;
}

__device__ void topk_one(const float* __restrict__ s, int n, int K, int32_t* __restrict__ out, int out_ld,
                         int32_t* __restrict__ out_n) {
    __shared__ uint32_t wh[kOneWarps][256];
    __shared__ int ws[kOneWarps];
    __shared__ uint32_t s_prefix;
    __shared__ int s_need, s_all, s_cnt;
    const int warp = threadIdx.x >> 5;
    if (threadIdx.x == 0) {
        s_prefix = 0;
        s_need = K;
        s_all = 0;
    }
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int i = threadIdx.x; i < kOneWarps * 256; i += kOneThreads) (&wh[0][0])[i] = 0;
        __syncthreads();
        if (s_all) break;
        const uint32_t prefix = s_prefix;
#pragma unroll 4
        for (int i = threadIdx.x; i < n; i += kOneThreads) {
            const float v = s[i];
            if (!(v > -INFINITY)) continue;
            const uint32_t key = order_key(v);
            if (pass == 0 || (key >> (shift + 8)) == (prefix >> (shift + 8))) atomicAdd(&wh[warp][(key >> shift) & 255], 1u);
        }
        __syncthreads();
        // bin b's count: the warps' histograms summed
        int c = 0;
        if (threadIdx.x < 256)
            for (int w = 0; w < kOneWarps; ++w) c += (int) wh[w][threadIdx.x];
        const int rows = pick_bin(c, s_need, prefix, shift, s_prefix, s_need, ws);
        // pass 0 counted every valid row: all of them are kept when they are at most K
        if (pass == 0 && threadIdx.x == 0 && rows <= K) s_all = 1;
    }
    const bool all = s_all != 0;
    const uint32_t thr = s_prefix;
    const int need_eq = all ? 0 : s_need;
    // each thread's run of rows: its rows above the threshold (every valid one when all are kept) and equal to it
    const int run = (n + kOneThreads - 1) / kOneThreads;
    const int r0 = min(n, (int) threadIdx.x * run), r1 = min(n, r0 + run);
    int gt = 0, eq = 0;
#pragma unroll 4
    for (int i = r0; i < r1; ++i) {
        const float v = s[i];
        if (!(v > -INFINITY)) continue;
        const uint32_t key = order_key(v);
        if (all || key > thr) ++gt;
        else if (key == thr) ++eq;
    }
    int gt_total, eq_total;
    const int gt_before = one_scan(gt, gt_total, ws);
    const int eq_before = one_scan(eq, eq_total, ws);
    int o = gt_before + min(eq_before, need_eq), r = eq_before;
#pragma unroll 4
    for (int i = r0; i < r1; ++i) {
        const float v = s[i];
        if (!(v > -INFINITY)) continue;
        const uint32_t key = order_key(v);
        if (all || key > thr) out[o++] = i;
        else if (key == thr) {
            if (r < need_eq) out[o++] = i;
            ++r;
        }
    }
    if (threadIdx.x == 0) s_cnt = gt_total + min(eq_total, need_eq);
    __syncthreads();
    const int cnt = s_cnt;
    for (int i = cnt + threadIdx.x; i < out_ld; i += kOneThreads) out[i] = -1;
    if (threadIdx.x == 0) *out_n = cnt;
}

// The same result as topk_kernel, which walks every row from one block. Each pass narrows the threshold by one byte of the
// order key over all the blocks: a pass reads the previous pass's histogram, so every block picks the same prefix. A mask
// then marks the rows above the threshold and those equal to it, and one block lists them in row order. The grid's y is
// the token: each token has its scores, its position, its state and its row bits, and its result does not depend on the
// others. A token that sees few rows takes its list from one block in the first launch, as topk_kernel would, and the
// launches after it return at once for that token: the passes cost more than the walk there.

constexpr int kSelThreads = 256;     // rows per group
constexpr int kSelOneBlock = 12288;  // a token with at most this many rows gets its list from one block (topk_one)
constexpr int kSelBlocks = 128;      // the passes' grid; each block walks the groups beyond the grid
constexpr int kSelGroups = 2052;     // groups the final block can list: each of them keeps a row

struct SelState {
    uint32_t hist[4][256];
    uint32_t prefix[4];
    int32_t need[4];
    uint32_t thr;
    int32_t need_eq;
    int32_t all;
};

__device__ __forceinline__ int sel_rows(int n, const int32_t* pos, int ratio, int block_size) {
    const int rows = min(n * (block_size ? block_size : 1), (pos[0] + 1) / ratio);
    return block_size ? (rows + block_size - 1) / block_size : rows;
}

// token blockIdx.y's state: the regions follow each other `stride` bytes apart
__device__ __forceinline__ SelState* sel_state(SelState* st, size_t stride) {
    return reinterpret_cast<SelState*>(reinterpret_cast<char*>(st) + stride * blockIdx.y);
}

// A token with few rows gets its list here and the passes leave it alone; otherwise its histograms start at zero.
__global__ void __launch_bounds__(kTopkThreads) select_begin_kernel(const float* __restrict__ s, int n, int K,
                                                                    int32_t* __restrict__ out, int out_ld,
                                                                    int32_t* __restrict__ out_n,
                                                                    const int32_t* __restrict__ pos, int ratio,
                                                                    int block_size, SelState* st, size_t stride) {
    const int rows = sel_rows(n, pos + blockIdx.y, ratio, block_size);
    if (rows <= kSelOneBlock) {
        topk_one(s + (size_t) n * blockIdx.y, rows, K, out + (size_t) out_ld * blockIdx.y, out_ld, out_n + blockIdx.y);
        return;
    }
    st = sel_state(st, stride);
    for (int i = threadIdx.x; i < 4 * 256; i += blockDim.x) st->hist[i / 256][i % 256] = 0;
}

// The prefix and the rows still needed after pass `done`, from its histogram: the same in every block. Returns the
// histogram's total.
static_assert(kSelThreads == 256, "sel_pick takes a thread a bin");
__device__ __forceinline__ int sel_pick(SelState* st, int done, int K, uint32_t& s_prefix, int& s_need) {
    __shared__ int ws[8];
    return pick_bin((int) st->hist[done][threadIdx.x], done ? st->need[done] : K, done ? st->prefix[done] : 0u,
                    24 - 8 * done, s_prefix, s_need, ws);
}

__global__ void __launch_bounds__(kSelThreads) select_pass_kernel(const float* __restrict__ s, int n, int K,
                                                                  const int32_t* __restrict__ pos, int ratio, int block_size,
                                                                  int pass, SelState* st, size_t stride) {
    // a histogram per warp: no warp waits on another's atomics
    __shared__ uint32_t wh[kSelThreads / 32][256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_need;
    s += (size_t) n * blockIdx.y;
    pos += blockIdx.y;
    st = sel_state(st, stride);
    n = sel_rows(n, pos, ratio, block_size);
    if (n <= kSelOneBlock || blockIdx.x * kSelThreads >= n) return;
    if (threadIdx.x == 0) { s_prefix = 0; s_need = K; }
    if (pass > 0) {
        const int rows = sel_pick(st, pass - 1, K, s_prefix, s_need);
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            st->prefix[pass] = s_prefix;
            st->need[pass] = s_need;
            // pass 0 counted every valid row: all of them are kept when they are at most K
            if (pass == 1) st->all = rows <= K;
        }
    }
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int w = 0; w < kSelThreads / 32; ++w) wh[w][threadIdx.x] = 0;
    __syncthreads();
    const uint32_t prefix = s_prefix;
    const int shift = 24 - 8 * pass;
    for (int base = blockIdx.x * kSelThreads; base < n; base += gridDim.x * kSelThreads) {
        const int j = base + threadIdx.x;
        if (j >= n || !(s[j] > -INFINITY)) continue;
        const uint32_t key = order_key(s[j]);
        if (pass == 0 || (key >> (shift + 8)) == (prefix >> (shift + 8))) atomicAdd(&wh[warp][(key >> shift) & 255], 1u);
    }
    __syncthreads();
    uint32_t h = 0;
#pragma unroll
    for (int w = 0; w < kSelThreads / 32; ++w) h += wh[w][threadIdx.x];
    if (h) atomicAdd(&st->hist[pass][threadIdx.x], h);
}

// Row bits per group: above the threshold in `gt`, equal to it in `eq`; `gc` counts both.
__global__ void __launch_bounds__(kSelThreads) select_mask_kernel(const float* __restrict__ s, int n, int K,
                                                                  const int32_t* __restrict__ pos, int ratio, int block_size,
                                                                  SelState* st, size_t stride) {
    __shared__ uint32_t w_gt[8], w_eq[8];
    __shared__ uint32_t s_thr;
    __shared__ int s_need;
    const size_t groups = (size_t) (n + kSelThreads - 1) / kSelThreads + 1;
    s += (size_t) n * blockIdx.y;
    pos += blockIdx.y;
    st = sel_state(st, stride);
    uint32_t* gt = reinterpret_cast<uint32_t*>(st + 1);
    uint32_t* eq = gt + groups * 8;
    uint32_t* gc = eq + groups * 8;
    n = sel_rows(n, pos, ratio, block_size);
    if (n <= kSelOneBlock || blockIdx.x * kSelThreads >= n) return;
    sel_pick(st, 3, K, s_thr, s_need);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        st->thr = s_thr;
        st->need_eq = s_need;
    }
    const uint32_t thr = s_thr;
    const bool all = st->all != 0;   // set by pass 1
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int base = blockIdx.x * kSelThreads; base < n; base += gridDim.x * kSelThreads) {
        const int j = base + threadIdx.x;
        const bool valid = j < n && s[j] > -INFINITY;
        const uint32_t key = valid ? order_key(s[j]) : 0u;
        const uint32_t bg = __ballot_sync(0xffffffffu, valid && (all || key > thr));
        const uint32_t be = __ballot_sync(0xffffffffu, valid && !all && key == thr);
        const int g = base / kSelThreads;
        if (lane == 0) {
            gt[(size_t) g * 8 + warp] = bg;
            eq[(size_t) g * 8 + warp] = be;
            w_gt[warp] = __popc(bg);
            w_eq[warp] = __popc(be);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t a = 0, b = 0;
            for (int w = 0; w < 8; ++w) { a += w_gt[w]; b += w_eq[w]; }
            gc[(size_t) g * 2] = a;
            gc[(size_t) g * 2 + 1] = b;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kTopkThreads) select_final_kernel(int n, int32_t* __restrict__ out, int out_ld,
                                                                    int32_t* __restrict__ out_n, const int32_t* __restrict__ pos,
                                                                    int ratio, int block_size, SelState* st, size_t stride) {
    __shared__ int list[kSelGroups], cgt[kSelGroups], ceq[kSelGroups], at[kSelGroups];
    __shared__ int wsum[32];
    __shared__ int s_cnt, s_total, s_left;
    const size_t groups = (size_t) (n + kSelThreads - 1) / kSelThreads + 1;
    out += (size_t) out_ld * blockIdx.y;
    out_n += blockIdx.y;
    pos += blockIdx.y;
    st = sel_state(st, stride);
    const uint32_t* gt = reinterpret_cast<const uint32_t*>(st + 1);
    const uint32_t* eq = gt + groups * 8;
    const uint32_t* gc = eq + groups * 8;
    n = sel_rows(n, pos, ratio, block_size);
    if (n <= kSelOneBlock) return;
    const int ng = (n + kSelThreads - 1) / kSelThreads;
    if (threadIdx.x == 0) { s_cnt = 0; s_total = 0; s_left = st->all ? 0 : st->need_eq; }
    __syncthreads();
    for (int i0 = 0; i0 < ng; i0 += blockDim.x) {
        const int g = i0 + threadIdx.x;
        const int a = g < ng ? (int) gc[(size_t) g * 2] : 0, b = g < ng ? (int) gc[(size_t) g * 2 + 1] : 0;
        // a group with equal rows counts only while lower groups cannot have supplied all of them
        int tot_eq;
        const int eq_before = block_scan(b != 0 ? 1 : 0, tot_eq, wsum);
        const bool ok = a != 0 || (b != 0 && eq_before < s_left);
        int tot;
        const int r = block_scan(ok ? 1 : 0, tot, wsum);
        if (ok) {
            list[s_cnt + r] = g;
            cgt[s_cnt + r] = a;
            ceq[s_cnt + r] = b;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            s_cnt += tot;
            s_left = max(0, s_left - tot_eq);
        }
        __syncthreads();
    }
    // the equals kept are the lowest rows: before group i, the equals counted so far (E) keep min(E, need) of them; each
    // thread walks its own run of groups, placed by scans of the runs' counts
    {
        const int need0 = st->all ? 0 : st->need_eq, cnt = s_cnt;
        const int run = (cnt + kTopkThreads - 1) / kTopkThreads;
        const int i0 = min(cnt, (int) threadIdx.x * run), i1 = min(cnt, i0 + run);
        int g = 0, e = 0;
        for (int i = i0; i < i1; ++i) {
            g += cgt[i];
            e += ceq[i];
        }
        int g_tot, e_tot;
        int G = one_scan(g, g_tot, wsum), E = one_scan(e, e_tot, wsum);
        for (int i = i0; i < i1; ++i) {
            const int take = min(ceq[i], max(0, need0 - E));
            at[i] = G + min(E, need0);
            G += cgt[i];
            E += ceq[i];
            ceq[i] = take;
        }
        if (threadIdx.x == 0) s_total = g_tot + min(e_tot, need0);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < s_cnt; i += blockDim.x) {
        const int g = list[i];
        int k = at[i], left = ceq[i];
        for (int w = 0; w < 8; ++w) {
            uint32_t m = gt[(size_t) g * 8 + w];
            uint32_t be = eq[(size_t) g * 8 + w];
            while (be != 0 && left > 0) {
                m |= be & (~be + 1u);
                be &= be - 1u;
                --left;
            }
            while (m != 0) {
                out[k++] = g * kSelThreads + w * 32 + __ffs(m) - 1;
                m &= m - 1u;
            }
        }
    }
    for (int i = threadIdx.x; i < out_ld; i += blockDim.x)
        if (i >= s_total) out[i] = -1;
    if (threadIdx.x == 0) out_n[0] = s_total;
}

}  // namespace
}  // namespace xolotl::models::deepseek41
