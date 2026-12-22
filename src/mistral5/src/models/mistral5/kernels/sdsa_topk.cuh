// src/models/mistral5/kernels/sdsa_topk.cuh - fast 3-pass (11+11+10 bit) radix top-k stages with register caching for
// n <= 8192 and 4-elements/thread coalesced compaction (bit-exact with full 32-bit order_key radix select, lower-index
// tie break, ascending index output).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

constexpr int kTopThreads = 1024;
constexpr int kTopHistBins = 2048;       // 11 bits (passes 0 & 1); 1024 bins (10 bits) for pass 2
constexpr int kTopChunkKeys = 8192;      // 8192 floats = 8 floats/thread (single global read, register-cached)
constexpr int kTopChunkMinKeys = 32768;  // split into 2 stages once max_keys >= 32768
constexpr int kTopMaxChunks = 64;

__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

struct TopRadixShared {
    uint32_t hist[kTopHistBins];
    int32_t wsum[32];
    int32_t wt[32];
    uint32_t thr_bin;
    uint32_t need;
    uint32_t eq_total;
};

__device__ __forceinline__ void hist_add_warp(uint32_t* hist, bool valid, uint32_t bin, int lane) {
    const uint32_t k = valid ? bin : 0xffffffffu;
    const uint32_t m = __match_any_sync(0xffffffffu, k);
    if (valid && lane == (__ffs(m) - 1)) atomicAdd(&hist[bin], (uint32_t) __popc(m));
}

// Parallel reverse suffix scan over 2048 bins (2 bins/thread across 1024 threads).
__device__ __forceinline__ void find_thr_bin_2048(TopRadixShared& sm, uint32_t want) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int b0 = tid * 2, b1 = b0 + 1;
    const uint32_t c0 = sm.hist[b0], c1 = sm.hist[b1];
    uint32_t pair_above = c0 + c1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, pair_above, o);
        if (lane + o < 32) pair_above += y;
    }
    if (lane == 0) sm.wsum[warp] = (int32_t) pair_above;
    __syncthreads();
    uint32_t wv = (uint32_t) sm.wsum[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, wv, o);
        if (lane + o < 32) wv += y;
    }
    const uint32_t hi_val = __shfl_sync(0xffffffffu, wv, warp < 31 ? warp + 1 : 31);
    const uint32_t hi_warps = warp < 31 ? hi_val : 0u;
    const uint32_t above_b0 = pair_above + hi_warps;
    const uint32_t above_b1 = above_b0 - c0;
    const uint32_t strict_b1 = above_b1 - c1;
    if (above_b1 >= want && strict_b1 < want) {
        sm.thr_bin = (uint32_t) b1;
        sm.need = want - strict_b1;
        sm.eq_total = c1;
    } else if (above_b0 >= want && above_b1 < want) {
        sm.thr_bin = (uint32_t) b0;
        sm.need = want - above_b1;
        sm.eq_total = c0;
    }
    __syncthreads();
}

// Parallel reverse suffix scan over 1024 bins (1 bin/thread across 1024 threads).
__device__ __forceinline__ void find_thr_bin_1024(TopRadixShared& sm, uint32_t want) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const uint32_t c0 = sm.hist[tid];
    uint32_t above = c0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, above, o);
        if (lane + o < 32) above += y;
    }
    if (lane == 0) sm.wsum[warp] = (int32_t) above;
    __syncthreads();
    uint32_t wv = (uint32_t) sm.wsum[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, wv, o);
        if (lane + o < 32) wv += y;
    }
    const uint32_t hi_val = __shfl_sync(0xffffffffu, wv, warp < 31 ? warp + 1 : 31);
    const uint32_t hi_warps = warp < 31 ? hi_val : 0u;
    const uint32_t at_or_above = above + hi_warps;
    const uint32_t strict_above = at_or_above - c0;
    if (at_or_above >= want && strict_above < want) {
        sm.thr_bin = (uint32_t) tid;
        sm.need = want - strict_above;
        sm.eq_total = c0;
    }
    __syncthreads();
}

__device__ __forceinline__ int block_excl_scan(int32_t* scratch, int cnt, int& total) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    int inc = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += y;
    }
    if (lane == 31) scratch[warp] = inc;
    __syncthreads();
    int wv = scratch[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, wv, o);
        if (lane >= o) wv += y;
    }
    total = __shfl_sync(0xffffffffu, wv, 31);
    const int prev = __shfl_sync(0xffffffffu, wv, warp > 0 ? warp - 1 : 0);
    const int before = warp > 0 ? prev : 0;
    return before + (inc - cnt);
}

// Compact 4 contiguous elements [base_idx .. base_idx + 3] per thread in ascending order.
template <class Out>
__device__ __forceinline__ void emit_4x_ordered(TopRadixShared& sm, const uint32_t (&ks)[4], uint8_t vmask,
                                                int64_t base_idx, uint32_t thr, uint32_t mask, uint32_t want_ties,
                                                int& ties_taken, int& out_base, Out out) {
    uint8_t above_m = 0, tie_m = 0;
    int n_tie = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((vmask >> q) & 1u) {
            const uint32_t km = ks[q] & mask;
            if (km > thr) {
                above_m |= (uint8_t) (1u << q);
            } else if (km == thr) {
                tie_m |= (uint8_t) (1u << q);
                ++n_tie;
            }
        }
    }
    int all_t = 0;
    const int tie_off = block_excl_scan(sm.wt, n_tie, all_t);
    uint8_t keep_m = above_m;
    int t_cur = ties_taken + tie_off;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((tie_m >> q) & 1u) {
            if (t_cur < (int) want_ties) keep_m |= (uint8_t) (1u << q);
            ++t_cur;
        }
    }
    const int n_keep = __popc((unsigned) keep_m);
    int total_keep = 0;
    const int out_off = block_excl_scan(sm.wsum, n_keep, total_keep);
    int r_cur = out_base + out_off;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((keep_m >> q) & 1u) out(r_cur++, base_idx + q, ks[q]);
    }
    ties_taken += all_t;
    out_base += total_keep;
    __syncthreads();
}

// Single-read register-cached 11+11+10 bit top-k for n <= 8192 (8 floats/thread).
template <class Out>
__device__ void top_select_f32_reg8k_stage(TopRadixShared& sm, const float* __restrict__ s, int n, uint32_t take,
                                           Out out) {
    if (take == 0u) return;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    uint32_t rk0[4] = {0u, 0u, 0u, 0u}, rk1[4] = {0u, 0u, 0u, 0u};
    uint8_t vm0 = 0u, vm1 = 0u;
    const bool aligned16 = (((uintptr_t) s) & 15u) == 0u;
    const int base0 = tid << 2;
    const int base1 = (tid + kTopThreads) << 2;
    if (aligned16) {
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s);
        const int n4 = n >> 2;
        if (tid < n4) {
            const float4 fv = s4[tid];
            rk0[0] = order_key(fv.x); rk0[1] = order_key(fv.y); rk0[2] = order_key(fv.z); rk0[3] = order_key(fv.w);
            vm0 = 0xFu;
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                if (base0 + q < n) { rk0[q] = order_key(s[base0 + q]); vm0 |= (uint8_t) (1u << q); }
        }
        if (tid + kTopThreads < n4) {
            const float4 fv = s4[tid + kTopThreads];
            rk1[0] = order_key(fv.x); rk1[1] = order_key(fv.y); rk1[2] = order_key(fv.z); rk1[3] = order_key(fv.w);
            vm1 = 0xFu;
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                if (base1 + q < n) { rk1[q] = order_key(s[base1 + q]); vm1 |= (uint8_t) (1u << q); }
        }
    } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (base0 + q < n) { rk0[q] = order_key(s[base0 + q]); vm0 |= (uint8_t) (1u << q); }
            if (base1 + q < n) { rk1[q] = order_key(s[base1 + q]); vm1 |= (uint8_t) (1u << q); }
        }
    }

    sm.hist[tid] = 0u;
    sm.hist[tid + kTopThreads] = 0u;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const bool ok0 = ((vm0 >> q) & 1u) != 0u;
        hist_add_warp(sm.hist, ok0, ok0 ? (rk0[q] >> 21) : 0u, lane);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const bool ok1 = ((vm1 >> q) & 1u) != 0u;
        hist_add_warp(sm.hist, ok1, ok1 ? (rk1[q] >> 21) : 0u, lane);
    }
    __syncthreads();
    find_thr_bin_2048(sm, take);
    uint32_t pre = sm.thr_bin << 21;
    uint32_t mask = 0xFFE00000u;
    uint32_t want = sm.need;

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        sm.hist[tid + kTopThreads] = 0u;
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok0 = (((vm0 >> q) & 1u) != 0u) && ((rk0[q] & mask) == pre);
            hist_add_warp(sm.hist, ok0, ok0 ? ((rk0[q] >> 10) & 0x7FFu) : 0u, lane);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok1 = (((vm1 >> q) & 1u) != 0u) && ((rk1[q] & mask) == pre);
            hist_add_warp(sm.hist, ok1, ok1 ? ((rk1[q] >> 10) & 0x7FFu) : 0u, lane);
        }
        __syncthreads();
        find_thr_bin_2048(sm, want);
        pre |= sm.thr_bin << 10;
        mask |= 0x001FFC00u;
        want = sm.need;
    }

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok0 = (((vm0 >> q) & 1u) != 0u) && ((rk0[q] & mask) == pre);
            hist_add_warp(sm.hist, ok0, ok0 ? (rk0[q] & 0x3FFu) : 0u, lane);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok1 = (((vm1 >> q) & 1u) != 0u) && ((rk1[q] & mask) == pre);
            hist_add_warp(sm.hist, ok1, ok1 ? (rk1[q] & 0x3FFu) : 0u, lane);
        }
        __syncthreads();
        find_thr_bin_1024(sm, want);
        pre |= sm.thr_bin;
        mask = 0xFFFFFFFFu;
        want = sm.need;
    }

    int ties_taken = 0, out_base = 0;
    emit_4x_ordered(sm, rk0, vm0, base0, pre, mask, want, ties_taken, out_base, out);
    if (n > 4096) emit_4x_ordered(sm, rk1, vm1, base1, pre, mask, want, ties_taken, out_base, out);
}

// General 3-pass (11+11+10 bit) coalesced float4 top-k over arbitrary n scores s[0..n).
template <class Out>
__device__ void top_select_f32_stage(TopRadixShared& sm, const float* __restrict__ s, int64_t n, uint32_t take,
                                     Out out) {
    if (take == 0u) return;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const bool aligned16 = (((uintptr_t) s) & 15u) == 0u;
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s);
    const int64_t n4 = n >> 2;

    auto scan_hist = [&](uint32_t cur_mask, uint32_t cur_pre, int shift, uint32_t bmask) {
        for (int64_t c0 = 0; c0 < n; c0 += 4 * kTopThreads) {
            const int64_t i4 = (c0 >> 2) + tid;
            const int64_t bidx = i4 << 2;
            uint32_t ks[4] = {0u, 0u, 0u, 0u};
            uint8_t vm = 0u;
            if (aligned16 && i4 < n4) {
                const float4 fv = s4[i4];
                ks[0] = order_key(fv.x); ks[1] = order_key(fv.y); ks[2] = order_key(fv.z); ks[3] = order_key(fv.w);
                vm = 0xFu;
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    if (bidx + q < n) { ks[q] = order_key(s[bidx + q]); vm |= (uint8_t) (1u << q); }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const bool ok = (((vm >> q) & 1u) != 0u) && ((ks[q] & cur_mask) == cur_pre);
                hist_add_warp(sm.hist, ok, ok ? ((ks[q] >> shift) & bmask) : 0u, lane);
            }
        }
        __syncthreads();
    };

    sm.hist[tid] = 0u;
    sm.hist[tid + kTopThreads] = 0u;
    __syncthreads();
    scan_hist(0u, 0u, 21, 0x7FFu);
    find_thr_bin_2048(sm, take);
    uint32_t pre = sm.thr_bin << 21;
    uint32_t mask = 0xFFE00000u;
    uint32_t want = sm.need;

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        sm.hist[tid + kTopThreads] = 0u;
        __syncthreads();
        scan_hist(mask, pre, 10, 0x7FFu);
        find_thr_bin_2048(sm, want);
        pre |= sm.thr_bin << 10;
        mask |= 0x001FFC00u;
        want = sm.need;
    }

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        __syncthreads();
        scan_hist(mask, pre, 0, 0x3FFu);
        find_thr_bin_1024(sm, want);
        pre |= sm.thr_bin;
        mask = 0xFFFFFFFFu;
        want = sm.need;
    }

    int ties_taken = 0, out_base = 0;
    for (int64_t c0 = 0; c0 < n; c0 += 4 * kTopThreads) {
        const int64_t i4 = (c0 >> 2) + tid;
        const int64_t bidx = i4 << 2;
        uint32_t ks[4] = {0u, 0u, 0u, 0u};
        uint8_t vm = 0u;
        if (aligned16 && i4 < n4) {
            const float4 fv = s4[i4];
            ks[0] = order_key(fv.x); ks[1] = order_key(fv.y); ks[2] = order_key(fv.z); ks[3] = order_key(fv.w);
            vm = 0xFu;
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                if (bidx + q < n) { ks[q] = order_key(s[bidx + q]); vm |= (uint8_t) (1u << q); }
        }
        emit_4x_ordered(sm, ks, vm, bidx, pre, mask, want, ties_taken, out_base, out);
    }
}

// Fast 3-pass (11+11+10 bit) top-k over contiguous packed uint64_t candidates ((order_key << 32) | orig_pos).
// When chunk >= top_k, all valid entries are strictly contiguous in [0, total_valid).
template <class Out>
__device__ void top_select_cand_stage(TopRadixShared& sm, const uint64_t* __restrict__ cr, int64_t total_valid,
                                      uint32_t take, Out out) {
    if (take == 0u) return;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const ulonglong2* __restrict__ cr2 = reinterpret_cast<const ulonglong2*>(cr);
    const bool aligned16 = (((uintptr_t) cr) & 15u) == 0u;
    const int64_t n4 = total_valid >> 2;

    auto load4 = [&](int64_t i4, int64_t bidx, uint32_t (&ks)[4], uint8_t& vm) {
        if (aligned16 && i4 < n4) {
            const ulonglong2 a = cr2[2 * i4];
            const ulonglong2 b = cr2[2 * i4 + 1];
            ks[0] = (uint32_t) (a.x >> 32);
            ks[1] = (uint32_t) (a.y >> 32);
            ks[2] = (uint32_t) (b.x >> 32);
            ks[3] = (uint32_t) (b.y >> 32);
            vm = 0xFu;
        } else {
            vm = 0u;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (bidx + q < total_valid) {
                    ks[q] = (uint32_t) (cr[bidx + q] >> 32);
                    vm |= (uint8_t) (1u << q);
                } else {
                    ks[q] = 0u;
                }
            }
        }
    };

    auto scan_hist = [&](uint32_t cur_mask, uint32_t cur_pre, int shift, uint32_t bmask) {
        for (int64_t c0 = 0; c0 < total_valid; c0 += 4 * kTopThreads) {
            const int64_t i4 = (c0 >> 2) + tid;
            const int64_t bidx = i4 << 2;
            uint32_t ks[4];
            uint8_t vm = 0u;
            load4(i4, bidx, ks, vm);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const bool ok = (((vm >> q) & 1u) != 0u) && ((ks[q] & cur_mask) == cur_pre);
                hist_add_warp(sm.hist, ok, ok ? ((ks[q] >> shift) & bmask) : 0u, lane);
            }
        }
        __syncthreads();
    };

    sm.hist[tid] = 0u;
    sm.hist[tid + kTopThreads] = 0u;
    __syncthreads();
    scan_hist(0u, 0u, 21, 0x7FFu);
    find_thr_bin_2048(sm, take);
    uint32_t pre = sm.thr_bin << 21;
    uint32_t mask = 0xFFE00000u;
    uint32_t want = sm.need;

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        sm.hist[tid + kTopThreads] = 0u;
        __syncthreads();
        scan_hist(mask, pre, 10, 0x7FFu);
        find_thr_bin_2048(sm, want);
        pre |= sm.thr_bin << 10;
        mask |= 0x001FFC00u;
        want = sm.need;
    }

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        __syncthreads();
        scan_hist(mask, pre, 0, 0x3FFu);
        find_thr_bin_1024(sm, want);
        pre |= sm.thr_bin;
        mask = 0xFFFFFFFFu;
        want = sm.need;
    }

    int ties_taken = 0, out_base = 0;
    for (int64_t c0 = 0; c0 < total_valid; c0 += 4 * kTopThreads) {
        const int64_t i4 = (c0 >> 2) + tid;
        const int64_t bidx = i4 << 2;
        uint32_t ks[4];
        uint8_t vm = 0u;
        load4(i4, bidx, ks, vm);
        emit_4x_ordered(sm, ks, vm, bidx, pre, mask, want, ties_taken, out_base, out);
    }
}

}  // namespace
}  // namespace basalt::models::mistral5
