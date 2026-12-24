// src/models/qwen4exp/kernels/qsa_select_cluster.cuh - the decode top-k of qsa_select.cu on a thread-block
// cluster (SEL_CLUSTER: code only for targets with clusters, a trap elsewhere).
#pragma once

#include "qsa_select_common.cuh"

#include "xolotl/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace xolotl::kernels {
namespace {
// ---- the decode top-k on a thread-block cluster (needs thread-block clusters).  One CTA per query (block_topk_reg_kernel, or
// block_topk_kernel above 33,792 blocks: a --max-context over ~135K) makes four radix passes and two scans over up to
// 65,538 blocks on ONE SM while the rest of the GPU idles - a decode window has 1-5 queries.  Here a cluster of CL_N
// CTAs shares a query: CTA r takes the blocks [r * per, (r + 1) * per), builds the digit
// histogram of their keys, and the CTAs total the histograms by a reduce-scatter in distributed shared memory (below), so all
// of them take the same digit. The emit pass needs each CTA's cells above / at the threshold: sent the same way, then
// each CTA offsets its own by the ranks before it.
// The one-CTA kernels' digit search is serial too: one thread over 256 bins per pass.
//
// IDENTICAL IDS, by construction rather than by luck: the threshold thr (the width-th largest key, cells counted with
// their weights) and `above` (cells with a larger key) are pure functions of the multiset of (key, weight) - integer
// histograms, summed in any order - and the digit rule is block_topk_kernel's, written as a scan (the largest digit d
// whose cells at or above it reach `need`; 0 when none). The cells emitted are then fixed: every cell of a block with
// key > thr, and the first eq_budget = width - above cells at thr in ascending order (a block at thr may be cut),
// written in ascending cell order. Position of a thread's first cell = (cells above thr before it) + min(cells at thr
// before it, eq_budget): the telescoped sum of the reference's per-thread clamp. NaN keys are 0 (order_key) as there.
//
// Synchronisation: one barrier.cluster arrive at entry (after the CTA's mbarriers are initialised), waited before the first
// remote store. After that CTAs talk only through st.async stores that add their bytes to the receiver's mbarrier, one
// mbarrier per exchange and each used once, so no cluster barrier or fence is needed. A CTA may exit once it has waited
// for every exchange it receives; the stores it sent are complete by then at their receivers.
constexpr int CL_N = 8;        // CTAs per query (the portable cluster size)
constexpr int CL_T = 1024;     // threads per CTA
constexpr int CL_MAXQ = 16;    // larger calls (prefill sub-batches) fill the GPU with one CTA per query already
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define SEL_CLUSTER 1
#else
#define SEL_CLUSTER 0   // an older target's code is a trap; qsa_block_topk_cluster never launches it there
#endif

#if SEL_CLUSTER
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ unsigned cl_rank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}
// exclusive block scan of a 64-bit value over CL_T threads; `total` = the CTA's sum
__device__ __forceinline__ unsigned long long cl_excl_scan64(unsigned long long v, unsigned long long* s_warp,
                                                             unsigned long long& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned long long x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const unsigned long long w = s_warp[lane];
        unsigned long long z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned long long y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;
        if (lane == 31) s_warp[32] = z;
    }
    __syncthreads();
    total = s_warp[32];
    return s_warp[warp] + x - v;
}
#endif

#if SEL_CLUSTER
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t a, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a) {   // phase 0 of a barrier used once
    asm volatile(
        "{\n .reg .pred P1;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n @P1 bra DONE;\n bra LAB_WAIT;\n DONE:\n}\n" ::"r"(a)
        : "memory");
}
__device__ __forceinline__ uint32_t cl_map32(uint32_t a, unsigned rank) {   // a in CTA `rank`'s shared memory
    uint32_t o;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(o) : "r"(a), "r"(rank));
    return o;
}
// stores into another CTA's shared memory that add their bytes to that CTA's mbarrier
__device__ __forceinline__ void st_async4(uint32_t dst, int4 v, uint32_t dst_bar) {
    asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n" ::"r"(dst),
                 "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(dst_bar)
                 : "memory");
}
__device__ __forceinline__ void st_async1(uint32_t dst, int v, uint32_t dst_bar) {
    asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n" ::"r"(dst), "r"(v), "r"(dst_bar)
                 : "memory");
}
__device__ __forceinline__ void st_async2(uint32_t dst, unsigned long long v, uint32_t dst_bar) {
    asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n" ::"r"(dst),
                 "r"((uint32_t) v), "r"((uint32_t) (v >> 32)), "r"(dst_bar)
                 : "memory");
}
#endif

// The top-k of block_topk_kernel on a thread-block cluster, the radix passes exchanged as a reduce-scatter. Each pass: a CTA sends bins
// [32 o, 32 o + 32) of its histogram to CTA o as 16-bit block counts. CTA o expands to cells, corrects the partial
// tail block, and sends its slice total to every CTA. All see which slice holds the threshold digit, whose owner finds
// the digit and sends it (with the cells above it) to every CTA. The stores land on the receiver's mbarrier, so there is
// no cluster barrier or release fence per pass. The host checks that each CTA's block count fits in 16 bits. The keys
// are read from the scores on every pass: nothing is staged, so the kernel's shared memory does not grow with the
// capacity and a long --max-context runs the same kernel as a short one.
// grid (CL_N, nq), cluster (CL_N, 1, 1), CL_T threads
__global__ void __launch_bounds__(CL_T) block_topk_cluster_kernel(const float* __restrict__ scores,
                                                                  const int32_t* __restrict__ steps, int64_t max_blocks,
                                                                  int64_t cap, int32_t* __restrict__ ids) {
#if SEL_CLUSTER
    __shared__ __align__(16) uint32_t hin[4][CL_N][16];   // per pass and sender: its counts for this CTA's 32 bins, 16 bits each
    __shared__ int stot[4][CL_N];                        // per pass: each CTA's slice total
    __shared__ __align__(8) int sdig[4][2];              // per pass: the threshold digit, the cells above it in this level
    __shared__ __align__(8) unsigned long long mbar[13];  // per pass: slices, totals, digit; then the cell counts
    __shared__ __align__(16) int hloc[2][256];          // this CTA's histogram
    __shared__ unsigned long long cnt[CL_N];            // per rank: its cells above thr (low 32 bits) and at it (high)
    __shared__ unsigned long long s_warp[33];
    __shared__ uint32_t s_prefix;
    __shared__ int s_above;
    const unsigned rank = cl_rank();
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (t == 0) {
        for (int i = 0; i < 13; ++i) mbar_init(smem_u32(&mbar[i]), 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        for (int i = 0; i < 4; ++i) {
            mbar_expect(smem_u32(&mbar[3 * i]), CL_N * 64);
            mbar_expect(smem_u32(&mbar[3 * i + 1]), CL_N * 4);
            mbar_expect(smem_u32(&mbar[3 * i + 2]), 8);
        }
        mbar_expect(smem_u32(&mbar[12]), CL_N * 8);
    }
    cl_arrive();                                        // phase 0: this CTA runs and its barriers exist
    pdl_launch_dependents();
    pdl_wait();
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    if (n_kv <= width) {                                // the identity, split over the cluster; no remote access
        for (int64_t j = (int64_t) rank * CL_T + t; j < n_kv; j += (int64_t) CL_N * CL_T) out[j] = (int32_t) j;
        return;
    }
    // the tail block n_bid weighs its cells (0..3); with none it is not a candidate (the reference skips w == 0)
    const int wtail = (int) (n_kv - n_bid * R);
    const int64_t nbe = n_bid + (wtail > 0 ? 1 : 0);
    const int64_t per = (nbe + CL_N - 1) / CL_N;       // <= ceil(max_blocks / CL_N), which the host bounds
    const int64_t lo = (int64_t) rank * per < nbe ? (int64_t) rank * per : nbe;
    const int64_t hi = lo + per < nbe ? lo + per : nbe;
    const int n = (int) (hi - lo);
    const int tail_i = (wtail > 0 && n_bid >= lo && n_bid < hi) ? (int) (n_bid - lo) : -1;
    const float* sc = scores + qi * max_blocks;
    const uint32_t tail_key = wtail > 0 ? order_key(sc[n_bid]) : 0;
    for (int i = t; i < 2 * 256; i += CL_T) (&hloc[0][0])[i] = 0;
    __syncthreads();
    uint32_t prefix = 0;
    int above = 0;                                      // cells strictly above the digits fixed so far
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const uint32_t hmask = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
        int* hl = hloc[pass & 1];
        // warp-aggregated: the scores share their top bits, so plain atomics would queue on a few bins
        // a thread loads its next score before it counts this one
        float nx = t < n ? sc[lo + t] : 0.0f;
        for (int i0 = 0; i0 < n; i0 += CL_T) {
            const int i = i0 + t;
            const float cur = nx;
            if (i + CL_T < n) nx = sc[lo + i + CL_T];
            int bin = -1;
            if (i < n) {
                const uint32_t k = order_key(cur);
                if ((k & hmask) == prefix) bin = (int) ((k >> shift) & 255);
            }
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&hl[bin], __popc(same));
        }
        __syncthreads();
        if (pass == 0) cl_wait();                       // phase 0 done: every CTA's shared memory is there
        for (int i = t; i < 256; i += CL_T) hloc[(pass + 1) & 1][i] = 0;
        if (warp == 0) {
            // reduce-scatter: this CTA's 32 bins [32 o, 32 o + 32) go to CTA o as 16-bit counts, 4 int4 stores each
            {
                const int dst = lane >> 2, c = lane & 3;
                const int* h = hl + dst * 32 + c * 8;
                int4 v;
                v.x = (int) ((uint32_t) h[0] | ((uint32_t) h[1] << 16));
                v.y = (int) ((uint32_t) h[2] | ((uint32_t) h[3] << 16));
                v.z = (int) ((uint32_t) h[4] | ((uint32_t) h[5] << 16));
                v.w = (int) ((uint32_t) h[6] | ((uint32_t) h[7] << 16));
                st_async4(cl_map32(smem_u32(reinterpret_cast<int4*>(&hin[pass][rank][0]) + c), (unsigned) dst), v,
                          cl_map32(smem_u32(&mbar[3 * pass]), (unsigned) dst));
            }
            mbar_wait(smem_u32(&mbar[3 * pass]));
            // this CTA owns bins 32 rank .. 32 rank + 31: lane j totals bin 32 rank + j over the senders
            int tj = 0;
#pragma unroll
            for (int r = 0; r < CL_N; ++r) tj += (int) ((hin[pass][r][lane >> 1] >> ((lane & 1) * 16)) & 0xffffu);
            tj *= R;
            // The histogram counted the tail as a full block. Its receiving bin knows the actual weight.
            if (wtail > 0 && (tail_key & hmask) == prefix && ((tail_key >> shift) & 255u) == rank * 32u + lane)
                tj += wtail - R;
            int stotal = tj;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) stotal += __shfl_xor_sync(0xffffffffu, stotal, o);
            if (lane < CL_N)
                st_async1(cl_map32(smem_u32(&stot[pass][rank]), (unsigned) lane), stotal,
                          cl_map32(smem_u32(&mbar[3 * pass + 1]), (unsigned) lane));
            mbar_wait(smem_u32(&mbar[3 * pass + 1]));
            // the slice holding the need-th cell from the top (slice 7 is the top bins)
            const int need = (int) width - above;
            const int sv = lane < CL_N ? stot[pass][CL_N - 1 - lane] : 0;
            int incl = sv;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += y;
            }
            const int excl = incl - sv;
            const unsigned hit = __ballot_sync(0xffffffffu, lane < CL_N && excl < need && incl >= need);
            // no hit cannot happen (the cells total n_kv > width); the reference would then take digit 0
            const int who = hit ? __ffs(hit) - 1 : CL_N - 1;
            const int owner = CL_N - 1 - who;
            const int excl_s = __shfl_sync(0xffffffffu, excl, who);
            if ((int) rank == owner) {
                // within the slice: bin j of the slice, from the top
                const int needc = need - excl_s;
                int x = tj;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_down_sync(0xffffffffu, x, o);
                    if (lane + o < 32) x += y;
                }
                const int ex = x - tj;
                const unsigned h2 = __ballot_sync(0xffffffffu, ex < needc && x >= needc);
                const int w2 = h2 ? __ffs(h2) - 1 : 0;
                const int dig = 32 * owner + w2;
                const int add = excl_s + __shfl_sync(0xffffffffu, ex, w2);
                if (lane < CL_N)
                    st_async2(cl_map32(smem_u32(&sdig[pass][0]), (unsigned) lane),
                              (unsigned long long) (uint32_t) dig | ((unsigned long long) (uint32_t) add << 32),
                              cl_map32(smem_u32(&mbar[3 * pass + 2]), (unsigned) lane));
            }
            mbar_wait(smem_u32(&mbar[3 * pass + 2]));
            if (lane == 0) {
                s_prefix = prefix | ((uint32_t) sdig[pass][0] << shift);
                s_above = above + sdig[pass][1];
            }
        }
        __syncthreads();
        prefix = s_prefix;
        above = s_above;
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;           // cells at thr that fit, lowest index first
    // each thread a contiguous run of the CTA's keys (at most 64: the host's 16-bit bound), read once: a bit per key
    // above the threshold and a bit per key at it
    const int seg = (n + CL_T - 1) / CL_T;
    const int s0 = t * seg < n ? t * seg : n, s1 = s0 + seg < n ? s0 + seg : n;
    uint32_t gt = 0, eq = 0;
    unsigned long long m_gt = 0, m_eq = 0;
    for (int i = s0; i < s1; ++i) {
        const uint32_t k = order_key(sc[lo + i]), w = i == tail_i ? (uint32_t) wtail : (uint32_t) R;
        if (k > thr) { gt += w; m_gt |= 1ull << (i - s0); }
        else if (k == thr) { eq += w; m_eq |= 1ull << (i - s0); }
    }
    unsigned long long cta;
    const unsigned long long before =
        cl_excl_scan64((unsigned long long) gt | ((unsigned long long) eq << 32), s_warp, cta);
    if (t < CL_N) st_async2(cl_map32(smem_u32(&cnt[rank]), (unsigned) t), cta, cl_map32(smem_u32(&mbar[12]), (unsigned) t));
    mbar_wait(smem_u32(&mbar[12]));
    int64_t gt_off = 0, eq_off = 0;
    for (unsigned r = 0; r < rank; ++r) {
        gt_off += (int64_t) (cnt[r] & 0xffffffffu);
        eq_off += (int64_t) (cnt[r] >> 32);
    }
    const int64_t eq_before = eq_off + (int64_t) (before >> 32);
    int64_t wpos = gt_off + (int64_t) (before & 0xffffffffu) + (eq_before < eq_budget ? eq_before : eq_budget);
    int64_t eq_left = eq_budget - eq_before;
    if (eq_left < 0) eq_left = 0;
    for (unsigned long long m = m_gt | m_eq; m != 0; m &= m - 1) {
        const int j = __ffsll((long long) m) - 1, i = s0 + j;
        const int w = i == tail_i ? wtail : R;
        const int64_t b = lo + i;
        if ((m_gt >> j) & 1ull) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
#else
    (void) scores; (void) steps; (void) max_blocks; (void) cap; (void) ids;
    __trap();
#endif
}
}  // namespace
}  // namespace xolotl::kernels
