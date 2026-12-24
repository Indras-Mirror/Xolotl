// src/models/qwen4exp/kernels/hc_fused_kernel.cuh - the fused read kernel of hc_fused.cu: the queue of work items in
// dependency order, claimed by persistent CTAs, and the table of its instances (left out of a device-only build:
// FZ_DEV_ONLY).
#pragma once

#include "hc_fused_common.cuh"
#include "hc_fused_i8.cuh"
#include "hc_fused_prims.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace xolotl::kernels {
namespace {
// ---------------------------------------------------------------- the kernel
// The read is a queue of work items in dependency order: the down items, the up slices, the router rows, the top-10.
// A CTA claims one item at a time (in claim order) and waits only on items before its own, all of them claimed by
// running CTAs, so the read finishes however few of its CTAs are resident.  The down items form R' and x of their
// half-stream themselves and wait on nothing; the up slices wait on the down items, the router rows on the up slices,
// and the top-10 item reads the tagged logits as they land.
struct Items {
    int nu, up, rt, t10, end;
    __device__ Items(int nb, int nu_, bool router) {
        nu = nu_ > 0 ? nu_ : (nb - CN_ND > CN_MIN_NU ? nb - CN_ND : CN_MIN_NU);   // CTAs claim several items when the grid is smaller
        up = CN_ND;
        rt = up + nu;
        t10 = rt + (router ? NRT : 0);
        end = t10 + (router ? 1 : 0);
    }
};

constexpr int CAND_WORDS = 2 * NE + 2 * KT;   // hc_top10's shared memory per warp

// I8: the int8-row form (HcFusedArgs::i8_down and i8_up), else the 8-bit copies: a kernel per form, so neither form's
// code takes registers from the other's
template <int T, bool DBG, bool I8>
__global__ void __launch_bounds__(THREADS, 1) hc_fused_kernel(const __grid_constant__ HcLaunch L) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if __CUDA_ARCH__ < 900
    if constexpr (I8) {
        (void) L;
        __trap();
    } else {
#endif
    extern __shared__ __align__(128) char smem[];
    __shared__ __align__(8) uint64_t bars[2];   // the up slice's copy, the router rows
    __shared__ __align__(8) uint64_t dbars[WARPS];   // the down items' rows, per warp
    __shared__ __align__(8) uint64_t lbar;   // an up item's copy of the down items' sums
    __shared__ float s_ssp[MAXT * WARPS];   // the sums of squares per (token, warp)
    __shared__ int s_item;
    __shared__ unsigned s_tag;
    float* const s_dw = reinterpret_cast<float*>(smem + CN_DWOFF);   // a down item's int8-row scales (read early)
    const HcFusedArgs& a = L.a;
    const int b = blockIdx.x, tid = threadIdx.x, nb = L.nb;
    unsigned long long* dbg = L.dbg;
    HcSync* sy = &g_hc_sync[L.slot];
    const Items it(nb, L.nu, a.w_router != nullptr);
    stamp<DBG>(dbg, b, 0, tid);
    if (tid == 0) {
        mbar_init(&bars[0], 1);
        mbar_init(&bars[1], 1);
        for (int p = 0; p < WARPS; ++p) mbar_init(&dbars[p], 1);
        mbar_init(&lbar, 1);
        s_item = (int) atomicAdd(&sy->q.v, 1u);
        s_tag = *reinterpret_cast<const volatile unsigned*>(&sy->epoch.v) + 1u;   // the read's tag: its counter set's use count
    }
    __syncthreads();
    int item = s_item;
    const unsigned tag = s_tag;
    bool staged = false;   // the first down item's rows were requested before the wait
    bool cn_bars = false;  // the staged item uses dbars
    unsigned qpeek = 0;    // an up item: the queue's claim count seen while it runs
    const CUtensorMap* const tms = reinterpret_cast<const CUtensorMap*>(L.tm);
    if (item < it.up) {    // the item's weights do not depend on the previous kernel
        cn_bars = cn_issue(a, item, tid, smem, dbars, tms, s_dw);
        staged = true;
    }
    if (L.early == 1) pdl_launch_dependents();
    if (!L.chain) pdl_wait();
    if (L.early == 2) pdl_launch_dependents();
    stamp<DBG>(dbg, b, 1, tid);
#if __CUDA_ARCH__ >= 900
    unsigned up_ph = 0, rt_ph = 0;
#endif
    unsigned dn_ph = 0, lo_ph = 0;
    while (item < it.end) {
        if (item < it.up) {
            const int d = item;
            if constexpr (DBG) if (tid == 0) dbg[b * 16 + 15] = 1;
            if (!staged) cn_bars = cn_issue(a, d, tid, smem, dbars, tms, s_dw);
            const CnRows w = cn_rows(a, d);
            if (w.q != nullptr) {
                if (I8 && w.row0 < LR) {   // x and its q8_1 blocks (cn_x ends on a barrier)
                    cn_x<T, 1>(a, w.hs, tid, smem, s_ssp, L.cns, d < CN_HS);
                    stamp<DBG>(dbg, b, 2, tid);
                    cn_dot_i8<T>(a, w, tid, smem, dbars, dn_ph, L.cnp, s_dw);
                } else {
                    cn_x<T>(a, w.hs, tid, smem, s_ssp, L.cns, d < CN_HS);
                    stamp<DBG>(dbg, b, 2, tid);
                    cn_dot<T>(w, tid, smem, dbars, dn_ph, L.cnp);
                }
            }
            if (cn_bars) dn_ph ^= 1u;
            cta_signal(&sy->down.v, tid);
            stamp<DBG>(dbg, b, 3, tid);
        } else if (item < it.rt) {
            const UpSlice sl = up_slice(item - it.up, it.nu);
            if constexpr (DBG) if (tid == 0) dbg[b * 16 + 15] = 2;
            uint16_t* const sc8 = up_smem(smem, sl.nc, T).sc;
            float* const s_udw = reinterpret_cast<float*>(reinterpret_cast<char*>(sc8) + UPSC_B);   // the slots' row scales
#if __CUDA_ARCH__ >= 900
            if (tid == 0) hc_up_tma(sl, smem, sc8, &tms[4], &bars[0], I8);   // ahead of R'
#else
            hc_up_cp(a, sl, tid, smem, sc8);
#endif
            if (I8 && tid < HC * UPCM_SL) {   // the slots' row scales, ahead of the wait
                const int c = tid / UPCM_SL, dd = tid - c * UPCM_SL;
                s_udw[tid] = dd < sl.nc ? __ldg(reinterpret_cast<const float*>(a.i8_up + (size_t) D * LR) + c * N + sl.c0 + dd) : 0.0f;
            }
            hc_up_pre<T>(a, sl, tid, smem);
            // the down items' sums by two bulk copies once they are all stored (past the item's shared memory), where
            // they fit; else read from global memory
            const int lst_off = (int) (((reinterpret_cast<char*>(s_udw + HC * UPCM_SL) - smem) + 127) & ~127);
#if __CUDA_ARCH__ >= 900
            const unsigned lst_p = (unsigned) (T * CN_HS * CN_ROWS * 4), lst_s = (unsigned) (T * CN_HS * 4);
            const bool lst = lst_off + (int) (lst_p + lst_s) <= SMEM;
#else
            const bool lst = false;
#endif
            float* const lsm = reinterpret_cast<float*>(smem + lst_off);
            if (tid == 0) {
                qpeek = *reinterpret_cast<const volatile unsigned*>(&sy->q.v);
                while (ld_acquire(&sy->down.v) < (unsigned) CN_ND) {}
#if __CUDA_ARCH__ >= 900
                if (lst) {
                    asm volatile("fence.proxy.async;" ::: "memory");
                    mbar_expect_tx(&lbar, lst_p + lst_s);
                    bulk_g2s(lsm, L.cnp, lst_p, &lbar);
                    bulk_g2s(lsm + T * CN_HS * CN_ROWS, L.cns, lst_s, &lbar);
                }
#endif
            }
            __syncthreads();
            stamp<DBG>(dbg, b, 2, tid);
#if __CUDA_ARCH__ >= 900
            hc_up_main_mma8<T, DBG, I8>(a, sl, tid, smem, dbg, b, lst ? lsm : L.cnp, lst ? lsm + T * CN_HS * CN_ROWS : L.cns,
                                    item == it.up, lst ? &lbar : nullptr, lo_ph, &bars[0], up_ph,
                                    I8 ? s_udw : nullptr);
            up_ph ^= 1u;
#else
            hc_up_main_mma8<T, DBG, I8>(a, sl, tid, smem, dbg, b, lst ? lsm : L.cnp, lst ? lsm + T * CN_HS * CN_ROWS : L.cns,
                                    item == it.up, lst ? &lbar : nullptr, lo_ph, nullptr, 0u,
                                    I8 ? s_udw : nullptr);
#endif
            if (lst) lo_ph ^= 1u;
            if (a.xq != nullptr && a.w_router == nullptr && !up_q8_inline(a, sl.c0, sl.nc))
                hc_up_q8<T>(a, sl.c0, sl.nc, tid, g_hc_q8cnt[L.slot]);
            if (a.w_router != nullptr) {   // nothing waits on it without a router
                __syncthreads();
                if (tid == 0) {
                    __threadfence();
                    if (atomicAdd(&sy->up.v, 1u) == (unsigned) it.nu - 1u && a.pub_ctr != nullptr) {
                        __threadfence();   // the last slice: mixed is complete
                        atomicAdd(a.pub_ctr + 2, 1u);
                    }
                }
            }
            stamp<DBG>(dbg, b, 3, tid);
        } else if (item >= it.t10) {
            // the top-10 once every router row has stored its logits: warp k takes token k
            if constexpr (DBG) if (tid == 0) dbg[b * 16 + 15] = 3;
            {   // a down CTA may claim the item: its code once on fixed logits while the router runs
                const int warp = tid >> 5;
                if (warp >= 1 && warp <= 3)
                    hc_top10_item<DBG>(L.t10_dummy, reinterpret_cast<int32_t*>(L.t10_scratch + (size_t) b * 2 * KT),
                                       L.t10_scratch + (size_t) b * 2 * KT + KT, tid & 31,
                                       reinterpret_cast<uint32_t*>(smem) + (warp - 1) * CAND_WORDS, nullptr, b, nullptr, 0);
                __syncthreads();
            }
            stamp<DBG>(dbg, b, 8, tid);
            const int k = tid >> 5;
            uint32_t* cand = reinterpret_cast<uint32_t*>(smem) + k * CAND_WORDS;
            if (k < T)
                hc_top10_item<DBG>(a.logits + (size_t) k * NE, a.ids + (size_t) k * KT, a.weights + (size_t) k * KT, tid & 31,
                                   cand, tid < 32 ? dbg : nullptr, b, L.lg64 + (size_t) k * NE, tag);
            if (a.pub_ctr != nullptr) cta_signal(a.pub_ctr + 1, tid);   // the ids are out
            __syncthreads();
            stamp<DBG>(dbg, b, 6, tid);
        } else {
            const int r = item - it.rt, e0 = r * NE / NRT, e1 = (r + 1) * NE / NRT;
            const bool sh = r == 0 && a.w_gate_sh != nullptr;   // item 0's spare row: the shared expert's gate input
            char* const rt_p = smem + RT_MAX_ROWS * N * 2;
            const unsigned bytes = (unsigned) (e1 - e0) * N * 2;
#if __CUDA_ARCH__ >= 900
            if (tid == 0) {   // the rows into shared memory while the up slices run
                mbar_expect_tx(&bars[1], bytes + (sh ? N * 2 : 0));
                bulk_g2s(smem, a.w_router + (size_t) e0 * N, bytes, &bars[1]);
                if (sh) bulk_g2s(smem + bytes, a.w_gate_sh, N * 2, &bars[1]);
            }
            cta_wait(&sy->up.v, (unsigned) it.nu, tid, false);
            mbar_wait(&bars[1], rt_ph);
            rt_ph ^= 1u;
#else
            {
                const unsigned n16 = bytes >> 4;
                const char* src_r = reinterpret_cast<const char*>(a.w_router + (size_t) e0 * N);
                for (unsigned q = (unsigned) tid; q < n16; q += THREADS) {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                                 ::"r"(smem_u32(smem + (q << 4))), "l"(src_r + ((size_t) q << 4)) : "memory");
                }
                if (sh) {
                    const char* src_sh = reinterpret_cast<const char*>(a.w_gate_sh);
                    for (unsigned q = (unsigned) tid; q < (unsigned) (N * 2 / 16); q += THREADS) {
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                                     ::"r"(smem_u32(smem + bytes + (q << 4))), "l"(src_sh + ((size_t) q << 4)) : "memory");
                    }
                }
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            cta_wait(&sy->up.v, (unsigned) it.nu, tid, false);
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
#endif
            stamp<DBG>(dbg, b, 4, tid);
            hc_router_rows<T>(a, reinterpret_cast<const uint16_t*>(smem), e0, e1, tid, reinterpret_cast<float*>(rt_p), L.lg64,
                              tag, sh);
            stamp<DBG>(dbg, b, 5, tid);
            const int nq = T * (N / 32), q0 = r * nq / NRT, q1 = (r + 1) * nq / NRT;
            if (a.xq != nullptr) {   // the item's share of mixed's q8_1 blocks, while the top-10 runs
                for (int q = q0 + (tid >> 5); q < q1; q += WARPS)
                    hc_q8_1_store(__ldcg(a.mixed + (size_t) q * 32 + (tid & 31)), static_cast<HcQ81*>(a.xq), q, tid & 31);
                if (a.pub_ctr != nullptr) cta_signal(a.pub_ctr, tid);   // its share is out
            }
            if (a.xq_sh != nullptr)   // the same blocks for the shared expert, after the count
                for (int q = q0 + (tid >> 5); q < q1; q += WARPS)
                    hc_q8_1_store_native(__ldcg(a.mixed + (size_t) q * 32 + (tid & 31)), static_cast<HcQ81*>(a.xq_sh), q,
                                         tid & 31);
        }
        staged = false;
        __syncthreads();
        // every item already claimed (an up item saw as many claims as items): the next claim could only return past the end
        if (tid == 0) s_item = item >= it.up && item < it.rt && qpeek >= (unsigned) it.end ? it.end : (int) atomicAdd(&sy->q.v, 1u);
        __syncthreads();
        item = s_item;
    }

    // the next read's weights into L2, then the counters back to zero once every CTA is through
    if (tid == 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (a.pf[r] == nullptr || a.pf_bytes[r] < 16) continue;
            const size_t n16 = a.pf_bytes[r] / 16, lo16 = (size_t) b * n16 / nb, hi16 = (size_t) (b + 1) * n16 / nb;
            if (hi16 > lo16) prefetch_l2((const char*) a.pf[r] + lo16 * 16, (hi16 - lo16) * 16);
        }
    }
    if (L.chain) pdl_wait();   // done only once the tiles before it are (the read's end is its last tile's)
    stamp<DBG>(dbg, b, 7, tid);
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&sy->exit.v, 1u) == (unsigned) nb - 1) {
            sy->epoch.v += 1u; sy->q.v = 0; sy->down.v = 0; sy->up.v = 0; sy->exit.v = 0;
            __threadfence();
        }
    }
#if __CUDA_ARCH__ < 900
    }
#endif
#elif defined(__CUDA_ARCH__)
    (void) L;
    __trap();
#endif
}

#ifndef FZ_DEV_ONLY   // host side: another translation unit (the mid chain) takes only the device code
using KernelFn = void (*)(HcLaunch);
// [form: the 8-bit copies, the int8-row form][bench stamps][T - 1]
constexpr KernelFn kKernels[2][2][MAXT] = {
    {{hc_fused_kernel<1, false, false>, hc_fused_kernel<2, false, false>, hc_fused_kernel<3, false, false>, hc_fused_kernel<4, false, false>,
      hc_fused_kernel<5, false, false>, hc_fused_kernel<6, false, false>, hc_fused_kernel<7, false, false>, hc_fused_kernel<8, false, false>},
     {hc_fused_kernel<1, true, false>, hc_fused_kernel<2, true, false>, hc_fused_kernel<3, true, false>, hc_fused_kernel<4, true, false>,
      hc_fused_kernel<5, true, false>, hc_fused_kernel<6, true, false>, hc_fused_kernel<7, true, false>, hc_fused_kernel<8, true, false>}},
    {{hc_fused_kernel<1, false, true>, hc_fused_kernel<2, false, true>, hc_fused_kernel<3, false, true>, hc_fused_kernel<4, false, true>,
      hc_fused_kernel<5, false, true>, hc_fused_kernel<6, false, true>, hc_fused_kernel<7, false, true>, hc_fused_kernel<8, false, true>},
     {hc_fused_kernel<1, true, true>, hc_fused_kernel<2, true, true>, hc_fused_kernel<3, true, true>, hc_fused_kernel<4, true, true>,
      hc_fused_kernel<5, true, true>, hc_fused_kernel<6, true, true>, hc_fused_kernel<7, true, true>, hc_fused_kernel<8, true, true>}}};
unsigned long long* g_dbg = nullptr;
int g_slot = 0;
#endif  // FZ_DEV_ONLY
}  // namespace
}  // namespace xolotl::kernels
