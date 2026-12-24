// src/models/qwen4exp/kernels/hc_fused_wide_hc8.cuh - the wide-window kernels of hc_fused.cu in the 8-bit copy form
// (hc8), the router and top-10 kernels of the Flash-Next build, and the device-info record.  Included inside the
// host-side guard (FZ_DEV_ONLY unset); the router kernels are left out of another width's build (HC_FUSED_VARIANT).
#pragma once

#include "hc_fused_common.cuh"
#include "hc_fused_i8.cuh"
#include "hc_fused_kernel.cuh"
#include "hc_fused_prims.cuh"
#include "hc_fused_wide.cuh"

#include "xolotl/core/cuda_cc.hpp"
#include "xolotl/core/device_copy.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <vector>

namespace xolotl::kernels {
namespace {
#if XOLOTL_CUDA_CC >= 90
// ---------------------------------------------------------------- a wide window in the 8-bit copy form (hc8)
// More tokens than a tile without int8-row copies: the same stage split over the whole window, matching cn_x, cn_dot,
// cn_lo, hc_up_main_mma8<..., false>, hc_router_rows and hc_top10 bit for bit.
template <int T>
__global__ void __launch_bounds__(THREADS, 1) hc_wide_x_hc8_kernel(const __grid_constant__ HcLaunch L, WideArgs W, int t0) {
    extern __shared__ __align__(128) char smem[];
    __shared__ __align__(8) uint64_t dbars[WARPS];
    __shared__ float s_ssp[MAXT * WARPS];
    const int hs = blockIdx.x, tid = threadIdx.x;
    t0 += blockIdx.y * T;
    HcFusedArgs a = L.a;
    a.R += (size_t) t0 * D;
    a.xn += (size_t) t0 * D;
    if (a.apply) {
        a.bo_prev += (size_t) t0 * N;
        a.inj_prev += (size_t) t0 * HC;
    }
    const CUtensorMap* const tms = reinterpret_cast<const CUtensorMap*>(L.tm);
    const int di = CN_G * CN_HS + hs;   // the half-stream's w_inject item
    if (tid == 0)
        for (int p = 0; p < WARPS; ++p) mbar_init(&dbars[p], 1);
    __syncthreads();
    const bool inj = cn_issue(a, di, tid, smem, dbars, tms);   // (constant weights, ahead of the wait)
    pdl_wait();
    if (W.x_early) pdl_launch_dependents();
    cn_x<T, 3>(a, hs, tid, smem, s_ssp, W.cns + (size_t) t0 * CN_HS, true);
    if (inj) cn_dot<T>(cn_rows(a, di), tid, smem, dbars, 0, W.cnp + (size_t) t0 * CN_HS * CN_ROWS);
}
constexpr WideXFn kWideX8[MAXT] = {hc_wide_x_hc8_kernel<1>, hc_wide_x_hc8_kernel<2>, hc_wide_x_hc8_kernel<3>, hc_wide_x_hc8_kernel<4>,
                                    hc_wide_x_hc8_kernel<5>, hc_wide_x_hc8_kernel<6>, hc_wide_x_hc8_kernel<7>, hc_wide_x_hc8_kernel<8>};

// w_down over half-stream blockIdx.y for rows [RB * blockIdx.x, +RB) and tokens [8 * blockIdx.z, +8):
// loads 8 tokens of xn into 32 KiB shared memory once and loops over row groups of 32
// (4 rows/warp, cutting sx SMEM reads 2x), executing cn_dot's exact dot8ff + fmaf + warp_sum16 order bit for bit.
template <int RB>
__global__ void __launch_bounds__(THREADS, 2) hc_wide_down_hc8_kernel(const int8_t* __restrict__ q_down,
                                                                      const uint16_t* __restrict__ s_down,
                                                                      const float* __restrict__ xn, WideArgs W, int T) {
    static_assert(RB % 32 == 0, "hc_wide_down_hc8 geometry");
    constexpr int NQ = CN_W / 256;   // 4 (N=2048) or 5 (N=2560)
    constexpr int F4_PER_TOK = CN_W / 4;
    __shared__ float4 sx[8][2][CN_W / 8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int hs = blockIdx.y, r_base = blockIdx.x * RB + 4 * warp;
    const int t_cta = blockIdx.z * 8;
    const int n_sub = min(8, T - t_cta);
    pdl_wait();
    for (int idx = tid; idx < 8 * F4_PER_TOK; idx += THREADS) {
        const int k = idx / F4_PER_TOK, e4 = idx - k * F4_PER_TOK;
        sx[k][e4 & 1][e4 >> 1] =
            k < n_sub ? *reinterpret_cast<const float4*>(xn + (size_t) (t_cta + k) * D + hs * CN_W + 4 * e4)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();
#pragma unroll 1
    for (int rg = 0; rg < RB; rg += 32) {
        const int r0 = r_base + rg;
        const int8_t* const qr0 = q_down + (size_t) (r0 + 0) * D + hs * CN_W;
        const int8_t* const qr1 = q_down + (size_t) (r0 + 1) * D + hs * CN_W;
        const int8_t* const qr2 = q_down + (size_t) (r0 + 2) * D + hs * CN_W;
        const int8_t* const qr3 = q_down + (size_t) (r0 + 3) * D + hs * CN_W;
        const uint16_t* const sr0 = s_down + (size_t) (r0 + 0) * (D / G8) + hs * (CN_W / G8);
        const uint16_t* const sr1 = s_down + (size_t) (r0 + 1) * (D / G8) + hs * (CN_W / G8);
        const uint16_t* const sr2 = s_down + (size_t) (r0 + 2) * (D / G8) + hs * (CN_W / G8);
        const uint16_t* const sr3 = s_down + (size_t) (r0 + 3) * (D / G8) + hs * (CN_W / G8);
        float acc01[16], acc23[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) { acc01[i] = 0.0f; acc23[i] = 0.0f; }
#pragma unroll 1
        for (int q = 0; q < NQ; ++q) {
            const int j = lane + 32 * q;
            const uint2 wq0 = __ldg(reinterpret_cast<const uint2*>(qr0 + 8 * j));
            const uint2 wq1 = __ldg(reinterpret_cast<const uint2*>(qr1 + 8 * j));
            const uint2 wq2 = __ldg(reinterpret_cast<const uint2*>(qr2 + 8 * j));
            const uint2 wq3 = __ldg(reinterpret_cast<const uint2*>(qr3 + 8 * j));
            const float s0 = h2f(__ldg(sr0 + (j >> 2)));
            const float s1 = h2f(__ldg(sr1 + (j >> 2)));
            const float s2 = h2f(__ldg(sr2 + (j >> 2)));
            const float s3 = h2f(__ldg(sr3 + (j >> 2)));
            const float4 w00 = i8x4_f(wq0.x), w01 = i8x4_f(wq0.y);
            const float4 w10 = i8x4_f(wq1.x), w11 = i8x4_f(wq1.y);
            const float4 w20 = i8x4_f(wq2.x), w21 = i8x4_f(wq2.y);
            const float4 w30 = i8x4_f(wq3.x), w31 = i8x4_f(wq3.y);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float4 x0 = sx[k][0][j];
                const float4 x1 = sx[k][1][j];
                acc01[k]     = fmaf(s0, dot8ff(w00, w01, x0, x1), acc01[k]);
                acc01[8 + k] = fmaf(s1, dot8ff(w10, w11, x0, x1), acc01[8 + k]);
                acc23[k]     = fmaf(s2, dot8ff(w20, w21, x0, x1), acc23[k]);
                acc23[8 + k] = fmaf(s3, dot8ff(w30, w31, x0, x1), acc23[8 + k]);
            }
        }
        const float sum01 = warp_sum16(acc01, lane);
        const float sum23 = warp_sum16(acc23, lane);
        if ((lane & 1) == 0) {
            const int m = lane >> 1, r = m >> 3, k = m & 7;
            if (k < n_sub) {
                W.cnp[((size_t) (t_cta + k) * CN_HS + hs) * CN_ROWS + r0 + r] = sum01;
                W.cnp[((size_t) (t_cta + k) * CN_HS + hs) * CN_ROWS + r0 + 2 + r] = sum23;
            }
        }
    }
    pdl_launch_dependents();
}

// token blockIdx.x: cn_lo's rs, lo and inject for any LR (256 or 320).
__global__ void __launch_bounds__(THREADS) hc_wide_lo_hc8_kernel(const __grid_constant__ HcLaunch L, WideArgs W) {
    __shared__ float rs_s[HC];
    pdl_wait();
    pdl_launch_dependents();
    const HcFusedArgs& a = L.a;
    const int k = blockIdx.x, tid = threadIdx.x;
    const float* cnp = W.cnp + (size_t) k * CN_HS * CN_ROWS;
    if (tid < HC) {
        const float s = W.cns[k * CN_HS + 2 * tid] + W.cns[k * CN_HS + 2 * tid + 1];
        rs_s[tid] = rsqrtf(s / (float) N + a.eps);
    }
    __syncthreads();
    for (int row = tid; row < LR; row += THREADS) {
        float v = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) v = fmaf(rs_s[c], cnp[(2 * c) * CN_ROWS + row] + cnp[(2 * c + 1) * CN_ROWS + row], v);
        const float x = v / (float) HC;
        a.lo[(size_t) k * LR + row] = x / (1.0f + __expf(-x));
    }
    if (tid < HC) {
        a.rs[k * HC + tid] = rs_s[tid];
        if (a.inject_out != nullptr && a.q_inject != nullptr) {
            float u = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c)
                u = fmaf(rs_s[c], cnp[(2 * c) * CN_ROWS + LR + tid] + cnp[(2 * c + 1) * CN_ROWS + LR + tid], u);
            a.inject_out[k * HC + tid] = u;
        }
    }
}

// Up projection (8-bit copy w_up on f16 tensor cores via split_f16) fused with the mix epilogue: tokens
// [8 * NT * CHUNKS * by, +8 * NT * CHUNKS) and columns [32 bx, +32).  Loads w_up per scale group to stay under
// 80 regs/thread and runs a coalesced 32-column-per-warp epilogue.  Reproduces
// hc_up_main_mma8<..., false> bit for bit.
template <int NT, int CHUNKS>
__global__ void __launch_bounds__(THREADS, 3) hc_wide_upmix_hc8_kernel(const __grid_constant__ HcLaunch L) {
    constexpr int LO_F4 = LR / 4;
    constexpr int LO_STR = LO_F4 + 1;
    constexpr int LG_STR = HC * 32 + 4;   // +4 floats avoids bank conflicts across tokens
    __shared__ union {
        uint4 lo[8 * NT][LO_STR];
        float lg[8 * NT][LG_STR];
    } sm;
    const HcFusedArgs& a = L.a;
    const int T = a.T;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
    const int d0 = blockIdx.x * 32, d_col = d0 + lane;
    const int rowA = (g & 3) * N + d0 + 4 * warp + (g >> 2);
    const int rowB = ((g + 8) & 3) * N + d0 + 4 * warp + ((g + 8) >> 2);
    const int8_t* const wa = a.q_up + (size_t) rowA * LR + 4 * t4;
    const int8_t* const wb = a.q_up + (size_t) rowB * LR + 4 * t4;
    const uint16_t* const sa = a.s_up + (size_t) rowA * SU8;
    const uint16_t* const sb = a.s_up + (size_t) rowB * SU8;
    // Stage the first scale group ahead of pdl_wait; remaining groups load per-step from L2 to keep registers low.
    const uint32_t aw0_0 = __ldg(reinterpret_cast<const uint32_t*>(wa));
    const uint32_t aw0_1 = __ldg(reinterpret_cast<const uint32_t*>(wb));
    const uint32_t aw0_2 = __ldg(reinterpret_cast<const uint32_t*>(wa + 16));
    const uint32_t aw0_3 = __ldg(reinterpret_cast<const uint32_t*>(wb + 16));
    const uint16_t sc0A = __ldg(sa), sc0B = __ldg(sb);
    float wn[HC];
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) wn[cc] = __ldg(a.w_norm + cc * N + d_col);
    pdl_wait();
    pdl_launch_dependents();
    const int c_row = g & 3, q_row = g >> 2;
    const int dlA = 4 * warp + q_row, dlB = dlA + 2;
#pragma unroll 1
    for (int ch = 0; ch < CHUNKS; ++ch) {
        const int n0 = (blockIdx.y * CHUNKS + ch) * (8 * NT);
        if (n0 >= T) break;
        if (ch > 0) __syncthreads();
        for (int idx = tid; idx < 8 * NT * LO_F4; idx += THREADS) {
            const int tl = idx / LO_F4, j4 = idx - tl * LO_F4;
            const int k = n0 + tl;
            const float4 x = k < T ? *reinterpret_cast<const float4*>(a.lo + (size_t) k * LR + 4 * j4)
                                   : make_float4(0.f, 0.f, 0.f, 0.f);
            uint32_t h0, l0, h1, l1;
            split_f16(x.x, x.y, h0, l0);
            split_f16(x.z, x.w, h1, l1);
            sm.lo[tl][j4] = make_uint4(h0, h1, l0, l1);
        }
        __syncthreads();
        float acc[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[nt][j] = 0.0f;
#pragma unroll 1
        for (int s = 0; s < NG8; ++s) {
            const uint32_t q0 = s == 0 ? aw0_0 : __ldg(reinterpret_cast<const uint32_t*>(wa + 32 * s));
            const uint32_t q1 = s == 0 ? aw0_1 : __ldg(reinterpret_cast<const uint32_t*>(wb + 32 * s));
            const uint32_t q2 = s == 0 ? aw0_2 : __ldg(reinterpret_cast<const uint32_t*>(wa + 32 * s + 16));
            const uint32_t q3 = s == 0 ? aw0_3 : __ldg(reinterpret_cast<const uint32_t*>(wb + 32 * s + 16));
            const uint32_t af0[4] = {i8x2_h2<false>(q0), i8x2_h2<false>(q1), i8x2_h2<true>(q0), i8x2_h2<true>(q1)};
            const uint32_t af1[4] = {i8x2_h2<false>(q2), i8x2_h2<false>(q3), i8x2_h2<true>(q2), i8x2_h2<true>(q3)};
            const float s0 = h2f(s == 0 ? sc0A : __ldg(sa + s));
            const float s1 = h2f(s == 0 ? sc0B : __ldg(sb + s));
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                float gh[4] = {0.f, 0.f, 0.f, 0.f}, gl[4] = {0.f, 0.f, 0.f, 0.f};
                const uint4 b0 = sm.lo[8 * nt + g][8 * s + t4];
                mma_f16(gh, af0, b0.x, b0.y);
                mma_f16(gl, af0, b0.z, b0.w);
                const uint4 b1 = sm.lo[8 * nt + g][8 * s + 4 + t4];
                mma_f16(gh, af1, b1.x, b1.y);
                mma_f16(gl, af1, b1.z, b1.w);
                acc[nt][0] = fmaf(s0, gh[0] + gl[0], acc[nt][0]);
                acc[nt][1] = fmaf(s0, gh[1] + gl[1], acc[nt][1]);
                acc[nt][2] = fmaf(s1, gh[2] + gl[2], acc[nt][2]);
                acc[nt][3] = fmaf(s1, gh[3] + gl[3], acc[nt][3]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int tl0 = 8 * nt + 2 * t4;
            sm.lg[tl0][c_row * 32 + dlA] = acc[nt][0];
            sm.lg[tl0 + 1][c_row * 32 + dlA] = acc[nt][1];
            sm.lg[tl0][c_row * 32 + dlB] = acc[nt][2];
            sm.lg[tl0 + 1][c_row * 32 + dlB] = acc[nt][3];
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int tl = 8 * nt + warp;
            const int k = n0 + tl;
            if (k >= T) continue;
            const float bo_v = a.apply ? bo_at<false>(a, k, d_col) : 0.0f;
            float sum = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                const int i = cc * N + d_col;
                float rv = a.R[(size_t) k * D + i];
                if (a.apply) rv = fmaf(bo_v, 2.0f * sigmoidf_(a.inj_prev[k * HC + cc] / (float) HC), rv);
                const float px = rv * wn[cc];
                const float x = px * a.rs[k * HC + cc];
                sum = __fadd_rn(sum, __fmul_rn(x, sigmoidf_(sm.lg[tl][cc * 32 + lane])));
                if (a.apply) a.R_out[(size_t) k * D + i] = rv;
            }
            const float m = sum / (float) HC;
            a.mixed[(size_t) k * N + d_col] = m;
            if (a.xq != nullptr && a.w_router == nullptr)
                hc_q8_1_store_native(m, static_cast<HcQ81*>(a.xq), k * (N / 32) + d0 / 32, lane);
        }
    }
}

#ifndef HC_FUSED_VARIANT
// Wide router rows + optional xq/xq_sh quantization: reuses hc_router_rows<T> verbatim.
template <int T>
__global__ void __launch_bounds__(THREADS) hc_wide_router_kernel(const __grid_constant__ HcLaunch L, int base_t0) {
    __shared__ __align__(128) uint16_t wsm[RT_MAX_ROWS * N];
    __shared__ float partials[32 * WARPS];
    __shared__ __align__(8) uint64_t bar;
    const int tid = threadIdx.x, r = blockIdx.x;
    const int e0 = r * NE / NRT, e1 = (r + 1) * NE / NRT;
    const int t0 = base_t0 + blockIdx.y * T;
    HcFusedArgs a = L.a;
    const bool sh = r == 0 && a.w_gate_sh != nullptr;
    if (tid == 0) {
        mbar_init(&bar, 1);
        const unsigned bytes = (unsigned) (e1 - e0) * N * 2;
        mbar_expect_tx(&bar, bytes + (sh ? N * 2 : 0));
        bulk_g2s(wsm, a.w_router + (size_t) e0 * N, bytes, &bar);
        if (sh) bulk_g2s(wsm + (size_t) (e1 - e0) * N, a.w_gate_sh, N * 2, &bar);
    }
    pdl_wait();
    pdl_launch_dependents();
    if (tid == 0) mbar_wait(&bar, 0);
    __syncthreads();
    a.mixed += (size_t) t0 * N;
    a.logits += (size_t) t0 * NE;
    if (a.gate_sh != nullptr) a.gate_sh += t0;
    hc_router_rows<T>(a, wsm, e0, e1, tid, partials, nullptr, 0, sh);
    const int nq = T * (N / 32), q0 = r * nq / NRT, q1 = (r + 1) * nq / NRT;
    if (a.xq != nullptr) {
        HcQ81* const dst = static_cast<HcQ81*>(a.xq) + (size_t) t0 * (N / 32);
        for (int q = q0 + (tid >> 5); q < q1; q += WARPS)
            hc_q8_1_store(__ldcg(a.mixed + (size_t) q * 32 + (tid & 31)), dst, q, tid & 31);
    }
    if (a.xq_sh != nullptr) {
        HcQ81* const dst = static_cast<HcQ81*>(a.xq_sh) + (size_t) t0 * (N / 32);
        for (int q = q0 + (tid >> 5); q < q1; q += WARPS)
            hc_q8_1_store_native(__ldcg(a.mixed + (size_t) q * 32 + (tid & 31)), dst, q, tid & 31);
    }
}
using WideRouterFn = void (*)(HcLaunch, int);
constexpr WideRouterFn kWideRouter[MAXT] = {hc_wide_router_kernel<1>, hc_wide_router_kernel<2>, hc_wide_router_kernel<3>,
                                            hc_wide_router_kernel<4>, hc_wide_router_kernel<5>, hc_wide_router_kernel<6>,
                                            hc_wide_router_kernel<7>, hc_wide_router_kernel<8>};

__global__ void __launch_bounds__(THREADS) hc_wide_top10_kernel(const __grid_constant__ HcLaunch L) {
    __shared__ uint32_t cand_sm[WARPS * CAND_WORDS];
    pdl_wait();
    pdl_launch_dependents();
    const HcFusedArgs& a = L.a;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int k = blockIdx.x * WARPS + warp;
    if (k < a.T)
        hc_top10<false>(a.logits + (size_t) k * NE, a.ids + (size_t) k * KT, a.weights + (size_t) k * KT, lane,
                        cand_sm + warp * CAND_WORDS, nullptr, 0, nullptr, 0);
}
#endif

#endif  // XOLOTL_CUDA_CC >= 90
// a wide read's scratch for kHcMaxWindow tokens; consecutive reads take turns (a read on another stream beside one)
constexpr int kWideSlots = 2;
constexpr size_t kWideXq = (size_t) kHcMaxWindow * (D / 32) * sizeof(HcQ81), kWideCnp = (size_t) kHcMaxWindow * CN_HS * CN_ROWS * 4,
                 kWideCns = (size_t) kHcMaxWindow * CN_HS * 4, kWideLoq = (size_t) kHcMaxWindow * (LR / 32) * sizeof(HcQ81);
constexpr size_t kWideSlotBytes = (kWideXq + kWideCnp + kWideCns + kWideLoq + 1023) & ~(size_t) 1023;
int g_wide_slot = 0;
constexpr size_t CN_SLOT = (size_t) CN_PART + CN_SSN;
struct DevInfo {
    std::atomic<bool> checked{false};
    bool ok = false;
    int major = 0;
    int sms = 0;
    float* t10 = nullptr;                 // [NE] fixed logits for the top-10's dry run, then [sms][2 * KT] float scratch
    unsigned long long* lg = nullptr;     // [NSLOT][MAXT][NE] tagged router logits (zero: no tag)
    float* cn = nullptr;                  // [NSLOT][MAXT * CN_HS * CN_ROWS + MAXT * CN_HS] (HcLaunch::cnp)
    char* wide = nullptr;                 // [kWideSlots][kWideSlotBytes]: the wide reads' scratch (WideArgs)
};
DevInfo g_dev[16];
std::mutex g_dev_mu;

const DevInfo& dev_info() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) {
        static DevInfo none;
        return none;
    }
    DevInfo& d = g_dev[dev];
    if (!d.checked.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(g_dev_mu);
        if (!d.checked.load(std::memory_order_relaxed)) {
            int major = 0, minor = 0, sms = 0, optin = 0;
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
            d.major = major;
            d.sms = sms;
            d.ok = ((major == 8 && minor >= 9) || xolotl::core::cuda_cc_is_ours(major, minor)) && optin >= SMEM + 1024 &&
                   cudaMalloc((void**) &d.t10, ((size_t) NE + (size_t) sms * 2 * KT) * 4) == cudaSuccess &&
                   cudaMalloc((void**) &d.cn, (size_t) NSLOT * CN_SLOT * 4) == cudaSuccess &&
                   (major < 9 || cudaMalloc((void**) &d.wide, (size_t) kWideSlots * kWideSlotBytes) == cudaSuccess) &&
                   cudaMalloc((void**) &d.lg, (size_t) NSLOT * MAXT * NE * 8) == cudaSuccess &&
                   cudaMemset(d.lg, 0, (size_t) NSLOT * MAXT * NE * 8) == cudaSuccess;
            if (d.ok) {   // distinct logits with a few ties, so the dry run takes the usual path
                std::vector<float> f(NE);
                for (int e = 0; e < NE; ++e) f[e] = (float) (((e * 389) % NE) / 64.0 - 4.0 + (e % 97 == 0 ? 0.0 : 0.001));
                d.ok = xolotl::core::device_copy(d.t10, f.data(), NE * 4, cudaMemcpyHostToDevice) == cudaSuccess;
            }
            for (int t = 0; t < MAXT && d.ok; ++t) {
                for (int f = 0; f < (major >= 9 ? 4 : 2) && d.ok; ++f)
                    d.ok = cudaFuncSetAttribute(kKernels[f >> 1][f & 1][t], cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess;
#if XOLOTL_CUDA_CC >= 90
                d.ok = d.ok && (major < 9 || cudaFuncSetAttribute(kWideX[t], cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess);
                d.ok = d.ok && (major < 9 || cudaFuncSetAttribute(kWideX8[t], cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess);
#endif
            }
            cudaGetLastError();
            d.checked.store(true, std::memory_order_release);
        }
    }
    return d;
}

}  // namespace
}  // namespace xolotl::kernels
