// src/models/qwen4exp/kernels/hc_fused_wide.cuh - the wide-window kernels of hc_fused.cu in the int8-row form: x, down,
// lo, mix and up with mix as kernels over the whole window.  Included inside the host-side guard (FZ_DEV_ONLY unset).
#pragma once

#include "hc_fused_common.cuh"
#include "hc_fused_i8.cuh"
#include "hc_fused_kernel.cuh"
#include "hc_fused_prims.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace xolotl::kernels {
namespace {
#if XOLOTL_CUDA_CC >= 90

// ---------------------------------------------------------------- a wide window in the int8-row form
// More tokens than a tile: the read's stages as kernels over the whole window, each token's arithmetic the fused read's
// (cn_x, the int8-row chains, cn_lo's, the up epilogue's), so a token's outputs are the same bits as in a tile.
//   wide_x     per (half-stream, tile of MAXT tokens): x by cn_x, its sums of squares, its q8_1 blocks to xq, and the
//              w_inject rows over the half-stream (cn_dot)
//   wide_down  the int8-row w_down over each half-stream on int8 tensor cores: 64 rows x 32 tokens a block
//   wide_lo    per token: rs, lo (and its q8_1 blocks), inject
//   up         native_i8row_mmvq (native_mmvq.hpp), the same chain, the logits into xn (up to 32 tokens: upmix, below)
//   wide_mix   per token and column: R', the gates and mixed (and its q8_1 blocks), R <- R'
//   upmix      up and wide_mix as one kernel (up to 32 tokens): the logits on int8 tensor cores, the same chain
struct WideArgs {
    HcQ81* xq;     // [T][D / 32]
    float* cnp;    // [T][CN_HS][CN_ROWS]
    float* cns;    // [T][CN_HS]
    HcQ81* loq;    // [T][LR / 32]
    bool x_early;  // the x kernel releases its dependent at once
};
template <int T>
__global__ void __launch_bounds__(THREADS, 1) hc_wide_x_kernel(const __grid_constant__ HcLaunch L, WideArgs W, int t0) {
    extern __shared__ __align__(128) char smem[];
    __shared__ __align__(8) uint64_t dbars[WARPS];
    __shared__ float s_ssp[MAXT * WARPS];
    const int hs = blockIdx.x, tid = threadIdx.x;
    t0 += blockIdx.y * T;
    HcFusedArgs a = L.a;
    a.R += (size_t) t0 * D;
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
    CnXq xq;
    xq.qg = W.xq + (size_t) t0 * (D / 32) + hs * CN_XB;
    xq.qstride = D / 32;
    cn_x<T, 2>(a, hs, tid, smem, s_ssp, W.cns + (size_t) t0 * CN_HS, true, xq);
    if (inj) cn_dot<T>(cn_rows(a, di), tid, smem, dbars, 0, W.cnp + (size_t) t0 * CN_HS * CN_ROWS);
}
// rows [16 MT bx, +16 MT) of w_down over half-stream z for tokens [32 by, +32): the four warps are the four chains (warp w
// takes blocks kb = w, w + 4, ..: chain kb % 4, each in order), every block's exact integer dots by one mma.m16n8k32 a
// tile, chain w adding d_x times each; the warps' chains then meet in shared memory, (chain 0 + 1) + (chain 2 + 3), times
// the row's scale: the bits of one warp running all four chains. MT row tiles of 16 share a warp's token fragments.
template <int MT>
__global__ void __launch_bounds__(128) hc_wide_down_kernel(const int8_t* __restrict__ w8, WideArgs W, int T) {
    __shared__ float ex[4][MT][4][4][32];   // [chain][row tile][n tile][jj][lane]
    pdl_wait();
    pdl_launch_dependents();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t4 = lane & 3;
    const int hs = blockIdx.z, r0 = blockIdx.x * 16 * MT, n0 = blockIdx.y * 32;
    const int8_t* wa = w8 + (size_t) (r0 + g) * D + hs * CN_W + 4 * t4;
    float ch[MT][4][4] = {};
#pragma unroll
    for (int i = 0; i < CN_XB / 4; ++i) {
        const int kb = 4 * i + warp;
        uint32_t a[MT][4];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int8_t* p0 = wa + (size_t) (16 * m) * D + 32 * kb;
            a[m][0] = __ldg(reinterpret_cast<const uint32_t*>(p0));
            a[m][1] = __ldg(reinterpret_cast<const uint32_t*>(p0 + (size_t) 8 * D));
            a[m][2] = __ldg(reinterpret_cast<const uint32_t*>(p0 + 16));
            a[m][3] = __ldg(reinterpret_cast<const uint32_t*>(p0 + (size_t) 8 * D + 16));
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n = n0 + 8 * nt + g;
            const HcQ81* xb = W.xq + (size_t) (n < T ? n : 0) * (D / 32) + hs * CN_XB + kb;
            const uint32_t b0 = n < T ? *reinterpret_cast<const uint32_t*>(xb->qs + 4 * t4) : 0u;
            const uint32_t b1 = n < T ? *reinterpret_cast<const uint32_t*>(xb->qs + 16 + 4 * t4) : 0u;
            float dx[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int k = n0 + 8 * nt + 2 * t4 + q;
                dx[q] = k < T ? __low2float(W.xq[(size_t) k * (D / 32) + hs * CN_XB + kb].ds) : 0.0f;
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                int d[4];
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                    : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]), "r"(b0), "r"(b1), "r"(0));
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) ch[m][nt][jj] = fmaf(dx[jj & 1], float(d[jj]), ch[m][nt][jj]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) ex[warp][m][nt][jj][lane] = ch[m][nt][jj];
    __syncthreads();
    // warp w finishes n tile w
    const float* srow = reinterpret_cast<const float*>(w8 + (size_t) LR * D);
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float dw[2] = {__ldg(srow + r0 + 16 * m + g), __ldg(srow + r0 + 16 * m + g + 8)};
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int k = n0 + 8 * warp + 2 * t4 + (jj & 1), row = r0 + 16 * m + g + 8 * (jj >> 1);
            const float v = __fmul_rn(__fadd_rn(__fadd_rn(ex[0][m][warp][jj][lane], ex[1][m][warp][jj][lane]),
                                                __fadd_rn(ex[2][m][warp][jj][lane], ex[3][m][warp][jj][lane])),
                                      dw[jj >> 1]);
            if (k < T) W.cnp[((size_t) k * CN_HS + hs) * CN_ROWS + row] = v;
        }
    }
}
// token blockIdx.x: cn_lo's rs, lo and inject from the window's sums, and lo's q8_1 blocks (one row a thread: LR = THREADS)
__global__ void __launch_bounds__(THREADS) hc_wide_lo_kernel(const __grid_constant__ HcLaunch L, WideArgs W) {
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
    const int row = tid;
    float v = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) v = fmaf(rs_s[c], cnp[(2 * c) * CN_ROWS + row] + cnp[(2 * c + 1) * CN_ROWS + row], v);
    const float x = v / (float) HC;
    const float l = x / (1.0f + __expf(-x));
    a.lo[(size_t) k * LR + row] = l;
    hc_q8_1_store_i8(l, W.loq, k * (LR / 32) + (tid >> 5), tid & 31);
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
// token blockIdx.x, columns [256 blockIdx.y, +256): the up epilogue's arithmetic on the logits in xn
__global__ void __launch_bounds__(THREADS) hc_wide_mix_kernel(const __grid_constant__ HcLaunch L) {
    pdl_wait();
    pdl_launch_dependents();
    const HcFusedArgs& a = L.a;
    const int k = blockIdx.x, d = blockIdx.y * THREADS + threadIdx.x;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int i = c * N + d;
        float rv = a.R[(size_t) k * D + i];
        if (a.apply) rv = fmaf(bo_at<false>(a, k, d), 2.0f * sigmoidf_(a.inj_prev[k * HC + c] / (float) HC), rv);
        const float px = rv * a.w_norm[i];
        const float x = px * a.rs[k * HC + c];
        s = __fadd_rn(s, __fmul_rn(x, sigmoidf_(a.xn[(size_t) k * D + i])));   // the epilogue's stored gate, then its sum
        if (a.apply) a.R_out[(size_t) k * D + i] = rv;
    }
    a.mixed[(size_t) k * N + d] = s / (float) HC;
    if (a.xq != nullptr) hc_q8_1_store_native(s / (float) HC, static_cast<HcQ81*>(a.xq), k * (N / 32) + d / 32, threadIdx.x & 31);
}
// The up product and the mix in one kernel (the logits never reach memory): the same arithmetic as native_mmvq's int8-row
// chain (four chains of one block's integer dots times d_x, (c0 + c1) + (c2 + c3), times the row's scale) followed by
// the mix's. Tokens [8 NT by, +8 NT) and columns [32 bx, +32): warp w the columns 4 w .. 4 w + 3, its MMA tile's row
// 4 j + c the up row c N + d for column j (the weights' fragments held for the NT token tiles), so the four rows a
// column's mix sums over sit in the four lanes g % 4 of one lane group and the values meet by shuffles; a column group's
// q8_1 block is then formed a token a warp.
constexpr int UPMIX_NT = 1;   // token tiles of 8 a block
__global__ void __launch_bounds__(256) hc_wide_upmix_kernel(const __grid_constant__ HcLaunch L, WideArgs W, const int8_t* __restrict__ w8) {
    __shared__ float mx[8 * UPMIX_NT][32];
    const HcFusedArgs& a = L.a;
    const int T = a.T;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t4 = lane & 3;
    const int n0 = blockIdx.y * 8 * UPMIX_NT, d0 = blockIdx.x * 32;
    const int rowA = (g & 3) * N + d0 + 4 * warp + (g >> 2), rowB = ((g + 8) & 3) * N + d0 + 4 * warp + ((g + 8) >> 2);
    const int8_t* wa = w8 + (size_t) rowA * LR + 4 * t4;
    const int8_t* wb = w8 + (size_t) rowB * LR + 4 * t4;
    const float* srow = reinterpret_cast<const float*>(w8 + (size_t) D * LR);
    uint32_t aw[LR / 32][4];
#pragma unroll
    for (int kb = 0; kb < LR / 32; ++kb) {   // constant weights, ahead of the wait
        aw[kb][0] = __ldg(reinterpret_cast<const uint32_t*>(wa + 32 * kb));
        aw[kb][1] = __ldg(reinterpret_cast<const uint32_t*>(wb + 32 * kb));
        aw[kb][2] = __ldg(reinterpret_cast<const uint32_t*>(wa + 32 * kb + 16));
        aw[kb][3] = __ldg(reinterpret_cast<const uint32_t*>(wb + 32 * kb + 16));
    }
    const float scA = __ldg(srow + rowA), scB = __ldg(srow + rowB);
    pdl_wait();
    pdl_launch_dependents();
    float ch[UPMIX_NT][4][4] = {};
#pragma unroll
    for (int kb = 0; kb < LR / 32; ++kb) {
#pragma unroll
        for (int nt = 0; nt < UPMIX_NT; ++nt) {
            const int n = n0 + 8 * nt + g;
            const HcQ81* xb = W.loq + (size_t) (n < T ? n : 0) * (LR / 32) + kb;
            const uint32_t b0 = n < T ? *reinterpret_cast<const uint32_t*>(xb->qs + 4 * t4) : 0u;
            const uint32_t b1 = n < T ? *reinterpret_cast<const uint32_t*>(xb->qs + 16 + 4 * t4) : 0u;
            float dx[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int k = n0 + 8 * nt + 2 * t4 + q;
                dx[q] = k < T ? __low2float(W.loq[(size_t) k * (LR / 32) + kb].ds) : 0.0f;
            }
            int d[4];
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                : "r"(aw[kb][0]), "r"(aw[kb][1]), "r"(aw[kb][2]), "r"(aw[kb][3]), "r"(b0), "r"(b1), "r"(0));
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) ch[nt][kb & 3][jj] = fmaf(dx[jj & 1], float(d[jj]), ch[nt][kb & 3][jj]);
        }
    }
    const int c = g & 3, q = g >> 2;
#pragma unroll
    for (int nt = 0; nt < UPMIX_NT; ++nt) {
        float v[4];   // the logits of rows (g, g + 8) of tokens (2 t4, 2 t4 + 1) of the tile
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
            v[jj] = __fmul_rn(__fadd_rn(__fadd_rn(ch[nt][0][jj], ch[nt][1][jj]), __fadd_rn(ch[nt][2][jj], ch[nt][3][jj])), jj < 2 ? scA : scB);
        // lane (g = 4 q + c, t4) takes the item c: the four logits of its column and token, from the lanes (4 q + c', t4)
        float lg[4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) {
                const float x = __shfl_sync(0xffffffffu, v[r], (4 * q + cc) * 4 + t4);
                if (c == r) lg[cc] = x;
            }
        const int tl = 8 * nt + 2 * t4 + (c & 1), k = n0 + tl, dl = 4 * warp + 2 * (c >> 1) + q, d = d0 + dl;
        float m = 0.0f;
        if (k < T) {
            float sum = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                const int i = cc * N + d;
                float rv = a.R[(size_t) k * D + i];
                if (a.apply) rv = fmaf(bo_at<false>(a, k, d), 2.0f * sigmoidf_(a.inj_prev[k * HC + cc] / (float) HC), rv);
                const float px = rv * a.w_norm[i];
                const float x = px * a.rs[k * HC + cc];
                sum = __fadd_rn(sum, __fmul_rn(x, sigmoidf_(lg[cc])));
                if (a.apply) a.R_out[(size_t) k * D + i] = rv;
            }
            m = sum / (float) HC;
            a.mixed[(size_t) k * N + d] = m;
        }
        mx[tl][dl] = m;
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < UPMIX_NT; ++nt) {
        const int kt = n0 + 8 * nt + warp;
        if (a.xq != nullptr && kt < T)
            hc_q8_1_store_native(mx[8 * nt + warp][lane], static_cast<HcQ81*>(a.xq), kt * (N / 32) + d0 / 32, lane);
    }
}
using WideXFn = void (*)(HcLaunch, WideArgs, int);
constexpr WideXFn kWideX[MAXT] = {hc_wide_x_kernel<1>, hc_wide_x_kernel<2>, hc_wide_x_kernel<3>, hc_wide_x_kernel<4>,
                                   hc_wide_x_kernel<5>, hc_wide_x_kernel<6>, hc_wide_x_kernel<7>, hc_wide_x_kernel<8>};
#endif  // XOLOTL_CUDA_CC >= 90

}  // namespace
}  // namespace xolotl::kernels
