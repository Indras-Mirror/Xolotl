// src/models/qwen4exp/kernels/hc8_gr.cu - the hyper-connection read on the matrices' 8-bit copies (int8, one f16 scale per 32
// values of a row; hc_fused.hpp) for every caller that does not run hc_fused_read: fused_gr_read, fused_gr_read_multi
// and gr_read hand such matrices here.  Two kernels, with R' = R + bo_prev * 2 sigmoid(inj_prev / hc) when a write
// is pending (else R) and rs[c] = rsqrt(mean(R'[c]^2) + eps):
//
//   down : lo[k] = silu((q_down[k] . xn) / hc),  inject[c] = q_inject[c] . xn,  xn = R' * w_norm * rs, and rs
//   up   : mixed[d] = mean_c xn[c,d] * sigmoid(q_up[c*n_embd + d] . lo), and R' into R_out
//
// Every token's values come from the same operations in the same order whatever the token count.
#include "xolotl/models/qwen4exp/kernels/fused_gr.hpp"
#include "xolotl/models/qwen4exp/kernels/hc_fused.hpp"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include "xolotl/log.hpp"

namespace xolotl::kernels {
namespace {

#if XOLOTL_CUDA_CC >= 90
constexpr int MT = kHc8MaxT;
constexpr int TILE = 8;   // tokens a CTA takes; a wider window runs its tiles side by side (grid z)
constexpr int MAX_HC = 4;
constexpr int MAX_LR = 512;
constexpr int G8 = 32;
constexpr int DOWN_ROWS = 4;      // rows per cluster (even)
constexpr int DOWN_THREADS = 256;   // two halves of one stream's columns
constexpr int UP_THREADS = 256;

struct Hc8Gr {
    const float* R[MT];
    float* R_out[MT];
    const float* bo[MT];
    const float* inj_prev[MT];
    float* lo[MT];
    float* rs[MT];
    float* inj_out[MT];
    float* mixed[MT];
    const float* w_norm;
    const int8_t* qd;
    const uint16_t* sd;
    const int8_t* qu;
    const uint16_t* su;
    const int8_t* qi;
    const uint16_t* si;
    int sd_row, su_row, si_row;
    int T, n, hc, lr, ninj;
    int t_base;   // the launch's first token; tile z takes tokens t_base + z * TT ..
    bool apply;
    float eps;
};

__device__ __forceinline__ float s8(uint32_t w, int j) { return (float) (int) (int8_t) (w >> (8 * j)); }
__device__ __forceinline__ float f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// The pending write's weight for stream c of token t: R' = R + bo * w.
__device__ __forceinline__ float pend_w(const Hc8Gr& p, int t, int c) {
    return 2.0f / (1.0f + expf(-p.inj_prev[t][c] / (float) p.hc));
}

// A warp's P values summed over its 32 lanes as a reduce-scatter: lane l ends with the total of value index (l >> (5 -
// log2 P)).  Each total is the same tree as the full butterfly (pairs at lane distance 16, 8, 4, 2, 1, and a + b is b + a),
// so the bits do not depend on P.
template <int P>
__device__ __forceinline__ float warp_reduce_scatter(float (&v)[P], int lane) {
    static_assert(P >= 1 && P <= 32 && (P & (P - 1)) == 0, "a power of two up to 32");
    int o = 16;
#pragma unroll
    for (int m = P; m > 1; m >>= 1, o >>= 1) {
        const bool upper = (lane & o) != 0;
#pragma unroll
        for (int i = 0; i < m / 2; ++i) {
            const float send = upper ? v[i] : v[i + m / 2];
            const float keep = upper ? v[i + m / 2] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    float x = v[0];
#pragma unroll
    for (; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
__host__ __device__ constexpr int pow2_at_least(int x) { return x <= 1 ? 1 : 2 * pow2_at_least((x + 1) / 2); }
__host__ __device__ constexpr int log2_of(int p) { return p <= 1 ? 0 : 1 + log2_of(p / 2); }

// A cluster of MAX_HC CTAs takes DOWN_ROWS rows of [q_down; q_inject]: CTA c the columns of stream c (its dot products,
// unscaled, and the stream's sum of squares), then CTA c finishes the rows r with r % MAX_HC == c from all the streams'
// partials in the cluster's shared memory, scaling each stream's by its rsqrt.  So each CTA moves one stream's
// activations once, and nothing goes through global memory or atomics.  A thread takes 4-column slices, consecutive
// threads consecutive slices (every load coalesced).  Cluster 0 writes rs.
#if XOLOTL_CUDA_CC >= 90
template <int TT>
__device__ void hc8_down(const Hc8Gr& p, int c, int grp) {
    namespace cg = cooperative_groups;
    constexpr int NW = DOWN_THREADS / 32;
    __shared__ float red[NW][DOWN_ROWS + 1][TT];   // the rows' dot products, then the sum of squares
    __shared__ float part[DOWN_ROWS + 1][TT];
    cg::cluster_group cl = cg::this_cluster();
    const int D = p.n * p.hc, nrows = p.lr + p.ninj, ns = p.n / 4;
    const int8_t* q[DOWN_ROWS];
    const uint16_t* s[DOWN_ROWS];
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r) {
        const int k = min(grp * DOWN_ROWS + r, nrows - 1);
        if (k < p.lr) { q[r] = p.qd + (size_t) k * D; s[r] = p.sd + (size_t) k * p.sd_row; }
        else { q[r] = p.qi + (size_t) (k - p.lr) * D; s[r] = p.si + (size_t) (k - p.lr) * p.si_row; }
    }
    const int t0 = p.t_base + (int) blockIdx.z * TT;
    float acc[DOWN_ROWS + 1][TT], wt[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        wt[t] = (p.apply && c < p.hc) ? pend_w(p, t0 + t, c) : 0.0f;
#pragma unroll
        for (int r = 0; r <= DOWN_ROWS; ++r) acc[r][t] = 0.0f;
    }
    if (c < p.hc) {
        for (int sl = threadIdx.x; sl < ns; sl += DOWN_THREADS) {
            const int cn = 4 * sl, col0 = c * p.n + cn, g = col0 / G8;
            const float4 wn = *reinterpret_cast<const float4*>(p.w_norm + col0);
            float wq[DOWN_ROWS][4];
#pragma unroll
            for (int r = 0; r < DOWN_ROWS; ++r) {
                const uint32_t w = *reinterpret_cast<const uint32_t*>(q[r] + col0);
                const float sc = f16f(s[r][g]);
                wq[r][0] = s8(w, 0) * wn.x * sc; wq[r][1] = s8(w, 1) * wn.y * sc;
                wq[r][2] = s8(w, 2) * wn.z * sc; wq[r][3] = s8(w, 3) * wn.w * sc;
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                {
                    float4 v = *reinterpret_cast<const float4*>(p.R[t0 + t] + col0);
                    if (p.apply) {
                        const float4 b = *reinterpret_cast<const float4*>(p.bo[t0 + t] + cn);
                        v.x = fmaf(b.x, wt[t], v.x); v.y = fmaf(b.y, wt[t], v.y);
                        v.z = fmaf(b.z, wt[t], v.z); v.w = fmaf(b.w, wt[t], v.w);
                    }
                    float sq = v.x * v.x;
                    sq = fmaf(v.y, v.y, sq); sq = fmaf(v.z, v.z, sq); sq = fmaf(v.w, v.w, sq);
                    acc[DOWN_ROWS][t] += sq;
#pragma unroll
                    for (int r = 0; r < DOWN_ROWS; ++r) {
                        float d = wq[r][0] * v.x;
                        d = fmaf(wq[r][1], v.y, d); d = fmaf(wq[r][2], v.z, d); d = fmaf(wq[r][3], v.w, d);
                        acc[r][t] += d;
                    }
                }
            }
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    {   // the rows' dot products (value r * TT + t), then the sums of squares (value t), as reduce-scatters
        constexpr int P1 = pow2_at_least(DOWN_ROWS * TT), P2 = pow2_at_least(TT);
        static_assert(P1 <= 32, "a warp holds every row's dot products");
        float v1[P1], v2[P2];
#pragma unroll
        for (int i = 0; i < P1; ++i) v1[i] = i < DOWN_ROWS * TT ? acc[i / TT][i % TT] : 0.0f;
#pragma unroll
        for (int i = 0; i < P2; ++i) v2[i] = i < TT ? acc[DOWN_ROWS][i] : 0.0f;
        constexpr int S1 = 5 - log2_of(P1), S2 = 5 - log2_of(P2);
        const float t1 = warp_reduce_scatter<P1>(v1, lane), t2 = warp_reduce_scatter<P2>(v2, lane);
        const int i1 = lane >> S1, i2 = lane >> S2;
        if ((lane & ((1 << S1) - 1)) == 0 && i1 < DOWN_ROWS * TT) red[warp][i1 / TT][i1 % TT] = t1;
        if ((lane & ((1 << S2) - 1)) == 0 && i2 < TT) red[warp][DOWN_ROWS][i2] = t2;
    }
    __syncthreads();
    if (threadIdx.x < (DOWN_ROWS + 1) * TT) {
        const int r = threadIdx.x / TT, t = threadIdx.x % TT;
        float v = 0.0f;
        for (int w = 0; w < NW; ++w) v += red[w][r][t];
        part[r][t] = v;
    }
    cl.sync();
    for (int i = threadIdx.x; i < DOWN_ROWS * TT; i += DOWN_THREADS) {
        const int r = i / TT, t = i % TT, k = grp * DOWN_ROWS + r;
        if (r % MAX_HC != c || k >= nrows) continue;
        float v = 0.0f;
        for (int cc = 0; cc < p.hc; ++cc) {
            const float* rp = cl.map_shared_rank(&part[0][0], cc);
            v = fmaf(rsqrtf(rp[DOWN_ROWS * TT + t] / (float) p.n + p.eps), rp[r * TT + t], v);
        }
        if (k < p.lr) {
            const float x = v / (float) p.hc;
            p.lo[t0 + t][k] = x / (1.0f + expf(-x));
        } else {
            p.inj_out[t0 + t][k - p.lr] = v;
        }
    }
    if (grp == 0 && c < p.hc && threadIdx.x < TT)
        p.rs[t0 + threadIdx.x][c] = rsqrtf(part[DOWN_ROWS][threadIdx.x] / (float) p.n + p.eps);
    cl.sync();   // the other CTAs have read this one's partials
}
template <int TT>
__global__ void __cluster_dims__(MAX_HC, 1, 1) __launch_bounds__(DOWN_THREADS) hc8_down_kernel(Hc8Gr p) {
    hc8_down<TT>(p, blockIdx.x, blockIdx.y);
}

// One warp per output column d: the hc rows c*n + d as 16-byte chunks spread over the lanes, loaded before lo is staged in
// shared memory; a lane reads its chunk's lo values in a rotated order so the lanes of a phase hit distinct banks.  Then
// lane t writes token t's mixed value and, with a pending write, R' of that column (only this warp touches those values,
// so R_out may be R).
__device__ __forceinline__ uint32_t pick4(const uint4& w, int j) {
    return j == 0 ? w.x : j == 1 ? w.y : j == 2 ? w.z : w.w;
}
template <int TT>
__device__ void hc8_up(const Hc8Gr& p, int blk) {
    constexpr int MAXCH = MAX_HC * MAX_LR / 16 / 32;   // chunks per lane at most
    constexpr int P = pow2_at_least(MAX_HC * TT);
    __shared__ __align__(16) float slo[TT * MAX_LR];
    const int lr = p.lr, U = lr / 16, nch = p.hc * U;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int d = blk * (UP_THREADS / 32) + warp;
    uint4 w[MAXCH];
    float sc[MAXCH];
    float xr[MAX_HC], xb = 0.0f, xw[MAX_HC], xs[MAX_HC];   // lane t: token t's R, bo, w_norm and rs for this column
    const int t0 = p.t_base + (int) blockIdx.z * TT;
    if (d < p.n && lane < TT) {
        const float* R = p.R[t0];
        const float* bo = p.bo[t0];
        const float* rs = p.rs[t0];
#pragma unroll
        for (int tt = 1; tt < TT; ++tt)
            if (tt == lane) { R = p.R[t0 + tt]; bo = p.bo[t0 + tt]; rs = p.rs[t0 + tt]; }
        if (p.apply) xb = bo[d];
#pragma unroll
        for (int c = 0; c < MAX_HC; ++c) {
            const size_t i = (size_t) min(c, p.hc - 1) * p.n + d;
            xr[c] = R[i]; xw[c] = p.w_norm[i]; xs[c] = rs[min(c, p.hc - 1)];
        }
    }
    if (d < p.n) {
#pragma unroll
        for (int j = 0; j < MAXCH; ++j) {
            const int idx = lane + 32 * j;
            if (idx < nch) {
                const int c = idx / U, k = idx - c * U;
                const size_t row = (size_t) c * p.n + d;
                w[j] = reinterpret_cast<const uint4*>(p.qu + row * lr)[k];
                sc[j] = f16f(p.su[row * p.su_row + (16 * k) / G8]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t)
        for (int i = threadIdx.x; i < lr; i += blockDim.x) slo[t * lr + i] = p.lo[t0 + t][i];
    __syncthreads();
    if (d >= p.n) return;
    float part[P];   // value c * TT + t
#pragma unroll
    for (int i = 0; i < P; ++i) part[i] = 0.0f;
#pragma unroll
    for (int j = 0; j < MAXCH; ++j) {
        const int idx = lane + 32 * j;
        if (idx < nch) {
            const int c = idx / U, k = idx - c * U;
            float qf[16];   // in the lane's rotated order
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const uint32_t ww = pick4(w[j], (jj + lane) & 3);
#pragma unroll
                for (int b = 0; b < 4; ++b) qf[4 * jj + b] = s8(ww, b);
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float* lt = slo + t * lr + 16 * k;
                float v = 0.0f;
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const float4 l = *reinterpret_cast<const float4*>(lt + 4 * ((jj + lane) & 3));
                    v = fmaf(qf[4 * jj], l.x, v);
                    v = fmaf(qf[4 * jj + 1], l.y, v);
                    v = fmaf(qf[4 * jj + 2], l.z, v);
                    v = fmaf(qf[4 * jj + 3], l.w, v);
                }
#pragma unroll
                for (int cc = 0; cc < MAX_HC; ++cc)
                    if (cc == c) part[cc * TT + t] = fmaf(sc[j], v, part[cc * TT + t]);
            }
        }
    }
    constexpr int SH = 5 - log2_of(P);
    const float tot = warp_reduce_scatter<P>(part, lane);   // value lane >> SH
    float g[MAX_HC];
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c) g[c] = __shfl_sync(0xffffffffu, tot, ((c * TT + min(lane, TT - 1)) << SH) & 31);
    if (lane < TT) {
        const int t = lane;
        float m = 0.0f;
#pragma unroll
        for (int c = 0; c < MAX_HC; ++c) {
            if (c < p.hc) {
                float v = xr[c];
                if (p.apply) {
                    v = fmaf(xb, pend_w(p, t0 + t, c), v);
                    p.R_out[t0 + t][(size_t) c * p.n + d] = v;
                }
                const float xn = v * xw[c] * xs[c];
                m = fmaf(xn, 1.0f / (1.0f + expf(-g[c])), m);
            }
        }
        float* mixed = p.mixed[t0];
#pragma unroll
        for (int tt = 1; tt < TT; ++tt) if (tt == t) mixed = p.mixed[t0 + tt];
        mixed[d] = m / (float) p.hc;
    }
}
template <int TT>
__global__ void __launch_bounds__(UP_THREADS) hc8_up_kernel(Hc8Gr p) { hc8_up<TT>(p, blockIdx.x); }

#endif  // XOLOTL_CUDA_CC >= 90

#else
constexpr int MT = kFusedGrMaxT;
constexpr int MAX_HC = 4;
constexpr int MAX_LR = 512;
constexpr int G8 = 32;
constexpr int DOWN_ROWS = 2;      // rows per down CTA
constexpr int DOWN_THREADS = 160;
constexpr int UP_THREADS = 256;

struct Hc8Gr {
    const float* R[MT];
    float* R_out[MT];
    const float* bo[MT];
    const float* inj_prev[MT];
    float* lo[MT];
    float* rs[MT];
    float* inj_out[MT];
    float* mixed[MT];
    const float* w_norm;
    const int8_t* qd;
    const uint16_t* sd;
    const int8_t* qu;
    const uint16_t* su;
    const int8_t* qi;
    const uint16_t* si;
    int sd_row, su_row, si_row;
    int T, n, hc, lr, ninj;
    bool apply;
    float eps;
};

__device__ __forceinline__ const float* src_of(const Hc8Gr& p, int t) { return p.apply ? p.R_out[t] : p.R[t]; }
__device__ __forceinline__ float s8(uint32_t w, int j) { return (float) (int) (int8_t) (w >> (8 * j)); }
__device__ __forceinline__ float f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// one CTA per (stream, token)
__device__ void hc8_norm(const Hc8Gr& p, int c, int t) {
    __shared__ float red[32];
    const int n = p.n;
    const float* r = p.R[t] + (size_t) c * n;
    float w = 0.0f;
    if (p.apply) w = 2.0f / (1.0f + expf(-p.inj_prev[t][c] / (float) p.hc));
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = r[i];
        if (p.apply) {
            v = fmaf(p.bo[t][i], w, v);
            p.R_out[t][(size_t) c * n + i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int k = 0; k < (int) (blockDim.x >> 5); ++k) s += red[k];
        p.rs[t][c] = rsqrtf(s / (float) n + p.eps);
    }
}
__global__ void hc8_norm_kernel(Hc8Gr p) { hc8_norm(p, blockIdx.x, blockIdx.y); }

// DOWN_ROWS rows of [q_down; q_inject] per CTA; a thread takes whole scale groups
__device__ void hc8_down(const Hc8Gr& p, int blk) {
    __shared__ float red[DOWN_THREADS / 32][DOWN_ROWS][MT];
    const int D = p.n * p.hc, gpr = D / G8, nrows = p.lr + p.ninj;
    const int8_t* q[DOWN_ROWS];
    const uint16_t* s[DOWN_ROWS];
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r) {
        const int k = min(blk * DOWN_ROWS + r, nrows - 1);
        if (k < p.lr) { q[r] = p.qd + (size_t) k * D; s[r] = p.sd + (size_t) k * p.sd_row; }
        else { q[r] = p.qi + (size_t) (k - p.lr) * D; s[r] = p.si + (size_t) (k - p.lr) * p.si_row; }
    }
    float acc[DOWN_ROWS][MT];
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r)
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[r][t] = 0.0f;
    for (int g = threadIdx.x; g < gpr; g += blockDim.x) {
        const int col0 = g * G8, c = col0 / p.n;
        float wq[DOWN_ROWS][G8];
        float sc[DOWN_ROWS];
        {
            float wn[G8];
            const float4* w4 = reinterpret_cast<const float4*>(p.w_norm + col0);
#pragma unroll
            for (int j = 0; j < G8 / 4; ++j) {
                const float4 v = w4[j];
                wn[4 * j] = v.x; wn[4 * j + 1] = v.y; wn[4 * j + 2] = v.z; wn[4 * j + 3] = v.w;
            }
#pragma unroll
            for (int r = 0; r < DOWN_ROWS; ++r) {
                const uint4 a = reinterpret_cast<const uint4*>(q[r] + col0)[0];
                const uint4 b = reinterpret_cast<const uint4*>(q[r] + col0)[1];
                const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                for (int i = 0; i < G8; ++i) wq[r][i] = s8(w[i >> 2], i & 3) * wn[i];
                sc[r] = f16f(s[r][g]);
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < p.T) {
                const float4* x4 = reinterpret_cast<const float4*>(src_of(p, t) + col0);
                float d[DOWN_ROWS];
#pragma unroll
                for (int r = 0; r < DOWN_ROWS; ++r) d[r] = 0.0f;
#pragma unroll
                for (int j = 0; j < G8 / 4; ++j) {
                    const float4 v = x4[j];
#pragma unroll
                    for (int r = 0; r < DOWN_ROWS; ++r) {
                        d[r] = fmaf(wq[r][4 * j], v.x, d[r]);
                        d[r] = fmaf(wq[r][4 * j + 1], v.y, d[r]);
                        d[r] = fmaf(wq[r][4 * j + 2], v.z, d[r]);
                        d[r] = fmaf(wq[r][4 * j + 3], v.w, d[r]);
                    }
                }
                const float rs = p.rs[t][c];
#pragma unroll
                for (int r = 0; r < DOWN_ROWS; ++r) acc[r][t] = fmaf(sc[r] * rs, d[r], acc[r][t]);
            }
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r)
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < p.T) {
                float v = acc[r][t];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) red[warp][r][t] = v;
            }
        }
    __syncthreads();
    if (threadIdx.x < DOWN_ROWS * MT) {
        const int r = threadIdx.x / MT, t = threadIdx.x % MT, k = blk * DOWN_ROWS + r;
        if (t < p.T && k < nrows) {
            float v = 0.0f;
            for (int w = 0; w < (int) (blockDim.x >> 5); ++w) v += red[w][r][t];
            if (k < p.lr) {
                const float x = v / (float) p.hc;
                p.lo[t][k] = x / (1.0f + expf(-x));
            } else {
                p.inj_out[t][k - p.lr] = v;
            }
        }
    }
}
__global__ void __launch_bounds__(DOWN_THREADS) hc8_down_kernel(Hc8Gr p) { hc8_down(p, blockIdx.x); }

// one warp per output column d: the hc rows c*n + d, lo staged in shared memory; a lane takes 4-value chunks
__device__ void hc8_up(const Hc8Gr& p, int blk) {
    __shared__ __align__(16) float slo[MT * MAX_LR];
    const int lr = p.lr;
    for (int i = threadIdx.x; i < p.T * lr; i += blockDim.x) slo[i] = p.lo[i / lr][i % lr];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int d = blk * (UP_THREADS / 32) + warp;
    if (d >= p.n) return;
    const int nch = lr / 4;   // chunks of 4 per row
    float part[MAX_HC][MT];
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c)
#pragma unroll
        for (int t = 0; t < MT; ++t) part[c][t] = 0.0f;
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c) {
        if (c < p.hc) {
            const size_t row = (size_t) c * p.n + d;
            const uint32_t* qr = reinterpret_cast<const uint32_t*>(p.qu + row * lr);
            const uint16_t* sr = p.su + row * p.su_row;
#pragma unroll
            for (int j = 0; j < MAX_LR / 128; ++j) {
                const int ch = lane + 32 * j;
                if (ch < nch) {
                    const uint32_t w = qr[ch];
                    const float sc = f16f(sr[ch / (G8 / 4)]);
                    const float q0 = s8(w, 0), q1 = s8(w, 1), q2 = s8(w, 2), q3 = s8(w, 3);
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        if (t < p.T) {
                            const float4 l = *reinterpret_cast<const float4*>(slo + t * lr + 4 * ch);
                            float v = q0 * l.x;
                            v = fmaf(q1, l.y, v);
                            v = fmaf(q2, l.z, v);
                            v = fmaf(q3, l.w, v);
                            part[c][t] = fmaf(sc, v, part[c][t]);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c)
#pragma unroll
        for (int t = 0; t < MT; ++t)
            if (c < p.hc && t < p.T)
                for (int o = 16; o > 0; o >>= 1) part[c][t] += __shfl_xor_sync(0xffffffffu, part[c][t], o);
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < p.T && lane == t) {
            const float* src = src_of(p, t);
            float m = 0.0f;
#pragma unroll
            for (int c = 0; c < MAX_HC; ++c) {
                if (c < p.hc) {
                    const size_t i = (size_t) c * p.n + d;
                    const float xn = src[i] * p.w_norm[i] * p.rs[t][c];
                    m = fmaf(xn, 1.0f / (1.0f + expf(-part[c][t])), m);
                }
            }
            p.mixed[t][d] = m / (float) p.hc;
        }
    }
}
__global__ void __launch_bounds__(UP_THREADS) hc8_up_kernel(Hc8Gr p) { hc8_up(p, blockIdx.x); }
#endif

}  // namespace

bool hc8_gr_read_multi(const FusedGrArgs* a, int n_tok, int64_t n_embd, int64_t hc, void* stream) {
#if XOLOTL_CUDA_CC < 90
    if (!hc8_enabled() || n_tok < 1 || a == nullptr) return false;
    Hc8View vd, vu, vi;
    if (!hc8_view(a[0].w_down, vd)) return false;
    const bool inj = a[0].w_inject != nullptr;
    const int64_t D = n_embd * hc;
    const bool have = hc8_view(a[0].w_up, vu) && (!inj || hc8_view(a[0].w_inject, vi));
    if (!have) {
        if (vd.owned || vu.owned) {
            xolotl::log::error("xolotl", "hc8_gr_read: a read's matrices are not all 8-bit copies");
            std::exit(1);
        }
        return false;
    }
    if (n_tok > kHc8MaxT || hc < 1 || hc > MAX_HC || vd.cols != D || vu.rows != D || vu.cols != vd.rows || vd.rows > MAX_LR ||
        (inj && (vi.rows != hc || vi.cols != D)) || n_embd % G8 != 0) {
        xolotl::log::error("xolotl", "hc8_gr_read: unsupported geometry (%d tokens, n_embd %lld, hc %lld, lr %d)", n_tok,
                     (long long) n_embd, (long long) hc, vd.rows);
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    for (int t0 = 0; t0 < n_tok; t0 += MT) {
        const int nt = std::min(MT, n_tok - t0);
        Hc8Gr p{};
        for (int t = 0; t < nt; ++t) {
            const FusedGrArgs& x = a[t0 + t];
            if (!x.R || !x.w_norm || !x.lo || !x.rs || !x.mixed || (inj && !x.inject_out) || x.apply != a[0].apply ||
                (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
                x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm) {
                xolotl::log::error("xolotl", "hc8_gr_read: invalid arguments for token %d", t0 + t);
                std::exit(1);
            }
            p.R[t] = x.R; p.R_out[t] = x.R_out; p.bo[t] = x.bo_prev; p.inj_prev[t] = x.inj_prev;
            p.lo[t] = x.lo; p.rs[t] = x.rs; p.inj_out[t] = x.inject_out; p.mixed[t] = x.mixed;
        }
        p.w_norm = a[0].w_norm;
        p.qd = vd.q; p.sd = vd.s; p.sd_row = vd.srow;
        p.qu = vu.q; p.su = vu.s; p.su_row = vu.srow;
        if (inj) { p.qi = vi.q; p.si = vi.s; p.si_row = vi.srow; }
        p.T = nt; p.n = (int) n_embd; p.hc = (int) hc; p.lr = vd.rows; p.ninj = inj ? (int) hc : 0;
        p.apply = a[0].apply; p.eps = a[0].eps;
        hc8_norm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, st>>>(p);
        hc8_down_kernel<<<(unsigned) ((p.lr + p.ninj + DOWN_ROWS - 1) / DOWN_ROWS), DOWN_THREADS, 0, st>>>(p);
        hc8_up_kernel<<<(unsigned) ((n_embd + UP_THREADS / 32 - 1) / (UP_THREADS / 32)), UP_THREADS, 0, st>>>(p);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "hc8_gr_read: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#else
    if (!hc8_enabled() || n_tok < 1 || a == nullptr) return false;
    Hc8View vd, vu, vi;
    if (!hc8_view(a[0].w_down, vd)) return false;
    const bool inj = a[0].w_inject != nullptr;
    const int64_t D = n_embd * hc;
    const bool have = hc8_view(a[0].w_up, vu) && (!inj || hc8_view(a[0].w_inject, vi));
    if (!have) {
        if (vd.owned || vu.owned) {
            xolotl::log::error("xolotl", "hc8_gr_read: a read's matrices are not all 8-bit copies");
            std::exit(1);
        }
        return false;
    }
    if (n_tok > MT || hc < 1 || hc > MAX_HC || vd.cols != D || vu.rows != D || vu.cols != vd.rows || vd.rows > MAX_LR ||
        (inj && (vi.rows != hc || vi.cols != D)) || n_embd % G8 != 0) {
        xolotl::log::error("xolotl", "hc8_gr_read: unsupported geometry (%d tokens, n_embd %lld, hc %lld, lr %d)", n_tok,
                     (long long) n_embd, (long long) hc, vd.rows);
        std::exit(1);
    }
    Hc8Gr p{};
    for (int t = 0; t < n_tok; ++t) {
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !x.lo || !x.rs || !x.mixed || (inj && !x.inject_out) || x.apply != a[0].apply ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm) {
            xolotl::log::error("xolotl", "hc8_gr_read: invalid arguments for token %d", t);
            std::exit(1);
        }
        p.R[t] = x.R; p.R_out[t] = x.R_out; p.bo[t] = x.bo_prev; p.inj_prev[t] = x.inj_prev;
        p.lo[t] = x.lo; p.rs[t] = x.rs; p.inj_out[t] = x.inject_out; p.mixed[t] = x.mixed;
    }
    p.w_norm = a[0].w_norm;
    p.qd = vd.q; p.sd = vd.s; p.sd_row = vd.srow;
    p.qu = vu.q; p.su = vu.s; p.su_row = vu.srow;
    if (inj) { p.qi = vi.q; p.si = vi.s; p.si_row = vi.srow; }
    p.T = n_tok; p.n = (int) n_embd; p.hc = (int) hc; p.lr = vd.rows; p.ninj = inj ? (int) hc : 0;
    p.apply = a[0].apply; p.eps = a[0].eps;
    cudaStream_t st = (cudaStream_t) stream;
    const unsigned rows = (unsigned) ((p.lr + p.ninj + DOWN_ROWS - 1) / DOWN_ROWS);
    const unsigned cols = (unsigned) ((n_embd + UP_THREADS / 32 - 1) / (UP_THREADS / 32));
    // whole tiles of 8 tokens side by side in one launch pair, then the rest: every token's values are the same
    // operations whatever its tile or the window's width
    const int full = n_tok / TILE, rest = n_tok % TILE;
    if (full > 0) {
        p.t_base = 0;
        hc8_down_kernel<TILE><<<dim3((unsigned) MAX_HC, rows, (unsigned) full), DOWN_THREADS, 0, st>>>(p);
        hc8_up_kernel<TILE><<<dim3(cols, 1, (unsigned) full), UP_THREADS, 0, st>>>(p);
    }
    p.t_base = full * TILE;
    const dim3 down_grid((unsigned) MAX_HC, rows), up_grid(cols);
    switch (rest) {
        case 0: break;
        case 1: hc8_down_kernel<1><<<down_grid, DOWN_THREADS, 0, st>>>(p); hc8_up_kernel<1><<<up_grid, UP_THREADS, 0, st>>>(p); break;
        case 2: hc8_down_kernel<2><<<down_grid, DOWN_THREADS, 0, st>>>(p); hc8_up_kernel<2><<<up_grid, UP_THREADS, 0, st>>>(p); break;
        case 3: hc8_down_kernel<3><<<down_grid, DOWN_THREADS, 0, st>>>(p); hc8_up_kernel<3><<<up_grid, UP_THREADS, 0, st>>>(p); break;
        case 4: hc8_down_kernel<4><<<down_grid, DOWN_THREADS, 0, st>>>(p); hc8_up_kernel<4><<<up_grid, UP_THREADS, 0, st>>>(p); break;
        case 5: hc8_down_kernel<5><<<down_grid, DOWN_THREADS, 0, st>>>(p); hc8_up_kernel<5><<<up_grid, UP_THREADS, 0, st>>>(p); break;
        case 6: hc8_down_kernel<6><<<down_grid, DOWN_THREADS, 0, st>>>(p); hc8_up_kernel<6><<<up_grid, UP_THREADS, 0, st>>>(p); break;
        default: hc8_down_kernel<7><<<down_grid, DOWN_THREADS, 0, st>>>(p); hc8_up_kernel<7><<<up_grid, UP_THREADS, 0, st>>>(p); break;
    }
    static_assert(TILE == 8, "one instantiation per token count below a tile");
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "hc8_gr_read: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#endif
}

}  // namespace xolotl::kernels
