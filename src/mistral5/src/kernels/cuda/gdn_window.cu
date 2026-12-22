// src/kernels/cuda/gdn_window.cu - see include/basalt/kernels/gdn_window.hpp: the recurrence stage.
//
// Built with the flags of verify_kernels.cu, whose kernels it fuses: gdn_conv_l2_multi (conv1d + SiLU + q/k L2
// norm), gdn_ab_multi (alpha/beta gates), gdn_step_norm_multi (the recurrence and the gated RMS norm).  The q8_1 of
// the output is native_quantize_q8_1's (a fast-math file), its two divisions written as the instruction it uses.
//
// A cluster of four blocks per value head; block `rank` owns state columns [32 rank, 32 rank + 32), thread
// (warp rg, lane c) the rows [32 rg, 32 rg + 32) of column 32 rank + c, as gdn_step_commit_kernel splits them.
// Each column's sums are the reference's: four 32-row fmaf chains added in row-group order.  The head's RMS norm
// adds the four warps' butterflies in rank order through distributed shared memory; rank 0 computes alpha, rank 1
// beta, and the others read them the same way.  The state and every constant are loaded before the grid
// dependency wait (the window never writes the state).
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace cg = cooperative_groups;

namespace basalt::kernels {
namespace {

constexpr int S = 128;   // state size
constexpr int RG = 4;    // row groups
constexpr int RPG = S / RG;

struct Q81 {
    half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ float div_approx_ftz(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// q8_1_quant with native_mmvq.cu's division
__device__ __forceinline__ int8_t q8_1_quant_fm(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(div_approx_ftz(xi, d));
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

// conv1d over [hist(3) | x_0 .. x_t] of one channel (xv[t] = its raw projection of token t), then SiLU:
// gdn_conv_l2_multi_kernel's expression
template<int MAXT>
__device__ __forceinline__ float conv_silu(const float (&hist)[3], const float (&w)[4], const float (&xv)[MAXT], int t) {
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;
        win[j] = src < 3 ? hist[src] : xv[src - 3];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = xv[t];
    float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + x * w[3];
    return sum / (1.0f + __expf(-sum));
}

template<int MAXT>
__device__ __forceinline__ float conv_silu_tree(const float (&hist)[3], const float (&w)[4], const float (&xv)[MAXT],
                                                int t, const int32_t* par) {
    const int p1 = par[t];
    const int p2 = p1 >= 0 ? par[p1] : -1;
    const int p3 = p2 >= 0 ? par[p2] : -1;
    const float v2 = p1 >= 0 ? xv[p1] : hist[2];
    const float v1 = p2 >= 0 ? xv[p2] : (p1 >= 0 ? hist[2] : hist[1]);
    const float v0 = p3 >= 0 ? xv[p3] : (p2 >= 0 ? hist[2] : (p1 >= 0 ? hist[1] : hist[0]));
    float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + xv[t] * w[3];
    return sum / (1.0f + __expf(-sum));
}

// per-phase %globaltimer of each block's thread 0 (a bench hook; null in the engine)
__device__ __forceinline__ void stamp(const DecRecArgs& a, int i) {
    if (a.stamps == nullptr || threadIdx.x != 0) return;
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    a.stamps[blockIdx.x * 10 + i] = t;
}

// the rows a kernel of MAXT rows keeps in shared memory: 8 up to 8 rows (one layout for every narrow window), else MAXT
__host__ __device__ constexpr int rec_rows(int maxt) { return maxt <= 8 ? 8 : maxt; }

template<int M>
struct RecSmemCore {
    float qn[M][S], kn[M][S];
    float v[M][32];
    float red_kv[RG][32], red_o[RG][32];
    float part[2][M][RG];   // the q/k L2 partials
    float g[M], b[M];
};

// NJ: uint4 of bf16 per lane in an alpha/beta row (its width / 256); M: rows (rec_rows)
template<int NJ, int M = 8, bool SPLIT = false>
struct RecSmem : RecSmemCore<M> {
    float oc[M][32];
    float wsum[M][4];       // every rank's sum of squares per token, pushed by the ranks
    uint4 wab[2][32 * NJ];         // the head's alpha and beta rows
};

template<int NJ, int M>
struct RecSmem<NJ, M, true> : RecSmemCore<M> {
    uint4 wab[2][32 * NJ];         // the head's alpha and beta rows
};

// alpha and beta of `head` for token t: gdn_ab_multi_unrolled_kernel's two sums, one warp, side by side over one read
// of the token's activations (80 per lane).  The rows' weights are in shared memory.
template<int NJ>
__device__ __forceinline__ void ab_pair(const DecRecArgs& a, const uint4 (&w_sm)[2][32 * NJ], int t, int lane, float dt,
                                        float sa, float& alpha, float& beta) {
    const float4* xt = reinterpret_cast<const float4*>(a.x + (size_t) t * a.n_embd);
    float u = 0.0f, v = 0.0f;
#pragma unroll
    for (int q = 0; q < NJ; ++q) {
        const int j = lane + 32 * q;
        const float4 xa = xt[2 * j], xb = xt[2 * j + 1];
        const uint4 w = w_sm[0][j], z = w_sm[1][j];
        u = fmaf(__uint_as_float(w.x << 16), xa.x, u); u = fmaf(__uint_as_float(w.x & 0xffff0000u), xa.y, u);
        u = fmaf(__uint_as_float(w.y << 16), xa.z, u); u = fmaf(__uint_as_float(w.y & 0xffff0000u), xa.w, u);
        u = fmaf(__uint_as_float(w.z << 16), xb.x, u); u = fmaf(__uint_as_float(w.z & 0xffff0000u), xb.y, u);
        u = fmaf(__uint_as_float(w.w << 16), xb.z, u); u = fmaf(__uint_as_float(w.w & 0xffff0000u), xb.w, u);
        v = fmaf(__uint_as_float(z.x << 16), xa.x, v); v = fmaf(__uint_as_float(z.x & 0xffff0000u), xa.y, v);
        v = fmaf(__uint_as_float(z.y << 16), xa.z, v); v = fmaf(__uint_as_float(z.y & 0xffff0000u), xa.w, v);
        v = fmaf(__uint_as_float(z.z << 16), xb.x, v); v = fmaf(__uint_as_float(z.z & 0xffff0000u), xb.y, v);
        v = fmaf(__uint_as_float(z.w << 16), xb.z, v); v = fmaf(__uint_as_float(z.w & 0xffff0000u), xb.w, v);
    }
    for (int o = 16; o > 0; o >>= 1) {
        u += __shfl_xor_sync(0xffffffffu, u, o);
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    beta = 1.0f / (1.0f + __expf(-v));
    const float g = u + dt;
    const float sp = g > 20.0f ? g : log1pf(__expf(g));
    alpha = sp * sa;
}

// The launch's value head `head` under the head map (gdn_window.hpp): gh the layer's value head, qh its key head, lq
// the card's key head, nkl / nvl the card's key and value heads, cl the card's qkv channels.
struct HeadMap {
    int gh, qh, lq, nkl, nvl, cl;
};
__device__ __forceinline__ HeadMap head_map(const DecRecArgs& a, int head) {
    HeadMap m;
    if (a.nk > 0) {
        m.nkl = a.nk; m.nvl = a.nk * (a.h_v / a.h_k); m.lq = head % a.nk;
        m.gh = (head / a.nk) * a.h_k + a.k0 + m.lq; m.qh = a.k0 + m.lq;
        m.cl = (2 * m.nkl + m.nvl) * S;
    } else {
        m.nkl = a.h_k; m.nvl = a.h_v; m.lq = head % a.h_k; m.gh = head; m.qh = m.lq; m.cl = a.C;
    }
    return m;
}

// The gated RMS norm of one lane's value (ss: the head's sum of squares) and the q8_1 of its 32-value block; head
// and nvl are the card's (packed) value head and value-head count.
__device__ __forceinline__ void norm_q8(const DecRecArgs& a, int t, int head, int nvl, int rank, int lane, float oc,
                                        float ss, float gam, float z) {
    const int value_dim = S * nvl, col = rank * 32 + lane;
    const float scale = rsqrtf(ss / (float) S + a.eps);
    const float act = a.gate_act == GdnGate::Silu ? z / (1.0f + __expf(-z)) : 1.0f / (1.0f + __expf(-z));
    const float yv = oc * scale * gam * act;
    if (a.y) a.y[(size_t) t * value_dim + head * S + col] = yv;
    if (a.y16) a.y16[(size_t) t * value_dim + head * S + col] = __bfloat16_as_ushort(__float2bfloat16_rn(yv));
    float amax = fabsf(yv), sum = yv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 32));
        sum += __shfl_xor_sync(0xffffffffu, sum, o, 32);
    }
    const float d = q8_1_finite(div_approx_ftz(amax, 127.0f));
    Q81* blk = reinterpret_cast<Q81*>(a.yq) + (size_t) t * (value_dim / 32) + head * (S / 32) + rank;
    blk->qs[lane] = q8_1_quant_fm(yv, d, amax);
    if (lane == 0) blk->ds = q8_1_ds(d, sum);
}

// sum of squares over the warp's 32 values, the recurrence's butterfly
__device__ __forceinline__ float sq32(float v) {
    float q = v * v;
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    return q;
}

// The block's barrier.  SUB: only threads [0, S) of a larger block run the head (named barrier 1).
template<bool SUB>
__device__ __forceinline__ void rec_sync() {
    if (SUB) asm volatile("bar.sync 1, %0;" ::"n"(S) : "memory");
    else __syncthreads();
}

// Below sm_90 (a peer-tier build for an older card) the cluster machinery does not exist: only the SPLIT
// instantiation is compiled there, where `cluster` is always null, so its type degenerates to void*.
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900) || (defined(BASALT_CUDA_CC) && BASALT_CUDA_CC < 90)
#define DM_REC_NO_CLUSTERS 1
using DmRecClusterPtr = void*;
#else
#define DM_REC_NO_CLUSTERS 0
using DmRecClusterPtr = cg::cluster_group*;
#endif

// One block of a head's cluster.  `head` = the launch's value head (head_map), `rank` = its column group.  SPLIT: no cluster and no z; the
// head's raw output goes to a.o for dec_gdn_rec_norm.
template<int MAXT, int NJ, bool SPLIT, bool SUB = false, class Smem = RecSmem<NJ, rec_rows(MAXT), SPLIT>>
__device__ __forceinline__ void rec_block(const DecRecArgs& a, int T, int head, int rank, Smem& sm,
                                          DmRecClusterPtr cluster) {
    const int rg = threadIdx.x / 32, lane = threadIdx.x % 32, tid = threadIdx.x;
    stamp(a, 0);
    const int col = rank * 32 + lane;
    const HeadMap hm = head_map(a, head);
    const int qh = hm.qh, gh = hm.gh;
    const int qk = S * a.h_k;
    const int value_dim = S * hm.nvl;   // the card's z / output stride
    const int C = a.C, CL = hm.cl;
    // ---- constants (the state too: the window does not write it)
    float s[RPG];
    const float* base = a.state + ((size_t) (rg * RPG) * a.h_v + gh) * S + col;
    const size_t row_stride = (size_t) a.h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    const float* hist = a.state + (size_t) S * a.h_v * S;
    const int cq = qh * S + tid, ck = qk + qh * S + tid, cv = 2 * qk + gh * S + col;
    const int lcq = hm.lq * S + tid, lck = hm.nkl * S + hm.lq * S + tid, lcv = 2 * hm.nkl * S + head * S + col;
    float wq[4], wk[4], wv[4], hq[3], hk[3], hv[3];
#pragma unroll
    for (int j = 0; j < 4; ++j) { wq[j] = a.conv_w[cq * 4 + j]; wk[j] = a.conv_w[ck * 4 + j]; wv[j] = a.conv_w[cv * 4 + j]; }
#pragma unroll
    for (int j = 0; j < 3; ++j) { hq[j] = hist[cq * 3 + j]; hk[j] = hist[ck * 3 + j]; hv[j] = hist[cv * 3 + j]; }
    for (int i = tid; i < 2 * 32 * NJ; i += S) {   // the alpha/beta rows into shared memory
        const int r = i / (32 * NJ), k = i % (32 * NJ);
        const uint4* src = reinterpret_cast<const uint4*>((r ? a.w_beta : a.w_alpha) + (size_t) gh * a.n_embd) + k;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t) __cvta_generic_to_shared(&sm.wab[r][k])),
                     "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    [[maybe_unused]] const float gam = a.gamma[col];   // read by the norm, which a build below sm_90 does not compile
    stamp(a, 1);
    if (a.early_trigger) pdl_launch_dependents();   // the out projection may stage its weights (a no-op below sm_90)
    // alpha and beta read only the hc output and constants, both complete before this kernel can launch (its
    // predecessor passed its own wait on the hc read), so they are computed while the projections still run
    {
        const float dt = a.dt[gh], sa = a.ssm_a[gh];
        asm volatile("cp.async.wait_all;" ::: "memory");
        rec_sync<SUB>();
        if constexpr (SPLIT) {   // a token per warp
            for (int t = rg; t < T; t += RG) {
                float al, be;
                ab_pair<NJ>(a, sm.wab, t, lane, dt, sa, al, be);
                if (lane == 0) { sm.g[t] = al; sm.b[t] = be; }
            }
#if !DM_REC_NO_CLUSTERS
        } else {   // a token per warp of the cluster, written into every rank's shared memory once all four have started
            asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
            asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
            for (int t = rank * RG + rg; t < T; t += 4 * RG) {
                float al, be;
                ab_pair<NJ>(a, sm.wab, t, lane, dt, sa, al, be);
                if (lane < 4) {
                    *cluster->map_shared_rank(&sm.g[t], lane) = al;
                    *cluster->map_shared_rank(&sm.b[t], lane) = be;
                }
            }
            asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");   // waited on before the gates are read
#endif
        }
    }
    pdl_wait();
#if !DM_REC_NO_CLUSTERS
    if constexpr (!SPLIT) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
    stamp(a, 2);

    // ---- every load of the previous kernels' outputs, issued together
    float xq[MAXT], xk[MAXT], xv[MAXT];
    [[maybe_unused]] float zz[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        xq[t] = t < T ? a.qkv[(size_t) t * CL + lcq] : 0.0f;
        xk[t] = t < T ? a.qkv[(size_t) t * CL + lck] : 0.0f;
        xv[t] = t < T && rg == 1 ? a.qkv[(size_t) t * CL + lcv] : 0.0f;
        if constexpr (!SPLIT) zz[t] = t < T && rg == 0 ? a.z[(size_t) t * value_dim + head * S + col] : 0.0f;
    }
    stamp(a, 3);
    if (a.qkv_out != nullptr) {   // the raw channels at the full layout, for the commit
        const bool own_qk = rank == 0 && head < hm.nkl;
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            if (own_qk) { a.qkv_out[(size_t) t * C + cq] = xq[t]; a.qkv_out[(size_t) t * C + ck] = xk[t]; }
            if (rg == 1) a.qkv_out[(size_t) t * C + cv] = xv[t];
        }
    }

    // ---- conv + SiLU of the head's q and k channels (L2-normalized) and of the block's v columns
    float yq[MAXT], yk[MAXT];
    const bool is_tree = a.tree_parent != nullptr;
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= T) break;
        yq[t] = is_tree ? conv_silu_tree<MAXT>(hq, wq, xq, t, a.tree_parent) : conv_silu<MAXT>(hq, wq, xq, t);
        yk[t] = is_tree ? conv_silu_tree<MAXT>(hk, wk, xk, t, a.tree_parent) : conv_silu<MAXT>(hk, wk, xk, t);
        float sq = yq[t] * yq[t], sk = yk[t] * yk[t];
        for (int o = 16; o > 0; o >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, o);
            sk += __shfl_xor_sync(0xffffffffu, sk, o);
        }
        if (lane == 0) { sm.part[0][t][rg] = sq; sm.part[1][t][rg] = sk; }
        if (rg == 1) {
            const float yv = is_tree ? conv_silu_tree<MAXT>(hv, wv, xv, t, a.tree_parent) : conv_silu<MAXT>(hv, wv, xv, t);
            sm.v[t][lane] = yv;
            a.h[(size_t) t * C + cv] = yv;
        }
    }
    rec_sync<SUB>();
    const bool write_qk = rank == 0 && head < hm.nkl;
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= T) break;
        const float ssq = sm.part[0][t][0] + sm.part[0][t][1] + sm.part[0][t][2] + sm.part[0][t][3];
        const float ssk = sm.part[1][t][0] + sm.part[1][t][1] + sm.part[1][t][2] + sm.part[1][t][3];
        yq[t] *= rsqrtf(ssq + a.eps);
        yk[t] *= rsqrtf(ssk + a.eps);
        sm.qn[t][tid] = yq[t];
        sm.kn[t][tid] = yk[t];
        if (write_qk) {
            a.h[(size_t) t * C + cq] = yq[t];
            a.h[(size_t) t * C + ck] = yk[t];
        }
    }
    if (tid < T) {   // the gates, for the commit
        if (rank == 0) a.gate[(size_t) tid * a.h_v + gh] = sm.g[tid];
        if (rank == 1) a.beta[(size_t) tid * a.h_v + gh] = sm.b[tid];
    }
    stamp(a, 4);
    rec_sync<SUB>();
    stamp(a, 5);

    // ---- the recurrence: gdn_step_norm_multi_kernel's sums (or exact factorized tree recurrence)
    [[maybe_unused]] float wsum_t = 0.0f;   // lane t of warp 0: this rank's sum of squares of token t
    if (is_tree) {
        auto dot128 = [&](const float* x, const float* y) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) acc = fmaf(x[lane + 32 * k], y[lane + 32 * k], acc);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            return acc;
        };
        for (int t = 0; t < T; ++t) {
            float kv = 0.0f, o = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                kv = fmaf(s[r], sm.kn[t][rg * RPG + r], kv);
                o = fmaf(s[r], sm.qn[t][rg * RPG + r], o);
            }
            sm.red_kv[rg][lane] = kv;
            sm.red_o[rg][lane] = o;
            rec_sync<SUB>();
            if (rg == 0) {
                const int p = a.tree_parent[t];
                const float gp = p >= 0 ? sm.part[0][p][0] : 0.0f;
                const float gt = gp + sm.g[t];
                // The L2 partials are dead here; each consumed value row becomes its update delta.
                if (lane == 0) sm.part[0][t][0] = gt;
                const float exp_g = __expf(sm.g[t]);
                const float exp_gp = p >= 0 ? __expf(gp) : 1.0f;
                const float kv_base = sm.red_kv[0][lane] + sm.red_kv[1][lane] + sm.red_kv[2][lane] + sm.red_kv[3][lane];
                const float o_base = sm.red_o[0][lane] + sm.red_o[1][lane] + sm.red_o[2][lane] + sm.red_o[3][lane];
                float kv_col = exp_gp * kv_base;
                float o_col = exp_gp * o_base;
                for (int u = p; u >= 0; u = a.tree_parent[u]) {
                    const float dec = __expf(gp - sm.part[0][u][0]);
                    const float kk = dot128(sm.kn[u], sm.kn[t]);
                    const float kq = dot128(sm.kn[u], sm.qn[t]);
                    const float du = dec * sm.v[u][lane];
                    kv_col = fmaf(kk, du, kv_col);
                    o_col = fmaf(kq, du, o_col);
                }
                const float dt_val = (sm.v[t][lane] - exp_g * kv_col) * sm.b[t];
                sm.v[t][lane] = dt_val;
                o_col = fmaf(dot128(sm.kn[t], sm.qn[t]), dt_val, exp_g * o_col);
                const float oc = o_col * rsqrtf((float) S);
                if constexpr (SPLIT) {
                    a.o[(size_t) t * value_dim + head * S + col] = oc;
                } else {
                    const float sq_part = sq32(oc);
                    sm.oc[t][lane] = oc;
                    if (lane == t) wsum_t = sq_part;
                }
            }
            // All warps reuse red_kv/red_o for the next node; wait for warp zero's reads.
            rec_sync<SUB>();
        }
    } else {
    for (int t = 0; t < T; ++t) {
        const float g = __expf(sm.g[t]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sm.kn[t][rg * RPG + r], kv);
        sm.red_kv[rg][lane] = kv;
        rec_sync<SUB>();
        const float kv_col = sm.red_kv[0][lane] + sm.red_kv[1][lane] + sm.red_kv[2][lane] + sm.red_kv[3][lane];
        const float delta = (sm.v[t][lane] - g * kv_col) * sm.b[t];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sm.kn[t][rg * RPG + r] * delta);
            o = fmaf(s[r], sm.qn[t][rg * RPG + r], o);
        }
        sm.red_o[rg][lane] = o;
        rec_sync<SUB>();
        if (rg == 0) {
            const float oc = (sm.red_o[0][lane] + sm.red_o[1][lane] + sm.red_o[2][lane] + sm.red_o[3][lane]) *
                             rsqrtf((float) S);
            if constexpr (SPLIT) {
                a.o[(size_t) t * value_dim + head * S + col] = oc;
            } else {
                const float sq_part = sq32(oc);
                sm.oc[t][lane] = oc;
                if (lane == t) wsum_t = sq_part;
            }
        }
    }
    }
    stamp(a, 6);
    if constexpr (SPLIT) {
        if (a.single_in_place && T == 1) {   // this block's slice of the state after the row, where it was read
            float* sb = const_cast<float*>(a.state) + ((size_t) (rg * RPG) * a.h_v + gh) * S + col;
#pragma unroll
            for (int r = 0; r < RPG; ++r) sb[r * row_stride] = s[r];
        }
    }
    if constexpr (!SPLIT) {
        if (a.state_out != nullptr) {   // every row kept: the commit's state and conv history, from registers
            float* ob = a.state_out + ((size_t) (rg * RPG) * a.h_v + gh) * S + col;
#pragma unroll
            for (int r = 0; r < RPG; ++r) ob[r * row_stride] = s[r];
            float* oh = a.state_out + (size_t) S * a.h_v * S;
            const auto last3 = [&](const float (&h)[3], const float (&x)[MAXT], int j) {   // of [h | x_0 .. x_{T-1}]
                const int src = T + j;
                float v = src < 3 ? h[src < 3 ? src : 0] : 0.0f;
#pragma unroll
                for (int t = 0; t < MAXT; ++t)
                    if (src >= 3 && t == src - 3) v = x[t];
                return v;
            };
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                if (rank == 0 && head < hm.nkl) {
                    oh[cq * 3 + j] = last3(hq, xq, j);
                    oh[ck * 3 + j] = last3(hk, xk, j);
                }
                if (rg == 1) oh[cv * 3 + j] = last3(hv, xv, j);
            }
        }
#if !DM_REC_NO_CLUSTERS
        // every rank's sums of squares, pushed into every rank's shared memory (every rank has started: the gates' barrier)
        // before one cluster barrier
        if (rg == 0) {
#pragma unroll
            for (int t0 = 0; t0 < MAXT; t0 += 8) {   // eight tokens a pass: lane 4 i + r sends token t0 + i to rank r
                const int t = t0 + lane / 4, r = lane % 4;
                const float v = __shfl_sync(0xffffffffu, wsum_t, t & 31);
                if (t < T) *cluster->map_shared_rank(&sm.wsum[t][rank], r) = v;
            }
        }
        cluster->sync();
        stamp(a, 7);

        // ---- the gated RMS norm and the q8_1 of the output: one warp, one q8_1 block per token
        if (rg == 0) {
#pragma unroll
            for (int t = 0; t < MAXT; ++t) {
                if (t >= T) break;
                const float ss = sm.wsum[t][0] + sm.wsum[t][1] + sm.wsum[t][2] + sm.wsum[t][3];
                norm_q8(a, t, head, hm.nvl, rank, lane, sm.oc[t][lane], ss, gam, zz[t]);
            }
        }
        stamp(a, 8);
        stamp(a, 9);
#endif  // !DM_REC_NO_CLUSTERS
    }
}

#if !DM_REC_NO_CLUSTERS
template<int MAXT, int NJ>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(S) rec_kernel(const DecRecArgs a, int T) {
    __shared__ RecSmem<NJ, rec_rows(MAXT)> sm;
    cg::cluster_group cl = cg::this_cluster();
    rec_block<MAXT, NJ, false>(a, T, blockIdx.x / 4, blockIdx.x % 4, sm, &cl);
}
template<int NJ>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(S) rec_tree32_kernel(const DecRecArgs a, int T) {
    extern __shared__ __align__(16) unsigned char dyn_smem[];
    auto& sm = *reinterpret_cast<RecSmem<NJ, 32>*>(dyn_smem);
    cg::cluster_group cl = cg::this_cluster();
    rec_block<32, NJ, false>(a, T, blockIdx.x / 4, blockIdx.x % 4, sm, &cl);
}
#endif  // !DM_REC_NO_CLUSTERS

template<int MAXT, int NJ>
__global__ void __launch_bounds__(S) rec_split_kernel(const DecRecArgs a, int T) {
    __shared__ RecSmem<NJ, rec_rows(MAXT), true> sm;
    rec_block<MAXT, NJ, true>(a, T, blockIdx.x / 4, blockIdx.x % 4, sm, nullptr);
}
template<int NJ>
__global__ void __launch_bounds__(S) rec_tree32_split_kernel(const DecRecArgs a, int T) {
    extern __shared__ __align__(16) unsigned char dyn_smem[];
    auto& sm = *reinterpret_cast<RecSmem<NJ, 32, true>*>(dyn_smem);
    rec_block<32, NJ, true>(a, T, blockIdx.x / 4, blockIdx.x % 4, sm, nullptr);
}

// A segment's arguments: its state, its window rows and, with `dst`, its own sequence's rows
__device__ __forceinline__ DecRecArgs seg_args(const DecRecArgs& a0, const SegRow& r, size_t state_off, const SegDst* dst,
                                               size_t off_c, size_t off_hv) {
    DecRecArgs a = a0;
    const size_t vd = (size_t) S * a.h_v, r0 = (size_t) r.row0;
    a.state = r.gdn + state_off;
    a.tree_parent = r.tree_parent;
    a.qkv += r0 * a.C; a.x += r0 * a.n_embd; a.z += r0 * vd;
    if (!dst) {
        a.h += r0 * a.C;
        a.gate += r0 * a.h_v; a.beta += r0 * a.h_v;
    } else {   // the segment's own rows in its sequence
        const SegDst d = dst[blockIdx.y];
        a.h = d.h + off_c;
        a.gate = d.gate + off_hv;
        a.beta = d.beta + off_hv;
        a.qkv_out = d.qkv + off_c;
    }
    if (a.y) a.y += r0 * vd;
    if (a.y16) a.y16 += r0 * vd;
    if (a.o) a.o += r0 * vd;
    a.yq = static_cast<char*>(a.yq) + r0 * (vd / 32) * sizeof(Q81);
    return a;
}

// rec_kernel over a segmented window: cluster row y is a window row, of which only a segment's first works, on the
// segment's rows and state
#if !DM_REC_NO_CLUSTERS
template<int MAXT, int NJ>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(S) rec_seg_kernel(const DecRecArgs a0, const SegRow* rows,
                                                                              size_t state_off, const SegDst* dst,
                                                                              size_t off_c, size_t off_hv) {
    const SegRow r = rows[blockIdx.y];
    if (r.j != 0) return;
    __shared__ RecSmem<NJ, rec_rows(MAXT)> sm;
    cg::cluster_group cl = cg::this_cluster();
    rec_block<MAXT, NJ, false>(seg_args(a0, r, state_off, dst, off_c, off_hv), r.n, blockIdx.x / 4, blockIdx.x % 4, sm, &cl);
}
#endif  // !DM_REC_NO_CLUSTERS

// a 4-byte cp.async into shared memory (the segment kernels gather their rows with these, all in flight together)
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"((uint32_t) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
}

// dec_gdn_rec_seg_split's first kernel: every segment's conv1d + SiLU, once per channel, with the q/k L2 norm and
// rec_block's writes before its recurrence (h, the raw channels with dst, the gates for the commit).  Block x < h_k: the
// q and k channels of key head x (thread tid = channel tid of the head, as rec_block's cq / ck); else value head
// x - h_k's v channels (thread tid = column tid, as rec_block's cv).  The raw rows sit in shared memory, so a tree's
// parent rows are read by index.
template<int MAXT>
struct SegConvSmem {
    float x[2][MAXT][S];
    float part[2][MAXT][RG];
};
template<int MAXT>
__global__ void __launch_bounds__(S) seg_conv_kernel(const DecRecArgs a0, const SegRow* rows, size_t state_off,
                                                     const SegDst* dst, size_t off_c, size_t off_hv, const float* gates,
                                                     int n_tok) {
    const SegRow r = rows[blockIdx.y];
    if (r.j != 0) return;
    __shared__ SegConvSmem<MAXT> sm;
    const DecRecArgs a = seg_args(a0, r, state_off, dst, off_c, off_hv);
    const int T = r.n, tid = threadIdx.x, rg = tid / 32, lane = tid % 32;
    const int qk = S * a.h_k, C = a.C;
    const float* hist = a.state + (size_t) S * a.h_v * S;
    const bool is_tree = a.tree_parent != nullptr;
    const auto conv = [&](const float (&h)[3], const float (&w)[4], const float* xs, int t) {   // conv_silu(_tree)'s sums
        float v0, v1, v2;
        if (is_tree) {
            const int p1 = a.tree_parent[t];
            const int p2 = p1 >= 0 ? a.tree_parent[p1] : -1;
            const int p3 = p2 >= 0 ? a.tree_parent[p2] : -1;
            v2 = p1 >= 0 ? xs[p1 * S] : h[2];
            v1 = p2 >= 0 ? xs[p2 * S] : (p1 >= 0 ? h[2] : h[1]);
            v0 = p3 >= 0 ? xs[p3 * S] : (p2 >= 0 ? h[2] : (p1 >= 0 ? h[1] : h[0]));
        } else {
            v0 = t < 3 ? h[t] : xs[(t - 3) * S];
            v1 = t + 1 < 3 ? h[t + 1] : xs[(t - 2) * S];
            v2 = t + 2 < 3 ? h[t + 2] : xs[(t - 1) * S];
        }
        float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + xs[t * S] * w[3];
        return sum / (1.0f + __expf(-sum));
    };
    if ((int) blockIdx.x < a.h_k) {   // key head qh's q and k channels
        const int qh = blockIdx.x, cq = qh * S + tid, ck = qk + qh * S + tid;
        float wq[4], wk[4], hq[3], hk[3];
#pragma unroll
        for (int j = 0; j < 4; ++j) { wq[j] = a.conv_w[cq * 4 + j]; wk[j] = a.conv_w[ck * 4 + j]; }
#pragma unroll
        for (int j = 0; j < 3; ++j) { hq[j] = hist[cq * 3 + j]; hk[j] = hist[ck * 3 + j]; }
        pdl_wait();
        float yq[MAXT], yk[MAXT];
        for (int t = 0; t < T; ++t) {
            cp_async4(&sm.x[0][t][tid], a.qkv + (size_t) t * C + cq);
            cp_async4(&sm.x[1][t][tid], a.qkv + (size_t) t * C + ck);
        }
        cp_async_wait();
        if (a.qkv_out != nullptr)
            for (int t = 0; t < T; ++t) { a.qkv_out[(size_t) t * C + cq] = sm.x[0][t][tid]; a.qkv_out[(size_t) t * C + ck] = sm.x[1][t][tid]; }
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            yq[t] = conv(hq, wq, &sm.x[0][0][tid], t);
            yk[t] = conv(hk, wk, &sm.x[1][0][tid], t);
            float sq = yq[t] * yq[t], sk = yk[t] * yk[t];
            for (int o = 16; o > 0; o >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, o);
                sk += __shfl_xor_sync(0xffffffffu, sk, o);
            }
            if (lane == 0) { sm.part[0][t][rg] = sq; sm.part[1][t][rg] = sk; }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            const float ssq = sm.part[0][t][0] + sm.part[0][t][1] + sm.part[0][t][2] + sm.part[0][t][3];
            const float ssk = sm.part[1][t][0] + sm.part[1][t][1] + sm.part[1][t][2] + sm.part[1][t][3];
            a.h[(size_t) t * C + cq] = yq[t] * rsqrtf(ssq + a.eps);
            a.h[(size_t) t * C + ck] = yk[t] * rsqrtf(ssk + a.eps);
        }
    } else {   // value head gh's v channels, and its gates for the commit
        const int gh = blockIdx.x - a.h_k, cv = 2 * qk + gh * S + tid;
        float wv[4], hv[3];
#pragma unroll
        for (int j = 0; j < 4; ++j) wv[j] = a.conv_w[cv * 4 + j];
#pragma unroll
        for (int j = 0; j < 3; ++j) hv[j] = hist[cv * 3 + j];
        pdl_wait();
        for (int t = 0; t < T; ++t) cp_async4(&sm.x[0][t][tid], a.qkv + (size_t) t * C + cv);
        cp_async_wait();
        if (a.qkv_out != nullptr)
            for (int t = 0; t < T; ++t) a.qkv_out[(size_t) t * C + cv] = sm.x[0][t][tid];
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            a.h[(size_t) t * C + cv] = conv(hv, wv, &sm.x[0][0][tid], t);
        }
        if (tid < T) {
            const float* ga = gates + (size_t) r.row0 * a.h_v;   // dec_gdn_gates' rows: alpha [n_tok][h_v], then beta
            a.gate[(size_t) tid * a.h_v + gh] = ga[(size_t) tid * a.h_v + gh];
            a.beta[(size_t) tid * a.h_v + gh] = ga[((size_t) n_tok + tid) * a.h_v + gh];
        }
    }
}

// dec_gdn_rec_seg_split's recurrence: rec_block's sums (SPLIT) for block (value head x / 4, column group x % 4) of
// segment row y, on the normalized q/k and conv'd v seg_conv_kernel left in h and the gates of dec_gdn_gates.  The
// state is loaded before the wait; one barrier a chain row (the reductions alternate between two buffers).
template<int MAXT>
struct SegRecSmem {
    float qn[MAXT][S], kn[MAXT][S];
    float v[MAXT][32];
    float red_kv[2][RG][32], red_o[2][RG][32];
    float g[MAXT], b[MAXT], gt[MAXT];
};
template<int MAXT>
__global__ void __launch_bounds__(S, 4) rec_split_seg_kernel(const DecRecArgs a0, const SegRow* rows, size_t state_off,
                                                             const SegDst* dst, size_t off_c, size_t off_hv,
                                                             const float* gates, int n_tok) {
    const SegRow r = rows[blockIdx.y];
    if (r.j != 0) return;
    __shared__ SegRecSmem<MAXT> sm;
    const DecRecArgs a = seg_args(a0, r, state_off, dst, off_c, off_hv);
    const int T = r.n, head = blockIdx.x / 4, rank = blockIdx.x % 4;
    const int rg = threadIdx.x / 32, lane = threadIdx.x % 32, tid = threadIdx.x;
    const int col = rank * 32 + lane, gh = head, qh = head % a.h_k;
    const int qk = S * a.h_k, value_dim = S * a.h_v, C = a.C;
    float s[RPG];
    const float* base = a.state + ((size_t) (rg * RPG) * a.h_v + gh) * S + col;
    const size_t row_stride = (size_t) a.h_v * S;
#pragma unroll
    for (int i = 0; i < RPG; ++i) s[i] = base[i * row_stride];
    if (a.early_trigger) pdl_launch_dependents();   // the norm may launch
    pdl_wait();
    const float* ga = gates + (size_t) r.row0 * a.h_v;
    if (tid < T) { cp_async4(&sm.g[tid], ga + (size_t) tid * a.h_v + gh); cp_async4(&sm.b[tid], ga + ((size_t) n_tok + tid) * a.h_v + gh); }
    const int cq = qh * S + tid, ck = qk + qh * S + tid, cv = 2 * qk + gh * S + rank * 32;
    for (int t = 0; t < T; ++t) {
        cp_async4(&sm.qn[t][tid], a.h + (size_t) t * C + cq);
        cp_async4(&sm.kn[t][tid], a.h + (size_t) t * C + ck);
        if (rg == t % RG) cp_async4(&sm.v[t][lane], a.h + (size_t) t * C + cv + lane);
    }
    cp_async_wait();
    __syncthreads();
    float* out = a.o + head * S + col;
    if (a.tree_parent != nullptr) {   // rec_block's factorized tree recurrence
        const auto dot128 = [&](const float* x, const float* y) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) acc = fmaf(x[lane + 32 * k], y[lane + 32 * k], acc);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            return acc;
        };
        for (int t = 0; t < T; ++t) {
            float kv = 0.0f, o = 0.0f;
#pragma unroll
            for (int i = 0; i < RPG; ++i) {
                kv = fmaf(s[i], sm.kn[t][rg * RPG + i], kv);
                o = fmaf(s[i], sm.qn[t][rg * RPG + i], o);
            }
            sm.red_kv[0][rg][lane] = kv;
            sm.red_o[0][rg][lane] = o;
            __syncthreads();
            if (rg == 0) {
                const int p = a.tree_parent[t];
                const float gp = p >= 0 ? sm.gt[p] : 0.0f;
                const float gtt = gp + sm.g[t];
                if (lane == 0) sm.gt[t] = gtt;
                const float exp_g = __expf(sm.g[t]);
                const float exp_gp = p >= 0 ? __expf(gp) : 1.0f;
                const float kv_base = sm.red_kv[0][0][lane] + sm.red_kv[0][1][lane] + sm.red_kv[0][2][lane] + sm.red_kv[0][3][lane];
                const float o_base = sm.red_o[0][0][lane] + sm.red_o[0][1][lane] + sm.red_o[0][2][lane] + sm.red_o[0][3][lane];
                float kv_col = exp_gp * kv_base;
                float o_col = exp_gp * o_base;
                for (int u = p; u >= 0; u = a.tree_parent[u]) {
                    const float dec = __expf(gp - sm.gt[u]);
                    const float kk = dot128(sm.kn[u], sm.kn[t]);
                    const float kq = dot128(sm.kn[u], sm.qn[t]);
                    const float du = dec * sm.v[u][lane];
                    kv_col = fmaf(kk, du, kv_col);
                    o_col = fmaf(kq, du, o_col);
                }
                const float dt_val = (sm.v[t][lane] - exp_g * kv_col) * sm.b[t];
                sm.v[t][lane] = dt_val;
                o_col = fmaf(dot128(sm.kn[t], sm.qn[t]), dt_val, exp_g * o_col);
                out[(size_t) t * value_dim] = o_col * rsqrtf((float) S);
            }
            __syncthreads();
        }
        return;
    }
    // the chain: row t's kv partials in red_kv[t & 1], its output partials in red_o[t & 1]; the barrier of row t + 1
    // (or the closing one) publishes row t's output partials, which warp 0 sums before it reaches the next barrier
    for (int t = 0; t < T; ++t) {
        const int u = t & 1;
        const float g = __expf(sm.g[t]);
        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < RPG; ++i) kv = fmaf(s[i], sm.kn[t][rg * RPG + i], kv);
        sm.red_kv[u][rg][lane] = kv;
        __syncthreads();
        if (rg == 0 && t > 0) {
            out[(size_t) (t - 1) * value_dim] = (sm.red_o[u ^ 1][0][lane] + sm.red_o[u ^ 1][1][lane] + sm.red_o[u ^ 1][2][lane] +
                                                  sm.red_o[u ^ 1][3][lane]) * rsqrtf((float) S);
        }
        const float kv_col = sm.red_kv[u][0][lane] + sm.red_kv[u][1][lane] + sm.red_kv[u][2][lane] + sm.red_kv[u][3][lane];
        const float delta = (sm.v[t][lane] - g * kv_col) * sm.b[t];
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < RPG; ++i) {
            s[i] = fmaf(g, s[i], sm.kn[t][rg * RPG + i] * delta);
            o = fmaf(s[i], sm.qn[t][rg * RPG + i], o);
        }
        sm.red_o[u][rg][lane] = o;
    }
    __syncthreads();
    if (rg == 0) {
        const int u = (T - 1) & 1;
        out[(size_t) (T - 1) * value_dim] = (sm.red_o[u][0][lane] + sm.red_o[u][1][lane] + sm.red_o[u][2][lane] + sm.red_o[u][3][lane]) *
                                            rsqrtf((float) S);
    }
    if (a.single_in_place && T == 1) {   // this block's slice of the state after the row, where it was read
        float* sb = const_cast<float*>(base);
#pragma unroll
        for (int i = 0; i < RPG; ++i) sb[i * row_stride] = s[i];
    }
}

// alpha and beta of every (row, value head) of a window, ab_pair's sums: a block a head, a warp a row
template<int NJ>
__global__ void __launch_bounds__(128) gates_kernel(const DecRecArgs a, int n_tok, float* gates) {
    __shared__ uint4 wab[2][32 * NJ];
    const int gh = blockIdx.x, lane = threadIdx.x % 32, t = blockIdx.y * 4 + threadIdx.x / 32;
    for (int i = threadIdx.x; i < 2 * 32 * NJ; i += 128) {
        const int r = i / (32 * NJ), k = i % (32 * NJ);
        wab[r][k] = reinterpret_cast<const uint4*>((r ? a.w_beta : a.w_alpha) + (size_t) gh * a.n_embd)[k];
    }
    const float dt = a.dt[gh], sa = a.ssm_a[gh];
    pdl_wait();
    __syncthreads();
    if (t >= n_tok) return;
    float al, be;
    ab_pair<NJ>(a, wab, t, lane, dt, sa, al, be);
    if (lane == 0) { gates[(size_t) t * a.h_v + gh] = al; gates[((size_t) n_tok + t) * a.h_v + gh] = be; }
}

// one warp per (token, value head): the head's four 32-value sums of squares in rank order, then norm_q8 per rank
__global__ void __launch_bounds__(128) rec_norm_kernel(const DecRecArgs a, int T) {
    if (a.early_trigger) pdl_launch_dependents();   // the out projection may stage its weights
    pdl_wait();
    const int w = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const int nvl = a.nk > 0 ? a.nk * (a.h_v / a.h_k) : a.h_v;
    if (w >= T * nvl) return;
    const int t = w / nvl, head = w % nvl;
    const size_t base = (size_t) t * S * nvl + head * S + lane;
    float oc[4], q[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) oc[r] = a.o[base + 32 * r];
#pragma unroll
    for (int r = 0; r < 4; ++r) q[r] = sq32(oc[r]);
    const float ss = q[0] + q[1] + q[2] + q[3];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        norm_q8(a, t, head, nvl, r, lane, oc[r], ss, a.gamma[32 * r + lane], a.z[base + 32 * r]);
}

}  // namespace

#ifndef FZ_DEV_ONLY   // host side: another translation unit (the mid chain) takes only the device code
// the launch's value heads under the head map; -1 when the map is out of range
static int mapped_heads(const DecRecArgs& a) {
    if (a.nk == 0) return a.h_v;
    if (a.nk < 0 || a.k0 < 0 || a.k0 + a.nk > a.h_k) return -1;
    return a.nk * (a.h_v / a.h_k);
}

bool dec_gdn_rec_supported(int n_embd) { return n_embd == 2048 || n_embd == 2560 || n_embd == 5120; }

// the kernel for a block width: NJ = n_embd / 256
template<template<int, int> class K, int NJ, class L>
static void by_rows(int max_t, L launch) {
    if (max_t <= 2) launch(K<2, NJ>::f); else if (max_t <= 4) launch(K<4, NJ>::f); else if (max_t <= 8) launch(K<8, NJ>::f);
    else launch(K<16, NJ>::f);
}
template<template<int, int> class K, class L>
static void by_width(int n_embd, int max_t, L launch) {
    if (n_embd == 5120) by_rows<K, 20>(max_t, launch);
    else if (n_embd == 2048) by_rows<K, 8>(max_t, launch);
    else by_rows<K, 10>(max_t, launch);
}
#if !DM_REC_NO_CLUSTERS
template<int MAXT, int NJ> struct RecK { static constexpr auto f = rec_kernel<MAXT, NJ>; };
template<int MAXT, int NJ> struct SegK { static constexpr auto f = rec_seg_kernel<MAXT, NJ>; };
#endif
template<int MAXT, int NJ> struct SplitK { static constexpr auto f = rec_split_kernel<MAXT, NJ>; };

void dec_gdn_rec(const DecRecArgs& a, int n_tok, void* stream) {
#if !DM_REC_NO_CLUSTERS
    const bool wide_dense = a.n_embd == 5120 && n_tok <= 32;
    if (n_tok < 1 || (n_tok > kDecMaxT && !wide_dense) || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 ||
        mapped_heads(a) < 1) {
        basalt::log::error("basalt", "dec_gdn_rec: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) (mapped_heads(a) * 4)), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_tok > 16 && a.n_embd == 5120) {
        constexpr size_t smem = sizeof(RecSmem<20, 32>);
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(rec_tree32_kernel<20>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
            attr_set = true;
        }
        launch_pdl(rec_tree32_kernel<20>, grid, block, smem, s, a, n_tok);
    } else {
        by_width<RecK>(a.n_embd, n_tok, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, n_tok); });
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec: %s", cudaGetErrorString(e)); std::exit(1); }
#else
    (void) a; (void) n_tok; (void) stream;
    basalt::log::error("basalt", "dec_gdn_rec requires sm_90+ thread-block clusters");
    std::exit(1);
#endif
}

void dec_gdn_rec_seg(const DecRecArgs& a, const SegRow* rows, size_t state_off, int n_rows, int max_n, void* stream,
                     const SegDst* dst, size_t off_c, size_t off_hv) {
#if !DM_REC_NO_CLUSTERS
    if (n_rows < 1 || max_n < 1 || max_n > kDecMaxT || !rows || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 ||
        a.h_v % a.h_k != 0 || a.nk != 0) {
        basalt::log::error("basalt", "dec_gdn_rec_seg: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) (a.h_v * 4), (unsigned) n_rows), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    by_width<SegK>(a.n_embd, max_n, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, rows, state_off, dst, off_c, off_hv); });
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec_seg: %s", cudaGetErrorString(e)); std::exit(1); }
#else
    (void) a; (void) rows; (void) state_off; (void) n_rows; (void) max_n; (void) stream; (void) dst; (void) off_c; (void) off_hv;
    basalt::log::error("basalt", "dec_gdn_rec_seg requires sm_90+ thread-block clusters");
    std::exit(1);
#endif
}

void dec_gdn_gates(const DecRecArgs& a, int n_tok, float* gates, void* stream) {
    if (n_tok < 1 || n_tok > kDecBatchRows || !gates || !dec_gdn_rec_supported(a.n_embd) || a.h_v < 1) {
        basalt::log::error("basalt", "dec_gdn_gates: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) a.h_v, (unsigned) ((n_tok + 3) / 4));
    const cudaStream_t s = (cudaStream_t) stream;
    if (a.n_embd == 5120) launch_pdl(gates_kernel<20>, grid, dim3(128), 0, s, a, n_tok, gates);
    else if (a.n_embd == 2048) launch_pdl(gates_kernel<8>, grid, dim3(128), 0, s, a, n_tok, gates);
    else launch_pdl(gates_kernel<10>, grid, dim3(128), 0, s, a, n_tok, gates);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_gates: %s", cudaGetErrorString(e)); std::exit(1); }
}

void dec_gdn_rec_seg_split(const DecRecArgs& a, const SegRow* rows, size_t state_off, int n_rows, int max_n, int n_tok,
                           void* stream, const SegDst* dst, size_t off_c, size_t off_hv, const float* gates,
                           bool with_norm) {
    if (n_rows < 1 || max_n < 1 || max_n > kDecMaxT || n_tok < 1 || n_tok > kDecBatchRows || !rows || !a.o || !gates ||
        !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || a.nk != 0) {
        basalt::log::error("basalt", "dec_gdn_rec_seg_split: invalid arguments");
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const auto launch = [&](auto conv, auto rec) {
        launch_pdl(conv, dim3((unsigned) (a.h_k + a.h_v), (unsigned) n_rows), dim3(S), 0, s, a, rows, state_off, dst, off_c, off_hv,
                   gates, n_tok);
        launch_pdl(rec, dim3((unsigned) (a.h_v * 4), (unsigned) n_rows), dim3(S), 0, s, a, rows, state_off, dst, off_c, off_hv, gates,
                   n_tok);
    };
    if (max_n <= 2) launch(seg_conv_kernel<2>, rec_split_seg_kernel<2>);
    else if (max_n <= 4) launch(seg_conv_kernel<4>, rec_split_seg_kernel<4>);
    else if (max_n <= 8) launch(seg_conv_kernel<8>, rec_split_seg_kernel<8>);
    else launch(seg_conv_kernel<16>, rec_split_seg_kernel<16>);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec_seg_split: %s", cudaGetErrorString(e)); std::exit(1); }
    if (with_norm) dec_gdn_rec_norm(a, n_tok, stream);
}

void dec_gdn_rec_split(const DecRecArgs& a, int n_tok, void* stream) {
    const bool wide_dense = a.n_embd == 5120 && n_tok <= 32;
    if (n_tok < 1 || (n_tok > kDecMaxT && !wide_dense) || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || !a.o ||
        mapped_heads(a) < 1) {
        basalt::log::error("basalt", "dec_gdn_rec_split: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) (mapped_heads(a) * 4)), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_tok > 16 && a.n_embd == 5120) {
        constexpr size_t smem = sizeof(RecSmem<20, 32, true>);
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(rec_tree32_split_kernel<20>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
            attr_set = true;
        }
        launch_pdl(rec_tree32_split_kernel<20>, grid, block, smem, s, a, n_tok);
    } else {
        by_width<SplitK>(a.n_embd, n_tok, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, n_tok); });
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec_split: %s", cudaGetErrorString(e)); std::exit(1); }
}

void dec_gdn_rec_norm(const DecRecArgs& a, int n_tok, void* stream) {
    const unsigned blocks = (unsigned) ((n_tok * mapped_heads(a) + 3) / 4);
    launch_pdl(rec_norm_kernel, dim3(blocks), dim3(128), 0, (cudaStream_t) stream, a, n_tok);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec_norm: %s", cudaGetErrorString(e)); std::exit(1); }
}

#endif
}  // namespace basalt::kernels
