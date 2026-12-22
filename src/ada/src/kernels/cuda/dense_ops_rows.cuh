// src/kernels/cuda/dense_ops_rows.cuh - the row kernels of dense_ops.cu: RMS norm, scaled add, BF16 conversions,
// SwiGLU, the BF16 and FP32 rows-dot products and the GDN gating projection.
#pragma once

#include "dense_ops_common.cuh"

#include "xolotl/kernels/pdl.hpp"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace xolotl::kernels {
namespace {

__global__ void rms_norm_rows_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                                     int64_t cols, int64_t ld_out, float eps) {
    __shared__ float red[32];
    const float* xr = x + (int64_t) blockIdx.x * cols;
    float* yr = out + (int64_t) blockIdx.x * ld_out;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) ss = fmaf(xr[c], xr[c], ss);
    const float inv = rsqrtf(block_sum(ss, red) / (float) cols + eps);
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = xr[c] * inv * w[c];
}

// (the elementwise kernels below go through launch_pdl: they read earlier kernels' outputs after pdl_wait, so those
// pointers are not __restrict__)
__global__ void add_scaled_kernel(float* x, const float* y, const float* __restrict__ scale, int64_t n) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += scale ? y[i] * *scale : y[i];
}

__global__ void rms_norm_rows_bf16_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
                                          float* __restrict__ out, int64_t cols, float eps) {
    __shared__ float red[32];
    const __nv_bfloat16* xr = x + (int64_t) blockIdx.x * cols;
    float* yr = out + (int64_t) blockIdx.x * cols;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) cols + eps);
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = __bfloat162float(xr[c]) * inv * w[c];
}
__global__ void add_scaled_bf16_kernel(__nv_bfloat16* x, const float* y, const float* __restrict__ scale, int64_t n) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + (scale ? y[i] * *scale : y[i]));
}
__global__ void to_bf16_kernel(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16_rn(x[i]);
}
__global__ void to_f32_kernel(const __nv_bfloat16* __restrict__ x, float* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(x[i]);
}

__global__ void scale_values_kernel(float* __restrict__ y, const float* __restrict__ scale, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= *scale;
}

__global__ void swiglu_scaled_kernel(const float* g, const float* u, const float* __restrict__ sg,
                                     const float* __restrict__ su, float* h, int64_t rows, int64_t width, int64_t ld) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const int64_t r = i / width, c = i % width;
    const float gv = g[r * ld + c] * (sg ? *sg : 1.0f), uv = u[r * ld + c] * (su ? *su : 1.0f);
    h[i] = gv / (1.0f + expf(-gv)) * uv;
}

// swiglu_scaled_kernel without scales, its rows as bf16 (bitwise swiglu_scaled then window_gemm's pack)
__global__ void swiglu_bf16_kernel(const float* g, const float* u, uint16_t* h, int64_t rows, int64_t width, int64_t ld) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const int64_t r = i / width, c = i % width;
    const float gv = g[r * ld + c] * 1.0f, uv = u[r * ld + c] * 1.0f;
    h[i] = __bfloat16_as_ushort(__float2bfloat16_rn(gv / (1.0f + expf(-gv)) * uv));
}

__global__ void swiglu_clamped_kernel(const float* g, const float* u, float limit, float* h, int64_t rows,
                                      int64_t width, int64_t ld) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const int64_t r = i / width, c = i % width;
    const float gv = fminf(g[r * ld + c], limit), uv = fminf(fmaxf(u[r * ld + c], -limit), limit);
    h[i] = gv / (1.0f + expf(-gv)) * uv;
}

// y[t][n] = sum_k x[t][k] w[n][k], x fp32, w BF16, on tf32 tensor cores (mma m16n8k8): a warp per 16 rows x 48 outputs.
// x is split into two tf32 terms (hi + lo: about fp32's precision; BF16 weights are exact in tf32), fp32 accumulation.  In each 8-value step thread c's k-slots c and
// c + 4 take values 2c and 2c + 1, so its loads are contiguous pairs (the sum is the same dot product).
constexpr int RD_T = 16, RD_N = 48;
__device__ __forceinline__ unsigned tf32_of(float f) {
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(f));
    return r;
}
__global__ void __launch_bounds__(32) bf16_rows_dot_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                                           float* __restrict__ y, int64_t T, int64_t N, int64_t K) {
    const int lane = threadIdx.x, g = lane >> 2, c = lane & 3;
    const int64_t t0 = (int64_t) blockIdx.x * RD_T, n0 = (int64_t) blockIdx.y * RD_N;
    const int64_t ta = min(t0 + g, T - 1), tb = min(t0 + g + 8, T - 1);
    const float* xa = x + ta * K + 2 * c;
    const float* xb = x + tb * K + 2 * c;
    const uint16_t* wr[RD_N / 8];
#pragma unroll
    for (int j = 0; j < RD_N / 8; ++j) wr[j] = w + min(n0 + 8 * j + g, N - 1) * K + 2 * c;
    float acc[RD_N / 8][4] = {};
    for (int64_t k = 0; k < K; k += 8) {
        const float2 fa = *reinterpret_cast<const float2*>(xa + k), fb = *reinterpret_cast<const float2*>(xb + k);
        const unsigned a0 = tf32_of(fa.x), a1 = tf32_of(fb.x), a2 = tf32_of(fa.y), a3 = tf32_of(fb.y);
        const unsigned l0 = tf32_of(fa.x - __uint_as_float(a0)), l1 = tf32_of(fb.x - __uint_as_float(a1));
        const unsigned l2 = tf32_of(fa.y - __uint_as_float(a2)), l3 = tf32_of(fb.y - __uint_as_float(a3));
#pragma unroll
        for (int j = 0; j < RD_N / 8; ++j) {
            const unsigned wv = *reinterpret_cast<const unsigned*>(wr[j] + k);
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                         : "r"(l0), "r"(l1), "r"(l2), "r"(l3), "r"(wv << 16), "r"(wv & 0xFFFF0000u));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(wv << 16), "r"(wv & 0xFFFF0000u));
        }
    }
#pragma unroll
    for (int j = 0; j < RD_N / 8; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int64_t t = t0 + g + (i >> 1) * 8, n = n0 + 8 * j + 2 * c + (i & 1);
            if (t < T && n < N) y[t * N + n] = acc[j][i];
        }
}

// bf16_rows_dot for few outputs over a long K (a loop controller's down product: 64 outputs, K 4608), where the kernel above
// gives too few warps: a block of RT_W warps takes 16 rows, each warp one 8-output tile; the rows' x and the warps' weight
// rows go through shared memory in double-buffered RT_KC-value stages (cp.async), so each step reads shared memory only.
// Each output runs the kernel above's chain (the same tf32 terms and mma steps in k order), so the results are the same bits.
constexpr int RT_W = 4, RT_KC = 128, RT_XS = RT_KC + 8, RT_WS = RT_KC + 8;
__device__ __forceinline__ void rt_cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src));
}
__global__ void __launch_bounds__(32 * RT_W) bf16_rows_dot_tiles_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                                                        float* __restrict__ y, int64_t T, int64_t N, int64_t K) {
    __shared__ __align__(16) float xs[2][RD_T][RT_XS];
    __shared__ __align__(16) uint16_t ws[2][RT_W * 8][RT_WS];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const int64_t t0 = (int64_t) blockIdx.x * RD_T, nb = (int64_t) blockIdx.y * RT_W * 8, n0 = nb + wid * 8;
    const bool live = n0 < N;
    const int nkc = (int) (K / RT_KC);
    // one stage: x rows [16][RT_KC] (512 16-byte pieces) and weight rows [RT_W * 8][RT_KC] (RT_W * 128 pieces)
    const auto load = [&](int buf, int kc) {
        const int64_t k0 = (int64_t) kc * RT_KC;
        for (int q = threadIdx.x; q < RD_T * RT_KC / 4; q += 32 * RT_W) {
            const int r = q / (RT_KC / 4), k4 = (q % (RT_KC / 4)) * 4;
            rt_cp16(&xs[buf][r][k4], x + min(t0 + r, T - 1) * K + k0 + k4);
        }
        for (int q = threadIdx.x; q < RT_W * 8 * RT_KC / 8; q += 32 * RT_W) {
            const int r = q / (RT_KC / 8), k8 = (q % (RT_KC / 8)) * 8;
            rt_cp16(&ws[buf][r][k8], w + min(nb + r, N - 1) * K + k0 + k8);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float acc[4] = {};
    load(0, 0);
    for (int kc = 0; kc < nkc; ++kc) {
        if (kc + 1 < nkc) {
            load((kc + 1) & 1, kc + 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const int buf = kc & 1;
        if (live) {
            const float* xa = &xs[buf][g][2 * c];
            const float* xb = &xs[buf][g + 8][2 * c];
            const uint16_t* wr = &ws[buf][wid * 8 + g][2 * c];
#pragma unroll 8
            for (int k = 0; k < RT_KC; k += 8) {
                const float2 fa = *reinterpret_cast<const float2*>(xa + k), fb = *reinterpret_cast<const float2*>(xb + k);
                const unsigned wv = *reinterpret_cast<const unsigned*>(wr + k);
                const unsigned a0 = tf32_of(fa.x), a1 = tf32_of(fb.x), a2 = tf32_of(fa.y), a3 = tf32_of(fb.y);
                const unsigned l0 = tf32_of(fa.x - __uint_as_float(a0)), l1 = tf32_of(fb.x - __uint_as_float(a1));
                const unsigned l2 = tf32_of(fa.y - __uint_as_float(a2)), l3 = tf32_of(fb.y - __uint_as_float(a3));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                             : "r"(l0), "r"(l1), "r"(l2), "r"(l3), "r"(wv << 16), "r"(wv & 0xFFFF0000u));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(wv << 16), "r"(wv & 0xFFFF0000u));
            }
        }
        __syncthreads();
    }
    if (!live) return;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t t = t0 + g + (i >> 1) * 8, n = n0 + 2 * c + (i & 1);
        if (t < T && n < N) y[t * N + n] = acc[i];
    }
}

// y[t][n] = sum_k x[t][k] w[n][k] in fp32: a block of 128 threads per 32 rows x 64 outputs, K in steps of 16 through shared
// memory (both tiles k-major), each thread 4 rows x 4 outputs. Every output sums its products in k order, so a row's result
// does not depend on the rows beside it.
// Bitwise-identical 3-stage cp.async f32_rows_dot: loads row-major K=32 stages directly via 16B cp.async.cg (1 barrier/stage),
// reads strided rows (stride 36 floats == 4 banks mod 32 -> conflict-free LDS.128), and accumulates fmaf in exact k=0..K-1 order.
template <int BT, int BN, int BK, int ST, int THR_T, int THR_N, int MIN_BLK>
__global__ void __launch_bounds__(THR_T * THR_N, MIN_BLK)
f32_rows_dot_cpasync_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                            int64_t T, int64_t N, int64_t K) {
    constexpr int LD = BK + 4;
    constexpr int RT = BT / THR_T, RN = BN / THR_N;
    constexpr int NTHR = THR_T * THR_N;
    __shared__ __align__(16) float xs[ST][BT][LD];
    __shared__ __align__(16) float ws[ST][BN][LD];

    const int tid = threadIdx.x;
    const int tr = tid / THR_N, tc = tid % THR_N;
    const int64_t t0 = (int64_t) blockIdx.x * BT, n0 = (int64_t) blockIdx.y * BN;
    const int n_stages = (int) (K / BK);

    const auto issue_stage = [&](int s, int stg) {
        const int64_t k0 = (int64_t) stg * BK;
#pragma unroll
        for (int q = tid; q < BT * (BK / 4); q += NTHR) {
            const int r = q / (BK / 4), k4 = (q % (BK / 4)) * 4;
            rt_cp16(&xs[s][r][k4], x + min(t0 + r, T - 1) * K + k0 + k4);
        }
#pragma unroll
        for (int q = tid; q < BN * (BK / 4); q += NTHR) {
            const int r = q / (BK / 4), k4 = (q % (BK / 4)) * 4;
            rt_cp16(&ws[s][r][k4], w + min(n0 + r, N - 1) * K + k0 + k4);
        }
    };

    const int preload = min(ST - 1, n_stages);
    for (int stg = 0; stg < preload; ++stg) {
        issue_stage(stg, stg);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    float acc[RT][RN] = {};
    for (int stg = 0; stg < n_stages; ++stg) {
        const int cur = stg % ST;
        const int rem_after = min(ST - 2, (n_stages - 1) - stg);
        if (rem_after == 2) asm volatile("cp.async.wait_group 2;" ::: "memory");
        else if (rem_after == 1) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        if (stg + (ST - 1) < n_stages) {
            const int nxt = (stg + ST - 1) % ST;
            issue_stage(nxt, stg + ST - 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

#pragma unroll
        for (int k4 = 0; k4 < BK; k4 += 4) {
            float4 av[RT], bv[RN];
#pragma unroll
            for (int i = 0; i < RT; ++i) av[i] = *reinterpret_cast<const float4*>(&xs[cur][tr + i * THR_T][k4]);
#pragma unroll
            for (int j = 0; j < RN; ++j) bv[j] = *reinterpret_cast<const float4*>(&ws[cur][tc + j * THR_N][k4]);
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j) {
                    acc[i][j] = fmaf(av[i].x, bv[j].x, acc[i][j]);
                    acc[i][j] = fmaf(av[i].y, bv[j].y, acc[i][j]);
                    acc[i][j] = fmaf(av[i].z, bv[j].z, acc[i][j]);
                    acc[i][j] = fmaf(av[i].w, bv[j].w, acc[i][j]);
                }
        }
    }

#pragma unroll
    for (int i = 0; i < RT; ++i) {
        const int64_t t = t0 + tr + i * THR_T;
        if (t < T) {
#pragma unroll
            for (int j = 0; j < RN; ++j) {
                const int64_t n = n0 + tc + j * THR_N;
                if (n < N) y[t * N + n] = acc[i][j];
            }
        }
    }
}

constexpr int FD_T = 32, FD_N = 64, FD_K = 16;
__global__ void __launch_bounds__(128) f32_rows_dot_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                           float* __restrict__ y, int64_t T, int64_t N, int64_t K) {
    __shared__ __align__(16) float xs[FD_K][FD_T + 4];
    __shared__ __align__(16) float ws[FD_K][FD_N + 4];
    const int tid = threadIdx.x, tr = tid / (FD_N / 4), tc = tid % (FD_N / 4);
    const int64_t t0 = (int64_t) blockIdx.x * FD_T, n0 = (int64_t) blockIdx.y * FD_N;
    float acc[4][4] = {};
    for (int64_t k0 = 0; k0 < K; k0 += FD_K) {
        {
            const int r = tid / 4, kq = (tid % 4) * 4;
            const float4 v = *reinterpret_cast<const float4*>(x + min(t0 + r, T - 1) * K + k0 + kq);
            xs[kq][r] = v.x;
            xs[kq + 1][r] = v.y;
            xs[kq + 2][r] = v.z;
            xs[kq + 3][r] = v.w;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int n = r + h * FD_T;
                const float4 u = *reinterpret_cast<const float4*>(w + min(n0 + n, N - 1) * K + k0 + kq);
                ws[kq][n] = u.x;
                ws[kq + 1][n] = u.y;
                ws[kq + 2][n] = u.z;
                ws[kq + 3][n] = u.w;
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < FD_K; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(&xs[k][tr * 4]);
            const float4 b = *reinterpret_cast<const float4*>(&ws[k][tc * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t t = t0 + tr * 4 + i, n = n0 + tc * 4 + j;
            if (t < T && n < N) y[t * N + n] = acc[i][j];
        }
}

// The GDN a/b projections of a prompt chunk with the gates fused: a and b are the first and last HV (= 48) rows of w
// [2 HV][K] (BF16), gate[t][h] = softplus(a + dt[h]) * ssm_a[h], beta[t][h] = sigmoid(b) - the expressions of gdn_gates.
// The product runs on BF16 tensor cores (m16n8k16): x is split into two BF16 terms (hi + lo, about 17 bits of x; the BF16
// weights are exact), fp32 accumulation.  A 2,048-row chunk is only 128 token tiles of 16, so K is split over a cluster
// of GP_S blocks (each a 64-token tile over all 96 rows and a K / GP_S slice); the partial sums meet through distributed
// shared memory, summed in rank order (deterministic), and each block applies the gates to its 8 tokens.  The four warps
// of a block read the same weights, so those come from L1.
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES - its
// bf16_gdn_gating_proj_gemm_mma fuses the same gating into the a/b projection's epilogue over a split K.
constexpr int GP_AHEAD = 1;   // K / GP_S must be a multiple of 32 GP_AHEAD
constexpr int GP_TT = 64;
#if XOLOTL_CUDA_CC >= 90
constexpr int GP_S = 8;
// In: FP32 x (two BF16 terms) or BF16 x (exact: one term); GP_HV the value heads (48 or 32)
template <class In, int GP_HV>
__global__ void __cluster_dims__(1, 1, GP_S) __launch_bounds__(128)
    gdn_gating_proj_kernel(const In* __restrict__ x, const uint16_t* __restrict__ w, const float* __restrict__ dt,
                           const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta, int64_t T,
                           int64_t K) {
    namespace cg = cooperative_groups;
    constexpr int GP_LD = 2 * GP_HV + 8, GP_NF = 2 * GP_HV / 8;
    __shared__ __align__(16) float part[GP_TT * GP_LD];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int rank = blockIdx.z;
    const int64_t tile0 = (int64_t) blockIdx.x * GP_TT, t0 = tile0 + warp * 16;
    const int64_t kslice = K / GP_S, kbeg = rank * kslice;
    const int64_t ta = min(t0 + g, T - 1), tb = min(t0 + g + 8, T - 1);
    // thread c reads 8 consecutive k per 32 (an mma step takes them as the pairs 0,1 and 2,3: the k order inside a step is
    // free), so the four lanes of a row read 128 contiguous bytes of x and 64 of w, one wide load each
    const In* xa = x + ta * K + kbeg + 8 * c;
    const In* xb = x + tb * K + kbeg + 8 * c;
    const uint16_t* wp = w + (int64_t) g * K + kbeg + 8 * c;   // row 8 j + g of the 96
    float acc[GP_NF][4] = {};
    float4 qx[GP_AHEAD][4];   // the loads run GP_AHEAD steps of 32 k ahead of the products (a register queue)
    uint4 qw[GP_AHEAD][GP_NF];
    auto fetch = [&](int d, int64_t k) {
        if constexpr (sizeof(In) == 4) {
            qx[d][0] = *reinterpret_cast<const float4*>(xa + k);
            qx[d][1] = *reinterpret_cast<const float4*>(xa + k + 4);
            qx[d][2] = *reinterpret_cast<const float4*>(xb + k);
            qx[d][3] = *reinterpret_cast<const float4*>(xb + k + 4);
        } else {   // the eight BF16 values as raw bits in the first two queue slots
            const uint4 ua = *reinterpret_cast<const uint4*>(xa + k), ub = *reinterpret_cast<const uint4*>(xb + k);
            qx[d][0] = *reinterpret_cast<const float4*>(&ua);
            qx[d][2] = *reinterpret_cast<const float4*>(&ub);
        }
#pragma unroll
        for (int j = 0; j < GP_NF; ++j) qw[d][j] = *reinterpret_cast<const uint4*>(wp + (int64_t) 8 * j * K + k);
    };
    auto bf2 = [](float lo, float hi) { return __floats2bfloat162_rn(lo, hi); };
    auto bits = [](__nv_bfloat162 v) { return *reinterpret_cast<unsigned*>(&v); };
#pragma unroll
    for (int d = 0; d < GP_AHEAD; ++d) fetch(d, 32 * d);
    for (int64_t k = 0; k < kslice; k += 32 * GP_AHEAD) {
#pragma unroll
        for (int d = 0; d < GP_AHEAD; ++d) {
            float4 fx[4];
            uint4 wv[GP_NF];
#pragma unroll
            for (int i = 0; i < 4; ++i) fx[i] = qx[d][i];
#pragma unroll
            for (int j = 0; j < GP_NF; ++j) wv[j] = qw[d][j];
            if (k + 32 * (GP_AHEAD + d) < kslice) fetch(d, k + 32 * (GP_AHEAD + d));
#pragma unroll
            for (int step = 0; step < 2; ++step) {   // x = hi + lo, both BF16 (about 17 bits of x), one m16n8k16 each
                if constexpr (sizeof(In) == 2) {   // BF16 x: the codes themselves, one term
                    const uint4 ua = *reinterpret_cast<const uint4*>(&fx[0]), ub = *reinterpret_cast<const uint4*>(&fx[2]);
                    const unsigned h0 = step ? ua.z : ua.x, h1 = step ? ub.z : ub.x, h2 = step ? ua.w : ua.y, h3 = step ? ub.w : ub.y;
#pragma unroll
                    for (int j = 0; j < GP_NF; ++j) {
                        const unsigned b0 = step ? wv[j].z : wv[j].x, b1 = step ? wv[j].w : wv[j].y;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                     : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                                     : "r"(h0), "r"(h1), "r"(h2), "r"(h3), "r"(b0), "r"(b1));
                    }
                    continue;
                }
                const float4 xa4 = fx[step], xb4 = fx[2 + step];
                const __nv_bfloat162 ha0 = bf2(xa4.x, xa4.y), ha1 = bf2(xa4.z, xa4.w);
                const __nv_bfloat162 hb0 = bf2(xb4.x, xb4.y), hb1 = bf2(xb4.z, xb4.w);
                const unsigned hi0 = bits(ha0), hi1 = bits(hb0), hi2 = bits(ha1), hi3 = bits(hb1);
                const unsigned lo0 = bits(bf2(xa4.x - __low2float(ha0), xa4.y - __high2float(ha0)));
                const unsigned lo1 = bits(bf2(xb4.x - __low2float(hb0), xb4.y - __high2float(hb0)));
                const unsigned lo2 = bits(bf2(xa4.z - __low2float(ha1), xa4.w - __high2float(ha1)));
                const unsigned lo3 = bits(bf2(xb4.z - __low2float(hb1), xb4.w - __high2float(hb1)));
#pragma unroll
                for (int j = 0; j < GP_NF; ++j) {
                    const unsigned b0 = step ? wv[j].z : wv[j].x, b1 = step ? wv[j].w : wv[j].y;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                                 : "r"(lo0), "r"(lo1), "r"(lo2), "r"(lo3), "r"(b0), "r"(b1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                                 : "r"(hi0), "r"(hi1), "r"(hi2), "r"(hi3), "r"(b0), "r"(b1));
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < GP_NF; ++j) {
        *reinterpret_cast<float2*>(part + (warp * 16 + g) * GP_LD + 8 * j + 2 * c) = make_float2(acc[j][0], acc[j][1]);
        *reinterpret_cast<float2*>(part + (warp * 16 + g + 8) * GP_LD + 8 * j + 2 * c) = make_float2(acc[j][2], acc[j][3]);
    }
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    const float* remote[GP_S];
#pragma unroll
    for (int q = 0; q < GP_S; ++q) remote[q] = cluster.map_shared_rank(part, q);
    for (int idx = tid; idx < (GP_TT / GP_S) * GP_HV; idx += 128) {
        const int tl = rank * (GP_TT / GP_S) + idx / GP_HV, h = idx % GP_HV;
        float a = 0.f, b = 0.f;
#pragma unroll
        for (int q = 0; q < GP_S; ++q) { a += remote[q][tl * GP_LD + h]; b += remote[q][tl * GP_LD + GP_HV + h]; }
        const int64_t t = tile0 + tl;
        if (t >= T) continue;
        const float v = a + dt[h];
        gate[t * GP_HV + h] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
        beta[t * GP_HV + h] = 1.0f / (1.0f + __expf(-b));
    }
    cluster.sync();   // no block leaves while another still reads its partial sums
}
#else
template <class In, int GP_HV>
__global__ void __launch_bounds__(128)
    gdn_gating_proj_ada_kernel(const In* __restrict__ x, const uint16_t* __restrict__ w, const float* __restrict__ dt,
                               const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta,
                               int64_t T, int64_t K) {
    constexpr int GP_LD = 2 * GP_HV + 8, GP_NF = 2 * GP_HV / 8;
    __shared__ __align__(16) float part[GP_TT * GP_LD];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int64_t tile0 = (int64_t) blockIdx.x * GP_TT, t0 = tile0 + warp * 16;
    const int64_t ta = min(t0 + g, T - 1), tb = min(t0 + g + 8, T - 1);
    const In* xa = x + ta * K + 8 * c;
    const In* xb = x + tb * K + 8 * c;
    const uint16_t* wp = w + (int64_t) g * K + 8 * c;
    float acc[GP_NF][4] = {};
    float4 qx[GP_AHEAD][4];
    uint4 qw[GP_AHEAD][GP_NF];
    auto fetch = [&](int d, int64_t k) {
        if constexpr (sizeof(In) == 4) {
            qx[d][0] = *reinterpret_cast<const float4*>(xa + k);
            qx[d][1] = *reinterpret_cast<const float4*>(xa + k + 4);
            qx[d][2] = *reinterpret_cast<const float4*>(xb + k);
            qx[d][3] = *reinterpret_cast<const float4*>(xb + k + 4);
        } else {
            const uint4 ua = *reinterpret_cast<const uint4*>(xa + k), ub = *reinterpret_cast<const uint4*>(xb + k);
            qx[d][0] = *reinterpret_cast<const float4*>(&ua);
            qx[d][2] = *reinterpret_cast<const float4*>(&ub);
        }
#pragma unroll
        for (int j = 0; j < GP_NF; ++j) qw[d][j] = *reinterpret_cast<const uint4*>(wp + (int64_t) 8 * j * K + k);
    };
    auto bf2 = [](float lo, float hi) { return __floats2bfloat162_rn(lo, hi); };
    auto bits = [](__nv_bfloat162 v) { return *reinterpret_cast<unsigned*>(&v); };
#pragma unroll
    for (int d = 0; d < GP_AHEAD; ++d) fetch(d, 32 * d);
    for (int64_t k = 0; k < K; k += 32 * GP_AHEAD) {
#pragma unroll
        for (int d = 0; d < GP_AHEAD; ++d) {
            float4 fx[4];
            uint4 wv[GP_NF];
#pragma unroll
            for (int i = 0; i < 4; ++i) fx[i] = qx[d][i];
#pragma unroll
            for (int j = 0; j < GP_NF; ++j) wv[j] = qw[d][j];
            if (k + 32 * (GP_AHEAD + d) < K) fetch(d, k + 32 * (GP_AHEAD + d));
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                if constexpr (sizeof(In) == 2) {
                    const uint4 ua = *reinterpret_cast<const uint4*>(&fx[0]), ub = *reinterpret_cast<const uint4*>(&fx[2]);
                    const unsigned h0 = step ? ua.z : ua.x, h1 = step ? ub.z : ub.x, h2 = step ? ua.w : ua.y, h3 = step ? ub.w : ub.y;
#pragma unroll
                    for (int j = 0; j < GP_NF; ++j) {
                        const unsigned b0 = step ? wv[j].z : wv[j].x, b1 = step ? wv[j].w : wv[j].y;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                     : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                                     : "r"(h0), "r"(h1), "r"(h2), "r"(h3), "r"(b0), "r"(b1));
                    }
                    continue;
                }
                const float4 xa4 = fx[step], xb4 = fx[2 + step];
                const __nv_bfloat162 ha0 = bf2(xa4.x, xa4.y), ha1 = bf2(xa4.z, xa4.w);
                const __nv_bfloat162 hb0 = bf2(xb4.x, xb4.y), hb1 = bf2(xb4.z, xb4.w);
                const unsigned hi0 = bits(ha0), hi1 = bits(hb0), hi2 = bits(ha1), hi3 = bits(hb1);
                const unsigned lo0 = bits(bf2(xa4.x - __low2float(ha0), xa4.y - __high2float(ha0)));
                const unsigned lo1 = bits(bf2(xb4.x - __low2float(hb0), xb4.y - __high2float(hb0)));
                const unsigned lo2 = bits(bf2(xa4.z - __low2float(ha1), xa4.w - __high2float(ha1)));
                const unsigned lo3 = bits(bf2(xb4.z - __low2float(hb1), xb4.w - __high2float(hb1)));
#pragma unroll
                for (int j = 0; j < GP_NF; ++j) {
                    const unsigned b0 = step ? wv[j].z : wv[j].x, b1 = step ? wv[j].w : wv[j].y;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                                 : "r"(lo0), "r"(lo1), "r"(lo2), "r"(lo3), "r"(b0), "r"(b1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                                 : "r"(hi0), "r"(hi1), "r"(hi2), "r"(hi3), "r"(b0), "r"(b1));
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < GP_NF; ++j) {
        *reinterpret_cast<float2*>(part + (warp * 16 + g) * GP_LD + 8 * j + 2 * c) = make_float2(acc[j][0], acc[j][1]);
        *reinterpret_cast<float2*>(part + (warp * 16 + g + 8) * GP_LD + 8 * j + 2 * c) = make_float2(acc[j][2], acc[j][3]);
    }
    __syncthreads();
    for (int idx = tid; idx < GP_TT * GP_HV; idx += 128) {
        const int tl = idx / GP_HV, h = idx % GP_HV;
        const int64_t t = tile0 + tl;
        if (t >= T) continue;
        const float a = part[tl * GP_LD + h];
        const float b = part[tl * GP_LD + GP_HV + h];
        const float v = a + dt[h];
        gate[t * GP_HV + h] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
        beta[t * GP_HV + h] = 1.0f / (1.0f + __expf(-b));
    }
}
#endif  // XOLOTL_CUDA_CC >= 90

}  // namespace
}  // namespace xolotl::kernels
