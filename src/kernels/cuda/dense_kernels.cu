// src/kernels/cuda/dense_kernels.cu - see include/strata/kernels/dense_kernels.hpp.
#include "strata/kernels/dense_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
// #231: the tensor-core attention kernels are NVIDIA only (WMMA, PTX); an AMD (HIP) build always takes the older kernels.
#if !defined(__HIPCC__)
#define STRATA_DENSE_TC 1
#include <mma.h>
#endif
#include <cstdlib>

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int kWarps = 8;            // warps per attention block: 8 cells in flight
constexpr int kChunk = 256;          // cells per attention block (one split)
constexpr int kMaxHeadDim = 256;     // the merge maps one thread to one output dim

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ------------------------------------------------------------------------------------------------ RMSNorm
// One block per row; the row is read twice (sum of squares, then scale), which for 5120 floats stays in L1.
__global__ void rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                                int cols, float eps) {
    const float* xr = x + (size_t) blockIdx.x * cols;
    float* orow = out + (size_t) blockIdx.x * cols;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) acc += xr[i] * xr[i];
    acc = warp_sum(acc);
    __shared__ float part[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    __shared__ float scale;
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < (int) (blockDim.x >> 5); ++i) s += part[i];
        scale = rsqrtf(s / (float) cols + eps);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < cols; i += blockDim.x) orow[i] = xr[i] * scale * w[i];
}

// xolotl: one block of 1024 threads per row, the row read once into registers (PER values a thread, cols <= PER * 1024).
template <int PER>
__global__ void __launch_bounds__(1024) rms_norm_reg_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                            float* __restrict__ out, int cols, float eps) {
    const float* xr = x + (size_t) blockIdx.x * cols;
    float* orow = out + (size_t) blockIdx.x * cols;
    float v[PER];
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = threadIdx.x + j * 1024;
        v[j] = i < cols ? xr[i] : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < PER; ++j) acc = __fmaf_rn(v[j], v[j], acc);
    acc = warp_sum(acc);
    __shared__ float part[32];
    __shared__ float scale;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float t = part[lane];
        t = warp_sum(t);
        if (lane == 0) scale = rsqrtf(t / (float) cols + eps);
    }
    __syncthreads();
    const float sc = scale;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = threadIdx.x + j * 1024;
        if (i < cols) orow[i] = v[j] * sc * w[i];
    }
}

// One block per value head: rms over `cols`, then * w[i] * silu(z[i]).
__global__ void gdn_out_norm_kernel(const float* __restrict__ o, const float* __restrict__ z,
                                    const float* __restrict__ w, float* __restrict__ y, int cols, float eps) {
    const float* orow = o + (size_t) blockIdx.x * cols;
    const float* zrow = z + (size_t) blockIdx.x * cols;
    float* yrow = y + (size_t) blockIdx.x * cols;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) acc += orow[i] * orow[i];
    acc = warp_sum(acc);
    __shared__ float part[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    __shared__ float scale;
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < (int) (blockDim.x >> 5); ++i) s += part[i];
        scale = rsqrtf(s / (float) cols + eps);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float g = zrow[i];
        yrow[i] = orow[i] * scale * w[i] * (g / (1.0f + __expf(-g)));
    }
}

// One block of 1024 threads: pass 1 finds the largest logit (lowest index on a tie), pass 2 sums exp(l - max).
__global__ void argmax_prob_kernel(const float* __restrict__ logits, int n, int* __restrict__ out_id,
                                   float* __restrict__ out_p) {
    __shared__ float sv[1024];
    __shared__ int si[1024];
    float best = -FLT_MAX;
    int bi = INT_MAX;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = logits[i];
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }    // NaN compares false: never picked
    }
    sv[threadIdx.x] = best;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float ov = sv[threadIdx.x + s];
            const int oi = si[threadIdx.x + s];
            if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) { sv[threadIdx.x] = ov; si[threadIdx.x] = oi; }
        }
        __syncthreads();
    }
    const float gmax = sv[0];
    const int gid = si[0];
    __syncthreads();
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = logits[i];
        if (!isnan(v)) sum += __expf(v - gmax);
    }
    sv[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sv[threadIdx.x] += sv[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const bool ok = gid != INT_MAX && sv[0] > 0.0f;
        *out_id = ok ? gid : 0;
        *out_p = ok ? 1.0f / sv[0] : 0.0f;
    }
}

__global__ void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ o,
                              int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = g[i];
    o[i] = (a / (1.0f + __expf(-a))) * u[i];
}

// One warp per output row.
__global__ void gemv_f32_kernel(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                int n_in, int n_out) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int lane = threadIdx.x & 31;
    const float* wr = W + (size_t) row * n_in;
    float acc = 0.0f;
    for (int i = lane; i < n_in; i += 32) acc += wr[i] * x[i];
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ void fill_i32_kernel(int32_t* dst, int n, int32_t v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = v;
}

// ------------------------------------------------------------------------------------------------ KV cache
// One head's one cell is head_dim values in one of three layouts (see DenseKvFormat).  Q8 and Q4 are ggml's Q8_0 and
// Q4_0 blocks of 32 values, so lane l of a warp that owns the dims lane + 32 * i finds dim i's block at block i.
struct Q8Blk { __half d; int8_t q[32]; };      // x ~ q * d
struct Q4Blk { __half d; uint8_t q[16]; };     // x ~ (nibble - 8) * d; byte j holds value j (low) and j + 16 (high)
static_assert(sizeof(Q8Blk) == 34 && sizeof(Q4Blk) == 18, "KV block layout");

constexpr int kF16 = DENSE_KV_F16, kQ8 = DENSE_KV_Q8, kQ4 = DENSE_KV_Q4;

__host__ __device__ constexpr int cell_bytes(int fmt, int head_dim) {
    return fmt == kF16 ? head_dim * 2 : fmt == kQ8 ? head_dim / 32 * 34 : head_dim / 32 * 18;
}

// In-place orthonormal Walsh-Hadamard transform of 256 floats in shared memory, by the 256 threads of the block.
// It is symmetric and its own inverse: applying it twice gives the input back.
__device__ __forceinline__ void fwht256_shared(float* buf) {
    const int t = threadIdx.x;
    for (int len = 1; len < 256; len <<= 1) {
        __syncthreads();
        const float a = buf[t], b = buf[t ^ len];
        __syncthreads();
        buf[t] = (t & len) ? (b - a) : (a + b);
    }
    __syncthreads();
    buf[t] *= 0.0625f;                      // 1 / sqrt(256)
    __syncthreads();
}

// Stores buf[0..head_dim) as one cell.  One warp per block of 32 values; blockDim.x == head_dim.
template <int F>
__device__ __forceinline__ void kv_store_cell(uint8_t* cell, const float* buf) {
    const int t = threadIdx.x;
    if (F == kF16) { ((__half*) cell)[t] = __float2half(buf[t]); return; }
    const int warp = t >> 5, lane = t & 31;
    const float x = buf[t];
    if (F == kQ8) {
        float amax = fabsf(x);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        Q8Blk* b = (Q8Blk*) cell + warp;
        b->q[lane] = (int8_t) rintf(x * id);
        if (lane == 0) b->d = __float2half(d);
    } else {
        // ggml's Q4_0 rule: d = (the value of largest magnitude, with its sign) / -8; q = min(15, trunc(x / d + 8.5)).
        // The pair (|x|, lane) is a total order, so every lane of the butterfly ends on the same winner.
        float mx = x, ax = fabsf(x);
        int idx = lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, mx, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            const float oa = fabsf(om);
            if (oa > ax || (oa == ax && oi < idx)) { mx = om; ax = oa; idx = oi; }
        }
        const float d = mx / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const int q = min(15, (int) (x * id + 8.5f));
        const int qh = __shfl_down_sync(0xffffffffu, q, 16);
        Q4Blk* b = (Q4Blk*) cell + warp;
        if (lane < 16) b->q[lane] = (uint8_t) (q | (qh << 4));
        if (lane == 0) b->d = __float2half(d);
    }
}

// The value of dim (lane + 32 * i) of a cell.
template <int F>
__device__ __forceinline__ float kv_val(const uint8_t* cell, int i, int lane) {
    if (F == kF16) return __half2float(((const __half*) cell)[lane + 32 * i]);
    if (F == kQ8) {
        const Q8Blk* b = (const Q8Blk*) cell + i;
        return (float) b->q[lane] * __half2float(b->d);
    }
    const Q4Blk* b = (const Q4Blk*) cell + i;
    const int by = b->q[lane & 15];
    return (float) ((lane < 16 ? (by & 15) : (by >> 4)) - 8) * __half2float(b->d);
}

template <int KF, int VF>
__global__ void kv_append_kernel(uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const float* __restrict__ k,
                                 const float* __restrict__ v, int pos, int head_dim, int max_ctx) {
    __shared__ float buf[kMaxHeadDim];
    const int h = blockIdx.x, t = threadIdx.x;
    const size_t cell = (size_t) h * max_ctx + pos;
    buf[t] = k[(size_t) h * head_dim + t];
    __syncthreads();
    if (KF == kQ4) fwht256_shared(buf);
    kv_store_cell<KF>(kc + cell * cell_bytes(KF, head_dim), buf);
    __syncthreads();
    buf[t] = v[(size_t) h * head_dim + t];
    __syncthreads();
    if (VF == kQ4) fwht256_shared(buf);
    kv_store_cell<VF>(vc + cell * cell_bytes(VF, head_dim), buf);
}

// ------------------------------------------------------------------------------------------------ attention
// Grid (n_head, n_splits), 256 threads = 8 warps.  A warp owns a cell at a time: its 32 lanes hold head_dim/32
// dims each (strided by 32 so the loads coalesce), the dot product is a warp reduction, and the warp's
// running (m, l, acc) is the online softmax over the cells it visited (cells t = begin + warp, +8, ...).
// With Q4 keys q is rotated (Walsh-Hadamard) first; the scores q . k are the same in the rotated space.
template <int KF, int VF>
__global__ void attn_partial_kernel(const float* __restrict__ q, const uint8_t* __restrict__ K,
                                    const uint8_t* __restrict__ V, float* __restrict__ part_acc,
                                    float* __restrict__ part_ml, int n_head, int n_kv, int head_dim, int n_ctx,
                                    int max_ctx, float scale, int n_splits) {
    const int h = blockIdx.x, split = blockIdx.y;
    const int kvh = h / (n_head / n_kv);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int per = head_dim >> 5;                       // dims per lane, <= 8

    __shared__ float sq[kMaxHeadDim];
    float qv[8];
    if (KF == kQ4) {                                      // head_dim == 256: one thread per dim
        sq[threadIdx.x] = q[(size_t) h * head_dim + threadIdx.x];
        __syncthreads();
        fwht256_shared(sq);
#pragma unroll
        for (int i = 0; i < 8; ++i) qv[i] = i < per ? sq[lane + 32 * i] * scale : 0.0f;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) qv[i] = i < per ? q[(size_t) h * head_dim + lane + 32 * i] * scale : 0.0f;
    }

    const size_t kcell = (size_t) cell_bytes(KF, head_dim), vcell = (size_t) cell_bytes(VF, head_dim);
    const uint8_t* Kb = K + (size_t) kvh * max_ctx * kcell;
    const uint8_t* Vb = V + (size_t) kvh * max_ctx * vcell;
    const int begin = split * kChunk;
    const int end = min(n_ctx, begin + kChunk);

    float m = -FLT_MAX, l = 0.0f, acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    for (int t = begin + warp; t < end; t += kWarps) {
        const uint8_t* kcl = Kb + (size_t) t * kcell;
        float d = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < per) d += qv[i] * kv_val<KF>(kcl, i, lane);
        d = warp_sum(d);
        const float mn = fmaxf(m, d);
        const float corr = __expf(m - mn);               // m == -FLT_MAX on the first cell: exp(-huge) = 0
        const float p = __expf(d - mn);
        l = l * corr + p;
        const uint8_t* vcl = Vb + (size_t) t * vcell;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < per) acc[i] = acc[i] * corr + p * kv_val<VF>(vcl, i, lane);
        m = mn;
    }

    __shared__ float sm[kWarps], sl[kWarps];
    __shared__ float sacc[kWarps][kMaxHeadDim];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        if (i < per) sacc[warp][lane + 32 * i] = acc[i];
    __syncthreads();

    if (threadIdx.x < head_dim) {
        float gm = -FLT_MAX;
        for (int w = 0; w < kWarps; ++w) gm = fmaxf(gm, sm[w]);
        float a = 0.0f, L = 0.0f;
        for (int w = 0; w < kWarps; ++w) {
            if (sl[w] == 0.0f) continue;                 // this warp saw no cell of the chunk
            const float f = __expf(sm[w] - gm);
            a += sacc[w][threadIdx.x] * f;
            L += sl[w] * f;
        }
        part_acc[((size_t) h * n_splits + split) * head_dim + threadIdx.x] = a;
        if (threadIdx.x == 0) {
            part_ml[((size_t) h * n_splits + split) * 2] = L > 0.0f ? gm : -FLT_MAX;
            part_ml[((size_t) h * n_splits + split) * 2 + 1] = L;
        }
    }
}

// Grid n_head, head_dim threads: merges the chunks of one head.  With Q4 values the sum is in the rotated space:
// the rotation (its own inverse) takes it back.
template <int VF>
__global__ void attn_merge_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_ml,
                                  float* __restrict__ out, int head_dim, int n_splits) {
    __shared__ float so[kMaxHeadDim];
    const int h = blockIdx.x;
    float gm = -FLT_MAX;
    for (int s = 0; s < n_splits; ++s) gm = fmaxf(gm, part_ml[((size_t) h * n_splits + s) * 2]);
    float a = 0.0f, L = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float l = part_ml[((size_t) h * n_splits + s) * 2 + 1];
        if (l == 0.0f) continue;
        const float f = __expf(part_ml[((size_t) h * n_splits + s) * 2] - gm);
        a += part_acc[((size_t) h * n_splits + s) * head_dim + threadIdx.x] * f;
        L += l * f;
    }
    float val = L > 0.0f ? a / L : 0.0f;
    if (VF == kQ4) {
        so[threadIdx.x] = val;
        __syncthreads();
        fwht256_shared(so);
        val = so[threadIdx.x];
    }
    out[(size_t) h * head_dim + threadIdx.x] = val;
}

int splits_for(int cells) { return (cells + kChunk - 1) / kChunk; }

// ------------------------------------------------------------------------------------------------ multi-column attention
// xolotl: the n columns of a verify window (column c sees cells [0, n_ctx0 + c)) in ONE launch.  A warp loads a K / V
// cell once and updates every column that sees it, so the cache is read once per window instead of once per column
// (the old path launched dense_attn_decode per column).  Per column it is the split-K decode above, cell for cell and
// split for split; the products use explicit fma / mul so the arithmetic does not depend on how many columns share
// the launch: a column computes the same bits alone (n = 1, single steps) as inside a window.
// Grid (n_head, splits of the widest column), 256 threads.  q is [n][n_head][head_dim]; the partials of column c
// sit at scratch + c * dense_attn_scratch_bytes(...) / 4 with column c's own n_splits as the stride.
template <int KF, int VF, int NQ>
__global__ void __launch_bounds__(kWarps * 32) attn_partial_multi_kernel(
        const float* __restrict__ q, const uint8_t* __restrict__ K, const uint8_t* __restrict__ V,
        float* __restrict__ scratch, size_t col_stride, int max_splits, int n_head, int n_kv, int head_dim,
        int n_ctx0, int ncols, int max_ctx, float scale) {
    const int h = blockIdx.x, split = blockIdx.y;
    const int kvh = h / (n_head / n_kv);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int per = head_dim >> 5;
    const int begin = split * kChunk;
    const int end_all = min(n_ctx0 + ncols - 1, begin + kChunk);

    __shared__ float sq[NQ][kMaxHeadDim];
    for (int c = 0; c < ncols; ++c) {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) sq[c][i] = q[((size_t) c * n_head + h) * head_dim + i];
        if (KF == kQ4) fwht256_shared(sq[c]);                // head_dim == 256 == blockDim.x
    }
    __syncthreads();
    // the per-lane query values, scaled exactly as the one-column kernel scales them
    float qv[NQ][8];
#pragma unroll
    for (int c = 0; c < NQ; ++c)
#pragma unroll
        for (int i = 0; i < 8; ++i) qv[c][i] = (c < ncols && i < per) ? __fmul_rn(sq[c][lane + 32 * i], scale) : 0.0f;

    const size_t kcell = (size_t) cell_bytes(KF, head_dim), vcell = (size_t) cell_bytes(VF, head_dim);
    const uint8_t* Kb = K + (size_t) kvh * max_ctx * kcell;
    const uint8_t* Vb = V + (size_t) kvh * max_ctx * vcell;

    float m[NQ], l[NQ], acc[NQ][8];
#pragma unroll
    for (int c = 0; c < NQ; ++c) {
        m[c] = -FLT_MAX; l[c] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[c][i] = 0.0f;
    }
    for (int t = begin + warp; t < end_all; t += kWarps) {
        const uint8_t* kcl = Kb + (size_t) t * kcell;
        const uint8_t* vcl = Vb + (size_t) t * vcell;
        float kr[8], vr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            kr[i] = i < per ? kv_val<KF>(kcl, i, lane) : 0.0f;
            vr[i] = i < per ? kv_val<VF>(vcl, i, lane) : 0.0f;
        }
#pragma unroll
        for (int c = 0; c < NQ; ++c) {
            if (c >= ncols || t >= n_ctx0 + c) continue;     // column c sees cells [0, n_ctx0 + c)
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (i < per) d = __fmaf_rn(qv[c][i], kr[i], d);
            d = warp_sum(d);
            const float mn = fmaxf(m[c], d);
            const float corr = __expf(m[c] - mn);
            const float p = __expf(d - mn);
            l[c] = __fmaf_rn(l[c], corr, p);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (i < per) acc[c][i] = __fmaf_rn(p, vr[i], __fmul_rn(acc[c][i], corr));
            m[c] = mn;
        }
    }

    __shared__ float sm[kWarps], sl[kWarps];
    __shared__ float sacc[kWarps][kMaxHeadDim];
#pragma unroll
    for (int c = 0; c < NQ; ++c) {
        if (c >= ncols) break;
        const int n_splits = (n_ctx0 + c + kChunk - 1) / kChunk;
        if (split >= n_splits) continue;                       // uniform over the block
        if (lane == 0) { sm[warp] = m[c]; sl[warp] = l[c]; }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < per) sacc[warp][lane + 32 * i] = acc[c][i];
        __syncthreads();
        if (threadIdx.x < head_dim) {
            float gm = -FLT_MAX;
            for (int w = 0; w < kWarps; ++w) gm = fmaxf(gm, sm[w]);
            float a = 0.0f, L = 0.0f;
            for (int w = 0; w < kWarps; ++w) {
                if (sl[w] == 0.0f) continue;
                const float f = __expf(sm[w] - gm);
                a = __fmaf_rn(sacc[w][threadIdx.x], f, a);
                L = __fmaf_rn(sl[w], f, L);
            }
            float* part_acc = scratch + (size_t) c * col_stride;
            float* part_ml = part_acc + (size_t) n_head * max_splits * head_dim;
            part_acc[((size_t) h * n_splits + split) * head_dim + threadIdx.x] = a;
            if (threadIdx.x == 0) {
                part_ml[((size_t) h * n_splits + split) * 2] = L > 0.0f ? gm : -FLT_MAX;
                part_ml[((size_t) h * n_splits + split) * 2 + 1] = L;
            }
        }
        __syncthreads();
    }
}

// Grid (n_head, n), head_dim threads: merges the splits (of `chunk` cells) of column blockIdx.y.
template <int VF>
__global__ void attn_merge_multi_kernel(const float* __restrict__ scratch, size_t col_stride, int max_splits,
                                        float* __restrict__ out, int n_head, int head_dim, int n_ctx0, int chunk) {
    __shared__ float so[kMaxHeadDim];
    const int h = blockIdx.x, c = blockIdx.y;
    const int n_splits = (n_ctx0 + c + chunk - 1) / chunk;      // chunk: kChunk, or the TC decode's split length
    const float* part_acc = scratch + (size_t) c * col_stride;
    const float* part_ml = part_acc + (size_t) n_head * max_splits * head_dim;
    float gm = -FLT_MAX;
    for (int s = 0; s < n_splits; ++s) gm = fmaxf(gm, part_ml[((size_t) h * n_splits + s) * 2]);
    float a = 0.0f, L = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float l = part_ml[((size_t) h * n_splits + s) * 2 + 1];
        if (l == 0.0f) continue;
        const float f = __expf(part_ml[((size_t) h * n_splits + s) * 2] - gm);
        a = __fmaf_rn(part_acc[((size_t) h * n_splits + s) * head_dim + threadIdx.x], f, a);
        L = __fmaf_rn(l, f, L);
    }
    float val = L > 0.0f ? a / L : 0.0f;
    if (VF == kQ4) {
        so[threadIdx.x] = val;
        __syncthreads();
        fwht256_shared(so);
        val = so[threadIdx.x];
    }
    out[((size_t) c * n_head + h) * head_dim + threadIdx.x] = val;
}


// ================================================================================== the batched prompt kernels
// The same arithmetic as the per-token path above, with the token as the slow index, so a chunk of T tokens lands on
// the same logits as feeding those tokens through step() one at a time.

__global__ void split_q_kernel(const float* __restrict__ q_full, float* __restrict__ q, int head_dim) {
    const int row = blockIdx.x;                       // one row per (token, query head)
    const float* src = q_full + (size_t) row * 2 * head_dim;
    float* dst = q + (size_t) row * head_dim;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) dst[i] = src[i];
}

// out[i] = attn[i] * sigmoid(gate) with the gate the second half of the head's [q | gate] block.
__global__ void gate_apply_kernel(const float* __restrict__ attn, const float* __restrict__ q_full,
                                  float* __restrict__ out, int head_dim, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t row = i / head_dim, d = i - row * head_dim;
    const float g = q_full[row * 2 * head_dim + head_dim + d];
    out[i] = attn[i] * (1.0f / (1.0f + __expf(-g)));
}

// The grid rounds rows up to a whole number of blocks, so the tail threads have to be turned off: a short final
// prompt chunk (or a decode pass whose n * n_head is not a multiple of the block size) would otherwise write past the
// end of the position buffer and into whatever allocation follows it.
__global__ void positions_kernel(int32_t* dst, int rows, int heads, int32_t pos0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    dst[i] = pos0 + (int32_t) (i / heads);
}

// grid (n_kv, T): one block per (KV head, token) writes that token's cell of that head's cache.  blockDim.x ==
// head_dim, the same requirement kv_append_kernel has: kv_store_cell wants one thread per value and fwht256_shared
// wants the 256 threads of a 256-wide head.
template <int KF, int VF>
__global__ void kv_append_rows_kernel(uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const float* __restrict__ k,
                                      const float* __restrict__ v, int pos0, int n_kv, int head_dim, int max_ctx) {
    __shared__ float buf[kMaxHeadDim];
    const int h = blockIdx.x, t = blockIdx.y;
    const size_t cell = (size_t) h * max_ctx + pos0 + t;
    const float* kh = k + ((size_t) t * n_kv + h) * head_dim;
    const float* vh = v + ((size_t) t * n_kv + h) * head_dim;
    buf[threadIdx.x] = kh[threadIdx.x];
    __syncthreads();
    if (KF == kQ4) fwht256_shared(buf);
    kv_store_cell<KF>(kc + cell * cell_bytes(KF, head_dim), buf);
    __syncthreads();
    buf[threadIdx.x] = vh[threadIdx.x];
    __syncthreads();
    if (VF == kQ4) fwht256_shared(buf);
    kv_store_cell<VF>(vc + cell * cell_bytes(VF, head_dim), buf);
}

// One block per (query head, token): the decode kernel's warp-per-cell online softmax, restricted to the causal
// range [0, pos0 + t].  No split-K: the (head, token) grid already gives n_head * T blocks.  The KV formats are the
// same the decode path reads, so a chunk and a token at a time land on the same cache.
template <int KF, int VF>
__global__ void attn_chunk_kernel(const float* __restrict__ q, const uint8_t* __restrict__ K,
                                  const uint8_t* __restrict__ V, float* __restrict__ out, int n_head, int n_kv,
                                  int head_dim, int pos0, int max_ctx, float scale) {
    const int h = blockIdx.x, t = blockIdx.y;
    const int kvh = h / (n_head / n_kv);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int per = head_dim >> 5;

    __shared__ float sq[kMaxHeadDim];
    float qv[8];
    if (KF == kQ4) {                                      // head_dim == 256: one thread per dim
        sq[threadIdx.x] = q[((size_t) t * n_head + h) * head_dim + threadIdx.x];
        __syncthreads();
        fwht256_shared(sq);
#pragma unroll
        for (int i = 0; i < 8; ++i) qv[i] = i < per ? sq[lane + 32 * i] * scale : 0.0f;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            qv[i] = i < per ? q[((size_t) t * n_head + h) * head_dim + lane + 32 * i] * scale : 0.0f;
    }

    const size_t kcell = (size_t) cell_bytes(KF, head_dim), vcell = (size_t) cell_bytes(VF, head_dim);
    const uint8_t* Kb = K + (size_t) kvh * max_ctx * kcell;
    const uint8_t* Vb = V + (size_t) kvh * max_ctx * vcell;
    const int end = pos0 + t + 1;

    float m = -FLT_MAX, l = 0.0f, acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    for (int c = warp; c < end; c += kWarps) {
        const uint8_t* kcl = Kb + (size_t) c * kcell;
        float d = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < per) d += qv[i] * kv_val<KF>(kcl, i, lane);
        d = warp_sum(d);
        const float mn = fmaxf(m, d);
        const float corr = __expf(m - mn);
        const float p = __expf(d - mn);
        l = l * corr + p;
        const uint8_t* vcl = Vb + (size_t) c * vcell;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < per) acc[i] = acc[i] * corr + p * kv_val<VF>(vcl, i, lane);
        m = mn;
    }

    __shared__ float sm[kWarps], sl[kWarps];
    __shared__ float sacc[kWarps][kMaxHeadDim];
    __shared__ float so[kMaxHeadDim];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        if (i < per) sacc[warp][lane + 32 * i] = acc[i];
    __syncthreads();

    // A Q4 value cache means head_dim == 256, so every thread of the block is inside this branch and the rotation's
    // __syncthreads() stay aligned.
    if (threadIdx.x < head_dim) {
        float gm = -FLT_MAX;
        for (int w = 0; w < kWarps; ++w) gm = fmaxf(gm, sm[w]);
        float a = 0.0f, L = 0.0f;
        for (int w = 0; w < kWarps; ++w) {
            if (sl[w] == 0.0f) continue;
            const float f = __expf(sm[w] - gm);
            a += sacc[w][threadIdx.x] * f;
            L += sl[w] * f;
        }
        float val = L > 0.0f ? a / L : 0.0f;
        if (VF == kQ4) {                                  // back from the rotated space
            so[threadIdx.x] = val;
            __syncthreads();
            fwht256_shared(so);
            val = so[threadIdx.x];
        }
        out[((size_t) t * n_head + h) * head_dim + threadIdx.x] = val;
    }
}
// Same arithmetic as attn_chunk_kernel, but one block per (KV head, token) serving the G query heads that share that
// KV head: every K/V cell is loaded and decompressed once instead of G times.  Per head the operations and their
// order are the ones of attn_chunk_kernel, so the result is bit-identical.
template <int KF, int VF, int G>
__global__ void attn_chunk_g_kernel(const float* __restrict__ q, const uint8_t* __restrict__ K,
                                    const uint8_t* __restrict__ V, float* __restrict__ out, int n_head, int n_kv,
                                    int head_dim, int pos0, int max_ctx, float scale) {
    const int kvh = blockIdx.x, t = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int per = head_dim >> 5;

    __shared__ float sq[kMaxHeadDim];
    float qv[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float* qp = q + ((size_t) t * n_head + kvh * G + g) * head_dim;
        if (KF == kQ4) {                                  // head_dim == 256: one thread per dim
            sq[threadIdx.x] = qp[threadIdx.x];
            __syncthreads();
            fwht256_shared(sq);
#pragma unroll
            for (int i = 0; i < 8; ++i) qv[g][i] = i < per ? sq[lane + 32 * i] * scale : 0.0f;
            __syncthreads();                              // sq is rewritten by the next head
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) qv[g][i] = i < per ? qp[lane + 32 * i] * scale : 0.0f;
        }
    }

    const size_t kcell = (size_t) cell_bytes(KF, head_dim), vcell = (size_t) cell_bytes(VF, head_dim);
    const uint8_t* Kb = K + (size_t) kvh * max_ctx * kcell;
    const uint8_t* Vb = V + (size_t) kvh * max_ctx * vcell;
    const int end = pos0 + t + 1;

    float m[G], l[G], acc[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -FLT_MAX;
        l[g] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
    }

    for (int c = warp; c < end; c += kWarps) {
        const uint8_t* kcl = Kb + (size_t) c * kcell;
        float kk[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) kk[i] = i < per ? kv_val<KF>(kcl, i, lane) : 0.0f;
        float pg[G], cg[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (i < per) d += qv[g][i] * kk[i];
            d = warp_sum(d);
            const float mn = fmaxf(m[g], d);
            cg[g] = __expf(m[g] - mn);
            pg[g] = __expf(d - mn);
            l[g] = l[g] * cg[g] + pg[g];
            m[g] = mn;
        }
        const uint8_t* vcl = Vb + (size_t) c * vcell;
        float vv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) vv[i] = i < per ? kv_val<VF>(vcl, i, lane) : 0.0f;
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (i < per) acc[g][i] = acc[g][i] * cg[g] + pg[g] * vv[i];
    }

    // The cross-warp merge, one head at a time so the 8 x 256 float buffer is reused (G of them would not fit in 48 KiB).
    __shared__ float sm[G][kWarps], sl[G][kWarps];
    __shared__ float sacc[kWarps][kMaxHeadDim];
    __shared__ float so[kMaxHeadDim];
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < G; ++g) { sm[g][warp] = m[g]; sl[g][warp] = l[g]; }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < per) sacc[warp][lane + 32 * i] = acc[g][i];
        __syncthreads();
        if (threadIdx.x < head_dim) {
            float gm = -FLT_MAX;
            for (int w = 0; w < kWarps; ++w) gm = fmaxf(gm, sm[g][w]);
            float a = 0.0f, L = 0.0f;
            for (int w = 0; w < kWarps; ++w) {
                if (sl[g][w] == 0.0f) continue;
                const float f = __expf(sm[g][w] - gm);
                a += sacc[w][threadIdx.x] * f;
                L += sl[g][w] * f;
            }
            float val = L > 0.0f ? a / L : 0.0f;
            if (VF == kQ4) {                              // back from the rotated space
                so[threadIdx.x] = val;
                __syncthreads();
                fwht256_shared(so);
                val = so[threadIdx.x];
            }
            out[((size_t) t * n_head + kvh * G + g) * head_dim + threadIdx.x] = val;
        }
        __syncthreads();                                  // sacc is rewritten by the next head
    }
}
#ifdef STRATA_DENSE_TC
// ---- tensor-core chunk attention: block = (KV head, tile of BQ = 48 / G tokens) x the G query heads that share the KV
// head = 48 rows (G 6: 8 tokens, Qwen3.8-27B; G 12: 4 tokens, Swift / 24 heads over 2 KV heads).  K/V cells are dequantized to half in shared memory once per block and multiplied with WMMA.
// Two passes over the cells: pass 1 finds each row's max, pass 2 recomputes S, forms P = exp(S - max) and accumulates
// P V in registers with no rescaling (WMMA does not expose which row an accumulator element belongs to).
// head_dim == 256, 256 threads, 48 % G == 0.  Dynamic shared memory: 54144 bytes.
constexpr int kTcSmem = 54144;

template <int F>
__device__ __forceinline__ void tc_load_tile(__half* dst, const uint8_t* Base, size_t cellb, int c0, int cmax) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;       // thread == dim (lane + 32 * warp)
    for (int c = 0; c < 32; ++c) {
        float v = 0.0f;
        if (c0 + c < cmax) v = kv_val<F>(Base + (size_t) (c0 + c) * cellb, warp, lane);
        dst[c * 264 + threadIdx.x] = __float2half(v);
    }
}

template <int KF, int VF, int G>
__global__ void __launch_bounds__(256) attn_chunk_tc_kernel(const float* __restrict__ q, const uint8_t* __restrict__ K,
                                                            const uint8_t* __restrict__ V, float* __restrict__ out,
                                                            int T, int n_head, int pos0, int max_ctx, float scale) {
    using namespace nvcuda;
    constexpr int D = 256, BQ = 48 / G, R = 48, BK = 32, LD = 264, SL = 40;
    static_assert(48 % G == 0, "48 rows = BQ tokens x G heads");
    extern __shared__ __align__(128) uint8_t smem_raw[];
    __half* Qs = (__half*) smem_raw;                       // [48][264]
    __half* KVs = (__half*) (smem_raw + 25344);            // [32][264]  (reused as Os float [16][264] at the end)
    float* Os = (float*) KVs;
    float* Ss = (float*) (smem_raw + 42240);               // [48][40]
    __half* Ps = (__half*) (smem_raw + 49920);             // [48][40]
    float* ms = (float*) (smem_raw + 53760);
    float* ls = ms + R;

    const int kvh = blockIdx.x, t0 = blockIdx.y * BQ;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int ntok = min(BQ, T - t0);
    const size_t kcell = (size_t) cell_bytes(KF, D), vcell = (size_t) cell_bytes(VF, D);
    const uint8_t* Kb = K + (size_t) kvh * max_ctx * kcell;
    const uint8_t* Vb = V + (size_t) kvh * max_ctx * vcell;

    // ---- Q (scaled, rotated for Q4 keys) -> half, row r = token * G + head-in-group
    for (int r = 0; r < R; ++r) {
        const int tl = r / G, g = r % G;
        float v = 0.0f;
        if (tl < ntok) v = q[((size_t) (t0 + tl) * n_head + kvh * G + g) * D + tid];
        if (KF == kQ4) {
            Ss[tid] = v;
            __syncthreads();
            fwht256_shared(Ss);
            v = Ss[tid];
            __syncthreads();
        }
        Qs[r * LD + tid] = __float2half(v * scale);
    }
    if (tid < R) { ms[tid] = -FLT_MAX; ls[tid] = 0.0f; }
    __syncthreads();

    const int cmax = pos0 + t0 + ntok;                          // cells [0, cmax) can be seen by some row of the tile
    const int ntiles = (cmax + BK - 1) / BK;

    auto compute_S = [&]() {
        if (warp < 6) {
            const int rt = warp >> 1, ct = warp & 1;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.0f);
            for (int k = 0; k < 16; ++k) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(a, Qs + rt * 16 * LD + k * 16, LD);
                wmma::load_matrix_sync(b, KVs + ct * 16 * LD + k * 16, LD);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(Ss + rt * 16 * SL + ct * 16, c, SL, wmma::mem_row_major);
        }
    };

    // ---- pass 1: row maxima
    for (int tile = 0; tile < ntiles; ++tile) {
        const int c0 = tile * BK;
        tc_load_tile<KF>(KVs, Kb, kcell, c0, cmax);
        __syncthreads();
        compute_S();
        __syncthreads();
        for (int j = 0; j < 6; ++j) {
            const int r = warp * 6 + j, tl = r / G;
            const int lim = tl < ntok ? pos0 + t0 + tl + 1 : 0;
            float s = (c0 + lane < lim) ? Ss[r * SL + lane] : -FLT_MAX;
            for (int o = 16; o > 0; o >>= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, o));
            if (lane == 0) ms[r] = fmaxf(ms[r], s);
        }
    }
    __syncthreads();

    // ---- pass 2: P = exp(S - max), l = sum P, O += P V
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[3][2];
#pragma unroll
    for (int rt = 0; rt < 3; ++rt)
#pragma unroll
        for (int i = 0; i < 2; ++i) wmma::fill_fragment(oacc[rt][i], 0.0f);

    for (int tile = 0; tile < ntiles; ++tile) {
        const int c0 = tile * BK;
        tc_load_tile<KF>(KVs, Kb, kcell, c0, cmax);
        __syncthreads();
        compute_S();
        __syncthreads();
        for (int j = 0; j < 6; ++j) {
            const int r = warp * 6 + j, tl = r / G;
            const int lim = tl < ntok ? pos0 + t0 + tl + 1 : 0;
            const float p = (c0 + lane < lim) ? __expf(Ss[r * SL + lane] - ms[r]) : 0.0f;
            Ps[r * SL + lane] = __float2half(p);
            const float ps = warp_sum(p);
            if (lane == 0) ls[r] += ps;
        }
        tc_load_tile<VF>(KVs, Vb, vcell, c0, cmax);        // K is no longer needed: S is in Ss
        __syncthreads();
        for (int ks = 0; ks < 2; ++ks) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[3];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[2];
#pragma unroll
            for (int rt = 0; rt < 3; ++rt) wmma::load_matrix_sync(a[rt], Ps + rt * 16 * SL + ks * 16, SL);
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(b[i], KVs + ks * 16 * LD + (warp * 2 + i) * 16, LD);
#pragma unroll
            for (int rt = 0; rt < 3; ++rt)
#pragma unroll
                for (int i = 0; i < 2; ++i) wmma::mma_sync(oacc[rt][i], a[rt], b[i], oacc[rt][i]);
        }
        __syncthreads();
    }

    // ---- output: stage 16 rows at a time through shared memory, normalise, (inverse rotation for Q4 values), store
    for (int rt = 0; rt < 3; ++rt) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
            wmma::store_matrix_sync(Os + (warp * 2 + i) * 16, oacc[rt][i], LD, wmma::mem_row_major);
        __syncthreads();
        for (int i = 0; i < 16; ++i) {
            const int r = rt * 16 + i, tl = r / G, g = r % G;
            float* row = Os + i * LD;
            const float inv = ls[r] > 0.0f ? 1.0f / ls[r] : 0.0f;
            row[tid] *= inv;
            __syncthreads();
            if (VF == kQ4) fwht256_shared(row);
            if (tl < ntok) out[((size_t) (t0 + tl) * n_head + kvh * G + g) * D + tid] = row[tid];
        }
        __syncthreads();
    }
}

template <int KF, int VF, int G>
void launch_attn_chunk_tc(const float* q, const uint8_t* K, const uint8_t* V, float* out, int T, int n_head, int n_kv,
                          int pos0, int max_ctx, float scale, cudaStream_t st) {
    static bool armed[64] = {};                            // one flag per GPU and instantiation
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return;
    if (!armed[dev]) {
        cudaFuncSetAttribute(attn_chunk_tc_kernel<KF, VF, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, kTcSmem);
        armed[dev] = true;
    }
    constexpr int BQ = 48 / G;
    attn_chunk_tc_kernel<KF, VF, G><<<dim3(n_kv, (T + BQ - 1) / BQ), 256, kTcSmem, st>>>(q, K, V, out, T, n_head, pos0, max_ctx, scale);
}

// ---- xolotl (3 Dec 2026): tensor-core flash decode (default; STRATA_DENSE_TC_ATTN=0 = the scalar / two-pass kernels).  attn_partial_multi_kernel runs one
// block per QUERY head and per 256-cell split and pays a serial warp reduction per (head, cell): at 115K context its
// loop took 21 of a 40 ms token (46 of 68 ms with an MTP window of 4 columns).  Here a block owns one KV head, one
// split of `spl` cells (sized so the grid is about one wave) and up to MT * 16 rows, a row being a (column c, query
// head j of the group) pair, row = c * G + j (grid z walks groups of rows).  The split is walked in tiles of 32 cells:
// a tile's raw K and V cells (contiguous runs per KV head) arrive by cp.async, NST - 1 tiles ahead; Q8 / Q4 tiles are
// dequantized to half in shared memory (two values per thread step, exact: an int times a half scale rounds the same
// in half as through float), F16 tiles are used as they land.  S = Q K^T and O += P V run on WMMA with an online
// softmax: the row's running max moves per tile and the O accumulators are rescaled in registers - the row of each
// accumulator element is read off a probe fragment (an accumulator loaded from a matrix whose entries are their own
// row index), so no fragment layout is assumed.  The partials (part_acc unnormalised, part_ml = (max, l)) have the
// layout attn_partial_multi_kernel writes with `spl` in place of kChunk; attn_merge_multi_kernel takes the chunk.
// head_dim == 256, 256 threads.  Not bit-identical to the scalar kernel (half Q / K / P / V; rel ~6e-4 on random
// data, tests/cuda/dense_attn_tc_check.cu).
constexpr int kDtLd = 264, kDtSl = 40, kDtTile = 32, kDtSmemMax = 101376;
// The split length of the verify-window / decode path.  Default kChunk (256), the scalar kernel's: a column's splits,
// and so its bits, do not depend on how many columns share the launch (a window column == the same step alone, the
// engine's invariant; --selftest "window x8").  STRATA_DENSE_TC_SPLIT=auto sizes the splits to one wave of the GPU
// instead: at 115K context (24 heads over 4 KV heads, k8v4, 4090) 0.394 vs 0.549 ms per layer for one column, 0.462 vs
// 0.695 for four, but a window column then differs from the same step alone in the last bits.  A number = that length.
int g_dtc_spl = -1;                                       // -1: read STRATA_DENSE_TC_SPLIT on first use; 0: auto

__host__ __device__ constexpr bool dtc_needs_kvs(int kf, int vf) { return kf != kF16 || vf != kF16; }
__host__ __device__ constexpr int dtc_stage_bytes(int kf, int vf) {
    return kDtTile * (cell_bytes(kf, 256) + cell_bytes(vf, 256));
}
// Qs R x 264 half | KVs 32 x 264 half (Q8 / Q4 only) | Ss R x 40 float | Ps R x 40 half | ms, ls, cs R float |
// probe 16 x 16 float | NST stages (K tile bytes, then V tile bytes).  Every piece is a multiple of 128 bytes.
__host__ __device__ constexpr int dtc_smem_bytes(int kf, int vf, int mt, int nst) {
    return mt * 16 * kDtLd * 2 + (dtc_needs_kvs(kf, vf) ? kDtTile * kDtLd * 2 : 0) + mt * 16 * kDtSl * 4 +
           mt * 16 * kDtSl * 2 + ((mt * 16 * 3 * 4 + 127) / 128) * 128 + 16 * 16 * 4 + nst * dtc_stage_bytes(kf, vf);
}

// Turing (sm_75, issue #209) has no cp.async: there a stage is a plain 16-byte copy (done when the call returns), so
// commit and wait have nothing to do; the __syncthreads after every wait still publishes the tile to the block.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define STRATA_DT_SYNC_COPY 1
#endif
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
#if defined(STRATA_DT_SYNC_COPY)
    *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
#else
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if !defined(STRATA_DT_SYNC_COPY)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if !defined(STRATA_DT_SYNC_COPY)
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

// Dequantizes the first nv cells of a raw tile into dst [32][264] half (cells nv.. -> 0).  A thread step is two
// adjacent dims of one cell: one 16-bit load, two exact int -> half conversions and a half2 multiply by the scale.
template <int F>
__device__ __forceinline__ void dtc_dequant(__half* dst, const uint8_t* src, int nv) {
    constexpr int cb = cell_bytes(F, 256);
#pragma unroll 4
    for (int k = 0; k < 16; ++k) {
        const int pi = threadIdx.x + 256 * k;              // pair: cell pi / 128, dims 2 (pi % 128) + {0, 1}
        const int c = pi >> 7, dp = pi & 127, blk = dp >> 4, w = (dp & 15) * 2;   // w: value index in its block
        __half2 h = __float2half2_rn(0.0f);
        if (c < nv) {
            if (F == kQ8) {
                const Q8Blk* b = (const Q8Blk*) (src + c * cb) + blk;
                const unsigned u = *(const uint16_t*) (b->q + w);
                const int lo = (int) (int8_t) (u & 0xffu), hi = (int) (int8_t) (u >> 8);
                h = __hmul2(__halves2half2(__int2half_rn(lo), __int2half_rn(hi)), __half2half2(b->d));
            } else {
                const Q4Blk* b = (const Q4Blk*) (src + c * cb) + blk;
                const unsigned u = *(const uint16_t*) (b->q + (w & 15));
                const int sh = w < 16 ? 0 : 4;
                const int lo = (int) ((u >> sh) & 15u) - 8, hi = (int) ((u >> (8 + sh)) & 15u) - 8;
                h = __hmul2(__halves2half2(__int2half_rn(lo), __int2half_rn(hi)), __half2half2(b->d));
            }
        }
        *(__half2*) (dst + c * kDtLd + 2 * dp) = h;
    }
}

// The orthonormal Walsh-Hadamard transform of one 256-vector held by a warp, lane l holding dims l + 32 i in v[i]: the
// butterflies of fwht256_shared (len < 32 across lanes, len >= 32 across i), then 1 / 16.
__device__ __forceinline__ void warp_fwht256(float (&v)[8], int lane) {
#pragma unroll
    for (int len = 1; len < 32; len <<= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], len);
            v[i] = (lane & len) ? (o - v[i]) : (v[i] + o);
        }
#pragma unroll
    for (int len = 1; len < 8; len <<= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (!(i & len)) {
                const float a = v[i], b = v[i | len];
                v[i] = a + b;
                v[i | len] = a - b;
            }
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= 0.0625f;
}

template <int KF, int VF, int MT, int NST>
__global__ void __launch_bounds__(256) attn_decode_tc_kernel(
        const float* __restrict__ q, const uint8_t* __restrict__ K, const uint8_t* __restrict__ V,
        float* __restrict__ scratch, size_t col_stride, int max_splits, int n_head, int n_kv, int n_ctx0, int ncols,
        int max_ctx, float scale, int spl, float* __restrict__ out) {
    using namespace nvcuda;
    constexpr int D = 256, R = MT * 16, RPW = R / 8;     // RPW: rows per warp in the softmax step
    constexpr int kcell = cell_bytes(KF, D), vcell = cell_bytes(VF, D), STG = dtc_stage_bytes(KF, VF);
    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint8_t* p = smem_raw;
    __half* Qs = (__half*) p;            p += R * kDtLd * 2;
    __half* KVs = (__half*) p;           if (dtc_needs_kvs(KF, VF)) p += kDtTile * kDtLd * 2;
    float* Ss = (float*) p;              p += R * kDtSl * 4;
    __half* Ps = (__half*) p;            p += R * kDtSl * 2;
    float* ms = (float*) p;
    float* ls = ms + R;
    float* cs = ls + R;                  p += ((R * 3 * 4 + 127) / 128) * 128;
    float* probe = (float*) p;           p += 16 * 16 * 4;
    uint8_t* stages = p;
    // the output staging (16 rows x 264 floats) reuses KVs, or for F16 / F16 the stages (>= 2 x 32 KB)
    float* Os = dtc_needs_kvs(KF, VF) ? (float*) KVs : (float*) stages;

    const int G = n_head / n_kv;
    const int kvh = blockIdx.x, split = blockIdx.y, row0 = blockIdx.z * R;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int begin = split * spl;
    const int end_all = min(n_ctx0 + ncols - 1, begin + spl);
    const int ntiles = (end_all - begin + kDtTile - 1) / kDtTile;   // >= 1: the grid covers the widest column only
    const uint8_t* Kb = K + (size_t) kvh * max_ctx * kcell;
    const uint8_t* Vb = V + (size_t) kvh * max_ctx * vcell;

    // tile t's K and V bytes -> stage t % NST.  Only cells < end_all are copied (the last KV head ends at max_ctx).
    auto issue = [&](int t) {
        if (t < ntiles) {
            const int c0 = begin + t * kDtTile, nv = min(kDtTile, end_all - c0);
            uint8_t* dst = stages + (t % NST) * STG;
            const uint8_t* ks = Kb + (size_t) c0 * kcell;
            const uint8_t* vs = Vb + (size_t) c0 * vcell;
            const int nk = nv * kcell / 16, nvv = nv * vcell / 16;
            for (int i = tid; i < nk + nvv; i += 256) {
                if (i < nk) cp_async16(dst + i * 16, ks + i * 16);
                else cp_async16(dst + kDtTile * kcell + (i - nk) * 16, vs + (i - nk) * 16);
            }
        }
        cp_async_commit();
    };
    for (int t = 0; t < NST - 1; ++t) issue(t);

    // ---- Q rows -> half, scaled; a warp takes rows warp, warp + 8, ...; lane holds dims lane + 32 i.  Q4 keys: the
    // butterflies of fwht256_shared in registers (len < 32 across lanes, len >= 32 across i), then the scale.
    for (int r = warp; r < R; r += 8) {
        const int gr = row0 + r, c = gr / G, j = gr - c * G;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = c < ncols ? q[((size_t) c * n_head + kvh * G + j) * D + lane + 32 * i] : 0.0f;
        if (KF == kQ4) warp_fwht256(v, lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) Qs[r * kDtLd + lane + 32 * i] = __float2half(v[i] * scale);
    }
    probe[tid] = (float) (tid >> 4);                      // probe[r][c] = r
    if (tid < R) { ms[tid] = -FLT_MAX; ls[tid] = 0.0f; }
    __syncthreads();
    int rowid[8];                                          // the row (0..15) of each accumulator element
    {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> pf;
        wmma::load_matrix_sync(pf, probe, 16, wmma::mem_row_major);
        static_assert(sizeof(pf.x) / sizeof(pf.x[0]) == 8, "16x16 f32 accumulator: 8 elements per thread");
#pragma unroll
        for (int e = 0; e < 8; ++e) rowid[e] = (int) pf.x[e];
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[MT][2];
#pragma unroll
    for (int rt = 0; rt < MT; ++rt)
#pragma unroll
        for (int i = 0; i < 2; ++i) wmma::fill_fragment(oacc[rt][i], 0.0f);

    for (int t = 0; t < ntiles; ++t) {
        cp_async_wait<NST - 2>();                          // this thread's copies of tile t are done
        __syncthreads();                                   // every thread's are; tile t - 1 is fully consumed
        issue(t + NST - 1);                                // into tile t - 1's stage
        const uint8_t* st = stages + (t % NST) * STG;
        const int c0 = begin + t * kDtTile, nv = min(kDtTile, end_all - c0);
        const __half* Kt;
        if (KF == kF16) {
            __half* h = (__half*) st;
            for (int i = nv * D + tid; i < kDtTile * D; i += 256) h[i] = __float2half(0.0f);
            Kt = h;
        } else {
            dtc_dequant<KF>(KVs, st, nv);
            Kt = KVs;
        }
        constexpr int kld = KF == kF16 ? D : kDtLd;
        __syncthreads();
        if (warp < 2 * MT) {                               // S = Q K^T: warp (rt, ct) owns a 16 x 16 tile
            const int rt = warp >> 1, ct = warp & 1;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll 4
            for (int k = 0; k < 16; ++k) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(a, Qs + rt * 16 * kDtLd + k * 16, kDtLd);
                wmma::load_matrix_sync(b, Kt + ct * 16 * kld + k * 16, kld);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(Ss + rt * 16 * kDtSl + ct * 16, acc, kDtSl, wmma::mem_row_major);
        }
        __syncthreads();
        // softmax step (warp per row) and, beside it, V -> half
#pragma unroll
        for (int k = 0; k < RPW; ++k) {
            const int r = warp + 8 * k, c = (row0 + r) / G;
            const int lim = c < ncols ? n_ctx0 + c : 0;   // column c sees cells [0, n_ctx0 + c)
            const bool ok = c0 + lane < lim;
            const float s = ok ? Ss[r * kDtSl + lane] : -FLT_MAX;
            float tm = s;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
            const float mo = ms[r];
            const float mn = fmaxf(mo, tm);
            const __half ph = __float2half(ok ? __expf(s - mn) : 0.0f);
            Ps[r * kDtSl + lane] = ph;
            const float ps = warp_sum(__half2float(ph));
            __syncwarp();
            if (lane == 0) {
                const float corr = __expf(mo - mn);        // mo == -FLT_MAX: 0 (and l, O are still 0)
                ms[r] = mn;
                ls[r] = ls[r] * corr + ps;
                cs[r] = corr;
            }
        }
        const __half* Vt;
        if (VF == kF16) {
            __half* h = (__half*) (st + kDtTile * kcell);
            for (int i = nv * D + tid; i < kDtTile * D; i += 256) h[i] = __float2half(0.0f);
            Vt = h;
        } else {
            dtc_dequant<VF>(KVs, st + kDtTile * kcell, nv);   // K's half tile is done (S is in Ss)
            Vt = KVs;
        }
        constexpr int vld = VF == kF16 ? D : kDtLd;
        __syncthreads();
        // O = O * corr (per row) + P V; warp owns output dims [32 warp, 32 warp + 32) of every row tile
#pragma unroll
        for (int rt = 0; rt < MT; ++rt) {
            float f[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) f[e] = cs[rt * 16 + rowid[e]];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int e = 0; e < 8; ++e) oacc[rt][i].x[e] *= f[e];
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[MT];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[2];
#pragma unroll
            for (int rt = 0; rt < MT; ++rt) wmma::load_matrix_sync(a[rt], Ps + rt * 16 * kDtSl + ks * 16, kDtSl);
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(b[i], Vt + ks * 16 * vld + (warp * 2 + i) * 16, vld);
#pragma unroll
            for (int rt = 0; rt < MT; ++rt)
#pragma unroll
                for (int i = 0; i < 2; ++i) wmma::mma_sync(oacc[rt][i], a[rt], b[i], oacc[rt][i]);
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    // ---- direct output (one split: the prompt path): O / l, Q4 values rotated back, a warp per row
    if (out != nullptr) {
#pragma unroll
        for (int rt = 0; rt < MT; ++rt) {
#pragma unroll
            for (int i = 0; i < 2; ++i)
                wmma::store_matrix_sync(Os + (warp * 2 + i) * 16, oacc[rt][i], kDtLd, wmma::mem_row_major);
            __syncthreads();
#pragma unroll
            for (int i = warp; i < 16; i += 8) {
                const int r = rt * 16 + i, gr = row0 + r, c = gr / G, j = gr - c * G;
                const float inv = ls[r] > 0.0f ? 1.0f / ls[r] : 0.0f;
                float v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = Os[i * kDtLd + lane + 32 * k] * inv;
                if (VF == kQ4) warp_fwht256(v, lane);
                if (c < ncols)
#pragma unroll
                    for (int k = 0; k < 8; ++k) out[((size_t) c * n_head + kvh * G + j) * D + lane + 32 * k] = v[k];
            }
            __syncthreads();
        }
        return;
    }
    // ---- partials: 16 rows at a time through shared memory
#pragma unroll
    for (int rt = 0; rt < MT; ++rt) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
            wmma::store_matrix_sync(Os + (warp * 2 + i) * 16, oacc[rt][i], kDtLd, wmma::mem_row_major);
        __syncthreads();
        for (int i = 0; i < 16; ++i) {
            const int r = rt * 16 + i, gr = row0 + r, c = gr / G, j = gr - c * G;
            if (c >= ncols) break;                         // uniform over the block
            const int n_splits = (n_ctx0 + c + spl - 1) / spl;
            if (split >= n_splits) continue;
            float* part_acc = scratch + (size_t) c * col_stride;
            float* part_ml = part_acc + (size_t) n_head * max_splits * D;
            const size_t pi = (size_t) (kvh * G + j) * n_splits + split;
            part_acc[pi * D + tid] = Os[i * kDtLd + tid];
            if (tid == 0) {
                part_ml[pi * 2] = ls[r] > 0.0f ? ms[r] : -FLT_MAX;
                part_ml[pi * 2 + 1] = ls[r];
            }
        }
        __syncthreads();
    }
}

// Launches the partial kernel; returns the split length the merge must use.  out != nullptr: one split, the kernel
// writes the attention output itself (no scratch, no merge) - the prompt path.
template <int KF, int VF, int MT>
int launch_attn_decode_tc(const float* q, const uint8_t* K, const uint8_t* V, float* scratch, size_t col_stride,
                          int max_splits, int n_head, int n_kv, int n_ctx0, int ncols, int max_ctx, float scale,
                          cudaStream_t st, float* out = nullptr) {
    constexpr int NST = dtc_smem_bytes(KF, VF, MT, 3) <= kDtSmemMax ? 3 : 2;
    constexpr int smem = dtc_smem_bytes(KF, VF, MT, NST);
    static_assert(smem <= kDtSmemMax, "attn_decode_tc shared memory");
    static int slots[64] = {};                             // resident blocks per GPU (per instantiation)
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) throw std::runtime_error("dense_attn_decode_tc: device index");
    if (!slots[dev]) {
        cudaFuncSetAttribute(attn_decode_tc_kernel<KF, VF, MT, NST>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        int sms = 0, per = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, attn_decode_tc_kernel<KF, VF, MT, NST>, 256, smem);
        slots[dev] = std::max(1, sms * std::max(1, per));
    }
    const int rows = ncols * (n_head / n_kv);
    const int groups = (rows + MT * 16 - 1) / (MT * 16);
    const int L = n_ctx0 + ncols - 1;
    // one wave: the split count that fills the resident slots, the length a multiple of 32 and at least kChunk (the
    // scratch was sized for kChunk splits)
    const int want = std::max(1, slots[dev] / (n_kv * groups));
    int spl = (L + want - 1) / want;
    spl = std::max(kChunk, (spl + kDtTile - 1) / kDtTile * kDtTile);
    if (g_dtc_spl < 0) {
        const char* e = std::getenv("STRATA_DENSE_TC_SPLIT");
        g_dtc_spl = !e ? kChunk : std::string(e) == "auto" ? 0 : std::max(kChunk, std::atoi(e) / kDtTile * kDtTile);
    }
    if (g_dtc_spl > 0) spl = g_dtc_spl;
    if (out) spl = (L + kDtTile - 1) / kDtTile * kDtTile;
    if (!out && (L + spl - 1) / spl > max_splits) throw std::runtime_error("dense_attn_decode_tc: splits exceed the scratch");
    const dim3 grid(n_kv, (L + spl - 1) / spl, groups);
    attn_decode_tc_kernel<KF, VF, MT, NST><<<grid, 256, smem, st>>>(q, K, V, scratch, col_stride, max_splits, n_head,
                                                                     n_kv, n_ctx0, ncols, max_ctx, scale, spl, out);
    return spl;
}

template <int KF, int VF>
int launch_attn_decode_tc_mt(const float* q, const uint8_t* K, const uint8_t* V, float* scratch, size_t col_stride,
                             int max_splits, int n_head, int n_kv, int n_ctx0, int ncols, int max_ctx, float scale,
                             cudaStream_t st, float* out = nullptr) {
    constexpr int mtmax = dtc_smem_bytes(KF, VF, 3, 2) <= kDtSmemMax ? 3 : 2;
    const int tiles = (ncols * (n_head / n_kv) + 15) / 16;
    if (tiles == 1) return launch_attn_decode_tc<KF, VF, 1>(q, K, V, scratch, col_stride, max_splits, n_head, n_kv, n_ctx0, ncols, max_ctx, scale, st, out);
    if (tiles == 2 || mtmax == 2) return launch_attn_decode_tc<KF, VF, 2>(q, K, V, scratch, col_stride, max_splits, n_head, n_kv, n_ctx0, ncols, max_ctx, scale, st, out);
    return launch_attn_decode_tc<KF, VF, (mtmax == 3 ? 3 : 2)>(q, K, V, scratch, col_stride, max_splits, n_head, n_kv, n_ctx0, ncols, max_ctx, scale, st, out);
}

// ---- xolotl (3 Dec 2026): FlashAttention-2 style prompt attention (STRATA_DENSE_FA_PROMPT, see the dispatch).  A warp
// owns 16 rows ((token, head-of-group) pairs, row = token * G + head) and keeps everything in registers: Q as mma A
// fragments, S = Q K^T as m16n8k16 accumulators, the online softmax on those (a thread holds rows g and g + 8 of its
// warp, g = lane / 4), P re-packed straight into A fragments (the accumulator layout of two n8 tiles is the A layout of
// one k16 step) and O (16 x 256, 32 n8 tiles).  NW warps share each 32-cell K / V tile, dequantized once per block
// into shared memory (K, then V, in the same buffer) from cp.async raw stages.  head_dim 256, one split, direct output.
// Fragment layouts are those of the PTX ISA for mma.m16n8k16 (.f16 inputs, .f32 accumulate) and ldmatrix.
template <int NW>
constexpr int fa_smem_bytes(int kf, int vf) {
    // KVs [32][264] half | 2 raw stages; Q staging (NW*16 rows x 264 half) and O staging (NW warps x 8 rows x 260
    // float) alias the front
    return kDtTile * kDtLd * 2 + 2 * dtc_stage_bytes(kf, vf) > NW * 8 * 260 * 4
               ? (kDtTile * kDtLd * 2 + 2 * dtc_stage_bytes(kf, vf) > NW * 16 * kDtLd * 2
                      ? kDtTile * kDtLd * 2 + 2 * dtc_stage_bytes(kf, vf) : NW * 16 * kDtLd * 2)
               : (NW * 8 * 260 * 4 > NW * 16 * kDtLd * 2 ? NW * 8 * 260 * 4 : NW * 16 * kDtLd * 2);
}

__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const void* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned (&r)[4], const void* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // sm_75: two m16n8k8 MMAs on the K halves (see exl3_gemv.cu mma_16816)
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *(const unsigned*) &h;
}

// Dequantizes (or copies, F16) the first nv cells of a raw tile into dst [32][264] half, cells nv.. -> 0; NT threads.
template <int F, int NT>
__device__ __forceinline__ void fa_tile(__half* dst, const uint8_t* src, int nv) {
    constexpr int cb = cell_bytes(F, 256);
#pragma unroll 4
    for (int k = 0; k < 4096 / NT; ++k) {
        const int pi = threadIdx.x + NT * k;               // pair: cell pi / 128, dims 2 (pi % 128) + {0, 1}
        const int c = pi >> 7, dp = pi & 127, blk = dp >> 4, w = (dp & 15) * 2;
        __half2 h = __float2half2_rn(0.0f);
        if (c < nv) {
            if (F == kF16) {
                h = *(const __half2*) (src + c * cb + 4 * dp);
            } else if (F == kQ8) {
                const Q8Blk* b = (const Q8Blk*) (src + c * cb) + blk;
                const unsigned u = *(const uint16_t*) (b->q + w);
                h = __hmul2(__halves2half2(__int2half_rn((int) (int8_t) (u & 0xffu)), __int2half_rn((int) (int8_t) (u >> 8))),
                            __half2half2(b->d));
            } else {
                const Q4Blk* b = (const Q4Blk*) (src + c * cb) + blk;
                const unsigned u = *(const uint16_t*) (b->q + (w & 15));
                const int sh = w < 16 ? 0 : 4;
                h = __hmul2(__halves2half2(__int2half_rn((int) ((u >> sh) & 15u) - 8),
                                           __int2half_rn((int) ((u >> (8 + sh)) & 15u) - 8)),
                            __half2half2(b->d));
            }
        }
        *(__half2*) (dst + c * kDtLd + 2 * dp) = h;
    }
}

template <int KF, int VF, int NW>
__global__ void __launch_bounds__(NW * 32, 2) attn_prompt_fa_kernel(
        const float* __restrict__ q, const uint8_t* __restrict__ K, const uint8_t* __restrict__ V,
        float* __restrict__ out, int T, int n_head, int n_kv, int pos0, int max_ctx, float scale) {
    constexpr int D = 256, NT = NW * 32, RB = NW * 16;
    constexpr int kcell = cell_bytes(KF, D), vcell = cell_bytes(VF, D), STG = dtc_stage_bytes(KF, VF);
    extern __shared__ __align__(128) uint8_t smem_raw[];
    __half* KVs = (__half*) smem_raw;
    uint8_t* stages = smem_raw + kDtTile * kDtLd * 2;
    __half* Qst = (__half*) smem_raw;                      // Q staging, before the first copy is issued
    float* Ost = (float*) smem_raw;                        // O staging, after the last tile

    const int G = n_head / n_kv;
    const int kvh = blockIdx.x, row0 = blockIdx.y * RB;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const uint8_t* Kb = K + (size_t) kvh * max_ctx * kcell;
    const uint8_t* Vb = V + (size_t) kvh * max_ctx * vcell;
    // the block's cells: [0, pos0 + last token + 1)
    const int last_tok = min(T - 1, (row0 + RB - 1) / G);
    const int end = pos0 + last_tok + 1;
    const int ntiles = (end + kDtTile - 1) / kDtTile;

    // ---- Q: rows -> half in shared memory (scaled; Q4 keys rotated), then A fragments in registers
    for (int r = warp; r < RB; r += NW) {
        const int gr = row0 + r, t = gr / G, j = gr - t * G;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = t < T ? q[((size_t) t * n_head + kvh * G + j) * D + lane + 32 * i] : 0.0f;
        if (KF == kQ4) warp_fwht256(v, lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) Qst[r * kDtLd + lane + 32 * i] = __float2half(v[i] * scale);
    }
    __syncthreads();
    unsigned qa[16][4];                                    // k-chunk kk: dims [16 kk, 16 kk + 16)
    {
        // ldmatrix x4 for A: matrices (rows 0-7, k 0-7), (rows 8-15, k 0-7), (rows 0-7, k 8-15), (rows 8-15, k 8-15)
        const int mrow = (lane & 7) + ((lane >> 3) & 1) * 8, mcol = (lane >> 4) * 8;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) ldsm_x4(qa[kk], Qst + (warp * 16 + mrow) * kDtLd + kk * 16 + mcol);
    }
    __syncthreads();                                       // Q staging is about to be overwritten

    auto issue = [&](int t) {
        if (t < ntiles) {
            const int c0 = t * kDtTile, nv = min(kDtTile, end - c0);
            uint8_t* dst = stages + (t & 1) * STG;
            const uint8_t* ks = Kb + (size_t) c0 * kcell;
            const uint8_t* vs = Vb + (size_t) c0 * vcell;
            const int nk = nv * kcell / 16, nvv = nv * vcell / 16;
            for (int i = tid; i < nk + nvv; i += NT) {
                if (i < nk) cp_async16(dst + i * 16, ks + i * 16);
                else cp_async16(dst + kDtTile * kcell + (i - nk) * 16, vs + (i - nk) * 16);
            }
        }
        cp_async_commit();
    };
    issue(0);

    // this thread's two rows: their tokens and the last cell each sees
    const int ra = row0 + warp * 16 + g, rb = ra + 8;
    const int ta = ra / G, tb = rb / G;
    const int lima = ta < T ? pos0 + ta + 1 : 0, limb = tb < T ? pos0 + tb + 1 : 0;
    float ma = -FLT_MAX, mb = -FLT_MAX, la = 0.0f, lb = 0.0f;
    float o[32][4];
#pragma unroll
    for (int n = 0; n < 32; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    // ldmatrix lane addressing for B tiles
    const int brow = (lane & 7), bsel = lane >> 3;       // matrix index 0..3

    for (int t = 0; t < ntiles; ++t) {
        cp_async_wait<0>();
        __syncthreads();                                   // tile t landed; the previous PV is done with KVs
        issue(t + 1);
        const uint8_t* st = stages + (t & 1) * STG;
        const int c0 = t * kDtTile, nv = min(kDtTile, end - c0);
        fa_tile<KF, NT>(KVs, st, nv);
        __syncthreads();
        // S = Q K^T: 4 n8 tiles of cells.  x4 matrices: (cells 0-7 | 8-15 of the pair, dims k 0-7 | 8-15)
        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk)
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {               // cells [16 jp, 16 jp + 16)
                unsigned b[4];
                // m0: cells +0..7, dims +0..7; m1: cells +0..7, dims +8..15; m2: cells +8..15, dims +0..7; m3: +8, +8
                ldsm_x4(b, KVs + (jp * 16 + (bsel >> 1) * 8 + brow) * kDtLd + kk * 16 + (bsel & 1) * 8);
                mma16816(s[2 * jp], qa[kk], b[0], b[1]);
                mma16816(s[2 * jp + 1], qa[kk], b[2], b[3]);
            }
        // online softmax: this thread's cells j * 8 + 2 tq + {0, 1}
        float mxa = -FLT_MAX, mxb = -FLT_MAX;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int cell = c0 + j * 8 + 2 * tq + e;
                if (cell >= lima) s[j][e] = -FLT_MAX;
                if (cell >= limb) s[j][2 + e] = -FLT_MAX;
                mxa = fmaxf(mxa, s[j][e]);
                mxb = fmaxf(mxb, s[j][2 + e]);
            }
#pragma unroll
        for (int o2 = 1; o2 < 4; o2 <<= 1) {
            mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, o2));
            mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, o2));
        }
        const float na = fmaxf(ma, mxa), nb = fmaxf(mb, mxb);
        const float ca = __expf(ma - na), cb = __expf(mb - nb);
        ma = na; mb = nb;
        unsigned pa[2][4];                                 // P as A fragments, k16 steps over the 32 cells
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float p[4];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                p[e] = s[j][e] > -FLT_MAX ? __expf(s[j][e] - na) : 0.0f;
                p[2 + e] = s[j][2 + e] > -FLT_MAX ? __expf(s[j][2 + e] - nb) : 0.0f;
            }
            la = la * (j == 0 ? ca : 1.0f) + p[0] + p[1];
            lb = lb * (j == 0 ? cb : 1.0f) + p[2] + p[3];
            // A regs: {row g, k 2tq..}, {row g+8, k 2tq..}, {row g, k 2tq+8..}, {row g+8, k 2tq+8..}
            pa[j >> 1][(j & 1) * 2 + 0] = pack_h2(p[0], p[1]);
            pa[j >> 1][(j & 1) * 2 + 1] = pack_h2(p[2], p[3]);
        }
#pragma unroll
        for (int n = 0; n < 32; ++n) { o[n][0] *= ca; o[n][1] *= ca; o[n][2] *= cb; o[n][3] *= cb; }
        __syncthreads();                                   // every warp is done with K
        fa_tile<VF, NT>(KVs, st + kDtTile * kcell, nv);
        __syncthreads();
        // O += P V: B = V [cell][dim] through ldmatrix.trans.  x4: (cells 0-7, dims n0), (cells 8-15, dims n0),
        // (cells 0-7, dims n0 + 8), (cells 8-15, dims n0 + 8)
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
            for (int np = 0; np < 16; ++np) {              // dims [16 np, 16 np + 16)
                unsigned b[4];
                ldsm_x4_t(b, KVs + (ks * 16 + (bsel & 1) * 8 + brow) * kDtLd + np * 16 + (bsel >> 1) * 8);
                mma16816(o[2 * np], pa[ks], b[0], b[1]);
                mma16816(o[2 * np + 1], pa[ks], b[2], b[3]);
            }
    }
    cp_async_wait<0>();
    __syncthreads();

    // ---- output: l over the quad, O / l, through shared memory 8 rows at a time per warp (Q4 values rotated back)
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
        la += __shfl_xor_sync(0xffffffffu, la, o2);
        lb += __shfl_xor_sync(0xffffffffu, lb, o2);
    }
    float* ow = Ost + warp * 8 * 260;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const float inv = half == 0 ? (la > 0.0f ? 1.0f / la : 0.0f) : (lb > 0.0f ? 1.0f / lb : 0.0f);
#pragma unroll
        for (int n = 0; n < 32; ++n) {
            ow[g * 260 + n * 8 + 2 * tq] = o[n][2 * half] * inv;
            ow[g * 260 + n * 8 + 2 * tq + 1] = o[n][2 * half + 1] * inv;
        }
        __syncwarp();
        for (int i = 0; i < 8; ++i) {
            const int gr = row0 + warp * 16 + half * 8 + i, t = gr / G, j = gr - t * G;
            float v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = ow[i * 260 + lane + 32 * k];
            if (VF == kQ4) warp_fwht256(v, lane);
            if (t < T)
#pragma unroll
                for (int k = 0; k < 8; ++k) out[((size_t) t * n_head + kvh * G + j) * D + lane + 32 * k] = v[k];
        }
        __syncwarp();
    }
}

template <int KF, int VF>
void launch_attn_prompt_fa(const float* q, const uint8_t* K, const uint8_t* V, float* out, int T, int n_head, int n_kv,
                           int pos0, int max_ctx, float scale, cudaStream_t st) {
    constexpr int NW = 4, smem = fa_smem_bytes<NW>(KF, VF);
    static_assert(smem <= kDtSmemMax, "attn_prompt_fa shared memory");
    static bool armed[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) throw std::runtime_error("dense_attn_prompt_fa: device index");
    if (!armed[dev]) {
        cudaFuncSetAttribute(attn_prompt_fa_kernel<KF, VF, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        armed[dev] = true;
    }
    const int rows = T * (n_head / n_kv);
    attn_prompt_fa_kernel<KF, VF, NW><<<dim3(n_kv, (rows + NW * 16 - 1) / (NW * 16)), NW * 32, smem, st>>>(
            q, K, V, out, T, n_head, n_kv, pos0, max_ctx, scale);
}

int g_dense_tc_attn = -1;                                 // -1: read STRATA_DENSE_TC_ATTN on first use (default on)

// Default on where a block may opt in to the flash kernels' shared memory (kDtSmemMax, 99 KB: sm_80 / 86 / 89 / 120);
// Turing (sm_75, 64 KB, issue #209) gets the scalar / two-pass kernels unless STRATA_DENSE_TC_ATTN=1 asks for it.
bool dense_tc_attn_on() {
    if (g_dense_tc_attn < 0) {
        const char* e = std::getenv("STRATA_DENSE_TC_ATTN");
        if (e && e[0]) {
            g_dense_tc_attn = e[0] == '0' ? 0 : 1;
        } else {
            int dev = 0, optin = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
            g_dense_tc_attn = optin >= kDtSmemMax ? 1 : 0;
            if (!g_dense_tc_attn)
                fprintf(stderr, "xolotl-dense: %d bytes of shared memory per block (< %d) - flash attention off "
                                "(STRATA_DENSE_TC_ATTN=1 forces it)\n", optin, kDtSmemMax);
        }
    }
    return g_dense_tc_attn == 1;
}
#endif  // STRATA_DENSE_TC
// grid (ceil(n_out / 4), rows): one warp per output row of W for one input row.
__global__ void gemv_f32_rows_kernel(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ y,
                                     int n_in, int n_out) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int col = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const float* wr = W + (size_t) row * n_in;
    const float* xr = X + (size_t) col * n_in;
    float acc = 0.0f;
    for (int i = lane; i < n_in; i += 32) acc += wr[i] * xr[i];
    acc = warp_sum(acc);
    if (lane == 0) y[(size_t) col * n_out + row] = acc;
}

// xolotl: y = W x with W in Q8_0 GGUF blocks (f16 scale + 32 int8) and x in FP32 - no q8_1 rounding of the activation.
// For files whose error is dominated by the activation rounding (SenseNova-Loop: q8_1 activations cost ~4x the Q8_0
// weights, 18 Nov parity).  One warp per output row, every column in the same pass so the row is read once; eight
// lanes per block (lane k of the eight takes values 4k..4k+3: two 2-byte loads, the block's int8s start at byte 2) so a
// warp walks four consecutive blocks per step.  Accumulation in FP32, the dequantized weight times the FP32 input:
// the same product the reference computes from a dequantized Q8_0 file.
constexpr int kQ80F32MaxCols = 8;
__global__ void gemv_q80_f32_kernel(const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ y,
                                    int n_in, int n_out, int n) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int lane = threadIdx.x & 31, k = lane & 7;
    const int nb = n_in >> 5;
    const uint8_t* wr = W + (size_t) row * nb * 34;
    float acc[kQ80F32MaxCols];
#pragma unroll
    for (int c = 0; c < kQ80F32MaxCols; ++c) acc[c] = 0.0f;
    for (int b = lane >> 3; b < nb; b += 4) {
        const uint8_t* blk = wr + (size_t) b * 34;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        const uint16_t u0 = *reinterpret_cast<const uint16_t*>(blk + 2 + 4 * k);
        const uint16_t u1 = *reinterpret_cast<const uint16_t*>(blk + 4 + 4 * k);
        const float q0 = (float) (int8_t) (u0 & 0xff), q1 = (float) (int8_t) (u0 >> 8);
        const float q2 = (float) (int8_t) (u1 & 0xff), q3 = (float) (int8_t) (u1 >> 8);
        const size_t xo = (size_t) b * 32 + 4 * k;
#pragma unroll
        for (int c = 0; c < kQ80F32MaxCols; ++c) {
            if (c < n) {
                const float4 xv = *reinterpret_cast<const float4*>(X + (size_t) c * n_in + xo);
                acc[c] += d * (q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < kQ80F32MaxCols; ++c) {
        if (c < n) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) y[(size_t) c * n_out + row] = v;
        }
    }
}

// One thread per conv channel, walking the chunk inside the launch (the decode path's conv_silu with a token loop).
// The thread owns its channel's whole 4-tap window, so a snapshot of the history after column j is three stores from
// registers it already has: that is how a speculative pass gets its rollback points without a copy per column.
__global__ void gdn_conv_chunk_kernel(float* __restrict__ history, const float* __restrict__ qkv,
                                      const float* __restrict__ weights, float* __restrict__ h, int channels, int T,
                                      DenseGdnSnap snap) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float v[4] = {history[c * 3], history[c * 3 + 1], history[c * 3 + 2], 0.0f};
    const float* w = weights + (size_t) c * 4;
    for (int t = 0; t < T; ++t) {
        v[3] = qkv[(size_t) t * channels + c];
        float sum = 0.0f;
#pragma unroll
        for (int tap = 0; tap < 4; ++tap) sum += v[tap] * w[tap];
        // __expf, not expf: the decode path's conv_silu is compiled with --use_fast_math, which turns its expf
        // into this intrinsic.  Matching it keeps a chunk's conv output as close as possible to the token loop's.
        h[(size_t) t * channels + c] = sum / (1.0f + __expf(-sum));
#pragma unroll
        for (int tap = 0; tap < 3; ++tap) v[tap] = v[tap + 1];
        if (t < snap.n) {
            float* s = snap.slot[t] + (size_t) c * 3;
            s[0] = v[0];
            s[1] = v[1];
            s[2] = v[2];
        }
    }
    history[c * 3] = v[0];
    history[c * 3 + 1] = v[1];
    history[c * 3 + 2] = v[2];
}

// grid(rows_per_token, T): one block per q or k head of one token, the row starting at `base` inside that token's
// `channels` values.  The same scaling as native_gdn_l2_norm (which is handed epsilon / 128 and multiplies by
// 1 / sqrt(128) afterwards).
__global__ void gdn_l2_norm_kernel(float* x, float eps, int channels, int base) {
    constexpr int W = 128;
    const int col = threadIdx.x;
    x += (size_t) blockIdx.y * channels + base + (size_t) blockIdx.x * W;
    const float value = col < W ? x[col] : 0.0f;
    float partial = value * value;
    __shared__ float sums[4];
    partial = warp_sum(partial);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x >> 5] = partial;
    __syncthreads();
    const float total = sums[0] + sums[1] + sums[2] + sums[3];
    const float scale = rsqrtf(total / (float) W + eps / (float) W);
    if (col < W) x[col] = scale * value * (1.0f / sqrtf((float) W));
}

__global__ void gdn_gates_kernel(const float* __restrict__ alpha, const float* __restrict__ dt,
                                 const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta,
                                 int heads, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int hh = (int) (i % heads);
    const float value = alpha[i] + dt[hh];
    const float softplus = value > 20.0f ? value : __logf(1.0f + __expf(value));
    gate[i] = softplus * ssm_a[hh];
    beta[i] = 1.0f / (1.0f + __expf(-beta[i]));
}

// The delta-rule recurrence over a chunk: one block per value head, its 128 state columns split over 4 row groups of
// 32 threads (the rows a warp owns stay in registers), the T tokens walked in order, and the output norm
// rms_norm(o) * gamma * SiLU(z) folded in - SiLU, which is what qwen35 does and the MoE path's sigmoid does not.
// The readout is scaled by 1/sqrt(128) exactly as native_gdn_step's `scale`, so the norm sees the same values.
__global__ void __launch_bounds__(128 * 4) gdn_rec_chunk_kernel(
        float* __restrict__ state, const float* __restrict__ h, const float* __restrict__ gate,
        const float* __restrict__ beta, const float* __restrict__ z, const float* __restrict__ gamma, float eps,
        float* __restrict__ y, int k_heads, int v_heads, int T, DenseGdnSnap snap) {
    constexpr int W = 128, RG = 4, RPG = W / RG;
    __shared__ float sq[W], sk[W], red[RG][W], wsum[16];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * W + col;
    const int qh = head % k_heads;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * v_heads + head) * W + col;
    const size_t rs = (size_t) v_heads * W;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    const float g_col = gamma[col];
    const float rts = 1.0f / sqrtf((float) W);      // native_gdn_step's readout scale, the same expression
    const size_t hstride = (size_t) (2 * k_heads + v_heads) * W;
    for (int t = 0; t < T; ++t) {
        const float* ht = h + (size_t) t * hstride;
        __syncthreads();
        if (tid < W) {
            sq[tid] = ht[qh * W + tid];
            sk[tid] = ht[k_heads * W + qh * W + tid];
        }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * v_heads + head]);   // the decode step's fast-math expf
        float kv = 0.0f;
        // The expressions are native_gdn_step's, written the same way, so the compiler contracts them the same way
        // (native_gdn.cu is compiled with --use_fast_math like this file): a chunk lands on the same bits as the
        // token loop wherever the reduction order allows.
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv += s[r] * sk[rg * RPG + r];
        red[rg][col] = kv;
        __syncthreads();
        const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        const float delta = (ht[2 * k_heads * W + head * W + col] - g * kv_col) * beta[(size_t) t * v_heads + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = g * s[r] + sk[rg * RPG + r] * delta;
            o += s[r] * sq[rg * RPG + r];
        }
        // The state lives in registers for the whole chunk, which is the point of this kernel: a 3 MiB state is read
        // and written once per chunk instead of once per token.  The rollback snapshots come out of the same
        // registers, so a speculative pass pays one extra store per column and nothing else.
        if (t < snap.n) {
            float* sb = snap.slot[t] + ((size_t) (rg * RPG) * v_heads + head) * W + col;
#pragma unroll
            for (int r = 0; r < RPG; ++r) sb[r * rs] = s[r];
        }
        __syncthreads();
        red[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sp = 0.0f;
        if (rg == 0) {
            oc = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rts;
            sp = oc * oc;
        }
        sp = warp_sum(sp);
        if ((tid & 31) == 0) wsum[tid >> 5] = sp;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float gz = z[(size_t) t * v_heads * W + head * W + col];
            y[(size_t) t * v_heads * W + head * W + col] =
                oc * rsqrtf(ss / (float) W + eps) * g_col * (gz / (1.0f + __expf(-gz)));
        }
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}

}  // namespace

void dense_rms_norm(const float* x, const float* w, float* out, int rows, int cols, float eps, void* stream) {
    // xolotl: a decode step has 1-8 rows of 5120, so one 256-thread block per row left most of the card idle and each
    // thread walked the row twice (8 us a call, ~150 calls a verify pass).  1024 threads holding <= 8 values each read
    // the row once.
    if (cols <= 8 * 1024) rms_norm_reg_kernel<8><<<rows, 1024, 0, (cudaStream_t) stream>>>(x, w, out, cols, eps);
    else rms_norm_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(x, w, out, cols, eps);
    check("dense_rms_norm");
}

void dense_gdn_out_norm(const float* o, const float* z, const float* w, float* y, int heads, int cols, float eps,
                        void* stream) {
    gdn_out_norm_kernel<<<heads, 128, 0, (cudaStream_t) stream>>>(o, z, w, y, cols, eps);
    check("dense_gdn_out_norm");
}

void dense_argmax_prob(const float* logits, int n, int* out_id, float* out_p, void* stream) {
    argmax_prob_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(logits, n, out_id, out_p);
    check("dense_argmax_prob");
}

void dense_swiglu(const float* gate, const float* up, float* out, int64_t n, void* stream) {
    swiglu_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(gate, up, out, n);
    check("dense_swiglu");
}

void dense_gemv_f32(const float* W, const float* x, float* y, int n_in, int n_out, void* stream) {
    const int warps = 4;
    gemv_f32_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, (cudaStream_t) stream>>>(W, x, y, n_in, n_out);
    check("dense_gemv_f32");
}

void dense_fill_i32(int32_t* dst, int n, int32_t value, void* stream) {
    fill_i32_kernel<<<(n + 127) / 128, 128, 0, (cudaStream_t) stream>>>(dst, n, value);
    check("dense_fill_i32");
}

uint64_t dense_kv_cell_bytes(int fmt, int head_dim) {
    if (fmt < kF16 || fmt > kQ4) throw std::runtime_error("dense_kv_cell_bytes: unknown KV format");
    return (uint64_t) cell_bytes(fmt, head_dim);
}

namespace {
void check_kv_formats(const char* who, int k_fmt, int v_fmt, int head_dim) {
    if (k_fmt < kF16 || k_fmt > kQ4 || v_fmt < kF16 || v_fmt > kQ4)
        throw std::runtime_error(std::string(who) + ": unknown KV format");
    if (head_dim <= 0 || head_dim % 32 != 0 || head_dim > kMaxHeadDim)
        throw std::runtime_error(std::string(who) + ": head_dim must be a multiple of 32 up to 256");
    if ((k_fmt == kQ4 || v_fmt == kQ4) && head_dim != 256)
        throw std::runtime_error(std::string(who) + ": the Q4 KV format rotates 256 values per head, so head_dim must be 256");
}
}  // namespace

void dense_kv_append_fmt(void* k_cache, void* v_cache, int k_fmt, int v_fmt, const float* k, const float* v, int pos,
                         int n_kv, int head_dim, int max_ctx, void* stream) {
    if (pos < 0 || pos >= max_ctx) throw std::runtime_error("dense_kv_append: position outside the cache");
    check_kv_formats("dense_kv_append", k_fmt, v_fmt, head_dim);
    const cudaStream_t st = (cudaStream_t) stream;
    uint8_t* kc = (uint8_t*) k_cache;
    uint8_t* vc = (uint8_t*) v_cache;
#define STRATA_KVAPP(K, V) kv_append_kernel<K, V><<<n_kv, head_dim, 0, st>>>(kc, vc, k, v, pos, head_dim, max_ctx)
    switch (k_fmt * 3 + v_fmt) {
        case 0: STRATA_KVAPP(kF16, kF16); break;
        case 1: STRATA_KVAPP(kF16, kQ8); break;
        case 2: STRATA_KVAPP(kF16, kQ4); break;
        case 3: STRATA_KVAPP(kQ8, kF16); break;
        case 4: STRATA_KVAPP(kQ8, kQ8); break;
        case 5: STRATA_KVAPP(kQ8, kQ4); break;
        case 6: STRATA_KVAPP(kQ4, kF16); break;
        case 7: STRATA_KVAPP(kQ4, kQ8); break;
        default: STRATA_KVAPP(kQ4, kQ4); break;
    }
#undef STRATA_KVAPP
    check("dense_kv_append");
}

void dense_kv_append(uint16_t* k_cache, uint16_t* v_cache, const float* k, const float* v, int pos, int n_kv,
                     int head_dim, int max_ctx, void* stream) {
    dense_kv_append_fmt(k_cache, v_cache, kF16, kF16, k, v, pos, n_kv, head_dim, max_ctx, stream);
}

uint64_t dense_attn_scratch_bytes(int n_head, int head_dim, int max_ctx) {
    const uint64_t splits = (uint64_t) splits_for(max_ctx);
    return (uint64_t) n_head * splits * ((uint64_t) head_dim + 2) * sizeof(float);
}

void dense_attn_decode_fmt(const float* q, const void* k_cache, const void* v_cache, int k_fmt, int v_fmt, float* out,
                           float* scratch, int n_head, int n_kv, int head_dim, int n_ctx, int max_ctx, float scale,
                           void* stream) {
    if (n_ctx < 1 || n_ctx > max_ctx) throw std::runtime_error("dense_attn_decode: n_ctx outside the cache");
    if (head_dim % 32 != 0 || head_dim > kMaxHeadDim || n_head % n_kv != 0)
        throw std::runtime_error("dense_attn_decode: head_dim must be a multiple of 32 up to 256 and n_head a multiple of n_kv");
    check_kv_formats("dense_attn_decode", k_fmt, v_fmt, head_dim);
    const int n_splits = splits_for(n_ctx);
    const int max_splits = splits_for(max_ctx);
    // the partials sit at a stride of n_splits of THIS call; the scratch was sized for max_splits
    float* part_acc = scratch;
    float* part_ml = scratch + (size_t) n_head * max_splits * head_dim;
    const cudaStream_t st = (cudaStream_t) stream;
    const uint8_t* K = (const uint8_t*) k_cache;
    const uint8_t* V = (const uint8_t*) v_cache;
    const dim3 grid(n_head, n_splits);
#define STRATA_ATT(KF, VF)                                                                                      \
    attn_partial_kernel<KF, VF><<<grid, kWarps * 32, 0, st>>>(q, K, V, part_acc, part_ml, n_head, n_kv,         \
                                                              head_dim, n_ctx, max_ctx, scale, n_splits)
    switch (k_fmt * 3 + v_fmt) {
        case 0: STRATA_ATT(kF16, kF16); break;
        case 1: STRATA_ATT(kF16, kQ8); break;
        case 2: STRATA_ATT(kF16, kQ4); break;
        case 3: STRATA_ATT(kQ8, kF16); break;
        case 4: STRATA_ATT(kQ8, kQ8); break;
        case 5: STRATA_ATT(kQ8, kQ4); break;
        case 6: STRATA_ATT(kQ4, kF16); break;
        case 7: STRATA_ATT(kQ4, kQ8); break;
        default: STRATA_ATT(kQ4, kQ4); break;
    }
#undef STRATA_ATT
    check("dense_attn_partial");
    if (v_fmt == kQ4) attn_merge_kernel<kQ4><<<n_head, head_dim, 0, st>>>(part_acc, part_ml, out, head_dim, n_splits);
    else attn_merge_kernel<kF16><<<n_head, head_dim, 0, st>>>(part_acc, part_ml, out, head_dim, n_splits);
    check("dense_attn_merge");
}

void dense_attn_decode_multi_fmt(const float* q, const void* k_cache, const void* v_cache, int k_fmt, int v_fmt,
                                 float* out, float* scratch, int n_head, int n_kv, int head_dim, int n_ctx0, int n,
                                 int max_ctx, float scale, void* stream) {
    if (n < 1 || n > 8) throw std::runtime_error("dense_attn_decode_multi: 1 to 8 columns");
    if (n_ctx0 < 1 || n_ctx0 + n - 1 > max_ctx) throw std::runtime_error("dense_attn_decode_multi: n_ctx outside the cache");
    if (head_dim % 32 != 0 || head_dim > kMaxHeadDim || n_head % n_kv != 0)
        throw std::runtime_error("dense_attn_decode_multi: head_dim must be a multiple of 32 up to 256 and n_head a multiple of n_kv");
    check_kv_formats("dense_attn_decode_multi", k_fmt, v_fmt, head_dim);
    const int max_splits = splits_for(max_ctx);
    const size_t col_stride = (size_t) n_head * max_splits * ((size_t) head_dim + 2);
    const cudaStream_t st = (cudaStream_t) stream;
    const uint8_t* K = (const uint8_t*) k_cache;
    const uint8_t* V = (const uint8_t*) v_cache;
    int chunk = kChunk;                                    // the merge's split length
#ifdef STRATA_DENSE_TC
    if (head_dim == 256 && dense_tc_attn_on()) {
#define STRATA_ATTTCD(KF, VF) chunk = launch_attn_decode_tc_mt<KF, VF>(q, K, V, scratch, col_stride, max_splits, n_head, n_kv, n_ctx0, n, max_ctx, scale, st)
        switch (k_fmt * 3 + v_fmt) {
            case 0: STRATA_ATTTCD(kF16, kF16); break;
            case 1: STRATA_ATTTCD(kF16, kQ8); break;
            case 2: STRATA_ATTTCD(kF16, kQ4); break;
            case 3: STRATA_ATTTCD(kQ8, kF16); break;
            case 4: STRATA_ATTTCD(kQ8, kQ8); break;
            case 5: STRATA_ATTTCD(kQ8, kQ4); break;
            case 6: STRATA_ATTTCD(kQ4, kF16); break;
            case 7: STRATA_ATTTCD(kQ4, kQ8); break;
            default: STRATA_ATTTCD(kQ4, kQ4); break;
        }
#undef STRATA_ATTTCD
        check("dense_attn_decode_tc");
    } else
#endif
    {
    const dim3 grid(n_head, splits_for(n_ctx0 + n - 1));
#define STRATA_ATTM(KF, VF)                                                                                       \
    do {                                                                                                            \
        if (n == 1) attn_partial_multi_kernel<KF, VF, 1><<<grid, kWarps * 32, 0, st>>>(q, K, V, scratch, col_stride, max_splits, n_head, n_kv, head_dim, n_ctx0, n, max_ctx, scale); \
        else if (n <= 2) attn_partial_multi_kernel<KF, VF, 2><<<grid, kWarps * 32, 0, st>>>(q, K, V, scratch, col_stride, max_splits, n_head, n_kv, head_dim, n_ctx0, n, max_ctx, scale); \
        else if (n <= 4) attn_partial_multi_kernel<KF, VF, 4><<<grid, kWarps * 32, 0, st>>>(q, K, V, scratch, col_stride, max_splits, n_head, n_kv, head_dim, n_ctx0, n, max_ctx, scale); \
        else attn_partial_multi_kernel<KF, VF, 8><<<grid, kWarps * 32, 0, st>>>(q, K, V, scratch, col_stride, max_splits, n_head, n_kv, head_dim, n_ctx0, n, max_ctx, scale); \
    } while (0)
    switch (k_fmt * 3 + v_fmt) {
        case 0: STRATA_ATTM(kF16, kF16); break;
        case 1: STRATA_ATTM(kF16, kQ8); break;
        case 2: STRATA_ATTM(kF16, kQ4); break;
        case 3: STRATA_ATTM(kQ8, kF16); break;
        case 4: STRATA_ATTM(kQ8, kQ8); break;
        case 5: STRATA_ATTM(kQ8, kQ4); break;
        case 6: STRATA_ATTM(kQ4, kF16); break;
        case 7: STRATA_ATTM(kQ4, kQ8); break;
        default: STRATA_ATTM(kQ4, kQ4); break;
    }
#undef STRATA_ATTM
    check("dense_attn_partial_multi");
    }
    const dim3 mgrid(n_head, n);
    if (v_fmt == kQ4) attn_merge_multi_kernel<kQ4><<<mgrid, head_dim, 0, st>>>(scratch, col_stride, max_splits, out, n_head, head_dim, n_ctx0, chunk);
    else attn_merge_multi_kernel<kF16><<<mgrid, head_dim, 0, st>>>(scratch, col_stride, max_splits, out, n_head, head_dim, n_ctx0, chunk);
    check("dense_attn_merge_multi");
}

void dense_attn_decode(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, float* out, float* scratch,
                       int n_head, int n_kv, int head_dim, int n_ctx, int max_ctx, float scale, void* stream) {
    dense_attn_decode_fmt(q, k_cache, v_cache, kF16, kF16, out, scratch, n_head, n_kv, head_dim, n_ctx, max_ctx, scale, stream);
}

// ============================================================================ the batched prompt path
void dense_split_q(const float* q_full, float* q, int rows, int head_dim, void* stream) {
    if (rows < 1) return;
    split_q_kernel<<<rows, 128, 0, (cudaStream_t) stream>>>(q_full, q, head_dim);
    check("dense_split_q");
}

void dense_gate_apply(const float* attn, const float* q_full, float* out, int rows, int n_head, int head_dim,
                      void* stream) {
    const int64_t n = (int64_t) rows * head_dim;
    if (n <= 0) return;
    (void) n_head;
    gate_apply_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(attn, q_full, out, head_dim, n);
    check("dense_gate_apply");
}

void dense_positions_i32(int32_t* dst, int rows, int heads, int32_t pos0, void* stream) {
    if (rows < 1) return;
    positions_kernel<<<(rows + 127) / 128, 128, 0, (cudaStream_t) stream>>>(dst, rows, heads, pos0);
    check("dense_positions_i32");
}

void dense_kv_append_rows_fmt(void* k_cache, void* v_cache, int k_fmt, int v_fmt, const float* k, const float* v,
                              int T, int pos0, int n_kv, int head_dim, int max_ctx, void* stream) {
    if (T < 1 || pos0 < 0 || pos0 + T > max_ctx)
        throw std::runtime_error("dense_kv_append_rows: positions outside the cache");
    check_kv_formats("dense_kv_append_rows", k_fmt, v_fmt, head_dim);
    const cudaStream_t st = (cudaStream_t) stream;
    uint8_t* kc = (uint8_t*) k_cache;
    uint8_t* vc = (uint8_t*) v_cache;
#define STRATA_KVROWS(K, V) \
    kv_append_rows_kernel<K, V><<<dim3(n_kv, T), head_dim, 0, st>>>(kc, vc, k, v, pos0, n_kv, head_dim, max_ctx)
    switch (k_fmt * 3 + v_fmt) {
        case 0: STRATA_KVROWS(kF16, kF16); break;
        case 1: STRATA_KVROWS(kF16, kQ8); break;
        case 2: STRATA_KVROWS(kF16, kQ4); break;
        case 3: STRATA_KVROWS(kQ8, kF16); break;
        case 4: STRATA_KVROWS(kQ8, kQ8); break;
        case 5: STRATA_KVROWS(kQ8, kQ4); break;
        case 6: STRATA_KVROWS(kQ4, kF16); break;
        case 7: STRATA_KVROWS(kQ4, kQ8); break;
        default: STRATA_KVROWS(kQ4, kQ4); break;
    }
#undef STRATA_KVROWS
    check("dense_kv_append_rows");
}

void dense_kv_append_rows(uint16_t* k_cache, uint16_t* v_cache, const float* k, const float* v, int T, int pos0,
                          int n_kv, int head_dim, int max_ctx, void* stream) {
    dense_kv_append_rows_fmt(k_cache, v_cache, kF16, kF16, k, v, T, pos0, n_kv, head_dim, max_ctx, stream);
}

void dense_attn_chunk_fmt(const float* q, const void* k_cache, const void* v_cache, int k_fmt, int v_fmt, float* out,
                          int T, int pos0, int n_head, int n_kv, int head_dim, int max_ctx, float scale, void* stream) {
    if (T < 1 || pos0 < 0 || pos0 + T > max_ctx)
        throw std::runtime_error("dense_attn_chunk: positions outside the cache");
#ifdef STRATA_DENSE_TC
    // xolotl (3 Dec 2026): the flash attention (default; STRATA_DENSE_TC_ATTN=0 = off) also runs the prompt through the flash decode kernel (the T tokens as
    // its columns, token t sees cells [0, pos0 + t]; one split, direct output): single pass with cp.async tiles where
    // attn_chunk_tc_kernel makes two passes over the prefix.  4090, Swift 27B geometry, T 512: prefix 100K 71 -> 29 ms,
    // 32K 15.3 -> 9.8 ms per layer.
    if (head_dim == 256 && n_head % n_kv == 0 && dense_tc_attn_on()) {
        check_kv_formats("dense_attn_chunk", k_fmt, v_fmt, head_dim);
        const cudaStream_t st = (cudaStream_t) stream;
        const uint8_t* K = (const uint8_t*) k_cache;
        const uint8_t* V = (const uint8_t*) v_cache;
        // FlashAttention-2 style kernel (attn_prompt_fa_kernel); STRATA_DENSE_FA_PROMPT=0 = the flash decode kernel with
        // the tokens as columns.  4090, 24 heads over 4 KV heads, k8v4, T 512: prefix 100K 29.1 -> 18.0 ms, 32K 10.0 ->
        // 6.2 ms per layer; T 2048 at 100K 118 -> 54 ms.
        static const bool fa = !(std::getenv("STRATA_DENSE_FA_PROMPT") && std::getenv("STRATA_DENSE_FA_PROMPT")[0] == '0');
#define STRATA_ATTFL(KF, VF) (fa ? launch_attn_prompt_fa<KF, VF>(q, K, V, out, T, n_head, n_kv, pos0, max_ctx, scale, st) \
                             : (void) launch_attn_decode_tc_mt<KF, VF>(q, K, V, nullptr, 0, 1, n_head, n_kv, pos0 + 1, T, max_ctx, scale, st, out))
        switch (k_fmt * 3 + v_fmt) {
            case 0: STRATA_ATTFL(kF16, kF16); break;
            case 1: STRATA_ATTFL(kF16, kQ8); break;
            case 2: STRATA_ATTFL(kF16, kQ4); break;
            case 3: STRATA_ATTFL(kQ8, kF16); break;
            case 4: STRATA_ATTFL(kQ8, kQ8); break;
            case 5: STRATA_ATTFL(kQ8, kQ4); break;
            case 6: STRATA_ATTFL(kQ4, kF16); break;
            case 7: STRATA_ATTFL(kQ4, kQ8); break;
            default: STRATA_ATTFL(kQ4, kQ4); break;
        }
#undef STRATA_ATTFL
        check("dense_attn_chunk_flash");
        return;
    }
    static const bool use_tc = !(std::getenv("STRATA_DENSE_ATTN_TC") && std::getenv("STRATA_DENSE_ATTN_TC")[0] == '0');
    if (use_tc && (n_head / n_kv == 6 || n_head / n_kv == 12) && n_head % n_kv == 0 && head_dim == 256) {
        const bool g12 = n_head / n_kv == 12;
        const cudaStream_t st = (cudaStream_t) stream;
        const uint8_t* K = (const uint8_t*) k_cache;
        const uint8_t* V = (const uint8_t*) v_cache;
#define STRATA_ATTTC(KF, VF) (g12 ? launch_attn_chunk_tc<KF, VF, 12>(q, K, V, out, T, n_head, n_kv, pos0, max_ctx, scale, st) \
                               : launch_attn_chunk_tc<KF, VF, 6>(q, K, V, out, T, n_head, n_kv, pos0, max_ctx, scale, st))
        switch (k_fmt * 3 + v_fmt) {
            case 0: STRATA_ATTTC(kF16, kF16); break;
            case 1: STRATA_ATTTC(kF16, kQ8); break;
            case 2: STRATA_ATTTC(kF16, kQ4); break;
            case 3: STRATA_ATTTC(kQ8, kF16); break;
            case 4: STRATA_ATTTC(kQ8, kQ8); break;
            case 5: STRATA_ATTTC(kQ8, kQ4); break;
            case 6: STRATA_ATTTC(kQ4, kF16); break;
            case 7: STRATA_ATTTC(kQ4, kQ8); break;
            default: STRATA_ATTTC(kQ4, kQ4); break;
        }
#undef STRATA_ATTTC
        check("dense_attn_chunk_tc");
        return;
    }
#endif  // STRATA_DENSE_TC
    if (n_head % n_kv != 0)
        throw std::runtime_error("dense_attn_chunk: n_head must be a multiple of n_kv");
    check_kv_formats("dense_attn_chunk", k_fmt, v_fmt, head_dim);
    const cudaStream_t st = (cudaStream_t) stream;
    const uint8_t* K = (const uint8_t*) k_cache;
    const uint8_t* V = (const uint8_t*) v_cache;
    const dim3 grid(n_head, T);
    if (n_head / n_kv == 6) {                  // Qwen3.8-27B: 24 query heads over 4 KV heads
        const dim3 g6(n_kv, T);
#define STRATA_ATTG(KF, VF)                                                                 \
        attn_chunk_g_kernel<KF, VF, 6><<<g6, kWarps * 32, 0, st>>>(q, K, V, out, n_head, n_kv, \
                                                                   head_dim, pos0, max_ctx, scale)
        switch (k_fmt * 3 + v_fmt) {
            case 0: STRATA_ATTG(kF16, kF16); break;
            case 1: STRATA_ATTG(kF16, kQ8); break;
            case 2: STRATA_ATTG(kF16, kQ4); break;
            case 3: STRATA_ATTG(kQ8, kF16); break;
            case 4: STRATA_ATTG(kQ8, kQ8); break;
            case 5: STRATA_ATTG(kQ8, kQ4); break;
            case 6: STRATA_ATTG(kQ4, kF16); break;
            case 7: STRATA_ATTG(kQ4, kQ8); break;
            default: STRATA_ATTG(kQ4, kQ4); break;
        }
#undef STRATA_ATTG
        check("dense_attn_chunk");
        return;
    }
#define STRATA_ATTCH(KF, VF)                                                            \
    attn_chunk_kernel<KF, VF><<<grid, kWarps * 32, 0, st>>>(q, K, V, out, n_head, n_kv,  \
                                                            head_dim, pos0, max_ctx, scale)
    switch (k_fmt * 3 + v_fmt) {
        case 0: STRATA_ATTCH(kF16, kF16); break;
        case 1: STRATA_ATTCH(kF16, kQ8); break;
        case 2: STRATA_ATTCH(kF16, kQ4); break;
        case 3: STRATA_ATTCH(kQ8, kF16); break;
        case 4: STRATA_ATTCH(kQ8, kQ8); break;
        case 5: STRATA_ATTCH(kQ8, kQ4); break;
        case 6: STRATA_ATTCH(kQ4, kF16); break;
        case 7: STRATA_ATTCH(kQ4, kQ8); break;
        default: STRATA_ATTCH(kQ4, kQ4); break;
    }
#undef STRATA_ATTCH
    check("dense_attn_chunk");
}

void dense_attn_chunk(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, float* out, int T, int pos0,
                      int n_head, int n_kv, int head_dim, int max_ctx, float scale, void* stream) {
    dense_attn_chunk_fmt(q, k_cache, v_cache, kF16, kF16, out, T, pos0, n_head, n_kv, head_dim, max_ctx, scale, stream);
}

void dense_gemv_f32_rows(const float* W, const float* X, float* y, int n_in, int n_out, int rows, void* stream) {
    if (rows < 1) return;
    const int warps = 4;
    const dim3 grid((n_out + warps - 1) / warps, rows);
    gemv_f32_rows_kernel<<<grid, warps * 32, 0, (cudaStream_t) stream>>>(W, X, y, n_in, n_out);
    check("dense_gemv_f32_rows");
}

void dense_gemv_q80_f32(const void* W, const float* X, float* y, int n_in, int n_out, int n, void* stream) {
    if (n < 1) return;
    if (n > kQ80F32MaxCols || (n_in & 31)) throw std::runtime_error("dense_gemv_q80_f32: 1..8 columns, n_in a multiple of 32");
    const int warps = 4;
    gemv_q80_f32_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, (cudaStream_t) stream>>>(
        (const uint8_t*) W, X, y, n_in, n_out, n);
    check("dense_gemv_q80_f32");
}

void dense_gdn_conv_chunk(float* history, const float* qkv, const float* conv_w, float* h, int channels, int T,
                          const DenseGdnSnap& snap, void* stream) {
    if (T < 1) return;
    if (snap.n > DenseGdnSnap::kMaxSlots || snap.n > T)
        throw std::runtime_error("dense_gdn_conv_chunk: snapshot slots outside the chunk");
    for (int j = 0; j < snap.n; ++j)
        if (!snap.slot[j]) throw std::runtime_error("dense_gdn_conv_chunk: a snapshot slot is null");
    gdn_conv_chunk_kernel<<<(unsigned) ((channels + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        history, qkv, conv_w, h, channels, T, snap);
    check("dense_gdn_conv_chunk");
}

void dense_gdn_l2_norm(float* h, int T, int channels, int base, int rows_per_token, int cols, float eps,
                       void* stream) {
    if (T < 1 || rows_per_token < 1) return;
    if (cols != 128) throw std::runtime_error("dense_gdn_l2_norm: only the 128-wide GDN state rows are supported");
    if (base < 0 || base + (int64_t) rows_per_token * cols > channels)
        throw std::runtime_error("dense_gdn_l2_norm: the head rows are outside the token's channels");
    const dim3 grid(rows_per_token, T);
    gdn_l2_norm_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(h, eps, channels, base);
    check("dense_gdn_l2_norm");
}

void dense_gdn_gates(const float* alpha, const float* dt, const float* ssm_a, float* gate, float* beta, int heads,
                     int rows, void* stream) {
    const int64_t n = (int64_t) rows * heads;
    if (n <= 0) return;
    gdn_gates_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(alpha, dt, ssm_a, gate, beta,
                                                                                      heads, n);
    check("dense_gdn_gates");
}

void dense_gdn_rec_chunk(float* state, const float* h, const float* gate, const float* beta, const float* z,
                         const float* gamma, float eps, float* y, int k_heads, int v_heads, int T,
                         const DenseGdnSnap& snap, void* stream) {
    if (T < 1 || k_heads < 1 || v_heads < 1 || v_heads % k_heads != 0)
        throw std::runtime_error("dense_gdn_rec_chunk: T >= 1 and v_heads a positive multiple of k_heads");
    if (snap.n > DenseGdnSnap::kMaxSlots || snap.n > T)
        throw std::runtime_error("dense_gdn_rec_chunk: snapshot slots outside the chunk");
    for (int j = 0; j < snap.n; ++j)
        if (!snap.slot[j]) throw std::runtime_error("dense_gdn_rec_chunk: a snapshot slot is null");
    const dim3 block(128, 4);
    gdn_rec_chunk_kernel<<<v_heads, block, 0, (cudaStream_t) stream>>>(state, h, gate, beta, z, gamma, eps, y,
                                                                       k_heads, v_heads, T, snap);
    check("dense_gdn_rec_chunk");
}

// ============================================================================ xolotl: mHC (SenseNova-Loop)
//
// The reference is modeling_sensenova_loop.py MHCRouter.  One column holds S residual streams of E floats, stream-major
// ([S][E], the reference's flatten(-2) order, which the router weight's columns follow).  Per column:
//   rsq     = rsqrt(mean(R^2) + 1e-6)                    (over all S*E values, no weight)
//   logits  = rsq * (W . R) + b                           W [rows][S*E], rows = 2S (+ S*S unless fixed_identity)
//   pre     = sigmoid(logits[0:S])          branch = pre_scale * sum_j pre[j] * R[j]
//   post    = 2 * sigmoid(logits[S:2S])
//   mix     = sinkhorn(logits[2S:], iters)  (log space: rows, then columns; identity when fixed)
// and the write is R'[i] = sum_j mix[i][j] R[j] + post[i] * y.  coef holds pre[S], post[S], mix[S*S] per column.
namespace {
constexpr int kMhcMaxS = 4, kMhcMaxRows = 2 * kMhcMaxS + kMhcMaxS * kMhcMaxS, kMhcThreads = 512;

__global__ void mhc_read_kernel(const float* __restrict__ R, const float* __restrict__ W, const float* __restrict__ b,
                                int S, int E, int rows, int iters, bool fixed_identity, float pre_scale,
                                float* __restrict__ branch, float* __restrict__ coef) {
    const int c = blockIdx.x, SE = S * E;
    const float* r = R + (size_t) c * SE;
    float acc[kMhcMaxRows + 1];
    #pragma unroll
    for (int k = 0; k <= kMhcMaxRows; ++k) acc[k] = 0.f;
    for (int i = threadIdx.x; i < SE; i += blockDim.x) {
        const float v = r[i];
        acc[kMhcMaxRows] += v * v;
        #pragma unroll
        for (int k = 0; k < kMhcMaxRows; ++k)
            if (k < rows) acc[k] += W[(size_t) k * SE + i] * v;
    }
    __shared__ float red[kMhcThreads / 32][kMhcMaxRows + 1];
    __shared__ float cf[2 * kMhcMaxS + kMhcMaxS * kMhcMaxS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    #pragma unroll
    for (int k = 0; k <= kMhcMaxRows; ++k) {
        float v = acc[k];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot[kMhcMaxRows + 1];
        for (int k = 0; k <= kMhcMaxRows; ++k) {
            tot[k] = 0.f;
            for (int w = 0; w < nw; ++w) tot[k] += red[w][k];
        }
        const float rsq = rsqrtf(tot[kMhcMaxRows] / (float) SE + 1e-6f);
        float lg[kMhcMaxRows];
        for (int k = 0; k < rows; ++k) lg[k] = tot[k] * rsq + b[k];
        for (int j = 0; j < S; ++j) {
            cf[j] = 1.f / (1.f + expf(-lg[j]));
            cf[S + j] = 2.f / (1.f + expf(-lg[S + j]));
        }
        float* mix = cf + 2 * S;
        if (fixed_identity) {
            for (int i = 0; i < S; ++i)
                for (int j = 0; j < S; ++j) mix[i * S + j] = i == j ? 1.f : 0.f;
        } else {
            float m[kMhcMaxS * kMhcMaxS];
            for (int k = 0; k < S * S; ++k) m[k] = lg[2 * S + k];
            for (int it = 0; it < iters; ++it) {
                for (int i = 0; i < S; ++i) {          // logsumexp over the last dim (each row)
                    float mx = -FLT_MAX, sum = 0.f;
                    for (int j = 0; j < S; ++j) mx = fmaxf(mx, m[i * S + j]);
                    for (int j = 0; j < S; ++j) sum += expf(m[i * S + j] - mx);
                    const float lse = mx + logf(sum);
                    for (int j = 0; j < S; ++j) m[i * S + j] -= lse;
                }
                for (int j = 0; j < S; ++j) {          // then over dim -2 (each column)
                    float mx = -FLT_MAX, sum = 0.f;
                    for (int i = 0; i < S; ++i) mx = fmaxf(mx, m[i * S + j]);
                    for (int i = 0; i < S; ++i) sum += expf(m[i * S + j] - mx);
                    const float lse = mx + logf(sum);
                    for (int i = 0; i < S; ++i) m[i * S + j] -= lse;
                }
            }
            for (int k = 0; k < S * S; ++k) mix[k] = expf(m[k]);
        }
        float* out = coef + (size_t) c * (2 * S + S * S);
        for (int k = 0; k < 2 * S + S * S; ++k) out[k] = cf[k];
    }
    __syncthreads();
    float* br = branch + (size_t) c * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float v = 0.f;
        for (int j = 0; j < S; ++j) v += cf[j] * r[(size_t) j * E + e];
        br[e] = v * pre_scale;
    }
}

__global__ void mhc_write_kernel(float* __restrict__ R, const float* __restrict__ coef, const float* __restrict__ y,
                                 int S, int E) {
    const int c = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    const float* cf = coef + (size_t) c * (2 * S + S * S);
    float* r = R + (size_t) c * S * E;
    float in[kMhcMaxS];
    for (int j = 0; j < S; ++j) in[j] = r[(size_t) j * E + e];
    const float yv = y[(size_t) c * E + e];
    for (int i = 0; i < S; ++i) {
        float v = cf[S + i] * yv;
        for (int j = 0; j < S; ++j) v += cf[2 * S + i * S + j] * in[j];
        r[(size_t) i * E + e] = v;
    }
}

__global__ void mhc_enter_kernel(const float* __restrict__ x, float* __restrict__ R, int S, int E) {
    const int c = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    const float v = x[(size_t) c * E + e];
    for (int j = 0; j < S; ++j) R[((size_t) c * S + j) * E + e] = v;
}

__global__ void mhc_leave_kernel(const float* __restrict__ R, float* __restrict__ x, int S, int E) {
    const int c = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    float v = 0.f;
    for (int j = 0; j < S; ++j) v += R[((size_t) c * S + j) * E + e];
    x[(size_t) c * E + e] = v / (float) S;
}
}  // namespace

void dense_mhc_read(const float* R, const float* W, const float* b, int S, int E, int iters, bool fixed_identity,
                    float pre_scale, float* branch, float* coef, int n, void* stream) {
    if (S < 1 || S > kMhcMaxS) throw std::runtime_error("dense_mhc_read: streams must be 1..4");
    const int rows = 2 * S + (fixed_identity ? 0 : S * S);
    mhc_read_kernel<<<n, kMhcThreads, 0, (cudaStream_t) stream>>>(R, W, b, S, E, rows, iters, fixed_identity,
                                                                   pre_scale, branch, coef);
    check("dense_mhc_read");
}
void dense_mhc_write(float* R, const float* coef, const float* y, int S, int E, int n, void* stream) {
    mhc_write_kernel<<<dim3((E + 255) / 256, n), 256, 0, (cudaStream_t) stream>>>(R, coef, y, S, E);
    check("dense_mhc_write");
}
void dense_mhc_enter(const float* x, float* R, int S, int E, int n, void* stream) {
    mhc_enter_kernel<<<dim3((E + 255) / 256, n), 256, 0, (cudaStream_t) stream>>>(x, R, S, E);
    check("dense_mhc_enter");
}
void dense_mhc_leave(const float* R, float* x, int S, int E, int n, void* stream) {
    mhc_leave_kernel<<<dim3((E + 255) / 256, n), 256, 0, (cudaStream_t) stream>>>(R, x, S, E);
    check("dense_mhc_leave");
}

// ---- xolotl: blockwise Walsh-Hadamard of matmul inputs (prism.hadamard-folded weights, Ternary Bonsai)
namespace {
// One CUDA block per (row, Hadamard block); B/2 threads, each owning one butterfly pair per stage.
template <int B>
__global__ void hadamard_rows_kernel(const float* __restrict__ x, float* __restrict__ y, const float* __restrict__ signs,
                                     int width, int perm_hd, int perm_nk, int perm_rep) {
    __shared__ float buf[B];
    const int nb = width / B;
    const int row = blockIdx.x / nb, blk = blockIdx.x % nb;
    const float* xr = x + (size_t) row * width;
    for (int i = threadIdx.x; i < B; i += blockDim.x) {
        const int j = blk * B + i;                       // grouped (output) feature index
        int src = j;
        if (perm_rep > 1) {                              // j = d + hd*(r + rep*k)  <-  src = d + hd*(k + nk*r)
            const int d = j % perm_hd, g = j / perm_hd;
            const int r = g % perm_rep, k = g / perm_rep;
            src = d + perm_hd * (k + perm_nk * r);
        }
        float v = xr[src];
        if (signs) v *= signs[j];
        buf[i] = v;
    }
    __syncthreads();
    const int t = threadIdx.x;                           // B/2 threads
    for (int len = 1; len < B; len <<= 1) {
        const int lo = (t / len) * (2 * len) + (t % len), hi = lo + len;
        const float a = buf[lo], b = buf[hi];
        buf[lo] = a + b;
        buf[hi] = a - b;
        __syncthreads();
    }
    const float sc = rsqrtf((float) B);
    float* yr = y + (size_t) row * width + (size_t) blk * B;
    for (int i = threadIdx.x; i < B; i += blockDim.x) yr[i] = buf[i] * sc;
}
}  // namespace

void dense_hadamard_rows(const float* x, float* y, const float* signs, int width, int rows, int block,
                         int perm_hd, int perm_nk, int perm_rep, void* stream) {
    if (rows <= 0) return;
    const unsigned grid = (unsigned) rows * (unsigned) (width / block);
    cudaStream_t s = (cudaStream_t) stream;
    switch (block) {
    case 32: hadamard_rows_kernel<32><<<grid, 16, 0, s>>>(x, y, signs, width, perm_hd, perm_nk, perm_rep); break;
    case 64: hadamard_rows_kernel<64><<<grid, 32, 0, s>>>(x, y, signs, width, perm_hd, perm_nk, perm_rep); break;
    case 128: hadamard_rows_kernel<128><<<grid, 64, 0, s>>>(x, y, signs, width, perm_hd, perm_nk, perm_rep); break;
    case 256: hadamard_rows_kernel<256><<<grid, 128, 0, s>>>(x, y, signs, width, perm_hd, perm_nk, perm_rep); break;
    case 512: hadamard_rows_kernel<512><<<grid, 256, 0, s>>>(x, y, signs, width, perm_hd, perm_nk, perm_rep); break;
    case 1024: hadamard_rows_kernel<1024><<<grid, 512, 0, s>>>(x, y, signs, width, perm_hd, perm_nk, perm_rep); break;
    default: throw std::runtime_error("dense_hadamard_rows: unsupported block size " + std::to_string(block));
    }
    check("dense_hadamard_rows");
}

// ---- xolotl: low-rank adapters (LoRA) on a projection's output
namespace {
__global__ void lora_apply_kernel(const float* __restrict__ x, const float* __restrict__ A, const float* __restrict__ B,
                                  float* __restrict__ y, int n_in, int n_out, int rank, float scale) {
    __shared__ float part[16][8];
    __shared__ float dots[16];
    const int col = blockIdx.x;
    const float* xc = x + (size_t) col * n_in;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int k = 0; k < rank; ++k) {
        const float* a = A + (size_t) k * n_in;
        float acc = 0.f;
        for (int i = threadIdx.x; i < n_in; i += blockDim.x) acc += a[i] * xc[i];
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) part[k][warp] = acc;
    }
    __syncthreads();
    if (threadIdx.x < rank) {
        float d = 0.f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) d += part[threadIdx.x][w];
        dots[threadIdx.x] = d * scale;
    }
    __syncthreads();
    float* yc = y + (size_t) col * n_out;
    for (int o = threadIdx.x; o < n_out; o += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < rank; ++k) acc += B[(size_t) o * rank + k] * dots[k];
        yc[o] += acc;
    }
}
}  // namespace

void dense_lora_apply(const float* x, const float* A, const float* B, float* y, int n_in, int n_out, int rank, int cols,
                      float scale, void* stream) {
    if (cols <= 0) return;
    if (rank < 1 || rank > 16) throw std::runtime_error("dense_lora_apply: rank " + std::to_string(rank) + " (1..16)");
    lora_apply_kernel<<<(unsigned) cols, 256, 0, (cudaStream_t) stream>>>(x, A, B, y, n_in, n_out, rank, scale);
    check("dense_lora_apply");
}

}  // namespace strata::kernels
