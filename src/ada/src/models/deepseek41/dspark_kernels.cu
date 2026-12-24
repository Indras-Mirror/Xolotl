// src/models/deepseek41/dspark_kernels.cu - device kernels of the DSpark drafter (see dspark_kernels.hpp).
#include "models/deepseek41/dspark_kernels.hpp"

#include "xolotl/kernels/mxfp4_scale.hpp"
#include "xolotl/kernels/q8_1_fm.cuh"
#include "../../kernels/cuda/philox.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace xolotl::models::deepseek41 {
namespace {

constexpr int kRowsPerBlock = 8;        // one warp per output row
constexpr int kRowGroups = 4;           // rows per warp in k_down (32 output rows per block)
constexpr int kGateUpRowGroups = 8;     // rows per warp in k_gate_up (32 output rows = one q8_1 block per block)
constexpr int kLatentW = 512;
constexpr int kRopeW = 64;
constexpr int kMarkovRank = 256;

// q8_1 activations as the native quantizer writes them: per 32 values an fp16 scale (and sum), then 32 int8.
struct Q81 {
    __half2 ds;
    int8_t qs[32];
};

// One q8_1 block in shared memory with its bytes in the order an MXFP4 block's nibbles come (x[0], x[16], x[1],
// x[17], ...) and its scale; 48 bytes, so the lanes' 16-byte reads (one block each) do not share a bank.
struct XBlock {
    int4 lo, hi;
    float d;
    float pad[3];
};

// Stages `nb` q8_1 blocks into `xs` in nibble order.
__device__ __forceinline__ void stage_q8(const Q81* __restrict__ x, int nb, XBlock* xs) {
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        const int* q = reinterpret_cast<const int*>(x[b].qs);
        int w[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int a = q[i], c = q[i + 4];   // x[4i..4i+3], x[4i+16..4i+19]
            w[2 * i] = (int) __byte_perm(a, c, 0x5140);
            w[2 * i + 1] = (int) __byte_perm(a, c, 0x7362);
        }
        xs[b].lo = make_int4(w[0], w[1], w[2], w[3]);
        xs[b].hi = make_int4(w[4], w[5], w[6], w[7]);
        xs[b].d = __low2float(x[b].ds);
    }
}

// The E2M1 values doubled as int8 (the block scale supplies the other factor of two), by magnitude code.
constexpr uint32_t kPos0 = 0x03020100u, kPos1 = 0x0c080604u;   //  0  1  2  3 |  4  6  8  12
constexpr uint32_t kNeg0 = 0xfdfeff00u, kNeg1 = 0xf4f8fafcu;   //  0 -1 -2 -3 | -4 -6 -8 -12

// The four nibbles in the low 16 bits of `q` as int8 values, in nibble order (the sign select is ggml's
// get_int_from_table_16; MIT, Copyright (c) 2023-2026 The ggml authors).
__device__ __forceinline__ int e2m1x4(uint32_t q) {
    const uint32_t pos = __byte_perm(kPos0, kPos1, q), neg = __byte_perm(kNeg0, kNeg1, q);
    return (int) __byte_perm(pos, neg, 0x3210 | ((q & 0x8888u) >> 1));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// The words of one MXFP4 row in global memory (4-byte aligned, `nb` blocks of 17 bytes) a lane needs: blocks lane,
// lane + 32, ... A block starts at byte 17 * b, so its misalignment is b & 3. The caller pads the matrix by 16 bytes:
// the last block reads up to three bytes past its end.
template <int ITERS>
__device__ __forceinline__ void row_load(const unsigned char* row, int nb, int lane, uint32_t (&w)[ITERS][5]) {
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int b = lane + 32 * it;
        if (b < nb) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(row + ((size_t) b * kMxfp4BlockBytes & ~(size_t) 3));
#pragma unroll
            for (int k = 0; k < 5; ++k) w[it][k] = __ldg(p + k);
        }
    }
}

// Dot of a row row_load fetched with staged q8_1 activations; every lane gets the sum. A funnel shift lines each
// block's 16 nibble bytes up; their int8 values meet the activations in dp4a, the block's sum takes both scales.
template <int ITERS>
__device__ __forceinline__ float row_dot(const uint32_t (&w)[ITERS][5], const XBlock* xs, int nb, int lane) {
    float acc = 0.f;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int b = lane + 32 * it;
        if (b >= nb) continue;
        const int sh = (b & 3) * 8;
        const float scale = mxfp4_scale((uint8_t) ((w[it][0] >> sh) & 0xff));
        const int4 lo = xs[b].lo, hi = xs[b].hi;
        const int xw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t n = __funnelshift_rc(w[it][k], w[it][k + 1], sh + 8);   // nibble bytes 4k..4k+3
            s = __dp4a(e2m1x4(n), xw[2 * k], s);
            s = __dp4a(e2m1x4(n >> 16), xw[2 * k + 1], s);
        }
        acc += scale * (xs[b].d * (float) s);
    }
    return warp_sum(acc);
}

// Grid (n_ff / 32, pairs): the block's 8 warps are 4 rows x (gate, up), kGateUpRowGroups (8) times over the activation
// row it staged once; the next group's weights load while this one's dots run, and warp 0 quantizes the 32 outputs
// directly into one q8_1 block.
template <int ITERS>
__global__ void __launch_bounds__(256) k_gate_up(const unsigned char* __restrict__ gw,
                                                 const unsigned char* __restrict__ uw, int n_in, int n_ff,
                                                 const Q81* __restrict__ x, const int32_t* __restrict__ ids, int k,
                                                 float clamp, const int32_t* __restrict__ live, int live_stride,
                                                 kernels::Q81Fm* __restrict__ h_q8) {
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ float res[kGateUpRowGroups][8];
    const int nb = n_in / kMxfp4BlockElems;
    const size_t row_bytes = (size_t) nb * kMxfp4BlockBytes;
    XBlock* xs = reinterpret_cast<XBlock*>(smem);
    const int pair = blockIdx.y, t = pair / k, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (live) {
        const int lim = live_stride > 0 ? live[t / live_stride] : *live;
        const int loc = live_stride > 0 ? (t % live_stride) : t;
        if (loc >= lim) return;   // a row nothing reads
    }
    const int e = ids[pair];
    const int r0 = blockIdx.x * kGateUpRowGroups * (kRowsPerBlock / 2);
    const unsigned char* w0 = ((warp & 1) ? uw : gw) + ((size_t) e * n_ff + r0 + (warp >> 1)) * row_bytes;
    const size_t step = (size_t) (kRowsPerBlock / 2) * row_bytes;   // the warp's row of the next group
    uint32_t w[2][ITERS][5];
    row_load<ITERS>(w0, nb, lane, w[0]);
    stage_q8(x + (size_t) t * nb, nb, xs);
    __syncthreads();
#pragma unroll
    for (int q = 0; q < kGateUpRowGroups; ++q) {
        if (q + 1 < kGateUpRowGroups) row_load<ITERS>(w0 + (q + 1) * step, nb, lane, w[(q + 1) & 1]);
        const float v = row_dot<ITERS>(w[q & 1], xs, nb, lane);
        if (lane == 0) res[q][warp] = v;
    }
    __syncthreads();
    if (threadIdx.x < kGateUpRowGroups * (kRowsPerBlock / 2)) {
        const int q = threadIdx.x / (kRowsPerBlock / 2), i = threadIdx.x % (kRowsPerBlock / 2);
        const float g = fminf(res[q][2 * i], clamp);
        const float u = fminf(fmaxf(res[q][2 * i + 1], -clamp), clamp);
        const float hi = g / (1.f + __expf(-g)) * u;
        kernels::q8_1_store_fm(hi, h_q8, (size_t) pair * (size_t) (n_ff / 32) + (size_t) blockIdx.x, threadIdx.x);
    }
}

// Grid (n_out / (8 * kRowGroups), pairs): one warp per output row, kRowGroups rows per warp.
template <int ITERS>
__global__ void __launch_bounds__(256) k_down(const unsigned char* __restrict__ dw, int n_ff, int n_out,
                                              const Q81* __restrict__ h, const int32_t* __restrict__ ids, int k,
                                              const int32_t* __restrict__ live, int live_stride, float* __restrict__ d) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int nb = n_ff / kMxfp4BlockElems;
    const size_t row_bytes = (size_t) nb * kMxfp4BlockBytes;
    XBlock* xs = reinterpret_cast<XBlock*>(smem);
    const int pair = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * kRowGroups * kRowsPerBlock + warp;
    if (live) {
        const int t = pair / k;
        const int lim = live_stride > 0 ? live[t / live_stride] : *live;
        const int loc = live_stride > 0 ? (t % live_stride) : t;
        if (loc >= lim) {   // a row nothing reads: zeros, so the sums after it stay finite
            if (lane == 0)
                for (int q = 0; q < kRowGroups; ++q) d[(size_t) pair * n_out + r0 + q * kRowsPerBlock] = 0.f;
            return;
        }
    }
    const int e = ids[pair];
    const unsigned char* w0 = dw + ((size_t) e * n_out + r0) * row_bytes;
    const size_t step = (size_t) kRowsPerBlock * row_bytes;   // the warp's row of the next group
    uint32_t w[2][ITERS][5];
    row_load<ITERS>(w0, nb, lane, w[0]);
    stage_q8(h + (size_t) pair * nb, nb, xs);
    __syncthreads();
#pragma unroll
    for (int q = 0; q < kRowGroups; ++q) {
        if (q + 1 < kRowGroups) row_load<ITERS>(w0 + (q + 1) * step, nb, lane, w[(q + 1) & 1]);
        const float v = row_dot<ITERS>(w[q & 1], xs, nb, lane);
        if (lane == 0) d[(size_t) pair * n_out + r0 + q * kRowsPerBlock] = v;
    }
}

__global__ void k_combine(const float* __restrict__ d, const float* __restrict__ w, const float* __restrict__ shared,
                          int k, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    float s = 0.f;
    for (int j = 0; j < k; ++j) s += w[t * k + j] * d[((size_t) t * k + j) * n + i];
    out[(size_t) t * n + i] = s + shared[(size_t) t * n + i];
}

__device__ float block_sum(float v, float* scratch) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += scratch[i];
    return t;
}

__global__ void k_kv_rope(const float* __restrict__ raw, const float* __restrict__ norm_w,
                          const int32_t* __restrict__ pos, float eps, const float* __restrict__ freq,
                          float* __restrict__ kv_out, __half* __restrict__ ring, int ring_slots) {
    __shared__ float sh[kLatentW];
    __shared__ float red[32];
    const int t = blockIdx.x, c = threadIdx.x;
    const float v = raw[(size_t) t * kLatentW + c];
    const float ss = block_sum(v * v, red);
    const float y = v * (1.0f / sqrtf(ss / kLatentW + eps)) * norm_w[c];
    sh[c] = y;
    __syncthreads();
    float o = y;
    if (c >= kLatentW - kRopeW) {
        const int p = (c - (kLatentW - kRopeW)) >> 1;
        const float x0 = sh[kLatentW - kRopeW + 2 * p], x1 = sh[kLatentW - kRopeW + 2 * p + 1];
        float s, co;
        sincosf((float) pos[t] * freq[p], &s, &co);
        o = (c & 1) ? x0 * s + x1 * co : x0 * co - x1 * s;
    }
    if (kv_out) kv_out[(size_t) t * kLatentW + c] = o;
    if (ring) ring[(size_t) (pos[t] % ring_slots) * kLatentW + c] = __float2half(o);
}

__global__ void k_hc_mean(const float* __restrict__ x, int n, float* __restrict__ out, int out_stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t r = blockIdx.y;
    if (i >= n) return;
    const float* row = x + r * 4 * n;
    out[r * out_stride + i] = (row[i] + row[n + i] + row[2 * n + i] + row[3 * n + i]) * 0.25f;
}

__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

__global__ void k_markov_gather(const uint16_t* __restrict__ w1, const int32_t* __restrict__ tok,
                                float* __restrict__ out) {
    out[threadIdx.x] = bf16f(w1[(size_t) tok[0] * kMarkovRank + threadIdx.x]);
}

__global__ void k_markov_gather_batch(const uint16_t* __restrict__ w1, const int32_t* __restrict__ dtok_batch,
                                      int tok_stride, int step_i, float* __restrict__ out) {
    const int s = blockIdx.x;
    const int32_t tok = dtok_batch[(size_t) s * tok_stride + step_i];
    out[(size_t) s * kMarkovRank + threadIdx.x] = bf16f(w1[(size_t) tok * kMarkovRank + threadIdx.x]);
}

// One warp per vocab row; a lane takes 8 consecutive ranks (one 16-byte load).
__global__ void k_markov_bias(const uint16_t* __restrict__ w2, const float* __restrict__ w1p,
                              const float* __restrict__ logits, int n_vocab, float* __restrict__ col) {
    __shared__ float p[kMarkovRank];
    for (int i = threadIdx.x; i < kMarkovRank; i += blockDim.x) p[i] = w1p[i];
    __syncthreads();
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= n_vocab) return;
    const uint4 q = *reinterpret_cast<const uint4*>(w2 + (size_t) warp * kMarkovRank + lane * 8);
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s += __uint_as_float(words[j] << 16) * p[lane * 8 + 2 * j];
        s += __uint_as_float(words[j] & 0xffff0000u) * p[lane * 8 + 2 * j + 1];
    }
    s = warp_sum(s);
    if (lane == 0) col[warp] = logits[warp] + s;
}

// One warp per vocab row; shares a single load of `w2[warp]` across `n_slots <= kDsparkMaxBatchSlots` slots.
__global__ void k_markov_bias_batch(const uint16_t* __restrict__ w2, const float* __restrict__ w1p_batch,
                                    const float* __restrict__ logits, int n_vocab, int n_slots, int slot_logit_rows,
                                    int step_i, float* __restrict__ col_batch) {
    __shared__ float p[kDsparkMaxBatchSlots][kMarkovRank];
    const int total = n_slots * kMarkovRank;
    for (int i = threadIdx.x; i < total; i += blockDim.x) p[i / kMarkovRank][i % kMarkovRank] = w1p_batch[i];
    __syncthreads();
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= n_vocab) return;
    const uint4 q = *reinterpret_cast<const uint4*>(w2 + (size_t) warp * kMarkovRank + lane * 8);
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float wv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wv[2 * j] = __uint_as_float(words[j] << 16);
        wv[2 * j + 1] = __uint_as_float(words[j] & 0xffff0000u);
    }
    const float* log_p = logits + ((size_t) step_i * n_vocab + warp);
    const size_t log_stride = (size_t) slot_logit_rows * n_vocab;
    float* col_p = col_batch + warp;
#pragma unroll 1
    for (int s = 0; s < n_slots; ++s) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc += wv[2 * j] * p[s][lane * 8 + 2 * j];
            acc += wv[2 * j + 1] * p[s][lane * 8 + 2 * j + 1];
        }
        acc = warp_sum(acc);
        if (lane == 0) *col_p = *log_p + acc;
        log_p += log_stride;
        col_p += (size_t) n_vocab;
    }
}

__global__ void k_conf(const float* __restrict__ w, const float* __restrict__ h, const float* __restrict__ w1p,
                       int n_hidden, float* __restrict__ out) {
    __shared__ float red[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < n_hidden; i += blockDim.x) s += w[i] * h[i];
    for (int i = threadIdx.x; i < kMarkovRank; i += blockDim.x) s += w[n_hidden + i] * w1p[i];
    s = block_sum(s, red);
    if (threadIdx.x == 0) *out = 1.f / (1.f + expf(-s));
}

__global__ void k_conf_batch(const float* __restrict__ w, const float* __restrict__ hcout, int h_rows_per_slot,
                             int step_i, const float* __restrict__ w1p_batch, int n_hidden, int conf_stride,
                             float* __restrict__ dconf_batch) {
    __shared__ float red[32];
    const int s = blockIdx.x;
    const float* h = hcout + ((size_t) s * h_rows_per_slot + step_i) * n_hidden;
    const float* w1p = w1p_batch + (size_t) s * kMarkovRank;
    float sum = 0.f;
    for (int i = threadIdx.x; i < n_hidden; i += blockDim.x) sum += w[i] * h[i];
    for (int i = threadIdx.x; i < kMarkovRank; i += blockDim.x) sum += w[n_hidden + i] * w1p[i];
    sum = block_sum(sum, red);
    if (threadIdx.x == 0) dconf_batch[(size_t) s * conf_stride + step_i] = 1.f / (1.f + expf(-sum));
}

constexpr int kBatchArgmaxBlocks = 128;

struct BatchArgmaxWs {
    float val[kBatchArgmaxBlocks];
    int32_t idx[kBatchArgmaxBlocks];
    unsigned done;
};

__device__ __forceinline__ bool argmax_better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

__global__ void k_argmax_batch(const float* __restrict__ col_batch, int n_vocab, int32_t* __restrict__ dtok_batch,
                               int tok_stride, int dst_offset, BatchArgmaxWs* __restrict__ ws_all) {
    __shared__ float sv[32];
    __shared__ int32_t si[32];
    __shared__ bool last;
    const int s = blockIdx.y;
    const float* x = col_batch + (size_t) s * n_vocab;
    BatchArgmaxWs* ws = ws_all + s;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_vocab; i += gridDim.x * blockDim.x) {
        const float v = x[i];
        if (argmax_better(v, i, bv, bi)) bv = v, bi = i;
    }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = bv, si[threadIdx.x >> 5] = bi;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = (int) (blockDim.x >> 5);
        bv = (int) threadIdx.x < nw ? sv[threadIdx.x] : -INFINITY;
        bi = (int) threadIdx.x < nw ? si[threadIdx.x] : 0x7fffffff;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        if (threadIdx.x == 0) {
            ws->val[blockIdx.x] = bv;
            ws->idx[blockIdx.x] = bi;
            __threadfence();
            last = atomicInc(&ws->done, gridDim.x - 1) == gridDim.x - 1;
        }
    }
    __syncthreads();
    if (!last || threadIdx.x >= 32) return;
    __threadfence();
    bv = -INFINITY;
    bi = 0x7fffffff;
    for (int b = threadIdx.x; b < (int) gridDim.x; b += 32) {
        const float v = *(volatile float*) &ws->val[b];
        const int i = *(volatile int32_t*) &ws->idx[b];
        if (argmax_better(v, i, bv, bi)) bv = v, bi = i;
    }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if (threadIdx.x == 0) dtok_batch[(size_t) s * tok_stride + dst_offset] = bi;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__global__ void k_squeezed_plan(const unsigned char* experts, size_t stride, const int32_t* __restrict__ ids, int pairs, int k,
                                const int32_t* __restrict__ live, unsigned long long* __restrict__ grp_ptr, int32_t* __restrict__ grp_start,
                                int32_t* __restrict__ ent_dst, int32_t* __restrict__ ent_tok, int32_t* __restrict__ n_groups) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p == 0) *n_groups = live ? min(max(*live, 0) * k, pairs) : pairs;
    if (p > pairs) return;
    grp_start[p] = p;
    if (p == pairs) return;
    grp_ptr[p] = (unsigned long long) (experts + (size_t) ids[p] * stride);
    ent_dst[p] = p;
    ent_tok[p] = p / k;
}

}  // namespace

void dspark_squeezed_plan(const void* experts, size_t stride, const int32_t* ids, int n_tokens, int k, const int32_t* live_rows,
                          unsigned long long* grp_ptr, int32_t* grp_start, int32_t* ent_dst, int32_t* ent_tok, int32_t* n_groups, void* stream) {
    const int pairs = n_tokens * k;
    k_squeezed_plan<<<(unsigned) (pairs / 64 + 1), 64, 0, (cudaStream_t) stream>>>((const unsigned char*) experts, stride, ids, pairs, k, live_rows,
                                                                                 grp_ptr, grp_start, ent_dst, ent_tok, n_groups);
    check("dspark_squeezed_plan");
}

void dspark_moe_gate_up(const void* gate_w, const void* up_w, int n_in, int n_ff, const void* x_q8_1, const int32_t* ids,
                        int n_tokens, int k, float clamp, const int32_t* live_rows, void* h_q8_1, void* stream,
                        int live_stride) {
    const size_t smem = (size_t) (n_in / kMxfp4BlockElems) * sizeof(XBlock);
    if (n_in % kMxfp4BlockElems || n_in > 6144 || n_ff % (kGateUpRowGroups * (kRowsPerBlock / 2)))
        throw std::invalid_argument("dspark_moe_gate_up: shape");
    const dim3 grid(n_ff / (kGateUpRowGroups * (kRowsPerBlock / 2)), n_tokens * k);
    const int iters = (n_in / kMxfp4BlockElems + 31) / 32;
    auto kern = iters <= 3 ? k_gate_up<3> : iters <= 5 ? k_gate_up<5> : k_gate_up<6>;
    kern<<<grid, 256, smem, (cudaStream_t) stream>>>((const unsigned char*) gate_w, (const unsigned char*) up_w, n_in,
                                                    n_ff, (const Q81*) x_q8_1, ids, k, clamp, live_rows, live_stride,
                                                    static_cast<kernels::Q81Fm*>(h_q8_1));
    check("dspark_moe_gate_up");
}

void dspark_moe_down(const void* down_w, int n_ff, int n_out, const void* h_q8_1, const int32_t* ids, int n_tokens, int k,
                     const int32_t* live_rows, float* d, void* stream, int live_stride) {
    const size_t smem = (size_t) (n_ff / kMxfp4BlockElems) * sizeof(XBlock);
    if (n_ff % kMxfp4BlockElems || n_ff > 6144 || n_out % (kRowGroups * kRowsPerBlock)) throw std::invalid_argument("dspark_moe_down: shape");
    const dim3 grid(n_out / (kRowGroups * kRowsPerBlock), n_tokens * k);
    const int iters = (n_ff / kMxfp4BlockElems + 31) / 32;
    auto kern = iters <= 3 ? k_down<3> : iters <= 5 ? k_down<5> : k_down<6>;
    kern<<<grid, 256, smem, (cudaStream_t) stream>>>((const unsigned char*) down_w, n_ff, n_out, (const Q81*) h_q8_1, ids, k,
                                                    live_rows, live_stride, d);
    check("dspark_moe_down");
}

void dspark_moe_combine(const float* d, const float* w, const float* shared, int n_tokens, int k, int n, float* out,
                        void* stream) {
    const dim3 grid((n + 255) / 256, n_tokens);
    k_combine<<<grid, 256, 0, (cudaStream_t) stream>>>(d, w, shared, k, n, out);
    check("dspark_moe_combine");
}

void dspark_kv_rope(const float* raw, const float* norm_w, const int32_t* pos, int n_tokens, float eps,
                    const float* rope_freq, float* kv_out, uint16_t* ring, int ring_slots, void* stream) {
    k_kv_rope<<<n_tokens, kLatentW, 0, (cudaStream_t) stream>>>(raw, norm_w, pos, eps, rope_freq, kv_out,
                                                                 reinterpret_cast<__half*>(ring), ring_slots);
    check("dspark_kv_rope");
}

namespace {
// Block (column group, row): x's row as four streams, cur's row as stream 0; the first block copies the metadata.
__global__ void k_block_inputs(const int32_t* __restrict__ meta, int n_meta, const float4* __restrict__ emb,
                               const float4* __restrict__ mask, int n4, int32_t* __restrict__ dmeta, float4* __restrict__ x,
                               float4* __restrict__ cur) {
    const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r == 0 && blockIdx.x == 0)
        for (int j = threadIdx.x; j < n_meta; j += blockDim.x) dmeta[j] = meta[j];
    if (i >= n4) return;
    const float4* src = r == 0 ? emb : mask + (size_t) (r - 1) * 4 * n4;
    float4* xr = x + (size_t) r * 4 * n4;
    const float4 v0 = src[i];
    xr[i] = v0;
    for (int s = 1; s < 4; ++s) xr[(size_t) s * n4 + i] = r == 0 ? v0 : src[(size_t) s * n4 + i];
    cur[(size_t) r * n4 + i] = v0;
}

__global__ void k_block_inputs_batch(const int32_t* __restrict__ meta, int meta_stride, const float4* __restrict__ emb,
                                     const float4* __restrict__ mask, int n4, int rows_per_slot,
                                     int32_t* __restrict__ dmeta, int32_t* __restrict__ dpos_flat,
                                     int32_t* __restrict__ dsel_flat, int32_t* __restrict__ dlive_slot,
                                     int32_t* __restrict__ dtok_batch, float4* __restrict__ x, float4* __restrict__ cur) {
    const int r = blockIdx.y;
    const int s = r / rows_per_slot;
    const int t = r % rows_per_slot;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t == 0 && blockIdx.x == 0) {
        const int32_t* sm = meta + (size_t) s * meta_stride;
        int32_t* dm = dmeta + (size_t) s * meta_stride;
        for (int j = threadIdx.x; j < meta_stride; j += blockDim.x) dm[j] = sm[j];
        if ((int) threadIdx.x < rows_per_slot) dpos_flat[(size_t) s * rows_per_slot + threadIdx.x] = sm[threadIdx.x];
        const int sel_count = rows_per_slot * rows_per_slot;
        for (int j = threadIdx.x; j < sel_count; j += blockDim.x)
            dsel_flat[(size_t) s * sel_count + j] = sm[4 * rows_per_slot + j];
        if (threadIdx.x == 0) {
            dlive_slot[s] = sm[4 * rows_per_slot + sel_count];
            dtok_batch[(size_t) s * (rows_per_slot + 1)] = sm[4 * rows_per_slot + sel_count + 1];
        }
    }
    if (i >= n4) return;
    const float4* src = t == 0 ? emb + (size_t) s * n4 : mask + (size_t) (t - 1) * 4 * n4;
    float4* xr = x + (size_t) r * 4 * n4;
    const float4 v0 = src[i];
    xr[i] = v0;
    for (int st_i = 1; st_i < 4; ++st_i) xr[(size_t) st_i * n4 + i] = t == 0 ? v0 : src[(size_t) st_i * n4 + i];
    cur[(size_t) r * n4 + i] = v0;
}

__global__ void k_compact_rows(const float4* __restrict__ src, int src_rows_per_slot, int dst_rows_per_slot, int n4,
                               float4* __restrict__ dst) {
    const int r = blockIdx.y;
    const int s = r / dst_rows_per_slot;
    const int t = r % dst_rows_per_slot;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    dst[(size_t) r * n4 + i] = src[((size_t) s * src_rows_per_slot + t) * n4 + i];
}

__global__ void k_fill_positions(int32_t* pos, int64_t pos0, int n) {
    if ((int) threadIdx.x < n) pos[threadIdx.x] = (int32_t) (pos0 + threadIdx.x);
}

// Block (row, stage): one row of 512 fp16 values, 8 a thread.
__global__ void k_commit_rows(const uint4* __restrict__ staged, int stage_slots, uint4* ring0, uint4* ring1, uint4* ring2,
                              int ring_slots, int64_t pos0) {
    const int64_t p = pos0 + blockIdx.x;
    const int l = blockIdx.y;
    uint4* ring = l == 0 ? ring0 : l == 1 ? ring1 : ring2;
    constexpr int kWords = kLatentW * 2 / 16;
    const uint4* src = staged + ((size_t) l * stage_slots + (size_t) (p % stage_slots)) * kWords;
    ring[(size_t) (p % ring_slots) * kWords + threadIdx.x] = src[threadIdx.x];
}
}  // namespace

void dspark_block_inputs(const int32_t* meta, int n_meta, const float* emb, const float* mask, int n, int rows,
                         int32_t* dmeta, float* x, float* cur, void* stream) {
    const int n4 = n / 4;
    k_block_inputs<<<dim3((unsigned) ((n4 + 255) / 256), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(
        meta, n_meta, reinterpret_cast<const float4*>(emb), reinterpret_cast<const float4*>(mask), n4, dmeta,
        reinterpret_cast<float4*>(x), reinterpret_cast<float4*>(cur));
    check("dspark_block_inputs");
}

void dspark_block_inputs_batch(const int32_t* meta, int meta_stride, int n_slots, const float* emb, const float* mask,
                               int n, int rows_per_slot, int32_t* dmeta, int32_t* dpos_flat, int32_t* dsel_flat,
                               int32_t* dlive_slot, int32_t* dtok_batch, float* x, float* cur, void* stream) {
    const int n4 = n / 4;
    const int total_rows = n_slots * rows_per_slot;
    k_block_inputs_batch<<<dim3((unsigned) ((n4 + 255) / 256), (unsigned) total_rows), 256, 0, (cudaStream_t) stream>>>(
        meta, meta_stride, reinterpret_cast<const float4*>(emb), reinterpret_cast<const float4*>(mask), n4,
        rows_per_slot, dmeta, dpos_flat, dsel_flat, dlive_slot, dtok_batch, reinterpret_cast<float4*>(x),
        reinterpret_cast<float4*>(cur));
    check("dspark_block_inputs_batch");
}

void dspark_compact_rows(const float* src, int n_slots, int src_rows_per_slot, int dst_rows_per_slot, int n,
                         float* dst, void* stream) {
    const int n4 = n / 4;
    const int total_rows = n_slots * dst_rows_per_slot;
    k_compact_rows<<<dim3((unsigned) ((n4 + 255) / 256), (unsigned) total_rows), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(src), src_rows_per_slot, dst_rows_per_slot, n4, reinterpret_cast<float4*>(dst));
    check("dspark_compact_rows");
}

void dspark_fill_positions(int32_t* pos, int64_t pos0, int n, void* stream) {
    if (n <= 0) return;
    k_fill_positions<<<1, 1024, 0, (cudaStream_t) stream>>>(pos, pos0, n);
    check("dspark_fill_positions");
}

void dspark_commit_rows(const uint16_t* staged, int stage_slots, uint16_t* ring0, uint16_t* ring1, uint16_t* ring2,
                        int ring_slots, int64_t pos0, int n, void* stream) {
    if (n <= 0) return;
    k_commit_rows<<<dim3((unsigned) n, 3), kLatentW * 2 / 16, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const uint4*>(staged), stage_slots, reinterpret_cast<uint4*>(ring0), reinterpret_cast<uint4*>(ring1),
        reinterpret_cast<uint4*>(ring2), ring_slots, pos0);
    check("dspark_commit_rows");
}

void dspark_hc_mean(const float* x, int n_rows, int n, float* out, int out_stride, void* stream) {
    k_hc_mean<<<dim3((n + 255) / 256, n_rows), 256, 0, (cudaStream_t) stream>>>(x, n, out, out_stride);
    check("dspark_hc_mean");
}

void dspark_markov_gather(const uint16_t* w1, const int32_t* tok, float* out, void* stream) {
    k_markov_gather<<<1, kMarkovRank, 0, (cudaStream_t) stream>>>(w1, tok, out);
    check("dspark_markov_gather");
}

void dspark_markov_gather_batch(const uint16_t* w1, const int32_t* dtok_batch, int tok_stride, int step_i, int n_slots,
                                float* out, void* stream) {
    if (n_slots <= 0) return;
    k_markov_gather_batch<<<(unsigned) n_slots, kMarkovRank, 0, (cudaStream_t) stream>>>(w1, dtok_batch, tok_stride,
                                                                                         step_i, out);
    check("dspark_markov_gather_batch");
}

void dspark_markov_bias(const uint16_t* w2, const float* w1p, const float* logits, int n_vocab, float* col,
                        void* stream) {
    k_markov_bias<<<(n_vocab * 32 + 255) / 256, 256, 0, (cudaStream_t) stream>>>(w2, w1p, logits, n_vocab, col);
    check("dspark_markov_bias");
}

void dspark_markov_bias_batch(const uint16_t* w2, const float* w1p_batch, const float* logits, int n_vocab, int n_slots,
                              int slot_logit_rows, int step_i, float* col_batch, void* stream) {
    if (n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        throw std::invalid_argument("dspark_markov_bias_batch: n_slots");
    k_markov_bias_batch<<<(n_vocab * 32 + 255) / 256, 256, 0, (cudaStream_t) stream>>>(
        w2, w1p_batch, logits, n_vocab, n_slots, slot_logit_rows, step_i, col_batch);
    check("dspark_markov_bias_batch");
}

void dspark_conf(const float* w, const float* h, const float* w1p, int n_hidden, float* out, void* stream) {
    k_conf<<<1, 256, 0, (cudaStream_t) stream>>>(w, h, w1p, n_hidden, out);
    check("dspark_conf");
}

void dspark_conf_batch(const float* w, const float* hcout, int h_rows_per_slot, int step_i, const float* w1p_batch,
                       int n_hidden, int n_slots, int conf_stride, float* dconf_batch, void* stream) {
    if (n_slots <= 0) return;
    k_conf_batch<<<(unsigned) n_slots, 256, 0, (cudaStream_t) stream>>>(w, hcout, h_rows_per_slot, step_i, w1p_batch,
                                                                        n_hidden, conf_stride, dconf_batch);
    check("dspark_conf_batch");
}

size_t dspark_argmax_batch_workspace_bytes(int max_slots) {
    return (size_t) (max_slots > 0 ? max_slots : 1) * sizeof(BatchArgmaxWs);
}

void dspark_argmax_batch(const float* col_batch, int n_vocab, int n_slots, int32_t* dtok_batch, int tok_stride,
                         int dst_offset, void* workspace, void* stream) {
    if (n_slots <= 0 || n_vocab <= 0) throw std::invalid_argument("dspark_argmax_batch: shape");
    int blocks = (n_vocab + 255) / 256;
    if (blocks > kBatchArgmaxBlocks) blocks = kBatchArgmaxBlocks;
    k_argmax_batch<<<dim3((unsigned) blocks, (unsigned) n_slots), 256, 0, (cudaStream_t) stream>>>(
        col_batch, n_vocab, dtok_batch, tok_stride, dst_offset, static_cast<BatchArgmaxWs*>(workspace));
    check("dspark_argmax_batch");
}

namespace {

constexpr int kSamplePerLane = 32;                                 // logits per lane, in registers
constexpr int kSampleWarpSpan = 32 * kSamplePerLane;               // 1,024 logits per warp
constexpr int kSampleWarps = 4;
constexpr int kSampleBlockSpan = kSampleWarps * kSampleWarpSpan;   // 4,096 logits per block
constexpr int kSampleMaxBlocks = 64;                               // covers n_vocab <= 262,144

__device__ __forceinline__ int ds_sample_k(int32_t top_k, int n_vocab) {
    int k = (top_k > 0 && top_k < kDsparkQMax) ? (int) top_k : kDsparkQMax;
    if (k > n_vocab) k = n_vocab;
    return k < 1 ? 1 : k;
}

__device__ __forceinline__ void ds_take_first(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

__device__ __forceinline__ void ds_warp_first(float& bv, int& bi) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        ds_take_first(bv, bi, ov, oi);
    }
}

template <typename Sink>
__device__ __forceinline__ void ds_warp_merge_lists(const int2* lists, int nl, int stride, int k, int n_vocab,
                                                    Sink&& sink) {
    const int lane = (int) (threadIdx.x & 31);
    float hv[2];
    int hi[2], pos[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int L = lane + 32 * m;
        pos[m] = 0;
        hv[m] = __int_as_float(0xff800000);
        hi[m] = n_vocab;
        if (L < nl) {
            const int2 c = lists[(size_t) L * stride];
            hi[m] = c.x;
            hv[m] = __int_as_float(c.y);
        }
    }
    for (int i = 0; i < k; ++i) {
        float bv = hv[0];
        int bi = hi[0];
        ds_take_first(bv, bi, hv[1], hi[1]);
        ds_warp_first(bv, bi);
        sink(i, bv, bi);
        if (bi < n_vocab) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                if (hi[m] != bi) continue;
                if (++pos[m] < k) {
                    const int2 c = lists[(size_t) (lane + 32 * m) * stride + pos[m]];
                    hi[m] = c.x;
                    hv[m] = __int_as_float(c.y);
                } else {
                    hi[m] = n_vocab;
                    hv[m] = __int_as_float(0xff800000);
                }
            }
        }
    }
}

__device__ __forceinline__ void dspark_sample_part_dev(const float* __restrict__ logits, int n_vocab,
                                                       const DsparkDrawMeta* __restrict__ meta,
                                                       int2* __restrict__ cand, int blk_x) {
    const int k = ds_sample_k(meta->top_k, n_vocab);
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int blo = blk_x * kSampleBlockSpan;
    const int lo = blo + warp * kSampleWarpSpan;

    float s[kSamplePerLane];
#pragma unroll
    for (int j = 0; j < kSamplePerLane; ++j) {
        const int v = lo + 32 * j + lane;
        s[j] = v < n_vocab ? logits[v] : __int_as_float(0xff800000);
    }

    __shared__ int2 wl[kSampleWarps][kDsparkQMax];
    float prev_v = __int_as_float(0x7f800000);   // +inf and id -1: round 0 takes every logit
    int prev_i = -1;
    int i = 0;
    for (; i < k; ++i) {
        float b0 = __int_as_float(0xff800000), b1 = __int_as_float(0xff800000);
        int i0 = n_vocab, i1 = n_vocab;
#pragma unroll
        for (int j = 0; j < kSamplePerLane; j += 2) {
            const int v0 = lo + 32 * j + lane, v1 = v0 + 32;
            const float x0 = s[j], x1 = s[j + 1];
            if ((x0 < prev_v || (x0 == prev_v && v0 > prev_i)) && x0 > b0) { b0 = x0; i0 = v0; }
            if ((x1 < prev_v || (x1 == prev_v && v1 > prev_i)) && x1 > b1) { b1 = x1; i1 = v1; }
        }
        ds_take_first(b0, i0, b1, i1);
        ds_warp_first(b0, i0);
        if (i0 >= n_vocab) break;
        if (lane == 0) wl[warp][i] = make_int2(i0, __float_as_int(b0));
        prev_v = b0;
        prev_i = i0;
    }
    for (int r = i + lane; r < k; r += 32) wl[warp][r] = make_int2(n_vocab, (int) 0xff800000u);
    __syncthreads();
    if (warp == 0) {
        int2* dst = cand + (size_t) blk_x * kDsparkQMax;
        ds_warp_merge_lists(&wl[0][0], kSampleWarps, kDsparkQMax, k, n_vocab, [&](int r, float v, int id) {
            if (lane == 0) dst[r] = make_int2(id, __float_as_int(v));
        });
    }
}

__device__ __forceinline__ void dspark_sample_merge_dev(const int2* __restrict__ cand, int n_blocks, int n_vocab,
                                                        const DsparkDrawMeta* __restrict__ meta, int step_i,
                                                        int32_t* __restrict__ pick_out,
                                                        int32_t* __restrict__ q_ids_out,
                                                        float* __restrict__ q_p_out) {
    const DsparkDrawMeta m = *meta;
    const int k = ds_sample_k(m.top_k, n_vocab);
    const int lane = (int) threadIdx.x;
    __shared__ int2 lists[kSampleMaxBlocks * kDsparkQMax];
    __shared__ int32_t sel_ids[kDsparkQMax];
    __shared__ float sel_logit[kDsparkQMax];
    __shared__ double ex[kDsparkQMax];

    for (int b = 0; b < n_blocks; ++b) {
        for (int r = lane; r < k; r += 32) lists[b * kDsparkQMax + r] = cand[(size_t) b * kDsparkQMax + r];
    }
    __syncwarp();

    int n_valid = 0;
    ds_warp_merge_lists(lists, n_blocks, kDsparkQMax, k, n_vocab, [&](int i, float v, int id) {
        if (id < n_vocab) {
            if (lane == 0) {
                sel_ids[i] = id;
                sel_logit[i] = v;
            }
            ++n_valid;
        }
    });
    if (n_valid == 0) {
        if (lane == 0) {
            sel_ids[0] = 0;
            sel_logit[0] = 0.0f;
        }
        n_valid = 1;
    }
    __syncwarp();

    if (!(m.temperature > 0.0f)) {
        for (int i = lane; i < kDsparkQMax; i += 32) {
            q_ids_out[i] = i == 0 ? sel_ids[0] : -1;
            q_p_out[i] = i == 0 ? 1.0f : 0.0f;
        }
        if (lane == 0) *pick_out = sel_ids[0];
        return;
    }

    int n_keep = n_valid;
    const float mx = sel_logit[0];
    if (m.top_p < 1.0f && n_keep > 1) {
        for (int i = lane; i < n_keep; i += 32) ex[i] = exp((double) sel_logit[i] - (double) mx);
        __syncwarp();
        double sum = 0.0;
        if (lane == 0) {
            for (int i = 0; i < n_keep; ++i) sum += ex[i];
        }
        sum = __shfl_sync(0xffffffffu, sum, 0);
        __syncwarp();
        for (int i = lane; i < n_keep; i += 32) ex[i] = ex[i] / sum;
        __syncwarp();
        int cut = n_keep;
        if (lane == 0) {
            double cum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if (cum >= (double) m.top_p) { cut = i + 1; break; }
            }
        }
        cut = __shfl_sync(0xffffffffu, cut, 0);
        const int mk = m.min_keep > 1 ? (int) m.min_keep : 1;
        if (cut < mk) cut = mk < n_keep ? mk : n_keep;
        if (cut < n_keep) n_keep = cut;
        __syncwarp();
    }
    if (m.min_p > 0.0f && n_keep > 1) {
        const float thresh = mx + logf(m.min_p);
        for (int i = 1; i < n_keep; ++i) {
            if (sel_logit[i] < thresh) { n_keep = i; break; }
        }
    }
    const float inv_t = 1.0f / m.temperature;
    if (inv_t != 1.0f) {
        for (int i = lane; i < n_keep; i += 32) sel_logit[i] *= inv_t;
        __syncwarp();
    }
    const float smx = sel_logit[0];
    for (int i = lane; i < n_keep; i += 32) ex[i] = exp((double) sel_logit[i] - (double) smx);
    __syncwarp();
    double sum = 0.0;
    if (lane == 0) {
        for (int i = 0; i < n_keep; ++i) sum += ex[i];
    }
    sum = __shfl_sync(0xffffffffu, sum, 0);
    __syncwarp();
    for (int i = lane; i < n_keep; i += 32) ex[i] = sum > 0.0 ? ex[i] / sum : (i == 0 ? 1.0 : 0.0);
    __syncwarp();

    for (int i = lane; i < kDsparkQMax; i += 32) {
        q_ids_out[i] = i < n_keep ? sel_ids[i] : -1;
        q_p_out[i] = i < n_keep ? (float) ex[i] : 0.0f;
    }
    if (lane == 0) {
        const float u = xolotl::kernels::philox_uniform(
            m.seed, (uint64_t) (m.pos + 1 + step_i), xolotl::kernels::kPhiloxDraft);
        double cum = 0.0;
        int pi = n_keep - 1;
        for (int i = 0; i < n_keep; ++i) {
            cum += ex[i];
            if ((double) u < cum) { pi = i; break; }
        }
        *pick_out = sel_ids[pi];
    }
}

// Stage 1: top-k of each 4,096-logit block in exact selection order (larger logit, smaller id).
__global__ void __launch_bounds__(kSampleWarps * 32)
k_dspark_sample_part(const float* __restrict__ logits, int n_vocab, const DsparkDrawMeta* __restrict__ meta,
                     int2* __restrict__ cand) {
    dspark_sample_part_dev(logits, n_vocab, meta, cand, (int) blockIdx.x);
}

__global__ void __launch_bounds__(kSampleWarps * 32)
k_dspark_sample_part_batch(const float* __restrict__ col_batch, int n_vocab,
                           const DsparkDrawMeta* __restrict__ meta_batch, int2* __restrict__ cand_all) {
    const int s = (int) blockIdx.y;
    dspark_sample_part_dev(col_batch + (size_t) s * n_vocab, n_vocab, meta_batch + s,
                           cand_all + (size_t) s * kSampleMaxBlocks * kDsparkQMax, (int) blockIdx.x);
}

// Stage 2: one warp merges the block lists, applies top_p -> min_p -> temperature -> FP64 softmax,
// exports normalized (q_ids_out, q_p_out), and draws *pick_out via Philox(seed, pos + 1 + step_i, kPhiloxDraft).
__global__ void __launch_bounds__(32)
k_dspark_sample_merge(const int2* __restrict__ cand, int n_blocks, int n_vocab, const DsparkDrawMeta* __restrict__ meta,
                      int step_i, int32_t* __restrict__ pick_out, int32_t* __restrict__ q_ids_out,
                      float* __restrict__ q_p_out) {
    dspark_sample_merge_dev(cand, n_blocks, n_vocab, meta, step_i, pick_out, q_ids_out, q_p_out);
}

__global__ void __launch_bounds__(32)
k_dspark_sample_merge_batch(const int2* __restrict__ cand_all, int n_blocks, int n_vocab,
                            const DsparkDrawMeta* __restrict__ meta_batch, int step_i, int32_t* __restrict__ dtok_batch,
                            int tok_stride, int q_rows_per_slot, int32_t* __restrict__ q_ids_batch,
                            float* __restrict__ q_p_batch) {
    const int s = (int) blockIdx.x;
    const size_t q_off = ((size_t) s * q_rows_per_slot + step_i) * kDsparkQMax;
    dspark_sample_merge_dev(cand_all + (size_t) s * kSampleMaxBlocks * kDsparkQMax, n_blocks, n_vocab, meta_batch + s,
                            step_i, dtok_batch + (size_t) s * tok_stride + step_i + 1, q_ids_batch + q_off,
                            q_p_batch + q_off);
}

}  // namespace

size_t dspark_sample_workspace_bytes() {
    return (size_t) kSampleMaxBlocks * (size_t) kDsparkQMax * sizeof(int2);
}

void dspark_sample_row(const float* logits, int n_vocab, const DsparkDrawMeta* meta, int step_i, int32_t* pick_out,
                       int32_t* q_ids_out, float* q_p_out, void* workspace, void* stream) {
    if (n_vocab <= 0) throw std::invalid_argument("dspark_sample_row: empty vocab");
    const int n_blocks = (n_vocab + kSampleBlockSpan - 1) / kSampleBlockSpan;
    if (n_blocks > kSampleMaxBlocks) throw std::invalid_argument("dspark_sample_row: vocab exceeds 262144");
    auto* cand = static_cast<int2*>(workspace);
    k_dspark_sample_part<<<(unsigned) n_blocks, kSampleWarps * 32, 0, (cudaStream_t) stream>>>(logits, n_vocab, meta,
                                                                                               cand);
    k_dspark_sample_merge<<<1, 32, 0, (cudaStream_t) stream>>>(cand, n_blocks, n_vocab, meta, step_i, pick_out,
                                                               q_ids_out, q_p_out);
    check("dspark_sample_row");
}

void dspark_sample_batch(const float* col_batch, int n_vocab, const DsparkDrawMeta* meta_batch, int step_i, int n_slots,
                         int32_t* dtok_batch, int tok_stride, int q_rows_per_slot, int32_t* q_ids_batch,
                         float* q_p_batch, void* workspace, void* stream) {
    if (n_vocab <= 0 || n_slots <= 0) throw std::invalid_argument("dspark_sample_batch: shape");
    const int n_blocks = (n_vocab + kSampleBlockSpan - 1) / kSampleBlockSpan;
    if (n_blocks > kSampleMaxBlocks) throw std::invalid_argument("dspark_sample_batch: vocab exceeds 262144");
    auto* cand = static_cast<int2*>(workspace);
    k_dspark_sample_part_batch<<<dim3((unsigned) n_blocks, (unsigned) n_slots), kSampleWarps * 32, 0,
                                 (cudaStream_t) stream>>>(col_batch, n_vocab, meta_batch, cand);
    k_dspark_sample_merge_batch<<<(unsigned) n_slots, 32, 0, (cudaStream_t) stream>>>(
        cand, n_blocks, n_vocab, meta_batch, step_i, dtok_batch, tok_stride, q_rows_per_slot, q_ids_batch, q_p_batch);
    check("dspark_sample_batch");
}

}  // namespace xolotl::models::deepseek41
