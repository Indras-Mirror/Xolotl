// src/models/museglimmer/kernels/attn.cu - the attention's preparation, the rotary tables and the decode attention's merge
// with the output gate (xolotl/models/museglimmer/kernels.hpp; the chunks in attn_mma.cu).
//
// A warp holds one head row of 128: lane L the dims [4L, 4L + 4), so dim i and its rotary partner i + 64 sit in lanes L and
// L + 16. A rotation's cos and sin come from the rotary tables (RopeTab).
#include "xolotl/models/museglimmer/kernels.hpp"

#include "attn_split.cuh"
#include "kv_fp4.cuh"
#include "xolotl/kernels/bf16_bits.hpp"
#include "xolotl/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace xolotl::models::museglimmer {
namespace {

namespace bk = xolotl::kernels;

constexpr int D = kHeadDim / 32;   // dims a lane holds

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ const SegKv& seg_kv(const KvSegs& kv, int row) {
    return kv.c[kv.at.n > 0 ? bk::seg_of(kv.at, row) : 0];
}

// The rotation of a head row held across the warp: lanes 0..15 hold the first half's dims, 16..31 their partners. Dim i
// (i < rot) becomes x_i cos - x_{i+h} sin, its partner x_{i+h} cos + x_i sin, the angle's cos and sin from the tables.
__device__ __forceinline__ void rotate(float (&x)[D], int lane, int rot, int pos, const RopeTab& t) {
    constexpr int H = kHeadDim / 2;
    float other[D];
#pragma unroll
    for (int i = 0; i < D; ++i) other[i] = __shfl_xor_sync(0xffffffffu, x[i], 16);
    const bool hi = lane >= 16;
    const float2* lo_row = reinterpret_cast<const float2*>(t.lo) + (size_t) (pos & 255) * H;
    const float2* hi_row = reinterpret_cast<const float2*>(t.hi) + (size_t) (pos >> 8) * H;
#pragma unroll
    for (int i = 0; i < D; ++i) {
        const int d = (lane & 15) * D + i;   // the pair's first dim
        if (d >= rot) continue;
        const float2 a = hi_row[d], b = lo_row[d];
        const float c = a.x * b.x - a.y * b.y, s = a.y * b.x + a.x * b.y;
        x[i] = hi ? x[i] * c + other[i] * s : x[i] * c - other[i] * s;
    }
}

// ---- preparation: one warp per (row, item); items are the q heads, then the k heads, then the v heads
// The cells of the keys before row blockIdx.y's position that its attention reads (the latest p.warm_keys of them) into L2,
// when the row is the last of its segment: the blocks of the row split the cells' 128-byte lines. The keys are older than
// the window's, written by earlier calls, so this runs before the wait.
__device__ __forceinline__ void warm_keys(const Prep& p, int rows) {
    const int r = blockIdx.y;
    if (r >= rows) return;
    if (r + 1 < rows && (p.kv.at.n == 0 || bk::seg_of(p.kv.at, r + 1) == bk::seg_of(p.kv.at, r))) return;
    const int64_t pos = p.pos[r];
    int64_t lo = p.sh.window > 0 ? pos - p.sh.window + 1 : 0;
    if (lo < pos - p.warm_keys) lo = pos - p.warm_keys;
    if (lo < 0) lo = 0;
    if (lo >= pos) return;
    const SegKv& c = seg_kv(p.kv, r);
    const int64_t len = kv_cell_bytes(p.kv_type, p.sh.n_kv, kHeadDim);
    const int64_t codes = p.kv_type == KvType::N4 ? len : (int64_t) p.sh.n_kv * kHeadDim * (p.kv_type == KvType::F16 ? 2 : 1);
    const int64_t ks = c.cs ? c.cs : codes, vs = c.vcs ? c.vcs : codes;
    const int L = (int) ((len + 127) / 128) + 1;   // a cell's lines, one more for a cell across a line
    const int64_t n = (pos - lo) * 2 * L;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t key = lo + i / (2 * L);
        const int kind = (int) (i / L) & 1, j = (int) (i % L);
        const int64_t cell = key % c.cap;
        const int64_t off = (int64_t) j * 128 < len ? (int64_t) j * 128 : len - 1;
        const uint8_t* a = static_cast<const uint8_t*>(kind ? c.v : c.k) + cell * (kind ? vs : ks) + off;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(a));
    }
}

__global__ void __launch_bounds__(128) prep_kernel(Prep p, int rows) {
    if (p.warm_keys > 0) warm_keys(p, rows);
    bk::pdl_launch_dependents();   // the attention after it reads nothing before its own wait
    bk::pdl_wait();
    const int lane = threadIdx.x & 31;
    const int item = blockIdx.x * 4 + (threadIdx.x >> 5), r = blockIdx.y;
    const LayerShape& sh = p.sh;
    if (item >= sh.n_head + 2 * sh.n_kv || r >= rows) return;
    const int pos = p.pos[r];
    const SegKv& c = seg_kv(p.kv, r);
    const int64_t cell = tree_cell(p.tree ? p.tree + (size_t) r * kTreeSlots : nullptr, pos) % c.cap;
    float x[D];
    const float* src;
    int kind;   // 0 q, 1 k, 2 v
    int head;
    if (item < sh.n_head) {
        kind = 0, head = item, src = p.q + (size_t) r * p.ldq + (size_t) head * kHeadDim;
    } else if (item < sh.n_head + sh.n_kv) {
        kind = 1, head = item - sh.n_head, src = p.k + (size_t) r * p.ldk + (size_t) head * kHeadDim;
    } else {
        kind = 2, head = item - sh.n_head - sh.n_kv, src = p.v + (size_t) r * p.ldv + (size_t) head * kHeadDim;
    }
    const float4 v4 = *reinterpret_cast<const float4*>(src + lane * D);
    x[0] = v4.x, x[1] = v4.y, x[2] = v4.z, x[3] = v4.w;
    if (kind < 2) {   // the weightless norm (eps inside the root, as the reference's pow(mean + eps, -0.5))
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < D; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kHeadDim + p.eps);
        const float f = kind == 0 ? inv * p.q_scale : inv;
#pragma unroll
        for (int i = 0; i < D; ++i) x[i] *= f;
        rotate(x, lane, sh.rot, pos, p.rope);
    }
    if (kind == 0) {
        float* o = p.q_out + ((size_t) r * sh.n_head + head) * kHeadDim + lane * D;
        *reinterpret_cast<float4*>(o) = make_float4(x[0], x[1], x[2], x[3]);
        return;
    }
    const int64_t cs = kind == 2 ? c.vcs : c.cs;
    uint8_t* base = static_cast<uint8_t*>(kind == 2 ? c.v : c.k);
    if (p.kv_type == KvType::F16) {
        __half2* o = reinterpret_cast<__half2*>(reinterpret_cast<__half*>(base) + kv_elem(cs, cell, sh.n_kv, head, kHeadDim, 2) + lane * D);
        o[0] = __floats2half2_rn(x[0], x[1]);
        o[1] = __floats2half2_rn(x[2], x[3]);
        return;
    }
    if (p.kv_type == KvType::N4) {   // the group of 16 (4 lanes): its E4M3 scale and the codes against it, two bytes a lane
        constexpr int rb = kHeadDim / 2;   // a head's code bytes
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < D; ++i) amax = fmaxf(amax, fabsf(x[i]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const uint32_t sb = kv4_scale_code(amax);
        const float sd = kv4_scale_value(sb);
        uint32_t q[D];
#pragma unroll
        for (int i = 0; i < D; ++i) q[i] = kv4_code(fminf(fmaxf(__fdiv_rn(x[i], sd), -6.0f), 6.0f));
        uint8_t* cell0 = base + (cs ? cell * cs : cell * kv_cell_bytes(KvType::N4, sh.n_kv, kHeadDim));
        *reinterpret_cast<uint16_t*>(cell0 + head * rb + lane * 2) = (uint16_t) (q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12));
        if ((lane & 3) == 0) cell0[sh.n_kv * rb + head * (kHeadDim / kKvGroup4) + (lane >> 2)] = (uint8_t) sb;
        return;
    }
    uint8_t* codes = base + kv_elem(cs, cell, sh.n_kv, head, kHeadDim, 1) + lane * D;
    if (p.kv_type == KvType::F8) {   // unit scale, saturating
        uint32_t w = 0;
#pragma unroll
        for (int i = 0; i < D; ++i) w |= (uint32_t) __nv_cvt_float_to_fp8(x[i], __NV_SATFINITE, __NV_E4M3) << (8 * i);
        *reinterpret_cast<uint32_t*>(codes) = w;
        return;
    }
    // I8: the 64-channel group's scale (lanes 0..15, 16..31) rounded to fp16, the codes against it
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < D; ++i) amax = fmaxf(amax, fabsf(x[i]));
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const __half sh16 = __float2half_rn(amax / 127.0f);
    const float sd = __half2float(sh16), inv = sd > 0.f ? 1.0f / sd : 0.f;
    uint32_t w = 0;
#pragma unroll
    for (int i = 0; i < D; ++i) {
        const int q = max(-127, min(127, __float2int_rn(x[i] * inv)));
        w |= (uint32_t) (uint8_t) (int8_t) q << (8 * i);
    }
    *reinterpret_cast<uint32_t*>(codes) = w;
    if ((lane & 15) == 0) {
        __half* sc = reinterpret_cast<__half*>(base + kv_elem(cs, cell, sh.n_kv, 0, kHeadDim, 1) + (int64_t) sh.n_kv * kHeadDim);
        sc[head * (kHeadDim / kKvGroup) + (lane >> 4)] = sh16;
    }
}

// ---- decode attention: the chunks on the tensor cores (attn_mma.cu), then their merge

// grid (row * n_head), a thread per dim: the row's chunks merged in chunk order, each chunk's weight exp(max - M) computed
// once; the output times sigmoid(gate), as the next product's bf16 rows.  Every value is read in one pass after the wait;
// the max is exact in any order, the sums run in chunk order as a loop over the chunks would.
__global__ void __launch_bounds__(kHeadDim) attn_merge_kernel(Attn a, int rows) {
    bk::pdl_launch_dependents();   // the product after it stages its weights while the attention ends
    bk::pdl_wait();
    __shared__ float wt[kMaxChunks], ls[kMaxChunks], wmax[kHeadDim / 32];
    __shared__ float inv_l;
    const LayerShape& sh = a.sh;
    constexpr int hd = kHeadDim;
    const int r = blockIdx.x / sh.n_head, head = blockIdx.x % sh.n_head, d = threadIdx.x, lane = d & 31;
    if (r >= rows) return;
    const Split sp = split_of(a.pos[r], sh.window);
    const size_t at = ((size_t) r * sh.n_head + head) * kMaxChunks;
    const float* part = a.scratch + at * hd;
    const float* ml = a.scratch + part_ml(rows, sh.n_head) + 2 * at;
    const float gt = a.gate[(size_t) r * a.ld_gate + (size_t) head * hd + d];
    float pv[kMaxChunks];
#pragma unroll
    for (int c = 0; c < kMaxChunks; ++c) pv[c] = c < sp.chunks ? part[(size_t) c * hd + d] : 0.f;
    float m = -INFINITY;
    if (d < kMaxChunks && d < sp.chunks) {
        const float2 v = *reinterpret_cast<const float2*>(ml + 2 * d);
        m = v.x;
        ls[d] = v.y;
    }
    float M = m;
#pragma unroll
    for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    if (lane == 0) wmax[d >> 5] = M;
    __syncthreads();
    M = wmax[0];
#pragma unroll
    for (int w = 1; w < kHeadDim / 32; ++w) M = fmaxf(M, wmax[w]);
    if (d < kMaxChunks && d < sp.chunks) wt[d] = expf(m - M);
    __syncthreads();
    if (d == 0) {
        float L = 0.f;
        for (int c = 0; c < sp.chunks; ++c) L += ls[c] * wt[c];
        inv_l = 1.0f / L;
    }
    __syncthreads();
    float A = 0.f;
#pragma unroll
    for (int c = 0; c < kMaxChunks; ++c)
        if (c < sp.chunks) A += pv[c] * wt[c];
    const float o = A * inv_l * (1.0f / (1.0f + expf(-gt)));
    static_cast<uint16_t*>(a.act)[((size_t) r * sh.n_head + head) * hd + d] = bk::bf16_from_f32(o);
}

// grid (layer, k / v): a block copies its cache's cells of the path in order
__global__ void __launch_bounds__(256) tree_compact_kernel(TreeCompact t) {
    const SegKv& c = t.c[blockIdx.x];
    uint8_t* base = static_cast<uint8_t*>(blockIdx.y ? c.v : c.k);
    const int cb = t.cell_bytes[blockIdx.x];
    const int64_t stride = (blockIdx.y ? c.vcs : c.cs) ? (blockIdx.y ? c.vcs : c.cs) : cb;
    const int n4 = cb / 4;
    for (int k = 1; k < t.len; ++k) {
        if (t.path[k] == k) continue;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(base + ((t.w0 + t.path[k]) % c.cap) * stride);
        uint32_t* dst = reinterpret_cast<uint32_t*>(base + ((t.w0 + k) % c.cap) * stride);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) dst[i] = src[i];
        __syncthreads();
    }
}

void check_shape(const LayerShape& sh) {
    if (sh.hd != kHeadDim || sh.n_kv < 1 || sh.n_head % sh.n_kv || sh.n_head > kMaxHeads || sh.n_head / sh.n_kv > kMaxGroup ||
        sh.rot < 0 || sh.rot > sh.hd / 2)
        throw std::invalid_argument("museglimmer attention: unsupported shape");
}

}  // namespace

void attn_prep(const Prep& p, int rows, void* stream) {
    if (rows <= 0) return;
    check_shape(p.sh);
    const int items = p.sh.n_head + 2 * p.sh.n_kv;
    bk::launch_pdl(prep_kernel, dim3((unsigned) ((items + 3) / 4), (unsigned) rows), dim3(128), 0, (cudaStream_t) stream, p, rows);
    check("attn_prep");
}

void rope_tables(int hd, int rot, double base, int64_t positions, float* lo, float* hi) {
    const int h = hd / 2;
    for (int i = 0; i < h; ++i) {
        const double f = i < rot ? std::pow(base, -2.0 * i / hd) : 0.0;
        for (int b = 0; b < 256; ++b) {
            lo[((size_t) b * h + i) * 2] = (float) std::cos(b * f);
            lo[((size_t) b * h + i) * 2 + 1] = (float) std::sin(b * f);
        }
        for (int64_t a = 0; a < (positions + 255) / 256; ++a) {
            hi[((size_t) a * h + i) * 2] = (float) std::cos((double) (a * 256) * f);
            hi[((size_t) a * h + i) * 2 + 1] = (float) std::sin((double) (a * 256) * f);
        }
    }
}

void tree_compact(const TreeCompact& t, void* stream) {
    if (t.len <= 1 || t.n <= 0) return;
    if (t.n > kTreeLayers) throw std::invalid_argument("museglimmer tree_compact: unsupported caches");
    for (int l = 0; l < t.n; ++l)
        if (t.cell_bytes[l] <= 0 || t.cell_bytes[l] % 4) throw std::invalid_argument("museglimmer tree_compact: unsupported caches");
    tree_compact_kernel<<<dim3((unsigned) t.n, 2), 256, 0, (cudaStream_t) stream>>>(t);
    check("tree_compact");
}

size_t attn_scratch_floats(int rows, int n_head, int hd) { return (size_t) rows * n_head * kMaxChunks * (hd + 2); }

void attn_decode(const Attn& a, int rows, void* stream) {
    if (rows <= 0) return;
    check_shape(a.sh);
    cudaStream_t st = (cudaStream_t) stream;
    attn_chunks(a, rows, st);
    bk::launch_pdl(attn_merge_kernel, dim3((unsigned) (rows * a.sh.n_head)), dim3(kHeadDim), 0, st, a, rows);
    check("attn_merge");
}

}  // namespace xolotl::models::museglimmer
