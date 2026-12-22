// src/kernels/cuda/gqa_decode.cuh - the plain decode of gqa_attn.cu: the row ranges, the segment tables the decode
// kernels read, the merge kernel and the split count.
#pragma once

#include "gqa_common.cuh"

#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_cells.cuh"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace basalt::kernels {
namespace {

// ---------------------------------------------------------------- decode
// Row t of a window sees positions [lo_t, hi_t): hi_t = pos0 + t + 1 (causal) or `hi`, lo_t = pos0 + t - window + 1 (a
// sliding window; pos0 - window + 1 for every row of a block's shared window; else 0); position p sits in cache cell p % cap.  Cells are split in CHUNK-position chunks from chunk
// `base`; block b of a row takes chunks b, b + gx, ... (gx from the capacity alone) and folds them in order, so a row's
// sums depend on its own range only, never on the window's rows or where the first cell is read from.
struct Range {
    int64_t pos0 = 0, hi = 0, window = 0, cap = 0, min_pos = 0;
    int causal = 1, base = 0, block = 0;
    const int32_t* pos_dev = nullptr;       // pos0 read from the device (a captured window)
    const uint32_t* tree_mask = nullptr;    // optional [T] ancestor bitmask for tree verify (bit j = node j visible)
};

__device__ __forceinline__ bool row_vis(const Range& r, int t, int64_t pos, int64_t lo, int64_t hi, int64_t own) {
    if (pos < lo || pos >= hi) return false;
    if (r.tree_mask && pos >= own) return ((r.tree_mask[t] >> (int) (pos - own)) & 1u) != 0;
    return true;
}
__device__ __forceinline__ int64_t row_pos0(const Range& r) { return r.pos_dev ? (int64_t) *r.pos_dev : r.pos0; }
// A split cache (KvFar): true when cell c lives in the far buffers, `c` then its row there
__device__ __forceinline__ bool kv_far(const KvFar& f, int64_t& c) {
    if (c < f.at) return false;
    c -= f.at;
    return true;
}

// The windows one launch takes: segment k is rows [row0[k], row0[k + 1]) of q, the partials and the output, its 16-row
// tiles of (row, head) pairs [tile0[k], tile0[k + 1]) of the grid, with its own cache and range.  Each block and each
// merged row computes exactly what a launch of its segment alone would.
constexpr int kMaxSegs = kWindowSegsMax;
struct DecSegs {
    int n = 1;
    int row0[kMaxSegs + 1] = {};
    int tile0[kMaxSegs + 1] = {};
    const __half* kc[kMaxSegs] = {};
    const __half* vc[kMaxSegs] = {};
    KvInt8 q8[kMaxSegs] = {};
    KvFar far_kv[kMaxSegs] = {};
    Range r[kMaxSegs];
};
static_assert(sizeof(DecSegs) <= 32764, "the segments fit a launch's parameters");
struct DevDecSegs {
    const AttnBatchMeta* meta = nullptr;
    const AttnSegKv* kv = nullptr;
    int kv_stride = 1;
    int64_t cap = 0;
};
__device__ __forceinline__ int seg_of(const int* first, int n, int i) {
    int k = 0;
    while (k + 1 < n && i >= first[k + 1]) ++k;
    return k;
}
__device__ __forceinline__ int seg_n(const DecSegs& s) { return s.n; }
__device__ __forceinline__ int seg_n(const DevDecSegs& s) { return s.meta->n; }
__device__ __forceinline__ const int* seg_row0(const DecSegs& s) { return s.row0; }
__device__ __forceinline__ const int* seg_row0(const DevDecSegs& s) { return s.meta->row0; }
__device__ __forceinline__ const int* seg_tile0(const DecSegs& s) { return s.tile0; }
__device__ __forceinline__ const int* seg_tile0(const DevDecSegs& s) { return s.meta->tile0; }
__device__ __forceinline__ Range seg_range(const DecSegs& s, int k) { return s.r[k]; }
__device__ __forceinline__ Range seg_range(const DevDecSegs& s, int k) {
    Range r;
    r.cap = s.cap;
    r.pos_dev = s.meta->pos0 + k;
    r.tree_mask = s.meta->tree_mask[k];
    return r;
}
__device__ __forceinline__ const __half* seg_kc(const DecSegs& s, int k) { return s.kc[k]; }
__device__ __forceinline__ const __half* seg_kc(const DevDecSegs& s, int k) { return (const __half*) s.kv[(size_t) k * (size_t) s.kv_stride].kc; }
__device__ __forceinline__ const __half* seg_vc(const DecSegs& s, int k) { return s.vc[k]; }
__device__ __forceinline__ const __half* seg_vc(const DevDecSegs& s, int k) { return (const __half*) s.kv[(size_t) k * (size_t) s.kv_stride].vc; }
__device__ __forceinline__ KvInt8 seg_q8(const DecSegs& s, int k) { return s.q8[k]; }
__device__ __forceinline__ KvInt8 seg_q8(const DevDecSegs& s, int k) { return s.kv[(size_t) k * (size_t) s.kv_stride].q8; }
__device__ __forceinline__ KvFar seg_far(const DecSegs& s, int k) { return s.far_kv[k]; }
__device__ __forceinline__ KvFar seg_far(const DevDecSegs& s, int k) { return s.kv[(size_t) k * (size_t) s.kv_stride].far_kv; }
__device__ __forceinline__ int64_t row_hi(const Range& r, int t) {
    return r.causal ? row_pos0(r) + t + 1 : (r.pos_dev ? row_pos0(r) + r.hi : r.hi);
}
__device__ __forceinline__ int64_t row_lo(const Range& r, int t) {
    return r.window > 0 ? max(r.min_pos, row_pos0(r) + (r.block ? 0 : t) - r.window + 1) : 0;
}
// Chunk base a launch's splits start from: the host-baked base, or - for a captured sliding window (`pos_dev`) - row
// 0's window start derived on the device, matching the direct launch's chunk-to-split map, merge order, and bits.
__device__ __forceinline__ int64_t row_base_from(const Range& r, int64_t p0) {
    if (!r.pos_dev || r.window <= 0) return (int64_t) r.base;
    return max(r.min_pos, p0 - r.window + 1) / CHUNK;
}

// Block (query head, row t), one thread per dim: the row's splits merged in order.  Splits past the row's last chunk
// saw no cell of it ({max kNeg, sum 0, zeros}: every term they add is an exact zero), so the merge stops at the last
// split that holds one of its cells; the sums and their order are those of the full loop.
template <int HD, class SegView = DecSegs>
__global__ void __launch_bounds__(HD) decode_merge_kernel(const float* part, int n_head, int gx, float* out, const float* gate_q,
                                                          uint16_t* gated16, const SegView segs) {
    pdl_launch_dependents();
    pdl_wait();
    const int h = blockIdx.x, row = blockIdx.y, d = threadIdx.x;   // row: of the launch, t: of its segment
    const int* row0 = seg_row0(segs);
    const int k = seg_of(row0, seg_n(segs), row), t = row - row0[k];
    const Range r = seg_range(segs, k);
    const float* p = part + ((int64_t) row * n_head + h) * gx * (HD + 2);
    const int64_t base = row_base_from(r, row_pos0(r));
    const int64_t chunks = (row_hi(r, t) + CHUNK - 1) / CHUNK - base;   // the row's chunks from the first split's
    const int used = (int) max((int64_t) 1, min((int64_t) gx, chunks));
    float m = kNeg;
    for (int b = 0; b < used; ++b) m = fmaxf(m, p[(int64_t) b * (HD + 2)]);
    float l = 0.0f, a = 0.0f;
    for (int b = 0; b < used; ++b) {
        const float* pb = p + (int64_t) b * (HD + 2);
        const float w = exp2f(pb[0] - m);
        l = fmaf(pb[1], w, l);
        a = fmaf(pb[2 + d], w, a);
    }
    const float o = a / l;
    const int64_t i = ((int64_t) row * n_head + h) * HD + d;
    if (out) out[i] = o;
    if (gated16) {   // gated by gate_q's row, or (no gate_q) the attention output alone, rounded to bf16 once
        const float v = gate_q ? o / (1.0f + expf(-gate_q[((int64_t) row * n_head + h) * 2 * HD + HD + d])) : o;
        gated16[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
    }
}

// the splits a row's chunks go to: from the capacity's chunks alone
int decode_splits(int64_t n_chunks) { return (int) std::max<int64_t>(1, std::min<int64_t>(kDecSplits, n_chunks)); }

}  // namespace
}  // namespace basalt::kernels
