// src/models/qwen4exp/kernels/qsa_dec_attn.cu - see include/xolotl/models/qwen4exp/kernels/qsa_dec_attn.hpp.
#include "xolotl/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_seg.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_q4.hpp"
#include "xolotl/kernels/kv_fp4.cuh"
#include "xolotl/models/qwen4exp/kernels/kv_q8.hpp"
#include "xolotl/kernels/packed_byte.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/kernels/q8_1_fm.cuh"
#include "kernels/cuda/fp4_cvt.cuh"   // e2m1x8_f16x2, nv4_scale_pair: the NVFP4 tile decode (this file builds for the arch-specific target)
#include "fwht256.cuh"   // fwht256_regs: the merge's un-rotation of a rotated pool
#include "smem_opt_in.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <type_traits>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include "xolotl/log.hpp"

// `ushort` comes from the POSIX sys/types.h where there is one; redeclaring the same type is harmless.
using ushort = unsigned short;

#include "xolotl/models/qwen4exp/shape.hpp"

namespace xolotl::kernels {
using models::qwen4exp::kFlash;
using models::qwen4exp::kMoe;
using models::qwen4exp::kMoeShape;
using models::qwen4exp::kA3b;
using models::qwen4exp::kA3bShape;
using models::qwen4exp::kShapeCount;
using models::qwen4exp::shape_index;
static_assert(kShapeCount == 3, "each shape runs a copy of this file's code below (its own or one of the same width) and has a case in each entry point");

// the code once for each width it holds: Flash-Next's copy is the code it always had
#define Q4_NS q4_flash
#define Q4_SHAPE kFlash
#include "qsa_dec_attn_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_moe
#define Q4_SHAPE kMoe
#include "qsa_dec_attn_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
// Qwen4-35B-A3B's query heads is Qwen4-MoE's: it runs that copy
static_assert(kA3b.heads == kMoe.heads, "the copy kA3bShape dispatches to has its query heads");

// the entry points, to the active shape's copy
bool qsa_dec_attn_supported(const QsaAttnPools& pools, const QsaShapes& s) {
    switch (shape_index()) {
        case kMoeShape: return q4_moe::qsa_dec_attn_supported(pools, s);
        case kA3bShape: return q4_moe::qsa_dec_attn_supported(pools, s);
        default: return q4_flash::qsa_dec_attn_supported(pools, s);
    }
}
void qsa_dec_attn(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream, const float* q_full, float* attn_gated, void* xq, void* merge_after, bool rotate_out) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::qsa_dec_attn(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq, merge_after, rotate_out); break;
        case kA3bShape: q4_moe::qsa_dec_attn(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq, merge_after, rotate_out); break;
        default: q4_flash::qsa_dec_attn(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq, merge_after, rotate_out);
    }
}
void qsa_dec_attn_seg(const float* q, const QsaSegTable& t, int mode, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream, const float* q_full, float* attn_gated, void* xq, bool rotate_out) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::qsa_dec_attn_seg(q, t, mode, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq, rotate_out); break;
        case kA3bShape: q4_moe::qsa_dec_attn_seg(q, t, mode, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq, rotate_out); break;
        default: q4_flash::qsa_dec_attn_seg(q, t, mode, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq, rotate_out);
    }
}

}  // namespace xolotl::kernels
