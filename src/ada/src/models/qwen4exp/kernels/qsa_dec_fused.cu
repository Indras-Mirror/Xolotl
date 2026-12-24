// src/models/qwen4exp/kernels/qsa_dec_fused.cu - see include/xolotl/models/qwen4exp/kernels/qsa_dec_fused.hpp.
//
// Built with --use_fast_math like native_qsa.cu, native_rope.cu and native_qsa_indexer.cu, whose expressions this
// repeats; the INT8 append (kv_q8.cu, built without it) uses explicit IEEE instructions.
#include "xolotl/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_seg.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/kernels/f16_bits.hpp"
#include "xolotl/kernels/q8_1_finite.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_q4.hpp"
#include "xolotl/kernels/kv_fp4.cuh"
#include "xolotl/kernels/kv_k8v5.cuh"
#include "xolotl/models/qwen4exp/kernels/kv_q8.hpp"
#include "xolotl/models/qwen4exp/kernels/mrope.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "xolotl/log.hpp"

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
#include "qsa_dec_fused_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_moe
#define Q4_SHAPE kMoe
#include "qsa_dec_fused_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
// Qwen4-35B-A3B's indexer width is Flash-Next's: it runs that copy
static_assert(kA3b.idx_dim == kFlash.idx_dim, "the copy kA3bShape dispatches to has its indexer width");

// the entry points, to the active shape's copy
bool qsa_dec_fused_supported(const QsaShapes& s) {
    switch (shape_index()) {
        case kMoeShape: return q4_moe::qsa_dec_fused_supported(s);
        case kA3bShape: return q4_flash::qsa_dec_fused_supported(s);
        default: return q4_flash::qsa_dec_fused_supported(s);
    }
}
void qsa_dec_kv_post(const QsaDecKvPost& a, int n, const QsaShapes& s, const RopeScaling& scaling, void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::qsa_dec_kv_post(a, n, s, scaling, stream); break;
        case kA3bShape: q4_flash::qsa_dec_kv_post(a, n, s, scaling, stream); break;
        default: q4_flash::qsa_dec_kv_post(a, n, s, scaling, stream);
    }
}
void qsa_dec_kv_post_seg(const QsaDecKvPost& a, const QsaSegTable& t, int n, const QsaShapes& s, const RopeScaling& scaling, bool int8, void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::qsa_dec_kv_post_seg(a, t, n, s, scaling, int8, stream); break;
        case kA3bShape: q4_flash::qsa_dec_kv_post_seg(a, t, n, s, scaling, int8, stream); break;
        default: q4_flash::qsa_dec_kv_post_seg(a, t, n, s, scaling, int8, stream);
    }
}
void qsa_dec_q_post(const QsaDecQPost& a, int n, const QsaShapes& s, const RopeScaling& scaling, void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::qsa_dec_q_post(a, n, s, scaling, stream); break;
        case kA3bShape: q4_flash::qsa_dec_q_post(a, n, s, scaling, stream); break;
        default: q4_flash::qsa_dec_q_post(a, n, s, scaling, stream);
    }
}
void qsa_dec_idx_post(const QsaDecKvPost& k, const QsaDecQPost& q, int n, const QsaShapes& s, const RopeScaling& scaling,
                      void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::qsa_dec_idx_post(k, q, n, s, scaling, stream); break;
        case kA3bShape: q4_flash::qsa_dec_idx_post(k, q, n, s, scaling, stream); break;
        default: q4_flash::qsa_dec_idx_post(k, q, n, s, scaling, stream);
    }
}

}  // namespace xolotl::kernels
