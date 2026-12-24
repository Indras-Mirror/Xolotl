// src/models/qwen4exp/kernels/fused_gr.cu - see include/xolotl/models/qwen4exp/kernels/fused_gr.hpp.
#include "xolotl/models/qwen4exp/kernels/fused_gr.hpp"
#include "xolotl/kernels/bf16_bits.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include "smem_opt_in.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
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
static_assert(kShapeCount == 3, "each shape has its own copy of this file's code below and a case in each entry point");

// the code once for each shape: Flash-Next's copy is the code it always had, the others have their own widths
#define Q4_NS q4_flash
#define Q4_SHAPE kFlash
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_moe
#define Q4_SHAPE kMoe
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_a3b
#define Q4_SHAPE kA3b
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
// the 2048-wide shape's matrices are the pack's FP8 rows (read by hc_fp8, NInfer's FP8 mix chain, one token at a time)
// or its 8-bit copies (the copy of the body above)
static void a3b_fp8_read(const FusedGrArgs& a, void* stream) {
    HcFusedArgs h;
    h.T = 1;
    h.n_embd = 2048;
    h.R = a.R;
    h.R_out = a.R_out != nullptr ? a.R_out : const_cast<float*>(a.R);
    h.apply = a.apply;
    h.bo_prev = a.bo_prev;
    h.inj_prev = a.inj_prev;
    h.w_norm = a.w_norm;
    h.w_down = a.w_down;
    h.w_up = a.w_up;
    h.w_inject = a.w_inject;
    h.eps = a.eps;
    h.inject_out = a.inject_out;
    h.mixed = a.mixed;
    if (!hc_fp8_mix_read(h, stream)) {
        xolotl::log::error("xolotl", "fused_gr_read: the FP8 read refused its arguments");
        std::exit(1);
    }
}
static void a3b_read(const FusedGrArgs& a, void* stream) {
    if (hc_fp8_mix_has(a.w_down)) a3b_fp8_read(a, stream);
    else q4_a3b::fused_gr_read(a, stream);
}
static void a3b_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                           int stamp_i0) {
    if (n_tok <= 0 || !hc_fp8_mix_has(a[0].w_down)) return q4_a3b::fused_gr_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    for (int t = 0; t < n_tok; ++t) a3b_fp8_read(a[t], stream);
}

// the entry points, to the active shape's copy
void fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf, int stamp_i0) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::fused_gr_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0); break;
        case kA3bShape: a3b_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0); break;
        default: q4_flash::fused_gr_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    }
}
bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    switch (shape_index()) {
        case kMoeShape: return q4_moe::fused_gr_supported(n_embd, hc, hc_lr);
        case kA3bShape: return q4_a3b::fused_gr_supported(n_embd, hc, hc_lr);
        default: return q4_flash::fused_gr_supported(n_embd, hc, hc_lr);
    }
}
void fused_gr_read(const FusedGrArgs& a, void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::fused_gr_read(a, stream); break;
        case kA3bShape: a3b_read(a, stream); break;
        default: q4_flash::fused_gr_read(a, stream);
    }
}
int fused_gr_variant() {
    switch (shape_index()) {
        case kMoeShape: return q4_moe::fused_gr_variant();
        case kA3bShape: return q4_a3b::fused_gr_variant();
        default: return q4_flash::fused_gr_variant();
    }
}
void fused_gr_check() {
    switch (shape_index()) {
        case kMoeShape: q4_moe::fused_gr_check(); break;
        case kA3bShape: q4_a3b::fused_gr_check(); break;
        default: q4_flash::fused_gr_check();
    }
}

}  // namespace xolotl::kernels
