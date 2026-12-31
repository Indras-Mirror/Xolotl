// src/models/qwen4exp/prefill/kernels.cu - see include/xolotl/models/qwen4exp/prefill/kernels.hpp.
#include "xolotl/models/qwen4exp/prefill/kernels.hpp"
#include "xolotl/models/qwen4exp/kernels/mrope.hpp"
#include "xolotl/models/qwen4exp/kernels/router_top10.hpp"
#include "xolotl/prefill/i8_gemm.hpp"
#include "xolotl/prefill/i8_rows.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "xolotl/kernels/e4m3_sm86.cuh"
#include "xolotl/log.hpp"
#include "xolotl/prefill/i8_rows.cuh"
#include "xolotl/kernels/gdn_prompt.hpp"
#include "xolotl/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "xolotl/prefill/moe_fp4.hpp"

#include "xolotl/models/qwen4exp/shape.hpp"
#include "xolotl/kernels/f16_bits.hpp"
#include "xolotl/kernels/q8_1_finite.hpp"

namespace xolotl::prefill {
static thread_local bool g_r_f32 = false;   // a run and its launches are one thread's
bool r_f32() {
    return g_r_f32;
}
void set_r_f32(bool on) { g_r_f32 = on; }
using models::qwen4exp::kFlash;
using models::qwen4exp::kMoe;
using models::qwen4exp::kMoeShape;
using models::qwen4exp::kA3b;
using models::qwen4exp::kA3bShape;
using models::qwen4exp::kShapeCount;
using models::qwen4exp::shape_index;
static_assert(kShapeCount == 3, "each shape has its own copy of this file's code below and a case in each entry point");

// the kernels, once for each shape: Flash-Next's copy is the code it always had, the others have their own widths
#define Q4_NS prefill_flash
#define Q4_SHAPE kFlash
#include "kernels_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS prefill_moe
#define Q4_SHAPE kMoe
#include "kernels_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS prefill_a3b
#define Q4_SHAPE kA3b
#include "kernels_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

// the entry points, to the active shape's copy
void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size, uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, void* stream, const xolotl::kernels::KvHostPools* host, const xolotl::kernels::KvHostPools* stage) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage); break;
        case kA3bShape: prefill_a3b::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage); break;
        default: prefill_flash::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage);
    }
}
void kv_append(const uint16_t* K, const uint16_t* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size, uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, void* stream, const xolotl::kernels::KvHostPools* host, const xolotl::kernels::KvHostPools* stage) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage); break;
        case kA3bShape: prefill_a3b::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage); break;
        default: prefill_flash::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage);
    }
}
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::to_f16(x, y, n, stream); break;
        case kA3bShape: prefill_a3b::to_f16(x, y, n, stream); break;
        default: prefill_flash::to_f16(x, y, n, stream);
    }
}
void round_f16(const float* x, float* y, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::round_f16(x, y, n, stream); break;
        case kA3bShape: prefill_a3b::round_f16(x, y, n, stream); break;
        default: prefill_flash::round_f16(x, y, n, stream);
    }
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::to_bf16(x, y, n, stream, ylo); break;
        case kA3bShape: prefill_a3b::to_bf16(x, y, n, stream, ylo); break;
        default: prefill_flash::to_bf16(x, y, n, stream, ylo);
    }
}
void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_norm(R, w_norm, eps, xn, xn16, T, stream, xn16_lo); break;
        case kA3bShape: prefill_a3b::gr_norm(R, w_norm, eps, xn, xn16, T, stream, xn16_lo); break;
        default: prefill_flash::gr_norm(R, w_norm, eps, xn, xn16, T, stream, xn16_lo);
    }
}
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_norm_rs(R, w_norm, eps, rs, xn16, T, stream, xn16_lo); break;
        case kA3bShape: prefill_a3b::gr_norm_rs(R, w_norm, eps, rs, xn16, T, stream, xn16_lo); break;
        default: prefill_flash::gr_norm_rs(R, w_norm, eps, rs, xn16, T, stream, xn16_lo);
    }
}
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); break;
        case kA3bShape: prefill_a3b::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); break;
        default: prefill_flash::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    }
}
bool gr_up_mix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    switch (shape_index()) {
        case kMoeShape: return prefill_moe::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
        case kA3bShape: return prefill_a3b::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
        default: return prefill_flash::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    }
}
void gr_up_mix_q(const float* lo, int8_t* lq, float* ls, const int8_t* wq, const float* ws, const uint16_t* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_up_mix_q(lo, lq, ls, wq, ws, R, rs, w_norm, mixed, mixed16, mixed_h, T, stream); break;
        case kA3bShape: prefill_a3b::gr_up_mix_q(lo, lq, ls, wq, ws, R, rs, w_norm, mixed, mixed16, mixed_h, T, stream); break;
        default: prefill_flash::gr_up_mix_q(lo, lq, ls, wq, ws, R, rs, w_norm, mixed, mixed16, mixed_h, T, stream);
    }
}
void hc_read(uint16_t* R, const uint16_t* bo, float* inj, const float* w_norm, const uint16_t* w_inj, float eps, float* rs, uint16_t* xn16, int8_t* xq, float* xs, int64_t T, void* stream, const HcCombine* cb) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::hc_read(R, bo, inj, w_norm, w_inj, eps, rs, xn16, xq, xs, T, stream, cb); break;
        case kA3bShape: prefill_a3b::hc_read(R, bo, inj, w_norm, w_inj, eps, rs, xn16, xq, xs, T, stream, cb); break;
        default: prefill_flash::hc_read(R, bo, inj, w_norm, w_inj, eps, rs, xn16, xq, xs, T, stream, cb);
    }
}
// the FP8 forms: the 2048-wide shape's (its packs' hc_fp8 section)
void gr_up_mix_f8(const float* lo, uint8_t* lq, float* ls, const uint8_t* wq, const uint16_t* ws, const uint16_t* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    prefill_a3b::gr_up_mix_f8(lo, lq, ls, wq, ws, R, rs, w_norm, mixed, mixed16, mixed_h, T, stream);
}
void hc_read_f8(uint16_t* R, const uint16_t* bo, float* inj, const float* w_norm, const uint16_t* w_inj, float eps, float* rs, uint8_t* xq, float* xs, int64_t T, void* stream, const HcCombine* cb) {
    prefill_a3b::hc_read_f8(R, bo, inj, w_norm, w_inj, eps, rs, xq, xs, T, stream, cb);
}
void r_widen(uint16_t* R, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::r_widen(R, n, stream); break;
        case kA3bShape: prefill_a3b::r_widen(R, n, stream); break;
        default: prefill_flash::r_widen(R, n, stream);
    }
}
void r_narrow(uint16_t* R, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::r_narrow(R, n, stream); break;
        case kA3bShape: prefill_a3b::r_narrow(R, n, stream); break;
        default: prefill_flash::r_narrow(R, n, stream);
    }
}
void gr_mix_r(const uint16_t* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); break;
        case kA3bShape: prefill_a3b::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); break;
        default: prefill_flash::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    }
}
bool gr_up_mix(const uint16_t* lo16, const uint16_t* w_up, const uint16_t* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    switch (shape_index()) {
        case kMoeShape: return prefill_moe::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
        case kA3bShape: return prefill_a3b::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
        default: return prefill_flash::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    }
}
namespace {
__global__ void h_to_f_kernel(const uint16_t* __restrict__ x, float* __restrict__ y, int64_t n) {
    const int64_t i = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i + 8 <= n) {
        const uint4 u = *reinterpret_cast<const uint4*>(x + i);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        float f[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w[q]));
            f[2 * q] = v.x; f[2 * q + 1] = v.y;
        }
        *reinterpret_cast<float4*>(y + i) = make_float4(f[0], f[1], f[2], f[3]);
        *reinterpret_cast<float4*>(y + i + 4) = make_float4(f[4], f[5], f[6], f[7]);
    } else {
        for (int64_t j = i; j < n; ++j) y[j] = __half2float(__ushort_as_half(x[j]));
    }
}
}  // namespace
void h_to_f(const uint16_t* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    h_to_f_kernel<<<(unsigned) ((n + 8 * 256 - 1) / (8 * 256)), 256, 0, (cudaStream_t) stream>>>(x, y, n);
}
void warm_prompt_kernels() {

    cudaFuncAttributes a;
    (void) cudaFuncGetAttributes(&a, prefill_a3b::gr_broadcast_kernel<uint16_t>);   // this file's kernels, every shape's copy
    (void) cudaGetLastError();
    xolotl::kernels::gdn_prompt_warm();
    xolotl::kernels::native_qsa_indexer_warm();
    xolotl::kernels::qsa_prompt_union_warm();
    fp4::warm();
}
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_silu(lo, lo16, T, stream, lo16_lo); break;
        case kA3bShape: prefill_a3b::gr_silu(lo, lo16, T, stream, lo16_lo); break;
        default: prefill_flash::gr_silu(lo, lo16, T, stream, lo16_lo);
    }
}
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_mix(xn, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); break;
        case kA3bShape: prefill_a3b::gr_mix(xn, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); break;
        default: prefill_flash::gr_mix(xn, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    }
}
void gr_write(uint16_t* R, const uint16_t* bo, const float* inj, int64_t T, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_write(R, bo, inj, T, stream); break;
        case kA3bShape: prefill_a3b::gr_write(R, bo, inj, T, stream); break;
        default: prefill_flash::gr_write(R, bo, inj, T, stream);
    }
}
void gr_broadcast(const float* e, uint16_t* R, int64_t T, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_broadcast(e, R, T, stream); break;
        case kA3bShape: prefill_a3b::gr_broadcast(e, R, T, stream); break;
        default: prefill_flash::gr_broadcast(e, R, T, stream);
    }
}
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, int64_t k, void* stream, bool norm) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::route(logits, ids, weights, T, n_expert, k, stream, norm); break;
        case kA3bShape: prefill_a3b::route(logits, ids, weights, T, n_expert, k, stream, norm); break;
        default: prefill_flash::route(logits, ids, weights, T, n_expert, k, stream, norm);
    }
}
void route_count(const int32_t* ids, int64_t n, uint32_t* hist, int n_expert, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::route_count(ids, n, hist, n_expert, stream); break;
        case kA3bShape: prefill_a3b::route_count(ids, n, hist, n_expert, stream); break;
        default: prefill_flash::route_count(ids, n, hist, n_expert, stream);
    }
}
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::blob_dequant(blob, gu16, down16, stream); break;
        case kA3bShape: prefill_a3b::blob_dequant(blob, gu16, down16, stream); break;
        default: prefill_flash::blob_dequant(blob, gu16, down16, stream);
    }
}
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::blob_dequant_f16(blob, gu16, down16, stream); break;
        case kA3bShape: prefill_a3b::blob_dequant_f16(blob, gu16, down16, stream); break;
        default: prefill_flash::blob_dequant_f16(blob, gu16, down16, stream);
    }
}
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::swiglu_interleaved(gu, h16, n, stream); break;
        case kA3bShape: prefill_a3b::swiglu_interleaved(gu, h16, n, stream); break;
        default: prefill_flash::swiglu_interleaved(gu, h16, n, stream);
    }
}
void swiglu_pair_i8(const uint16_t* g, const uint16_t* u, void* plane, int64_t n, void* stream, int64_t width) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::swiglu_pair_i8(g, u, plane, n, stream, width); break;
        case kA3bShape: prefill_a3b::swiglu_pair_i8(g, u, plane, n, stream, width); break;
        default: prefill_flash::swiglu_pair_i8(g, u, plane, n, stream, width);
    }
}
void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::copy_f32_wide(dst, src, n, stream); break;
        case kA3bShape: prefill_a3b::copy_f32_wide(dst, src, n, stream); break;
        default: prefill_flash::copy_f32_wide(dst, src, n, stream);
    }
}
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::copy_i32(dst, src, n, stream); break;
        case kA3bShape: prefill_a3b::copy_i32(dst, src, n, stream); break;
        default: prefill_flash::copy_i32(dst, src, n, stream);
    }
}
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gather_rows16(x16, src, dst16, n, width, stream); break;
        case kA3bShape: prefill_a3b::gather_rows16(x16, src, dst16, n, width, stream); break;
        default: prefill_flash::gather_rows16(x16, src, dst16, n, width, stream);
    }
}
void moe_combine(const float* Dm, const int32_t* slot, const float* w, const uint16_t* shared, const float* sg, uint16_t* bo, int64_t T, int64_t k, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::moe_combine(Dm, slot, w, shared, sg, bo, T, k, stream); break;
        case kA3bShape: prefill_a3b::moe_combine(Dm, slot, w, shared, sg, bo, T, k, stream); break;
        default: prefill_flash::moe_combine(Dm, slot, w, shared, sg, bo, T, k, stream);
    }
}
void moe_combine16(const uint16_t* Dm, const int32_t* slot, const float* w, const uint16_t* shared, const float* sg, uint16_t* bo, int64_t T, int64_t k, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::moe_combine16(Dm, slot, w, shared, sg, bo, T, k, stream); break;
        case kA3bShape: prefill_a3b::moe_combine16(Dm, slot, w, shared, sg, bo, T, k, stream); break;
        default: prefill_flash::moe_combine16(Dm, slot, w, shared, sg, bo, T, k, stream);
    }
}
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::rms_rows(x, w, rows, cols, ld, eps, stream); break;
        case kA3bShape: prefill_a3b::rms_rows(x, w, rows, cols, ld, eps, stream); break;
        default: prefill_flash::rms_rows(x, w, rows, cols, ld, eps, stream);
    }
}
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0, const xolotl::kernels::RopeScaling& scaling, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::rope(x, T, heads, dim, ld, pos0, scaling, stream); break;
        case kA3bShape: prefill_a3b::rope(x, T, heads, dim, ld, pos0, scaling, stream); break;
        default: prefill_flash::rope(x, T, heads, dim, ld, pos0, scaling, stream);
    }
}
void norm_rope(const float* src, int64_t s_ld, int64_t s_hs, float* dst, int64_t d_ld, int64_t d_hs, const float* w,
               int64_t T, int64_t heads, int64_t dim, float eps, int64_t pos0, const xolotl::kernels::RopeScaling& scaling,
               void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::norm_rope(src, s_ld, s_hs, dst, d_ld, d_hs, w, T, heads, dim, eps, pos0, scaling, stream); break;
        case kA3bShape: prefill_a3b::norm_rope(src, s_ld, s_hs, dst, d_ld, d_hs, w, T, heads, dim, eps, pos0, scaling, stream); break;
        default: prefill_flash::norm_rope(src, s_ld, s_hs, dst, d_ld, d_hs, w, T, heads, dim, eps, pos0, scaling, stream);
    }
}
void norm_rope(const uint16_t* src, int64_t s_ld, int64_t s_hs, uint16_t* dst, int64_t d_ld, int64_t d_hs, const float* w,
               int64_t T, int64_t heads, int64_t dim, float eps, int64_t pos0, const xolotl::kernels::RopeScaling& scaling,
               void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::norm_rope(src, s_ld, s_hs, dst, d_ld, d_hs, w, T, heads, dim, eps, pos0, scaling, stream); break;
        case kA3bShape: prefill_a3b::norm_rope(src, s_ld, s_hs, dst, d_ld, d_hs, w, T, heads, dim, eps, pos0, scaling, stream); break;
        default: prefill_flash::norm_rope(src, s_ld, s_hs, dst, d_ld, d_hs, w, T, heads, dim, eps, pos0, scaling, stream);
    }
}
void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::split_q(q_full, q, T, stream); break;
        case kA3bShape: prefill_a3b::split_q(q_full, q, T, stream); break;
        default: prefill_flash::split_q(q_full, q, T, stream);
    }
}
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gate_attn(attn, q_full, out16, T, stream); break;
        case kA3bShape: prefill_a3b::gate_attn(attn, q_full, out16, T, stream); break;
        default: prefill_flash::gate_attn(attn, q_full, out16, T, stream);
    }
}

}  // namespace xolotl::prefill
