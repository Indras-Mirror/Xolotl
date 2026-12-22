// src/kernels/cuda/dense_ops_attn_prep_entry.cuh - the entry points of dense_ops_attn_prep.cuh: the RoPE tables,
// attention query/key preparation and the dynamic convolution.
#pragma once

#include "dense_ops_attn_prep.cuh"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {

namespace {
// Each pair's inverse frequency and the magnitude correction, once on the host in double.  Unscaled: theta^(-2i/rot).
// Scaled: ggml's rope_yarn on the frequency instead of the angle (the angle is the position times it): the
// interpolated frequency freq_scale theta^(-2i/rot), blended toward the trained one by the ramp at pair i times
// ext_factor; cos and sin times mscale.
RopeSpec rope_tables(const RopeSpec& rope) {
    RopeSpec r = rope;
    const RopeScaling& sc = rope.scaling;
    if (sc.type == RopeScalingType::None) {
        for (int i = 0; i < rope.rot / 2; ++i) r.inv_freq[i] = (float) std::pow((double) rope.theta, -2.0 * (double) i / (double) rope.rot);
        return r;
    }
    const double fs = sc.freq_scale();
    double cd[2];
    sc.corr_dims(rope.rot, cd);
    for (int i = 0; i < rope.rot / 2; ++i) {
        const double extrap = std::pow((double) rope.theta, -2.0 * (double) i / (double) rope.rot);
        const double mix = sc.ext_factor != 0 ? (double) rope_yarn_ramp((float) cd[0], (float) cd[1], i) * sc.ext_factor : 0.0;
        r.inv_freq[i] = (float) (fs * extrap * (1.0 - mix) + extrap * mix);
    }
    r.mscale = (float) sc.mscale();
    return r;
}
}  // namespace

void attn_qk_prepare(const float* q_full, const float* k, const float* v, const float* q_norm, const float* k_norm,
                     float eps, const RopeSpec& rope, const int32_t* pos, int64_t T, int n_head, int n_kv,
                     float* q_out, uint16_t* k_cache, uint16_t* v_cache, int64_t cell0, void* stream, int hd, bool gated,
                     int64_t cap, const int32_t* cell0_dev, KvInt8 q8, KvFar far_kv) {
    if (T <= 0) return;
    if (rope.rot <= 0 || rope.rot > hd || rope.rot % 2 || (hd != 128 && hd != 256)) {
        basalt::log::error("basalt", "attn_qk_prepare: a rotary width of %d in %d-wide heads", rope.rot, hd);
        std::exit(1);
    }
    const dim3 grid((unsigned) T, (unsigned) (n_head + n_kv));
    const int qs = gated ? 2 * hd : hd;
    const RopeSpec r = rope_tables(rope);
    if (hd == 256)
        launch_pdl(attn_qk_prepare_kernel<256>, grid, dim3(256), 0, (cudaStream_t) stream, q_full, k, v, q_norm, k_norm, eps, r,
                   pos, n_head, n_kv, q_out, (__half*) k_cache, (__half*) v_cache, cell0, qs, cap, cell0_dev, q8, far_kv,
                   NoPrepSegs{});
    else
        launch_pdl(attn_qk_prepare_kernel<128>, grid, dim3(128), 0, (cudaStream_t) stream, q_full, k, v, q_norm, k_norm, eps, r,
                   pos, n_head, n_kv, q_out, (__half*) k_cache, (__half*) v_cache, cell0, qs, cap, cell0_dev, q8, far_kv,
                   NoPrepSegs{});
    check("attn_qk_prepare");
}

void attn_qk_prepare_segs_dev(const float* q_full, const float* k, const float* v, const float* q_norm, const float* k_norm,
                              float eps, const RopeSpec& rope, const int32_t* pos, int rows, int n_head, int n_kv,
                              float* q_out, const AttnBatchMeta* meta, const AttnSegKv* kv, int kv_stride, void* stream) {
    if (rows <= 0 || !meta || !kv || kv_stride < 1 || rope.rot <= 0 || rope.rot > 256 || rope.rot % 2) {
        basalt::log::error("basalt", "attn_qk_prepare_segs_dev: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) rows, (unsigned) (n_head + n_kv));
    const RopeSpec r = rope_tables(rope);
    const DevPrepSegs segs{meta, kv, kv_stride};
    launch_pdl(attn_qk_prepare_kernel<256, float, float, DevPrepSegs>, grid, dim3(256), 0, (cudaStream_t) stream, q_full, k, v,
               q_norm, k_norm, eps, r, pos, n_head, n_kv, q_out, (__half*) nullptr, (__half*) nullptr, (int64_t) 0, 512,
               (int64_t) 0, (const int32_t*) nullptr, KvInt8{}, KvFar{}, segs);
    check("attn_qk_prepare_segs_dev");
}

void attn_qk_prepare_segs(const float* q_full, const float* k, const float* v, const float* q_norm, const float* k_norm,
                          float eps, const RopeSpec& rope, const int32_t* pos, int n_head, int n_kv, float* q_out,
                          const PrepSegs& segs, void* stream, int hd, bool gated, int64_t cap) {
    if (segs.n < 1 || segs.n > kWindowSegsMax || segs.row0[segs.n] <= 0 || rope.rot <= 0 || rope.rot > hd || rope.rot % 2 ||
        (hd != 128 && hd != 256)) {
        basalt::log::error("basalt", "attn_qk_prepare_segs: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) segs.row0[segs.n], (unsigned) (n_head + n_kv));
    const RopeSpec r = rope_tables(rope);
    const int qs = gated ? 2 * hd : hd;
    if (hd == 256)
        launch_pdl(attn_qk_prepare_kernel<256, float, float, PrepSegs>, grid, dim3(256), 0, (cudaStream_t) stream, q_full, k, v,
                   q_norm, k_norm, eps, r, pos, n_head, n_kv, q_out, (__half*) nullptr, (__half*) nullptr, (int64_t) 0, qs, cap,
                   (const int32_t*) nullptr, KvInt8{}, KvFar{}, segs);
    else
        launch_pdl(attn_qk_prepare_kernel<128, float, float, PrepSegs>, grid, dim3(128), 0, (cudaStream_t) stream, q_full, k, v,
                   q_norm, k_norm, eps, r, pos, n_head, n_kv, q_out, (__half*) nullptr, (__half*) nullptr, (int64_t) 0, qs, cap,
                   (const int32_t*) nullptr, KvInt8{}, KvFar{}, segs);
    check("attn_qk_prepare_segs");
}

void attn_qk_prepare_bf16(const uint16_t* q_full, const uint16_t* k, const uint16_t* v, const float* q_norm, const float* k_norm,
                          float eps, const RopeSpec& rope, const int32_t* pos, int64_t T, int n_head, int n_kv, uint16_t* q_out,
                          int64_t cell0, void* stream, KvInt8 q8, uint16_t* k_cache, uint16_t* v_cache, KvFar far_kv) {
    if (T <= 0) return;
    if (rope.rot <= 0 || rope.rot > 256 || rope.rot % 2) {
        basalt::log::error("basalt", "attn_qk_prepare_bf16: a rotary width of %d", rope.rot);
        std::exit(1);
    }
    const dim3 grid((unsigned) T, (unsigned) (n_head + n_kv));
    const RopeSpec r = rope_tables(rope);
    const __nv_bfloat16* qf = reinterpret_cast<const __nv_bfloat16*>(q_full);
    const __nv_bfloat16* kk = reinterpret_cast<const __nv_bfloat16*>(k);
    const __nv_bfloat16* vv = reinterpret_cast<const __nv_bfloat16*>(v);
    launch_pdl(attn_qk_prepare_kernel<256, __nv_bfloat16, __nv_bfloat16>, grid, dim3(256), 0, (cudaStream_t) stream, qf, kk, vv,
               q_norm, k_norm, eps, r, pos, n_head, n_kv, reinterpret_cast<__nv_bfloat16*>(q_out), (__half*) k_cache, (__half*) v_cache, cell0, 512, (int64_t) 0,
               (const int32_t*) nullptr, q8, far_kv, NoPrepSegs{});
    check("attn_qk_prepare_bf16");
}

void dyn_conv2(const float* x, const float* dyn, int64_t ld_dyn, const float* base, float* out, int64_t T, int64_t H,
               int group, void* stream, const WindowSegs* segs) {
    if (T <= 0) return;
    launch_pdl(dyn_conv2_kernel<0>, blocks_for(T * H), dim3(256), 0, (cudaStream_t) stream, x, dyn, ld_dyn, base, out,
               (uint16_t*) nullptr, T, H, group, segs ? *segs : WindowSegs{});
    check("dyn_conv2");
}

void dyn_conv2_add(const float* x, const float* dyn, int64_t ld_dyn, const float* base, float* out, int64_t T, int64_t H,
                   int group, void* stream, const WindowSegs* segs) {
    if (T <= 0) return;
    launch_pdl(dyn_conv2_kernel<1>, blocks_for(T * H), dim3(256), 0, (cudaStream_t) stream, x, dyn, ld_dyn, base, out,
               (uint16_t*) nullptr, T, H, group, segs ? *segs : WindowSegs{});
    check("dyn_conv2_add");
}

void dyn_conv2_bf16(const float* x, const float* dyn, int64_t ld_dyn, const float* base, void* out, int64_t T, int64_t H,
                    int group, void* stream, const WindowSegs* segs) {
    if (T <= 0) return;
    launch_pdl(dyn_conv2_kernel<2>, blocks_for(T * H), dim3(256), 0, (cudaStream_t) stream, x, dyn, ld_dyn, base,
               (float*) nullptr, (uint16_t*) out, T, H, group, segs ? *segs : WindowSegs{});
    check("dyn_conv2_bf16");
}

}  // namespace basalt::kernels
