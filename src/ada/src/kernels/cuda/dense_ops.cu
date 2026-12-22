// src/kernels/cuda/dense_ops.cu - see include/xolotl/kernels/dense_ops.hpp.
#include "xolotl/kernels/dense_ops.hpp"
#include "xolotl/kernels/gqa_attn.hpp"
#include "xolotl/kernels/kv_cells.cuh"
#include "xolotl/kernels/kv_fp4.cuh"
#include "xolotl/kernels/pdl.hpp"
#define GGML_COMMON_DECL_CUDA
#include "xolotl/ggml/ggml_common.h"
#include "philox.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <type_traits>

#include <algorithm>
#include <cmath>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "dense_ops_common.cuh"
#include "dense_ops_rows.cuh"
#include "dense_ops_attn_prep.cuh"
#include "dense_ops_candidates.cuh"
#include "dense_ops_attn_gate.cuh"

namespace xolotl::kernels {

void rms_norm_rows(const float* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream,
                   int64_t ld_out) {
    if (rows <= 0) return;
    rms_norm_rows_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(x, w, out, cols, ld_out > 0 ? ld_out : cols, eps);
    check("rms_norm_rows");
}

void add_scaled(float* x, const float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0) return;
    launch_pdl(add_scaled_kernel, blocks_for(n), dim3(256), 0, (cudaStream_t) stream, x, y, scale, n);
    check("add_scaled");
}

void rms_norm_rows(const uint16_t* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0) return;
    rms_norm_rows_bf16_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), w, out,
                                                                                  cols, eps);
    check("rms_norm_rows");
}
void add_scaled(uint16_t* x, const float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0) return;
    launch_pdl(add_scaled_bf16_kernel, blocks_for(n), dim3(256), 0, (cudaStream_t) stream, reinterpret_cast<__nv_bfloat16*>(x), y,
               scale, n);
    check("add_scaled");
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_bf16_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(x, reinterpret_cast<__nv_bfloat16*>(y), n);
    check("to_bf16");
}
void to_f32(const uint16_t* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f32_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), y, n);
    check("to_f32");
}

void scale_values(float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0 || scale == nullptr) return;
    scale_values_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(y, scale, n);
    check("scale_values");
}

void swiglu_scaled(const float* g, const float* u, const float* sg, const float* su, float* h, int64_t rows,
                   int64_t width, int64_t ld_gu, void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_scaled_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, sg, su, h, rows, width,
               ld_gu);
    check("swiglu_scaled");
}

void swiglu_bf16(const float* g, const float* u, void* h, int64_t rows, int64_t width, int64_t ld_gu, void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_bf16_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, (uint16_t*) h, rows,
               width, ld_gu);
    check("swiglu_bf16");
}

void swiglu_clamped(const float* g, const float* u, float limit, float* h, int64_t rows, int64_t width, int64_t ld_gu,
                    void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_clamped_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, limit, h, rows,
               width, ld_gu);
    check("swiglu_clamped");
}

void bf16_rows_dot(const float* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K, void* stream, bool tiles) {
    if (T <= 0) return;
    if (K % 8 != 0) { xolotl::log::error("xolotl", "bf16_rows_dot: K %lld", (long long) K); std::exit(1); }
    if (tiles && N <= 64 && K >= 1024 && K % RT_KC == 0) {   // few outputs over a long K: a warp per 8 outputs, x staged once
        bf16_rows_dot_tiles_kernel<<<dim3((unsigned) ((T + RD_T - 1) / RD_T), (unsigned) ((N + 8 * RT_W - 1) / (8 * RT_W))), 32 * RT_W, 0,
                                     (cudaStream_t) stream>>>(x, w, y, T, N, K);
        check("bf16_rows_dot");
        return;
    }
    bf16_rows_dot_kernel<<<dim3((unsigned) ((T + RD_T - 1) / RD_T), (unsigned) ((N + RD_N - 1) / RD_N)), 32, 0,
                           (cudaStream_t) stream>>>(x, w, y, T, N, K);
    check("bf16_rows_dot");
}

void f32_rows_dot(const float* x, const float* w, float* y, int64_t T, int64_t N, int64_t K, void* stream) {
    if (T <= 0) return;
    if (K % FD_K != 0) { xolotl::log::error("xolotl", "f32_rows_dot: K %lld", (long long) K); std::exit(1); }
    if (K % 32 == 0 && (((uintptr_t) x | (uintptr_t) w) & 15) == 0) {
        if (T < 1024) {
            f32_rows_dot_cpasync_kernel<16, 32, 32, 3, 8, 8, 6>
                <<<dim3((unsigned) ((T + 15) / 16), (unsigned) ((N + 31) / 32)), 64, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        } else if (T < 3072) {
            f32_rows_dot_cpasync_kernel<32, 64, 32, 3, 8, 16, 3>
                <<<dim3((unsigned) ((T + 31) / 32), (unsigned) ((N + 63) / 64)), 128, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        } else {
            f32_rows_dot_cpasync_kernel<48, 64, 16, 4, 8, 16, 3>
                <<<dim3((unsigned) ((T + 47) / 48), (unsigned) ((N + 63) / 64)), 128, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        }
    } else {
        f32_rows_dot_kernel<<<dim3((unsigned) ((T + FD_T - 1) / FD_T), (unsigned) ((N + FD_N - 1) / FD_N)), 128, 0,
                              (cudaStream_t) stream>>>(x, w, y, T, N, K);
    }
    check("f32_rows_dot");
}

void gdn_gating_proj(const float* x, const uint16_t* w_ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                     int64_t T, int64_t HV, int64_t K, void* stream) {
    if (T <= 0) return;
#if XOLOTL_CUDA_CC >= 90
    if ((HV != 48 && HV != 32) || K % (32 * GP_AHEAD * GP_S) != 0) {
        xolotl::log::error("xolotl", "gdn_gating_proj: HV %lld K %lld", (long long) HV, (long long) K);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((T + GP_TT - 1) / GP_TT), 1, GP_S);
    if (HV == 32) gdn_gating_proj_kernel<float, 32><<<grid, 128, 0, (cudaStream_t) stream>>>(x, w_ab, dt, ssm_a, gate, beta, T, K);
    else gdn_gating_proj_kernel<float, 48><<<grid, 128, 0, (cudaStream_t) stream>>>(x, w_ab, dt, ssm_a, gate, beta, T, K);
#else
    if ((HV != 48 && HV != 32) || K % (32 * GP_AHEAD) != 0) {
        xolotl::log::error("xolotl", "gdn_gating_proj: HV %lld K %lld", (long long) HV, (long long) K);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((T + GP_TT - 1) / GP_TT));
    if (HV == 32) gdn_gating_proj_ada_kernel<float, 32><<<grid, 128, 0, (cudaStream_t) stream>>>(x, w_ab, dt, ssm_a, gate, beta, T, K);
    else gdn_gating_proj_ada_kernel<float, 48><<<grid, 128, 0, (cudaStream_t) stream>>>(x, w_ab, dt, ssm_a, gate, beta, T, K);
#endif
    check("gdn_gating_proj");
}
void gdn_gating_proj(const uint16_t* x, const uint16_t* w_ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                     int64_t T, int64_t HV, int64_t K, void* stream) {
    if (T <= 0) return;
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x);
#if XOLOTL_CUDA_CC >= 90
    if ((HV != 48 && HV != 32) || K % (32 * GP_AHEAD * GP_S) != 0) {
        xolotl::log::error("xolotl", "gdn_gating_proj: HV %lld K %lld", (long long) HV, (long long) K);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((T + GP_TT - 1) / GP_TT), 1, GP_S);
    if (HV == 32) gdn_gating_proj_kernel<__nv_bfloat16, 32><<<grid, 128, 0, (cudaStream_t) stream>>>(xb, w_ab, dt, ssm_a, gate, beta, T, K);
    else gdn_gating_proj_kernel<__nv_bfloat16, 48><<<grid, 128, 0, (cudaStream_t) stream>>>(xb, w_ab, dt, ssm_a, gate, beta, T, K);
#else
    if ((HV != 48 && HV != 32) || K % (32 * GP_AHEAD) != 0) {
        xolotl::log::error("xolotl", "gdn_gating_proj: HV %lld K %lld", (long long) HV, (long long) K);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((T + GP_TT - 1) / GP_TT));
    if (HV == 32) gdn_gating_proj_ada_kernel<__nv_bfloat16, 32><<<grid, 128, 0, (cudaStream_t) stream>>>(xb, w_ab, dt, ssm_a, gate, beta, T, K);
    else gdn_gating_proj_ada_kernel<__nv_bfloat16, 48><<<grid, 128, 0, (cudaStream_t) stream>>>(xb, w_ab, dt, ssm_a, gate, beta, T, K);
#endif
    check("gdn_gating_proj");
}

}  // namespace xolotl::kernels

#include "dense_ops_attn_prep_entry.cuh"
#include "dense_ops_candidates_entry.cuh"

namespace xolotl::kernels {

void attn_gate(const float* attn, const float* q_full, float* out, int64_t T, int n_head, void* stream) {
    const int64_t n = T * n_head * HD;
    if (n <= 0) return;
    attn_gate_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(attn, q_full, out, n, n_head);
    check("attn_gate");
}

void attn_gate_e4m3(const float* attn, const float* q_full, int64_t T, int n_head, uint8_t* codes, float* scales, void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        xolotl::log::error("xolotl", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<float><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(attn, q_full, n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_e4m3(const uint16_t* attn, const uint16_t* q_full, int64_t T, int n_head, uint8_t* codes, float* scales,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        xolotl::log::error("xolotl", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16, __nv_bfloat16><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(attn), reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_e4m3(const float* attn, const uint16_t* q_full, int64_t T, int n_head, uint8_t* codes, float* scales, void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        xolotl::log::error("xolotl", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        attn, reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_bf16(const uint16_t* attn, const uint16_t* q_full, int64_t T, int n_head, uint16_t* out, float* rowmax,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        xolotl::log::error("xolotl", "attn_gate_bf16: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16, __nv_bfloat16, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(attn), reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, nullptr,
        nullptr, reinterpret_cast<__nv_bfloat16*>(out), rowmax);
    check("attn_gate_bf16");
}
void attn_gate_bf16(const float* attn, const uint16_t* q_full, int64_t T, int n_head, uint16_t* out, float* rowmax,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        xolotl::log::error("xolotl", "attn_gate_bf16: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16, float, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        attn, reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, nullptr, nullptr,
        reinterpret_cast<__nv_bfloat16*>(out), rowmax);
    check("attn_gate_bf16");
}

// ---- q8_1 activations back to fp32 ------------------------------------------------------------------------------
// A projection that multiplies fp32 activations by BF16 rows needs the values the q8_1 paths multiply, not the mix's
// own fp32 output: dequantizing the blocks keeps a BF16-weight path comparable with a Q8_0 one bit for bit, at the
// cost of one pass over the rows.
__global__ void dequant_q8_1_rows_kernel(const block_q8_1* __restrict__ xq, float* __restrict__ out, long long n) {
    const long long i = (long long) blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= n) return;
    const block_q8_1* b = xq + (i >> 5);
    out[i] = __half2float(b->data.d) * (float) b->qs[i & 31];
}

void dequant_q8_1_rows(const void* xq, float* out, int64_t n, void* stream) {
    if (xq == nullptr || out == nullptr || n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    dequant_q8_1_rows_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const block_q8_1*>(xq), out, (long long) n);
    check("dequant_q8_1_rows");
}


}  // namespace xolotl::kernels
