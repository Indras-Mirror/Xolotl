// include/basalt/kernels/fp8_gemm.hpp - row-scaled E4M3 activations times row-scaled E4M3 weights on the FP8 tensor
// cores (W8A8): NInfer's TMA GEMM (Apache-2.0), shared by every model.  The device templates are in
// include/basalt/kernels/fp8_tma/fp8_gemm.cuh for callers that fuse their own epilogue; these entry points cover the plain
// projection.
//
// Layouts: activations x [tokens][k] E4M3 codes with one FP32 scale per token (x = codes * scale); weights w [rows][k]
// E4M3 codes with one BF16 scale per row; y[token][row] = (x[token] . w[row]) * x_scale[token] * w_scale[row].
// k a multiple of 128, rows a multiple of 64, every pointer 16-byte aligned.  Graph capture safe (the tensor maps are
// kernel arguments).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

struct Fp8A8Gemm {
    const std::uint8_t* x = nullptr;     ///< [tokens][k] E4M3
    const float* x_scales = nullptr;     ///< [tokens]
    const std::uint8_t* w = nullptr;     ///< [rows][k] E4M3
    const std::uint16_t* w_scales = nullptr;   ///< [rows] BF16
    int rows = 0, k = 0, tokens = 0;
};

/// Quantize `tokens` rows of k values to E4M3 codes with one FP32 scale per row (amax / 448; NInfer's
/// fp8_a8_quantize_kernel).  k a multiple of 512.
void fp8_a8_quantize_bf16(const std::uint16_t* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream);
void fp8_a8_quantize_f32(const float* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream);

/// y = the product above, BF16 [tokens][rows].
void fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream);
/// y = the product above, FP32 [tokens][rows].
void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream);

/// A SwiGLU gate|up product: w holds the gate rows then the up rows (g.rows = 2 * width); y[token][j] = BF16(silu(gate_j)
/// * up_j), [tokens][width].  NInfer's shared-expert gate (launch_shared_gate's A8 route).
void fp8_a8_swiglu_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream);
/// The shared expert's down product folded into the routed sum: y[token][row] = routed[token][row] + beta[token] *
/// product, FP32 [tokens][rows] (routed null: 0).  y may equal routed.  NInfer's launch_shared_down A8 route.
void fp8_a8_shared_down_f32(const Fp8A8Gemm& g, const float* beta, const float* routed, float* y, void* stream);

}  // namespace basalt::kernels
