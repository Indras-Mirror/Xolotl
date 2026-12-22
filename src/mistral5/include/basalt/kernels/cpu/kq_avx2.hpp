// include/basalt/kernels/cpu/kq_avx2.hpp - AVX-2 and AVX-VNNI multi-token dot products for K-quant, Q5_0, Q5_1, and
// Q8_0 expert rows, bit-exact against ggml-cpu's vec_dot for every token.  See src/kernels/cpu/kq_avx2.cpp and
// src/kernels/cpu/kq_avx2_vnni.cpp.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu {

/// Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14), Q5_0 (6), Q5_1 (7), Q8_0 (8).
bool kq256_supported(int ggml_type) noexcept;
/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1); gate rows at blob, up rows at blob + up_off.
/// Dispatches to the AVX-VNNI build when cpu_avxvnni_ok().
void kq256_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1);
/// out[t][r] = w_r . a[t], rows [r0, r1). Dispatches to the AVX-VNNI build when cpu_avxvnni_ok().
void kq256_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1);

/// Explicit ISA rungs (`_base`: AVX-2; `_vnni`: AVX-VNNI, caller must check cpu_avxvnni_ok()).
void kq256_gu_rows_base(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                        int nt, float* const* ff, int r0, int r1);
void kq256_gu_rows_vnni(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                        int nt, float* const* ff, int r0, int r1);
void kq256_rows_base(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                     float* const* out, int r0, int r1);
void kq256_rows_vnni(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                     float* const* out, int r0, int r1);

/// The same for `nt` <= 8 tokens (x: nt rows of cols, cols % 8 == 0), out[t * rows + r].
void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out);

}  // namespace basalt::kernels::cpu
