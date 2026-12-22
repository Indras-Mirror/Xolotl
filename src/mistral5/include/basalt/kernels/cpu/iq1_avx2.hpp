// include/basalt/kernels/cpu/iq1_avx2.hpp - AVX-2 and AVX-VNNI multi-token dot products for IQ1_S (19) and IQ1_M (29)
// expert rows against Q8_K activations, bit-exact against ggml-cpu's AVX2 vec_dot for every token.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu {

/// IQ1_S (19) and IQ1_M (29).
bool iq1_256_supported(int ggml_type) noexcept;
/// True when row width n is a positive multiple of QK_K (256).
bool iq1_256_fits(int n) noexcept;
/// out[t][r] = w_r . a[t], rows [r0, r1); dispatches to the AVX-VNNI build when cpu_avxvnni_ok().
void iq1_256_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1);
/// Plain AVX-2 build (no AVX-VNNI, no BMI2).
void iq1_256_rows_base(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                       float* const* out, int r0, int r1);
/// AVX-VNNI + BMI2 build (caller must check cpu_avxvnni_ok()).
void iq1_256_rows_vnni(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                       float* const* out, int r0, int r1);

}  // namespace basalt::kernels::cpu
