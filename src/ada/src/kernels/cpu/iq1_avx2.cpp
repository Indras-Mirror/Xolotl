// src/kernels/cpu/iq1_avx2.cpp - AVX-2 multi-token dot products for IQ1_S (19) and IQ1_M (29) expert rows
// (iq1_avx2_rows.inc) and runtime dispatch to the AVX-VNNI + BMI2 build when cpu_avxvnni_ok().
#include "xolotl/kernels/cpu/iq1_avx2.hpp"
#include "xolotl/kernels/cpu/expert_layout.hpp"

#include "xolotl/ggml/ggml.h"
#include "xolotl/platform/compiler.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "xolotl/ggml/ggml_common.h"

#include <immintrin.h>

#include <cstring>

#define XOLOTL_IQ1_VNNI 0
#define XOLOTL_IQ1_BMI2 0
#define XOLOTL_IQ1_EXPORT(name) name##_base
#include "iq1_avx2_rows.inc"

namespace xolotl::kernels::cpu {

bool iq1_256_supported(int type) noexcept { return type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M; }

bool iq1_256_fits(int n) noexcept { return n > 0 && n % QK_K == 0; }

void iq1_256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) iq1_256_rows_vnni(type, w, row_bytes, n, act, nt, out, r0, r1);
    else iq1_256_rows_base(type, w, row_bytes, n, act, nt, out, r0, r1);
}

}  // namespace xolotl::kernels::cpu
