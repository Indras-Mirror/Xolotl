// src/kernels/cpu/iq1_avx2_vnni.cpp - iq1_avx2_rows.inc built for AVX-VNNI + BMI2 (vpdpbusd + pdep grid index).
// Only called behind cpu_avxvnni_ok().
#include "basalt/kernels/cpu/iq1_avx2.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/platform/compiler.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cstring>

#define BASALT_IQ1_VNNI 1
#define BASALT_IQ1_BMI2 1
#define BASALT_IQ1_EXPORT(name) name##_vnni
#include "iq1_avx2_rows.inc"
