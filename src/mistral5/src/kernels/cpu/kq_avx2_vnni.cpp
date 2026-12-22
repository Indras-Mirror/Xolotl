// src/kernels/cpu/kq_avx2_vnni.cpp - kq_avx2_rows.inc built with AVX-VNNI (`vpdpwssd` / `vpdpbusd`).
// Only called behind cpu_avxvnni_ok().
#include "basalt/kernels/cpu/kq_avx2.hpp"

#include "basalt/ggml/ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>
#include <vector>

#define BASALT_KQ_AVX2_VNNI 1
#define BASALT_KQ_EXPORT(name) name##_vnni
#include "kq_avx2_rows.inc"
