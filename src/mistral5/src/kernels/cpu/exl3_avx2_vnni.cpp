// src/kernels/cpu/exl3_avx2_vnni.cpp - exl3_avx2_rows.inc built for AVX-VNNI (`vpdpbusd` for bytesum and `vpdpwssd`
// for int16 dot-accumulate).  Bit-exact with rows_avx2_base; only called behind cpu_avxvnni_ok().
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"

#include <cstdlib>
#include <immintrin.h>

#define BASALT_EXL3_VNNI 1
#define BASALT_EXL3_EXPORT(name) name##_vnni
#include "exl3_avx2_rows.inc"
