// src/kernels/cpu/stq_pair_avx2_vnni.cpp - stq_pair_avx2.cpp built for AVX-VNNI (`vpdpwssd` fuses `vpmaddwd + vpaddd`).
// Bit-exact with the base AVX2 kernel (quarter-wise int32 accumulation never saturates). Only called behind cpu_avxvnni_ok().
#define BASALT_STQ_VNNI 1
#include "stq_pair_avx2.cpp"
