// src/models/mistral5/kernels/q8_1_put.cuh - a q8_1 code written from a warp of 32 consecutive values, the bits of
// xolotl::kernels::native_quantize_q8_1: the glue kernels that feed a product leave its codes beside their output.
#pragma once

#include "xolotl/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>

#include <cstdint>

namespace xolotl::models::mistral5 {

struct Q81 {   // a q8_1 block, as native_quantize_q8_1 writes it
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "q8_1 block");

/// Value i of a q8_1 row set from the warp's lanes, lane l holding value i - i % 32 + l (every lane calls it).
__device__ __forceinline__ void q8_1_put(float xi, Q81* y, int64_t i) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = xolotl::kernels::q8_1_finite(amax / 127.0f);
    y[i / 32].qs[i % 32] = xolotl::kernels::q8_1_quant(xi, d, amax);
    if (i % 32 == 0) y[i / 32].ds = xolotl::kernels::q8_1_ds(d, sum);
}

}  // namespace xolotl::models::mistral5
