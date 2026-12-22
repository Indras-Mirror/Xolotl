// include/basalt/kernels/q8_1_finite.hpp - the q8_1 activation block's scale and sum, kept finite.
//
// A q8_1 block stores its scale d = amax / 127 and the sum of its 32 raw activations as fp16. A sum past 65504 (one
// massive-activation dimension among 32 values is enough) rounds to inf, and d does past amax = 8.3M; the dot
// products then read inf * 0 = NaN, and a NaN in the residual ends as one token repeated.
// Clamped to the largest finite half, such a block gives an approximate product instead of NaN, and the values are held to the int8 range they then exceed. Every block that was finite before is stored bit for
// bit as before: values in (65504, 65520) round to 65504 anyway, and a finite block's |x / d| is at most 127. A NaN
// stays NaN (the comparisons are false for it), so DBG_NAN still sees one.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

#include "basalt/kernels/f16_bits.hpp"

namespace basalt::kernels {

constexpr float kHalfMax = 65504.0f;

__device__ __forceinline__ float q8_1_finite(const float v) {
    return fabsf(v) > kHalfMax ? copysignf(kHalfMax, v) : v;
}

/// The INT8 KV group's quantization arithmetic, shared by every writer (kv_q8.cu's append, the prefill append and the
/// fused decode writer): the scale is held to the finite half range, and the code cap keeps every dequantized value a
/// reader forms inside it. __fdiv_rn pins the two divisions, so the bits are the same in a fast-math translation unit.
struct q8_group {
    uint16_t sbits;   // the group's scale as fp16 bits
    float sf;         // the stored scale as f32: quantize against it
    int qcap;         // the largest code whose dequantized value stays finite
};

__device__ __forceinline__ q8_group q8_group_quant(const float amax) {
    const uint16_t sbits = amax > 0.0f ? f16_from_f32(fminf(__fdiv_rn(amax, 127.0f), kHalfMax)) : 0;
    const float sf = f32_from_f16(sbits);
    const int qcap = sf > 0.0f ? (int) fminf(127.0f, floorf(__fdiv_rn(kHalfMax, sf))) : 0;
    return {sbits, sf, qcap};
}

/// The block's quantized value of `xi` for the (finite) scale `d`; `amax` = 0 is an all-zero block.
__device__ __forceinline__ int8_t q8_1_quant(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(xi / d);
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

__device__ __forceinline__ half2 q8_1_ds(const float d, const float sum) {
    return make_half2(__float2half(q8_1_finite(d)), __float2half(q8_1_finite(sum)));
}

}  // namespace basalt::kernels
