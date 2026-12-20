#pragma once
#include "ggml-cuda/dequantize.cuh"

namespace ds41_attn {
__device__ inline void decode(const uint8_t * row, half * dst, int lane) {
    for (int i = 0; i < width / QK_K; ++i) {
        dequantize_nvfp4<half>(row, i, dst + i * QK_K, lane);
    }
}
}
