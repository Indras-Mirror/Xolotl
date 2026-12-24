// src/models/qwen4exp/kernels/qsa_select_common.cuh - what the kernels of qsa_select.cu share: the indexer
// geometry, the block and top-k widths and the float-to-key order.
#pragma once

#include "xolotl/models/qwen4exp/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace xolotl::kernels {
namespace {

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
constexpr int SCORE_WARPS = 8;
constexpr int TOPK_T = 256;

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

}  // namespace
}  // namespace xolotl::kernels
