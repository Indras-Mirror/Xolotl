// src/kernels/cuda/gqa_common.cuh - what every part of gqa_attn.cu shares: the head and chunk constants, the launch
// error check and the warp sum.
#pragma once

#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int GMAX = kGqaMaxGroup;    // query heads per KV head
constexpr int CHUNK = 32;             // cells per decode chunk
constexpr int kDecSplits = 64;        // a decode row's blocks per KV head (its chunks dealt round robin)
constexpr int HD = 256;              // the prompt kernel's head width
constexpr float kScaleLog2 = 0.0625f * 1.4426950408889634f;   // 1/sqrt(256) * log2(e)
constexpr float kNeg = -1e30f;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

}  // namespace
}  // namespace basalt::kernels
