// The FWHT-256 butterflies as one device function, shared by the rotation kernel and by the prompt attention that
// rotates q in its prologue and its output in its epilogue. Device code only: no kernel, no host entry point.
#pragma once

#include <cuda_runtime.h>

namespace xolotl::kernels {

// Fast Walsh-Hadamard Transform for N = 256 in two stages. Orthonormal (scale 1/sqrt(256) = 1/16), so it is its own
// inverse. Element i of a row has its low five index bits in the lane (i = 32 j + lane).

// The low five bits' butterflies of one element (index 32 j + lane, any j), scaled first: one warp holds the 32 elements
// of that j.
__device__ __forceinline__ float fwht256_lane_bits(float v, int lane, float scale) {
    v *= scale;
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, h, 32);
        v = (lane & h) == 0 ? v + v2 : v2 - v;
    }
    return v;
}

// The high three bits' butterflies of the eight elements 32 j + lane (reg[j]), after their lane bits.
__device__ __forceinline__ void fwht256_high_bits(float (&reg)[8]) {
#pragma unroll
    for (int step = 1; step < 8; step *= 2) {
#pragma unroll
        for (int j = 0; j < 8; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
}

// The whole transform with one warp per row, 8 values per lane in registers: reg[j] is element 32 j + lane, so the
// caller loads and stores the row strided by a warp and only the butterflies happen here.
__device__ __forceinline__ void fwht256_regs(float (&reg)[8], int lane, float scale) {
#pragma unroll
    for (int j = 0; j < 8; ++j) reg[j] = fwht256_lane_bits(reg[j], lane, scale);
    fwht256_high_bits(reg);
}

}  // namespace xolotl::kernels
