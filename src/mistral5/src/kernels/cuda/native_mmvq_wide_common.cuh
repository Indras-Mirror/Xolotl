// Shared block layouts, PTX mma.m16n8k32.s8 helper, and bank-conflict-free butterfly epilogue
// for wide (ncols > 8) exact masked-MMA MMVQ kernels.
#pragma once

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::kernels::detail {

constexpr int kWideQK = 256;
constexpr int kWideQ8K = 32;

struct WideQ81Block {
    half2 ds;
    int8_t qs[32];
};
struct WideQ80Block {
    half d;
    int8_t qs[32];
};
struct WideQ4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct WideQ5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct WideQ6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};

static_assert(sizeof(WideQ81Block) == 36);
static_assert(sizeof(WideQ80Block) == 34);
static_assert(sizeof(WideQ4KBlock) == 144);
static_assert(sizeof(WideQ5KBlock) == 176);
static_assert(sizeof(WideQ6KBlock) == 210);

__device__ __forceinline__ int wide_load_int_b2(const void* ptr, int i32) {
    const auto* p = static_cast<const uint16_t*>(ptr);
    const uint32_t v = uint32_t(p[2 * i32]) | (uint32_t(p[2 * i32 + 1]) << 16);
    return int(v);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void wide_mma_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
#endif

// Shared-memory partial buffer: [32 reference lanes][128 * NT_TOT slots], 0 padding, 0 bank conflicts on both
// warp writes (slot = (tt * 4 + f) * 32 + lane) and epilogue reads (slot = tid, tid + NTHREADS, ...).
template <int NT_TOT>
constexpr std::size_t wide_part_smem_bytes() {
    return std::size_t(32) * std::size_t(128 * NT_TOT) * sizeof(float);
}

// Replays native_mmvq's exact warp_sum XOR butterfly (16, 8, 4, 2, 1) as lane 0 sees it.
template <int NT_TOT, int NTHREADS>
__device__ __forceinline__ void wide_reduce_epilogue(const float* __restrict__ s_part, float* __restrict__ y,
                                                     int row0, int c0, int nc, int n_out, std::size_t y_col_stride) {
    constexpr int SLOTS = 128 * NT_TOT;
    for (int slot = int(threadIdx.x); slot < SLOTS; slot += NTHREADS) {
        const int lane = slot & 31;
        const int f = (slot >> 5) & 3;
        const int tt = slot >> 7;
        const int row = (lane >> 2) + 8 * (f >> 1);
        const int lcol = 8 * tt + 2 * (lane & 3) + (f & 1);
        if (lcol < nc && row0 + row < n_out) {
            float r16[16], r8[8], r4[4];
#pragma unroll
            for (int L = 0; L < 16; ++L) r16[L] = s_part[L * SLOTS + slot] + s_part[(L + 16) * SLOTS + slot];
#pragma unroll
            for (int L = 0; L < 8; ++L) r8[L] = r16[L] + r16[L + 8];
#pragma unroll
            for (int L = 0; L < 4; ++L) r4[L] = r8[L] + r8[L + 4];
            const float r2a = r4[0] + r4[2], r2b = r4[1] + r4[3];
            y[std::size_t(c0 + lcol) * y_col_stride + row0 + row] = r2a + r2b;
        }
    }
}

inline int wide_device_sms() {
    static std::atomic<int> known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            v = sms;
        } else {
            (void) cudaGetLastError();
            v = -1;
        }
        known[dev].store(v, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}

inline void wide_launch_check() {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("native MMVQ wide launch: ") + cudaGetErrorString(err));
    }
}

}  // namespace basalt::kernels::detail
