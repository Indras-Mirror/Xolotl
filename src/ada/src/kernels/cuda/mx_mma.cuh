#pragma once
// src/kernels/cuda/mx_mma.cuh - the exact operand conversions and the k16 tensor-core products the int8-activation
// block kernels share (nvfp4_grouped_mma.cuh's grouped experts, native_mmvq_mx.cu's dense rows): E4M3 codes and int8
// activations as f16 pairs, BF16 weights against int8 activations as bf16 pairs, each conversion exact, so a k16 MMA
// from zero is the block's exact dot product up to its fp32 accumulation.

#include "xolotl/kernels/e4m3_sm86.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace xolotl::kernels::mxmma {

/// MXFP8's UE8M0 block scale: 2^(u - 127), 0xFF (NaN) as 0, 0 as 2^-127.
__device__ __forceinline__ float ue8m0_f32(uint32_t u) {
    uint32_t bits = u << 23;
    bits = u == 0u ? 0x00400000u : bits;
    bits = u == 0xFFu ? 0u : bits;
    return __uint_as_float(bits);
}

/// Two int8 (the low 16 bits, the lower byte the lower half) as an f16 pair, exactly.
/// Biasing each byte by +128 into [0, 255], inserting into the low mantissa bits of f16 1024.0 (0x6400, ULP 1.0),
/// and subtracting 1152.0 (0x6480) recovers every signed int8 value with exact IEEE-754 rounding.
__device__ __forceinline__ uint32_t s8x2_half2(uint32_t w) {
    const uint32_t shifted = w ^ 0x80808080u;
    const uint32_t packed = __byte_perm(shifted, 0x6464u, 0x5140u);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&packed),
                              __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480)));
    return *reinterpret_cast<const uint32_t*>(&h);
}

/// Four int8 packed in `w` as two exact f16 pairs (`lo`: bytes 0, 1; `hi`: bytes 2, 3), sharing one sign-bias XOR.
__device__ __forceinline__ void s8x4_half2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    const uint32_t shifted = w ^ 0x80808080u;
    const uint32_t p0 = __byte_perm(shifted, 0x6464u, 0x5140u);
    const uint32_t p1 = __byte_perm(shifted, 0x6464u, 0x5342u);
    const __half2 bias = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
    const __half2 h0 = __hsub2(*reinterpret_cast<const __half2*>(&p0), bias);
    const __half2 h1 = __hsub2(*reinterpret_cast<const __half2*>(&p1), bias);
    lo = *reinterpret_cast<const uint32_t*>(&h0);
    hi = *reinterpret_cast<const uint32_t*>(&h1);
}

/// Two int8 (the low 16 bits, the lower byte the lower half) as a bf16 pair, exactly (|v| <= 128 has 8 bits).
__device__ __forceinline__ uint32_t s8x2_bf16x2(uint32_t w) {
    const __nv_bfloat162 b = __floats2bfloat162_rn((float) (int8_t) (w & 0xFFu), (float) (int8_t) (w >> 8));
    return *reinterpret_cast<const uint32_t*>(&b);
}

/// Two E4M3 codes (the low 16 bits) as an f16 pair, exactly.
__device__ __forceinline__ uint32_t e4m3x2_half2(uint32_t w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w & 0xFFFFu), __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&h);
#else
    return xolotl::kernels::e4m3x2_f16x2_sm86(w);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
/// d = a b + c on mma.m16n8k16 with f16 operands and fp32 accumulation.
__device__ __forceinline__ void mma_f16_k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const float (&c)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
/// d = a b + c on mma.m16n8k16 with bf16 operands and fp32 accumulation.
__device__ __forceinline__ void mma_bf16_k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const float (&c)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

/// Widen E4M3 exactly and accumulate both halves in f32. The native FP8 product drops low accumulator bits.
__device__ __forceinline__ void mma_e4m3_f32(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint32_t lo = a[2 * k], hi = a[2 * k + 1], b = k ? b1 : b0;
        const uint32_t h[4] = {e4m3x2_half2(lo), e4m3x2_half2(hi), e4m3x2_half2(lo >> 16), e4m3x2_half2(hi >> 16)};
        mma_f16_k16(c, h, e4m3x2_half2(b), e4m3x2_half2(b >> 16), c);
    }
}
#endif

}  // namespace xolotl::kernels::mxmma
