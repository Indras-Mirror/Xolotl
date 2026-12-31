#pragma once
// include/xolotl/kernels/e4m3_sm86.cuh - branchless, bit-exact Ampere (sm_80 / sm_86) FP8 E4M3 -> FP16 unpack and
// FP16-tensor-core m16n8k32 E4M3 MMA fallback (zero impact on sm_89+ builds).
//
// Every finite E4M3 value (bias 7, normals 2^-6..448, subnormals m*2^-9, +/-0) is exact in FP16 (bias 15):
// placing sign at bit 15 and (e,m) at bits 13..7 forms an FP16 value equal to exact_value * 2^-8 (including E4M3
// subnormals landing directly in FP16 subnormals m*2^-17), so one HMUL2 by 256.0 (0x5c00) recovers all 254 finite
// E4M3 codes bit-for-bit in 5 instructions with zero branches and zero local-memory spills.

#include <cuda_fp16.h>
#include <cstdint>

namespace xolotl::kernels {

/// Two finite E4M3 bytes in the low 16 bits of `w` -> packed FP16 pair (`__half2` bits), exact across all 254 values.
__device__ __forceinline__ uint32_t e4m3x2_f16x2_sm86(uint32_t w) {
    const uint32_t u = __byte_perm(w, 0u, 0x4140u);
    const uint32_t raw = ((u & 0x00800080u) << 8) | ((u & 0x007f007fu) << 7);
    const uint32_t scale_bits = 0x5c005c00u;  // {256.0h, 256.0h}
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&raw),
                              *reinterpret_cast<const __half2*>(&scale_bits));
    return *reinterpret_cast<const uint32_t*>(&h);
}

/// Unsigned E4M3 scale byte (bit 7 ignored, 0x7F -> 0) broadcast into both lanes of an FP16 pair.
__device__ __forceinline__ uint32_t ue4m3_f16x2_sm86(uint32_t x) {
    const uint32_t mag = x & 0x7fu;
    const uint32_t clean = (mag == 0x7fu) ? 0u : mag;
    const uint32_t raw16 = clean << 7;
    const uint32_t raw = raw16 | (raw16 << 16);
    const uint32_t scale_bits = 0x5c005c00u;  // {256.0h, 256.0h}
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&raw),
                              *reinterpret_cast<const __half2*>(&scale_bits));
    return *reinterpret_cast<const uint32_t*>(&h);
}

/// Exact Ampere (sm_80/sm_86) replacement for mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 via two f16 k16 MMAs.
__device__ __forceinline__ void mma_e4m3_sm86(float& c0, float& c1, float& c2, float& c3,
                                              uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t h00 = e4m3x2_f16x2_sm86(a0), h01 = e4m3x2_f16x2_sm86(a1);
    const uint32_t h02 = e4m3x2_f16x2_sm86(a0 >> 16), h03 = e4m3x2_f16x2_sm86(a1 >> 16);
    const uint32_t b00 = e4m3x2_f16x2_sm86(b0), b01 = e4m3x2_f16x2_sm86(b0 >> 16);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(h00), "r"(h01), "r"(h02), "r"(h03), "r"(b00), "r"(b01));
    const uint32_t h10 = e4m3x2_f16x2_sm86(a2), h11 = e4m3x2_f16x2_sm86(a3);
    const uint32_t h12 = e4m3x2_f16x2_sm86(a2 >> 16), h13 = e4m3x2_f16x2_sm86(a3 >> 16);
    const uint32_t b10 = e4m3x2_f16x2_sm86(b1), b11 = e4m3x2_f16x2_sm86(b1 >> 16);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(h10), "r"(h11), "r"(h12), "r"(h13), "r"(b10), "r"(b11));
#else
    (void) c0; (void) c1; (void) c2; (void) c3;
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

}  // namespace xolotl::kernels
