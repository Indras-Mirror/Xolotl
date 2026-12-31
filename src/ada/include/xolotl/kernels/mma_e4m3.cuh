#pragma once
#include "xolotl/kernels/e4m3_sm86.cuh"

namespace xolotl::kernels {
__device__ __forceinline__ void mma_e4m3(float (&d)[4], const unsigned* a, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    mma_e4m3_sm86(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1);
#endif
}
}  // namespace xolotl::kernels
