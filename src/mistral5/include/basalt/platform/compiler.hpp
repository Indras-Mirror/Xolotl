// include/basalt/platform/compiler.hpp - the compiler- and CPU-specific spellings the host code needs, behind
// one name each, so no source file asks which compiler it is built with.
//
// Two architectures: x86-64 (the CPU kernels are AVX2 / AVX-512) and Arm64 (NEON). Every function is inline and maps
// to the one instruction or builtin each compiler gives for it. The x86 probes (cpuid, xgetbv0) answer zero on Arm64,
// so shared code may ask them and take its "the CPU has none of this" path.
#pragma once

#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#define BASALT_ARCH_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#define BASALT_ARCH_ARM64 1
#include <arm_neon.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#else
#error "basalt builds for x86-64 and Arm64"
#endif

// Marks a function that uses AVX2, FMA and F16C intrinsics in a translation unit built without those flags. MSVC
// accepts the intrinsics in any function and needs no marking.
#if defined(_MSC_VER) || !defined(BASALT_ARCH_X86)
#define BASALT_TARGET_AVX2_FMA_F16C
#else
#define BASALT_TARGET_AVX2_FMA_F16C __attribute__((target("avx2,fma,f16c")))
#endif

// Keeps per-width kernel instantiations out of their dispatch switch so each width gets its own register frame.
#if defined(_MSC_VER)
#define BASALT_NOINLINE __declspec(noinline)
#define BASALT_FORCEINLINE __forceinline
#else
#define BASALT_NOINLINE __attribute__((noinline))
#define BASALT_FORCEINLINE __attribute__((always_inline)) inline
#endif

namespace basalt::platform {

/// Which architecture this build targets. Shared code calls an x86 kernel only inside `if constexpr (kX86)` (or from a
/// file CMake builds for x86 alone), and a NEON one only under kArm64.
#if defined(BASALT_ARCH_X86)
inline constexpr bool kX86 = true, kArm64 = false;
#else
inline constexpr bool kX86 = false, kArm64 = true;
#endif

/// CPUID leaf `leaf`, subleaf `sub`: r[0..3] = EAX, EBX, ECX, EDX.
inline void cpuid(unsigned leaf, unsigned sub, unsigned (&r)[4]) {
#if !defined(BASALT_ARCH_X86)
    (void) leaf;
    (void) sub;
    r[0] = r[1] = r[2] = r[3] = 0;
#elif defined(_MSC_VER)
    int x[4];
    __cpuidex(x, (int) leaf, (int) sub);
    for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}

/// XCR0, which says which register state the OS saves (read only after CPUID reports OSXSAVE).
inline unsigned long long xgetbv0() {
#if !defined(BASALT_ARCH_X86)
    return 0;
#elif defined(_MSC_VER)
    return _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((unsigned long long) hi << 32) | lo;
#endif
}

/// The index of the lowest set bit of a nonzero mask.
inline int ctz32(unsigned m) {
#if defined(_MSC_VER)
    unsigned long i = 0;
    _BitScanForward(&i, m);
    return (int) i;
#else
    return __builtin_ctz(m);
#endif
}

/// One iteration of a spin wait. x86: `pause`, which yields the pipeline to the core's SMT sibling and takes tens of
/// cycles. Arm64: `isb`, which drains the pipeline and costs about as much; `yield` is a no-op on the cores this runs
/// on, and a wait that counts its pauses (64 between two driver queries) would spin several times faster with it.
inline void cpu_relax() {
#if defined(BASALT_ARCH_X86)
    _mm_pause();
#elif defined(_MSC_VER)
    __isb(_ARM64_BARRIER_SY);
#else
    __asm__ volatile("isb");
#endif
}

/// After the host's stores to memory another agent reads (a GPU kernel polling page-locked RAM, a pool worker), before
/// the store that publishes them. x86: `sfence`, which also drains non-temporal stores. Arm64 orders no two stores by
/// itself: `dmb ishst` puts every earlier store before every later one.
inline void store_fence() {
#if defined(BASALT_ARCH_X86)
    _mm_sfence();
#elif defined(_MSC_VER)
    __dmb(_ARM64_BARRIER_ISHST);
#else
    __asm__ volatile("dmb ishst" ::: "memory");
#endif
}

/// After the load that saw another agent's flag, before the loads of what the flag covers. x86 keeps loads in program
/// order and needs nothing. Arm64 may satisfy the later loads first (they would read what was there before the
/// flag rose): `dmb ishld` holds them until the flag's load has completed.
inline void load_fence() {
#if defined(BASALT_ARCH_X86)
#elif defined(_MSC_VER)
    __dmb(_ARM64_BARRIER_ISHLD);
#else
    __asm__ volatile("dmb ishld" ::: "memory");
#endif
}

/// A read prefetch of the line at `p` into every cache level (`to_l1`) or into L2 and beyond.  Not `near`: <windows.h>
/// defines that as an empty macro, and `bool near` would then reach the compiler as `bool`.
inline void prefetch(const void* p, bool to_l1 = true) {
#if defined(BASALT_ARCH_X86)
    if (to_l1) _mm_prefetch((const char*) p, _MM_HINT_T0);   // the hint is a compile-time constant on MSVC
    else _mm_prefetch((const char*) p, _MM_HINT_T1);
#elif defined(_MSC_VER)
    if (to_l1) __prefetch2(p, 0);   // PLDL1KEEP; the operation is a compile-time constant on MSVC
    else __prefetch2(p, 2);         // PLDL2KEEP
#else
    if (to_l1) __builtin_prefetch(p, 0, 3);
    else __builtin_prefetch(p, 0, 2);
#endif
}

/// The fp32 -> half -> fp32 round trip, round to nearest even. Where the compiler has a half type it does the
/// conversion; MSVC has none, and its F16C intrinsic pair is the same instruction with the same rounding.
inline float f16_round(float x) {
#if defined(BASALT_ARCH_ARM64) && defined(_MSC_VER)
    // fcvt to half and back, in the FPCR's rounding mode (nearest even, which nothing in the engine changes)
    return vgetq_lane_f32(vcvt_f32_f16(vcvt_f16_f32(vdupq_n_f32(x))), 0);
#elif defined(_MSC_VER)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtps_ph(_mm_set_ss(x), _MM_FROUND_TO_NEAREST_INT)));
#else
    return (float) (_Float16) x;
#endif
}

/// Whether this CPU, and the OS saving its AVX state, can run AVX2 with FMA and F16C.
inline bool cpu_has_avx2() {
#if !defined(BASALT_ARCH_X86)
    return false;
#else
    // Leaf 1: FMA (ECX bit 12), OSXSAVE (27), AVX (28), F16C (29); XCR0 saves XMM and YMM (0x6).
    // Leaf 7 subleaf 0: AVX2 (EBX bit 5) — everything MSVC /arch:AVX2 and GNU -mavx2 -mfma -mf16c may emit.
    unsigned r[4];
    cpuid(0, 0, r);
    if (r[0] < 7u) return false;
    cpuid(1, 0, r);
    const unsigned ecx1 = r[2];
    if (!((ecx1 >> 12) & 1u) || !((ecx1 >> 27) & 1u) || !((ecx1 >> 28) & 1u) || !((ecx1 >> 29) & 1u)) return false;
    if ((xgetbv0() & 0x6) != 0x6) return false;
    cpuid(7, 0, r);
    return ((r[1] >> 5) & 1u) != 0;
#endif
}

/// Whether this CPU, and the OS saving its AVX-512 state, can run AVX512_BF16 with AVX512F/BW/VL and FMA.
inline bool cpu_has_avx512_bf16() {
#if !defined(BASALT_ARCH_X86)
    return false;
#elif defined(_MSC_VER)
    // Leaf 1: FMA (ECX bit 12), OSXSAVE (27), AVX (28); XCR0 saves XMM/YMM/opmask/ZMM (0xE6).
    // Leaf 7 subleaf 0: subleaf 1 present (EAX >= 1), AVX2 (EBX bit 5), AVX512F (16), AVX512DQ (17),
    // AVX512CD (28), AVX512BW (30), AVX512VL (31) — everything MSVC /arch:AVX512 may emit.
    // Leaf 7 subleaf 1: AVX512_BF16 (EAX bit 5).
    unsigned r[4];
    cpuid(0, 0, r);
    if (r[0] < 7u) return false;
    cpuid(1, 0, r);
    const unsigned ecx1 = r[2];
    if (!((ecx1 >> 12) & 1u) || !((ecx1 >> 27) & 1u) || !((ecx1 >> 28) & 1u)) return false;
    if ((xgetbv0() & 0xE6) != 0xE6) return false;
    cpuid(7, 0, r);
    if (r[0] < 1u) return false;
    const unsigned ebx7 = r[1];
    if (!((ebx7 >> 5) & 1u) || !((ebx7 >> 16) & 1u) || !((ebx7 >> 17) & 1u) ||
        !((ebx7 >> 28) & 1u) || !((ebx7 >> 30) & 1u) || !((ebx7 >> 31) & 1u))
        return false;
    cpuid(7, 1, r);
    return ((r[0] >> 5) & 1u) != 0;
#else
    return __builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("fma");
#endif
}

}  // namespace basalt::platform
