// src/kernels/cuda/exl3_common.cuh - what every part of exl3_kernels.cu shares: the launch error check, the PAIR1
// codeword decode, the trellis tile and window helpers, and the 128-point Hadamard transform.
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}

constexpr int kHad = cpu::kExl3Had;

// The two fp16 weights of a PAIR1 codeword, low half first, scaled by 4096.0h (0x6c00) into normal fp16 range so
// HMMA never hits FP16 subnormal inputs (e == 0 happens on ~25% of halves before scaling).
// All 21 PAIR1 rates have rot in {3, 19}; pre-swapping mask1's 16-bit halves for rot == 19 collapses all rates to
// an immediate rot = 3 because __hadd2(lo, hi) is commutative in the two halves.
__device__ __forceinline__ uint32_t pair_bits_rot3(uint32_t cw, uint32_t mult, uint32_t mask0, uint32_t mask1_rot3) {
    const uint32_t product = cw * mult;
    const uint32_t h0 = product & mask0;
    const uint32_t h1 = __funnelshift_l(product, product, 3) & mask1_rot3;
    const uint32_t lo = __byte_perm(h0, h1, 0x5410);
    const uint32_t hi = __byte_perm(h0, h1, 0x7632);
    const __half2 sum = __hadd2(*(const __half2*) &lo, *(const __half2*) &hi);
    const __half2 scale = __halves2half2(__ushort_as_half(0x6c00u), __ushort_as_half(0x6c00u));
    const __half2 w = __hmul2(sum, scale);
    return *(const uint32_t*) &w;
}

__device__ __forceinline__ uint32_t pair_bits(uint32_t cw, uint32_t mult, uint32_t rot, uint32_t mask0, uint32_t mask1) {
    const uint32_t m1 = rot == 19 ? ((mask1 >> 16) | (mask1 << 16)) : mask1;
    return pair_bits_rot3(cw, mult, mask0, m1);
}

// PAIR1_ROWS, verbatim from Sushi's src/exl3/expert_exl3.zig (one row per even rate n = 24, 26, ..., 64).
struct PairRow {
    uint32_t mult, rot, mask0, mask1;
};
constexpr PairRow kPairRows[21] = {
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n24
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n26
    {0x7AA2BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},   // n28
    {0x7B229E11u, 3, 0x8ED78C13u, 0x8ECE8C03u},   // n30
    {0x3B22BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},   // n32
    {0x46C63E17u, 19, 0x8F9A8E6E, 0x8E258FFEu},   // n34
    {0x46C63E17u, 19, 0x8F9A8E6E, 0x8E258FFEu},   // n36
    {0x46C63E17u, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n38
    {0x46C63E17u, 19, 0x8F9A8E6E, 0x8E258FFEu},   // n40
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n42
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n44
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n46
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n48
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n50
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n52
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n54
    {0x82439F67u, 19, 0x8E6E8F9A, 0x8E258FAEu},   // n56
    {0xE2C7FC0Du, 19, 0x8F408FB0, 0x8F918F89u},   // n58
    {0xE2C7FC0Du, 19, 0x8F408FA0, 0x8F118FC9u},   // n60
    {0xE2C7FC0Du, 19, 0x8F408FA0, 0x8F118FC9u},   // n62
    {0xE2C7FC0Du, 19, 0x8F408FA0, 0x8F118FC9u},   // n64
};
__host__ __device__ constexpr PairRow pair_row(int n) { return kPairRows[(n - 24) / 2]; }
__host__ __device__ constexpr uint32_t pair_mask1_rot3(const PairRow& p) {
    return p.rot == 19 ? ((p.mask1 >> 16) | (p.mask1 << 16)) : p.mask1;
}

// the bit just past step t's last bit (cpu::exl3_step_end)
__host__ __device__ constexpr int step_end(int k2, int t) {
    return k2 % 2 == 0 ? (t + 1) * (k2 / 2) : ((t + 1) / 2) * k2 + (t % 2 == 0 ? k2 / 2 : 0);
}

// STQ-Trellis (PAIR1): the same trellis with a pair codebook.  Step t ends at ((t + 1) n) >> 4 and a tile is n / 2
// words (2 n bytes); N is the rate, 0 for the mul1 codebook.  Everything below is templated on (K2, N) so one code
// path serves both codebooks.
__host__ __device__ constexpr int pair_step_end(int n, int t) { return ((t + 1) * n) >> 4; }
template<int K2, int N> __host__ __device__ constexpr int step_end_of(int t) { return N ? pair_step_end(N, t) : step_end(K2, t); }
template<int K2, int N> __host__ __device__ constexpr int tile_words() { return N ? N / 2 : 4 * K2; }
// words from one input tile of a band to the next: mul1 stores [OT][IT][tile], PAIR1 [OT/2][IT][2][tile]
template<int K2, int N> __host__ __device__ constexpr int tile_stride() { return N ? 2 * tile_words<K2, N>() : tile_words<K2, N>(); }

// The codebook value of a state: fp16(fma(1024 + S, k_inv, k_bias)), S the byte sum of state * 0x83DCD12D; 0x6400
// is 1024 as fp16 and its mantissa step there is 1.
__device__ __forceinline__ float mul1(uint32_t state) {
    const uint32_t s = __dp4a(state * cpu::kExl3Mul1, 0x01010101u, 0x6400u);
    return __half2float(__hfma(__ushort_as_half((unsigned short) s), __ushort_as_half((unsigned short) 0x1eee),
                               __ushort_as_half((unsigned short) 0xc931)));
}

// The 64 stream bits that end at bit `e` of a tail-biting tile of tile_words() uint32 words, most significant bit
// first.
template<int K2, int N = 0>
__device__ __forceinline__ uint64_t window(const uint32_t* __restrict__ tile, int e) {
    constexpr int W = tile_words<K2, N>();
    const int hi = (e - 1) >> 5, s = ((hi + 1) << 5) - e;
    const int m1 = hi == 0 ? W - 1 : hi - 1, m2 = m1 == 0 ? W - 1 : m1 - 1;
    const uint64_t w = ((uint64_t) __ldg(tile + m1) << 32) | __ldg(tile + hi);
    return (w >> s) | (((uint64_t) __ldg(tile + m2) << 32) << (32 - s));
}

// The same window's last 32 bits.
template<int K2, int N = 0>
__device__ __forceinline__ uint32_t window32(const uint32_t* __restrict__ tile, int e) {
    constexpr int W = tile_words<K2, N>();
    const int hi = (e - 1) >> 5, s = ((hi + 1) << 5) - e;
    return __funnelshift_r(__ldg(tile + hi), __ldg(tile + (hi == 0 ? W - 1 : hi - 1)), s);
}

// The states of steps 8 lane .. 8 lane + 7.  Step 8 lane is even, so the steps' ends relative to the first are the
// same for every lane.  Eight states span 16 bits more than seven steps: one 32-bit window up to 2 bits per weight,
// two up to 5, two 64-bit windows above.
template<int K2, int N = 0>
__device__ __forceinline__ void states8(const uint32_t* __restrict__ tile, int lane, uint32_t (&st)[8]) {
    const int e0 = step_end_of<K2, N>(8 * lane - 1);   // the bit before step 8 lane
    constexpr int kEnd[8] = {step_end_of<K2, N>(0), step_end_of<K2, N>(1), step_end_of<K2, N>(2), step_end_of<K2, N>(3),
                             step_end_of<K2, N>(4), step_end_of<K2, N>(5), step_end_of<K2, N>(6), step_end_of<K2, N>(7)};
    if constexpr (N > 0) {
        // PAIR1 uses only the four odd steps 1, 3, 5, 7: one 32-bit window covers up to N = 40 (vs 34 for all 8).
        if constexpr (kEnd[7] - kEnd[1] + 16 <= 32) {
            const uint32_t v = window32<K2, N>(tile, e0 + kEnd[7]);
#pragma unroll
            for (int i = 1; i < 8; i += 2) st[i] = (v >> (kEnd[7] - kEnd[i])) & 0xffffu;
        } else {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t v = window32<K2, N>(tile, e0 + kEnd[4 * g + 3]);
                st[4 * g + 1] = (v >> (kEnd[4 * g + 3] - kEnd[4 * g + 1])) & 0xffffu;
                st[4 * g + 3] = v & 0xffffu;
            }
        }
    } else if constexpr (kEnd[7] - kEnd[0] + 16 <= 32) {
        const uint32_t v = window32<K2, N>(tile, e0 + kEnd[7]);
#pragma unroll
        for (int i = 0; i < 8; ++i) st[i] = (v >> (kEnd[7] - kEnd[i])) & 0xffffu;
    } else if constexpr (kEnd[3] - kEnd[0] + 16 <= 32 && kEnd[7] - kEnd[4] + 16 <= 32) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t v = window32<K2, N>(tile, e0 + kEnd[4 * g + 3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) st[4 * g + i] = (v >> (kEnd[4 * g + 3] - kEnd[4 * g + i])) & 0xffffu;
        }
    } else {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint64_t v = window<K2, N>(tile, e0 + kEnd[4 * g + 3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) st[4 * g + i] = (uint32_t) (v >> (kEnd[4 * g + 3] - kEnd[4 * g + i])) & 0xffffu;
        }
    }
}

// states8's reads, split in two so a tile's words can be loaded ahead of the arithmetic: the tile words that
// hold lane `lane`'s eight states, and the shifts that take them out (the same windows as states8).
template<int K2, int N = 0>
struct LaneWin {
    static constexpr int W = tile_words<K2, N>();
    static constexpr int first_step = N > 0 ? 1 : 0;
    static constexpr int kind = step_end_of<K2, N>(7) - step_end_of<K2, N>(first_step) + 16 <= 32 ? 1
                              : (step_end_of<K2, N>(3) - step_end_of<K2, N>(first_step) + 16 <= 32 &&
                                 step_end_of<K2, N>(7) - step_end_of<K2, N>(4 + first_step) + 16 <= 32) ? 2 : 3;
    static constexpr int NW = kind == 1 ? 2 : kind == 2 ? 4 : 6;   // words a lane reads per tile
    int idx[NW];
    int sh[2];
    __device__ __forceinline__ explicit LaneWin(int lane) {
        const int e0 = step_end_of<K2, N>(8 * lane - 1);
#pragma unroll
        for (int g = 0; g < (kind == 1 ? 1 : 2); ++g) {
            const int e = e0 + (kind == 1 ? step_end_of<K2, N>(7) : step_end_of<K2, N>(4 * g + 3));
            const int hi = (e - 1) >> 5, m1 = hi == 0 ? W - 1 : hi - 1;
            sh[g] = ((hi + 1) << 5) - e;
            if constexpr (kind == 3) {
                idx[3 * g] = hi;
                idx[3 * g + 1] = m1;
                idx[3 * g + 2] = m1 == 0 ? W - 1 : m1 - 1;
            } else {
                idx[2 * g] = hi;
                idx[2 * g + 1] = m1;
            }
        }
    }
    // the 16 bits at offset o of v, zero-extended: a byte permute after a shift by o % 8 (states that share the
    // residue share the shift)
    static __device__ __forceinline__ uint32_t field16(uint32_t v, int o) {
        return __byte_perm(v >> (o & 7), 0u, (o >> 3) == 0 ? 0x4410 : (o >> 3) == 1 ? 0x4421 : 0x4432);
    }
    __device__ __forceinline__ void states(const uint32_t (&w)[NW], uint32_t (&st)[8]) const {
        if constexpr (kind == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
            if constexpr (N > 0) {
#pragma unroll
                for (int i = 1; i < 8; i += 2) st[i] = field16(v, step_end_of<K2, N>(7) - step_end_of<K2, N>(i));
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) st[i] = field16(v, step_end_of<K2, N>(7) - step_end_of<K2, N>(i));
            }
        } else if constexpr (kind == 2) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t v = __funnelshift_r(w[2 * g], w[2 * g + 1], sh[g]);
                if constexpr (N > 0) {
                    st[4 * g + 1] = field16(v, step_end_of<K2, N>(4 * g + 3) - step_end_of<K2, N>(4 * g + 1));
                    st[4 * g + 3] = field16(v, 0);
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        st[4 * g + i] = field16(v, step_end_of<K2, N>(4 * g + 3) - step_end_of<K2, N>(4 * g + i));
                }
            }
        } else {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint64_t x = ((uint64_t) w[3 * g + 1] << 32) | w[3 * g];
                const uint64_t v = (x >> sh[g]) | (((uint64_t) w[3 * g + 2] << 32) << (32 - sh[g]));
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    st[4 * g + i] = (uint32_t) (v >> (step_end_of<K2, N>(4 * g + 3) - step_end_of<K2, N>(4 * g + i))) &
                                    0xffffu;
            }
        }
    }
};

// In place over a block of 128 threads: the normalized Sylvester-Hadamard transform of the block's values, the
// butterflies of the scalar hadamard128. Stages 1..16 stay within a 32-thread warp (bit-exact shuffle, 0 barriers);
// only stages 32 and 64 exchange across warps via shared memory (4 barriers total instead of 14).
__device__ __forceinline__ float fwht128(float v, float* sm, int i) {
#pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, len);
        v = (i & len) ? o - v : v + o;
    }
#pragma unroll
    for (int len = 32; len < kHad; len <<= 1) {
        sm[i] = v;
        __syncthreads();
        const float o = sm[i ^ len];
        v = (i & len) ? o - v : v + o;
        __syncthreads();
    }
    return v * 0.08838834764831845f;
}

}  // namespace
}  // namespace basalt::kernels
