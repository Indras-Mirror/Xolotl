// include/strata/kernels/exl3_lane.cuh - a lane's EXL3 codes with constant shifts, shared by our EXL3 kernels.
//
// A 16 x 16 tile is a ring of 256 codes, big-endian bit order in 32-bit words; lane t takes positions 8t .. 8t + 7.  Position 8t + q ends
// rel(q) bits after position 8t whatever t is (whole and half rates), so after ONE per-lane funnel shift every 16-bit window sits at a place
// known at compile time.  K <= 6.5: the 8 windows span at most 62 bits, 3 words with the lane's bit offset.  k2 = 2 K.
#pragma once
#include <cstdint>

namespace strata::kernels::exl3 {

// the top 32 bits of (hi:lo) << s, s 0..31
__device__ __forceinline__ uint32_t shl64_hi(uint32_t hi, uint32_t lo, int s) {
#if defined(__HIPCC__)
    return (uint32_t) (((((uint64_t) hi << 32) | lo) << s) >> 32);
#else
    return __funnelshift_l(lo, hi, s);
#endif
}

template <int K2>
__device__ __forceinline__ constexpr int lane_rel(int q) { return (K2 >> 1) * q + (K2 & 1) * ((q + 1) >> 1); }

struct LaneWin3 {
    int w[3];   // word indices in the tile (the ring wraps)
    int r;      // left shift that brings the first window's top bit to bit 31
};

template <int K2>
__device__ __forceinline__ LaneWin3 lane_win3(int lane) {
    LaneWin3 L;
    const int words = 4 * K2, i0 = 8 * lane;
    const int b0 = (K2 >> 1) * (i0 + 1) + (K2 & 1) * ((i0 + 1) >> 1) - 16;   // may be negative (lane 0 wraps to the ring's end)
    const int base = b0 >= 0 ? b0 >> 5 : -((-b0 + 31) >> 5);
#pragma unroll
    for (int i = 0; i < 3; ++i) L.w[i] = ((base + i) % words + words) % words;
    L.r = b0 - base * 32;
    return L;
}

// the lane's words of one tile (K 4: one word a lane, the neighbour's comes by shuffle)
template <int K2>
__device__ __forceinline__ void lane_load3(const uint32_t* tile, const LaneWin3& L, int lane, uint32_t w[3]) {
    if constexpr (K2 == 8) w[0] = __ldg(tile + lane);
    else {
        w[0] = __ldg(tile + L.w[0]);
        w[1] = __ldg(tile + L.w[1]);
        w[2] = __ldg(tile + L.w[2]);
    }
}

// the 8 trellis states (16 bits each) of positions 8t .. 8t + 7.  K 4 shuffles: call it warp-uniform.
template <int K2>
__device__ __forceinline__ void lane_codes3(const uint32_t w[3], const LaneWin3& L, int lane, uint32_t s[8]) {
    static_assert(K2 >= 2 && lane_rel<K2>(7) + 16 <= 64, "K 1 .. 6.5");
    uint32_t a, b;
    if constexpr (K2 == 8) {   // window q = bits [4q - 12, 4q + 4) of this lane's word: the last 12 bits of the word before it
        const uint32_t p = __shfl_sync(0xFFFFFFFFu, w[0], (lane + 31) & 31);
        a = shl64_hi(p, w[0], 20);
        b = w[0] << 20;
    } else {
        a = shl64_hi(w[0], w[1], L.r);
        b = shl64_hi(w[1], w[2], L.r);
    }
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int o = lane_rel<K2>(q);
        s[q] = o <= 16 ? (a >> (16 - o)) & 0xFFFFu : o >= 32 ? (b >> (48 - o)) & 0xFFFFu : shl64_hi(a, b, o & 31) >> 16;
    }
}

}  // namespace strata::kernels::exl3
