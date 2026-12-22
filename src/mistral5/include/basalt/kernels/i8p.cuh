// include/basalt/kernels/i8p.cuh - the bit-plane layout of the int8 head (the pack's head_i8 rows: 2048 int8 codes a
// row, then one FP32 scale a row after all the codes), as every kernel that reads the head takes it.
//
// A row keeps its 2048 bytes, in tiles of 128 values that keep their 128 bytes (so a [rows][128] tile of the int8 rows and
// of the planes are the same bytes of a row): for every code u = q + 128 of the tile its bits 2..5 (a nibble plane, 16
// bytes a block of 32 values), then its bits 6..7 and then its bits 0..1 (two 2-bit planes, 8 bytes a block), each block
// in q80p's arrangement (q80p.cuh).  A screen reads the first 96 bytes of every tile; the scales are untouched.
#pragma once

#include "basalt/kernels/q80p.cuh"

#include <cstdint>

namespace basalt::kernels::i8p {

constexpr int kIn = 2048;                 // values a row
constexpr int kBlocks = kIn / 32;
constexpr int kRowBytes = kIn;
constexpr int kTile = 128;                // values (and bytes) a tile
// byte offsets of block b's planes in a row
__host__ __device__ constexpr int nib_at(int b) { return kTile * (b / 4) + 16 * (b % 4); }
__host__ __device__ constexpr int top_at(int b) { return kTile * (b / 4) + 64 + 8 * (b % 4); }
__host__ __device__ constexpr int low_at(int b) { return kTile * (b / 4) + 96 + 8 * (b % 4); }

// The raw words of block b of a row: its four nibble words, its two words of bits 6..7 and of bits 0..1.
struct Block {
    uint4 nib;
    uint2 top, low;
};

// The block's codes u >> 2, one per byte: h[2p] values 8p..8p+3, h[2p + 1] values 8p+4..8p+7.
__device__ __forceinline__ void hi6(const Block& b, uint32_t (&h)[8]) {
    const uint32_t n[4] = {b.nib.x, b.nib.y, b.nib.z, b.nib.w}, t[2] = {b.top.x, b.top.y};
#pragma unroll
    for (int p = 0; p < 4; ++p) q80p::hi6(n[p], t[p >> 1], p, h[2 * p], h[2 * p + 1]);
}

// The block's int8 codes as the int8 row holds them, four a word in the same order as hi6.
__device__ __forceinline__ void codes(const Block& b, uint32_t (&q)[8]) {
    const uint32_t n[4] = {b.nib.x, b.nib.y, b.nib.z, b.nib.w}, t[2] = {b.top.x, b.top.y}, l[2] = {b.low.x, b.low.y};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int v0, v1;
        q80p::codes(n[p], t[p >> 1], l[p >> 1], p, v0, v1);
        q[2 * p] = (uint32_t) v0;
        q[2 * p + 1] = (uint32_t) v1;
    }
}

}  // namespace basalt::kernels::i8p
