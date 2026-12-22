// include/basalt/kernels/kv_k8v5.cuh - the K8V5 block layout and its pack/unpack rules, shared by the model
// caches (the QSA cache and the dense attention layers).
//
// K: ggml's block_q8_0, 32 values per block: fp16 d, 32 int8 codes (34 B).
// V: ggml's block_q5_1, 32 values per block: fp16 d and m, four bytes of fifth bits, 16 bytes of nibbles (24 B).
// The values are the rotated channels (basalt's normalized 256-point Hadamard); this header only packs and unpacks.
#pragma once

#include "basalt/kernels/f16_bits.hpp"

#include <cstdint>

namespace basalt::kernels {

inline constexpr int K8V5_BLOCK = 32;

#pragma pack(push, 1)
/// ggml's block_q8_0, byte for byte.
struct block_q8_0_kv {
    uint16_t d;
    int8_t qs[K8V5_BLOCK];
};
/// ggml's block_q5_1, byte for byte.
struct block_q5_1_kv {
    uint16_t d;
    uint16_t m;
    uint8_t qh[4];
    uint8_t qs[K8V5_BLOCK / 2];
};
#pragma pack(pop)

static_assert(sizeof(block_q8_0_kv) == 34, "block_q8_0_kv must be 34 bytes");
static_assert(sizeof(block_q5_1_kv) == 24, "block_q5_1_kv must be 24 bytes");

/// Bytes of `values` (cell x head dim) K codes or V codes in this layout.
#if defined(__CUDACC__)
#define KV8_HD __host__ __device__
#else
#define KV8_HD
#endif
KV8_HD constexpr uint64_t kv8_key_bytes(uint64_t values) {
    return values / K8V5_BLOCK * sizeof(block_q8_0_kv);
}
KV8_HD constexpr uint64_t kv8_value_bytes(uint64_t values) {
    return values / K8V5_BLOCK * sizeof(block_q5_1_kv);
}
#undef KV8_HD

#if defined(__CUDACC__)

// One 32-value group in one warp (lane = element). ggml Q8_0: d = fp16(amax / 127), q = rn(x / d) in [-127, 127].
__device__ __forceinline__ int8_t kv8_q8_lane(float x, uint16_t& d) {
    float amax = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint16_t bits = f16_from_f32(amax / 127.0f);
    const float df = f32_from_f16(bits);
    int q = 0;
    if (df > 0.0f) {
        q = __float2int_rn(x / df);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    d = bits;
    return (int8_t) q;
}

// One 32-value group in one warp. ggml Q5_1: m = fp16(min), d = fp16((max - min) / 31), q = rn((x - m) / d) in
// [0, 31]; element e's low four bits live in qs[e % 16]'s nibble and its fifth bit in qh's bit e. Returns the nibble
// byte of element `lane` (the caller writes it for lane < 16).
__device__ __forceinline__ uint8_t kv8_q5_lane(float x, uint16_t& d, uint16_t& m, uint32_t& qh) {
    float mn = x, mx = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    const uint16_t db = f16_from_f32((mx - mn) / 31.0f);
    const uint16_t mb = f16_from_f32(mn);
    const float df = f32_from_f16(db), mf = f32_from_f16(mb);
    int q = 0;
    if (df > 0.0f) {
        q = __float2int_rn((x - mf) / df);
        q = q < 0 ? 0 : (q > 31 ? 31 : q);
    }
    qh = __ballot_sync(0xffffffffu, (q & 16) != 0);
    const int qhi = __shfl_down_sync(0xffffffffu, q, 16);
    d = db;
    m = mb;
    return (uint8_t) ((q & 15) | ((qhi & 15) << 4));
}

__device__ __forceinline__ void kv8_store_q8(block_q8_0_kv* blk, int lane, uint16_t d, int8_t q) {
    if (lane == 0) blk->d = d;
    blk->qs[lane] = q;
}
__device__ __forceinline__ void kv8_store_q5(block_q5_1_kv* blk, int lane, uint16_t d, uint16_t m, uint32_t qh,
                                             uint8_t byte) {
    if (lane == 0) {
        blk->d = d;
        blk->m = m;
#pragma unroll
        for (int i = 0; i < 4; ++i) blk->qh[i] = (uint8_t) (qh >> (8 * i));
    }
    if (lane < 16) blk->qs[lane] = byte;
}

/// Element e (0..31) of a Q8_0 or Q5_1 block.
__device__ __forceinline__ float kv8_q8_value(const block_q8_0_kv& b, int e) {
    return (float) b.qs[e] * f32_from_f16(b.d);
}
__device__ __forceinline__ float kv8_q5_value(const block_q5_1_kv& b, int e) {
    uint32_t qh = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) qh |= (uint32_t) b.qh[i] << (8 * i);
    const int code = ((b.qs[e & 15] >> (e < 16 ? 0 : 4)) & 15) | (int) ((qh >> e) & 1u) << 4;
    return f32_from_f16(b.d) * (float) code + f32_from_f16(b.m);
}
#endif

}  // namespace basalt::kernels
