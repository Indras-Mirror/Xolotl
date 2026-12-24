// src/models/qwen4exp/kernels/hc_fused_common.cuh - what the parts of hc_fused.cu share: the widths, the geometry
// constants, the argument and launch structs and the tensor-map descriptor.  A translation unit may define HC_FUSED_N
// and HC_FUSED_LR before it includes hc_fused.cu (hc_fused_a3b.cu does); the defaults are Flash-Next's.
#pragma once

#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/kernels/q8_1_finite.hpp"
#include "xolotl/models/qwen4exp/kernels/hc_fused.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace xolotl::kernels {
namespace {

// the widths: Flash-Next's, or another shape's where a translation unit defines them before including this file
// (hc_fused_a3b.cu); the router part stays Flash-Next's (512 experts, top-10) and runs for that shape only
#ifndef HC_FUSED_N
#define HC_FUSED_N 2560
#define HC_FUSED_LR 320
#endif
constexpr int N = HC_FUSED_N;        // n_embd
constexpr int HC = 4;                // streams
constexpr int D = N * HC;            // 10240 at Flash-Next's width
constexpr int LR = HC_FUSED_LR;      // hc_lr
constexpr int NE = 512;              // experts
constexpr int KT = 10;               // routed per token
constexpr int MAXT = 8;              // tokens of one read (a tile)
constexpr int kHcMaxWindow = 256;    // tokens of a window the read tiles
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int NRT = 81;              // router items: the experts split over this many CTAs
constexpr int SMEM = 98 * 1024;      // dynamic shared memory per CTA
constexpr int RT_MAX_ROWS = (NE + NRT - 1) / NRT;   // router rows per router item
static_assert(NE / NRT < RT_MAX_ROWS, "router item 0 has a spare row");

// down items over half-streams (no norm tasks)
constexpr int CN_HS = 2 * HC;                  // half-streams
constexpr int CN_W = N / 2;                    // elements per half-stream
constexpr int CN_RG = 32;                      // w_down rows per item
constexpr int CN_G = LR / CN_RG;               // row groups
constexpr int CN_ND = CN_G * CN_HS + CN_HS;    // items: w_down's, then w_inject's (one per half-stream)
constexpr int CN_ROWS = LR + HC;               // dot products per (token, half-stream): w_down's rows, then w_inject's
constexpr int CN_SB = CN_W / 32 * 2;           // scale bytes per row and half-stream
constexpr int CN_WB = CN_RG * CN_W;            // weight bytes in shared memory
constexpr int CN_SWB = 4 * CN_SB;              // scale bytes per warp's four rows
constexpr int CN_SWT = 384;                    // tensor copies: a warp's scales on their own 128-byte aligned run
constexpr int CN_XOFF = CN_WB + WARPS * CN_SWT; // x after the weights and scales
constexpr int CN_MIN_NU = N / 32;              // up slices of 32 columns at most
constexpr int CN_PART = MAXT * CN_HS * CN_ROWS;   // floats of the dot products
constexpr int CN_SSN = MAXT * CN_HS;              // floats of the sums of squares
static_assert(LR % CN_RG == 0 && CN_W % 256 == 0 && CN_XOFF % 16 == 0 && CN_SWT >= CN_SWB && CN_SWT % 128 == 0 &&
              CN_WB % 128 == 0 && (4 * CN_W) % 128 == 0, "cn geometry");
static_assert(CN_XOFF + MAXT * CN_W * 4 <= SMEM, "cn item fits");
static_assert(32 * (4 * LR + 16) + 128 + 4 * 32 * 16 * 2 + (MAXT * (LR + 8) + 3 * MAXT * 4 * 32) * 4 + 10240 + 3 * (2 * 512 + 20) * 4 <= SMEM,
              "an 8-bit mma up slice of 32 columns with its B fragments and the top-10's dry run");

// One q8_1 block (block_q8_1) and its q8_1_store (iq_kernels_quant.cuh): lane i holds value i of block ib.
struct HcQ81 {
    half2 ds;
    int8_t qs[32];
};
__device__ __forceinline__ void hc_q8_1_store(float xi, HcQ81* __restrict__ y, int ib, int lane) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    y[ib].qs[lane] = q8_1_quant(xi, d, amax);
    if (lane == 0) y[ib].ds = q8_1_ds(d, sum);
}

// The int8-row form's q8_1 blocks (x and lo, in a tile and in a wide window alike): d as q8_1_store's, each code
// round(x * (1 / d)) with the block's one correctly rounded reciprocal
__device__ __forceinline__ float hc_q8_inv(float d) { return d != 0.0f ? __frcp_rn(d) : 0.0f; }
__device__ __forceinline__ int8_t hc_q8_code(float xi, float inv) {
    const float q = roundf(xi * inv);
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}
__device__ __forceinline__ void hc_q8_1_store_i8(float xi, HcQ81* __restrict__ y, int ib, int lane) {
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = q8_1_finite(amax / 127.0f);
    y[ib].qs[lane] = hc_q8_code(xi, hc_q8_inv(d));
    if (lane == 0) y[ib].ds = q8_1_ds(d, 0.0f);   // (the sum: no reader)
}

// native_quantize_q8_1's arithmetic (its file is built with --use_fast_math: approximate flush-to-zero divisions)
__device__ __forceinline__ float div_approx_ftz(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ void hc_q8_1_store_native(float xi, HcQ81* __restrict__ y, int ib, int lane) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(div_approx_ftz(amax, 127.0f));
    int8_t q = 0;
    if (amax != 0.0f) {
        const float v = roundf(div_approx_ftz(xi, d));
        q = (int8_t) (v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v);
    }
    y[ib].qs[lane] = q;
    if (lane == 0) y[ib].ds = q8_1_ds(d, sum);
}

// A read without a router that writes xq, up slices of whole q8_1 blocks: the epilogue's warps write them (each warp
// stores 32 consecutive values of one token: T * nc is a multiple of 32 and THREADS of 32)
__device__ __forceinline__ bool up_q8_inline(const HcFusedArgs& a, int c0, int nc) {
    return a.xq != nullptr && a.w_router == nullptr && nc == 32 && c0 % 32 == 0;
}

// A read without a router that writes xq: per q8_1 block of a token row, the columns of the up slices done so far
// (the slice that completes a block quantizes it for every token and zeroes its count)
// consecutive reads (and the tiles of one wide window, which run side by side) take different counter sets: a read's
// CTAs claim work before the previous kernel is done
constexpr int NSLOT = kHcMaxWindow / MAXT;
__device__ unsigned g_hc_q8cnt[NSLOT][N / 32];

// The up slice's mixed columns are written: count them per q8_1 block, and the slice that completes a block writes its
// q8_1 rows (on the stored values: the same bits as native_quantize_q8_1).
template <int T>
__device__ void hc_up_q8(const HcFusedArgs& a, int c0, int nc, int tid, unsigned* __restrict__ cnt) {
    __shared__ int s_done[4];
    const int j0 = c0 / 32, nj = (c0 + nc - 1) / 32 - j0 + 1;   // nc <= 32 * 3 + 1
    __threadfence();
    __syncthreads();
    if (tid < nj) {
        const int j = j0 + tid, lo = max(c0, 32 * j), hi = min(c0 + nc, 32 * j + 32);
        const unsigned n = (unsigned) (hi - lo);
        const bool done = atomicAdd(&cnt[j], n) + n == 32u;
        if (done) {
            cnt[j] = 0;
            __threadfence();
        }
        s_done[tid] = done;
    }
    __syncthreads();
    for (int w = tid >> 5; w < nj * T; w += WARPS) {
        const int jj = w / T, k = w - jj * T;
        if (!s_done[jj]) continue;
        const int q = k * (N / 32) + j0 + jj;
        hc_q8_1_store_native(__ldcg(a.mixed + (size_t) q * 32 + (tid & 31)), static_cast<HcQ81*>(a.xq), q, tid & 31);
    }
}

// each counter in its own 256-byte block: the CTAs polling one do not queue behind the atomics on another
struct alignas(256) HcCtr {
    unsigned v;
};
struct HcSync {
    HcCtr q, down, up, exit, epoch;
};
__device__ HcSync g_hc_sync[NSLOT];
static_assert(sizeof(g_hc_q8cnt) / sizeof(g_hc_q8cnt[0]) == NSLOT, "a q8_1 count set per counter set");

// A tensor map as a kernel argument. The descriptor type is aligned more strictly than the hardware needs on newer
// toolkits, and a by-value argument with that alignment is not representable on every host compiler, so the argument
// carries the bytes at the boundary the hardware requires and the kernel reads them as descriptors.
struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor's size");

struct HcLaunch {
    HcFusedArgs a;
    int nb;          // CTAs (one per SM)
    int slot;        // counter set
    int nu;          // up slices (0: every CTA past the down items)
    unsigned long long* dbg;   // bench only: per-CTA phase times [nb][16]
    int early;       // 1: the next kernel let in at the start; 2: once the previous kernel is done
    int chain;       // a later tile of a wide window: no wait at the start (the first tile's wait covers the kernel
                     // before the read), the previous tile awaited at the end instead
    float* cnp;      // [MAXT][CN_HS][CN_ROWS] the down items' dot products
    float* cns;      // [MAXT][CN_HS] the half-streams' sums of squares
    float* t10_dummy;                      // [NE] fixed logits for the top-10's dry run
    float* t10_scratch;                    // [nb][2 * KT] its outputs
    unsigned long long* lg64;              // [MAXT][NE] logits tagged with the read's epoch (tag << 32 | f32 bits)
    TmaDesc tm[6];   // q_down, s_down, q_inject, s_inject by four rows; q_up, s_up
};

// cuda.h gives the descriptor its alignas only when the compiler reports a C++11 __cplusplus, which MSVC does not
// unless the build passes /Zc:__cplusplus. A descriptor off the boundary faults when the kernel reads it, so the build
// says so at compile time rather than at launch. The boundary is named here rather than taken from the header, whose
// spelling of it changed between toolkit versions; 64 is what the hardware requires, and the newer toolkits align
// the type more strictly, which satisfies it.
static_assert(alignof(CUtensorMap) >= 64, "CUtensorMap lost its alignas: the build needs /Zc:__cplusplus");
static_assert(offsetof(HcLaunch, tm) % 64 == 0, "the TMA descriptors must sit on the map boundary");

}  // namespace
}  // namespace xolotl::kernels
