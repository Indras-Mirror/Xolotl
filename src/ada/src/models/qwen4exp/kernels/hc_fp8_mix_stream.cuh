// src/models/qwen4exp/kernels/hc_fp8_mix_stream.cuh - the stream route of hc_fp8_mix.cu for one or two tokens:
// combine, codes, down product and SiLU in one kernel, on the encoded route's segments.
#pragma once

#include "hc_fp8_mix_encoded.cuh"
#include "hc_fp8_mix_io.cuh"

#include "xolotl/kernels/fp8_tma/fp8_gemm.cuh"
#include "xolotl/kernels/pdl.hpp"

namespace xolotl::kernels {
namespace {

// ---- m <= 2: the stream route ---------------------------------------------------------------------------------------
//
// The encoded route's arithmetic at a few tokens in two kernels, so a token's bits do not depend on its window's size:
// its rows, E4M3 codes and segment scales are formed as combine_stream_encode forms them, its down partials are
// down_small's MMA chains (16 k32 steps a K segment; the window's other rows are zero), finish_small_down's reduction
// and SiLU follow in the same CTA, and grouped_up_kernel quantizes the rank vector and runs the up product.

// wider windows than kStreamColumns take the encoded route
using hi::kStreamColumns;
using hi::kDownParts;
constexpr int kDownSegmentK = G::kTotal / kDownParts, kDownSteps = kDownSegmentK / 32;
constexpr int kDownRowsPerCta = 8, kDownWeightBytes = kDownRowsPerCta * G::kTotal;
static_assert(kDownParts == Segment<16, 16>::kSegmentPartitions && G::kRank / kDownRowsPerCta == 32);

template <int Columns>
constexpr int stream_down_shared_bytes() { return kDownWeightBytes + Columns * G::kTotal; }

// One CTA owns eight rank rows and every K segment.  Its 1024 threads form four 256-thread groups, a stream each, that
// repeat combine_stream_encode's CTA for every token; warps 0..15 then run a K segment's MMA chain each.  The staged and
// normalized rows are written by lane `blockIdx.x` of every warp (the 32 CTAs share the writes); the injection dots by
// CTA j for the injection row j.
template <int Columns, Mode M, bool Inject>
__global__ __launch_bounds__(1024, 1) void combine_stream_down(Inputs o, const std::uint8_t* down_codes,
                                                                const Bf* down_scales, const Bf* inject_w, float* staged,
                                                                Bf* normalized, float* values, float* inject_out) {
    constexpr int H = G::kWidth, R = G::kRank, K = G::kTotal, Parts = kDownParts, Rows = kDownRowsPerCta;
    // Not down_small's `storage`: EDG reads same-named extern __shared__ arrays across one TU's kernels as one
    // entity, and 16 against its 128 is an error when nvcc's host compiler is clang.
    extern __shared__ __align__(16) unsigned char stream_storage[];
    std::uint8_t* weights = stream_storage;                    // [part][k32 step][row][32], then the partials
    std::uint8_t* codes = stream_storage + kDownWeightBytes;   // [Columns][K]
    __shared__ float sums[Columns][4][8], inverse[Columns][4], maxima[Columns][32], dots[Columns][32], scales[Columns][Parts], inject_parts[Columns][Parts];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, s = tid / 256, i = tid % 256;
    const int row0 = blockIdx.x * Rows;
    // the CTA's down rows, before the wait
    for (int c = tid; c < Rows * K / 16; c += 1024) {
        const int g = c / (K / 16), kc = c % (K / 16);   // row, 16-byte chunk of the row
        const int part = kc / (kDownSegmentK / 16), step = kc / 2 % kDownSteps, half = kc % 2;
        cp_async<16, Cache::cg>(weights + ((part * kDownSteps + step) * Rows + g) * 32 + half * 16,
                                down_codes + (std::size_t) (row0 + g) * K + kc * 16);
    }
    cp_commit();
    const bool injects = Inject && blockIdx.x < 4;
    uint4 iw{};
    if (injects) iw = load_ldg<uint4>(inject_w + (blockIdx.x * 4 + s) * H + i * 8);
    float gain[8];   // the norm gain, a weight: before the wait too
    gain8(o.w_norm + s * H + i * 8, gain);
    if (tid == 0) trigger_dependents();
    wait_for_dependencies();
    const bool writer = lane == (int) blockIdx.x;
    // The routed experts' combine once a feature (the four stream groups read the same block output), every pick's
    // loads in flight together; the stream groups read it from shared memory.
    __shared__ __align__(16) float formed[M == Mode::Parts ? Columns : 1][M == Mode::Parts ? G::kWidth : 4];
    if constexpr (M == Mode::Parts) {
        static_assert(G::kWidth == 2 * 1024);
#pragma unroll
        for (int t = 0; t < Columns; ++t) *reinterpret_cast<float2*>(&formed[t][2 * tid]) = parts2(o, t, 2 * tid);
        __syncthreads();
    }
    // The window's tokens run each phase together (every token's loads in flight at once, three barriers for the whole
    // window); a token's arithmetic is the same chain whatever the window's width.
    float v[Columns][8], sum[Columns];
#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        sum[t] = 0;
        combine8<M>(o, t, t * 4 + s, i * 8, v[t], sum[t], staged != nullptr && writer ? staged : nullptr,
                    M == Mode::Parts ? formed[t] : nullptr);
        // block_reduce_sum<256> over the stream's group
        sum[t] = warp_reduce_sum(sum[t]);
        if (lane == 0) sums[t][s][i / 32] = sum[t];
    }
    __syncthreads();
    if (i < 32) {
#pragma unroll
        for (int t = 0; t < Columns; ++t) {
            float x = i < 8 ? sums[t][s][i] : 0.0f;
            x = warp_reduce_sum<8>(x);
            if (i == 0) inverse[t][s] = rsqrtf(x * (1.F / H) + o.epsilon);
        }
    }
    __syncthreads();
    Bf16x8Pack xn[Columns];
#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        const int row = t * 4 + s;
        xn[t] = normalize8(v[t], gain, inverse[t][s]);
        if (writer) store_vec(normalized + (std::int64_t) row * H + i * 8, load_vec<uint4>(&xn[t]));
        float2 x[4];
        float maximum = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            x[p] = __bfloat1622float2(xn[t].pair[p]);
            maximum = fmaxf(maximum, fmaxf(fabsf(x[p].x), fabsf(x[p].y)));
        }
        if (injects) {
            const auto w = load_vec<Bf16x8Pack>(&iw);
            float a = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                auto y = __bfloat1622float2(w.pair[p]);
                a = fmaf(x[p].x, y.x, a);
                a = fmaf(x[p].y, y.y, a);
            }
            a = warp_reduce_sum(a);
            if (lane == 0) dots[t][warp] = a;
        }
        maximum = warp_max(maximum);
        if (lane == 0) maxima[t][warp] = maximum;
    }
    __syncthreads();
    const int part = warp / 2;   // the stream's segment (two warps a segment)
#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        const float scale = fmaxf(maxima[t][2 * part], maxima[t][2 * part + 1]) / 448.F;
        if (tid == part * 64) {
            scales[t][part] = scale;
            if (injects) inject_parts[t][part] = dots[t][2 * part] + dots[t][2 * part + 1];
        }
        const float inv = scale > 0 ? 1.F / scale : 0;
        alignas(8) std::uint16_t bits[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 x = __bfloat1622float2(xn[t].pair[p]);
            bits[p] = __nv_cvt_float2_to_fp8x2(make_float2(x.x * inv, x.y * inv), __NV_SATFINITE, __NV_E4M3);
        }
        store_vec(codes + t * K + s * H + i * 8, load_vec<uint2>(bits));
    }
    if (injects) __syncthreads();   // inject_parts: written by each segment's first thread above, read by tid < Columns
    if (injects && tid < Columns) {
        float dot = 0;
#pragma unroll
        for (int part = 0; part < Parts; ++part) dot += inject_parts[tid][part];
        inject_out[tid * 4 + blockIdx.x] = dot;
    }
    cp_wait<0>();
    __syncthreads();
    const int g = lane / 4, q = lane % 4;
    float c[4]{};
    if (warp < Parts) {
#pragma unroll
        for (int j = 0; j < kDownSteps; ++j) {
            const std::uint8_t* wf = weights + ((warp * kDownSteps + j) * Rows + g) * 32;
            unsigned a0 = 0, a2 = 0;
            if (g < Columns) {
                const std::uint8_t* xr = codes + g * K + warp * kDownSegmentK + 32 * j;
                a0 = *reinterpret_cast<const unsigned*>(xr + 4 * q);
                a2 = *reinterpret_cast<const unsigned*>(xr + 16 + 4 * q);
            }
            mma_fp8_e4m3(c[0], c[1], c[2], c[3], a0, 0U, a2, 0U, *reinterpret_cast<const unsigned*>(wf + 4 * q),
                         *reinterpret_cast<const unsigned*>(wf + 16 + 4 * q));
        }
    }
    __syncthreads();   // the weights are read: their space takes the partials [part][Columns][Rows]
    float* partial = reinterpret_cast<float*>(stream_storage);
    if (warp < Parts && g < Columns) {
        partial[(warp * Columns + g) * Rows + 2 * q] = c[0];
        partial[(warp * Columns + g) * Rows + 2 * q + 1] = c[1];
    }
    __syncthreads();
    if (tid < Columns * Rows) {
        const int t = tid / Rows, r = tid % Rows;
        float sum = 0;
#pragma unroll
        for (int part = 0; part < Parts; ++part) sum = fmaf(partial[(part * Columns + t) * Rows + r], scales[t][part], sum);
        values[t * R + row0 + r] = silu(sum * __bfloat162float(down_scales[row0 + r]) * .25F);
    }
}

}  // namespace
}  // namespace xolotl::kernels
