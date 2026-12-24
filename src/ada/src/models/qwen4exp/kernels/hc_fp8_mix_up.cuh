// src/models/qwen4exp/kernels/hc_fp8_mix_up.cuh - the up products of hc_fp8_mix.cu, with the gate and mix
// epilogue (ported from NInfer, Apache-2.0: see hc_fp8_mix.cu's head and THIRD_PARTY_LICENSES).
#pragma once

#include "hc_fp8_mix_io.cuh"

#include "xolotl/kernels/fp8_tma/fp8_gemm.cuh"
#include "xolotl/kernels/pdl.hpp"

namespace xolotl::kernels {
namespace {

// ---- the up products --------------------------------------------------------------------------------------------

template <class Sg, int Tokens>
struct GroupedUpSchedule : Fp8A8MmaSchedule<Tokens, 32, Sg::kUpGroup, Tokens / 16, 64 / Tokens, 2, 2, Cache::cg,
                                            Cache::ca, Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast> {
    static constexpr int kStages = Sg::kRank == Sg::kUpGroup ? 1 : 2;
    static constexpr int kScaleOffset = kStages * (Tokens + 32) * Sg::kUpGroup;
    static constexpr int kWeightScaleOffset = kScaleOffset + Tokens * (Sg::kRank / Sg::kUpGroup) * 4;
    static constexpr int kNormalizedOffset = kWeightScaleOffset + 32 * 2;
    static constexpr int kSharedBytes = kNormalizedOffset + Tokens * 32 * 2;
};

// Scales and normalized values enter shared memory with the first K group.
// Latent (the stream route): the rank vector arrives as FP32 values (finish_small_down's SiLU outputs) and is quantized
// here as finish_small_down quantizes it; the staged rows are copied to `updated`.
template <class Sg, int Tokens, bool Latent>
__global__ __launch_bounds__(128, 2) void grouped_up_kernel(const std::uint8_t* input, const float* input_scales,
                                                            const std::uint8_t* weights, const Bf* weight_scales,
                                                            UpOutput output, const float* latent, const float* staged,
                                                            float* updated) {
    using S = GroupedUpSchedule<Sg, Tokens>;
    constexpr int Rows = S::kBlockRows, Group = Sg::kUpGroup, Groups = Sg::kRank / Group;
    constexpr int Threads = S::kThreads;
    static_assert(Sg::kRank % Group == 0);
    static_assert(A8UpEpilogue<>::template kSharedBytes<S> <= S::kScaleOffset);
    auto* shared = shared_storage<S::kSharedBytes>();
    auto* x = shared;
    auto* w = x + S::kStages * Tokens * Group;
    auto* scales = reinterpret_cast<float*>(shared + S::kScaleOffset);
    auto* row_scales = reinterpret_cast<Bf*>(shared + S::kWeightScaleOffset);
    auto* normalized = reinterpret_cast<Bf*>(shared + S::kNormalizedOffset);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row_begin = blockIdx.x * Rows;
    if constexpr (!Latent) {   // blockIdx.y: the window's tile of Tokens columns (a column's products are its own)
        const int c0 = (int) blockIdx.y * Tokens;
        input += (std::size_t) c0 * Sg::kRank;
        input_scales += (std::size_t) c0 * Groups;
        output.z += (std::int64_t) c0 * Sg::kTotal;
        output.x += (std::int64_t) c0 * Sg::kWidth;
        output.columns = min(Tokens, output.columns - c0);
    }
    const auto stage_weight = [&](int slot, int group) {
#pragma unroll
        for (int i = 0; i < Rows * (Group / 16) / Threads; ++i) {
            const int row = tid / (Group / 16) + i * Threads / (Group / 16);
            const int k = tid % (Group / 16) * 16;
            const int parent = row / (Rows / 4) * Sg::kWidth + row_begin / 4 + row % (Rows / 4);
            cp_async<16, Cache::cg>(w + (slot * Rows + row) * Group + fp8_mma_shared_byte<S>(row, k),
                                    weights + parent * Sg::kRank + group * Group + k);
        }
    };
    const auto stage_input = [&](int slot, int group) {
#pragma unroll
        for (int i = 0; i < (Latent ? 0 : Tokens * (Group / 16) / Threads); ++i) {
            const int row = tid / (Group / 16) + i * Threads / (Group / 16);
            const int k = tid % (Group / 16) * 16;
            const bool valid = row < output.columns;
            cp_async_zfill<16, Cache::ca>(x + (slot * Tokens + row) * Group + fp8_mma_shared_byte<S>(row, k),
                                          input + (valid ? row : 0) * Sg::kRank + group * Group + k, valid ? 16 : 0);
        }
        if (group == 0) {
            if (!Latent && tid < Tokens * Groups / 4) {
                const int bytes = min(16, max(0, (output.columns * Groups - tid * 4) * 4));
                cp_async_zfill<16, Cache::ca>(scales + tid * 4, input_scales + (bytes ? tid * 4 : 0), bytes);
            }
            if (tid < Sg::kStreams)
                cp_async<16, Cache::ca>(row_scales + tid * (Rows / Sg::kStreams),
                                        weight_scales + tid * Sg::kWidth + row_begin / Sg::kStreams);
            if (tid < Tokens * Sg::kStreams) {
                const int token = tid / Sg::kStreams, stream = tid % Sg::kStreams;
                const bool valid = token < output.columns;
                cp_async_zfill<16, Cache::ca>(
                    normalized + A8UpEpilogue<>::template at<Tokens>(stream * (Rows / Sg::kStreams), token),
                    output.z + std::int64_t(valid ? token : 0) * Sg::kTotal + stream * Sg::kWidth + row_begin / Sg::kStreams,
                    valid ? 16 : 0);
            }
        }
    };
    const auto stage = [&](int slot, int group) {
        stage_weight(slot, group);
        stage_input(slot, group);
        cp_commit();
    };
    // Weight reads are independent of the preceding down projection.
    stage_weight(0, 0);
    if constexpr (Groups > 1) stage_weight(1, 1);
    // the next kernel (the q8_1 rows, then the attention or the MoE) stages its weights while this one finishes
    if (threadIdx.x == 0) trigger_dependents();
    wait_for_dependencies();
    stage_input(0, 0);
    cp_commit();
    if constexpr (Latent) {
        static_assert(Groups == 1 && 2 * Threads == Sg::kRank);
        __shared__ float maxima[Threads / 32];
        for (int t = 0; t < output.columns; ++t) {
            const float v0 = latent[t * Sg::kRank + tid], v1 = latent[t * Sg::kRank + Threads + tid];
            const float m = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
            if (lane == 0) maxima[warp] = m;
            __syncthreads();
            float maximum = maxima[0];
#pragma unroll
            for (int i = 1; i < Threads / 32; ++i) maximum = fmaxf(maximum, maxima[i]);
            const float scale = maximum > 0 ? maximum / 448.F : 0.F;
            const float inverse = scale > 0 ? 1.F / scale : 0.F;
            x[t * Group + fp8_mma_shared_byte<S>(t, tid)] = __nv_cvt_float_to_fp8(v0 * inverse, __NV_SATFINITE, __NV_E4M3);
            x[t * Group + fp8_mma_shared_byte<S>(t, Threads + tid)] =
                __nv_cvt_float_to_fp8(v1 * inverse, __NV_SATFINITE, __NV_E4M3);
            if (tid == 0) scales[t] = scale;
            __syncthreads();
        }
        if (staged != nullptr && tid < 32 * output.columns) {
            const int t = tid / 32, stream = tid % 32 / 8, f = tid % 8;
            const std::int64_t at = std::int64_t(t) * Sg::kTotal + stream * Sg::kWidth + row_begin / Sg::kStreams + f;
            updated[at] = staged[at];
        }
    }
    if constexpr (Groups > 1) {
        stage_input(1, 1);
        cp_commit();
    }
    float sum[S::kMmaTokens][S::kMmaRows][4]{};
#pragma unroll
    for (int group = 0; group < Groups; ++group) {
        const int slot = group % S::kStages;
        if (group + 2 <= Groups)
            cp_wait<1>();
        else
            cp_wait<0>();
        __syncthreads();
        float value[S::kMmaTokens][S::kMmaRows][4]{};
        fp8_mma_compute_stage<S>(x + slot * Tokens * Group, w + slot * Rows * Group, value, warp, lane);
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
            const float s0 = scales[token * Groups + group];
            const float s1 = scales[(token + 8) * Groups + group];
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                sum[mt][mr][0] = fmaf(value[mt][mr][0], s0, sum[mt][mr][0]);
                sum[mt][mr][1] = fmaf(value[mt][mr][1], s0, sum[mt][mr][1]);
                sum[mt][mr][2] = fmaf(value[mt][mr][2], s1, sum[mt][mr][2]);
                sum[mt][mr][3] = fmaf(value[mt][mr][3], s1, sum[mt][mr][3]);
            }
        }
        __syncthreads();
        if (group + 2 < Groups) stage(slot, group + 2);
    }
    const auto load = [&](int row, int token, int) {
        const auto z = load_vec<Pair>(normalized + A8UpEpilogue<>::template at<Tokens>(row, token));
        return typename A8UpEpilogue<>::GateInput{__bfloat1622float2(z),
                                                  __bfloat1622float2(*reinterpret_cast<const Pair*>(row_scales + row))};
    };
    A8UpEpilogue<>::template finish<S, true>(output, shared, sum, row_begin, 0, load);
}

// Weight-cached wide up kernel for m > 80: stages w_up (32 x 256 = 8 KiB) and its 32 BF16 row scales once into SMEM
// before wait_for_dependencies(), then sweeps Chunks sub-tiles of 16 tokens in ~15.1 KiB SMEM.
// Executes the exact GroupedUpSchedule<Sg, 16> MMA and A8UpEpilogue arithmetic bit for bit.
template <class Sg, int Chunks>
__global__ __launch_bounds__(128, 4) void grouped_up_wide_kernel(const std::uint8_t* input, const float* input_scales,
                                                                 const std::uint8_t* weights, const Bf* weight_scales,
                                                                 UpOutput output) {
    using S = GroupedUpSchedule<Sg, 16>;
    constexpr int Rows = S::kBlockRows, Group = Sg::kUpGroup, Tokens = 16, Threads = S::kThreads;
    static_assert(Sg::kRank == Group && Rows == 32);
    constexpr int kWBytes = Rows * Group;                               // 8192 B
    constexpr int kXBytes = Tokens * Group;                             // 4096 B
    constexpr int kEpiBytes = Rows * Tokens * 4;                        // 2048 B
    constexpr int kNormBytes = Tokens * Rows * 2;                       // 1024 B
    constexpr int kScaleBytes = Tokens * 4;                             // 64 B
    constexpr int kRowScaleBytes = Rows * 2;                            // 64 B
    constexpr int kSharedBytes = kWBytes + kXBytes + kEpiBytes + kNormBytes + kScaleBytes + kRowScaleBytes;
    auto* shared = shared_storage<kSharedBytes>();
    auto* w = shared;
    auto* x = w + kWBytes;
    auto* epi = x + kXBytes;
    auto* normalized = reinterpret_cast<Bf*>(epi + kEpiBytes);
    auto* scales = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(normalized) + kNormBytes);
    auto* row_scales = reinterpret_cast<Bf*>(reinterpret_cast<unsigned char*>(scales) + kScaleBytes);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row_begin = blockIdx.x * Rows;
    // Stage constant weights and row scales once before wait_for_dependencies().
#pragma unroll
    for (int i = 0; i < Rows * (Group / 16) / Threads; ++i) {
        const int row = tid / (Group / 16) + i * Threads / (Group / 16);
        const int k = tid % (Group / 16) * 16;
        const int parent = row / (Rows / 4) * Sg::kWidth + row_begin / 4 + row % (Rows / 4);
        cp_async<16, Cache::cg>(w + row * Group + fp8_mma_shared_byte<S>(row, k),
                                weights + parent * Sg::kRank + k);
    }
    if (tid < Sg::kStreams)
        cp_async<16, Cache::ca>(row_scales + tid * (Rows / Sg::kStreams),
                                weight_scales + tid * Sg::kWidth + row_begin / Sg::kStreams);
    cp_commit();
    if (tid == 0) trigger_dependents();
    wait_for_dependencies();
    const int total_columns = output.columns;
    const auto load = [&](int row, int token, int) {
        const auto z = load_vec<Pair>(normalized + A8UpEpilogue<>::template at<Tokens>(row, token));
        return typename A8UpEpilogue<>::GateInput{__bfloat1622float2(z),
                                                  __bfloat1622float2(*reinterpret_cast<const Pair*>(row_scales + row))};
    };
#pragma unroll 1
    for (int ch = 0; ch < Chunks; ++ch) {
        const int c0 = ((int) blockIdx.y * Chunks + ch) * Tokens;
        if (c0 >= total_columns) break;
        const int cols = min(Tokens, total_columns - c0);
        const std::uint8_t* const inp = input + (std::size_t) c0 * Sg::kRank;
        const float* const isc = input_scales + (std::size_t) c0;
        UpOutput sub_out{output.z + (std::int64_t) c0 * Sg::kTotal, output.x + (std::int64_t) c0 * Sg::kWidth, cols};
        if (ch > 0) __syncthreads();
#pragma unroll
        for (int i = 0; i < Tokens * (Group / 16) / Threads; ++i) {
            const int row = tid / (Group / 16) + i * Threads / (Group / 16);
            const int k = tid % (Group / 16) * 16;
            const bool valid = row < cols;
            cp_async_zfill<16, Cache::ca>(x + row * Group + fp8_mma_shared_byte<S>(row, k),
                                          inp + (valid ? row : 0) * Sg::kRank + k, valid ? 16 : 0);
        }
        if (tid < Tokens / 4) {
            const int bytes = min(16, max(0, (cols - tid * 4) * 4));
            cp_async_zfill<16, Cache::ca>(scales + tid * 4, isc + (bytes ? tid * 4 : 0), bytes);
        }
        if (tid < Tokens * Sg::kStreams) {
            const int token = tid / Sg::kStreams, stream = tid % Sg::kStreams;
            const bool valid = token < cols;
            cp_async_zfill<16, Cache::ca>(
                normalized + A8UpEpilogue<>::template at<Tokens>(stream * (Rows / Sg::kStreams), token),
                sub_out.z + std::int64_t(valid ? token : 0) * Sg::kTotal + stream * Sg::kWidth + row_begin / Sg::kStreams,
                valid ? 16 : 0);
        }
        cp_commit();
        cp_wait<0>();
        __syncthreads();
        float value[S::kMmaTokens][S::kMmaRows][4]{};
        fp8_mma_compute_stage<S>(x, w, value, warp, lane);
        float sum[S::kMmaTokens][S::kMmaRows][4]{};
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
            const float s0 = scales[token];
            const float s1 = scales[token + 8];
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                sum[mt][mr][0] = fmaf(value[mt][mr][0], s0, sum[mt][mr][0]);
                sum[mt][mr][1] = fmaf(value[mt][mr][1], s0, sum[mt][mr][1]);
                sum[mt][mr][2] = fmaf(value[mt][mr][2], s1, sum[mt][mr][2]);
                sum[mt][mr][3] = fmaf(value[mt][mr][3], s1, sum[mt][mr][3]);
            }
        }
        A8UpEpilogue<>::template finish<S, true>(sub_out, epi, sum, row_begin, 0, load);
    }
}

}  // namespace
}  // namespace xolotl::kernels
