// include/basalt/kernels/fp8_tma/fp8_gemm.cuh - NInfer's row-scaled E4M3 x E4M3 tensor-core GEMM (Apache-2.0, see
// THIRD_PARTY_LICENSES), ported verbatim: the schedules, the shared MMA stage and tile epilogue, the TMA-fed
// producer/consumer kernel with its split-K tail, and the cp.async kernel.  Fused callers (the hyper-connection mix)
// instantiate it with their own epilogues; plain callers use include/basalt/kernels/fp8_gemm.hpp.
// Sources: ninfer src/ops/linear/kernels/fp8/{fp8_schedule,fp8_operands,fp8_a8_mma_common,fp8_a8_tma_mma,
// fp8_a8_mma,fp8_template_launch}.cuh and src/ops/linear/common/{output,epilogue}.cuh.
//
// Operands: activation codes [tokens][k] E4M3 with one FP32 scale per token, weight codes [rows][k] E4M3 with one
// BF16 scale per row; out[token][row] = sum_k x[token][k] * w[row][k] * x_scale[token] * w_scale[row].
#pragma once

#include "basalt/kernels/fp8_tma/common.cuh"

#include <cstring>
#include <type_traits>

namespace basalt::kernels::fp8_tma {

// ---- schedules ----------------------------------------------------------------------------------------------------

enum class Fp8MmaFragmentPipeline : std::uint8_t { Serial, PingPong };
enum class Fp8MmaRaster : std::uint8_t { RowFast, TokenFast, Grouped };

template <int BlockTokens, int BlockRows, int BlockK, int WarpsTokens, int WarpsRows, int Stages, int MinBlocksPerSm,
          Cache WeightCache, Cache ActivationCache, Fp8MmaFragmentPipeline FragmentPipeline, Fp8MmaRaster Raster,
          int RasterGroupRows = 1>
struct Fp8A8MmaSchedule {
    static constexpr bool kTmaSwizzle = false;
    static constexpr int kStaticK = 0;
    static constexpr int kBlockTokens = BlockTokens;
    static constexpr int kBlockRows = BlockRows;
    static constexpr int kBlockK = BlockK;
    static constexpr int kWarpsTokens = WarpsTokens;
    static constexpr int kWarpsRows = WarpsRows;
    static constexpr int kStages = Stages;
    static constexpr int kMinBlocksPerSm = MinBlocksPerSm;
    static constexpr Cache kWeightCache = WeightCache;
    static constexpr Cache kActivationCache = ActivationCache;
    static constexpr Fp8MmaFragmentPipeline kFragmentPipeline = FragmentPipeline;
    static constexpr Fp8MmaRaster kRaster = Raster;
    static constexpr int kRasterGroupRows = RasterGroupRows;

    static constexpr int kWarps = kWarpsTokens * kWarpsRows;
    static constexpr int kThreads = kWarps * 32;
    static constexpr int kWarpTokens = kBlockTokens / kWarpsTokens;
    static constexpr int kWarpRows = kBlockRows / kWarpsRows;
    static constexpr int kMmaTokens = kWarpTokens / 16;
    static constexpr int kMmaRows = kWarpRows / 8;
    static constexpr int kMmaK = kBlockK / 32;
    static constexpr int kSegmentsPerRow = kBlockK / 16;
    static constexpr int kSharedBytes =
        (kStages * (kBlockTokens + kBlockRows) * kBlockK > kBlockTokens * (kBlockRows + 8) * 2
             ? kStages * (kBlockTokens + kBlockRows) * kBlockK
             : kBlockTokens * (kBlockRows + 8) * 2);

    static_assert(kBlockTokens > 0 && kBlockRows > 0 && kBlockK > 0);
    static_assert((kBlockTokens % kWarpsTokens) == 0 && (kBlockRows % kWarpsRows) == 0);
    static_assert((kWarpTokens % 16) == 0 && (kWarpRows % 8) == 0);
    static_assert((kBlockK % 32) == 0);
    static_assert((kSegmentsPerRow & (kSegmentsPerRow - 1)) == 0);
    static_assert(kStages >= 2 && kStages <= 8);
    static_assert(kMinBlocksPerSm >= 1);
    static_assert(kWarps >= 1 && kThreads <= 1024);
    static_assert(kSharedBytes <= 99 * 1024);
    static_assert(kRaster != Fp8MmaRaster::Grouped || kRasterGroupRows > 0);
};

template <int BlockTokens, int BlockRows, int BlockK, int WarpsTokens, int WarpsRows, int Stages, int MinBlocksPerSm,
          Fp8MmaRaster Raster = Fp8MmaRaster::TokenFast, int RasterGroupRows = 1>
struct Fp8A8TmaMmaSchedule
    : Fp8A8MmaSchedule<BlockTokens, BlockRows, BlockK, WarpsTokens, WarpsRows, Stages, MinBlocksPerSm, Cache::cg,
                       Cache::cg, Fp8MmaFragmentPipeline::PingPong, Raster, RasterGroupRows> {
    using Base = Fp8A8MmaSchedule<BlockTokens, BlockRows, BlockK, WarpsTokens, WarpsRows, Stages, MinBlocksPerSm,
                                  Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong, Raster, RasterGroupRows>;
    static constexpr bool kTmaSwizzle = true;
    static constexpr int kProducerThreads = 32;
    static constexpr int kConsumerWarps = Base::kWarps;
    static constexpr int kThreads = kProducerThreads + Base::kThreads;
    static constexpr int kStorageBytes = Base::kSharedBytes;
    static constexpr int kBarrierBytes = Stages * 2 * sizeof(std::uint64_t);
    static constexpr int kSharedBytes = kStorageBytes + kBarrierBytes;
    static constexpr int kSplitWaveCtas = 0;
    static constexpr int kReductionBlocks = 1;
    static_assert(BlockK == 64 || BlockK == 128);
    static_assert(BlockTokens <= 256 && BlockRows <= 256);
    static_assert(kThreads <= 1024 && kSharedBytes <= 99 * 1024);
};

// Split only an underfilled final wave. Earlier CTAs keep the full K loop and write their final outputs directly.
// WaveCtas describes the tuned resident grid.
template <class TmaSchedule, int WaveCtas, int MaxParts, int ReductionBlocks>
struct Fp8A8TmaSplitKSchedule : TmaSchedule {
    static constexpr int kSplitWaveCtas = WaveCtas;
    static constexpr int kMaxParts = MaxParts;
    static constexpr int kReductionBlocks = ReductionBlocks;
    static constexpr std::size_t kPartialBytes =
        std::size_t(WaveCtas) * TmaSchedule::kBlockTokens * TmaSchedule::kBlockRows * sizeof(float);
    static_assert(WaveCtas > 0 && MaxParts >= 2 && ReductionBlocks > 0);
    static_assert((TmaSchedule::kBlockTokens * TmaSchedule::kBlockRows) % (ReductionBlocks * 2) == 0);
};

// Shape instances retain measured compile-time K and token extents.
template <class Schedule, int K, int Capacity = 0, bool ExactTokens = false>
struct Fp8ScheduleInstance : Schedule {
    static_assert(K > 0 && K % 32 == 0);
    static constexpr int kStaticK = K;
    static constexpr int kTokenCapacity = Capacity;
    static constexpr bool kExactTokens = ExactTokens;
};

struct Fp8IdentityRows {
    static constexpr bool kPaired = false;
    static constexpr bool kContiguousPairs = true;
    __device__ __forceinline__ int weight_row(int begin, int row, int) const { return begin + row; }
};

// ---- operands and outputs -----------------------------------------------------------------------------------------

struct Fp8A8Operands {
    const std::uint8_t* x;
    const float* x_scales;
    const std::uint8_t* codes;
    const __nv_bfloat16* scales;
    int rows, k, tokens;
};

// Coordinates are logical output rows and tokens of the complete call.
struct LinearBf16Output {
    __nv_bfloat16* data;
    std::int32_t rows;
    __device__ __forceinline__ __nv_bfloat16* at(int row, int token) const {
        return data + static_cast<std::int64_t>(token) * rows + row;
    }
    __device__ __forceinline__ void store(int row, int token, float value) const { *at(row, token) = __float2bfloat16_rn(value); }
    __device__ __forceinline__ void store_vector(int row, int token, uint4 values) const { store_vec(at(row, token), values); }
};

struct LinearIdentityEpilogue {
    __device__ __forceinline__ float apply(int, int, float value) const { return value; }
};

template <int TileRows, class Output>
__device__ __forceinline__ auto linear_output_tile(Output output, int row_begin) {
    if constexpr (requires { output.template bind_tile<TileRows>(row_begin); })
        return output.template bind_tile<TileRows>(row_begin);
    else
        return output;
}

// A vector is already the final BF16 result. Output views without a vector store keep their scalar addressing.
template <class Output>
__device__ __forceinline__ void linear_store_bf16_vector(Output output, int row, int token, uint4 values) {
    if constexpr (requires { output.store_vector(row, token, values); }) {
        output.store_vector(row, token, values);
    } else {
        const unsigned words[]{values.x, values.y, values.z, values.w};
#pragma unroll
        for (int i = 0; i < 8; ++i)
            output.store(row + i, token,
                         __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(words[i / 2] >> ((i & 1) * 16)))));
    }
}

template <class Schedule, class Epilogue>
inline constexpr int linear_epilogue_bytes = [] {
    if constexpr (requires { Epilogue::template kSharedBytes<Schedule>; })
        return static_cast<int>(Epilogue::template kSharedBytes<Schedule>);
    else
        return 0;
}();

template <class Schedule, class Epilogue>
inline constexpr int linear_mma_shared_bytes = Schedule::kSharedBytes > linear_epilogue_bytes<Schedule, Epilogue>
                                                   ? Schedule::kSharedBytes
                                                   : linear_epilogue_bytes<Schedule, Epilogue>;

// ---- the shared MMA stage and tile epilogue (fp8_a8_mma_common.cuh) ----------------------------------------------

// Epilogues may consume adjacent aligned rows together; the scalar contract remains valid.
template <class Epilogue>
__device__ __forceinline__ float2 fp8_apply_row_pair(Epilogue epilogue, int row, int next_row, int token, float2 value) {
    if constexpr (requires { epilogue.apply_row_pair(row, token, value); }) {
        if (next_row == row + 1) return epilogue.apply_row_pair(row, token, value);
    }
    return make_float2(epilogue.apply(row, token, value.x), epilogue.apply(next_row, token, value.y));
}

template <class Schedule>
__device__ __forceinline__ int fp8_mma_shared_byte(int row, int logical_byte) {
    if constexpr (Schedule::kTmaSwizzle) {
        // TMA swizzles bits from the byte address, including the row's K stride.
        return logical_byte ^ ((((row * Schedule::kBlockK + logical_byte) >> 7) & (Schedule::kSegmentsPerRow - 1)) << 4);
    }
    const int logical_segment = logical_byte >> 4;
    const int byte_in_segment = logical_byte & 15;
    const int physical_segment = logical_segment ^ (row & (Schedule::kSegmentsPerRow - 1));
    return physical_segment * 16 + byte_in_segment;
}

template <class Schedule>
__device__ __forceinline__ void fp8_mma_tile_coordinates(std::int32_t linear, std::int32_t row_tiles,
                                                         std::int32_t token_tiles, std::int32_t& row_tile,
                                                         std::int32_t& token_tile) {
    if constexpr (Schedule::kRaster == Fp8MmaRaster::RowFast) {
        token_tile = linear / row_tiles;
        row_tile = linear - token_tile * row_tiles;
    } else if constexpr (Schedule::kRaster == Fp8MmaRaster::TokenFast) {
        row_tile = linear / token_tiles;
        token_tile = linear - row_tile * token_tiles;
    } else {
        constexpr int group_rows = Schedule::kRasterGroupRows;
        const std::int32_t group_span = group_rows * token_tiles;
        const std::int32_t group = linear / group_span;
        const std::int32_t first_row = group * group_rows;
        const std::int32_t active_rows = min(group_rows, row_tiles - first_row);
        const std::int32_t within = linear - group * group_span;
        row_tile = first_row + within % active_rows;
        token_tile = within / active_rows;
    }
}

template <class Schedule>
__device__ __forceinline__ void fp8_mma_compute_stage(const std::uint8_t* activation_stage,
                                                      const std::uint8_t* weight_stage,
                                                      float (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4],
                                                      int warp, int lane) {
    constexpr int BK = Schedule::kBlockK;
    const int warp_token = warp / Schedule::kWarpsRows;
    const int warp_row = warp % Schedule::kWarpsRows;
    const int a_matrix = lane >> 3;
    const int a_row_offset = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int b_row_offset = lane & 7;
    const int b_column_byte = ((lane >> 3) & 1) * 16;
    auto load_fragments = [&](int k_step, unsigned(&a_fragments)[Schedule::kMmaTokens][4],
                              unsigned(&b_fragments)[Schedule::kMmaRows][2]) {
#pragma unroll
        for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
            const int row = warp_token * Schedule::kWarpTokens + mma_token * 16 + a_row_offset;
            const int logical_byte = k_step * 32 + a_column_byte;
            const int physical_byte = fp8_mma_shared_byte<Schedule>(row, logical_byte);
            ldmatrix_x4(a_fragments[mma_token][0], a_fragments[mma_token][1], a_fragments[mma_token][2],
                        a_fragments[mma_token][3], smem_addr(activation_stage + row * BK + physical_byte));
        }
#pragma unroll
        for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
            const int row = warp_row * Schedule::kWarpRows + mma_row * 8 + b_row_offset;
            const int logical_byte = k_step * 32 + b_column_byte;
            const int physical_byte = fp8_mma_shared_byte<Schedule>(row, logical_byte);
            ldmatrix_x2(b_fragments[mma_row][0], b_fragments[mma_row][1],
                        smem_addr(weight_stage + row * BK + physical_byte));
        }
    };

    if constexpr (Schedule::kFragmentPipeline == Fp8MmaFragmentPipeline::PingPong) {
        unsigned a_fragments[2][Schedule::kMmaTokens][4];
        unsigned b_fragments[2][Schedule::kMmaRows][2];
        load_fragments(0, a_fragments[0], b_fragments[0]);
#pragma unroll
        for (int k_step = 0; k_step < Schedule::kMmaK; ++k_step) {
            const int slot = k_step & 1;
            if (k_step + 1 < Schedule::kMmaK) load_fragments(k_step + 1, a_fragments[slot ^ 1], b_fragments[slot ^ 1]);
#pragma unroll
            for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
#pragma unroll
                for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
                    mma_fp8_e4m3(accumulators[mma_token][mma_row][0], accumulators[mma_token][mma_row][1],
                                 accumulators[mma_token][mma_row][2], accumulators[mma_token][mma_row][3],
                                 a_fragments[slot][mma_token][0], a_fragments[slot][mma_token][1],
                                 a_fragments[slot][mma_token][2], a_fragments[slot][mma_token][3],
                                 b_fragments[slot][mma_row][0], b_fragments[slot][mma_row][1]);
                }
            }
        }
    } else {
        unsigned a_fragments[Schedule::kMmaTokens][4];
        unsigned b_fragments[Schedule::kMmaRows][2];
#pragma unroll
        for (int k_step = 0; k_step < Schedule::kMmaK; ++k_step) {
            load_fragments(k_step, a_fragments, b_fragments);
#pragma unroll
            for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
#pragma unroll
                for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
                    mma_fp8_e4m3(accumulators[mma_token][mma_row][0], accumulators[mma_token][mma_row][1],
                                 accumulators[mma_token][mma_row][2], accumulators[mma_token][mma_row][3],
                                 a_fragments[mma_token][0], a_fragments[mma_token][1], a_fragments[mma_token][2],
                                 a_fragments[mma_token][3], b_fragments[mma_row][0], b_fragments[mma_row][1]);
                }
            }
        }
    }
}

template <class Schedule, bool FullTokens, class Epilogue, class Output, class RowPolicy>
__device__ __forceinline__ void fp8_finish_mma_tile(Output output, Epilogue epilogue, RowPolicy row_policy,
                                                    unsigned char* shared_raw,
                                                    float (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4],
                                                    const float* activation_scales,
                                                    const __nv_bfloat16* weight_scales, int row_begin,
                                                    int token_begin, int rows, int tokens, int warp, int lane) {
    constexpr bool PairRows = RowPolicy::kPaired;
    constexpr int BM = Schedule::kBlockTokens, BN = Schedule::kBlockRows;
    constexpr int producers = [] {
        if constexpr (requires { Schedule::kProducerThreads; })
            return Schedule::kProducerThreads;
        else
            return 0;
    }();
    constexpr int THREADS = Schedule::kThreads - producers;
    const int tid = warp * 32 + lane;
    const int warp_token = warp / Schedule::kWarpsRows;
    const int warp_row = warp % Schedule::kWarpsRows;
    constexpr bool collective = requires {
        epilogue.template finish_tile<Schedule, FullTokens>(output, shared_raw, accumulators, row_begin, token_begin,
                                                            rows, tokens);
    };
    static_assert(!PairRows || collective, "paired rows require a collective epilogue");
    const int accumulator_token = lane >> 2;
    const int accumulator_row = 2 * (lane & 3);
    constexpr int output_stride = BN + 8;
    auto* shared_output = reinterpret_cast<__nv_bfloat16*>(shared_raw);
#pragma unroll
    for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
        const int token0 = token_begin + warp_token * Schedule::kWarpTokens + mma_token * 16 + accumulator_token;
        const int token1 = token0 + 8;
        const float activation_scale0 = (FullTokens || token0 < tokens) ? __ldg(activation_scales + token0) : 0.0F;
        const float activation_scale1 = (FullTokens || token1 < tokens) ? __ldg(activation_scales + token1) : 0.0F;
#pragma unroll
        for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
            const int local_row0 = warp_row * Schedule::kWarpRows + mma_row * 8 + accumulator_row;
            const int parent_row0 = row_policy.weight_row(row_begin, local_row0, rows);
            const int parent_row1 = row_policy.weight_row(row_begin, local_row0 + 1, rows);
            const float2 weight_scale = [&] {
                if constexpr (requires { RowPolicy::kContiguousPairs; }) {
                    if constexpr (RowPolicy::kContiguousPairs)
                        return bf16x2_bits_to_float2(load_ldg<std::uint32_t>(weight_scales + parent_row0));
                }
                return make_float2(__bfloat162float(weight_scales[parent_row0]),
                                   __bfloat162float(weight_scales[parent_row1]));
            }();
            float value00 = accumulators[mma_token][mma_row][0] * activation_scale0 * weight_scale.x;
            float value01 = accumulators[mma_token][mma_row][1] * activation_scale0 * weight_scale.y;
            float value10 = accumulators[mma_token][mma_row][2] * activation_scale1 * weight_scale.x;
            float value11 = accumulators[mma_token][mma_row][3] * activation_scale1 * weight_scale.y;
            if constexpr (collective) {
                accumulators[mma_token][mma_row][0] = value00;
                accumulators[mma_token][mma_row][1] = value01;
                accumulators[mma_token][mma_row][2] = value10;
                accumulators[mma_token][mma_row][3] = value11;
            } else {
                if (FullTokens || token0 < tokens) {
                    const float2 value =
                        fp8_apply_row_pair(epilogue, parent_row0, parent_row1, token0, make_float2(value00, value01));
                    value00 = value.x;
                    value01 = value.y;
                }
                if (FullTokens || token1 < tokens) {
                    const float2 value =
                        fp8_apply_row_pair(epilogue, parent_row0, parent_row1, token1, make_float2(value10, value11));
                    value10 = value.x;
                    value11 = value.y;
                }
                auto* destination0 = reinterpret_cast<__nv_bfloat162*>(shared_output +
                                                                        (token0 - token_begin) * output_stride + local_row0);
                auto* destination1 = reinterpret_cast<__nv_bfloat162*>(shared_output +
                                                                        (token1 - token_begin) * output_stride + local_row0);
                *destination0 = __floats2bfloat162_rn(value00, value01);
                *destination1 = __floats2bfloat162_rn(value10, value11);
            }
        }
    }
    __syncthreads();

    if constexpr (collective) {
        epilogue.template finish_tile<Schedule, FullTokens>(output, shared_raw, accumulators, row_begin, token_begin,
                                                            rows, tokens);
    } else {
        constexpr int stored_rows = PairRows ? BN / 2 : BN;
        constexpr int vectors_per_token = stored_rows / 8;
        constexpr int output_vectors = BM * vectors_per_token;
        for (int task = tid; task < output_vectors; task += THREADS) {
            const int token_local = task / vectors_per_token;
            const int row_vector = task - token_local * vectors_per_token;
            const int token = token_begin + token_local;
            if (FullTokens || token < tokens) {
                const uint4 values = load_vec<uint4>(shared_output + token_local * output_stride + row_vector * 8);
                linear_store_bf16_vector(output, row_begin + row_vector * 8, token, values);
            }
        }
    }
}

// ---- the TMA kernel (fp8_a8_tma_mma.cuh) --------------------------------------------------------------------------

// A tensor map as kernel-argument bytes: CUtensorMap's own alignment is stricter than a by-value argument can carry on
// every host compiler, so the argument holds the bytes at the 64-byte boundary the hardware needs.
struct alignas(64) TmaMap {
    unsigned long long w[16];
    __device__ __forceinline__ const CUtensorMap* get() const { return reinterpret_cast<const CUtensorMap*>(w); }
};
static_assert(sizeof(TmaMap) == sizeof(CUtensorMap), "a map argument is the descriptor's size");

// aligned to the maps' own 64-byte boundary: MSVC cannot pass a by-value kernel argument aligned to 128
struct alignas(64) Fp8TmaDescriptors {
    TmaMap activation;
    TmaMap weight;
};

/// A 2D E4M3 tensor map over [rows][k] with a [block_rows][block_k] box (128B swizzle for 128-byte K boxes).
/// Aborts when the driver cannot encode it.
TmaMap fp8_tma_map(const std::uint8_t* pointer, int rows, int k, int block_rows, int block_k);

struct Fp8TmaSplitKPlan {
    int full_tiles = 0;
    int tail_tiles = 0;
    int split_ctas = 0;
    __host__ __device__ int parts(int tail) const { return split_ctas / tail_tiles + (tail < split_ctas % tail_tiles); }
    __host__ __device__ int first_part(int tail) const {
        const int extra = split_ctas % tail_tiles;
        return tail * (split_ctas / tail_tiles) + (tail < extra ? tail : extra);
    }
};

template <class Schedule>
inline Fp8TmaSplitKPlan fp8_tma_split_k_plan(int tiles, int k) {
    Fp8TmaSplitKPlan plan{tiles, 0, 0};
    if constexpr (Schedule::kSplitWaveCtas > 0) {
        const int tail = tiles % Schedule::kSplitWaveCtas;
        if (tail && tail <= Schedule::kSplitWaveCtas / 2) {
            const int max_parts = std::min(Schedule::kMaxParts, k / Schedule::kBlockK);
            if (max_parts >= 2) plan = {tiles - tail, tail, std::min(Schedule::kSplitWaveCtas, tail * max_parts)};
        }
    }
    return plan;
}

template <class Schedule, class Epilogue>
inline constexpr int fp8_tma_scratch_bytes = [] {
    constexpr int epilogue_bytes = [] {
        if constexpr (requires { Epilogue::template kSharedBytes<Schedule>; })
            return Epilogue::template kSharedBytes<Schedule>;
        else
            return 0;
    }();
    constexpr int bytes = Schedule::kStorageBytes > epilogue_bytes ? Schedule::kStorageBytes : epilogue_bytes;
    return (bytes + 127) / 128 * 128;
}();

template <class Schedule, bool FullTokens, class Output, class Epilogue, bool SplitK = false,
          class RowPolicy = Fp8IdentityRows>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void fp8_a8_tma_mma_kernel(
    const __grid_constant__ Fp8TmaDescriptors descriptors, Fp8A8Operands operands, Output output, Epilogue epilogue,
    RowPolicy row_policy, int token_offset, int count, Fp8TmaSplitKPlan plan, float* partials) {
    constexpr int BT = Schedule::kBlockTokens, BR = Schedule::kBlockRows;
    constexpr int BK = Schedule::kBlockK, S = Schedule::kStages;
    const int k = Schedule::kStaticK ? Schedule::kStaticK : operands.k;
    int tile = blockIdx.x, partial = -1, k_begin = 0, tiles_k = k / BK;
    if constexpr (SplitK) {
        if (tile >= plan.full_tiles) {
            partial = tile - plan.full_tiles;
            const int base = plan.split_ctas / plan.tail_tiles;
            const int extra = plan.split_ctas % plan.tail_tiles;
            const int longer = extra * (base + 1);
            const int tail = partial < longer ? partial / (base + 1) : extra + (partial - longer) / base;
            const int part = partial - plan.first_part(tail);
            const int parts = plan.parts(tail);
            tile = plan.full_tiles + tail;
            k_begin = tiles_k * part / parts;
            tiles_k = tiles_k * (part + 1) / parts - k_begin;
        }
    }
    const int row_tiles = operands.rows / BR, token_tiles = div_up(count, BT);
    int row_tile, token_tile;
    fp8_mma_tile_coordinates<Schedule>(tile, row_tiles, token_tiles, row_tile, token_tile);
    const int row_begin = row_tile * (BR / (RowPolicy::kPaired ? 2 : 1));
    const int token_begin = token_offset + token_tile * BT;

    extern __shared__ __align__(128) unsigned char fp8_tma_shared[];
    auto* activation = fp8_tma_shared;
    auto* weight = activation + S * BT * BK;
    auto* full = reinterpret_cast<std::uint64_t*>(fp8_tma_shared + fp8_tma_scratch_bytes<Schedule, Epilogue>);
    auto* empty = full + S;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < S; ++stage) {
            cta_mbarrier_init(full + stage, 1);
            cta_mbarrier_init(empty + stage, Schedule::kConsumerWarps);
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();

    if (threadIdx.x < Schedule::kProducerThreads) {
        if (threadIdx.x == 0) {
            for (int kt = 0; kt < tiles_k; ++kt) {
                const int stage = kt % S;
                cta_mbarrier_wait(empty + stage, 1U ^ ((kt / S) & 1U));
                cta_mbarrier_arrive_expect_tx(full + stage, (BT + BR) * BK);
                tma_load_2d(activation + stage * BT * BK, descriptors.activation.get(), (k_begin + kt) * BK,
                            token_begin, full + stage);
                if constexpr (RowPolicy::kPaired) {
                    constexpr int span = Schedule::kWarpRows / 2;
#pragma unroll
                    for (int local = 0; local < BR; local += span) {
                        tma_load_2d(weight + (stage * BR + local) * BK, descriptors.weight.get(), (k_begin + kt) * BK,
                                    row_policy.weight_row(row_begin, local, operands.rows), full + stage);
                    }
                } else {
                    tma_load_2d(weight + stage * BR * BK, descriptors.weight.get(), (k_begin + kt) * BK, row_begin,
                                full + stage);
                }
            }
        }
        return;
    }

    const int tid = static_cast<int>(threadIdx.x) - Schedule::kProducerThreads;
    const int warp = tid >> 5, lane = tid & 31;
    float accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};
    for (int kt = 0; kt < tiles_k; ++kt) {
        const int stage = kt % S;
        cta_mbarrier_wait(full + stage, (kt / S) & 1U);
        fp8_mma_compute_stage<Schedule>(activation + stage * BT * BK, weight + stage * BR * BK, accumulators, warp, lane);
        // Release only after every lane in this consumer warp has finished its shared reads.
        cta_fence_reads_before_refill();
        __syncwarp();
        if (lane == 0) cta_mbarrier_arrive(empty + stage);
    }
    if constexpr (SplitK) {
        if (partial >= 0) {
            // Raw FP32 accumulators; scales, epilogue and the final cast belong after the complete K reduction.
#pragma unroll
            for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
                const int token = warp / Schedule::kWarpsRows * Schedule::kWarpTokens + mt * 16 + lane / 4;
#pragma unroll
                for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
                    const int row = warp % Schedule::kWarpsRows * Schedule::kWarpRows + mr * 8 + 2 * (lane % 4);
                    float* destination = partials + std::size_t(partial) * BT * BR + token * BR + row;
                    *reinterpret_cast<float2*>(destination) = make_float2(accumulators[mt][mr][0], accumulators[mt][mr][1]);
                    *reinterpret_cast<float2*>(destination + 8 * BR) =
                        make_float2(accumulators[mt][mr][2], accumulators[mt][mr][3]);
                }
            }
            return;
        }
    }
    // All consumers must finish reading staged inputs before the epilogue reuses the storage.
    __syncthreads();
    fp8_finish_mma_tile<Schedule, FullTokens>(output, epilogue, row_policy, fp8_tma_shared, accumulators,
                                              operands.x_scales, operands.scales, row_begin, token_begin, operands.rows,
                                              token_offset + count, warp, lane);
}

template <class Schedule, class Output, class Epilogue, class RowPolicy>
__global__ void fp8_a8_tma_split_k_reduce(Fp8A8Operands p, const float* partials, Output output, Epilogue epilogue,
                                          RowPolicy row_policy, Fp8TmaSplitKPlan plan, int token_offset, int count) {
    constexpr int BT = Schedule::kBlockTokens, BR = Schedule::kBlockRows;
    constexpr int stored_rows = BR / (RowPolicy::kPaired ? 2 : 1);
    constexpr int chunk_elements = BT * stored_rows / Schedule::kReductionBlocks;
    const int tail = blockIdx.x / Schedule::kReductionBlocks;
    const int chunk = blockIdx.x % Schedule::kReductionBlocks;
    int row_tile, token_tile;
    fp8_mma_tile_coordinates<Schedule>(plan.full_tiles + tail, p.rows / BR, div_up(count, BT), row_tile, token_tile);
    const int first = plan.first_part(tail), parts = plan.parts(tail);
    const int row_begin = row_tile * stored_rows;
    const auto tile_output = linear_output_tile<stored_rows>(output, row_begin);
    for (int index = chunk * chunk_elements + threadIdx.x * 2; index < (chunk + 1) * chunk_elements;
         index += blockDim.x * 2) {
        const int token_local = index / stored_rows;
        const int token = token_offset + token_tile * BT + token_local;
        const int output_row = index % stored_rows;
        const int row = row_begin + output_row;
        if (token < token_offset + count) {
            const auto sum_pair = [&](int local_row) {
                float2 sum{};
                for (int part = 0; part < parts; ++part) {
                    const auto value = *reinterpret_cast<const float2*>(
                        partials + std::size_t(first + part) * BT * BR + token_local * BR + local_row);
                    sum.x += value.x;
                    sum.y += value.y;
                }
                const int parent = row_policy.weight_row(row_begin, local_row, p.rows);
                const float scale = p.x_scales[token];
                sum.x = sum.x * scale * __bfloat162float(p.scales[parent]);
                sum.y = sum.y * scale * __bfloat162float(p.scales[parent + 1]);
                return sum;
            };
            const float2 value = fp8_apply_row_pair(epilogue, row, row + 1, token, sum_pair(output_row));
            if constexpr (std::is_same_v<Output, LinearBf16Output>) {
                *reinterpret_cast<__nv_bfloat162*>(tile_output.at(row, token)) = __floats2bfloat162_rn(value.x, value.y);
            } else {
                tile_output.store(row, token, value.x);
                tile_output.store(row + 1, token, value.y);
            }
        }
    }
}

template <class Schedule, class Output, class Epilogue, class RowPolicy = Fp8IdentityRows>
void launch_fp8_a8_tma_mma(const Fp8A8Operands& p, Output output, Epilogue epilogue, cudaStream_t stream,
                           float* partials = nullptr, RowPolicy row_policy = {}) {
    constexpr int weight_span = RowPolicy::kPaired ? Schedule::kWarpRows / 2 : Schedule::kBlockRows;
    // Descriptors are launch-owned values, copied into kernel parameters during Graph capture.
    const Fp8TmaDescriptors descriptors{fp8_tma_map(p.x, p.tokens, p.k, Schedule::kBlockTokens, Schedule::kBlockK),
                                        fp8_tma_map(p.codes, p.rows, p.k, weight_span, Schedule::kBlockK)};
    for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const int blocks = p.rows / Schedule::kBlockRows * div_up(count, Schedule::kBlockTokens);
        const auto plan = fp8_tma_split_k_plan<Schedule>(blocks, p.k);
        const auto launch = [&]<bool Full, bool Split>() {
            constexpr auto kernel = fp8_a8_tma_mma_kernel<Schedule, Full, Output, Epilogue, Split, RowPolicy>;
            constexpr int bytes = fp8_tma_scratch_bytes<Schedule, Epilogue> + Schedule::kBarrierBytes;
            const int dynamic = prepare_shared<bytes, kernel, true>();
            const int grid = Split ? plan.full_tiles + plan.split_ctas : blocks;
            kernel<<<grid, Schedule::kThreads, dynamic, stream>>>(descriptors, p, output, epilogue, row_policy, offset,
                                                                  count, plan, partials);
            FP8_TMA_CUDA_CHECK(cudaGetLastError());
            if constexpr (Split) {
                fp8_a8_tma_split_k_reduce<Schedule><<<plan.tail_tiles * Schedule::kReductionBlocks, 256, 0, stream>>>(
                    p, partials, output, epilogue, row_policy, plan, offset, count);
                FP8_TMA_CUDA_CHECK(cudaGetLastError());
            }
        };
        if constexpr (Schedule::kSplitWaveCtas > 0) {
            if (plan.split_ctas) {
                if (count % Schedule::kBlockTokens == 0)
                    launch.template operator()<true, true>();
                else
                    launch.template operator()<false, true>();
                return;
            }
        }
        if (count % Schedule::kBlockTokens == 0)
            launch.template operator()<true, false>();
        else
            launch.template operator()<false, false>();
    });
}

// ---- the cp.async kernel (fp8_a8_mma.cuh) -------------------------------------------------------------------------

template <class Schedule, bool FullTokens, class Epilogue, class Output, class RowPolicy>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void fp8_a8_mma_kernel(
    Fp8A8Operands operands, Output output, Epilogue epilogue, RowPolicy row_policy, int token_offset, int count) {
    constexpr bool PairRows = RowPolicy::kPaired;
    const auto* __restrict__ activation_codes = operands.x;
    const auto* __restrict__ activation_scales = operands.x_scales;
    const auto* __restrict__ weight_codes = operands.codes;
    const auto* __restrict__ weight_scales = operands.scales;
    const int K = Schedule::kStaticK ? Schedule::kStaticK : operands.k;
    const int tokens = token_offset + count;
    const int TILES_K = K / Schedule::kBlockK;
    constexpr int BM = Schedule::kBlockTokens;
    constexpr int BN = Schedule::kBlockRows;
    constexpr int BK = Schedule::kBlockK;
    constexpr int S = Schedule::kStages;
    constexpr int THREADS = Schedule::kThreads;
    auto* shared_raw = shared_storage<linear_mma_shared_bytes<Schedule, Epilogue>>();
    auto* activation_shared = reinterpret_cast<std::uint8_t*>(shared_raw);
    auto* weight_shared = activation_shared + S * BM * BK;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row_tiles = operands.rows / BN;
    const int token_tiles = (count + BM - 1) / BM;
    int row_tile = 0;
    int token_tile = 0;
    fp8_mma_tile_coordinates<Schedule>(static_cast<int>(blockIdx.x), row_tiles, token_tiles, row_tile, token_tile);
    constexpr int rows_per_block = PairRows ? BN / 2 : BN;
    const int row_begin = row_tile * rows_per_block;
    const int token_begin = token_offset + token_tile * BM;

    auto stage_inputs = [&](int stage, int k_tile) {
        const int k_begin = k_tile * BK;
        auto* activation_stage = activation_shared + stage * BM * BK;
        auto* weight_stage = weight_shared + stage * BN * BK;
#pragma unroll 1
        for (int task = tid; task < BM * Schedule::kSegmentsPerRow; task += THREADS) {
            const int row = task / Schedule::kSegmentsPerRow;
            const int logical_segment = task - row * Schedule::kSegmentsPerRow;
            const int logical_byte = logical_segment * 16;
            const int physical_byte = fp8_mma_shared_byte<Schedule>(row, logical_byte);
            auto* destination = activation_stage + row * BK + physical_byte;
            const int token = token_begin + row;
            if constexpr (FullTokens) {
                cp_async<16, Schedule::kActivationCache>(
                    destination, activation_codes + static_cast<std::int64_t>(token) * K + k_begin + logical_byte);
            } else {
                const bool valid = token < tokens;
                cp_async_zfill<16, Schedule::kActivationCache>(
                    destination,
                    activation_codes + static_cast<std::int64_t>(valid ? token : 0) * K + k_begin + logical_byte,
                    valid ? 16 : 0);
            }
        }
#pragma unroll 1
        for (int task = tid; task < BN * Schedule::kSegmentsPerRow; task += THREADS) {
            const int row = task / Schedule::kSegmentsPerRow;
            const int logical_segment = task - row * Schedule::kSegmentsPerRow;
            const int logical_byte = logical_segment * 16;
            const int physical_byte = fp8_mma_shared_byte<Schedule>(row, logical_byte);
            const int weight_row = row_policy.weight_row(row_begin, row, operands.rows);
            cp_async<16, Schedule::kWeightCache>(weight_stage + row * BK + physical_byte,
                                                 weight_codes + static_cast<std::int64_t>(weight_row) * K + k_begin +
                                                     logical_byte);
        }
    };

#pragma unroll
    for (int stage = 0; stage < S; ++stage) {
        stage_inputs(stage, stage);
        cp_commit();
    }

    float accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};
#pragma unroll 1
    for (int k_tile = 0; k_tile < TILES_K; ++k_tile) {
        const int stage = k_tile % S;
        if (k_tile + S <= TILES_K)
            cp_wait<S - 1>();
        else
            cp_wait<0>();
        __syncthreads();
        fp8_mma_compute_stage<Schedule>(activation_shared + stage * BM * BK, weight_shared + stage * BN * BK,
                                        accumulators, warp, lane);
        __syncthreads();
        const int next_k_tile = k_tile + S;
        if (next_k_tile < TILES_K) {
            stage_inputs(stage, next_k_tile);
            cp_commit();
        }
    }

    fp8_finish_mma_tile<Schedule, FullTokens>(output, epilogue, row_policy, shared_raw, accumulators, activation_scales,
                                              weight_scales, row_begin, token_begin, operands.rows, tokens, warp, lane);
}

template <class Schedule, class Output, class Epilogue, class Rows = Fp8IdentityRows>
void launch_fp8_a8_mma(const Fp8A8Operands& p, Output output, Epilogue epilogue, cudaStream_t stream, Rows rows = {}) {
    for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const int blocks = p.rows / Schedule::kBlockRows * div_up(count, Schedule::kBlockTokens);
        const auto launch = [&]<bool Full>() {
            constexpr auto kernel = fp8_a8_mma_kernel<Schedule, Full, Epilogue, Output, Rows>;
            const int bytes = prepare_shared<linear_mma_shared_bytes<Schedule, Epilogue>, kernel>();
            kernel<<<blocks, Schedule::kThreads, bytes, stream>>>(p, output, epilogue, rows, offset, count);
            FP8_TMA_CUDA_CHECK(cudaGetLastError());
        };
        if (count % Schedule::kBlockTokens == 0)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    });
}

// ---- SwiGLU gate|up (ninfer src/ops/linear/swiglu/token_major_mma_epilogue.cuh) ------------------------------------

// Matching gate/up fragments belong to the same warp. The persistent weight planes are unchanged; only the CTA's logical
// load rows are reordered.
template <class Schedule>
struct SwiGluTokenMajorMmaRows {
    static_assert(Schedule::kWarpRows % 16 == 0);
    static constexpr bool kPaired = true;
    static constexpr bool kWarpPaired = true;
    static constexpr bool kContiguous = false;
    static constexpr bool kContiguousPairs = true;

    __device__ __forceinline__ int weight_row(int begin, int local_row, int rows) const {
        constexpr int half_warp = Schedule::kWarpRows / 2;
        const int warp = local_row / Schedule::kWarpRows;
        const int within = local_row % Schedule::kWarpRows;
        return begin + warp * half_warp + within % half_warp + (within >= half_warp ? rows / 2 : 0);
    }
};

struct SwiGluTokenMajorMmaEpilogue {
    __device__ __forceinline__ float apply_pair(int, int, float gate, float up) const { return silu(gate) * up; }

    template <class Schedule>
    static constexpr int kSharedBytes = Schedule::kBlockTokens * (Schedule::kBlockRows / 2 + 8) * 2;

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void finish_tile(Output output, unsigned char* scratch,
                                                float (&acc)[S::kMmaTokens][S::kMmaRows][4], int row_begin,
                                                int token_begin, int, int token_end) const {
        static_assert(S::kMmaRows % 2 == 0);
        constexpr int rows = S::kBlockRows / 2;
        constexpr int stride = rows + 8;
        constexpr int gate_fragments = S::kMmaRows / 2;
        constexpr int producers = [] {
            if constexpr (requires { S::kProducerThreads; })
                return S::kProducerThreads;
            else
                return 0;
        }();
        constexpr int threads = S::kThreads - producers;
        const int tid = static_cast<int>(threadIdx.x) - producers, warp = tid >> 5, lane = tid & 31;
        const auto synchronize = [] {
            if constexpr (producers)
                asm volatile("bar.sync 1, %0;" ::"r"(threads) : "memory");
            else
                __syncthreads();
        };
        const int wt = warp / S::kWarpsRows, wr = warp % S::kWarpsRows;
        auto* final_tile = reinterpret_cast<__nv_bfloat16*>(scratch);
        synchronize();
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int token = wt * S::kWarpTokens + mt * 16 + (lane >> 2);
#pragma unroll
            for (int mr = 0; mr < gate_fragments; ++mr) {
                const int row = wr * (S::kWarpRows / 2) + mr * 8 + 2 * (lane & 3);
                const auto& gate = acc[mt][mr];
                const auto& up = acc[mt][mr + gate_fragments];
                // Invalid token fragments never reach the output. Avoid their exp/div work while keeping every valid
                // gate/up pair in FP32 through the product.
                if (Full || token_begin + token < token_end)
                    *reinterpret_cast<__nv_bfloat162*>(final_tile + token * stride + row) =
                        __floats2bfloat162_rn(silu(gate[0]) * up[0], silu(gate[1]) * up[1]);
                if (Full || token_begin + token + 8 < token_end)
                    *reinterpret_cast<__nv_bfloat162*>(final_tile + (token + 8) * stride + row) =
                        __floats2bfloat162_rn(silu(gate[2]) * up[2], silu(gate[3]) * up[3]);
            }
        }
        synchronize();
        for (int item = tid; item < S::kBlockTokens * (rows / 8); item += threads) {
            const int token = item / (rows / 8), row = (item % (rows / 8)) * 8;
            if (Full || token_begin + token < token_end)
                linear_store_bf16_vector(output, row_begin + row, token_begin + token,
                                         load_vec<uint4>(final_tile + token * stride + row));
        }
    }
};

// ---- the shared expert's down product (ninfer moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_shared.cu) --------

// out[t][r] = routed[t][r] + beta[t] * value (FP32 rows of `rows`; routed may be null).
struct SharedF32Output {
    float* data;
    const float* beta;
    const float* routed;
    int rows;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        const int index = token * rows + row;
        const float local = routed ? routed[index] : 0;
        data[index] = fmaf(beta[token], value, local);
    }

    __device__ __forceinline__ void store_eight(int row, int token, const float* values) const {
        const int index = token * rows + row;
        const float weight = beta[token];
        const auto combine = [&](int offset) {
            const auto local = routed ? load_vec<float4>(routed + index + offset) : float4{};
            const auto part = load_vec<float4>(values + offset);
            return make_float4(fmaf(weight, part.x, local.x), fmaf(weight, part.y, local.y),
                               fmaf(weight, part.z, local.z), fmaf(weight, part.w, local.w));
        };
        store_vec(data + index, combine(0));
        store_vec(data + index + 4, combine(4));
    }
};

struct SharedA8Epilogue {
    template <class S>
    static constexpr int kSharedBytes = S::kBlockTokens * (S::kBlockRows + 8) * sizeof(float);

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void finish_tile(Output output, unsigned char* scratch,
                                                float (&acc)[S::kMmaTokens][S::kMmaRows][4], int row_begin,
                                                int token_begin, int, int token_end) const {
        constexpr int producers = [] {
            if constexpr (requires { S::kProducerThreads; })
                return S::kProducerThreads;
            else
                return 0;
        }();
        constexpr int threads = S::kThreads - producers;
        constexpr int stride = S::kBlockRows + 8;
        const int tid = threadIdx.x - producers, warp = tid / 32, lane = tid % 32;
        const int token = (warp / S::kWarpsRows) * S::kWarpTokens + lane / 4;
        const int row = (warp % S::kWarpsRows) * S::kWarpRows + 2 * (lane & 3);
        const auto synchronize = [] {
            if constexpr (producers)
                asm volatile("bar.sync 1, %0;" : : "r"(threads) : "memory");
            else
                __syncthreads();
        };
        auto* tile = reinterpret_cast<float*>(scratch);
        // The contraction has released its input staging. Transpose the FP32 fragments so each group of lanes can load
        // and store consecutive rows.
#pragma unroll
        for (int n = 0; n < S::kMmaTokens; ++n) {
            const int t = token + n * 16;
#pragma unroll
            for (int m = 0; m < S::kMmaRows; ++m) {
                const int r = row + m * 8;
                *reinterpret_cast<float2*>(tile + t * stride + r) = make_float2(acc[n][m][0], acc[n][m][1]);
                *reinterpret_cast<float2*>(tile + (t + 8) * stride + r) = make_float2(acc[n][m][2], acc[n][m][3]);
            }
        }
        synchronize();
        constexpr int vectors = S::kBlockRows / 8;
        for (int item = tid; item < S::kBlockTokens * vectors; item += threads) {
            const int t = item / vectors;
            const int r = (item % vectors) * 8;
            if (Full || token_begin + t < token_end) output.store_eight(row_begin + r, token_begin + t, tile + t * stride + r);
        }
    }
};

using Fp8A8T16R64K128 = Fp8A8MmaSchedule<16, 64, 128, 1, 2, 2, 4, Cache::cg, Cache::cg,
                                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;

}  // namespace basalt::kernels::fp8_tma
