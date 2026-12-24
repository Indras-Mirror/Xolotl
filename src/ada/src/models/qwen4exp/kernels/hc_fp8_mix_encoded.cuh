// src/models/qwen4exp/kernels/hc_fp8_mix_encoded.cuh - the route of more than two tokens of hc_fp8_mix.cu: the
// combine that encodes, the down product and its finish (ported from NInfer, Apache-2.0: see hc_fp8_mix.cu's head
// and THIRD_PARTY_LICENSES).
#pragma once

#include "hc_fp8_mix_io.cuh"

#include "xolotl/kernels/fp8_tma/fp8_gemm.cuh"
#include "xolotl/kernels/pdl.hpp"

namespace xolotl::kernels {
namespace {

// ---- m > 2: the combine and the encoded down (fused_prefill.cuh, small.cuh) ---------------------------------------

template <int Parts, int Rows>
struct Segment : G {
    static constexpr int kSegmentPartitions = Parts, kSegmentK = kTotal / Parts;
    static constexpr int kSmallRows = Rows, kUpGroup = kRank;
    static constexpr bool kTokenMajorPartials = true;
};

// One CTA owns a stream. Each K segment supplies its scale and BF16 injection partials to the down reduction.
template <class S, Mode M, bool Inject>
__global__ __launch_bounds__(256) void combine_stream_encode(Inputs o, const Bf* weight, std::uint8_t* codes,
                                                             float* controls, Bf* normalized) {
    constexpr int H = S::kWidth, Parts = S::kSegmentPartitions, LocalParts = Parts / 4;
    static_assert(Parts >= 4 && Parts <= 32);
    constexpr int WarpsPerPart = 8 / LocalParts;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, t = blockIdx.x / 4, s = blockIdx.x % 4;
    const int start = (t * 4 + s) * H + tid * 8;
    float sum = 0;
    const int row = t * 4 + s;
    float v[8];
    // the norm gain and the injection rows are weights, written only at load: loaded before the wait, they arrive
    // during the previous kernel's tail
    float gain[8];
    gain8(o.w_norm + s * H + tid * 8, gain);
    [[maybe_unused]] Bf16x8Pack iw[4];
    if constexpr (Inject) {
#pragma unroll
        for (int j = 0; j < 4; ++j) iw[j] = load_vec<Bf16x8Pack>(weight + (j * 4 + s) * H + tid * 8);
    }
    // a programmatic launch: the down kernel's blocks are scheduled at once and wait for this grid themselves
    if (tid == 0) trigger_dependents();
    wait_for_dependencies();
    combine8<M>(o, t, row, tid * 8, v, sum, M != Mode::None || o.R_out != o.R ? o.R_out : nullptr);
    __shared__ float sums[8], inverse, warp_maxima[8], warp_dots[4][8], segment_scales[LocalParts];
    sum = block_reduce_sum<256>(sum, sums);
    if (tid == 0) inverse = rsqrtf(sum * (1.F / H) + o.epsilon);
    __syncthreads();
    const Bf16x8Pack xn = normalize8(v, gain, inverse);
    store_vec(normalized + start, load_vec<uint4>(&xn));
    float2 x[4];
    float maximum = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        x[p] = __bfloat1622float2(xn.pair[p]);
        maximum = fmaxf(maximum, fmaxf(fabsf(x[p].x), fabsf(x[p].y)));
    }
    if constexpr (Inject) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const Bf16x8Pack& w = iw[j];
            float a = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                auto y = __bfloat1622float2(w.pair[p]);
                a = fmaf(x[p].x, y.x, a);
                a = fmaf(x[p].y, y.y, a);
            }
            a = warp_reduce_sum(a);
            if (lane == 0) warp_dots[j][warp] = a;
        }
    }
    maximum = warp_max(maximum);
    if (lane == 0) warp_maxima[warp] = maximum;
    __syncthreads();
    const int part = warp / WarpsPerPart, idx = t * Parts + s * LocalParts + part;
    if (warp % WarpsPerPart == 0) {
        if (lane == 0) {
            maximum = warp_maxima[warp];
#pragma unroll
            for (int i = 1; i < WarpsPerPart; ++i) maximum = fmaxf(maximum, warp_maxima[warp + i]);
            controls[idx] = segment_scales[part] = maximum / 448.F;
        }
        if constexpr (Inject)
            if (lane < 4) {
                float a = warp_dots[lane][warp];
#pragma unroll
                for (int i = 1; i < WarpsPerPart; ++i) a += warp_dots[lane][warp + i];
                controls[o.columns * Parts + idx * 4 + lane] = a;
            }
    }
    __syncthreads();
    const float inv = segment_scales[part] > 0 ? 1.F / segment_scales[part] : 0;
    alignas(8) std::uint16_t bits[4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
        bits[p] = __nv_cvt_float2_to_fp8x2(make_float2(x[p].x * inv, x[p].y * inv), __NV_SATFINITE, __NV_E4M3);
    store_vec(codes + start, load_vec<uint2>(bits));
}

// a stage for every K step of a partition (or 2 stages for wider tiles so SMEM stays compact):
// the first Ahead weight tiles are requested before the wait
#if XOLOTL_CUDA_CC >= 90
template <class Sg, int Columns, int Stages = Sg::kSegmentK / 128>
struct SmallDownSchedule : Fp8A8TmaMmaSchedule<Columns, Sg::kSmallRows, 128, Columns / 16, Sg::kSmallRows / 16,
                                               Stages, 1> {};

// Every CTA owns one fixed row/K partition and publishes raw FP32 partials.  The first stages' weight tiles are requested
// before the wait (a programmatic launch loads them during the combine), the combine's codes after it.
template <class Sg, int Columns, int Stages = Sg::kSegmentK / 128>
__global__ __launch_bounds__(SmallDownSchedule<Sg, Columns, Stages>::kThreads, 1) void down_small(
    const __grid_constant__ Fp8TmaDescriptors maps, float* partials, int columns) {
    if (threadIdx.x == 0) trigger_dependents();
    using S = SmallDownSchedule<Sg, Columns, Stages>;
    constexpr int Rows = S::kBlockRows, K = S::kBlockK;
    constexpr int Steps = Sg::kSegmentK / K;
    static_assert(Sg::kSegmentK % K == 0 && Sg::kRank % Rows == 0);
    extern __shared__ __align__(128) unsigned char storage[];
    auto* x = storage;
    auto* w = x + Stages * Columns * K;
    auto* full = reinterpret_cast<std::uint64_t*>(storage + S::kStorageBytes);
    auto* empty = full + Stages;
    const int row = blockIdx.x / Sg::kSegmentPartitions * Rows;
    const int first_k = blockIdx.x % Sg::kSegmentPartitions * Steps;
    const int token0 = Sg::kTokenMajorPartials ? blockIdx.y * Columns : 0;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < Stages; ++stage) {
            cta_mbarrier_init(full + stage, 1);
            cta_mbarrier_init(empty + stage, S::kConsumerWarps);
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();
    // The weights are loaded before the dependency wait: they are written once at load and never by a kernel this
    // one can overlap.
    constexpr int Ahead = Stages < Steps ? Stages : Steps;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int kt = 0; kt < Ahead; ++kt) {
            cta_mbarrier_arrive_expect_tx(full + kt, (Columns + Rows) * K);
            tma_load_2d(w + kt * Rows * K, maps.weight.get(), (first_k + kt) * K, row, full + kt);
        }
    }
    wait_for_dependencies();
    if (threadIdx.x < S::kProducerThreads) {
        if (threadIdx.x == 0) {
#pragma unroll
            for (int kt = 0; kt < Steps; ++kt) {
                const int stage = kt % Stages;
                if (kt >= Ahead) {
                    cta_mbarrier_wait(empty + stage, 1U ^ ((kt / Stages) & 1U));
                    cta_mbarrier_arrive_expect_tx(full + stage, (Columns + Rows) * K);
                    tma_load_2d(w + stage * Rows * K, maps.weight.get(), (first_k + kt) * K, row, full + stage);
                }
                tma_load_2d(x + stage * Columns * K, maps.activation.get(), (first_k + kt) * K, token0, full + stage);
            }
        }
        return;
    }
    const int warp = (threadIdx.x - S::kProducerThreads) / 32, lane = threadIdx.x % 32;
    float sum[S::kMmaTokens][S::kMmaRows][4]{};
#pragma unroll
    for (int kt = 0; kt < Steps; ++kt) {
        const int stage = kt % Stages;
        cta_mbarrier_wait(full + stage, (kt / Stages) & 1U);
        fp8_mma_compute_stage<S>(x + stage * Columns * K, w + stage * Rows * K, sum, warp, lane);
        cta_fence_reads_before_refill();
        __syncwarp();
        if (lane == 0) cta_mbarrier_arrive(empty + stage);
    }
#pragma unroll
    for (int mt = 0; mt < S::kMmaTokens; ++mt) {
        const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
#pragma unroll
        for (int mr = 0; mr < S::kMmaRows; ++mr) {
            const int r = warp % S::kWarpsRows * S::kWarpRows + mr * 8 + 2 * (lane % 4);
            constexpr int TokenStride = Sg::kTokenMajorPartials ? Sg::kSegmentPartitions * Sg::kRank : Rows;
            const int part = blockIdx.x % Sg::kSegmentPartitions;
            auto* out = Sg::kTokenMajorPartials
                            ? partials + ((token0 + token) * Sg::kSegmentPartitions + part) * Sg::kRank + row + r
                            : partials + blockIdx.x * Columns * Rows + token * Rows + r;
            if (token0 + token < columns)
                *reinterpret_cast<float2*>(out) = make_float2(sum[mt][mr][0], sum[mt][mr][1]);
            if (token0 + token + 8 < columns)
                *reinterpret_cast<float2*>(out + 8 * TokenStride) = make_float2(sum[mt][mr][2], sum[mt][mr][3]);
        }
    }
}
#else
template <class Sg, int Columns, int Stages = Sg::kSegmentK / 128>
struct SmallDownSchedule : Fp8A8MmaSchedule<Columns, Sg::kSmallRows, 128, Columns / 16, Sg::kSmallRows / 8,
                                            Stages, 2, Cache::cg, Cache::ca,
                                            Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast> {};

template <class S, int Columns, int Rows, int K, int Steps, int Kt>
__device__ __forceinline__ void down_small_run_stages(const std::uint8_t* x, const std::uint8_t* w,
                                                      float (&sum)[S::kMmaTokens][S::kMmaRows][4], int warp, int lane) {
    cp_wait<Steps - 1 - Kt>();
    __syncthreads();
    fp8_mma_compute_stage<S>(x + Kt * Columns * K, w + Kt * Rows * K, sum, warp, lane);
    if constexpr (Kt + 1 < Steps)
        down_small_run_stages<S, Columns, Rows, K, Steps, Kt + 1>(x, w, sum, warp, lane);
}

template <class Sg, int Columns, int Stages = Sg::kSegmentK / 128>
__global__ __launch_bounds__(SmallDownSchedule<Sg, Columns, Stages>::kThreads,
                             SmallDownSchedule<Sg, Columns, Stages>::kMinBlocksPerSm) void down_small(
    const std::uint8_t* __restrict__ activation, const std::uint8_t* __restrict__ weight, float* partials, int columns) {
    using S = SmallDownSchedule<Sg, Columns, Stages>;
    constexpr int Rows = S::kBlockRows, K = S::kBlockK;
    constexpr int Steps = Sg::kSegmentK / K;
    constexpr int Ahead = Stages < Steps ? Stages : Steps;
    constexpr int SegsPerRow = S::kSegmentsPerRow;
    static_assert(Sg::kSegmentK % K == 0 && Sg::kRank % Rows == 0);
    extern __shared__ __align__(128) unsigned char storage[];
    auto* x = storage;
    auto* w = x + Stages * Columns * K;
    const int row = blockIdx.x / Sg::kSegmentPartitions * Rows;
    const int part = blockIdx.x % Sg::kSegmentPartitions;
    const int first_k = part * Steps;
    const int token0 = Sg::kTokenMajorPartials ? blockIdx.y * Columns : 0;
    const int tid = threadIdx.x;

    auto stage_tile = [&](int stage, int kt) {
        const int k_base = (first_k + kt) * K;
        auto* xs = x + stage * Columns * K;
        auto* ws = w + stage * Rows * K;
#pragma unroll
        for (int task = tid; task < Columns * SegsPerRow; task += S::kThreads) {
            const int r = task / SegsPerRow;
            const int seg = task - r * SegsPerRow;
            const int logical_byte = seg * 16;
            const int physical_byte = fp8_mma_shared_byte<S>(r, logical_byte);
            const int tok = token0 + r;
            const bool valid = tok < columns;
            cp_async_zfill<16, Cache::ca>(
                xs + r * K + physical_byte,
                activation + (std::size_t) (valid ? tok : 0) * Sg::kTotal + k_base + logical_byte,
                valid ? 16 : 0);
        }
#pragma unroll
        for (int task = tid; task < Rows * SegsPerRow; task += S::kThreads) {
            const int r = task / SegsPerRow;
            const int seg = task - r * SegsPerRow;
            const int logical_byte = seg * 16;
            const int physical_byte = fp8_mma_shared_byte<S>(r, logical_byte);
            cp_async<16, Cache::cg>(
                ws + r * K + physical_byte,
                weight + (std::size_t) (row + r) * Sg::kTotal + k_base + logical_byte);
        }
        cp_commit();
    };

#pragma unroll
    for (int kt = 0; kt < Ahead; ++kt) stage_tile(kt, kt);

    const int warp = tid >> 5, lane = tid & 31;
    float sum[S::kMmaTokens][S::kMmaRows][4]{};
    if constexpr (Stages == Steps) {
        down_small_run_stages<S, Columns, Rows, K, Steps, 0>(x, w, sum, warp, lane);
    } else {
        for (int kt = 0; kt < Steps; ++kt) {
            const int stage = kt % Stages;
            if (kt + Ahead < Steps) cp_wait<Ahead - 1>();
            else cp_wait<0>();
            __syncthreads();
            fp8_mma_compute_stage<S>(x + stage * Columns * K, w + stage * Rows * K, sum, warp, lane);
            __syncthreads();
            if (kt + Ahead < Steps) stage_tile(stage, kt + Ahead);
        }
    }

#pragma unroll
    for (int mt = 0; mt < S::kMmaTokens; ++mt) {
        const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
#pragma unroll
        for (int mr = 0; mr < S::kMmaRows; ++mr) {
            const int r = warp % S::kWarpsRows * S::kWarpRows + mr * 8 + 2 * (lane % 4);
            constexpr int TokenStride = Sg::kTokenMajorPartials ? Sg::kSegmentPartitions * Sg::kRank : Rows;
            auto* out = Sg::kTokenMajorPartials
                            ? partials + ((token0 + token) * Sg::kSegmentPartitions + part) * Sg::kRank + row + r
                            : partials + blockIdx.x * Columns * Rows + token * Rows + r;
            if (token0 + token < columns)
                *reinterpret_cast<float2*>(out) = make_float2(sum[mt][mr][0], sum[mt][mr][1]);
            if (token0 + token + 8 < columns)
                *reinterpret_cast<float2*>(out + 8 * TokenStride) = make_float2(sum[mt][mr][2], sum[mt][mr][3]);
        }
    }
}
#endif  // XOLOTL_CUDA_CC >= 90

template <class Sg>
inline int down_control_elements(int columns, bool injection) {
    return columns * Sg::kSegmentPartitions * (injection ? Sg::kStreams + 1 : 1);
}

// The compact TMA route puts every rank row of a token/partition together.  `injection` takes the raw dots.
template <class Sg, bool Injection, int PartialColumns>
__global__ __launch_bounds__(Sg::kUpGroup) void finish_small_down(const float* partial, const Bf* weights,
                                                                  const float* control, std::uint8_t* codes,
                                                                  float* scales, float* injection, int columns) {
    if (threadIdx.x == 0) trigger_dependents();
    wait_for_dependencies();
    const int tid = threadIdx.x, token = blockIdx.y, group = blockIdx.x;
    const int row = group * Sg::kUpGroup + tid;
    float sum = 0;
#pragma unroll
    for (int part = 0; part < Sg::kSegmentPartitions; ++part) {
        const int index = (token * Sg::kSegmentPartitions + part) * Sg::kRank + row;
        sum = fmaf(partial[index], control[token * Sg::kSegmentPartitions + part], sum);
    }
    const float value = silu(sum * __bfloat162float(weights[row]) * .25F);
    const float maximum = block_max_broadcast<Sg::kUpGroup>(fabsf(value));
    const float scale = maximum > 0 ? maximum / 448.F : 0.F;
    const float inverse = scale > 0 ? 1.F / scale : 0.F;
    codes[token * Sg::kRank + row] = __nv_cvt_float_to_fp8(value * inverse, __NV_SATFINITE, __NV_E4M3);
    if (tid == 0) scales[token * (Sg::kRank / Sg::kUpGroup) + group] = scale;
    if constexpr (Injection) {
        if (group == 0 && tid < Sg::kStreams) {
            float dot = 0;
#pragma unroll
            for (int part = 0; part < Sg::kSegmentPartitions; ++part)
                dot += control[columns * Sg::kSegmentPartitions + (token * Sg::kSegmentPartitions + part) * Sg::kStreams + tid];
            injection[token * Sg::kStreams + tid] = dot;
        }
    }
}

}  // namespace
}  // namespace xolotl::kernels
