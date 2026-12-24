// src/models/qwen4exp/kernels/hc_fp8_mix_io.cuh - the boundary of hc_fp8_mix.cu's chain: the geometry, the loads
// of Xolotl's inputs and the outputs' epilogues (ported from NInfer, Apache-2.0: see hc_fp8_mix.cu's head and
// THIRD_PARTY_LICENSES).
#pragma once

#include "xolotl/kernels/fp8_tma/fp8_gemm.cuh"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "hc_fp8_mix_internal.hpp"

namespace xolotl::kernels {
namespace {

using namespace fp8_tma;
using Bf = __nv_bfloat16;
using Pair = __nv_bfloat162;

template <int Width, int Rank>
struct Geometry {
    static constexpr int kWidth = Width, kRank = Rank, kStreams = 4;
    static constexpr int kTotal = Width * kStreams;
};
namespace hi = hc_fp8_mix_internal;
using Hc2048 = Geometry<hi::kWidth, hi::kRank>;
using G = Hc2048;
static_assert(G::kStreams == hi::kStreams && G::kTotal == hi::kTotal);

constexpr int kMaxColumns = 512;   // NInfer's fused medium route (kMedium)

// ---- Xolotl's inputs ------------------------------------------------------------------------------------------------

enum class Mode { None, Block, Parts };   // R' = R; R + bo * gate; R + (sum_j w_j parts_j + shared) * gate

struct Inputs {
    const float* R;
    float* R_out;
    const float* bo;        // [m][H]
    const float* c_parts;   // [m][c_k][H]
    const float* c_w;       // [m][c_k]
    const float* c_shared;  // [m][H] or null
    int c_k;
    const float* inj_prev;  // [m][4], raw
    const float* w_norm;    // [4H], (1 + w)
    float epsilon;
    int columns;
};

__device__ __forceinline__ float gate_of(const Inputs& o, int row) { return 2.F * sigmoid(o.inj_prev[row] * .25F); }

// Eight consecutive block-output values of token t at feature d.
template <Mode M>
__device__ __forceinline__ void block8(const Inputs& o, int t, int d, float (&b)[8]) {
    if constexpr (M == Mode::Block) {
        const float4 lo = load_vec<float4>(o.bo + (std::int64_t) t * G::kWidth + d);
        const float4 hi = load_vec<float4>(o.bo + (std::int64_t) t * G::kWidth + d + 4);
        b[0] = lo.x; b[1] = lo.y; b[2] = lo.z; b[3] = lo.w; b[4] = hi.x; b[5] = hi.y; b[6] = hi.z; b[7] = hi.w;
    } else if constexpr (M == Mode::Parts) {
        const float* p = o.c_parts + (std::int64_t) t * o.c_k * G::kWidth + d;
        const float* w = o.c_w + t * o.c_k;
        float4 lo = load_vec<float4>(p), hi = load_vec<float4>(p + 4);
        const float w0 = w[0];
        b[0] = lo.x * w0; b[1] = lo.y * w0; b[2] = lo.z * w0; b[3] = lo.w * w0;
        b[4] = hi.x * w0; b[5] = hi.y * w0; b[6] = hi.z * w0; b[7] = hi.w * w0;
        for (int j = 1; j < o.c_k; ++j) {
            lo = load_vec<float4>(p + (std::int64_t) j * G::kWidth);
            hi = load_vec<float4>(p + (std::int64_t) j * G::kWidth + 4);
            const float wj = w[j];
            b[0] = fmaf(lo.x, wj, b[0]); b[1] = fmaf(lo.y, wj, b[1]); b[2] = fmaf(lo.z, wj, b[2]); b[3] = fmaf(lo.w, wj, b[3]);
            b[4] = fmaf(hi.x, wj, b[4]); b[5] = fmaf(hi.y, wj, b[5]); b[6] = fmaf(hi.z, wj, b[6]); b[7] = fmaf(hi.w, wj, b[7]);
        }
        if (o.c_shared != nullptr) {
            lo = load_vec<float4>(o.c_shared + (std::int64_t) t * G::kWidth + d);
            hi = load_vec<float4>(o.c_shared + (std::int64_t) t * G::kWidth + d + 4);
            b[0] += lo.x; b[1] += lo.y; b[2] += lo.z; b[3] += lo.w; b[4] += hi.x; b[5] += hi.y; b[6] += hi.z; b[7] += hi.w;
        }
    }
}

// The block output of token t at features d, d + 1 when it is the routed experts' combine, as block8 forms it: every
// pick's loads issued together (at most kMaxParts picks).
constexpr int kMaxParts = 16;
__device__ __forceinline__ float2 parts2(const Inputs& o, int t, int d) {
    const float* p = o.c_parts + (std::int64_t) t * o.c_k * G::kWidth + d;
    const float* w = o.c_w + t * o.c_k;
    float2 x[kMaxParts];
    float wj[kMaxParts];
#pragma unroll
    for (int j = 0; j < kMaxParts; ++j)
        if (j < o.c_k) {
            x[j] = load_vec<float2>(p + (std::int64_t) j * G::kWidth);
            wj[j] = w[j];
        }
    float2 sh{};
    if (o.c_shared != nullptr) sh = load_vec<float2>(o.c_shared + (std::int64_t) t * G::kWidth + d);
    float2 b{x[0].x * wj[0], x[0].y * wj[0]};
#pragma unroll
    for (int j = 1; j < kMaxParts; ++j)
        if (j < o.c_k) {
            b.x = fmaf(x[j].x, wj[j], b.x);
            b.y = fmaf(x[j].y, wj[j], b.y);
        }
    if (o.c_shared != nullptr) {
        b.x += sh.x;
        b.y += sh.y;
    }
    return b;
}

// combine_pack: eight values of residual row `row` (token t, stream row % 4) at feature d, updated; `dest` takes them
// (null: none).  Adds their squares to sum.  `formed`: the token's block output row, formed already (Mode::Parts).
template <Mode M>
__device__ __forceinline__ void combine8(const Inputs& o, int t, std::int64_t row, int d, float (&v)[8], float& sum,
                                         float* dest, const float* formed = nullptr) {
    const float* in = o.R + row * G::kWidth + d;
    const float4 lo = load_vec<float4>(in), hi = load_vec<float4>(in + 4);
    v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w; v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
    if constexpr (M != Mode::None) {
        float b[8];
        if (formed != nullptr) {
            const float4 blo = load_vec<float4>(formed + d), bhi = load_vec<float4>(formed + d + 4);
            b[0] = blo.x; b[1] = blo.y; b[2] = blo.z; b[3] = blo.w; b[4] = bhi.x; b[5] = bhi.y; b[6] = bhi.z; b[7] = bhi.w;
        } else {
            block8<M>(o, t, d, b);
        }
        const float gate = gate_of(o, (int) row);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = fmaf(b[i], gate, v[i]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += v[i] * v[i];
    if (dest != nullptr) {
        store_vec(dest + row * G::kWidth + d, make_float4(v[0], v[1], v[2], v[3]));
        store_vec(dest + row * G::kWidth + d + 4, make_float4(v[4], v[5], v[6], v[7]));
    }
}

// the FP32 gain (1 + w) of eight consecutive features
__device__ __forceinline__ void gain8(const float* gain, float (&w)[8]) {
    const float4 g0 = load_vec<float4>(gain), g1 = load_vec<float4>(gain + 4);
    w[0] = g0.x; w[1] = g0.y; w[2] = g0.z; w[3] = g0.w; w[4] = g1.x; w[5] = g1.y; w[6] = g1.z; w[7] = g1.w;
}

// normalize_pair over FP32 values and the FP32 gain (1 + w): the normalized BF16 words
__device__ __forceinline__ Bf16x8Pack normalize8(const float (&v)[8], const float (&w)[8], float inverse) {
    Bf16x8Pack r;
#pragma unroll
    for (int p = 0; p < 4; ++p)
        r.pair[p] = __floats2bfloat162_rn(v[2 * p] * inverse * w[2 * p], v[2 * p + 1] * inverse * w[2 * p + 1]);
    return r;
}

// ---- outputs (mix/fp8/kernel/output.cuh) ----------------------------------------------------------------------------

struct UpOutput {
    const Bf* z;     // the normalized rows, BF16 [m][4H]
    float* x;        // the mixed rows, FP32 [m][H]
    int columns;
};

// Store adjacent FP32 sigmoid values in 8-feature groups. Rotate the shared-memory bank groups by feature block so MMA
// writers and output readers can use vectors.
struct PackedGateOutput {
    template <int Tokens>
    __device__ static int at(int row, int token) {
        static_assert(Tokens % 8 == 0);
        return ((row / 8) * (Tokens / 8) + token / 8) * 64 + ((token % 8) ^ ((row / 8) % 4)) * 8 + row % 8;
    }

    template <class S>
    __device__ static void store(UpOutput o, const float* shared, int first, int token0) {
        constexpr int Features = S::kBlockRows / G::kStreams;
        constexpr int Tokens = S::kBlockTokens, Vectors = Features / 8;
        static_assert(S::kBlockRows % (G::kStreams * 8) == 0);
        for (int i = threadIdx.x; i < Tokens * Vectors; i += S::kThreads) {
            const int t = i / Vectors, d = i % Vectors * 8;
            const auto token = std::int64_t(token0) + t;
            if (token < o.columns) {
                float2 acc[4]{};
#pragma unroll
                for (int stream = 0; stream < G::kStreams; ++stream) {
                    const auto* z = o.z + token * G::kTotal + stream * G::kWidth + first / G::kStreams + d;
                    const uint4 bits = load_vec<uint4>(z);
                    const auto residual = load_vec<Bf16x8Pack>(&bits);
                    const auto* source = shared + at<Tokens>(stream * Features + d, t);
                    const auto lo = load_vec<float4>(source);
                    const auto hi = load_vec<float4>(source + 4);
                    const float2 gates[4]{{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
#pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        const auto x = __bfloat1622float2(residual.pair[pair]);
                        acc[pair].x += __fmul_rn(gates[pair].x, x.x);
                        acc[pair].y += __fmul_rn(gates[pair].y, x.y);
                    }
                }
                float* out = o.x + token * G::kWidth + first / G::kStreams + d;
                store_vec(out, make_float4(acc[0].x * .25F, acc[0].y * .25F, acc[1].x * .25F, acc[1].y * .25F));
                store_vec(out + 4, make_float4(acc[2].x * .25F, acc[2].y * .25F, acc[3].x * .25F, acc[3].y * .25F));
            }
        }
    }
};

// Pairwise, 8x8 microtiles match A8 MMA lanes.
template <bool Coalesced = false>
struct A8UpEpilogue {
    struct GateInput {
        float2 normalized;
        float2 weight_scale;
    };

    template <class S>
    static constexpr int kSharedBytes = S::kBlockRows * S::kBlockTokens * 4;

    template <int Tokens>
    __device__ static int at(int r, int t) {
        static_assert(Tokens % 8 == 0);
        return ((r / 8) * (Tokens / 8) + t / 8) * 64 + (t % 8) * 8 + r % 8;
    }

    template <class S, bool GuardGates, class A, class LoadGateInput>
    __device__ __forceinline__ static void finish(UpOutput o, unsigned char* storage, A& values, int first, int token0,
                                                  LoadGateInput load) {
        constexpr int Rows = S::kBlockRows, Tokens = S::kBlockTokens, F = Rows / 4;
        static_assert(Rows % (4 * 8) == 0);
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        const int wr = warp % S::kWarpsRows, wt = warp / S::kWarpsRows;
        auto* c = reinterpret_cast<float*>(storage);
        const auto store = [&](int r, int t, int token, float x, float y) {
            if (!GuardGates || token < o.columns) {
                const auto gate = load(r, t, token);
                *reinterpret_cast<float2*>(c + at<Tokens>(r, t)) =
                    make_float2(sigmoid(x * gate.weight_scale.x) * gate.normalized.x,
                                sigmoid(y * gate.weight_scale.y) * gate.normalized.y);
            }
        };
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int t = wt * S::kWarpTokens + mt * 16 + (lane >> 2);
            const int token = GuardGates ? token0 + t : min(token0 + t, o.columns - 1);
            const int next = GuardGates ? token0 + t + 8 : min(token0 + t + 8, o.columns - 1);
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                const int r = wr * S::kWarpRows + mr * 8 + 2 * (lane & 3);
                const auto& v = values[mt][mr];
                store(r, t, token, v[0], v[1]);
                store(r, t + 8, next, v[2], v[3]);
            }
        }
        __syncthreads();
        for (int tile = warp; tile < Tokens / 8 * (F / 8); tile += S::kThreads / 32) {
            const int t = tile / (F / 8) * 8 + (lane >> 2), d = tile % (F / 8) * 8 + 2 * (lane & 3);
            if (token0 + t < o.columns) {
                float2 sum{0, 0};
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const auto x = *reinterpret_cast<const float2*>(c + at<Tokens>(s * F + d, t));
                    sum.x += x.x;
                    sum.y += x.y;
                }
                *reinterpret_cast<float2*>(o.x + std::int64_t(token0 + t) * G::kWidth + first / 4 + d) =
                    make_float2(sum.x * .25F, sum.y * .25F);
            }
        }
    }

    template <class S, bool Full, class A>
    __device__ void finish_tile(UpOutput o, unsigned char* storage, A& values, int first, int token0, int, int) const {
        if constexpr (Coalesced) {
            constexpr int Tokens = S::kBlockTokens;
            const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
            const int wr = warp % S::kWarpsRows, wt = warp / S::kWarpsRows;
            auto* c = reinterpret_cast<float*>(storage);
#pragma unroll
            for (int mt = 0; mt < S::kMmaTokens; ++mt) {
                const int t = wt * S::kWarpTokens + mt * 16 + lane / 4;
#pragma unroll
                for (int mr = 0; mr < S::kMmaRows; ++mr) {
                    const int r = wr * S::kWarpRows + mr * 8 + 2 * (lane % 4);
                    const auto& v = values[mt][mr];
                    store_vec(c + PackedGateOutput::template at<Tokens>(r, t), make_float2(sigmoid(v[0]), sigmoid(v[1])));
                    store_vec(c + PackedGateOutput::template at<Tokens>(r, t + 8), make_float2(sigmoid(v[2]), sigmoid(v[3])));
                }
            }
            __syncthreads();
            // Full describes the encoded tile and can include private padding.
            PackedGateOutput::template store<S>(o, c, first, token0);
        } else {
            const auto load = [&](int row, int, int token) {
                constexpr int Features = S::kBlockRows / 4;
                const int stream = row / Features, d = first / 4 + row % Features;
                const auto z = load_vec<Pair>(o.z + (std::int64_t(token) * 4 + stream) * G::kWidth + d);
                return GateInput{__bfloat1622float2(z), make_float2(1.F, 1.F)};
            };
            finish<S, false>(o, storage, values, first, token0, load);
        }
    }
};

}  // namespace
}  // namespace xolotl::kernels
