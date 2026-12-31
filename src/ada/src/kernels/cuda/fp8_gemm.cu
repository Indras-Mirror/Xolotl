// src/kernels/cuda/fp8_gemm.cu - see include/xolotl/kernels/fp8_gemm.hpp.  NInfer's row-scaled A8 TMA GEMM and its
// activation quantizer (ninfer src/ops/linear/kernels/fp8/fp8_a8.cu, fp8_a8_tma_mma.cuh; Apache-2.0).
#include "xolotl/log.hpp"
#include "xolotl/kernels/fp8_gemm.hpp"
#include "xolotl/kernels/e4m3_sm86.cuh"
#include "xolotl/kernels/fp8_tma/fp8_gemm.cuh"

#include <cuda.h>

#include <type_traits>

namespace xolotl::kernels {
namespace fp8_tma {

namespace {
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}
}  // namespace

TmaMap fp8_tma_map(const std::uint8_t* pointer, int rows, int k, int block_rows, int block_k) {
    CUtensorMap result{};
    const cuuint64_t dimensions[]{static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(rows)};
    const cuuint64_t strides[]{static_cast<cuuint64_t>(k)};
    const cuuint32_t box[]{static_cast<cuuint32_t>(block_k), static_cast<cuuint32_t>(block_rows)};
    const cuuint32_t steps[]{1, 1};
    const auto swizzle = block_k == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
    const EncodeFn f = encode_fn();
    // Copy the represented E4M3 bytes; the row scales remain explicit epilogue operands.
    if (f == nullptr || f(&result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<std::uint8_t*>(pointer), dimensions,
                          strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        xolotl::log::error("xolotl", "fp8 gemm: FP8 TMA descriptor for [%d x %d] (box %d x %d) failed", rows, k, block_rows,
                     block_k);
        std::abort();
    }
    TmaMap m;
    std::memcpy(&m, &result, sizeof m);
    return m;
}

}  // namespace fp8_tma

namespace {
using namespace fp8_tma;

template <class In>
__device__ __forceinline__ float2 load_pair(const In* x, std::int64_t pair) {
    if constexpr (std::is_same_v<In, float>)
        return reinterpret_cast<const float2*>(x)[pair];
    else
        return bf16x2_bits_to_float2(reinterpret_cast<const std::uint32_t*>(x)[pair]);
}

// ninfer fp8_a8_quantize_kernel: one CTA a token, amax / 448 as the token's scale, E4M3 codes saturated.
template <class In, int Threads>
__global__ __launch_bounds__(Threads, 2) void fp8_a8_quantize_kernel(const In* __restrict__ input, int k,
                                                                     std::uint8_t* __restrict__ codes,
                                                                     float* __restrict__ scales) {
    constexpr int warps = Threads / 32;
    __shared__ float warp_maxima[warps];
    __shared__ float token_scale;
    const int token = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pairs_per_token = k / 2;
    const std::int64_t base = static_cast<std::int64_t>(token) * pairs_per_token;
    auto* output_pairs = reinterpret_cast<std::uint16_t*>(codes + static_cast<std::int64_t>(token) * k);
    float maximum = 0.0F;
    for (int pair = tid; pair < pairs_per_token; pair += Threads) {
        const float2 v = load_pair(input, base + pair);
        maximum = fmaxf(maximum, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    maximum = warp_max(maximum);
    if (lane == 0) warp_maxima[warp] = maximum;
    __syncthreads();
    if (warp == 0) {
        maximum = lane < warps ? warp_maxima[lane] : 0.0F;
        maximum = warp_max(maximum);
        if (lane == 0) token_scale = maximum > 0.0F ? maximum / 448.0F : 0.0F;
    }
    __syncthreads();
    const float scale = token_scale;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    for (int pair = tid; pair < pairs_per_token; pair += Threads) {
        const float2 v = load_pair(input, base + pair);
        output_pairs[pair] = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inverse, v.y * inverse), __NV_SATFINITE, __NV_E4M3);
    }
    if (tid == 0) scales[token] = scale;
}

struct LinearF32Output {
    float* data;
    std::int32_t rows;
    __device__ __forceinline__ void store(int row, int token, float value) const {
        data[static_cast<std::int64_t>(token) * rows + row] = value;
    }
};

// The plain projection: NInfer's RTX 5090 tile tiers (32x64 for short windows, 64x128 mid, 128x128 bulk).
using Thin = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using Mid = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using Bulk = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>;
// Bulk with exactly 256 rows into FP32 (the hyper-connection down product): 64-token tiles on four consumer warps, two
// CTAs a SM, a token tile's two row tiles launched next to each other (the second can find the activations in L2); the
// same K order per output
using Narrow = Fp8A8TmaMmaSchedule<64, 128, 128, 1, 4, 2, 2, Fp8MmaRaster::RowFast>;

void check(const Fp8A8Gemm& g) {
    if (g.x == nullptr || g.x_scales == nullptr || g.w == nullptr || g.w_scales == nullptr || g.tokens <= 0 ||
        g.k % 128 != 0 || g.rows % 64 != 0) {
        xolotl::log::error("xolotl", "fp8 gemm: invalid operands (rows %d, k %d, tokens %d)", g.rows, g.k, g.tokens);
        std::abort();
    }
}

#if XOLOTL_CUDA_CC >= 120
template <class Output>
void gemm(const Fp8A8Gemm& g, Output out, cudaStream_t s) {
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    if (g.tokens <= 32 || g.rows % 128 != 0)
        launch_fp8_a8_tma_mma<Thin>(p, out, LinearIdentityEpilogue{}, s);
    else if (g.tokens <= 256)
        launch_fp8_a8_tma_mma<Mid>(p, out, LinearIdentityEpilogue{}, s);
    else if constexpr (std::is_same_v<Output, LinearF32Output>) {
        if (g.rows == 256)
            launch_fp8_a8_tma_mma<Narrow>(p, out, LinearIdentityEpilogue{}, s);
        else
            launch_fp8_a8_tma_mma<Bulk>(p, out, LinearIdentityEpilogue{}, s);
    } else
        launch_fp8_a8_tma_mma<Bulk>(p, out, LinearIdentityEpilogue{}, s);
}
#else
constexpr int kAdaBt = 64, kAdaBr = 128, kAdaBk = 64, kAdaSt = 2;
constexpr int kAdaWt = 2, kAdaWr = 2, kAdaNt = kAdaWt * kAdaWr * 32;
constexpr int kAdaWtok = kAdaBt / kAdaWt, kAdaWrow = kAdaBr / kAdaWr;
constexpr int kAdaMt = kAdaWtok / 16, kAdaMr = kAdaWrow / 8;
constexpr int kAdaActBytes = kAdaSt * kAdaBt * kAdaBk;
constexpr int kAdaWBytes = kAdaSt * kAdaBr * kAdaBk;
constexpr int kAdaSmem = kAdaActBytes + kAdaWBytes;

enum class AdaFp8Mode { F32, BF16, SharedDown, SwiGlu };

struct AdaFp8Args {
    const std::uint8_t* x;
    const float* x_scales;
    const std::uint8_t* w;
    const std::uint16_t* w_scales;
    void* y;
    const float* beta;
    const float* routed;
    int rows, k, tokens, tok_tiles;
};

__device__ __forceinline__ unsigned ada_su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ada_ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void ada_ldsm2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ada_mma_e4m3(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                             unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    xolotl::kernels::mma_e4m3_sm86(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
#endif
}
__device__ __forceinline__ void ada_cp16z(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(ada_su(dst)), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ int ada_sw64(int row, int byte) { return row * kAdaBk + (byte ^ ((row & 3) << 4)); }

template <AdaFp8Mode Mode>
__global__ void __launch_bounds__(kAdaNt) fp8_a8_gemm_ada_kernel(const __grid_constant__ AdaFp8Args p) {
    __shared__ __align__(128) unsigned char smem[kAdaSmem];
    unsigned char* const act_s = smem;
    unsigned char* const w_s = smem + kAdaActBytes;

    const int b = (int) blockIdx.x;
    const int tt = b % p.tok_tiles, rt = b / p.tok_tiles;
    const int half = p.rows / 2;
    const int out_row0 = rt * (Mode == AdaFp8Mode::SwiGlu ? (kAdaBr / 2) : kAdaBr);
    const int tok0 = tt * kAdaBt;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wtk = warp / kAdaWr, wrw = warp % kAdaWr;
    const int k_tiles = p.k / kAdaBk;

    auto issue_stage = [&](int kt, int st) {
        unsigned char* const as = act_s + st * kAdaBt * kAdaBk;
        unsigned char* const ws = w_s + st * kAdaBr * kAdaBk;
        const int k0 = kt * kAdaBk;
        constexpr int A_CHUNKS = (kAdaBt * kAdaBk) / 16;
        for (int idx = tid; idx < A_CHUNKS; idx += kAdaNt) {
            const int r = idx >> 2, c = (idx & 3) * 16;
            const int tk = tok0 + r;
            const bool ok = tk < p.tokens;
            ada_cp16z(as + ada_sw64(r, c), ok ? (p.x + (std::int64_t) tk * p.k + k0 + c) : p.x, ok ? 16 : 0);
        }
        constexpr int W_CHUNKS = (kAdaBr * kAdaBk) / 16;
        for (int idx = tid; idx < W_CHUNKS; idx += kAdaNt) {
            const int r = idx >> 2, c = (idx & 3) * 16;
            int wr;
            bool ok;
            if constexpr (Mode == AdaFp8Mode::SwiGlu) {
                const int local = r & 63;
                const int off = r >= 64 ? half : 0;
                ok = out_row0 + local < half;
                wr = off + out_row0 + local;
            } else {
                wr = out_row0 + r;
                ok = wr < p.rows;
            }
            ada_cp16z(ws + ada_sw64(r, c), ok ? (p.w + (std::int64_t) wr * p.k + k0 + c) : p.w, ok ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[kAdaMt][kAdaMr][4] = {};
    issue_stage(0, 0);

    const int a_row = lane & 15, a_col = (lane >> 4) * 16;
    const int b_row = lane & 7, b_col = ((lane >> 3) & 1) * 16;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int st = kt & 1;
        if (kt + 1 < k_tiles) {
            issue_stage(kt + 1, st ^ 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        unsigned char* const as = act_s + st * kAdaBt * kAdaBk;
        unsigned char* const ws = w_s + st * kAdaBr * kAdaBk;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            unsigned a[kAdaMt][4], b_frag[kAdaMr][2];
#pragma unroll
            for (int mt = 0; mt < kAdaMt; ++mt)
                ada_ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                          ada_su(as + ada_sw64(wtk * kAdaWtok + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int mr = 0; mr < kAdaMr; ++mr) {
                const int wrow = Mode == AdaFp8Mode::SwiGlu
                                     ? ((mr >= 4 ? 64 : 0) + wrw * (kAdaWrow / 2) + (mr & 3) * 8 + b_row)
                                     : (wrw * kAdaWrow + mr * 8 + b_row);
                ada_ldsm2(b_frag[mr][0], b_frag[mr][1], ada_su(ws + ada_sw64(wrow, ks * 32 + b_col)));
            }
#pragma unroll
            for (int mt = 0; mt < kAdaMt; ++mt)
#pragma unroll
                for (int mr = 0; mr < kAdaMr; ++mr)
                    ada_mma_e4m3(acc[mt][mr][0], acc[mt][mr][1], acc[mt][mr][2], acc[mt][mr][3], a[mt][0], a[mt][1],
                                 a[mt][2], a[mt][3], b_frag[mr][0], b_frag[mr][1]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < kAdaMt; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + wtk * kAdaWtok + mt * 16 + (lane >> 2) + h * 8;
            if (tk >= p.tokens) continue;
            const float as = __ldg(p.x_scales + tk);
            if constexpr (Mode == AdaFp8Mode::SwiGlu) {
                __nv_bfloat16* brow = static_cast<__nv_bfloat16*>(p.y) + (std::int64_t) tk * half;
#pragma unroll
                for (int mr = 0; mr < 4; ++mr) {
                    const int r = out_row0 + wrw * (kAdaWrow / 2) + mr * 8 + 2 * (lane & 3);
                    if (r >= half) continue;
                    const auto gs2 = __bfloat1622float2(
                        __ldg(reinterpret_cast<const __nv_bfloat162*>(p.w_scales + r)));
                    const auto us2 = __bfloat1622float2(
                        __ldg(reinterpret_cast<const __nv_bfloat162*>(p.w_scales + half + r)));
                    const float g0 = __fmul_rn(__fmul_rn(acc[mt][mr][2 * h], as), gs2.x);
                    const float g1 = __fmul_rn(__fmul_rn(acc[mt][mr][2 * h + 1], as), gs2.y);
                    const float u0 = __fmul_rn(__fmul_rn(acc[mt][mr + 4][2 * h], as), us2.x);
                    const float u1 = __fmul_rn(__fmul_rn(acc[mt][mr + 4][2 * h + 1], as), us2.y);
                    const float o0 = (g0 / (1.0f + __expf(-g0))) * u0;
                    const float o1 = (g1 / (1.0f + __expf(-g1))) * u1;
                    *reinterpret_cast<__nv_bfloat162*>(brow + r) = __floats2bfloat162_rn(o0, o1);
                }
            } else {
                float* orow = static_cast<float*>(p.y) + (std::int64_t) tk * p.rows;
                __nv_bfloat16* brow = static_cast<__nv_bfloat16*>(p.y) + (std::int64_t) tk * p.rows;
                const float bt = Mode == AdaFp8Mode::SharedDown ? __ldg(p.beta + tk) : 0.0f;
#pragma unroll
                for (int mr = 0; mr < kAdaMr; ++mr) {
                    const int r = out_row0 + wrw * kAdaWrow + mr * 8 + 2 * (lane & 3);
                    if (r >= p.rows) continue;
                    const auto ws2 = __bfloat1622float2(
                        __ldg(reinterpret_cast<const __nv_bfloat162*>(p.w_scales + r)));
                    const float2 v = make_float2(__fmul_rn(__fmul_rn(acc[mt][mr][2 * h], as), ws2.x),
                                                 __fmul_rn(__fmul_rn(acc[mt][mr][2 * h + 1], as), ws2.y));
                    if constexpr (Mode == AdaFp8Mode::BF16) {
                        *reinterpret_cast<__nv_bfloat162*>(brow + r) = __floats2bfloat162_rn(v.x, v.y);
                    } else if constexpr (Mode == AdaFp8Mode::SharedDown) {
                        const float2 base = p.routed
                                                ? *reinterpret_cast<const float2*>(p.routed + (std::int64_t) tk * p.rows + r)
                                                : make_float2(0.0f, 0.0f);
                        *reinterpret_cast<float2*>(orow + r) = make_float2(fmaf(bt, v.x, base.x), fmaf(bt, v.y, base.y));
                    } else {
                        *reinterpret_cast<float2*>(orow + r) = v;
                    }
                }
            }
        }
}

template <AdaFp8Mode Mode>
void launch_ada_gemm(const Fp8A8Gemm& g, void* y, cudaStream_t s, const float* beta = nullptr,
                     const float* routed = nullptr) {
    const int tok_tiles = (g.tokens + kAdaBt - 1) / kAdaBt;
    const int row_tiles = Mode == AdaFp8Mode::SwiGlu ? ((g.rows / 2 + kAdaBr / 2 - 1) / (kAdaBr / 2))
                                                     : ((g.rows + kAdaBr - 1) / kAdaBr);
    const AdaFp8Args args{g.x, g.x_scales, g.w, g.w_scales, y, beta, routed, g.rows, g.k, g.tokens, tok_tiles};
    fp8_a8_gemm_ada_kernel<Mode><<<tok_tiles * row_tiles, kAdaNt, 0, s>>>(args);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}
#endif  // XOLOTL_CUDA_CC >= 120
}  // namespace

void fp8_a8_quantize_bf16(const std::uint16_t* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_kernel<__nv_bfloat16, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), k, codes, scales);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void fp8_a8_quantize_f32(const float* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_kernel<float, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(x, k, codes, scales);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    check(g);
#if XOLOTL_CUDA_CC >= 120
    gemm(g, LinearBf16Output{reinterpret_cast<__nv_bfloat16*>(y), g.rows}, (cudaStream_t) stream);
#else
    launch_ada_gemm<AdaFp8Mode::BF16>(g, y, (cudaStream_t) stream);
#endif
}

void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) {
    check(g);
#if XOLOTL_CUDA_CC >= 120
    gemm(g, LinearF32Output{y, g.rows}, (cudaStream_t) stream);
#else
    launch_ada_gemm<AdaFp8Mode::F32>(g, y, (cudaStream_t) stream);
#endif
}

void fp8_a8_swiglu_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream_) {
    check(g);
#if XOLOTL_CUDA_CC >= 120
    const auto stream = (cudaStream_t) stream_;
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    const LinearBf16Output out{reinterpret_cast<__nv_bfloat16*>(y), g.rows / 2};
    if (g.tokens <= 64) {
        using S = Fp8A8T16R64K128;
        launch_fp8_a8_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, SwiGluTokenMajorMmaRows<S>{});
        return;
    }
    const auto launch = [&]<class Schedule> {
        using S = Schedule;
        launch_fp8_a8_tma_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, nullptr, SwiGluTokenMajorMmaRows<S>{});
    };
    if (g.tokens <= 256)
        launch.template operator()<Fp8A8TmaMmaSchedule<32, 64, 128, 2, 2, 2, 2>>();
    else if (g.tokens <= 512)
        launch.template operator()<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 4, 2, 2>>();
    else if (g.tokens < 2048)
        launch.template operator()<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>>();
    else
        launch.template operator()<Fp8A8TmaMmaSchedule<128, 128, 128, 4, 4, 2, 1>>();
#else
    launch_ada_gemm<AdaFp8Mode::SwiGlu>(g, y, (cudaStream_t) stream_);
#endif
}

void fp8_a8_shared_down_f32(const Fp8A8Gemm& g, const float* beta, const float* routed, float* y, void* stream_) {
    check(g);
#if XOLOTL_CUDA_CC >= 120
    const auto stream = (cudaStream_t) stream_;
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    const SharedF32Output out{y, beta, routed, g.rows};
    if (g.tokens <= 64) {
        using S = Fp8A8T16R64K128;
        launch_fp8_a8_mma<S>(p, out, SharedA8Epilogue{}, stream);
    } else if (g.tokens <= 256) {
        using S = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 4, 2, 2>;
        launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
    } else {
        using S = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>;
        launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
    }
#else
    launch_ada_gemm<AdaFp8Mode::SharedDown>(g, y, (cudaStream_t) stream_, beta, routed);
#endif
}

}  // namespace xolotl::kernels
