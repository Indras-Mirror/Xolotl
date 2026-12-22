// src/kernels/cuda/iq_kernels_multi.cuh - the multi-column row dots, mmvq_multi_kernel and the grouped native
// gate/up kernels of iq_kernels.cu.
#pragma once

#include "iq_kernels_formats.cuh"

#include "xolotl/core/diag.hpp"
#include "xolotl/kernels/iq_kernels.hpp"
#include "xolotl/kernels/pdl.hpp"

#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "xolotl/ggml/ggml_common.h"

#include <cstdint>

namespace xolotl::kernels {
namespace {

// Down formats whose row is K = 40 calls (n_ff 640): IQ4_NL, Q5_1 and Q5_0 (32-value blocks, two calls) and NVFP4
// (64-value blocks, four): eight lanes a row.  MXFP4 takes the generic down path.
template<int TD> inline constexpr bool kDown40 = TD == 20 || TD == 40 || TD == 7 || TD == 6;
__host__ __device__ constexpr bool kDown40Type(int t) { return t == 20 || t == 40 || t == 7 || t == 6; }

// One row against the n <= NC activations x + off[0..n) (n >= 1, warp-uniform; offsets in q8_1 blocks, 32-bit to
// spare registers), the whole warp.  Per activation this is row_dot: the same calls k, lane-strided the same way,
// summed in the same order, then the same warp_sum.  Only the weight side moves out of the per-activation loop.
// KC > 0: the row is KC calls (nb * ipb == KC), known at compile time, so the loop unrolls and every weight load of the
// lane is issued before its first dot (the same calls in the same order: the same bits).
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false, int KC = 0>
__device__ __forceinline__ void row_dot_multi(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                              int nb, int lane, float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    const auto call = [&](int k) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    };
    if constexpr (KC > 0) {
#pragma unroll
        for (int k = lane; k < KC; k += 32) call(k);
    } else {
        for (int k = lane; k < nb * F::ipb; k += 32) call(k);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (EXACT_N || c < n) s[c] = warp_sum(s[c]);
}

// 8-lane sub-warp row dot for K = nb * ipb == 40 (IQ4_NL or NVFP4 down with n_ff == 640):
// 4 rows per warp (32 rows per 256-thread block), 100% active lanes, bitwise identical addition tree to row_dot_multi.
template<int TY, int NC, bool EXACT_N = false, bool PRE = false>
__device__ __forceinline__ void row_dot_40_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                int t, float (&s)[NC], const typename Split<TY>::W* pw = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int k = t + 32 * i, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = PRE ? pw[i] : S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    {
        const int k = t + 16, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = PRE ? pw[2] : S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                float s16 = 0.0f;
                s16 += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
                s[c] = __fadd_rn(s[c], s16);
            }
        }
    }
    float s8[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s8[c] = 0.0f;
    {
        const int k = t + 8, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = PRE ? pw[3] : S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s8[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    {
        const int k = t + 24, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = PRE ? pw[4] : S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                float s24 = 0.0f;
                s24 += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
                s[c] = __fadd_rn(s[c], __fadd_rn(s8[c], s24));
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        }
    }
}

// 16-lane sub-warp row dot for K = nb * ipb == 20 (TD == 42, Q2_0 with n_ff == 640):
// 2 rows per warp (16 rows per 256-thread block), bitwise identical addition tree to row_dot_multi.
template<int TY, int NC, bool EXACT_N = false>
__device__ __forceinline__ void row_dot_20_sub16(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                 int t, float (&s)[NC]) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    {
        const int k = t, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    float s16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s16[c] = 0.0f;
    if (t < 4) {
        const int k = t + 16, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s16[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(s[c], s16[c]);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        }
    }
}

template<int TY, bool STAGE_GRID = kStageIqGrid<TY>>
__device__ __forceinline__ const uint32_t* stage_iq_grid(uint32_t* s_buf, int tid, int nthreads) {
    if constexpr (!STAGE_GRID) {
        return nullptr;
    } else if constexpr (TY == 16) {
        uint2* dst = (uint2*) s_buf;
        const uint2* src = (const uint2*) iq2xxs_grid;
        for (int i = tid; i < 256; i += nthreads) dst[i] = src[i];
        __syncthreads();
        return s_buf;
    } else if constexpr (TY == 17) {
        uint2* dst = (uint2*) s_buf;
        const uint2* src = (const uint2*) iq2xs_grid;
        for (int i = tid; i < 512; i += nthreads) dst[i] = src[i];
        __syncthreads();
        return s_buf;
    } else if constexpr (TY == 22) {
        uint2* dst = (uint2*) s_buf;
        const uint2* src = (const uint2*) iq2s_grid;
        for (int i = tid; i < 1024; i += nthreads) dst[i] = src[i];
        __syncthreads();
        return s_buf;
    } else if constexpr (TY == 18) {
        for (int i = tid; i < 256; i += nthreads) s_buf[i] = iq3xxs_grid[i];
        __syncthreads();
        return s_buf;
    } else if constexpr (TY == 29 || TY == 19) {
        uint2* dst = (uint2*) s_buf;
        const uint2* src = (const uint2*) iq1s_grid_gpu;
        for (int i = tid; i < 1024; i += nthreads) dst[i] = src[i];
        __syncthreads();
        return s_buf;
    } else {
        return nullptr;
    }
}

template<int TY, bool STAGE_GRID = kStageIqGrid<TY>>
struct IqGridWords {
    static constexpr int value = !STAGE_GRID ? 4 : (TY == 22 || TY == 29 || TY == 19) ? 2048 : (TY == 17) ? 1024 : (TY == 16) ? 512 :
                                 (TY == 18) ? 256 : 4;
};

// mmvq_kernel with the columns taken NC at a time.  After warp_sum every lane holds the same sum, so lane c stores
// column c.
template<int TY, int NC, bool STAGE_GRID = kStageIqGrid<TY>>
__global__ void __launch_bounds__(128) mmvq_multi_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                         const block_q8_1* __restrict__ x, float* __restrict__ y,
                                                         int n_in, int n_out, int ncols) {
    __shared__ alignas(16) uint32_t s_grid_buf[IqGridWords<TY, STAGE_GRID>::value];
    const uint32_t* s_grid = stage_iq_grid<TY, STAGE_GRID>(s_grid_buf, threadIdx.y * 32 + threadIdx.x, 128);
    pdl_wait();   // the grid table above is constant
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / Fmt<TY>::qk, xb = n_in / 32;
    const uint8_t* wr = w + (size_t) row * row_bytes;
    for (int c0 = 0; c0 < ncols; c0 += NC) {
        const int n = min(NC, ncols - c0);
        int off[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) off[c] = (c0 + min(c, n - 1)) * xb;
        float s[NC];
        row_dot_multi<TY, NC, false, STAGE_GRID>(wr, x, off, n, nb, lane, s, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < n && lane == c) y[(size_t) (c0 + c) * n_out + row] = s[c];
    }
}

// ---------------------------------------------------------------- grouped native experts
constexpr int GU_ROWS = 8;     // rows per block (one warp each)

// Group g is computed by block row g % gridDim.y: rows y, y + gridDim.y, ... < *n_groups.  The callers size the
// launch for the most groups a call can have (cap: every entry its own expert), but the count is only known on the
// device, and a verify window's PCIe call usually has no group at all: with one block row per possible group every
// unused one was cap x (2 n_ff / 8 + n_embd / 8) blocks that started only to return.  A smaller gridDim.y strides
// instead.  Each group's rows are computed by the same warp code in the same order either way, so the results do
// not depend on gridDim.y (gridDim.y = cap_groups is the one-row-per-group launch).
template<int TG>
__global__ void __launch_bounds__(256) native_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_tok,
                                                        const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                        float* __restrict__ gate, float* __restrict__ up) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * GU_ROWS + warp;             // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        [[maybe_unused]] float sc = 1.0f;
        if constexpr (TG == 40) sc = nvfp4_tail((const void*) grp_ptr[g], L)[is_up ? 1 : 0];
        for (int e = e0; e < e1; ++e) {
            float s = row_dot<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, lane);
            if constexpr (TG == 40) s *= sc;
            if (lane == 0) (is_up ? up : gate)[(size_t) e * L.n_ff + r] = s;
        }
    }
}

// native_gu_kernel with the group's entries taken GRP_NC at a time, each weight part decoded once per pass.
// A group has at most one entry per token of the window (a --spec 5 window carries up to 6 tokens),
// so 6 takes such windows in one pass; 8 would take ~64-80 registers.
constexpr int GRP_NC = 6;

// KC > 0: rows of KC calls (row_dot_multi's KC), and when every group has its own block row (no group stride) the
// dependents (the SwiGLU, then down) are let in at the start, so their launches and down's weight prefetch overlap the
// last wave; with the stride the waiting blocks would hold their slots through several waves.
template<int T, bool STAGE_GRID, int KC>
__device__ __forceinline__ void native_gu_multi_body(const unsigned long long* __restrict__ grp_ptr,
                                                     const int32_t* __restrict__ grp_start, int ng,
                                                     const int32_t* __restrict__ ent_tok,
                                                     const block_q8_1* __restrict__ xq, const NativeExpertLayout& L,
                                                     int r, bool is_up, size_t w_off, float* __restrict__ dst,
                                                     const uint32_t* s_grid) {
    const int lane = threadIdx.x & 31;
    const int nb = (int) (L.n_embd / Fmt<T>::qk), xb = (int) (L.n_embd / 32);
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // the group stride, as native_gu_kernel
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        [[maybe_unused]] const float sc = expert_out_scale<T>(grp_ptr[g], L, is_up ? 1 : 0);
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const int off1[1] = { ent_tok[e] * xb };
                float s1[1];
                row_dot_multi<T, 1, true, STAGE_GRID, KC>(wr, xq, off1, 1, nb, lane, s1, s_grid);
                tail_scale<T>(s1, sc);
                if (lane == 0) dst[(size_t) e * L.n_ff + r] = s1[0];
            } else if (n == 2) {
                const int off2[2] = { ent_tok[e] * xb, ent_tok[e + 1] * xb };
                float s2[2];
                row_dot_multi<T, 2, true, STAGE_GRID, KC>(wr, xq, off2, 2, nb, lane, s2, s_grid);
                tail_scale<T>(s2, sc);
                if (lane < 2) dst[(size_t) (e + lane) * L.n_ff + r] = s2[lane];
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
                float s[GRP_NC];
                row_dot_multi<T, GRP_NC, false, STAGE_GRID, KC>(wr, xq, off, n, nb, lane, s, s_grid);
                tail_scale<T>(s, sc);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) dst[(size_t) (e + c) * L.n_ff + r] = s[c];
            }
        }
    }
}

template<int TG, bool STAGE_GRID = kStageIqGrid<TG>, int KC = 0, int TU = TG>
__global__ void __launch_bounds__(256) native_gu_multi_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                              const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups,
                                                              const int32_t* __restrict__ ent_tok,
                                                              const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                              float* __restrict__ gate, float* __restrict__ up) {
    const int ng = *n_groups;
    if constexpr (KC > 0) {
        if (ng <= (int) gridDim.y) pdl_launch_dependents();   // one pass of groups: the dependents wait out one wave
    }
    if (blockIdx.y >= ng) return;
    __shared__ alignas(16) uint32_t s_grid_buf[IqGridWords<TG, STAGE_GRID>::value];
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE_GRID>(s_grid_buf, threadIdx.x, 256);
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * GU_ROWS + warp;             // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * (is_up ? L.up_row : L.gu_row);
    float* dst = is_up ? up : gate;
    if constexpr (TU != TG) {
        if (is_up) {
            native_gu_multi_body<TU, false, KC>(grp_ptr, grp_start, ng, ent_tok, xq, L, r, true, w_off, dst, nullptr);
            return;
        }
    }
    native_gu_multi_body<TG, STAGE_GRID, KC>(grp_ptr, grp_start, ng, ent_tok, xq, L, r, is_up, w_off, dst, s_grid);
}

// --exp gu_rows2=1: two rows a warp for the small windows (native_gu_rows2_kernel)
static bool gu_rows2_on() {
    static const bool on = xolotl::core::exp_flag("gu_rows2", 0) != 0;
    return on;
}

// native_gu_multi_kernel<TG, false, KC> with two adjacent rows a warp: a group of one entry (every group of a one-token
// window) issues both rows' weight loads before the first dot, half the blocks, so the launch is about one wave
// instead of two.  Each row is row_dot_multi's: the same calls, lane-strided the same way, summed in the same order,
// the same warp_sum and output scale, so the bits are native_gu_multi_kernel's; a larger group takes each row through
// row_dot_multi itself.
template<int TG, int KC>
__global__ void __launch_bounds__(256) native_gu_rows2_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                              const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups,
                                                              const int32_t* __restrict__ ent_tok,
                                                              const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                              float* __restrict__ gate, float* __restrict__ up) {
    using F = Fmt<TG>;
    using S = Split<TG>;
    const int ng = *n_groups;
    if (ng <= (int) gridDim.y) pdl_launch_dependents();   // as native_gu_multi_kernel's KC launch
    if (blockIdx.y >= ng) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = 2 * (blockIdx.x * GU_ROWS + warp);      // rows row0, row0 + 1 (n_ff is even: one side)
    if (row0 >= 2 * L.n_ff) return;
    const bool is_up = row0 >= L.n_ff;
    const int r0 = is_up ? row0 - (int) L.n_ff : row0;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r0 * L.gu_row;
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32);
    float* dst = is_up ? up : gate;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr0 = (const uint8_t*) grp_ptr[g] + w_off;
        const uint8_t* wr1 = wr0 + L.gu_row;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        [[maybe_unused]] const float sc = expert_out_scale<TG>(grp_ptr[g], L, is_up ? 1 : 0);
        if (e1 - e0 == 1) {
            const block_q8_1* x = xq + (size_t) ent_tok[e0] * xb;
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = lane; k < KC; k += 32) {
                const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                const typename S::W w0 = S::template load<false>(wr0, kbx, iqs, nullptr);
                const typename S::W w1 = S::template load<false>(wr1, kbx, iqs, nullptr);
                s0 += S::apply(w0, x + kbx * (F::qk / 32), iqs);
                s1 += S::apply(w1, x + kbx * (F::qk / 32), iqs);
            }
            float s2[2] = { warp_sum(s0), warp_sum(s1) };
            tail_scale<TG>(s2, sc);
            if (lane < 2) dst[(size_t) e0 * L.n_ff + r0 + lane] = s2[lane];
            continue;
        }
        for (int j = 0; j < 2; ++j) {
            const uint8_t* wr = j == 0 ? wr0 : wr1;
            for (int e = e0; e < e1; ++e) {
                const int off1[1] = { ent_tok[e] * xb };
                float s1[1];
                row_dot_multi<TG, 1, true, false, KC>(wr, xq, off1, 1, nb, lane, s1, nullptr);
                tail_scale<TG>(s1, sc);
                if (lane == 0) dst[(size_t) e * L.n_ff + r0 + j] = s1[0];
            }
        }
    }
}

// native_gu_multi_kernel with the group's activations in shared memory, kGuStageT entries at a time: a q8_1 block
// is 9 words, so the lanes' block-strided reads fall in distinct banks instead of spanning ~9 cache lines per load.
// The same loads in the same order from shared memory, so the same bits.
constexpr int kGuStageT = 8;

template<int TG, bool STAGE_GRID = kStageIqGrid<TG>>
__global__ void __launch_bounds__(256) native_gu_multi_sx_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                 const int32_t* __restrict__ grp_start,
                                                                 const int32_t* __restrict__ n_groups,
                                                                 const int32_t* __restrict__ ent_tok,
                                                                 const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                                 float* __restrict__ gate, float* __restrict__ up) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    __shared__ alignas(16) uint32_t s_grid_buf[IqGridWords<TG, STAGE_GRID>::value];
    extern __shared__ __align__(16) uint32_t s_x[];
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE_GRID>(s_grid_buf, threadIdx.x, 256);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * GU_ROWS + warp;             // 0 .. 2*n_ff
    const bool valid = row < 2 * L.n_ff;                     // every thread stages, so none returns early
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t w_off = valid ? (is_up ? L.up_off : 0) + (size_t) r * L.gu_row : 0;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int xw = xb * (int) (sizeof(block_q8_1) / sizeof(uint32_t));   // words per entry
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(s_x);
    float* dst = is_up ? up : gate;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        [[maybe_unused]] const float sc = expert_out_scale<TG>(grp_ptr[g], L, is_up ? 1 : 0);
        for (int c0 = e0; c0 < e1; c0 += kGuStageT) {
            const int nc = min(kGuStageT, e1 - c0);
            __syncthreads();                                 // the previous entries' reads are done
            for (int i = threadIdx.x; i < nc * xw; i += 256) {
                const int c = i / xw, w = i - c * xw;
                s_x[i] = reinterpret_cast<const uint32_t*>(xq + (size_t) ent_tok[c0 + c] * xb)[w];
            }
            __syncthreads();
            if (!valid) continue;
            for (int e = c0; e < c0 + nc; e += GRP_NC) {     // the GRP_NC passes of native_gu_multi_kernel
                const int n = min(GRP_NC, c0 + nc - e), b = e - c0;
                if (n == 1) {
                    const int off1[1] = { b * xb };
                    float s1[1];
                    row_dot_multi<TG, 1, true, STAGE_GRID>(wr, sx, off1, 1, nb, lane, s1, s_grid);
                    tail_scale<TG>(s1, sc);
                    if (lane == 0) dst[(size_t) e * L.n_ff + r] = s1[0];
                } else if (n == 2) {
                    const int off2[2] = { b * xb, (b + 1) * xb };
                    float s2[2];
                    row_dot_multi<TG, 2, true, STAGE_GRID>(wr, sx, off2, 2, nb, lane, s2, s_grid);
                    tail_scale<TG>(s2, sc);
                    if (lane < 2) dst[(size_t) (e + lane) * L.n_ff + r] = s2[lane];
                } else {
                    int off[GRP_NC];
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c) off[c] = (b + min(c, n - 1)) * xb;
                    float sm[GRP_NC];
                    row_dot_multi<TG, GRP_NC, false, STAGE_GRID>(wr, sx, off, n, nb, lane, sm, s_grid);
                    tail_scale<TG>(sm, sc);
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c)
                        if (c < n && lane == c) dst[(size_t) (e + c) * L.n_ff + r] = sm[c];
                }
            }
        }
    }
}

}  // namespace
}  // namespace xolotl::kernels
