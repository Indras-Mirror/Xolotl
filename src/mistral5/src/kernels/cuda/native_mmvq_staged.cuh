// src/kernels/cuda/native_mmvq_staged.cuh - the staged Q6_K columns of native_mmvq.cu and the multi-column launches.
//
// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include "native_mmvq_multi.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace basalt::kernels {
namespace {

// ---------------------------------------------------------------- Q6_K columns on short rows (exact layout)
// With few blocks per row the exact layout's one-row block does little work per launch slot and its threads reload the
// columns' q8_1 words for every row.  Here a block stages the columns once, per lane as {u0, u1, d8_0, d8_1} (the words
// and scales Q6KTraits::apply reads), and each warp walks whole rows.  Lane L adds the blocks kbx = w + 4 i of each
// reference warp w at iqs L in ascending kbx (that warp's sum), then the four sums in warp order (the partial[] fold),
// then warp_sum: the exact layout's order, so every column is bitwise a single-column call's.
constexpr int kStagedWarps = 8;
constexpr int kStagedMaxBlocks = 8;   // blocks of 256 per row that take it
constexpr int kStagedRowsPerSm = 16;  // and the fewest rows per SM
constexpr int kStagedRowsPerWarp = 2;

// A lane's words of one Q6_K block (Q6KTraits::load's, scales read too), so a warp's rows can be read before their dots.
struct Q6Words {
    int vl, vh, sc[2];
    float d;
};
__device__ __forceinline__ Q6Words q6_words(const Q6KBlock* __restrict__ b, int lane) {
    const Q6KTraits::W r = Q6KTraits::load(b, lane);
    return {r.vl, r.vh, {r.scales[0], r.scales[4]}, r.d};
}

// Stage: block `block` of `n_blocks` stages the columns in `xs` and its warps take rows block * kStagedWarps + warp,
// then n_blocks * kStagedWarps further on, kStagedRowsPerWarp of them at a time: all their NB blocks' words are read
// before the first dot, and each row's sums are the ones above in the same order.
template<int NCOLS, int NB>
__device__ __forceinline__ void q6_k_staged_rows(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                                 float* __restrict__ y, int n_out, float4* xs, int block,
                                                 int n_blocks) {
    const int lane = int(threadIdx.x), warp = int(threadIdx.y);
    const int x_stride = NB * 256 / Q8K;
    for (int i = warp * WARP + lane; i < NB * NCOLS * WARP; i += kStagedWarps * WARP) {
        const int L = i % WARP, j = (i / WARP) % NCOLS, kbx = i / (WARP * NCOLS);
        const Q81Block* xb = x + std::size_t(j) * x_stride + kbx * 8 + 4 * (L / 16) + (L % 16) / 8;
        xs[i] = make_float4(__int_as_float(reinterpret_cast<const int*>(xb[0].qs)[L % 8]),
                            __int_as_float(reinterpret_cast<const int*>(xb[2].qs)[L % 8]), __low2float(xb[0].ds),
                            __low2float(xb[2].ds));
    }
    __syncthreads();
    const int step = n_blocks * kStagedWarps;
    for (int row0 = block * kStagedWarps + warp; row0 < n_out; row0 += kStagedRowsPerWarp * step) {
        Q6Words wv[kStagedRowsPerWarp][NB];
#pragma unroll
        for (int r = 0; r < kStagedRowsPerWarp; ++r) {
            const Q6KBlock* wr = w + std::size_t(min(row0 + r * step, n_out - 1)) * NB;
#pragma unroll
            for (int kbx = 0; kbx < NB; ++kbx) wv[r][kbx] = q6_words(wr + kbx, lane);
        }
#pragma unroll
        for (int r = 0; r < kStagedRowsPerWarp; ++r) {
            const int row = row0 + r * step;
            if (row >= n_out) break;
            float acc[NCOLS][4];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j)
#pragma unroll
                for (int v = 0; v < 4; ++v) acc[j][v] = 0.0f;
#pragma unroll
            for (int kbx = 0; kbx < NB; ++kbx) {
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const float4 xv = xs[(kbx * NCOLS + j) * WARP + lane];
                    const int u[2] = {__float_as_int(xv.x), __float_as_int(xv.y)};
                    const float d8[2] = {xv.z, xv.w};
                    acc[j][kbx % 4] += q6_q8_dot_sc(wv[r][kbx].vl, wv[r][kbx].vh, u, wv[r][kbx].sc, wv[r][kbx].d, d8);
                }
            }
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                float t = acc[j][0];
#pragma unroll
                for (int v = 1; v < 4; ++v) t += acc[j][v];
                t = warp_sum(t);
                if (lane == 0) y[std::size_t(j) * n_out + row] = t;
            }
        }
    }
}

template<int NCOLS, int NB>
__launch_bounds__(kStagedWarps * WARP)
__global__ void native_q6_k_staged_kernel(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                          float* __restrict__ y, int n_out) {
    __shared__ float4 xs[NB * NCOLS * WARP];
    pdl_wait();
    q6_k_staged_rows<NCOLS, NB>(w, x, y, n_out, xs, int(blockIdx.x), int(gridDim.x));
}

// The device's SM count, per device.
int device_sms() {
    static std::atomic<int> known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            v = sms;
        } else {
            (void) cudaGetLastError();
            v = -1;
        }
        known[dev].store(v, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}

// Rows shorter than kStagedMaxBlocks blocks, at least kStagedRowsPerSm per SM. Each warp takes kStagedRowsPerWarp rows:
// the staging is shared by enough rows, and the blocks still end often enough for the kernels of the head's other
// branches (a cluster launch needs several free slots at once) to start beside it.
template<int NCOLS>
bool launch_q6_k_staged(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const int sms = device_sms();
    if (n_in / 256 >= kStagedMaxBlocks || sms == 0 || n_out < kStagedRowsPerSm * sms) return false;
    constexpr int kRowsPerBlock = kStagedWarps * kStagedRowsPerWarp;
    const dim3 grid(unsigned((n_out + kRowsPerBlock - 1) / kRowsPerBlock)), threads(WARP, kStagedWarps);
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    switch (n_in / 256) {
    case 1: launch_pdl(native_q6_k_staged_kernel<NCOLS, 1>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 2: launch_pdl(native_q6_k_staged_kernel<NCOLS, 2>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 3: launch_pdl(native_q6_k_staged_kernel<NCOLS, 3>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 4: launch_pdl(native_q6_k_staged_kernel<NCOLS, 4>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 5: launch_pdl(native_q6_k_staged_kernel<NCOLS, 5>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 6: launch_pdl(native_q6_k_staged_kernel<NCOLS, 6>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 7: launch_pdl(native_q6_k_staged_kernel<NCOLS, 7>, grid, threads, 0, s, w, x, y, n_out); return true;
    default: return false;
    }
}

bool launch_q80_mma(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, cudaStream_t s);

template<typename F, int NCOLS>
void launch_multi_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if (!g_multi_exact) {
        constexpr int NW = NCOLS <= 4 ? 4 : 2;
        const unsigned blocks = unsigned((std::size_t(n_out) + 1) / 2);
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, NW, 2>, dim3(blocks), dim3(WARP, NW), 0, s, w, x, y, n_in, n_out);
        return;
    }
    if constexpr (std::is_same_v<F, Q6KTraits>) {
        if (launch_q6_k_staged<NCOLS>(weights, x_q8_1, y, n_in, n_out, s)) return;
    }
    const dim3 threads(WARP, WARPS);
    // Q8_0 at 2-3 columns in the one-row layout: the weights loaded before the wait, as at one column (4+ columns
    // measured slower: the preloaded words cost occupancy where the activation loads bind)
    if constexpr (std::is_same_v<F, SmallTraits<Q80Block, 8>> && NCOLS <= 3) {
        if (n_in / F::DIV >= F::BPI) {
            launch_pdl(native_small_q80_kernel<false, false, NCOLS>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in,
                       n_out);
            return;
        }
    }
    if constexpr (std::is_same_v<F, SmallTraits<Q80Block, 8>> && NCOLS >= 4) {
        if (n_in / F::DIV >= F::BPI && launch_q80_mma(weights, x_q8_1, y, n_in, n_out, NCOLS, s)) return;
    }
    if (n_in / F::DIV < F::BPI) {
        constexpr int ROWS = 2;
        const unsigned blocks = unsigned((std::size_t(n_out) + ROWS - 1) / ROWS);
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS>, dim3(blocks), threads, 0, s, w, x, y, n_in, n_out);
    } else {
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in,
                   n_out);
    }
}

template<typename F>
void launch_multi(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                  void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 2: launch_multi_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: launch_multi_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: launch_multi_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: launch_multi_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: launch_multi_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: launch_multi_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: launch_multi_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: throw std::invalid_argument("native MMVQ multi-column launch requires 2 <= ncols <= 8");
    }
}

}  // namespace
}  // namespace basalt::kernels
