// src/kernels/cuda/native_mmvq_q80_mma.cuh - the Q8_0 columns of native_mmvq.cu on int8 tensor cores, the argument
// checks and the small-format launch.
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

#include "native_mmvq_iq4xs_mma.cuh"
#include "native_mmvq_staged.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace basalt::kernels {
namespace {

// ---------------------------------------------------------------- Q8_0 columns on int8 tensor cores
// The one-row exact layout (native_small_q80_kernel, 4 warps, 32 blocks an iteration) has thread tid = 32 y + L add, in
// ascending kbx, the terms d_w * d_x * float(sumi) of the blocks kbx = tid / 4 (mod 32) at the 8 values 8 (tid % 4)..,
// then warp 0 adds warps 1, 2, 3 in order, then warp_sum's butterfly.  Each 8-value integer dot is exact whichever
// instruction computes it, so mma.sync m16n8k32 s8 computes it for 16 rows x 8 columns with A masked to the 8 values
// (four mmas a block).  Here warp w takes the chains c = kbx % 32 with c % 8 == w, i.e. reference lanes L = 4 w + grp of
// the four reference warps y = c / 8; it adds a chain's terms in ascending kbx exactly as the reference thread does,
// folds the four y in order, and the block replays the butterfly over L for every (row, column).  So every column is
// BITWISE a one-column call's (mmvq_multi_parity checks it).  A block owns 16 rows; the first chain's weights are read
// before pdl_wait.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void qm_mma(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ void qm_copy16(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
}
__device__ __forceinline__ void qm_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template<int N> __device__ __forceinline__ void qm_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
#endif
struct QmA { int a0, a1, a2, a3; float da, db; };   // rows g and g + 8: ints t and 4 + t of a block, and the scales

__device__ __forceinline__ void q80_mma_body(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                             float* __restrict__ y, int n_in, int n_out, int ncols, int bx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NS = 4;            // 3 stages in flight + 1 free slot -> 1 __syncthreads() per 8-block step
    constexpr int kInFlight = 3;
    constexpr int kRowBytes = 8 * (int) sizeof(Q80Block);   // 272 B = 17 * 16 B (68 words: 0 bank conflicts)
    __shared__ union {
        float part[8 * 16 * 33];
        uint4 align_dummy;
        uint8_t w[NS][16][kRowBytes];
    } smem;
    const int tid = int(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = bx * 16, nb = n_in / 32;
    const int nj0 = (nb + 31) / 32, nj1 = (nb + 23) / 32, nj2 = (nb + 15) / 32;
    const int total_steps = (nb + 7) / 8;
    auto step_k0 = [&](int s) -> int {
        if (s < nj0) return 32 * s;
        s -= nj0;
        if (s < nj1) return 8 + 32 * s;
        s -= nj1;
        if (s < nj2) return 16 + 32 * s;
        return 24 + 32 * (s - nj2);
    };
    const int r1 = tid >> 4, c1 = tid & 15;
    const uint8_t* p1 = reinterpret_cast<const uint8_t*>(w + (size_t) min(row0 + r1, n_out - 1) * nb) + c1 * 16;
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(w) & 15u) == 0u) && ((nb & 7) == 0);
    auto request = [&](int k0, int slot) {
        if (aligned16 && k0 + 8 <= nb) {
            const size_t boff = (size_t) k0 * sizeof(Q80Block);
            qm_copy16(&smem.w[slot][r1][c1 * 16], p1 + boff);
            if (c1 == 0) qm_copy16(&smem.w[slot][r1][256], p1 + boff + 256);
        } else {
            const int rem = min(8, nb - k0);
            const int n16 = rem * (int) (sizeof(Q80Block) / 2);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(p1 - c1 * 16 + (size_t) k0 * sizeof(Q80Block));
            uint16_t* dst = reinterpret_cast<uint16_t*>(smem.w[slot][r1]);
            for (int i = c1; i < n16; i += 16) dst[i] = src[i];
        }
    };
    auto load_smem = [&](int slot) {
        const int off = wp * (int) sizeof(Q80Block);
        const uint8_t* pa = smem.w[slot][g] + off;
        const uint8_t* pb = smem.w[slot][g + 8] + off;
        QmA r;
        r.a0 = load_int_b2(reinterpret_cast<const int8_t*>(pa + 2), t);
        r.a2 = load_int_b2(reinterpret_cast<const int8_t*>(pa + 2), 4 + t);
        r.a1 = load_int_b2(reinterpret_cast<const int8_t*>(pb + 2), t);
        r.a3 = load_int_b2(reinterpret_cast<const int8_t*>(pb + 2), 4 + t);
        r.da = __half2float(*reinterpret_cast<const half*>(pa));
        r.db = __half2float(*reinterpret_cast<const half*>(pb));
        return r;
    };
    for (int s = 0; s < kInFlight; ++s) {
        if (s < total_steps) request(step_k0(s), s);
        qm_commit();
    }
    pdl_launch_dependents();
    pdl_wait();
    const int xoff_g = min(g, ncols - 1) * nb;
    const int xoff_c0 = min(2 * t, ncols - 1) * nb;
    const int xoff_c1 = min(2 * t + 1, ncols - 1) * nb;
    float v[4][4];
    // grp 0: k 0-7 (ints 0, 1: lanes t < 2, a0 a1); 1: k 8-15 (t >= 2, a0 a1); 2: k 16-23 (t < 2, a2 a3); 3: t >= 2, a2 a3
    const bool lo = t < 2;
    auto block = [&](const QmA& A, int kbx, float (&acc)[4][4]) {
        const Q81Block& xgb = x[xoff_g + kbx];
        const uint32_t b0 = g < ncols ? (uint32_t) reinterpret_cast<const int*>(xgb.qs)[t] : 0u;
        const uint32_t b1 = g < ncols ? (uint32_t) reinterpret_cast<const int*>(xgb.qs)[4 + t] : 0u;
        const float dx0 = __low2float(x[xoff_c0 + kbx].ds), dx1 = __low2float(x[xoff_c1 + kbx].ds);
#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            const bool mine = (grp & 1) ? !lo : lo, hi = grp >= 2;
            const uint32_t m0 = mine && !hi ? (uint32_t) A.a0 : 0u, m1 = mine && !hi ? (uint32_t) A.a1 : 0u;
            const uint32_t m2 = mine && hi ? (uint32_t) A.a2 : 0u, m3 = mine && hi ? (uint32_t) A.a3 : 0u;
            int si[4];
            qm_mma(si, m0, m1, m2, m3, b0, b1);
            acc[grp][0] += A.da * dx0 * float(si[0]);
            acc[grp][1] += A.da * dx1 * float(si[1]);
            acc[grp][2] += A.db * dx0 * float(si[2]);
            acc[grp][3] += A.db * dx1 * float(si[3]);
        }
    };
    int st = 0;
#pragma unroll 1
    for (int yy = 0; yy < 4; ++yy) {   // chain c = 8 yy + wp
        float acc[4][4];
#pragma unroll
        for (int a = 0; a < 4; ++a)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[a][q] = 0.0f;
        for (int k0 = 8 * yy; k0 < nb; k0 += 32, ++st) {
            qm_wait<kInFlight - 1>();
            __syncthreads();
            if (st + kInFlight < total_steps) request(step_k0(st + kInFlight), (st + kInFlight) & 3);
            qm_commit();
            const int kbx = k0 + wp;
            if (kbx < nb) block(load_smem(st & 3), kbx, acc);
        }
#pragma unroll
        for (int a = 0; a < 4; ++a)
#pragma unroll
            for (int q = 0; q < 4; ++q) v[a][q] = yy == 0 ? acc[a][q] : v[a][q] + acc[a][q];
    }
    qm_wait<0>();
    __syncthreads();
    // lane L = 4 wp + grp's sums, [column][row][L]
#pragma unroll
    for (int grp = 0; grp < 4; ++grp)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int row = g + 8 * (q >> 1), col = 2 * t + (q & 1);
            smem.part[(col * 16 + row) * 33 + 4 * wp + grp] = v[grp][q];
        }
    __syncthreads();
    if (tid < 16 * ncols) {   // warp_sum's butterfly (16, 8, 4, 2, 1) as lane 0 sees it
        const int row = tid % 16, col = tid / 16;
        const float* p = smem.part + (col * 16 + row) * 33;
        float r16[16], r8[8], r4[4];
#pragma unroll
        for (int L = 0; L < 16; ++L) r16[L] = p[L] + p[L + 16];
#pragma unroll
        for (int L = 0; L < 8; ++L) r8[L] = r16[L] + r16[L + 8];
#pragma unroll
        for (int L = 0; L < 4; ++L) r4[L] = r8[L] + r8[L + 4];
        const float r2a = r4[0] + r4[2], r2b = r4[1] + r4[3];
        if (row0 + row < n_out) y[(size_t) col * n_out + row0 + row] = r2a + r2b;
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

__global__ void __launch_bounds__(256) native_q80_mma_kernel(const Q80Block* __restrict__ w,
                                                             const Q81Block* __restrict__ x, float* __restrict__ y,
                                                             int n_in, int n_out, int ncols) {
    q80_mma_body(w, x, y, n_in, n_out, ncols, int(blockIdx.x));
}

__global__ void __launch_bounds__(256) native_q80_mma_seg_kernel(const Q80Block* __restrict__ w, SegArgs a, int n_in,
                                                                 int ncols) {
    const SegPick p = seg_pick(a, int(blockIdx.x));
    q80_mma_body(w + std::size_t(p.row0) * (n_in / 32), p.x, p.y, n_in, p.n_out, ncols, p.bx);
}

bool launch_q80_mma(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    // a head-sized product (many blocks of 16 rows) from 4 columns, others from 7 (narrow dense products lose at 4-6
    // columns, where 16-row blocks at two a SM hide less latency)
    if (mmvq_mma_sms() == 0 || ncols < (n_out >= 65536 ? 4 : 7)) return false;
    launch_pdl(native_q80_mma_kernel, dim3(unsigned((n_out + 15) / 16)), dim3(256), 0, s,
               static_cast<const Q80Block*>(weights), static_cast<const Q81Block*>(x_q8_1), y, n_in, n_out, ncols);
    return true;
}

constexpr int MAX_PLANES_NCOLS = 320;
constexpr int MAX_QUANT_NCOLS = 320;

void validate_shape(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > MAX_NCOLS) throw std::invalid_argument("native MMVQ requires 1 <= ncols <= 8 (ncols " + std::to_string(ncols) + ", n_in " + std::to_string(n_in) + ")");
}
void validate_planes_shape(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > MAX_PLANES_NCOLS) {
        throw std::invalid_argument("native planes MMVQ requires 1 <= ncols <= " + std::to_string(MAX_PLANES_NCOLS) + " (ncols " + std::to_string(ncols) + ", n_in " + std::to_string(n_in) + ")");
    }
}
void validate_quant_shape(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > MAX_QUANT_NCOLS) {
        throw std::invalid_argument("native q8_1 quantize requires 1 <= ncols <= " + std::to_string(MAX_QUANT_NCOLS) + " (ncols " + std::to_string(ncols) + ", n_in " + std::to_string(n_in) + ")");
    }
}
void validate_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % 4 != 0) {
        throw std::invalid_argument("native MMVQ requires non-null 4-byte aligned device pointers");
    }
}
void validate_stream(void* stream) {
    if (!stream) throw std::invalid_argument("native MMVQ requires an explicit non-null CUDA stream");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("native MMVQ launch: ") + cudaGetErrorString(error));
    }
}


template<typename Weight, int Qi>
void small_mmvq(const void* weights, const void* x_q8_1, float* y,
                int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<SmallTraits<Weight, Qi>>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Weight*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 32 < 2 * WARPS * WARP / Qi) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        if constexpr (std::is_same_v<Weight, Q80Block>)
            launch_pdl(native_small_q80_kernel<true>, dim3(blocks), threads, 0, s, w, x, y, n_in, n_out);
        else
            native_small_mmvq_kernel<Weight, Qi, true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        if constexpr (std::is_same_v<Weight, Q80Block>)
            launch_pdl(native_small_q80_kernel<false>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in, n_out);
        else
            native_small_mmvq_kernel<Weight, Qi, false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}


}  // namespace
}  // namespace basalt::kernels
