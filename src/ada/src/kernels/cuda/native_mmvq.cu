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

#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/kernels/bf16_bits.hpp"
#include "xolotl/kernels/bf16_gemv.hpp"
#include "xolotl/kernels/dp4a.hpp"
#include "xolotl/kernels/packed_byte.hpp"
#include "xolotl/kernels/q8_1_finite.hpp"
#include "xolotl/kernels/iq_kernels.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "native_mmvq_wide.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <string>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "native_mmvq_common.cuh"
#include "native_mmvq_single.cuh"
#include "native_mmvq_q6k.cuh"
#include "native_mmvq_small.cuh"
#include "native_mmvq_multi.cuh"
#include "native_mmvq_staged.cuh"
#include "native_mmvq_iq4xs_mma.cuh"
#include "native_mmvq_q80_mma.cuh"

namespace xolotl::kernels {

void native_mmvq_set_multi_exact(bool exact) { g_multi_exact = exact; }
bool native_mmvq_multi_exact() { return g_multi_exact; }

void native_mmvq_set_mma(bool on) { g_mmvq_mma = on; g_mmvq_mma_min_t = 1; }   // tests: every column count
bool native_mmvq_mma() { return g_mmvq_mma; }
bool native_mmvq_mma_available() { return mmvq_mma_sms() > 0; }
long native_mmvq_mma_launches() { return g_mmvq_mma_launches.load(std::memory_order_relaxed); }

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    validate_quant_shape(n_in, ncols);
    return std::size_t(ncols) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
}

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_quant_shape(n_in, ncols);
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    // Columns are contiguous and n_in is a multiple of 32, so ncols columns quantize as one vector of
    // ncols * n_in elements: every 32-element block stays inside one column.
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    launch_pdl(native_quantize_q8_1_kernel, dim3(blocks), dim3(QUANT_THREADS), 0, static_cast<cudaStream_t>(stream), x,
               static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream) {
    validate_quant_shape(n_in, ncols);
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    launch_pdl(native_swiglu_quantize_q8_1_kernel, dim3(blocks), dim3(QUANT_THREADS), 0, static_cast<cudaStream_t>(stream),
               gate, up, static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q5KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q5KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / QK < VDR * WARPS * WARP / QI) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q5_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q5_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    // Validate all outputs before enqueueing the first operation.
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q5_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q20Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q20Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 64 < WARPS * WARP / 2) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q2_0_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q2_0_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q2_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q3KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q3KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q3_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q3_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        if (g_multi_exact && g_mmvq_mma && ncols >= g_mmvq_mma_min_t + (n_in > n_out ? 1 : 0)) {
            if (const int sms = mmvq_mma_sms()) {
                launch_iq4_xs_mma(weights, x_q8_1, y, n_in, n_out, ncols, sms, static_cast<cudaStream_t>(stream));
                launch_check();
                return;
            }
        }
        launch_multi<IQ4XSTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const IQ4XSBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < 4 * WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_iq4_xs_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_iq4_xs_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q4KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q4KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q4_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q4_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q6KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q6_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q6_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q6_k_mmvq_rows(const void* weights, const int32_t* rows, const void* x_q8_1, float* y, int n_in, int n_out,
                           void* stream) {
    validate_shape(n_in, 1, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(rows);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q6_k_mmvq_rows_kernel<true><<<blocks, threads, 0, s>>>(w, rows, x, y, n_in, n_out);
    } else {
        native_q6_k_mmvq_rows_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, rows, x, y, n_in, n_out);
    }
    launch_check();
}

bool native_shexp_q6k_ok(int gate_type, int up_type, int down_type, int n_embd, int n_ff) {
    constexpr int kQ6K = 14;   // GGML_TYPE_Q6_K
    return gate_type == kQ6K && up_type == kQ6K && down_type == kQ6K && n_embd % 256 == 0 && n_ff % 256 == 0 &&
           n_embd / 256 >= WARPS * WARP / 32 && n_embd <= 16384 && n_ff <= 16384;
}

void native_shexp_q6k(const float* x, void* x_q8_1, const void* w_gate, const void* w_up, const void* w_down,
                      const uint16_t* w_gate_inp, float* gate, float* up, float* g, float* out, int n_embd, int n_ff,
                      void* stream) {
    validate_pointer(x);
    validate_pointer(w_gate);
    validate_pointer(w_up);
    validate_pointer(w_down);
    validate_pointer(w_gate_inp);
    validate_stream(stream);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    const auto* wg = static_cast<const Q6KBlock*>(w_gate);
    const auto* wu = static_cast<const Q6KBlock*>(w_up);
    validate_pointer(x_q8_1);
    const size_t hs = size_t(n_ff / 32) * sizeof(Q81Block);
    const dim3 grid((unsigned) n_ff, 3u);
    const auto* xq = static_cast<const Q81Block*>(x_q8_1);
    const unsigned qb = unsigned((n_embd + QUANT_THREADS - 1) / QUANT_THREADS);
    native_quantize_q8_1_kernel<<<qb, QUANT_THREADS, 0, s>>>(x, static_cast<Q81Block*>(x_q8_1), n_embd);
#define SHEXP_GU(N) case N: shexp_q6k_gu_kernel<N><<<grid, threads, 0, s>>>(x, xq, wg, wu, w_gate_inp, gate, up, g, n_embd, n_ff); break
    switch (mmvf_block_size(n_embd)) {
        SHEXP_GU(32); SHEXP_GU(64); SHEXP_GU(96); SHEXP_GU(128);
        SHEXP_GU(160); SHEXP_GU(192); SHEXP_GU(224); SHEXP_GU(256);
    }
#undef SHEXP_GU
    const auto* wd = static_cast<const Q6KBlock*>(w_down);
    if (n_ff / 256 < WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_embd) + WARPS - 1) / WARPS);
        shexp_q6k_down_kernel<true><<<blocks, threads, hs, s>>>(gate, up, wd, g, out, n_ff, n_embd);
    } else {
        shexp_q6k_down_kernel<false><<<unsigned(n_embd), threads, hs, s>>>(gate, up, wd, g, out, n_ff, n_embd);
    }
    launch_check();
}

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q40Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q50Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q80Block, 8>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_mmvq_heads(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int n_heads,
                            void* stream) {
    validate_shape(n_in, 1, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    if (n_heads <= 0 || n_heads > 65535) throw std::invalid_argument("native MMVQ heads take 1..65535 matrices");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* w = static_cast<const Q80Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 32 < 2 * WARPS * WARP / 8) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        launch_pdl(native_small_q80_heads_kernel<true>, dim3(blocks, unsigned(n_heads)), threads, 0, s, w, x, y, n_in,
                   n_out);
    } else {
        launch_pdl(native_small_q80_heads_kernel<false>, dim3(unsigned(n_out), unsigned(n_heads)), threads, 0, s, w, x,
                   y, n_in, n_out);
    }
    launch_check();
}

void native_q8_0_mmvq_segments(const void* weights, const Q80Segments& seg, int n_in, int ncols, void* stream) {
    if (seg.n < 1 || seg.n > 3) throw std::invalid_argument("native_q8_0_mmvq_segments takes 1 to 3 segments");
    validate_shape(n_in, ncols, 32);
    validate_pointer(weights);
    validate_stream(stream);
    const auto* w = static_cast<const Q80Block*>(weights);
    const auto s = static_cast<cudaStream_t>(stream);
    const std::size_t row_bytes = std::size_t(n_in / 32) * sizeof(Q80Block);
    const auto separate = [&] {
        for (int i = 0; i < seg.n; ++i)
            native_q8_0_mmvq(static_cast<const uint8_t*>(weights) + seg.row0[i] * row_bytes, seg.x[i], seg.y[i], n_in,
                             seg.n_out[i], ncols, stream);
    };
    // the kernel each segment's own call takes (small_mmvq / launch_multi_n): one launch only where they all take the
    // one-row layout of the same kernel
    constexpr int BPI = 2 * WARPS * WARP / 8;
    bool mma = false;
    for (int i = 0; i < seg.n; ++i) {
        validate_pointer(seg.x[i]);
        validate_pointer(seg.y[i]);
        if (seg.n_out[i] <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        const bool m = ncols >= 4 && mmvq_mma_sms() != 0 && ncols >= (seg.n_out[i] >= 65536 ? 4 : 7);
        if (i == 0) mma = m;
        else if (m != mma) return separate();
    }
    if (n_in / 32 < BPI || (ncols > 1 && !g_multi_exact)) return separate();
    const int rows_a_block = mma ? 16 : 1;
    SegArgs a{};
    int end = 0;
    for (int i = 0; i < 3; ++i) {
        const int k = i < seg.n ? i : seg.n - 1;   // past the last segment: an empty copy of it
        if (i < seg.n) end += (seg.n_out[i] + rows_a_block - 1) / rows_a_block;
        a.end[i] = end;
        a.row0[i] = seg.row0[k];
        a.n_out[i] = seg.n_out[k];
        a.x[i] = static_cast<const Q81Block*>(seg.x[k]);
        a.y[i] = seg.y[k];
    }
    const dim3 grid{unsigned(end)}, threads(WARP, WARPS);
    using F = SmallTraits<Q80Block, 8>;
    if (mma) {
        launch_pdl(native_q80_mma_seg_kernel, grid, dim3(256), 0, s, w, a, n_in, ncols);
    } else {
        switch (ncols) {
        case 1: launch_pdl(native_small_q80_seg_kernel<1>, grid, threads, 0, s, w, a, n_in); break;
        case 2: launch_pdl(native_small_q80_seg_kernel<2>, grid, threads, 0, s, w, a, n_in); break;
        case 3: launch_pdl(native_small_q80_seg_kernel<3>, grid, threads, 0, s, w, a, n_in); break;
        case 4: launch_pdl(native_mmvq_multi_seg_kernel<F, 4>, grid, threads, 0, s, w, a, n_in); break;
        case 5: launch_pdl(native_mmvq_multi_seg_kernel<F, 5>, grid, threads, 0, s, w, a, n_in); break;
        case 6: launch_pdl(native_mmvq_multi_seg_kernel<F, 6>, grid, threads, 0, s, w, a, n_in); break;
        case 7: launch_pdl(native_mmvq_multi_seg_kernel<F, 7>, grid, threads, 0, s, w, a, n_in); break;
        default: launch_pdl(native_mmvq_multi_seg_kernel<F, 8>, grid, threads, 0, s, w, a, n_in); break;
        }
    }
    launch_check();
}

}  // namespace xolotl::kernels

#include "native_mmvq_planes.cuh"

namespace xolotl::kernels {

void native_q8_planes_mmvq(const void* planes, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                           void* stream, float softcap) {
    validate_planes_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(planes);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* codes = static_cast<const int8_t*>(planes);
    const Q8Planes w{codes, reinterpret_cast<const half*>(codes + std::size_t(n_out) * n_in), nullptr};
    const int row0 = 0;
    const Q81Block* xs = static_cast<const Q81Block*>(x_q8_1);
    launch_q8p_chain(&w, &row0, &n_out, &xs, &y, 1, n_in, ncols, static_cast<cudaStream_t>(stream), softcap);
    launch_check();
}

void native_q8_planes_mmvq_segments(const void* planes, int total_rows, const Q80Segments& seg, int n_in, int ncols,
                                    void* stream) {
    if (seg.n < 1 || seg.n > 3) throw std::invalid_argument("native_q8_planes_mmvq_segments takes 1 to 3 segments");
    validate_planes_shape(n_in, ncols, 32);
    validate_pointer(planes);
    validate_stream(stream);
    const auto* codes = static_cast<const int8_t*>(planes);
    const Q8Planes w1{codes, reinterpret_cast<const half*>(codes + std::size_t(total_rows) * n_in), nullptr};
    const Q8Planes w[3] = {w1, w1, w1};
    const Q81Block* xs[3];
    for (int i = 0; i < seg.n; ++i) {
        validate_pointer(seg.x[i]);
        validate_pointer(seg.y[i]);
        if (seg.n_out[i] <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        xs[i] = static_cast<const Q81Block*>(seg.x[i]);
    }
    launch_q8p_chain(w, seg.row0, seg.n_out, xs, seg.y, seg.n, n_in, ncols, static_cast<cudaStream_t>(stream), 0.0f);
    launch_check();
}

void native_i8row_mmvq_multi(const I8RowMat* mats, int n, const void* x_q8_1, int n_in, int ncols, void* stream) {
    if (n < 1 || n > 3) throw std::invalid_argument("native_i8row_mmvq_multi takes 1 to 3 matrices");
    validate_planes_shape(n_in, ncols, 32);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    if (ncols > 3) {   // the tensor-core tiles: the same chain
        native_i8row_mmvq_tiles_multi(mats, n, x_q8_1, n_in, ncols, stream);
        return;
    }
    if (n_in % 512 != 0) {   // the 8-block steps: the same chain, a launch each
        for (int i = 0; i < n; ++i) native_i8row_mmvq(mats[i].w, x_q8_1, mats[i].y, n_in, mats[i].n_out, ncols, stream);
        return;
    }
    I8Mats m{};
    int end = 0;
    for (int i = 0; i < 3; ++i) {
        const int k = i < n ? i : n - 1;
        validate_pointer(mats[k].w);
        validate_pointer(mats[k].y);
        if (mats[k].n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        if (((uintptr_t) mats[k].w & 15) != 0) throw std::invalid_argument("native MMVQ: int8 rows must be 16-byte aligned");
        if (i < n) end += (mats[k].n_out + 3) / 4;
        m.w[i] = static_cast<const int8_t*>(mats[k].w);
        m.s[i] = reinterpret_cast<const float*>(m.w[i] + std::size_t(mats[k].n_out) * n_in);
        m.y[i] = mats[k].y;
        m.n_out[i] = mats[k].n_out;
        m.end[i] = end;
    }
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
    case 1: launch_pdl(native_i8row_gemv_kernel<1>, dim3(unsigned(end)), dim3(128), 0, s, m, x, n_in, (const float*) nullptr, (const float*) nullptr); break;
    case 2: launch_pdl(native_i8row_gemv_kernel<2>, dim3(unsigned(end)), dim3(128), 0, s, m, x, n_in, (const float*) nullptr, (const float*) nullptr); break;
    default: launch_pdl(native_i8row_gemv_kernel<3>, dim3(unsigned(end)), dim3(128), 0, s, m, x, n_in, (const float*) nullptr, (const float*) nullptr); break;
    }
    launch_check();
}

bool native_i8row_swiglu_down_supported(int n_in, int ncols, const void* weights) {
    return ncols >= 1 && ncols <= 3 && n_in % 512 == 0 && n_in <= 8192 && ((uintptr_t) weights & 15) == 0;
}

void native_i8row_swiglu_down(const float* gate, const float* up, const void* weights, float* y, int n_in, int n_out,
                              int ncols, void* stream) {
    if (!native_i8row_swiglu_down_supported(n_in, ncols, weights) || n_out <= 0)
        throw std::invalid_argument("native_i8row_swiglu_down: 1 to 3 columns of a multiple of 512 up to 8192, aligned rows");
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(y);
    validate_stream(stream);
    I8Mats m{};
    const int end = (n_out + 3) / 4;
    for (int i = 0; i < 3; ++i) {
        m.w[i] = static_cast<const int8_t*>(weights);
        m.s[i] = reinterpret_cast<const float*>(m.w[i] + std::size_t(n_out) * n_in);
        m.y[i] = y;
        m.n_out[i] = n_out;
        m.end[i] = end;
    }
    const auto s = static_cast<cudaStream_t>(stream);
    const size_t smem = std::size_t(ncols) * (n_in / 32) * sizeof(Q81Block);
    switch (ncols) {
    case 1: launch_pdl(native_i8row_gemv_kernel<1, true>, dim3(unsigned(end)), dim3(128), smem, s, m, (const Q81Block*) nullptr, n_in, gate, up); break;
    case 2: launch_pdl(native_i8row_gemv_kernel<2, true>, dim3(unsigned(end)), dim3(128), smem, s, m, (const Q81Block*) nullptr, n_in, gate, up); break;
    default: launch_pdl(native_i8row_gemv_kernel<3, true>, dim3(unsigned(end)), dim3(128), smem, s, m, (const Q81Block*) nullptr, n_in, gate, up); break;
    }
    launch_check();
}

void native_i8row_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_planes_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* codes = static_cast<const int8_t*>(weights);
    if (ncols <= 3 && n_in % 512 == 0 && ((uintptr_t) weights & 15) == 0) {
        const I8RowMat m{weights, y, n_out};
        native_i8row_mmvq_multi(&m, 1, x_q8_1, n_in, ncols, stream);
        return;
    }
    const Q8Planes w{codes, nullptr, reinterpret_cast<const float*>(codes + std::size_t(n_out) * n_in)};
    const int row0 = 0;
    const Q81Block* xs = static_cast<const Q81Block*>(x_q8_1);
    launch_q8p_chain(&w, &row0, &n_out, &xs, &y, 1, n_in, ncols, static_cast<cudaStream_t>(stream), 0.0f);
    launch_check();
}

void native_i8row_mmvq_tiles(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const I8RowMat m{weights, y, n_out};
    native_i8row_mmvq_tiles_multi(&m, 1, x_q8_1, n_in, ncols, stream);
}

void native_i8row_mmvq_tiles_multi(const I8RowMat* mats, int n, const void* x_q8_1, int n_in, int ncols, void* stream) {
    if (n < 1 || n > 3) throw std::invalid_argument("native_i8row_mmvq_tiles_multi takes 1 to 3 matrices");
    validate_planes_shape(n_in, ncols, 32);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    Q8Planes w[3] = {};
    int row0[3] = {}, n_out[3] = {};
    const Q81Block* xs[3] = {};
    float* y[3] = {};
    for (int i = 0; i < n; ++i) {
        validate_pointer(mats[i].w);
        validate_pointer(mats[i].y);
        if (mats[i].n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        if (((uintptr_t) mats[i].w & 15) != 0) throw std::invalid_argument("native MMVQ: int8 rows must be 16-byte aligned");
        const auto* codes = static_cast<const int8_t*>(mats[i].w);
        w[i] = {codes, nullptr, reinterpret_cast<const float*>(codes + std::size_t(mats[i].n_out) * n_in)};
        row0[i] = 0;
        n_out[i] = mats[i].n_out;
        xs[i] = static_cast<const Q81Block*>(x_q8_1);
        y[i] = mats[i].y;
    }
    launch_q8p_chain(w, row0, n_out, xs, y, n, n_in, ncols, static_cast<cudaStream_t>(stream), 0.0f, true);
    launch_check();
}

void native_i8row_mmvq_segments(const void* weights, int total_rows, const Q80Segments& seg, int n_in, int ncols,
                                void* stream) {
    if (seg.n < 1 || seg.n > 3) throw std::invalid_argument("native_i8row_mmvq_segments takes 1 to 3 segments");
    validate_planes_shape(n_in, ncols, 32);
    validate_pointer(weights);
    validate_stream(stream);
    const auto* codes = static_cast<const int8_t*>(weights);
    const Q8Planes w1{codes, nullptr, reinterpret_cast<const float*>(codes + std::size_t(total_rows) * n_in)};
    const Q8Planes w[3] = {w1, w1, w1};
    const Q81Block* xs[3];
    for (int i = 0; i < seg.n; ++i) {
        validate_pointer(seg.x[i]);
        validate_pointer(seg.y[i]);
        if (seg.n_out[i] <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        xs[i] = static_cast<const Q81Block*>(seg.x[i]);
    }
    launch_q8p_chain(w, seg.row0, seg.n_out, xs, seg.y, seg.n, n_in, ncols, static_cast<cudaStream_t>(stream), 0.0f);
    launch_check();
}

void native_q8_0_mmvq_stream(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, void* stream) {
    validate_shape(n_in, 1, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* w = static_cast<const Q80Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 32 < 2 * WARPS * WARP / 8)   // small_mmvq<Q80Block, 8>'s choice, so the same layout
        launch_pdl(native_small_q80_kernel<true, true>, dim3(unsigned((std::size_t(n_out) + WARPS - 1) / WARPS)), threads,
                   0, s, w, x, y, n_in, n_out);
    else
        launch_pdl(native_small_q80_kernel<false, true>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in, n_out);
    launch_check();
}

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<IQ4NLBlock, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == 2 || ggml_type == 6 || ggml_type == 7 || ggml_type == 8 || ggml_type == 11 ||
           ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 20 ||
           ggml_type == 23 || ggml_type == 42 || ggml_type == 16 || ggml_type == 17 || ggml_type == 18 ||
           ggml_type == 21 || ggml_type == 22 || ggml_type == 29 || ggml_type == 30 || ggml_type == 46 ||
           ggml_type == kNativeI8Row;
}

std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) {
    if (ggml_type == kNativeI8Row) {
        validate_planes_shape(n_in, 1, 32);
        if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        return std::size_t(n_in) * std::size_t(n_out) + 4 * std::size_t(n_out);
    }
    int block_elems, block_bytes;
    switch (ggml_type) {
    case 2: block_elems = 32; block_bytes = 18; break;
    case 6: block_elems = 32; block_bytes = 22; break;
    case 7: block_elems = 32; block_bytes = 24; break;
    case 8: block_elems = 32; block_bytes = 34; break;
    case 20: block_elems = 32; block_bytes = 18; break;
    case 11: block_elems = 256; block_bytes = 110; break;
    case 12: block_elems = 256; block_bytes = 144; break;
    case 13: block_elems = 256; block_bytes = 176; break;
    case 14: block_elems = 256; block_bytes = 210; break;
    case 23: block_elems = 256; block_bytes = 136; break;
    case 42: block_elems = 64; block_bytes = 18; break;
    case 30: block_elems = 32; block_bytes = 64; break;
    case 46: block_elems = 128; block_bytes = 132; break;
    case 16: case 17: case 18: case 21: case 22: case 29:
        block_elems = 256; block_bytes = (int) iq_row_bytes(ggml_type, 256); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
    validate_shape(n_in, 1, block_elems);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    const std::size_t row_bytes = std::size_t(n_in / block_elems) * block_bytes;
    if (row_bytes > std::numeric_limits<std::size_t>::max() / std::size_t(n_out)) {
        throw std::length_error("native MMVQ weight byte count overflows size_t");
    }
    return row_bytes * std::size_t(n_out);
}

void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream) {
    // the types whose kernels take at most MAX_NCOLS columns run a wider call in tiles of MAX_NCOLS columns: a column's
    // dots are its own, so its bits do not depend on its tile (the weights come from L2 after the first)
    if (ggml_type == kNativeI8Row) return native_i8row_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream);
    if (ggml_type == 46) return native_mxfp8_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream);
    if (ggml_type == 30) return native_bf16_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream);
    const bool tiled = ncols > MAX_NCOLS && ggml_type != 7 && ggml_type != 16 && ggml_type != 17 && ggml_type != 18 &&
                       ggml_type != 21 && ggml_type != 22 && ggml_type != 29;
    if (tiled) {
        if (g_multi_exact && n_out > 0 && n_in > 0 &&
            weights && (reinterpret_cast<std::uintptr_t>(weights) % 4 == 0) &&
            x_q8_1 && (reinterpret_cast<std::uintptr_t>(x_q8_1) % 4 == 0) &&
            y && (reinterpret_cast<std::uintptr_t>(y) % 4 == 0) &&
            stream &&
            native_mmvq_wide(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
            return;
        }
        const size_t xrow = native_q8_1_bytes(n_in, 1);
        int c0 = 0;
        if (ggml_type == 14 && g_multi_exact && n_in % 256 == 0 && n_out > 0) {   // Q6_K: the whole tiles in one launch
            const int tiles = ncols / MAX_NCOLS;
            const auto* w = static_cast<const Q6KBlock*>(weights);
            const auto* x = static_cast<const Q81Block*>(x_q8_1);
            const auto s = static_cast<cudaStream_t>(stream);
            constexpr int ROWS = 2;
            const dim3 grid(unsigned((n_out + ROWS - 1) / ROWS), unsigned(tiles)), threads(WARP, WARPS);
            launch_pdl(native_mmvq_tiles_kernel<Q6KTraits, ROWS>, grid, threads, 0, s, w, x, y, n_in, n_out);
            launch_check();
            c0 = tiles * MAX_NCOLS;
        }
        for (; c0 < ncols; c0 += MAX_NCOLS)
            native_mmvq(ggml_type, weights, (const uint8_t*) x_q8_1 + (size_t) c0 * xrow, y + (size_t) c0 * n_out, n_in,
                        n_out, std::min(MAX_NCOLS, ncols - c0), stream);
        return;
    }
    switch (ggml_type) {
    case 2: native_q4_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 6: native_q5_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 7: iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 8: native_q8_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 20: native_iq4_nl_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 11: native_q3_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 12: native_q4_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 13: native_q5_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 14: native_q6_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 23: native_iq4_xs_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 42: native_q2_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 16: case 17: case 18: case 21: case 22: case 29:
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
}



}  // namespace xolotl::kernels
