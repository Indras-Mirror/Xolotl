// DeepSeek-V4.1 grouped low-rank attention output: wo_a block-diagonal over 8 groups, then wo_b (build_attention41
// in the llama.cpp DeepSeek-V4.1 support).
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
#include "xolotl/models/deepseek41/attn.hpp"
#include "attn_out_grouped.hpp"
#include "cache_rows.cuh"

#include <algorithm>
#include <stdexcept>

namespace xolotl::models::deepseek41 {

constexpr int kAttnOutWidth = kAttnGroups * kAttnOutRank;   // 8192

namespace {

// four warps a block, a warp per 32 values
__global__ void k_round_fp8(float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 128 + threadIdx.x;
    if (i >= n) return;   // whole warps: n is a multiple of 32
    const float v = x[i];
    const float s = rows::pow2_ceil(fmaxf(rows::group_amax(v, 32), 1e-4f) * (1.0f / 448.0f));
    x[i] = rows::e4m3_value(rows::e4m3_code(fminf(fmaxf(v / s, -448.0f), 448.0f))) * s;
}

}  // namespace

void round_attn_fp8(float* x, int64_t n, void* stream) {
    if (n <= 0 || n % 32) throw std::invalid_argument("round_attn_fp8: n");
    k_round_fp8<<<(unsigned) ((n + 127) / 128), 128, 0, (cudaStream_t) stream>>>(x, n);
}

size_t attn_out_scratch_bytes(int n_tokens) {
    return std::max(kernels::native_q8_1_bytes(kAttnHeads * kAttnHeadDim, n_tokens),
                    kernels::native_q8_1_bytes(kAttnOutWidth, n_tokens));
}

size_t attn_out_scratch_floats(int n_tokens) { return (size_t) n_tokens * kAttnOutWidth; }

void attn_out(float* attn, const AttnOutWeights& w, int n_tokens, void* xq_scratch, float* oa_scratch,
              float* out, void* stream) {
    if (n_tokens < 1 || n_tokens > kAttnMaxRows) throw std::invalid_argument("attn_out: n_tokens");
    if (w.round_fp8) round_attn_fp8(attn, (int64_t) n_tokens * kAttnHeads * kAttnHeadDim, stream);
    // the T x 64 x 512 result is T * 8 contiguous columns of 4096
    kernels::native_quantize_q8_1(attn, xq_scratch, kAttnHeads * kAttnHeadDim, n_tokens, stream);
    // the grouped kernel takes up to kAttnMaxTokens tokens for GGUF types, or any token count for MXFP8
    bool grouped = true;
    const int step = w.wo_a_type == 46 ? n_tokens : kAttnMaxTokens;
    const size_t tile_q8 = kernels::native_q8_1_bytes(kAttnHeads * kAttnHeadDim, 1);
    for (int t0 = 0; grouped && t0 < n_tokens; t0 += step)
        grouped = wo_a_grouped(w.wo_a_type, w.wo_a, (const char*) xq_scratch + (size_t) t0 * tile_q8,
                               oa_scratch + (size_t) t0 * kAttnOutWidth, std::min(step, n_tokens - t0), stream);
    if (!grouped) {
        const size_t col_q8 = kernels::native_q8_1_bytes(kAttnGroupIn, 1);
        const size_t group_w = kernels::native_mmvq_weight_bytes(w.wo_a_type, kAttnGroupIn, kAttnOutRank);
        for (int t = 0; t < n_tokens; ++t) {
            for (int g = 0; g < kAttnGroups; ++g) {
                kernels::native_mmvq(w.wo_a_type, (const char*) w.wo_a + (size_t) g * group_w,
                                     (const char*) xq_scratch + (size_t) (t * kAttnGroups + g) * col_q8,
                                     oa_scratch + (size_t) t * kAttnOutWidth + (size_t) g * kAttnOutRank, kAttnGroupIn,
                                     kAttnOutRank, 1, stream);
            }
        }
    }
    kernels::lora_add(oa_scratch, attn, n_tokens, kAttnGroups, kAttnGroupIn, kAttnOutRank, w.lora_a, stream);
    kernels::native_quantize_q8_1(oa_scratch, xq_scratch, kAttnOutWidth, n_tokens, stream);
    kernels::native_mmvq(w.wo_b_type, w.wo_b, xq_scratch, out, kAttnOutWidth, kAttnEmbd, n_tokens, stream);
    kernels::lora_add(out, oa_scratch, n_tokens, 1, kAttnOutWidth, kAttnEmbd, w.lora_b, stream);
}

}  // namespace xolotl::models::deepseek41
