// Arithmetic adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// the qwen4exp graph and ggml-cuda/{reduce_rows.cuh,sumrows.cu,unary.cu}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "xolotl/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "xolotl/models/qwen4exp/kernels/native_gr_norm.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include "xolotl/models/qwen4exp/kernels/ngram.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "xolotl/models/qwen4exp/shape.hpp"

namespace xolotl::kernels {
// the code once for each hidden size a shape with per-layer embeddings has: Flash-Next's copy is the code it always had
#define PLE_NS ple_2560
#define PLE_N 2560
#include "native_ple_postops_body.inc"
#undef PLE_NS
#undef PLE_N
#define PLE_NS ple_2048
#define PLE_N 2048
#include "native_ple_postops_body.inc"
#undef PLE_NS
#undef PLE_N

// the entry points, to the copy of the active shape's hidden size (Qwen4-MoE's and Qwen4-35B-A3B's are 2048)
constexpr bool ple_widths_built() {
    for (const models::qwen4exp::Shape& s : models::qwen4exp::kShapes)
        if (s.embd != 2560 && s.embd != 2048) return false;
    return true;
}
static_assert(ple_widths_built(), "each shape's hidden size has a copy below");
static bool ple_wide() { return models::qwen4exp::active_shape().embd == 2560; }
void native_ple_postops(const float* projected_key, const float* hidden, const float* value, const float* history,
                        const PleWeights& w, const NativePlePostopsBuffers& b, void* stream) {
    if (ple_wide()) ple_2560::native_ple_postops(projected_key, hidden, value, history, w, b, stream);
    else ple_2048::native_ple_postops(projected_key, hidden, value, history, w, b, stream);
}
void native_ple_window(const PleWindowArgs& a, const PleWeights& w, void* stream) {
    if (ple_wide()) ple_2560::native_ple_window(a, w, stream);
    else ple_2048::native_ple_window(a, w, stream);
}
void native_ple_postops_batch(const float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gate, int T, void* stream) {
    if (ple_wide()) ple_2560::native_ple_postops_batch(key, hidden, value, history, w, query_norm, gate, T, stream);
    else ple_2048::native_ple_postops_batch(key, hidden, value, history, w, query_norm, gate, T, stream);
}
} // namespace xolotl::kernels
