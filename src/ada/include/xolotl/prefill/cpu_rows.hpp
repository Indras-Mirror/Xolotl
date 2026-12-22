// include/xolotl/prefill/cpu_rows.hpp - input rows for the CPU share of a prompt's experts.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace xolotl::prefill {

/// The same token can feed several jobs. Give it one slot, in token order so adjacent inputs copy together.
struct CpuInputRows {
    std::vector<int32_t> slot, tokens;

    void group(size_t n, const int32_t* src, size_t rows) {
        slot.assign(n, -1);
        for (size_t i = 0; i < rows; ++i) slot[(size_t) src[i]] = 0;
        tokens.clear();
        for (size_t t = 0; t < n; ++t) {
            if (slot[t] < 0) continue;
            slot[t] = (int32_t) tokens.size();
            tokens.push_back((int32_t) t);
        }
    }
};

/// Stage the selected device rows in the supplied order. The caller waits on the stream before reading the pinned rows.
inline cudaError_t copy_cpu_inputs(float* host, const float* x, size_t width, const std::vector<int32_t>& tokens,
                                   cudaStream_t stream) {
    const size_t count = tokens.size();
    if (!count) return cudaSuccess;
    std::vector<void*> dst(count);
    std::vector<const void*> src(count);
    std::vector<size_t> bytes(count);
    size_t runs = 0;
    for (size_t i = 0; i < count;) {
        const size_t first = i++;
        while (i < count && tokens[i] == tokens[i - 1] + 1) ++i;
        dst[runs] = host + first * width;
        src[runs] = x + (size_t) tokens[first] * width;
        bytes[runs++] = (i - first) * width * sizeof(float);
    }
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t first = 0;
    return cudaMemcpyBatchAsync(dst.data(), src.data(), bytes.data(), runs, &attr, &first, 1, stream);
}

}  // namespace xolotl::prefill
