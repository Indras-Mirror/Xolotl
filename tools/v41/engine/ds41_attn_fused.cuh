#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

struct ggml_context;
struct ggml_tensor;

namespace ds41_attn {
constexpr int width = 512;
constexpr int heads = 64;
constexpr int window = 128;
constexpr int selected = 512;
constexpr int candidates = window + selected;
constexpr int padded = 768;
constexpr int packed_bytes = 288;
constexpr float scale = 0.04419417382415922f;

struct Inputs {
    const float * q;
    const float * raw;
    const uint8_t * packed;
    const int32_t * window_ids;
    const int32_t * compressed_ids;
    const half * mask;
    const float * sinks;
    int selected_rows = selected;
    int mask_stride = padded;
};

constexpr int max_fused_splits = 10;
int fused_splits(int rows);
cudaError_t configure_fused(bool legacy);
void fused(Inputs inputs, float * out, float * lse, float * scratch, int rows, bool legacy, cudaStream_t stream);
ggml_tensor * fused_graph(ggml_context * ctx, ggml_tensor * q, ggml_tensor * raw, ggml_tensor * packed,
                         ggml_tensor * wi, ggml_tensor * ci, ggml_tensor * mask, ggml_tensor * sinks);
}
