// src/models/museglimmer/exl3_mat.hpp - a Glimmer pack's EXL3 projections (ExLlamaV3's trellis format) on the main engine's
// kernels (strata/kernels/exl3.hpp): the decode window's grouped products and the prompt path's int8 / fp16 ones.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xolotl::models::museglimmer {

struct Geometry;
struct Mat;
struct NativeOut;
struct TensorRef;

/// The record at `t` is a mul1 one of [rows][K] this engine runs (its 16-byte header is read). False with `err` set.
bool exl3_record_ok(int fd, const TensorRef& t, int64_t rows, int64_t K, std::string& err);
/// Puts every matrix's tiles in the order the products read them, in place: the same matrix, faster products.
bool exl3_pair_tiles(const std::vector<Mat*>& mats, std::string& err);

/// The floats a decode window's EXL3 products need beside the widened activation (kRows rows a launch).
size_t exl3_window_floats(const Geometry& g);
/// y = m x for the EXL3 matrices of `out` (others are left out), x fp32 [rows][K]; matrices of one bitrate run as one launch.
/// Safe inside a captured graph.
void exl3_window_products(const NativeOut* out, int n, const float* x, int rows, float* scratch, cudaStream_t st);

/// The prompt path's buffers for the largest matrix and a chunk of rows (PromptPath::layout) and its cuBLAS handle.
struct Exl3Prompt {
    uint8_t* w = nullptr;       ///< the decoded matrix
    uint16_t* xr = nullptr;     ///< the rotated rows, fp16
    int8_t* x8 = nullptr;       ///< and int8
    int32_t* z = nullptr;       ///< the raw products
    float* scale = nullptr;     ///< a scale per row
    void* blas = nullptr;
};
/// y[r * ld ..] = m x[r] for a chunk of rows: int8 products for the wide MLP matrices, fp16 ones for the attention's, as
/// xolotl-glimmer reads its prompts.
void exl3_prompt_product(const Mat& m, const float* x, float* y, int64_t ld, int rows, const Exl3Prompt& p, cudaStream_t st);

}  // namespace xolotl::models::museglimmer
