// src/models/museglimmer/split_blas.hpp - a split's later cards run the prompt path's cuBLAS products with the main card's
// algorithm: cuBLAS picks an algorithm by the card it runs on (its SM count), so a 2048-row product may agree across cards
// and a 163-row one not. The main card's heuristic picks each product shape's algorithm once; a later card runs that
// algorithm (cuBLASLt), so its rows are the bits the main card computes and the split is bitwise against one card.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace xolotl::models::museglimmer {

class MainCardBlas {
public:
    ~MainCardBlas();
    /// On the current (later) card; `main` is the main card's device.
    bool init(int main, std::string& err);
    /// Y[T][N] (fp32, row stride ldy) = alpha * X[T][K] (bf16) . W[N][K]^T (bf16), as the prompt path's cublasGemmEx
    /// (CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, alpha, W, K, X, K, beta, Y, ldy) with alpha and beta device scalars, in the
    /// main card's algorithm. False when no algorithm of the main card's runs here (the caller refuses the chunk).
    bool gemm(int64_t N, int64_t T, int64_t K, const float* alpha, const void* W, const void* X, const float* beta, float* Y,
              int64_t ldy, void* ws, size_t ws_bytes, cudaStream_t st);

private:
    int main_ = 0, dev_ = 0;
    void* lt_ = nullptr;   // cublasLtHandle_t on this card
};

}  // namespace xolotl::models::museglimmer
