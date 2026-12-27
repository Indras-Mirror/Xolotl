// src/models/museglimmer/split_blas.cpp - see split_blas.hpp.
#include "models/museglimmer/split_blas.hpp"

#include "xolotl/core/on_device.hpp"

#include <cublasLt.h>

#include <map>
#include <mutex>
#include <tuple>

namespace xolotl::models::museglimmer {
namespace {

// One product shape: its descriptions, the main card's algorithm and, per card, whether that algorithm runs there.
struct Shape {
    bool ok = false;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    size_t ws = 0;
    std::map<int, bool> runs;   // device -> the algorithm checked there
};

std::mutex g_mu;
std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, size_t>, Shape> g_shapes;   // (N, T, K, ldy, workspace)
cublasLtHandle_t g_main_lt = nullptr;   // on the main card: its heuristic

Shape& shape_of(int main, int64_t N, int64_t T, int64_t K, int64_t ldy, size_t ws) {
    Shape& s = g_shapes[{N, T, K, ldy, ws}];
    if (s.op) return s;
    const core::OnDevice on(main);   // the heuristic of the card whose bits the product takes
    if (!g_main_lt && cublasLtCreate(&g_main_lt) != CUBLAS_STATUS_SUCCESS) g_main_lt = nullptr;
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    const cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
    bool ok = g_main_lt && cublasLtMatmulDescCreate(&s.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(s.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(s.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(s.op, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof pm) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&s.a, CUDA_R_16BF, (uint64_t) K, (uint64_t) N, K) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&s.b, CUDA_R_16BF, (uint64_t) K, (uint64_t) T, K) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&s.c, CUDA_R_32F, (uint64_t) N, (uint64_t) T, ldy) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulPreference_t pref = nullptr;
    ok = ok && cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t r{};
    int got = 0;
    ok = ok && cublasLtMatmulAlgoGetHeuristic(g_main_lt, s.op, s.a, s.b, s.c, s.c, pref, 1, &r, &got) == CUBLAS_STATUS_SUCCESS &&
         got > 0 && r.state == CUBLAS_STATUS_SUCCESS;
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (ok) {
        s.algo = r.algo;
        s.ws = r.workspaceSize;
    }
    s.ok = ok;
    cudaGetLastError();
    return s;
}

}  // namespace

MainCardBlas::~MainCardBlas() {
    if (lt_) cublasLtDestroy((cublasLtHandle_t) lt_);
}

bool MainCardBlas::init(int main, std::string& err) {
    main_ = main;
    cudaGetDevice(&dev_);
    cublasLtHandle_t h = nullptr;
    if (cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLASLt for the prompt path";
        return false;
    }
    lt_ = h;
    return true;
}

bool MainCardBlas::gemm(int64_t N, int64_t T, int64_t K, const float* alpha, const void* W, const void* X, const float* beta, float* Y,
                        int64_t ldy, void* ws, size_t ws_bytes, cudaStream_t st) {
    Shape* s = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        s = &shape_of(main_, N, T, K, ldy, ws_bytes);
        if (!s->ok) return false;
        auto it = s->runs.find(dev_);
        if (it == s->runs.end()) {
            cublasLtMatmulHeuristicResult_t chk{};
            const bool runs = cublasLtMatmulAlgoCheck((cublasLtHandle_t) lt_, s->op, s->a, s->b, s->c, s->c, &s->algo, &chk) ==
                                  CUBLAS_STATUS_SUCCESS &&
                              chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes;
            cudaGetLastError();
            it = s->runs.emplace(dev_, runs).first;
        }
        if (!it->second) return false;
    }
    return cublasLtMatmul((cublasLtHandle_t) lt_, s->op, alpha, W, s->a, X, s->b, beta, Y, s->c, Y, s->c, &s->algo, ws, ws_bytes, st) ==
           CUBLAS_STATUS_SUCCESS;
}

}  // namespace xolotl::models::museglimmer
