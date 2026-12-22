// src/platform/cublas_library.cpp - see include/xolotl/platform/cublas_library.hpp.
//
// Each function below is defined with the declaration cublas_api.h or cublasLt.h gives it (the compiler rejects a
// definition whose parameters differ from that C declaration; the C++ overloads the headers add beside some of them
// are left alone), and forwards to the same function in the loaded library.
// The list is the functions Xolotl calls: a call to another one fails to link, and it is added here.
#include "xolotl/platform/cublas_library.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>

#include <initializer_list>
#include <string>

#include "xolotl/log.hpp"
#include "xolotl/platform/dynlib.hpp"
#include "xolotl/platform/process.hpp"

// X(library, function, parameters, arguments); library 0 is cuBLAS, 1 is cuBLASLt.
#define XOLOTL_CUBLAS_FUNCTIONS(X)                                                                                        \
    X(0, cublasCreate_v2, (cublasHandle_t * handle), (handle))                                                            \
    X(0, cublasDestroy_v2, (cublasHandle_t handle), (handle))                                                             \
    X(0, cublasGetProperty, (libraryPropertyType type, int* value), (type, value))                                       \
    X(0, cublasSetStream_v2, (cublasHandle_t handle, cudaStream_t streamId), (handle, streamId))                          \
    X(0, cublasSetWorkspace_v2, (cublasHandle_t handle, void* workspace, size_t workspaceSizeInBytes),                    \
      (handle, workspace, workspaceSizeInBytes))                                                                          \
    X(0, cublasSetMathMode, (cublasHandle_t handle, cublasMath_t mode), (handle, mode))                                   \
    X(0, cublasSetPointerMode_v2, (cublasHandle_t handle, cublasPointerMode_t mode), (handle, mode))                      \
    X(0, cublasSgemm_v2,                                                                                                  \
      (cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k,                    \
       const float* alpha, const float* A, int lda, const float* B, int ldb, const float* beta, float* C, int ldc),       \
      (handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc))                                             \
    X(0, cublasGemmEx,                                                                                                    \
      (cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void* alpha, \
       const void* A, cudaDataType Atype, int lda, const void* B, cudaDataType Btype, int ldb, const void* beta, void* C, \
       cudaDataType Ctype, int ldc, cublasComputeType_t computeType, cublasGemmAlgo_t algo),                              \
      (handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo))     \
    X(0, cublasGemmStridedBatchedEx,                                                                                      \
      (cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void* alpha, \
       const void* A, cudaDataType Atype, int lda, long long int strideA, const void* B, cudaDataType Btype, int ldb,     \
       long long int strideB, const void* beta, void* C, cudaDataType Ctype, int ldc, long long int strideC,              \
       int batchCount, cublasComputeType_t computeType, cublasGemmAlgo_t algo),                                           \
      (handle, transa, transb, m, n, k, alpha, A, Atype, lda, strideA, B, Btype, ldb, strideB, beta, C, Ctype, ldc,       \
       strideC, batchCount, computeType, algo))                                                                           \
    X(1, cublasLtCreate, (cublasLtHandle_t * lightHandle), (lightHandle))                                                 \
    X(1, cublasLtDestroy, (cublasLtHandle_t lightHandle), (lightHandle))                                                  \
    X(1, cublasLtMatmul,                                                                                                  \
      (cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t computeDesc, const void* alpha, const void* A,                  \
       cublasLtMatrixLayout_t Adesc, const void* B, cublasLtMatrixLayout_t Bdesc, const void* beta, const void* C,        \
       cublasLtMatrixLayout_t Cdesc, void* D, cublasLtMatrixLayout_t Ddesc, const cublasLtMatmulAlgo_t* algo,             \
       void* workspace, size_t workspaceSizeInBytes, cudaStream_t stream),                                                \
      (lightHandle, computeDesc, alpha, A, Adesc, B, Bdesc, beta, C, Cdesc, D, Ddesc, algo, workspace,                    \
       workspaceSizeInBytes, stream))                                                                                     \
    X(1, cublasLtMatmulAlgoCheck,                                                                                         \
      (cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t operationDesc, cublasLtMatrixLayout_t Adesc,                    \
       cublasLtMatrixLayout_t Bdesc, cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc,                          \
       const cublasLtMatmulAlgo_t* algo, cublasLtMatmulHeuristicResult_t* result),                                        \
      (lightHandle, operationDesc, Adesc, Bdesc, Cdesc, Ddesc, algo, result))                                             \
    X(1, cublasLtMatmulAlgoConfigGetAttribute,                                                                            \
      (const cublasLtMatmulAlgo_t* algo, cublasLtMatmulAlgoConfigAttributes_t attr, void* buf, size_t sizeInBytes,        \
       size_t* sizeWritten),                                                                                              \
      (algo, attr, buf, sizeInBytes, sizeWritten))                                                                        \
    X(1, cublasLtMatmulAlgoGetHeuristic,                                                                                  \
      (cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t operationDesc, cublasLtMatrixLayout_t Adesc,                    \
       cublasLtMatrixLayout_t Bdesc, cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc,                          \
       cublasLtMatmulPreference_t preference, int requestedAlgoCount,                                                     \
       cublasLtMatmulHeuristicResult_t heuristicResultsArray[], int* returnAlgoCount),                                    \
      (lightHandle, operationDesc, Adesc, Bdesc, Cdesc, Ddesc, preference, requestedAlgoCount, heuristicResultsArray,     \
       returnAlgoCount))                                                                                                  \
    X(1, cublasLtMatmulDescCreate,                                                                                        \
      (cublasLtMatmulDesc_t * matmulDesc, cublasComputeType_t computeType, cudaDataType_t scaleType),                     \
      (matmulDesc, computeType, scaleType))                                                                               \
    X(1, cublasLtMatmulDescSetAttribute,                                                                                  \
      (cublasLtMatmulDesc_t matmulDesc, cublasLtMatmulDescAttributes_t attr, const void* buf, size_t sizeInBytes),        \
      (matmulDesc, attr, buf, sizeInBytes))                                                                               \
    X(1, cublasLtMatmulPreferenceCreate, (cublasLtMatmulPreference_t * pref), (pref))                                     \
    X(1, cublasLtMatmulPreferenceDestroy, (cublasLtMatmulPreference_t pref), (pref))                                      \
    X(1, cublasLtMatmulPreferenceSetAttribute,                                                                            \
      (cublasLtMatmulPreference_t pref, cublasLtMatmulPreferenceAttributes_t attr, const void* buf, size_t sizeInBytes),  \
      (pref, attr, buf, sizeInBytes))                                                                                     \
    X(1, cublasLtMatrixLayoutCreate,                                                                                      \
      (cublasLtMatrixLayout_t * matLayout, cudaDataType type, uint64_t rows, uint64_t cols, int64_t ld),                  \
      (matLayout, type, rows, cols, ld))                                                                                  \
    X(1, cublasLtMatrixLayoutDestroy, (cublasLtMatrixLayout_t matLayout), (matLayout))

namespace xolotl::platform {

namespace {

struct Table {
#define XOLOTL_CUBLAS_ENTRY(lib, name, params, args) cublasStatus_t(CUBLASWINAPI* name) params = nullptr;
    XOLOTL_CUBLAS_FUNCTIONS(XOLOTL_CUBLAS_ENTRY)
#undef XOLOTL_CUBLAS_ENTRY
};

struct Loaded {
    CublasLibrary info;
    Table table;
    DynLib libs[2];   // cuBLAS, cuBLASLt: kept loaded for the life of the process
};

#if defined(_WIN32)
std::string file_name(const char* name) { return std::string(name) + "64_" + std::to_string(CUBLAS_VER_MAJOR) + ".dll"; }
#else
std::string file_name(const char* name) { return "lib" + std::string(name) + ".so." + std::to_string(CUBLAS_VER_MAJOR); }
#endif

Loaded load() {
    Loaded s;
    const std::string files[2] = { file_name("cublas"), file_name("cublasLt") };
    s.info.file = files[0];
    // cuBLASLt first: cuBLAS needs it, and on Windows a DLL's own dependencies resolve beside it only once loaded
    for (int i : { 1, 0 }) {
        s.libs[i] = DynLib::open_app(files[i]);
        if (!s.libs[i]) {
            s.info.problem = DynLib::open_error();
            return s;
        }
    }
#define XOLOTL_CUBLAS_RESOLVE(lib, name, params, args)                                                                    \
    s.table.name = s.libs[lib].sym<decltype(s.table.name)>(#name);                                                             \
    if (s.table.name == nullptr) {                                                                                        \
        s.info.problem = files[lib] + " has no " #name ", which this Xolotl calls";                                     \
        return s;                                                                                                         \
    }
    XOLOTL_CUBLAS_FUNCTIONS(XOLOTL_CUBLAS_RESOLVE)
#undef XOLOTL_CUBLAS_RESOLVE
    s.info.path = s.libs[0].path();
    s.table.cublasGetProperty(MAJOR_VERSION, &s.info.major);
    s.table.cublasGetProperty(MINOR_VERSION, &s.info.minor);
    s.table.cublasGetProperty(PATCH_LEVEL, &s.info.patch);
    s.info.loaded = true;
    return s;
}

const Loaded& state() {
    static const Loaded s = load();
    return s;
}

// The table, for a forwarded call; a process without cuBLAS says so and ends here.
const Table& table() {
    const Loaded& s = state();
    if (!s.info.loaded) {
        xolotl::log::error("xolotl", "%s", cublas_missing_line(s.info).c_str());
        hard_exit(1);
    }
    return s.table;
}

}  // namespace

const CublasLibrary& cublas_library() { return state().info; }

std::string cublas_missing_line(const CublasLibrary& lib) {
    const std::string major = std::to_string(CUBLAS_VER_MAJOR);
#if defined(_WIN32)
#if defined(_M_ARM64) || defined(__aarch64__)
    constexpr const char* arch = "arm64";
    constexpr const char* redist_arch = "windows-arm64";
#else
    constexpr const char* arch = "x64";
    constexpr const char* redist_arch = "windows-x86_64";
#endif
    const std::string sub = std::string("bin\\") + arch + "\\";
    const std::string dlls = sub + file_name("cublas") + " and " + sub + file_name("cublasLt");
    return "cuBLAS " + major + " did not load (" + lib.problem + "): download a CUDA " + major +
           " libcublas zip from https://developer.download.nvidia.com/compute/cuda/redist/libcublas/" +
           redist_arch + "/ and copy " + dlls +
           " beside xolotl.exe (or put that folder on PATH), or install the CUDA " + major +
           " toolkit from https://developer.nvidia.com/cuda-downloads";
#else
    const std::string where = "put its library folder on the loader path (ldconfig, or LD_LIBRARY_PATH)";
    return "cuBLAS " + major + " did not load (" + lib.problem + "): install the CUDA " + major +
           " toolkit or its cuBLAS package from https://developer.nvidia.com/cuda-downloads and " + where;
#endif
}

}  // namespace xolotl::platform

// The forwarders: the C functions the cuBLAS headers declare.
#define XOLOTL_CUBLAS_FORWARD(lib, name, params, args)                                                                    \
    extern "C" cublasStatus_t CUBLASWINAPI name params { return xolotl::platform::table().name args; }
XOLOTL_CUBLAS_FUNCTIONS(XOLOTL_CUBLAS_FORWARD)
#undef XOLOTL_CUBLAS_FORWARD
