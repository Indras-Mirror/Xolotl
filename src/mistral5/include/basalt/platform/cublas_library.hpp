// include/basalt/platform/cublas_library.hpp - cuBLAS and cuBLASLt, loaded on first use (cmake/cublas.cmake).
//
// Basalt never links cuBLAS. `cublas_library` defines each cuBLAS and cuBLASLt function Basalt calls and forwards it
// through a table filled from the shared libraries of the toolkit's major version the first time any of them is called:
// libcublasLt.so.N and libcublas.so.N through the system loader's search on Linux, cublasLt64_N.dll and cublas64_N.dll
// beside the executable or on PATH on Windows. A call made when they do not load writes `cublas_missing_line()` as an
// error and ends the process with exit code 1.
#pragma once

#include <string>

namespace basalt::platform {

/// What loading cuBLAS found. Loaded once per process, by the first call here or to a cuBLAS function.
struct CublasLibrary {
    bool loaded = false;
    std::string file;             ///< the library's file name here ("libcublas.so.13", "cublas64_13.dll")
    std::string path;             ///< the file it was loaded from (when loaded and the platform says)
    int major = 0, minor = 0, patch = 0;   ///< its version (when loaded)
    std::string problem;          ///< why it did not load (when not loaded)
};

const CublasLibrary& cublas_library();

/// One line for a cuBLAS that did not load: what is missing, why, and how to install it.
std::string cublas_missing_line(const CublasLibrary& lib);

}  // namespace basalt::platform
