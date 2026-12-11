// tools/exl3/exl3_ref_py.cpp - C ABI over the host-only EXL3 reference decoder, for ctypes.
//
// Build (no CUDA, no ggml):
//   g++ -O3 -std=c++17 -shared -fPIC -I include tools/exl3/exl3_ref_py.cpp src/core/exl3_ref.cpp \
//       -o /media/mal/NVME1TB/build-exl3/libexl3_ref.so
//
// Every entry point returns 0; no exception is allowed to cross the ABI boundary.

#include "strata/core/exl3_ref.hpp"

namespace {

int codebook_from_int(int cb) {
    if (cb < 0 || cb > 2) return -1;
    return cb;
}

}  // namespace

extern "C" {

int exl3_decode_tile(const uint16_t* packed, double K, int cb, uint16_t* out_f16) {
    if (!packed || !out_f16 || codebook_from_int(cb) < 0) return 1;
    strata::core::exl3::decode_tile(packed, K, static_cast<strata::core::exl3::Codebook>(cb), out_f16);
    return 0;
}

int exl3_decode_matrix(const uint16_t* trellis, int k, int n, double K, int cb, uint16_t* out_f16) {
    if (!trellis || !out_f16 || k <= 0 || n <= 0 || k % 16 || n % 16 || codebook_from_int(cb) < 0) return 1;
    strata::core::exl3::decode_matrix(trellis, k, n, K, static_cast<strata::core::exl3::Codebook>(cb), out_f16);
    return 0;
}

int exl3_reconstruct_full(const uint16_t* trellis, const uint16_t* suh, const uint16_t* svh,
                          int k, int n, double K, int cb, uint16_t* out_f16) {
    if (!trellis || !suh || !svh || !out_f16 || k <= 0 || n <= 0 || k % 128 || n % 128 ||
        codebook_from_int(cb) < 0)
        return 1;
    strata::core::exl3::reconstruct_full(trellis, suh, svh, k, n, K,
                                        static_cast<strata::core::exl3::Codebook>(cb), out_f16);
    return 0;
}

int exl3_linear_forward(const uint16_t* trellis, const uint16_t* suh, const uint16_t* svh,
                        int k, int n, double K, int cb, const uint16_t* x, int rows, uint16_t* y_f16) {
    if (!trellis || !suh || !svh || !x || !y_f16 || k <= 0 || n <= 0 || rows <= 0 || k % 128 || n % 128 ||
        codebook_from_int(cb) < 0)
        return 1;
    strata::core::exl3::linear_forward(trellis, suh, svh, k, n, K,
                                       static_cast<strata::core::exl3::Codebook>(cb), x, rows, y_f16);
    return 0;
}

}  // extern "C"
