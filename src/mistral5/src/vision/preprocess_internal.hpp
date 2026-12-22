// src/vision/preprocess_internal.hpp - internal bicubic resampling taps and ISA kernels.
#pragma once

#include "basalt/platform/compiler.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::vision::detail {

inline constexpr int kBicubicBits = 22;

// Taps of a separable bicubic resample (a = -0.5) from `in` to `out` samples, 22-bit fixed point.
struct Taps {
    int ksize = 0;
    int max_count = 0;
    std::vector<int> start, count;
    std::vector<int32_t> w;
};

Taps make_taps(int in, int out);

void resample_x_scalar(const uint8_t* src, uint8_t* dst, int iw, int ih, int ow, const Taps& t);
void resample_y_scalar(const uint8_t* src, uint8_t* dst, int iw, int oh, const Taps& t);
void resample_y_row_ring_scalar(const uint8_t* ring, int ring_cap, int start_slot, int cnt,
                                const int32_t* k, uint8_t* dst_row, size_t row_bytes);

#if defined(BASALT_ARCH_X86)
void resample_x_avx2(const uint8_t* src, uint8_t* dst, int iw, int ih, int ow, const Taps& t);
void resample_y_avx2(const uint8_t* src, uint8_t* dst, int iw, int oh, const Taps& t);
void resample_y_row_ring_avx2(const uint8_t* ring, int ring_cap, int start_slot, int cnt,
                              const int32_t* k, uint8_t* dst_row, size_t row_bytes);
#endif

}  // namespace basalt::vision::detail
