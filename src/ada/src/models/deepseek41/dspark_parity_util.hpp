// src/models/deepseek41/dspark_parity_util.hpp - what the DSpark parity program's files share: the failure count, the drafter's geometry, and the two check functions.
#pragma once

#include "xolotl/core/device_copy.hpp"
#include "models/deepseek41/kernels/test_util.hpp"

#include <cstdint>
#include <random>
#include <vector>

namespace dspark_parity_detail {

extern int failures;

constexpr int kT = 5, kK = 3, kE = 16, kIn = 5120, kFF = 2304, kOut = 5120;

void dspark_parity_sampling(std::mt19937& rng, std::normal_distribution<float>& nd, cudaEvent_t e0, cudaEvent_t e1, cudaStream_t qs, int kV);
void dspark_parity_batch(std::mt19937& rng, std::normal_distribution<float>& nd, cudaEvent_t e0, cudaEvent_t e1, const dstest::Dev<uint8_t>& dg, const dstest::Dev<uint8_t>& du, const dstest::Dev<uint8_t>& dd, cudaStream_t qs, int kV, const dstest::Dev<uint16_t>& dw2, const dstest::Dev<float>& dcw);

}  // namespace dspark_parity_detail
using namespace dspark_parity_detail;
