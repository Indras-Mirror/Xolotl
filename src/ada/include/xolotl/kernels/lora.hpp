// include/xolotl/kernels/lora.hpp - a LoRA adapter beside a dense product: y += gain B (A x), the weights stay the release's.
#pragma once

#include <cstdint>

namespace xolotl::kernels {

constexpr int kLoraMaxRank = 32;

/// One product's adapter on the card. `a` [n_in][rank] and `b` [groups * n_out][rank] are BF16; `rank` is 8, 16 or 32 (a smaller one is
/// padded with zeros). `gain` is one float on the card (strength * alpha / rank), read when the kernel runs, so a captured graph follows it.
struct Lora {
    const uint16_t* a = nullptr;
    const uint16_t* b = nullptr;
    int rank = 0;
    const float* gain = nullptr;
    explicit operator bool() const { return a != nullptr; }
};

/// y[t][g] += *gain * B[g] (A x[t][g]) for `rows` rows t of `groups` groups g (x [rows][groups][n_in], y [rows][groups][n_out]): with groups > 1
/// the product is block-diagonal, A shared by the groups. Nothing is launched without an adapter; a gain of 0 writes nothing.
void lora_add(float* y, const float* x, int rows, int groups, int n_in, int n_out, const Lora& l, void* stream);

}  // namespace xolotl::kernels
