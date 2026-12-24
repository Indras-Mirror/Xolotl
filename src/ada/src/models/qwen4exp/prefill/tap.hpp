#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace xolotl::prefill::detail {

/// The block drafter's tap of the model's last layer: the index in `df_layers` of the layer whose output is the mix
/// entering the final norm, or -1. The test is against the model's layer count, never a prompt split's stage end: a
/// stage that stops at layer 20 is not the end of the model, and the final norm's hc matrices (output_hc_*) are not
/// its business.
inline int last_layer_tap_slot(int64_t l, int64_t n_layers, const std::vector<int>& df_layers) {
    if (l + 1 != n_layers) return -1;
    for (size_t k = 0; k < df_layers.size(); ++k)
        if (df_layers[k] + 1 == n_layers) return (int) k;
    return -1;
}

/// The BF16 output_hc tap reads the chunk's bf16 scratch (xn16, lo16, gated), which exist only when the pack's hc
/// matrices are BF16 (g.hc_bf16). A pack whose layers' hc is int8 or FP8 but whose output_hc stays BF16 has none.
inline bool output_hc_bf16_scratch(const void* xn16, const void* lo16, const void* gated) {
    return xn16 != nullptr && lo16 != nullptr && gated != nullptr;
}

}  // namespace xolotl::prefill::detail
