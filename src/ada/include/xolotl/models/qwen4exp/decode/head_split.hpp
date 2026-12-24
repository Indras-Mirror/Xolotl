// include/xolotl/models/qwen4exp/decode/head_split.hpp - the vocabulary head split row pricing.
#pragma once

#include <algorithm>

namespace xolotl::models::qwen4exp {

/// CUDA0 rows of the head split by vocabulary (0: no split), from one row byte count, both cards
/// memory bandwidths, the peer link byte rate and the window token count. The peer streams its
/// rows and its logits cross the link twice (to the host, to CUDA0), so a split that leaves
/// CUDA0 most of the rows does not pay for its two crossings.
inline int head_split_rows(double row_bytes, double bw0, double bw1, double link_bytes, int tokens, int vocab) {
    if (bw0 <= 0.0 || bw1 <= 0.0 || link_bytes <= 0.0 || row_bytes <= 0.0 || vocab <= 0) return 0;
    const double c0 = row_bytes / bw0;
    const double c1 = row_bytes / bw1 + 2.0 * std::max(1, tokens) * 4.0 / link_bytes;
    const double share0 = c1 / (c0 + c1);
    if (share0 > 0.75) return 0;
    const int rows = (int) (share0 * vocab) / 256 * 256;
    return rows <= 0 || rows >= vocab ? 0 : rows;
}

}  // namespace xolotl::models::qwen4exp
