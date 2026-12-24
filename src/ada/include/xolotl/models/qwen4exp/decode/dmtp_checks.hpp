// include/xolotl/models/qwen4exp/decode/dmtp_checks.hpp - what the DMTP loader accepts from a pack before it forms a
// pointer into the section (host only): the DFlash 2 span check, and the drafter's own bounds with its hyper-connections.
#pragma once

#include "xolotl/models/qwen4exp/decode/dflash2_checks.hpp"
#include "xolotl/kernels/nvfp4_planes.hpp"

#include <cstdint>

namespace xolotl::core {

/// Whether a rows x K projection can be rounded for the window gemm: K a multiple of the format's chunk `chunk` (itself
/// a multiple of Q8_0's 32), and for NVFP4 rows in whole 128-row tiles.
inline bool dmtp_roundable(int64_t rows, int64_t K, int chunk, bool nvfp4) {
    return rows > 0 && K > 0 && chunk > 0 && K % chunk == 0 && (!nvfp4 || kernels::nvfp4p::fits(rows, K));
}

constexpr int64_t kDmtpMaxRows = kDflash2MaxRows;
constexpr int64_t kDmtpMaxK = kDflash2MaxK;

/// Whether the drafter's shapes are inside the planner's and the window gemm's limits: every dimension positive, the
/// hyper-connection products' rows and K (hc * n_embd both ways), the conditioner's rank, the selector's rank and the
/// window at most kDmtpMaxRows, fc's K at most kDmtpMaxK.
inline bool dmtp_shapes_bounded(int64_t n_embd, int64_t layers, int64_t n_head, int64_t n_kv, int64_t head_dim, int64_t ff,
                                int64_t conv_group, int64_t n_targets, int64_t rank, int64_t window, int64_t hc,
                                int64_t hc_lowrank, int64_t cond_rank) {
    for (int64_t v : {n_embd, layers, n_head, n_kv, head_dim, ff, conv_group, n_targets, rank, window, hc, hc_lowrank, cond_rank})
        if (v < 1 || v > kDmtpMaxK) return false;
    if (n_embd % conv_group != 0) return false;
    const int64_t m = kDmtpMaxRows, wide = hc * n_embd;
    return hc <= 64 && wide <= m && wide <= kDmtpMaxK && n_head <= m / head_dim && n_kv <= m / head_dim && ff <= m &&
           4 * (n_embd / conv_group) <= m && rank <= m && window <= m && n_embd <= m && hc_lowrank <= m && cond_rank <= m &&
           n_targets <= kDmtpMaxK / n_embd;
}

/// Whether the drafter's larger tensors, in BF16 as the pack stores them, fit in its section of `section_bytes` (the
/// norm weights, under a few hundred KB, are not counted).
inline bool dmtp_shapes_fit(int64_t n_embd, int64_t layers, int64_t n_head, int64_t n_kv, int64_t head_dim, int64_t ff,
                            int64_t conv_group, int64_t n_targets, int64_t hc, int64_t hc_lowrank, int64_t cond_rank,
                            uint64_t section_bytes) {
    const auto mul = [](uint64_t a, uint64_t b) { return a != 0 && b > UINT64_MAX / a ? UINT64_MAX : a * b; };
    const auto add = [](uint64_t a, uint64_t b) { return b > UINT64_MAX - a ? UINT64_MAX : a + b; };
    const uint64_t N = (uint64_t) n_embd, aq = mul((uint64_t) n_head, (uint64_t) head_dim),
                    kv = mul((uint64_t) n_kv, (uint64_t) head_dim), conv = 4 * (N / (uint64_t) conv_group),
                    wide = mul((uint64_t) hc, N), lr = (uint64_t) hc_lowrank, cr = (uint64_t) cond_rank;
    const uint64_t mix = add(mul(lr, wide), mul(wide, lr));   // a mixer's down and up, in values
    // one layer, in values: q, gate, o, k, v, both convolutions' projections, the MLP, both sublayers' mixers and inject rows
    // ... those of K = n_embd as rows (q, gate, k, v, the projections, gate, up, down), o's rows N of K aq apart
    const uint64_t layer = add(add(mul(aq, 3), mul(kv, 2)), add(mul(conv, 2), add(mul((uint64_t) ff, 3), N)));
    const uint64_t layer_all = add(add(mul(layer, N), mul(N, aq)), add(mul(mix, 2), mul(mul((uint64_t) hc, wide), 2)));
    // the rest: fc, the final mixer, the conditioner's down and up, the selector's projection; every value BF16
    const uint64_t rest = add(mul(mul(N, N), (uint64_t) n_targets), add(mix, mul(N, cr)));
    return mul(add(mul(layer_all, (uint64_t) layers), rest), 2) <= section_bytes;
}

}  // namespace xolotl::core
