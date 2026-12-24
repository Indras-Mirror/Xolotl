// include/xolotl/models/qwen4exp/decode/dflash2_checks.hpp - what the DFlash 2 loader accepts from a pack before it forms a
// pointer into the section or rounds a projection (host only).
#pragma once

#include "xolotl/core/model_file.hpp"

#include <cstdint>
#include <initializer_list>

namespace xolotl::core {

/// A tensor entry of meta.dflash2.tensors holding `bytes`: its offset when offset and bytes are non-negative integers,
/// bytes matches, the offset is even and the span ends inside the section (no wrap).
inline bool dflash2_span(const Json* t, uint64_t bytes, uint64_t section_bytes, uint64_t& off) {
    const Json* o = t ? t->get("offset") : nullptr;
    const Json* b = t ? t->get("bytes") : nullptr;
    const auto whole = [](const Json* v) { return v != nullptr && v->type == Json::Type::Int && !v->neg; };
    if (!whole(o) || !whole(b) || b->u64() != bytes || o->u64() % 2 != 0 || o->u64() > section_bytes ||
        b->u64() > section_bytes - o->u64())
        return false;
    off = o->u64();
    return true;
}

/// Whether a target layer index from the pack is a non-negative integer whose next layer is in a model of `n_layers`,
/// checked on the parsed magnitude before it is narrowed.
inline bool dflash2_target_ok(const Json& x, int64_t n_layers) {
    return x.type == Json::Type::Int && !x.neg && n_layers > 1 && x.u < (uint64_t) (n_layers - 1);
}

/// The most rows a drafter projection, a convolution or the selector may have, and the most positions its window may
/// hold: far past any drafter, and small enough that every call's tile and chunk counts (summed over a call's matrices)
/// stay inside the window gemm's int arithmetic.
constexpr int64_t kDflash2MaxRows = int64_t(1) << 20;
/// The most values a drafter product's K (fc's: the width times the taps) may have.
constexpr int64_t kDflash2MaxK = int64_t(1) << 24;

/// Whether the drafter's shapes are inside the planner's and the window gemm's limits, whatever its section holds: every
/// dimension positive, q's, k's and v's rows, ff, the convolutions' rows, the selector's rank and the window at most
/// kDflash2MaxRows, and fc's K at most kDflash2MaxK.
inline bool dflash2_shapes_bounded(int64_t n_embd, int64_t n_head, int64_t n_kv, int64_t head_dim, int64_t ff,
                                   int64_t conv_group, int64_t n_targets, int64_t rank, int64_t window) {
    for (int64_t v : {n_embd, n_head, n_kv, head_dim, ff, conv_group, n_targets, rank, window})
        if (v < 1 || v > kDflash2MaxK) return false;
    if (n_embd % conv_group != 0) return false;
    const int64_t m = kDflash2MaxRows;
    return n_head <= m / head_dim && n_kv <= m / head_dim && ff <= m && 4 * (n_embd / conv_group) <= m && rank <= m &&
           window <= m && n_embd <= m && n_targets <= kDflash2MaxK / n_embd;
}

/// Whether the drafter's projections fit in its section of `section_bytes` at the narrowest type a pack stores them in
/// (NVFP4 planes, 36 bytes per 64 values): every dimension positive and those bytes of the layers' q, k, v, o, gate, up,
/// down and both convolutions plus fc no more than the section holds.  That bounds each shape the planner and the window gemm size before any tensor is read.
inline bool dflash2_shapes_fit(int64_t n_embd, int64_t layers, int64_t n_head, int64_t n_kv, int64_t head_dim, int64_t ff,
                               int64_t conv_group, int64_t n_targets, uint64_t section_bytes) {
    for (int64_t v : {n_embd, layers, n_head, n_kv, head_dim, ff, conv_group, n_targets})
        if (v < 1) return false;
    if (n_embd % conv_group != 0) return false;
    const auto mul = [](uint64_t a, uint64_t b) { return a != 0 && b > UINT64_MAX / a ? UINT64_MAX : a * b; };
    const auto add = [](uint64_t a, uint64_t b) { return b > UINT64_MAX - a ? UINT64_MAX : a + b; };
    const uint64_t N = (uint64_t) n_embd, aq = mul((uint64_t) n_head, (uint64_t) head_dim),
                   kv = mul((uint64_t) n_kv, (uint64_t) head_dim), conv = 4 * (N / (uint64_t) conv_group);
    // rows of one layer's projections, each of K = n_embd but o's (K = aq) and down's (K = ff): as rows x n_embd, the same
    uint64_t rows = add(add(mul(aq, 2), mul(kv, 2)), add(mul((uint64_t) ff, 3), mul(conv, 2)));
    const uint64_t values = add(mul(mul(rows, N), (uint64_t) layers), mul(mul(N, N), (uint64_t) n_targets));
    return values <= UINT64_MAX / 9 && values * 9 / 16 <= section_bytes;
}

}  // namespace xolotl::core
