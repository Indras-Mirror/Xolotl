// src/models/deepseek41/context_policy.hpp - how long a context the compressed caches can hold, free of CUDA so a CPU
// test can drive it. The caches grow with the position; this sizes the address range they may grow into and refuses
// a context the card cannot back.
#pragma once

#include "xolotl/models/deepseek41/attn_index.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace xolotl::models::deepseek41::ctxp {

// Returning borrowed expert slots frees physical pages but cannot enlarge the logical pool.
inline std::string pool_refusal(uint64_t budget, uint64_t first, int device) {
    if (budget >= first) return {};
    return "deepseek41: CUDA" + std::to_string(device) + " KV pool cannot back the first position (" +
           std::to_string(budget) + " bytes available, " + std::to_string(first) +
           " needed). Check --vram-reserve-mib and --max-running or free VRAM";
}

/// --kv's values: fp8 (the default) the packed rows, fp16 plain rows (attn_index.hpp's CacheFormat). An empty or other
/// name gives false.
inline bool cache_format(const std::string& name, CacheFormat& f) {
    if (name == "fp8") f = CacheFormat::Fp8;
    else if (name == "fp16") f = CacheFormat::Fp16;
    else return false;
    return true;
}
/// One compressed latent's and one index key's bytes.
inline uint64_t latent_row_bytes(CacheFormat f) { return (uint64_t) comp_row_bytes(f); }
inline uint64_t index_row_bytes(CacheFormat f) { return (uint64_t) idx_row_bytes(f); }
/// The format tag of saved caches: 1 the packed rows, 0 fp16 rows.
inline int cell_format(CacheFormat f) { return f == CacheFormat::Fp8 ? 1 : 0; }
constexpr int kDecodeTokens = 8;                // tokens one decode call scores at once (indexer workspace rows)
constexpr int64_t kLegacyContext = 8192;        // the maximum of a pack that names no context length
constexpr int64_t kMinContext = 1024;

/// Single source of truth for the kv-source layers (shared by owns_cache, split_cuts, and ops_kernels_internal.hpp's kv_source).
inline constexpr int kSplitCuts[] = {2, 8, 14, 20};

/// The kv-source layers: the ones that own compressed caches (ratio != 0 and one of the source layer indices).
inline bool owns_cache(int layer, int ratio) {
    if (ratio == 0) return false;
    for (int b : kSplitCuts)
        if (layer == b) return true;
    return false;
}

/// The layer split's valid cuts (gpu-mode split): every layer reads its kv source's caches through device pointers, and
/// those stand on the card that runs the layer that owns them, so the cut can only fall ON a kv-source layer - and it
/// must leave the second card a layer. The only exception-free 50/50 cut of a 40-layer pack is 20: the first card keeps
/// the caches of layers 2, 8 and 14, the second runs layers 20..39 over layer 20's.
inline std::vector<int> split_cuts(int n_layers) {
    std::vector<int> cuts;
    for (int b : kSplitCuts)
        if (b < n_layers) cuts.push_back(b);
    return cuts;
}

/// Rows a cache holds for `positions` positions at a compression ratio.
inline uint64_t cache_rows(int64_t positions, int ratio) { return (uint64_t) positions / (uint64_t) ratio + 1; }

/// The card the drafter of a two-card split runs on: 1 (the head card, where it shares its output matrix in place and
/// stages beside the window), or 0 when that feeds both cards' expert tiers better. `room` is what each card had for
/// the model at the cut, `base_no_drafter` the mandatory non-expert bytes it would hold without the drafter (the head
/// card's with its output matrix), `expert_slot_bytes` one expert across each card's routed layers, and the drafter's
/// own bytes `drafter_on_head` (sharing that matrix) or `drafter_on_card0` (carrying a copy of it). A card that cannot
/// hold the drafter loses its slots: each feasible candidate scores the expert slots per layer the cards would still
/// back, and the bottleneck card's count decides. The head card wins ties: no output matrix copy, no cross-card staging.
inline int choose_drafter_card(const uint64_t room[2], const uint64_t base_no_drafter[2], const uint64_t expert_slot_bytes[2],
                               uint64_t drafter_on_head, uint64_t drafter_on_card0, bool same_device) {
    if (same_device || drafter_on_head == 0) return 1;   // one card backs both parts, or there is no drafter to move
    const uint64_t need[2][2] = {
        {base_no_drafter[0] + drafter_on_card0, base_no_drafter[1]},   // card 0: the drafter and its copy of the matrix
        {base_no_drafter[0], base_no_drafter[1] + drafter_on_head},    // card 1: the drafter beside the head
    };
    const auto fits = [&](int c) { return need[c][0] <= room[0] && need[c][1] <= room[1]; };
    const auto min_slots = [&](int c) {   // the expert slots per layer the tighter card would still back
        uint64_t least = UINT64_MAX;
        for (int k = 0; k < 2; ++k)
            if (expert_slot_bytes[k] > 0) least = std::min(least, (room[k] - need[c][k]) / expert_slot_bytes[k]);
        return least;
    };
    if (!fits(0)) return 1;                                    // card 0 cannot take it: the head card keeps it whatever it costs
    if (!fits(1)) return 0;                                    // card 1 would starve under the drafter
    return min_slots(0) > min_slots(1) ? 0 : 1;
}

/// Sums each layer's mean routed-expert blob size onto its split card for `choose_drafter_card`.
inline void mean_expert_slot_bytes(const std::vector<uint64_t>& layer_avg_blob, int cut, uint64_t out[2]) {
    out[0] = 0;
    out[1] = 0;
    for (int l = 0; l < (int) layer_avg_blob.size(); ++l) out[l >= cut] += layer_avg_blob[(size_t) l];
}

/// Device bytes of the compressed latents and index keys of every kv-source layer at `positions`.
inline uint64_t cache_bytes(int64_t positions, const std::vector<int>& ratios, CacheFormat f) {
    uint64_t b = 0;
    for (int r : ratios)
        if (r > 0) b += cache_rows(positions, r) * (latent_row_bytes(f) + index_row_bytes(f));
    return b;
}

/// Device bytes of the decode indexer's score workspace (scores, block scores, block flags) at `positions`.
inline uint64_t workspace_bytes(int64_t positions) { return (uint64_t) kDecodeTokens * ((uint64_t) positions + 1) * 9; }

/// Everything that grows with the context.
inline uint64_t context_bytes(int64_t positions, const std::vector<int>& ratios, CacheFormat f) {
    return cache_bytes(positions, ratios, f) + workspace_bytes(positions);
}

struct Plan {
    int64_t context = 0;   ///< the context the engine runs with; 0 when refused
    std::string error;     ///< set when refused
    std::string note;      ///< a warning to print
};

/// The context from --max-context (`requested`, the shared default when not given), the model's native maximum and the
/// free device memory once the dense weights are resident: below kMinContext or past the native maximum is refused, so
/// are buffers that need more than half the free memory; a quarter or more gives a warning (the expert tier needs the
/// rest).
inline Plan plan_context(int64_t requested, int64_t native, uint64_t free_bytes, const std::vector<int>& ratios, CacheFormat f) {
    Plan p;
    if (native <= 0) native = kLegacyContext;
    const uint64_t quarter = free_bytes / 4, half = free_bytes / 2;
    if (requested < kMinContext) {
        p.error = "--max-context " + std::to_string(requested) + " is below the least DeepSeek context, " +
                  std::to_string(kMinContext);
        return p;
    }
    if (requested > native) {
        p.error = "--max-context " + std::to_string(requested) + " is past the model's maximum context of " +
                  std::to_string(native) + " tokens";
        return p;
    }
    const uint64_t need = context_bytes(requested, ratios, f);
    if (need > half) {
        p.error = "--max-context " + std::to_string(requested) + " needs " + std::to_string(need >> 20) +
                  " MiB of compressed caches, more than half of the " + std::to_string(free_bytes >> 20) +
                  " MiB free after the weights (a smaller --max-context makes them smaller)";
        return p;
    }
    if (need > quarter)
        p.note = "--max-context " + std::to_string(requested) + " can take up to " + std::to_string(need >> 20) +
                 " MiB for the caches of a full context, a quarter or more of the free memory; a prompt that fills it leaves the expert tier smaller";
    p.context = requested;
    return p;
}

}  // namespace xolotl::models::deepseek41::ctxp
