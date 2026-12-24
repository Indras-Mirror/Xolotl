#pragma once
// Host-side VRAM planning helpers for layer-split stages, slot clamping and prompt-path fallback advice.

#include "pin_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace xolotl::models::qwen4exp::generate {

/// Device memory the first use of a batch window row count's graph is allowed to take beside the experts
/// (Verifier::batch_graph_count counts the row counts).
inline constexpr int64_t kBatchGraphReservePerCount = 8ll << 20;

/// Conservative minimum prompt-loan share (%) when sizing a working cache before the RAM copy is pinned.
inline constexpr int64_t kMinLendPct = 85;

/// Exact post-cache allocations a non-primary split stage makes on its GPU after its expert cache is sized.
struct StagePostCache {
    uint64_t verify_arena = 0;      ///< Verifier::arena_bytes for this stage (with head on the last stage)
    int verify_copies = 1;          ///< 2 on the first later stage when chain B runs (ver + ver_b), else 1
    uint64_t slots_arena = 0;       ///< Verifier::slots_arena_bytes when batch windows are active
    uint64_t start_runtime = 0;     ///< CUDA runtime overhead (streams, events, kernel modules, rounding)
    uint64_t prompt_late = 0;       ///< prompt-path MMQ scratch and streams allocated on first use
    uint64_t prompt_own = 0;        ///< own prompt buffers when the stage cannot borrow from its cache
    uint64_t residency_table = 0;   ///< stage device copy of the expert residency table
    uint64_t head_hist = 0;         ///< penalty history buffer (last stage only)
    uint64_t wide_sampler = 0;      ///< wide sampler sort scratch (last stage only)
    uint64_t batch_graphs = 0;      ///< batch window graphs when the cache has no elastic tail
    uint64_t pin_map = 0;           ///< device page tables for portable pinned host memory
};

inline uint64_t stage_post_cache_bytes(const StagePostCache& f) {
    const uint64_t copies = (uint64_t) std::max(f.verify_copies, 0);
    return f.verify_arena * copies + f.slots_arena + f.start_runtime + f.prompt_late +
           f.prompt_own + f.residency_table + f.head_hist + f.wide_sampler +
           f.batch_graphs + f.pin_map;
}

/// Minimum expert cache a card needs so serving can start and borrow a minimum-chunk prompt loan from the cache.
struct MinCache {
    int64_t slots = 0;        ///< minimum expert slots required
    uint64_t bytes = 0;       ///< 256-byte aligned VRAM bytes of those slots
    bool holds_all = false;   ///< true when the stage's whole profile is too small to fund a loan (needs own prompt buffers)
};

/// Computes the fewest prefix slots of `blobs` (hottest first, 256-byte aligned as in ExpertCache::open_sized)
/// that satisfy a prompt loan of `min_pf_bytes` under the keep floor (`kLendKeepSlots`) and optional `lend_pct` cap.
inline MinCache min_working_cache(const std::vector<int64_t>& blobs, uint64_t min_pf_bytes, bool prefill_auto,
                                  int64_t lend_pct = kMinLendPct) {
    auto stride = [](int64_t b) -> uint64_t {
        return b > 0 ? ((uint64_t) b + 255ull) / 256ull * 256ull : 0ull;
    };
    if (blobs.empty()) return {};
    if (min_pf_bytes == 0) return {1, stride(blobs[0]), false};
    const size_t n_blobs = blobs.size();
    std::vector<uint64_t> pref(n_blobs + 1, 0);
    for (size_t i = 0; i < n_blobs; ++i) pref[i + 1] = pref[i] + stride(blobs[i]);
    const int64_t pct = std::clamp<int64_t>(lend_pct, 1, 100);
    size_t start = 0;
    for (size_t n = 1; n <= n_blobs; ++n) {
        if (pref[n] < min_pf_bytes) continue;
        while (start + 1 < n && pref[n] - pref[start + 1] >= min_pf_bytes) ++start;
        const int64_t k = (int64_t) (n - start);
        const int64_t slots = (int64_t) n;
        if (k > 0 && k + kLendKeepSlots <= slots && (!prefill_auto || k * 100 <= pct * slots))
            return {slots, pref[n], false};
    }
    return {(int64_t) n_blobs, pref[n_blobs], true};
}

/// Overflow-safe check that allocating `slot_bytes` leaves at least `keep_bytes` free on the card.
inline bool slot_fits_vram(uint64_t free_bytes, uint64_t slot_bytes, uint64_t keep_bytes) {
    return free_bytes >= slot_bytes && free_bytes - slot_bytes >= keep_bytes;
}

/// INFO words for the last card to lower the slot count. A failed free-memory reading gives no figure.
inline std::string slot_limit_info(const char* reason, int dev, uint64_t needed, std::optional<uint64_t> free_bytes,
                                   uint64_t kept = 0) {
    std::string words = std::string("batch_slots_reason=") + reason + " batch_slots_cuda=" + std::to_string(dev) +
                        " batch_slots_needed_mib=" + std::to_string(needed >> 20);
    if (free_bytes) words += " batch_slots_free_mib=" + std::to_string(*free_bytes >> 20);
    if (kept) words += " batch_slots_kept_mib=" + std::to_string(kept >> 20);
    return words;
}

/// Computes the target cache byte count after touching an auto-sized cache when free VRAM falls short of
/// `want_free_bytes` (with 64 MiB tolerance). Returns -1 when no shrink is needed, or 0 when nothing fits.
inline int64_t stage_cache_shrink_bytes(int64_t cache_bytes, int64_t free_bytes, int64_t want_free_bytes,
                                        int& zero_reads) {
    constexpr int64_t kTol = 64ll << 20;
    if (free_bytes >= want_free_bytes - kTol) return -1;
    int64_t give = want_free_bytes - free_bytes + kTol;
    if (free_bytes < (16ll << 20))
        give = std::max<int64_t>(give, ++zero_reads <= 2 ? (1ll << 30) : cache_bytes / 4);
    return std::max<int64_t>(cache_bytes - give, 0);
}

/// Smallest chunk the explicit `--prefill` loan scan tests: 256 normally, or the explicit chunk itself when smaller.
inline int64_t explicit_loan_floor(int64_t chunk) {
    return chunk > 0 ? std::min<int64_t>(chunk, 256) : 256;
}

/// Free VRAM floor a split stage keeps besides its own prompt buffers before skipping a cache loan:
/// at least 1.5 GiB, and always at least the requested VRAM reserve plus 512 MiB so an explicit reserve is honoured.
inline uint64_t split_own_prompt_keep(int vram_reserve_mib) {
    const uint64_t reserve = (uint64_t) std::max(vram_reserve_mib, 0) << 20;
    return std::max<uint64_t>(3ull << 29, reserve + (512ull << 20));
}

/// Actionable OOM guidance when the prompt path's buffers do not fit.
inline std::string prompt_oom_advice(int64_t failed_chunk, bool layer_split, int batch_slots, bool vision_in_engine) {
    std::vector<std::string> tips;
    if (vision_in_engine) tips.push_back("move images to the CPU (--vision cpu) or off");
    tips.push_back("close other programs using the GPU");
    tips.push_back("use a shorter context (--max-context)");
    if (batch_slots > 1) tips.push_back("use fewer concurrent slots (--max-running)");
    if (layer_split) tips.push_back("raise --vram-reserve-mib");
    if (failed_chunk > 512) tips.push_back("read prompts in smaller chunks (--prefill 512)");
    else if (failed_chunk > 256) tips.push_back("read prompts in smaller chunks (--prefill 256)");
    std::string out = "the GPU has too little free VRAM for the prompt path: ";
    for (size_t i = 0; i < tips.size(); ++i) {
        if (i > 0) out += (i + 1 == tips.size() ? ", or " : ", ");
        out += tips[i];
    }
    return out;
}

}  // namespace xolotl::models::qwen4exp::generate
