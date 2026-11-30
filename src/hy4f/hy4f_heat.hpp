// src/hy4f/hy4f_heat.hpp - HY4F_HEAT=1: online ExpertHeat + miss-inclusive admission for the expert offload.
//
// Adapted (rewritten to Xolotl-hy4's conventions) from Strata PR #7120 (sjl623), MIT:
//   engine/include/strata/hy4flash_gguf/expert_heat.hpp
//   engine/src/hy4flash_gguf/forward.cu:957 (observe every routed id, before any admission) and :980 (admit only
//   when the incoming expert beats the victim).
//
// Their heat is an exact online count per (layer, expert), lazily halved every `decay_tokens` processed tokens, and
// it is fed by *every* routed id - a miss served by the CPU or a re-read over PCIe counts exactly like a VRAM hit.
// Admission then swaps an incoming host expert into a resident's slot only when its heat beats the victim's, replacing
// [HY4F_EXPERT_ADAPT]'s decayed-score + age-margin hysteresis (which needs routing history to have been collected
// first and lets a resident linger on age alone).
//
// Ours: the harness already counts every decode pick per (layer, expert) in harvest_routes() (off the route-stat
// kernel, resident and host alike: miss-inclusive by construction), so the heat is the same quantity without a second
// pass.  The entries are keyed by the model's expert id, so they survive the placement permutation that swaps move.
#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::hy4f {

class ExpertHeat {
public:
    static constexpr uint64_t decay_tokens = 100;   // their window; score() lazily halves by tokens/decay_tokens
    static constexpr double margin = 0.0;           // their strict admission: incoming must beat the victim

    void reset(std::size_t keys) {
        e_.assign(keys, Entry{});
        tokens_ = 0;
        observed_ = 0;
    }
    void advance_tokens(uint64_t count) { tokens_ += count; }
    // The decayed count of one key (their score()); a key 16 windows old scores 0.
    uint32_t score(std::size_t key) {
        if (key >= e_.size()) return 0;
        Entry& e = e_[key];
        const uint64_t epoch = tokens_ / decay_tokens;
        const uint64_t age = epoch - e.epoch;
        if (age) {
            e.count = age >= 16 ? 0 : uint16_t(e.count >> age);
            e.epoch = epoch;
        }
        return e.count;
    }
    // A batch of picks of one key (their observe(), n times); saturates at 65535 like theirs.
    void observe(std::size_t key, uint32_t count = 1) {
        if (key >= e_.size() || !count) return;
        uint32_t now = score(key);
        const uint64_t v = (uint64_t) now + count;
        e_[key].count = (uint16_t) std::min<uint64_t>(v, 65535);
        observed_ += count;
    }
    uint64_t observed() const { return observed_; }

private:
    struct Entry {
        uint16_t count = 0;
        uint64_t epoch = 0;
    };
    std::vector<Entry> e_;
    uint64_t tokens_ = 0;
    uint64_t observed_ = 0;
};

}  // namespace strata::hy4f
