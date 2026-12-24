#pragma once
// The host bytes a server page-locks after the expert cache is sized.  Locked host memory takes device memory for its
// mapping, so the cache's estimate charges these bytes at the rate a probe measures.

#include "xolotl/core/exact_slots.hpp"
#include "xolotl/program/conv_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace xolotl::models::qwen4exp::generate {

/// The most of the cache's slots an automatic prompt chunk borrows (when its copies run from locked RAM).
inline constexpr int64_t kMaxLendPct = 90;
/// The slots a prompt loan always leaves the cache.
inline constexpr int64_t kLendKeepSlots = 128;
/// The most slots a prompt chunk borrows from a cache of `slots`, `pct` of them at most (negative: none).
inline int64_t lend_slots_most(int64_t slots, int64_t pct) {
    return std::min(slots - kLendKeepSlots, slots * pct / 100);
}

/// The checkpoint pool a server reserves: `pool` checkpoints of `checkpoint_bytes` (every session's part together) under
/// the pool limit and the chains' demand, `keep` blocks of each session's part (the one a save fills besides), and the
/// locked bytes of them all.  pool 0: the limit fits fewer than two checkpoints.
struct CheckpointBlocks {
    size_t pool = 0;
    size_t keep = 0;
    uint64_t pinned = 0;
};
inline CheckpointBlocks checkpoint_blocks(uint64_t checkpoint_bytes, const std::vector<uint64_t>& parts, uint64_t limit,
                                          int64_t prompt_cache, int64_t slots) {
    CheckpointBlocks b;
    b.pool = xolotl::program::conv_cache::pool_checkpoints(limit, checkpoint_bytes, prompt_cache, slots);
    if (b.pool == 0) return b;
    b.keep = b.pool + 1;
    for (uint64_t p : parts) b.pinned += p * (uint64_t) b.keep;
    return b;
}

/// The checkpoint blocks a serve start locks beyond the load's: it counts the `held` bytes the load reserved in
/// checkpoints of its own size (`serve_bytes`, a running state with its head) and locks the rest of its pool and the
/// save's block at that size.  The most it maps: the RAM it finds may hold fewer.
inline uint64_t checkpoint_topup(uint64_t held, uint64_t serve_bytes, uint64_t limit, int64_t prompt_cache, int64_t slots) {
    if (serve_bytes == 0) return 0;
    const size_t pool = xolotl::program::conv_cache::pool_checkpoints(limit, serve_bytes, prompt_cache, slots);
    if (pool == 0) return 0;
    const uint64_t have = held / serve_bytes;
    return pool + 1 > have ? (pool + 1 - have) * serve_bytes : 0;
}

/// What a start knows when it sizes the cache, for the bytes it will lock after.
struct PinFacts {
    // the resident RAM copy of the experts (--resident-experts), and whether its pages are locked
    bool experts_in_ram = false;
    bool pin = false;
    uint64_t expert_bytes = 0;     // every expert
    uint64_t cache_room = 0;       // the VRAM the cache may take
    std::vector<int64_t> profile_blobs;   // the profile's experts' bytes, hottest first: what a start fills the tiers with
    bool prompt_lends = false;     // the prompt path borrows cache slots
    bool lend_auto = false;        // with an automatic chunk (--prefill-chunk auto), which lends kMaxLendPct at most
    uint64_t kv_tail_bytes = 0;    // the KV's part of the elastic tail: the sessions' unbacked KV
    bool peer_exclusive = false;   // experts the peer holds have no RAM copy (--peer-exclusive)
    uint64_t peer_room = 0;        // what the peer's expert tier may hold
    uint64_t resident_budget = 0;  // --resident-budget-gib (0: none)
    bool ram_known = false;
    uint64_t pinnable = 0;         // the RAM that can be locked
    uint64_t ram_reserve = 0;      // the RAM the tiers leave free
    uint64_t checkpoints = 0;      // the solo chain's checkpoint blocks (checkpoint_blocks), reserved before the copy
    uint64_t checkpoint_topup = 0; // the slots' further checkpoint blocks, which the serve start locks from the RAM the copy leaves
};

struct PinBytes {
    uint64_t experts = 0, checkpoints = 0;
    uint64_t total() const { return experts + checkpoints; }
};

/// How many of `blobs[from..]` fill `room` in profile order (each at its slot stride).
inline size_t ranked_fill(const std::vector<int64_t>& blobs, size_t from, uint64_t room) {
    const std::vector<int64_t> rest(blobs.begin() + (std::ptrdiff_t) std::min(from, blobs.size()), blobs.end());
    return (size_t) xolotl::core::blobs_within(rest, room);
}
inline uint64_t blob_sum(const std::vector<int64_t>& blobs, size_t from, size_t to) {
    uint64_t bytes = 0;
    for (size_t i = from; i < to && i < blobs.size(); ++i) bytes += (uint64_t) blobs[i];
    return bytes;
}

/// The RAM copy's locked bytes are the experts no GPU tier holds at the start (the profile's hottest, as far as each
/// tier's room goes; none without a profile), plus those of the cache's last slots, which the prompt path (as many as it
/// may borrow) and the elastic KV (the slots within its bytes) take back, within the RAM the copy may take after the
/// solo chain's checkpoint blocks; 0 when the experts stay in the file or the copy is not locked.  The checkpoint pool
/// (the solo chain's blocks and the slots' top-up) is locked whatever the experts do.
inline PinBytes pinned_after_cache(const PinFacts& f) {
    PinBytes b;
    b.checkpoints = f.checkpoints + f.checkpoint_topup;
    if (!f.experts_in_ram || !f.pin) return b;
    auto less = [](uint64_t a, uint64_t c) { return a > c ? a - c : 0; };
    const auto& bl = f.profile_blobs;
    const size_t n = ranked_fill(bl, 0, f.cache_room);
    const size_t n_peer = f.peer_exclusive ? ranked_fill(bl, n, f.peer_room) : 0;
    const uint64_t outside = less(f.expert_bytes, blob_sum(bl, 0, n + n_peer));
    size_t tail = 0;
    for (uint64_t covered = 0; tail < n && covered < f.kv_tail_bytes; ++tail)
        covered += ((uint64_t) bl[n - 1 - tail] + 255) / 256 * 256;
    const int64_t loan = f.prompt_lends ? std::max<int64_t>(lend_slots_most((int64_t) n, f.lend_auto ? kMaxLendPct : 100), 0) : 0;
    const size_t back = std::min(n, (size_t) loan + tail);
    const uint64_t lent = blob_sum(bl, n - back, n);
    const uint64_t ram = f.resident_budget > 0 ? f.resident_budget
                       : f.ram_known         ? less(f.pinnable, f.ram_reserve + f.checkpoints)
                                             : f.expert_bytes;
    b.experts = std::min(outside + lent, ram);
    return b;
}

}  // namespace xolotl::models::qwen4exp::generate
