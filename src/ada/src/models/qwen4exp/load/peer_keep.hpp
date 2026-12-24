#pragma once
// src/models/qwen4exp/load/peer_keep.hpp - the keep a gpu-mode peer card holds for itself before its expert tier is
// dealt: the terms below, summed and rounded up to whole MiB.  The start (resident_plan) measures a peer's free memory
// after its tier loads, so the tier's term is 0 there; the dry run (memory_plan) reads the card idle, so its tier term
// carries the tier's own loads.  Both sides sum through this one sizing: the plan's room and the start's room leave the
// same terms out.
#include <cstdint>

namespace xolotl::models::qwen4exp::engine_local {

struct PeerKeep {
    uint64_t tier = 0;     ///< the tier's own loads on the card: its buffers and the runtime its streams, events and kernel modules take
    uint64_t pin_map = 0;  ///< the page-locked host mappings charged to every card
    uint64_t split = 0;    ///< the verify head's and the GDN mixer's rows the first peer loads after its tier fills
    uint64_t prompt = 0;   ///< the first peer's prefill buffers
};

inline uint64_t peer_keep_bytes(const PeerKeep& k, bool first) {
    const uint64_t sum = k.tier + k.pin_map + (first ? k.split + k.prompt : 0);
    return (sum + ((uint64_t) 1 << 20) - 1) >> 20 << 20;   // whole MiB
}

}  // namespace xolotl::models::qwen4exp::engine_local
