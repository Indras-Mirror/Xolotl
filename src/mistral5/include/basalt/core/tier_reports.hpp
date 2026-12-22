// include/basalt/core/tier_reports.hpp - what a session reports of its expert tiers, the same for every model: the
// lookup counts, each card's slots, the server's expert map and the tier words of the engine's INFO line.
//
// A session names its tiers once (one a card that runs layers, in layer order) and forwards the engine's calls
// (model::ModelSession::expert_counts, experts_by_card, expert_map, info_words) to these.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/model/adapter.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace basalt::core {

/// A session's tiers in layer order; a null entry is a card without one.
using Tiers = std::span<ExpertTier* const>;

/// The tiers' lookups summed: the totals answer for the run.
model::ModelSession::ExpertCounts tier_counts(Tiers tiers);
/// Every card arena of every tier, a line each.
std::vector<model::ModelSession::CardExperts> tier_cards(Tiers tiers);
/// The server's expert map over the tiers' pairs in layer order; false when the session has no tier.
bool tier_map(Tiers tiers, int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed);
/// `expert_slots=N expert_slots_primary=N ram_experts_mib=N <kv> spill_experts=N spill_total=N spill_bytes=N` over
/// the tiers, `kv` being the session's cache word; empty when the session has no tier.
std::string tier_info_words(Tiers tiers, const std::string& kv);

}  // namespace basalt::core
