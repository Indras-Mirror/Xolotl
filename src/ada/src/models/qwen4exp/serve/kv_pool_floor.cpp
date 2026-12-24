// src/models/qwen4exp/serve/kv_pool_floor.cpp - the KV floor (--kv-pool full|N) over the elastic KV: each card's sessions
// take their K/V pages from that card's reservoir (core::KvReservoir), which holds the floor's pages from the end of the
// start on. A grow inside the floor takes no device memory and a release gives none back; above it the KV is elastic as
// without a floor.
#include "xolotl/core/kv_floor.hpp"
#include "xolotl/core/vmm.hpp"
#include "engine.hpp"
#include "pool_floor_room.hpp"

#include <cstdint>
#include <vector>

namespace xolotl::models::qwen4exp::serve {

int64_t Engine::pool_floor_free(int side) const {
    return side >= 0 && (size_t) side < kv_pools.size() ? (int64_t) kv_pools[(size_t) side]->reservoir.free_bytes() : 0;
}

int64_t Engine::kv_fresh_bytes(const KvSide& sd, const xolotl::core::SessionState& s, int64_t cells) const {
    return std::max<int64_t>(0, (int64_t) xolotl::core::session_kv_grow_bytes(s, cells) - pool_floor_free(sd.idx));
}

std::vector<xolotl::model::ModelSession::CardKv> Engine::kv_unmapped_by_card() {
    std::vector<xolotl::model::ModelSession::CardKv> out;
    for (int k = 0; k <= (int) stages.size(); ++k)
        if (const int64_t held = pool_floor_free(k); held > 0) out.push_back({k == 0 ? home_dev() : stages[(size_t) k - 1]->dev, (uint64_t) held});
    return out;
}

bool Engine::park_frees_vram(int side) const {
    if (side < 0 || (size_t) side >= kv_pools.size()) return true;
    const xolotl::core::KvReservoir& r = kv_pools[(size_t) side]->reservoir;
    return r.floor_pages() == 0 || r.owned_pages() > r.floor_pages();
}

// The floor is held last, once the start has placed everything else, so its room is exactly what the card can give from
// here (pool_floor_room.hpp): the pages already out, the free memory above the reserve and the window graphs' headroom, and
// the expert cache's tail down to the slots a prompt chunk needs. The count a refusal names therefore starts. The cache
// was sized as without a floor: a floor that fits the free memory beside it leaves the placement as it is, a larger one
// takes the cache's tail, as the conversations it stands for would.
bool Engine::hold_pool_floor(std::string& e) {
    if (o.kv_floor == 0 || kv_floor <= 0 || kv_pools.empty() || kv_pools[0]->reservoir.floor_pages() > 0) return true;
    const int n = std::max(o.batch, 1);
    const uint64_t gran = xolotl::core::vmm::granularity();
    // the cells a conversation of p positions holds: a slot's positions and its next window, the solo session's as it grows
    const auto cells = [this](const xolotl::core::SessionState& u, int64_t p) {
        return floor_conv_cells(o.batch, kv_floor, u.max_cells, p, xolotl::kernels::kVerifySegMaxT);
    };
    const auto free_room = [this](const KvSide& sd) { return read_kv_vram_room(sd.idx, ((int64_t) o.vram_reserve_mib << 20) + pool_headroom()); };
    const auto tail_of = [](const xolotl::core::ExpertCache& xc) {   // (a cache in one allocation gives nothing)
        return CacheTail{xc.segmented() ? xc.mapped_bytes() : 0, [&xc](int64_t pos) { return xc.seg_start_below(pos); },
                         [&xc](int64_t keep) { return xc.slots_after_shrink(keep); }};
    };
    std::vector<xolotl::core::KvFloorCard> cards;
    std::vector<uint64_t> have;   // each side's pages out now: the cells the start backed, part of the floor
    std::vector<int64_t> rooms;   // each side's free memory above the reserve and the headroom, read once: the refusal's
                                  // count and the cut that makes it come from the same reading
    for (int k = 0; k <= (int) stages.size(); ++k) {
        const KvSide sd = kv_side(k);
        const xolotl::core::OnDevice on(sd.dev);
        // the side's conversations are its slots' sessions (slot 0's is the solo session on one card: its state is its own
        // and its draft K/V rides with it, so it maps differently from the others); what the side's other sessions keep
        // backed beside them (a layer split's solo sessions) is held with the floor's first conversation
        const xolotl::core::SessionState* own = k == 0 ? &ss : &stages[(size_t) k - 1]->ss;   // the side's own session (owns the rope table)
        uint64_t held = 0;
        for (int b = 0; b < n; ++b) held += xolotl::core::session_kv_mapped_bytes(stage_state((size_t) k, b));
        const uint64_t out = kv_pools[(size_t) k]->reservoir.owned_bytes(), beside = out > held ? out - held : 0;
        // a conversation's pages from the geometry, as --gpu-plan counts them: slot b's session (session_kv_floor_bytes) and,
        // on CUDA0, its draft K/V store and, for the card's own session, the main sequence's or the drafter's working K/V
        // (MtpDrafter::store_floor_bytes, working_floor_bytes)
        const auto bytes = [this, k, cells, own, gran](int b, int64_t p) {
            const xolotl::core::SessionState* u = &stage_state((size_t) k, b);
            const int64_t c = cells(*u, p);
            uint64_t sum = xolotl::core::session_kv_floor_bytes(g, u->max_cells, u->layer_lo, u->layer_hi, u == own, gran, c);
            if (k == 0)
                sum += mtp.store_floor_bytes(b, gran, c) +
                       (u == own ? mtp.store_floor_bytes(mtp.main_store(), gran, c) + mtp.working_floor_bytes(gran, c) : 0);
            return sum;
        };
        xolotl::core::KvFloorPlan plan;
        plan.slots = n;
        plan.context = o.max_context;
        plan.conv = [bytes, n](int64_t p) { return bytes(n - 1, p); };
        plan.first = [bytes, beside](int64_t p) { return beside + bytes(0, p); };
        const CacheTail tail = tail_of(*sd.cache);
        const int dev = k == 0 ? home_dev() : sd.dev;
        const int64_t room = free_room(sd);
        cards.push_back({stages.empty() ? std::string() : "CUDA" + std::to_string(dev), std::move(plan),
                         pool_floor_room(out, room, tail, lowest_cut(tail, cache_floor_slots_side(sd)))});
        have.push_back(out);
        rooms.push_back(room);
    }
    e = xolotl::core::kv_floor_refusal(o.kv_floor, cards);
    if (!e.empty()) return false;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        const KvSide sd = kv_side(k);
        const xolotl::core::OnDevice on(sd.dev);
        const xolotl::core::KvFloorCard& card = cards[(size_t) k];
        const uint64_t bytes = card.plan.bytes(o.kv_floor);
        const int64_t lack = bytes > have[(size_t) k] ? (int64_t) (bytes - have[(size_t) k]) : 0, room = rooms[(size_t) k];
        const int64_t slots = sd.cache->slots();
        // the pages the free memory does not cover come off the cache's tail (the room counted it, so there is a cut)
        const CacheTail tail = tail_of(*sd.cache);
        const int64_t cut = pool_floor_cut(tail, lack, room);
        if (cut < 0) {
            e = xolotl::core::card_prefix(card.label) + "the expert cache has no segment to give the KV floor";
            return false;
        }
        if (cut < tail.mapped &&
            !graph_room_side(sd, (uint64_t) (tail.mapped - cut) + (uint64_t) std::max<int64_t>(0, room), e, "the KV floor", nullptr, pool_headroom(), cut))
            return false;
        if (sd.cache->slots() == slots)
            xolotl::log::info("xolotl kv", "%sthe KV floor's %.0f MiB fit the room beside the expert cache: the placement is as "
                                 "without it", xolotl::core::card_prefix(card.label).c_str(), (double) bytes / 1048576.0);
        if (!xolotl::core::hold_kv_floor(*kv_pools[(size_t) k], o.kv_floor, {card.label, card.plan}, card.room, e)) return false;
    }
    return true;
}

}  // namespace xolotl::models::qwen4exp::serve
