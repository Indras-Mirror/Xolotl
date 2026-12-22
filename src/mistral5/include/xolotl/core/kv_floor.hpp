// include/xolotl/core/kv_floor.hpp - the --kv-pool value: elastic (on), a floor of N tokens held from start, or the whole
// pool held (full). One parse and one wording for the engine's flag and the server's config entry.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "xolotl/core/start_refusal.hpp"

namespace xolotl::core {

constexpr int64_t kKvFloorFull = -1;   ///< the floor is everything the pool could need: --max-running x --max-context

/// A --kv-pool value: "on" -> 0 (elastic, no floor), "full" -> kKvFloorFull, a token count (a plain integer or one with a
/// k or M suffix, x1000 and x1000000) -> that count. False with `err` for anything else.
inline bool parse_kv_floor(const std::string& v, int64_t& floor, std::string& err) {
    if (v == "on") return floor = 0, true;
    if (v == "full") return floor = kKvFloorFull, true;
    uint64_t mult = 1;
    std::string digits = v;
    if (!digits.empty() && (digits.back() == 'k' || digits.back() == 'K' || digits.back() == 'M')) {
        mult = digits.back() == 'M' ? 1000000 : 1000;
        digits.pop_back();
    }
    bool ok = !digits.empty() && digits.size() <= 12;
    for (const char c : digits) ok = ok && c >= '0' && c <= '9';
    if (ok) {
        const uint64_t n = std::stoull(digits) * mult;
        if (n > 0 && n < (1ull << 50)) return floor = (int64_t) n, true;
    }
    err = "on, full or a count of tokens (300000, 300k, 1M: k is x1000, M is x1000000)";
    return false;
}

/// The bytes of KV a floor holds: `bytes(p)` is what one conversation of p positions maps (its fixed regions included). full:
/// every one of `slots` conversations at the whole `context`; N tokens: whole conversations of `context` and the rest in one,
/// never more than full. (A floor larger than the conversations it spreads over is not larger than full.)
template <class F>
uint64_t kv_floor_size(int64_t floor, int slots, int64_t context, F bytes) {
    if (floor == 0 || slots < 1 || context < 1) return 0;
    if (floor == kKvFloorFull || floor >= (int64_t) slots * context) return (uint64_t) slots * bytes(context);
    const int64_t whole = floor / context, rest = floor % context;
    return (uint64_t) whole * bytes(context) + (rest > 0 ? bytes(rest) : 0);
}

/// The floor in words: "on", "full" or "300000 tokens".
inline std::string kv_floor_text(int64_t floor) {
    return floor == 0 ? "on" : floor == kKvFloorFull ? "full" : std::to_string((long long) floor) + " tokens";
}

/// What a floor holds on one card: `slots` conversations of at most `context` positions, `conv(p)` the pages one of p
/// positions maps there (its fixed regions included). `first`, when set, is the same for the first slot's conversation, where
/// that slot maps differently (a session whose state is not a range of the pool): the floor's first conversation is its.
struct KvFloorPlan {
    int slots = 1;
    int64_t context = 0;
    std::function<uint64_t(int64_t)> conv;
    std::function<uint64_t(int64_t)> first = nullptr;
    uint64_t bytes(int64_t floor) const {
        const uint64_t b = kv_floor_size(floor, slots, context, conv);
        if (!first || b == 0) return b;
        const int64_t p = floor == kKvFloorFull || floor >= context ? context : floor;   // the first conversation's positions
        return b - conv(p) + first(p);
    }
    /// The largest floor in tokens (at most every slot at the whole context) whose bytes fit in `room`: the count a refusal
    /// names.
    int64_t fit(uint64_t room) const {
        int64_t lo = 0, hi = (int64_t) slots * context;
        while (lo < hi) {
            const int64_t mid = lo + (hi - lo + 1) / 2;
            if (bytes(mid) <= room) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    }
};

/// The device bytes a pooled range maps to hold `bytes` (its first bytes, of a range reserved past them): whole allocation
/// granules of `gran` (ElasticArray::span with one granule a step); `bytes` itself for `gran` 0.
inline uint64_t kv_pages(uint64_t bytes, uint64_t gran) { return gran && bytes ? (bytes + gran - 1) / gran * gran : bytes; }

/// A model's KV floor on one card, from its pack's geometry and the flags alone (nothing allocated, no session read): the
/// one answer its start holds (hold_kv_floor) and its dry run lays out (model::plan_kv_floor). A model family computes it
/// in one function that both call; a model without a KV pool has none.
struct KvFloorShape {
    std::string label;    ///< "CUDA1" on one card of several, else ""
    /// --max-running's slots (the slots asked, whatever the start makes), --max-context, and `conv(p)`: the pages a
    /// conversation of p positions maps on the card, every cache it backs from the pool (a drafter's included), allocation
    /// granules counted (kv_pages)
    KvFloorPlan plan;
    /// What the start still places on the card once the floor is held: the expert tier's least placement
    /// (ExpertTier::least_free) and what is staged before it. 0 for a start that holds its floor last.
    uint64_t after = 0;
};

/// The room a floor may take on a card: the pool's `budget`, and the card's `free` memory less `after`, what the start
/// still places on the card once the floor is held (the expert tier's least placement and what is staged before it),
/// whichever is less.
inline uint64_t kv_floor_room(uint64_t budget, uint64_t free, uint64_t after) {
    return std::min(budget, free > after ? free - after : 0);
}

/// The floor as a refusal names it: "full (16x1048576)" (slots x context) or the count of tokens.
inline std::string kv_floor_asked(int64_t floor, int slots, int64_t context) {
    return floor == kKvFloorFull ? "full (" + std::to_string(slots) + "x" + std::to_string((long long) context) + ")"
                                 : std::to_string((long long) floor);
}

/// `card: ` before a refusal on one card of several; "" on one card (the server's line names the model).
inline std::string card_prefix(const std::string& card) { return card.empty() ? card : card + ": "; }

/// One card's floor beside the room the start leaves it: `label` names the card when there are several ("CUDA1"), else "".
struct KvFloorCard {
    std::string label;
    KvFloorPlan plan;
    uint64_t room = 0;
};

/// "" when `floor` fits every card's room; else the refusal: the first card it does not fit, with the numbers, and the
/// largest count of tokens that fits every card (the count a run with it starts with).
inline std::string kv_floor_refusal(int64_t floor, const std::vector<KvFloorCard>& cards) {
    if (floor == 0) return "";
    const KvFloorCard* short_card = nullptr;
    int64_t fits = -1;
    for (const KvFloorCard& c : cards) {
        if (!short_card && c.plan.bytes(floor) > c.room) short_card = &c;
        const int64_t f = c.plan.fit(c.room);
        fits = fits < 0 ? f : std::min(fits, f);
    }
    if (!short_card) return "";
    const KvFloorCard& c = *short_card;
    const auto mib = [](uint64_t b) { return std::to_string((unsigned long long) (b >> 20)) + " MiB"; };
    return refuse_settings(card_prefix(c.label) + "--kv-pool " + kv_floor_asked(floor, c.plan.slots, c.plan.context) + " needs " + mib(c.plan.bytes(floor)) + " of KV, " +
                           mib(c.room) + " available; " +
                           (fits > 0 ? "limit is --kv-pool " + std::to_string((long long) fits) : "no floor fits, use --kv-pool on"));
}

/// A KV pool's start on one card: its `budget` must hold one conversation of the whole context (`plan.bytes(plan.context)`,
/// what the first takes from the pool). "" when it does; else the refusal, which no floor would change (a floor is
/// refused on its own: hold_kv_floor, model::plan_kv_floor).
inline std::string kv_pool_context_refusal(const std::string& label, const KvFloorPlan& plan, uint64_t budget) {
    const uint64_t one = plan.bytes(plan.context);
    if (budget >= one) return "";
    return refuse_settings(card_prefix(label) + "--max-context " + std::to_string((long long) plan.context) + " needs " +
                           std::to_string((unsigned long long) (one >> 20)) + " MiB of KV, " +
                           std::to_string((unsigned long long) (budget >> 20)) + " MiB available; lower --max-context or --max-running");
}

}  // namespace xolotl::core
