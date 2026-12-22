// src/program/image_loan.cpp - see include/basalt/program/image_loan.hpp.
#include "basalt/program/image_loan.hpp"

#include <algorithm>

namespace basalt::program {

int64_t kv_startup_budget(int64_t free_bytes, int64_t tracked_bytes) {
    constexpr int64_t bucket = 32ll << 20;
    return tracked_bytes + free_bytes / bucket * bucket;
}

KvVramRoom kv_budget_room(std::optional<int64_t> budget, int64_t tracked_bytes, int64_t reserve, int64_t live_free) {
    const int64_t live = live_free - reserve;
    if (!budget) return {live, live};
    // Live room only overrides the plan when it is far below it: an untracked allocation, not driver noise.
    constexpr int64_t kLiveSlack = 256ll << 20;
    const int64_t planned = *budget - tracked_bytes - reserve;
    return {planned, live < planned - kLiveSlack ? live : planned};
}

int64_t image_lend_floor(const std::vector<int32_t>& slot_of, const std::vector<uint8_t>& in_ram, int64_t live) {
    return image_lend_floor_rows(slot_of, in_ram, live, 0, slot_of.size());
}

int64_t image_lend_floor_rows(const std::vector<int32_t>& slot_of, const std::vector<uint8_t>& in_ram, int64_t live,
                              size_t row0, size_t row1) {
    int64_t floor = 0;
    if (in_ram.empty()) return floor;
    const size_t end = std::min({row1, slot_of.size(), in_ram.size()});
    for (size_t i = row0; i < end; ++i) {
        const int64_t s = slot_of[i];
        if (s < 0 || s >= live) continue;
        if (in_ram[i] == 0) floor = std::max<int64_t>(floor, s + 1);
    }
    return floor;
}

int64_t image_lend_room(int64_t live, int64_t floor, int64_t prompt_first, bool file_refill) {
    if (live <= 0) return 0;
    if (file_refill) return live;
    const int64_t lend_first = prompt_first >= 0 ? prompt_first : live;
    return std::max<int64_t>(0, live - std::min<int64_t>(floor, lend_first));
}

bool image_kv_giveback_needed(int64_t need_slots, int64_t live, int64_t ram_room,
                              const std::vector<int32_t>& slot_of, const std::vector<uint8_t>& in_ram,
                              size_t row0, size_t row1, bool file_refill) {
    if (need_slots <= 0 || need_slots <= ram_room) return false;
    if (need_slots > live || !file_refill) return true;
    if (in_ram.empty()) return false;
    const size_t end = std::min({row1, slot_of.size(), in_ram.size()});
    for (size_t i = row0; i < end; ++i)
        if (slot_of[i] < 0 && in_ram[i] != 0) return true;
    return false;
}

std::vector<std::pair<int, int64_t>> kv_giveback_order(const std::vector<KvHold>& holds, int64_t floor) {
    struct Spare { int i; int64_t kept, spare; bool active; };
    std::vector<Spare> v;
    for (size_t i = 0; i < holds.size(); ++i) {
        const KvHold& h = holds[i];
        const int64_t kept = std::max(h.keep, floor);
        if (h.backed > kept) v.push_back({(int) i, kept, h.backed - kept, h.active});
    }
    std::stable_sort(v.begin(), v.end(), [](const Spare& a, const Spare& b) {
        if (a.active != b.active) return !a.active;
        return a.spare > b.spare;
    });
    std::vector<std::pair<int, int64_t>> out;
    out.reserve(v.size());
    for (const Spare& s : v) out.emplace_back(s.i, s.kept);
    return out;
}

int64_t kv_cache_spare_granules(int64_t mapped, int64_t gran, int64_t floor,
                                const std::function<int64_t(int64_t)>& slots_after) {
    if (gran <= 0 || mapped <= 0) return 0;
    // what a shrink keeps falls with every granule given, so the slots it leaves do too
    int64_t lo = 0, hi = mapped / gran;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (slots_after(mapped - mid * gran) >= floor) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

int64_t kv_tail_bytes(int64_t kv_unbacked, int64_t reserve, int64_t headroom, int64_t gran) {
    if (kv_unbacked <= 0 || gran <= 0) return 0;
    const int64_t want = kv_unbacked + std::max<int64_t>(reserve, 0) + std::max<int64_t>(headroom, 0);
    return (want + gran - 1) / gran * gran;
}

KvCeiling kv_ceiling(const std::vector<int64_t>& backed, const std::vector<int64_t>& max_cells, int64_t spare,
                     const std::function<int64_t(size_t, int64_t)>& grow, int64_t cap) {
    KvCeiling out;
    for (size_t i = 0; i < backed.size() && i < max_cells.size(); ++i) {
        if (backed[i] < 0) { out.cells += max_cells[i]; continue; }
        // the cells the cap leaves after the sessions before this one
        // on the 256-cell grid unless that is the session's whole context; a session never counts below what it backs
        int64_t limit = cap < 0 ? max_cells[i] : std::min<int64_t>(max_cells[i], std::max<int64_t>(0, cap - out.cells));
        if (limit != max_cells[i]) limit = limit / 256 * 256;
        int64_t best = std::min(backed[i], max_cells[i]);
        for (int64_t lo = best / 256 + 1, hi = (limit + 255) / 256; lo <= hi;) {
            const int64_t mid = lo + (hi - lo) / 2;
            const int64_t c = std::min<int64_t>(mid * 256, limit);
            if (grow(i, c) <= spare) { best = c; lo = mid + 1; }
            else hi = mid - 1;
        }
        const int64_t add = grow(i, best);
        spare -= add;
        out.grow_bytes += add;
        out.cells += best;
    }
    return out;
}

}  // namespace basalt::program
