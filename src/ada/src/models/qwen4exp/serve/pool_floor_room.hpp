// src/models/qwen4exp/serve/pool_floor_room.hpp - the room of a KV floor (--kv-pool full|N) on one card of the elastic KV,
// and the cut of the expert cache that makes it.
//
// A floor's pages are device memory a conversation's grow would take: the card's free memory above the reserve and the
// window graphs' headroom, then the expert cache's tail. A shrink gives the tail back in whole segments (granules over
// the elastic tail, larger ones before it), so the room counts whole segments only: every count of tokens that fits the
// room has a cut that frees its pages, which is what lets the count a refusal names start. Nothing here reads engine state.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>

namespace xolotl::models::qwen4exp::serve {

/// The device memory the pool keeps free for batch window graphs beyond the reserve (a few row counts' graphs and commits).
inline constexpr uint64_t kGraphHeadroom = 4ull * (28ull << 20);
/// What the KV pool keeps free beside the reserve: the headroom while batch slots run their windows on batch kernels (none
/// for the solo session, nor for slots that take their windows in turn). The start's floor room and --gpu-plan's.
inline constexpr uint64_t pool_graph_headroom(bool slots, bool batch_kernels) { return slots && batch_kernels ? kGraphHeadroom : 0; }

/// The cells a batch slot needs for `positions`: the positions, a window of `seg` rows twice over and a margin, at most `max_cells`.
inline int64_t cells_for_positions(int64_t positions, int64_t max_cells, int seg) {
    return std::min<int64_t>(positions + 2 * seg + 64, max_cells);
}

/// The cells a position's step takes beyond it when a request grows: a slot's smaller step, or the solo session's.
inline int64_t kv_grow_cells(int batch) { return batch > 0 ? 4096 : 16384; }

/// The cells a conversation of `positions` holds in the KV floor (--kv-pool): a slot's need under --max-running (`batch` > 0),
/// else the solo session's positions and its next step (at least the elastic base `elastic`), at most `max_cells`. The start's
/// floor (Engine::hold_pool_floor) and the plan (--gpu-plan) size a conversation from this one count.
inline int64_t floor_conv_cells(int batch, int64_t elastic, int64_t max_cells, int64_t positions, int seg) {
    return batch > 0 ? cells_for_positions(positions, max_cells, seg)
                     : std::min<int64_t>(std::max<int64_t>(positions + kv_grow_cells(batch), elastic), max_cells);
}

/// The expert cache as a shrink sees it (core::ExpertCache's own figures): `mapped` bytes backed now, `start_below(pos)` the
/// largest start of a mapped segment below `pos` (-1: none), `slots_after(keep)` the slots a shrink to `keep` bytes leaves.
struct CacheTail {
    int64_t mapped = 0;
    std::function<int64_t(int64_t)> start_below, slots_after;
};

/// The lowest start of a mapped segment a shrink may cut at with `floor` slots left; `mapped` when no segment may go.
inline int64_t lowest_cut(const CacheTail& c, int64_t floor) {
    int64_t cut = c.mapped;
    for (int64_t s = c.start_below(cut); s >= 0 && c.slots_after(s) >= floor; s = c.start_below(cut)) cut = s;
    return cut;
}

/// The room of a floor: the pages the card's sessions hold already (`out`), and what the card gives beyond them, its free
/// memory above the reserve and the headroom (`free_room`, signed: a card short of them gives that much less) and the cache
/// down to `cut` (lowest_cut).
inline uint64_t pool_floor_room(uint64_t out, int64_t free_room, const CacheTail& c, int64_t cut) {
    return out + (uint64_t) std::max<int64_t>(0, free_room + (c.mapped - cut));
}

/// Where the cache is cut so `lack` more bytes are free above the reserve and the headroom: the highest start of a mapped
/// segment that frees them, `mapped` when the free memory covers them, -1 when no cut does (a lack past the room).
inline int64_t pool_floor_cut(const CacheTail& c, int64_t lack, int64_t free_room) {
    if (lack <= std::max<int64_t>(0, free_room)) return c.mapped;
    return c.start_below(c.mapped - (lack - free_room) + 1);
}

}  // namespace xolotl::models::qwen4exp::serve
