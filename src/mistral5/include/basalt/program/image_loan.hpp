// include/basalt/program/image_loan.hpp - the expert-cache room an image encode may borrow, the order the elastic KV
// gives its spare cells back in when that room is short, and the elastic KV's ceiling.  Host only: no GPU runtime,
// no model.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace basalt::program {

/// The first cache slot an encode may borrow from: every slot from it up to `live` is empty or holds an expert its
/// refill can read back from RAM.  `slot_of[i]`: the slot expert i sits in (negative: none).  `in_ram[i]`: expert i
/// has a RAM copy; empty means every expert has one.
int64_t image_lend_floor(const std::vector<int32_t>& slot_of, const std::vector<uint8_t>& in_ram, int64_t live);

/// As `image_lend_floor`, but only the rows `[row0, row1)` of `slot_of` and `in_ram` are read: a layer split's encode
/// borrows one card's cache, so the other stages' rows (their caches' slot numbers) must not raise its floor.
int64_t image_lend_floor_rows(const std::vector<int32_t>& slot_of, const std::vector<uint8_t>& in_ram, int64_t live,
                              size_t row0, size_t row1);

/// Cache slots an encode may borrow from `live` live slots: the tail down to the lower of `floor` (the RAM-backed
/// floor) and `prompt_first` (the prompt path's loan start, or negative when it holds no loan), or all `live` slots
/// when `file_refill` is true so refill may read non-RAM experts back from the mapped file.
int64_t image_lend_room(int64_t live, int64_t floor, int64_t prompt_first, bool file_refill);

/// Whether trimming spare elastic KV cells can help an encode needing `need_slots` from `live` live slots: true when
/// `need_slots > live` (the cache must grow to fit at all), or when `need_slots > ram_room` and either `file_refill`
/// is off or the card's rows `[row0, row1)` hold an unplaced expert in RAM that cache regrowth could pull in.
bool image_kv_giveback_needed(int64_t need_slots, int64_t live, int64_t ram_room,
                              const std::vector<int32_t>& slot_of, const std::vector<uint8_t>& in_ram,
                              size_t row0, size_t row1, bool file_refill);

/// One session's elastic KV: the cells it backs now, the cells it must keep (what it holds, and a decoding slot's
/// next window), and whether a request is decoding in it.
struct KvHold {
    int64_t backed = 0;
    int64_t keep = 0;
    bool active = false;
};

/// The sessions that give spare cells back for an encode, in order: idle ones first, then decoding ones, the largest
/// spare first within each.  Each entry is (session index, cells it keeps), never below its `keep` nor `floor`; a
/// session with nothing past that is left out.
std::vector<std::pair<int, int64_t>> kv_giveback_order(const std::vector<KvHold>& holds, int64_t floor);

/// The most granules the elastic KV can take off the expert cache's tail while the cache keeps `floor` slots, as the
/// KV's own fit tests it: `mapped` is the bytes the cache backs now (whole granules of `gran` bytes), and
/// `slots_after(keep)` the slots a shrink to `keep` bytes leaves.
int64_t kv_cache_spare_granules(int64_t mapped, int64_t gran, int64_t floor,
                                const std::function<int64_t(int64_t)>& slots_after);

/// The bytes the expert cache keeps as its elastic tail, cut in granules it lends the KV on demand: what the
/// sessions' unbacked cells take (`kv_unbacked`), and the reserve and the window graphs' headroom a grow keeps free
/// above it, which what loads after the cache may take and a grow then frees from the tail as well.  Whole
/// granules of `gran` bytes.
int64_t kv_tail_bytes(int64_t kv_unbacked, int64_t reserve, int64_t headroom, int64_t gran);

/// Budget for the tracked device allocations. Coarse startup buckets leave small variations in free memory unspent.
int64_t kv_startup_budget(int64_t free_bytes, int64_t tracked_bytes);

struct KvVramRoom {
    int64_t planned, usable;
};

/// Signed room after the reserve and headroom. Use live room when there is no budget or it falls past the plan's slack.
KvVramRoom kv_budget_room(std::optional<int64_t> budget, int64_t tracked_bytes, int64_t reserve, int64_t live_free);

/// The elastic KV's ceiling: the cells the sessions hold together there, and the device bytes backing them adds to
/// what is backed now.
struct KvCeiling {
    int64_t cells = 0;
    int64_t grow_bytes = 0;
};

/// The elastic KV's ceiling when each session in turn backs what it can of `spare` bytes, on the 256-cell grid and up
/// to its context.  `backed[i]`: the cells session i backs now (negative: it is not elastic and holds its whole
/// context); `max_cells[i]`: its context; `grow(i, cells)`: the bytes session i would add to back `cells`.  `cap`
/// (negative: none) is the most cells the sessions may hold together; a non-elastic session counts against it too.
KvCeiling kv_ceiling(const std::vector<int64_t>& backed, const std::vector<int64_t>& max_cells, int64_t spare,
                     const std::function<int64_t(size_t, int64_t)>& grow, int64_t cap = -1);

}  // namespace basalt::program
