// src/core/expert_source_complement.cpp - the file-backed source: planning, pinning and releasing the RAM complement.
#include "xolotl/core/expert_source.hpp"
#include "xolotl/core/load_progress.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/kernels/cpu/expert_layout.hpp"

#include "xolotl/core/pinned.hpp"
#include "xolotl/core/loader.hpp"
#include "xolotl/core/ram_load.hpp"
#include "xolotl/platform/file.hpp"
#include "xolotl/platform/direct_file.hpp"
#include "xolotl/platform/memory.hpp"
#include "xolotl/platform/system.hpp"
#include "xolotl/kernels/elementwise.hpp"
#include "xolotl/kernels/quantize_act.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include "xolotl/log.hpp"

namespace xolotl::core {

namespace {

// the RAM a copy may take: what page-locked memory may take when it is `pinned`
bool available_memory_bytes(uint64_t& bytes, bool pinned) {
    xolotl::platform::HostMemory m;
    if (!xolotl::platform::host_available_memory(m)) return false;
    bytes = pinned ? m.pinnable : m.available;
    return m.available > 0;
}

}  // namespace

bool FileExpertSource::plan_cache_complement(
    LoadPlan& load_plan, const ExpertCache& cache, std::string& err, bool pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank,
    bool allow_empty, bool peer_start, const std::vector<int64_t>* victim_quota,
    int64_t prompt_lend_from, int64_t prompt_lend_hi) {
    err.clear();
    complement_reserved_.clear();   // a failed plan's marks must not leak into a quota-free retry
    headroom_bytes = std::max(headroom_bytes, platform::ram_reserve());   // never lock into the reserve
    bool budgeted = budget_bytes > 0;   // (a budget clamped to a room of 0 still ranks: it keeps none)
    const auto pin_t0 = std::chrono::steady_clock::now();
    if (base_ == nullptr) { err = "FileExpertSource: open the mapped experts before pinning a complement"; return false; }
    if (complement_ready_) { err = "FileExpertSource: the cache complement is already pinned"; return false; }
    if (!cache.valid()) { err = "FileExpertSource: the GPU expert cache is not open"; return false; }
    if (cache.fills() != cache.resident()) {
        err = "FileExpertSource: the GPU expert cache is not fully filled";
        return false;
    }
    const cudaError_t sync = cudaDeviceSynchronize();
    if (sync != cudaSuccess) {
        err = std::string("FileExpertSource: GPU expert cache is not ready: ") + cudaGetErrorString(sync);
        (void) cudaGetLastError();
        return false;
    }

    // Page-aligned slots let registration cut at any expert without splitting its GPU mapping.
    const uint64_t alignment = pin ? std::max<uint64_t>(1, platform::system_page_size()) : 1;
    const auto stride = [alignment](uint64_t bytes) { return detail::cache_complement_stride(bytes, alignment); };
    std::vector<uint64_t> layer_strides(layer_blob_bytes_.size());
    std::transform(layer_blob_bytes_.begin(), layer_blob_bytes_.end(), layer_strides.begin(), stride);
    // v8: a per-expert layer's places hold the experts' exact bytes, so the plan packs those (strided) instead
    const std::vector<uint64_t>* plan_expert_bytes = expert_bytes_.empty() ? nullptr : &expert_bytes_;
    std::vector<uint64_t> expert_strides;
    if (plan_expert_bytes != nullptr) {
        expert_strides.resize(expert_bytes_.size());
        std::transform(expert_bytes_.begin(), expert_bytes_.end(), expert_strides.begin(), stride);
    }
    const auto size_at = [&](int64_t layer, int64_t expert) -> uint64_t {
        return plan_expert_bytes != nullptr ? expert_strides[(size_t) layer * (size_t) n_expert_ + (size_t) expert]
                                            : layer_strides[(size_t) layer];
    };
    // The GPU cache's experts, and the bytes each slot's expert takes here (for the lend region below).
    const int64_t n_slots = cache.slots();
    std::vector<std::pair<int32_t, int32_t>> primary_gpu_pairs;
    std::vector<int32_t> pair_slot;
    std::vector<uint64_t> slot_bytes((size_t) std::max<int64_t>(n_slots, 0), 0);
    primary_gpu_pairs.reserve((size_t) cache.resident());
    pair_slot.reserve((size_t) cache.resident());
    for (int64_t layer = 0; layer < n_layers_; ++layer) {
        for (int64_t expert = 0; expert < n_expert_; ++expert) {
            const int32_t slot = cache.slot_of(layer, expert);
            if (slot == kNotResident) continue;
            primary_gpu_pairs.emplace_back((int32_t) layer, (int32_t) expert);
            pair_slot.push_back(slot);
            if (slot >= 0 && slot < n_slots) slot_bytes[(size_t) slot] = size_at(layer, expert);
        }
    }
    const std::vector<uint64_t>* plan_expert_strides = expert_strides.empty() ? nullptr : &expert_strides;
    std::vector<uint64_t> offsets;
    uint64_t bytes = 0;
    if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_strides, primary_gpu_pairs,
                                            additional_gpu_pairs, offsets, bytes, err, plan_expert_strides)) return false;
    const bool what_fits = budget_bytes == kResidentWhatFits;   // the soft mode's second try
    uint64_t budget_physical = 0;   // the RAM reading a budget was sized from (0: no budget)
    uint64_t budget_room = 0;       // the room a forced budget was sized to reach (total RAM capped by a container)
    bool forced_budget = false;
    bool synthesized_budget = false;   // a budget derived here, not supplied by the caller
    // Under the Windows driver model (Windows, and WSL2, which reaches the GPU through the Windows driver) a
    // page-locked complement is bounded by what the machine will really pin, budget or not: free RAM is not that
    // bound, and an oversized pin leaves the allocations that follow to fail.  The complement takes at most 45% of
    // total RAM there, under the page-lock ceiling.  A native Linux driver pins whatever RAM is free and charges no
    // other limit, so there the pin is bounded by the free RAM above the reserve, as any RAM copy is.
    const bool wddm_pin = platform::kBoundHostRegistration || platform::gpu_memory_pages();
    if (wddm_pin && budget_bytes == 0 && pin && rank != nullptr && !rank->empty()) {
        uint64_t physical = 0;
        if (available_memory_bytes(physical, pin)) {
            uint64_t room = ram_tier_room(physical, headroom_bytes, pin);
            const uint64_t total = xolotl::platform::total_physical_memory();
            room = detail::pinned_arena_roof(room, total);
            if (total > 0)
                xolotl::log::info("xolotl",
                                  "FileExpertSource: page-locked complement bounded to %.2f GiB: at most %llu%% of the "
                                  "%.2f GiB total RAM, %.2f GiB pinnable",
                                  (double) room / 1073741824.0,
                                  (unsigned long long) detail::kPinnedArenaRoofPercent,
                                  (double) total / 1073741824.0, (double) physical / 1073741824.0);
            else
                xolotl::log::info("xolotl",
                                  "FileExpertSource: page-locked complement bounded to %.2f GiB: %.2f GiB pinnable "
                                  "(no total RAM reading, no roof)",
                                  (double) room / 1073741824.0, (double) physical / 1073741824.0);
            budget_bytes = room;
            synthesized_budget = true;
            budget_physical = physical;
            budgeted = true;   // ranks and packs to that room, as a --resident-budget-gib start does
        }
    }
    if (budget_bytes > 0) {
        // CS-T: a RAM budget.  The complement's experts in `rank` order (the expert profile, hottest first) while
        // they fit, the rest left on the mapped files; clamped to what the RAM has room for.
        uint64_t physical = budget_physical;
        if (physical == 0 && !available_memory_bytes(physical, pin)) {
            err = "FileExpertSource: cannot determine available RAM for --resident-budget-gib";
            return false;
        }
        budget_physical = physical;
        const uint64_t room_avail = ram_tier_room(physical, headroom_bytes, pin);
        uint64_t room = room_avail;
        if (!what_fits && !pin) {
            // A forced --resident-budget-gib may reach into the RAM the machine has in total, not only what is free
            // now: the page cache the load drops is not free RAM, and the budget is what the copy will hold.
            xolotl::platform::HostMemory hm;
            const bool have_hm = xolotl::platform::host_available_memory(hm);
            const uint64_t total = xolotl::platform::total_physical_memory();
            const uint64_t cgroup = have_hm ? hm.cgroup_limit : ~0ull;
            const uint64_t phys_total = std::min(total > 0 ? total : physical, cgroup);
            room = std::max(room_avail, ram_tier_room(phys_total, headroom_bytes, pin));
        }
        budget_room = room;
        if (synthesized_budget) budget_room = std::min(budget_room, budget_bytes);   // the derived roof caps the whole arena, swap places included
        if (budget_bytes > room) {
            if (what_fits || pin) {
                xolotl::log::info("xolotl", "FileExpertSource: RAM room for the complement: %.2f GiB (%.2f GiB %s "
                                     "minus %.0f GiB reserve and the page tracking)",
                             (double) room / 1073741824.0, (double) physical / 1073741824.0,
                             pin ? "pinnable" : "available",
                             (double) headroom_bytes / 1073741824.0);
                budget_bytes = room;
            } else {
                xolotl::log::warn("xolotl", "FileExpertSource: forcing --resident-budget-gib %.2f over estimated room %.2f GiB "
                                     "(%.2f GiB available minus %.0f GiB reserve and the page tracking)",
                             (double) budget_bytes / 1073741824.0, (double) room_avail / 1073741824.0,
                             (double) physical / 1073741824.0, (double) headroom_bytes / 1073741824.0);
                forced_budget = true;
            }
        } else if (!pin && budget_bytes > room_avail && !what_fits) {
            forced_budget = true;
        }
    }
    // The free places after the experts (see set_spares).  A swap takes a place of its layer's blob size and gives one
    // of the same size back, so each size keeps its own share of the n places: its layers' share, at least 8.
    std::vector<std::pair<uint64_t, int64_t>> spare_sizes;   // (blob bytes, places)
    uint64_t spare_bytes = 0;
    if (spares_want_ > 0 && n_layers_ > 0) {
        for (const uint64_t b : layer_blob_bytes_) {
            if (b == 0) continue;
            auto it = std::find_if(spare_sizes.begin(), spare_sizes.end(), [&](const auto& x) { return x.first == b; });
            if (it == spare_sizes.end()) spare_sizes.emplace_back(b, 1);
            else ++it->second;
        }
        for (auto& [b, n] : spare_sizes) {
            n = std::max<int64_t>(8, (spares_want_ * n + n_layers_ - 1) / n_layers_);
            spare_bytes += (uint64_t) n * stride(b);
        }
    }

    uint64_t lend_cap = std::numeric_limits<uint64_t>::max();   // the RAM the lend region and the spares may fill up to
    // The lend region stays in a page-locked arena too, while the complement, the swap places and the region fit the
    // budget (the roof, on the derived path); a region that would pass it shrinks below (choose_resident_room).
    // On a peer start the derived roof keeps the experts and the places alone (complement_lend_room).
    const uint64_t lend_room =
        what_fits ? 0 : detail::complement_lend_room(synthesized_budget, peer_start, budget_bytes, bytes + spare_bytes);
    if (synthesized_budget && peer_start && lend_from_slot >= 0 && !what_fits)
        xolotl::log::info("xolotl", "FileExpertSource: no lend region in the page-locked complement: the experts run on "
                             "more than one card, so the complement and the swap places take the roof alone");
    if (lend_room > 0) {
        // the budget holds every expert of the complement and the free places for the adaptive swaps: none is left to
        // the files, and the prompt path's lend region is kept in what the budget has left (a budget that holds the
        // experts but not the free places keeps them as before: the swaps would lose their places)
        xolotl::log::info("xolotl", "FileExpertSource: RAM budget %.2f GiB holds the %.2f GiB of experts the GPU cache does "
                             "not hold; the prompt path's lend region takes the rest of it",
                     (double) budget_bytes / 1073741824.0, (double) bytes / 1073741824.0);
        lend_cap = lend_room;
    } else if (budgeted) {
        std::vector<uint64_t> ranked(offsets.size(), kNoComplement);
        uint64_t at = 0;
        int64_t held = 0;
        // The places have to fit in the RAM the budget may reach: pack the experts to the budget, but never past what
        // leaves the places room beside it.  A budget with room to spare beside it keeps its experts whole.  A forced
        // budget may reach into the total RAM, not only the free reading.
        uint64_t max_spare_blob = 0;
        for (const auto& [b, n] : spare_sizes) max_spare_blob = std::max(max_spare_blob, stride(b));
        const uint64_t pack_room = (forced_budget || synthesized_budget) ? budget_room : ram_tier_room(budget_physical, headroom_bytes, pin);
        const uint64_t pack_bytes = ram_tier_pack_bytes(budget_bytes, pack_room, spare_bytes, max_spare_blob);
        if (rank != nullptr)
            for (const auto& pr : *rank) {
                if (pr.first < 0 || pr.second < 0 || pr.first >= n_layers_ || pr.second >= n_expert_) continue;
                const size_t i = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                if (offsets[i] == kNoComplement || ranked[i] != kNoComplement) continue;   // on a GPU, or twice
                const uint64_t b = size_at(pr.first, pr.second);
                if (b > pack_bytes - at) continue;
                ranked[i] = at;
                at += b;
                ++held;
            }
        if ((what_fits || synthesized_budget) && held == 0) {
            if (!allow_empty) {   // nothing to keep - the caller's plain mmap fallback, not an empty copy
                err = "FileExpertSource: the RAM has no room for any expert of the complement";
                return false;
            }
            xolotl::log::info("xolotl", "FileExpertSource: the complement starts empty for a later top-up");
        }
        xolotl::log::info("xolotl", "FileExpertSource: RAM budget %.2f GiB: %lld of the %.2f GiB of experts the GPU cache does "
                             "not hold, by profile rank; the rest are read from the files",
                     (double) budget_bytes / 1073741824.0, (long long) held, (double) bytes / 1073741824.0);
        offsets.swap(ranked);
        bytes = at;
        lend_from_slot = -1;
    }

    const bool lend = lend_from_slot >= 0 && lend_from_slot < n_slots;
    uint64_t budget = std::numeric_limits<uint64_t>::max();
    if (bytes > 0 || lend) {
        // with a budget, the reading it was sized from - a second reading a few MB lower (the engine's own allocations,
        // the file cache) could fail a budget the first one had clamped.  (A budget that leaves experts to the files turns
        // `lend` off.)
        uint64_t physical = budget_physical;
        if (physical == 0 && !available_memory_bytes(physical, pin)) {
            err = "FileExpertSource: cannot determine available RAM for the resident-memory safety check";
            return false;
        }
        budget = std::min(synthesized_budget ? budget_room : ram_tier_room(physical, headroom_bytes, pin), lend_cap);
        if (forced_budget) {
            // a forced --resident-budget-gib may reach into the RAM the machine has in total, not only what is free now
            xolotl::platform::HostMemory hm;
            const bool have_hm = xolotl::platform::host_available_memory(hm);
            const uint64_t total = xolotl::platform::total_physical_memory();
            const uint64_t cgroup = have_hm ? hm.cgroup_limit : ~0ull;
            const uint64_t phys_total = std::min(total > 0 ? total : physical, cgroup);
            budget = std::max(budget, std::min(ram_tier_room(phys_total, headroom_bytes, pin), lend_cap));
            if (bytes > budget) {
                xolotl::log::warn("xolotl", "FileExpertSource: proceeding with forced resident complement %.2f GiB over "
                                     "estimated total-room %.2f GiB",
                             (double) bytes / 1073741824.0, (double) budget / 1073741824.0);
                budget = bytes;
            }
        }
        const uint64_t required_spares = (budget_bytes == 0 || synthesized_budget) ? spare_bytes : 0;
        if (bytes > budget || required_spares > budget - bytes) {
            char message[320];
            std::snprintf(message, sizeof message,
                          "FileExpertSource: resident complement %.2f GiB and %.2f GiB of required swap places "
                          "exceed %s RAM (%.2f GiB) minus the %.0f GiB safety headroom",
                          (double) bytes / 1073741824.0, (double) required_spares / 1073741824.0,
                          pin ? "pinnable" : "available",
                          (double) physical / 1073741824.0,
                          (double) headroom_bytes / 1073741824.0);
            err = message;
            return false;
        }
    }
    // The prompt path's lend region: its slots' experts are streamed from here during a prompt and copied back into
    // their slots after it, so the ones that fit next to the free places are kept here too (from the last slot down:
    // a short prompt lends only the last few).  The rest keep the mapped-file fallback.
    int64_t keep_from = n_slots;
    int64_t quota_reserved = 0;   // prompt-lend experts left unbacked as eligible promotion victims (victim_quota)
    int64_t backed_suffix = -1;   // actual backed primaries in the suffix (quota path only; -1 = slot count)
    int64_t quota_hi = 0;         // highest reserved slot + 1 (the reclaim floor when the quota is active)
    if (lend) {
        const int64_t prompt_lo = prompt_lend_from >= 0 ? prompt_lend_from : lend_from_slot;
        const int64_t prompt_hi = prompt_lend_hi >= 0 ? prompt_lend_hi : n_slots;
        bool spares_fit = false;
        keep_from = detail::choose_resident_room(slot_bytes, bytes, budget, lend_from_slot, spare_bytes, spares_fit);
        if (keep_from < 0) keep_from = n_slots;
        std::vector<char> reserved(primary_gpu_pairs.size(), 0);
        if (victim_quota != nullptr && keep_from < n_slots) {
            // Reserve before charging: select from the first keep_from, drop the reserved slots from the
            // charge and re-choose, so the freed bytes back more of the suffix; then select finally.
            std::vector<char> pre(primary_gpu_pairs.size(), 0);
            detail::select_victim_reserve(primary_gpu_pairs, pair_slot, *victim_quota,
                                          std::max(keep_from, prompt_lo), prompt_hi, pre);
            bool any_pre = false;
            for (char r : pre) any_pre = any_pre || r;
            if (any_pre) {
                std::vector<uint64_t> charged = slot_bytes;
                for (size_t i = 0; i < pre.size(); ++i)
                    if (pre[i] && pair_slot[i] >= 0 && pair_slot[i] < (int64_t) charged.size())
                        charged[(size_t) pair_slot[i]] = 0;
                bool spares_fit2 = false;
                const int64_t keep2 = detail::choose_resident_room(charged, bytes, budget, lend_from_slot,
                                                                   spare_bytes, spares_fit2);
                if (keep2 >= 0) keep_from = keep2;
            }
            quota_reserved = detail::select_victim_reserve(primary_gpu_pairs, pair_slot, *victim_quota,
                                                           std::max(keep_from, prompt_lo), prompt_hi, reserved);
            if (quota_reserved > 0)
                xolotl::log::info("xolotl", "FileExpertSource: victim quota leaves %lld prompt-lend experts "
                                             "unbacked as eligible promotion victims",
                                  (long long) quota_reserved);
        }
        if (keep_from < n_slots) {
            std::vector<std::pair<int32_t, int32_t>> core;
            core.reserve(primary_gpu_pairs.size());
            if (victim_quota != nullptr) backed_suffix = 0;
            if (victim_quota != nullptr)
                complement_reserved_.assign((size_t) n_layers_ * (size_t) n_expert_, 0);
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i) {
                if (reserved[i]) {
                    quota_hi = std::max(quota_hi, (int64_t) pair_slot[i] + 1);
                    complement_reserved_[(size_t) primary_gpu_pairs[i].first * (size_t) n_expert_ +
                                         primary_gpu_pairs[i].second] = 1;
                }
                if (pair_slot[i] < keep_from || reserved[i]) core.push_back(primary_gpu_pairs[i]);
                else if (backed_suffix >= 0) ++backed_suffix;
            }
            if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_strides, core,
                                                    additional_gpu_pairs, offsets, bytes, err, plan_expert_strides)) return false;
        }
    }

    const uint64_t spare_at = bytes;
    if (bytes == 0 || bytes + spare_bytes > budget) {   // no room: an evicted expert has nowhere to go
        if (spares_want_ > 0 && bytes > 0)
            xolotl::log::warn("xolotl", "FileExpertSource: the adaptive swaps have no free place: the %.2f GiB of experts "
                                        "leave no room in the RAM budget for the %.2f GiB of places",
                         (double) bytes / 1073741824.0, (double) spare_bytes / 1073741824.0);
        spare_sizes.clear();
    } else bytes += spare_bytes;

    // The experts the GPU cache was filled from sit in the file cache and the mapping; give them back first, so the
    // arena below does not have to reclaim them while the drive is being read.
    if (bytes > 0) {
        (void) xolotl::platform::drop_mapped_view(base_, mapped_bytes_, 0, mapped_bytes_);
        xolotl::platform::advise_dontneed(fd_, file_off_, mapped_bytes_);
    }

    // The copy is allocated here and given its pages by the reads that fill it; it is pinned once they have landed
    // (pin_landed_complement), so the RAM it holds grows with the pass instead of being held for the whole of it.
    RamAllocation allocation;
    void* arena = nullptr;
    const uint8_t* host = nullptr;
    bool register_arena = false;   ///< ordinary memory registered with the driver after its reads
    std::string note;
    // One alignment for both arena paths, so one call releases it whichever way it was chosen.
    constexpr size_t kArenaAlign = 2ull << 20;
    auto release = [&]() {   // nothing is pinned or locked before the reads
        if (arena == nullptr) return;
        if (allocation.data()) allocation.reset();
        else xolotl::platform::free_aligned(arena);
        arena = nullptr;
    };
    if (bytes > 0) {
        xolotl::log::info("xolotl", "FileExpertSource: allocating %.2f GiB %s cache complement",
                     (double) bytes / 1073741824.0, pin ? "page-locked" : "pageable resident");
        if (pin) {
            // Allocation-backed pins need no portable registration. Ordinary spans are registered after the read.
            const bool huge = !pin_reaches_cma(bytes);
            if (!huge)
                xolotl::log::info("xolotl", "FileExpertSource: the complement reaches into the CMA pageblocks: base "
                                            "pages, so its pin moves no huge page");
            if (allocation.allocate(bytes, true, huge, complement_all_devices_)) arena = allocation.data();
            if (arena != nullptr) {
                register_arena = true;
            } else {
                note = "no aligned memory for registration";
            }
        }
        if (arena == nullptr) {
            arena = xolotl::platform::alloc_aligned((size_t) bytes, kArenaAlign);
            if (arena == nullptr) {
                err = "FileExpertSource: pageable resident complement allocation failed";
                return false;
            }
        }
        host = (const uint8_t*) arena;
    }

    const double alloc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - pin_t0).count();
    for (int64_t layer = 0; layer < n_layers_; ++layer)
        for (int64_t expert = 0; expert < n_expert_; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
            if (offsets[index] == kNoComplement) continue;
            const uint64_t blob_bytes = blob_bytes_at(layer, expert);
            if (offsets[index] > bytes || blob_bytes > bytes - offsets[index] || mapped_blob(layer, expert) == nullptr) {
                err = "FileExpertSource: invalid blob bounds while building the cache complement";
                release();
                return false;
            }
        }
    std::vector<uint64_t> bounds;   // where a registration the driver refuses whole may be cut: blob starts
    if (register_arena && !allocation.allocation_pinned()) {
        std::vector<uint64_t> starts;
        for (uint64_t off : offsets) if (off != kNoComplement) starts.push_back(off);
        uint64_t at = spare_at;
        for (const auto& [blob, count] : spare_sizes)
            for (int64_t i = 0; i < count; ++i, at += stride(blob)) starts.push_back(at);
        bounds = ram_pin_slices(std::move(starts), ram_padded(bytes), alignment, 1ull << 30);
    }
    // Experts are read straight into the arena with unbuffered reads, so the file cache neither copies them nor
    // evicts anything; ranges that are not block-aligned, or a file system without unbuffered reads, take the mapped copy.
    // Every placed expert counts its bytes — the copy lands beside the card's own copy of the same range; experts left
    // on the file are not placed at all.
    const int load_file = fd_ >= 0 ? load_plan.file_fd(fd_) : load_plan.file(path_);   // the path when the descriptor did not open
    uint64_t read_bytes = 0;
    for (int64_t layer = 0; layer < n_layers_; ++layer)
        for (int64_t expert = 0; expert < n_expert_; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
            if (offsets[index] == kNoComplement) continue;
            LoadItem it;
            it.file = load_file;
            it.off = file_off_ + blob_off_at(layer, expert);
            it.bytes = blob_bytes_at(layer, expert);
            it.host = (uint8_t*) host + offsets[index];
            it.count = it.bytes;
            read_bytes += it.bytes;
            load_plan.add(it);
        }
    pending_complement_ = PendingComplement{0, false, note, pin, pin_t0, alloc_s, read_bytes, lend, n_slots,
                                            lend_from_slot, additional_gpu_pairs.size(), arena != nullptr && pin,
                                            register_arena, std::move(bounds)};
    load_plan.after_reads([this](std::string&) { pin_landed_complement(); return true; });
    complement_arena_ = arena;
    complement_allocation_ = std::move(allocation);
    complement_host_ = host;
    complement_device_ = nullptr;
    complement_slice_at_.clear();
    complement_slice_dev_.clear();
    complement_bytes_ = bytes;
    complement_offsets_ = std::move(offsets);
    complement_pinned_ = false;
    complement_pin_limit_ = 0;
    complement_partial_ = false;
    complement_locked_ = 0;
    complement_lock_off_ = 0;
    complement_lent_slots_ = lend ? (backed_suffix >= 0 ? backed_suffix : n_slots - keep_from) : 0;
    complement_quota_reserved_ = quota_reserved;
    complement_quota_hi_ = quota_hi;
    complement_backed_top_ = quota_reserved > 0 ? n_slots - quota_hi : complement_lent_slots_;
    spare_free_.clear();
    spare_cap_.clear();
    {
        uint64_t at = spare_at;
        for (const auto& [b, n] : spare_sizes)
            for (int64_t i = 0; i < n; ++i, at += stride(b)) spare_free_.emplace_back(at, b);
        if (!spare_sizes.empty())
            xolotl::log::info("xolotl", "FileExpertSource: %lld free places for the adaptive swaps (%zu blob sizes, %.0f MiB)",
                         (long long) spare_free_.size(), spare_sizes.size(), (double) (at - spare_at) / 1048576.0);
    }
    complement_ready_ = true;
    return true;
}

void FileExpertSource::pin_landed_complement() {
    PendingComplement& pc = pending_complement_;
    if (!pc.pin_after_reads) return;
    pc.pin_after_reads = false;
    void* arena = complement_arena_;
    const uint64_t bytes = complement_bytes_;
    const uint8_t* device = nullptr;
    uint64_t partial_pin = 0, locked = 0, lock_off = 0;
    std::vector<uint64_t> slice_at;
    std::vector<const uint8_t*> slice_dev;
    std::string& note = pc.note;
    const auto reg_t0 = std::chrono::steady_clock::now();
    if (pc.register_arena) {
        RamPin rp = pin_ram(complement_allocation_, pc.bounds, /*mapped=*/true, &device);
        if (rp.allocation_backed) {
            partial_pin = bytes;
            note = "CUDA-pinned through host VMM";
        } else {
            partial_pin = std::min(bytes, rp.registered_bytes);
            lock_off = rp.lock_off;
            locked = rp.locked_bytes;
            slice_at = std::move(rp.slice_starts);
            slice_dev = std::move(rp.slice_devices);
            if (rp.sliced || rp.capped) {
                note = "registered " + std::to_string(partial_pin >> 20) + " MiB in " +
                       std::to_string(slice_at.size()) + " ranges";
                if (rp.capped) note += "; " + rp.cap_why;
                if (!rp.refused.empty()) note += "; CUDA registration refused (" + rp.refused + ")";
            } else if (device != nullptr) {
                note = "page-locked and mapped";
            } else {
                note = "page-locking refused (" + rp.refused + ")";
            }
            if (!rp.lock_note.empty()) note += "; " + rp.lock_note;
        }
    } else {
        // no memory the driver could register: the copy is locked in the working set instead
        const xolotl::platform::LockResult lr = xolotl::platform::lock_resident((uint8_t*) arena, bytes);
        locked = lr.locked_bytes;
        note += (note.empty() ? "" : "; ") + lr.note;
    }
    pc.register_arena = false;
    pc.reg_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - reg_t0).count();
    complement_device_ = device;
    complement_slice_at_ = std::move(slice_at);
    complement_slice_dev_ = std::move(slice_dev);
    complement_pinned_ = partial_pin > 0 && bytes > 0;
    complement_pin_limit_ = partial_pin;
    complement_partial_ = partial_pin > 0;
    complement_locked_ = locked;
    complement_lock_off_ = lock_off;
}

uint64_t FileExpertSource::pin_pending() const {
    const PendingComplement& pc = pending_complement_;
    return pc.pin_after_reads && pc.register_arena && !complement_allocation_.allocation_pinned()
               ? complement_allocation_.capacity() : 0;
}

void FileExpertSource::release_complement() {
    if (complement_arena_ == nullptr) return;
    if (complement_allocation_.allocation_pinned()) complement_allocation_.reset();
    else if (pending_complement_.pinned_ok) (void) cudaFreeHost(complement_arena_);
    else {
        if (complement_pin_limit_ > 0) {   // registered after the reads
            if (complement_slice_at_.empty()) (void) cudaHostUnregister(complement_arena_);
            else for (uint64_t off : complement_slice_at_) (void) cudaHostUnregister((uint8_t*) complement_arena_ + off);
        }
        if (complement_locked_ > 0) xolotl::platform::unlock_resident((uint8_t*) complement_arena_ + complement_lock_off_, complement_locked_);
        if (complement_allocation_.data()) complement_allocation_.reset();
        else xolotl::platform::free_aligned(complement_arena_);
    }
    complement_arena_ = nullptr;
    complement_host_ = nullptr;
    complement_ready_ = false;
}

bool FileExpertSource::finish_complement(bool unbuffered, std::string& err) {
    err.clear();
    const PendingComplement& pc = pending_complement_;
    const std::string& note = pc.note;
    const bool pin = pc.pin;
    const bool lend = pc.lend;
    const int64_t n_slots = pc.n_slots, lend_from_slot = pc.lend_from_slot;
    if (!unbuffered) xolotl::platform::advise_dontneed(fd_, file_off_, mapped_bytes_);
    xolotl::log::info("xolotl", "FileExpertSource: cache complement: allocation %.1f s, registration %.1f s, %.2f GB read in "
                 "the start's pass (%s)", pc.alloc_s, pc.reg_s, (double) pc.read_bytes / 1e9, unbuffered ? "unbuffered" : "buffered");
    // The GPU cache's experts are not in the complement: refilling a lent slot reads them through the view again.
    xolotl::platform::ram_guard_reclaim_view(base_, mapped_bytes_);
    xolotl::log::info("xolotl", "FileExpertSource: %s cache complement ready: resident %.2f GiB, pinned %.2f GiB in %.0f s%s%s",
                 complement_pinned_ ? "mapped pinned" : pin ? "locked resident" : "pageable resident",
                 (double) resident_bytes() / 1073741824.0, (double) pinned_bytes() / 1073741824.0,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - pc.pin_t0).count(),
                 note.empty() ? "" : "; ", note.c_str());
    if (lend) {
        std::string why;
        if (complement_lent_slots_ < n_slots - lend_from_slot)
            why = complement_quota_reserved_ > 0
                      ? " (the others are read from the file when lent; " +
                            std::to_string(complement_quota_reserved_) + " left unbacked by the victim quota)"
                      : " (the others are read from the file when lent: not enough RAM for them)";
        xolotl::log::info("xolotl", "FileExpertSource: %lld of the prompt path's %lld lendable slots keep their experts in RAM "
                             "too%s", (long long) complement_lent_slots_, (long long) (n_slots - lend_from_slot),
                          why.c_str());
    }
    if (pc.additional_gpu > 0) {
        xolotl::log::info("xolotl", "FileExpertSource: %zu experts held only by another GPU are not kept here (read from the "
                             "file when needed)",
                     pc.additional_gpu);
    }
    return true;
}

void FileExpertSource::repin_join() {
    for (auto& t : pin_threads_) t.join();
    pin_threads_.clear();
}

// Each range registered by itself: the whole arena (as loaded), or the ranges of an earlier WAKE.
void FileExpertSource::unregister_complement() {
    if (complement_allocation_.allocation_pinned()) return;
    if (complement_arena_ == nullptr) return;
    if (pin_units_.size() >= 2 && pin_state_) {
        for (size_t i = 0; i + 1 < pin_units_.size(); ++i)
            if (pin_state_[i].load(std::memory_order_acquire) == 1)
                (void) cudaHostUnregister((uint8_t*) complement_arena_ + pin_units_[i]);
        (void) cudaGetLastError();
        return;
    }
    if (unpinned_) return;
    if (!complement_slice_at_.empty()) {
        for (uint64_t off : complement_slice_at_) (void) cudaHostUnregister((uint8_t*) complement_arena_ + off);
    } else {
        (void) cudaHostUnregister(complement_arena_);
    }
    (void) cudaGetLastError();
}

bool FileExpertSource::unpin_complement(std::string& err) {
    if (complement_allocation_.allocation_pinned()) {
        err = "host VMM keeps the expert RAM pinned";
        return false;
    }
    if (unpinned_) {
        repin_join();
        unregister_complement();
        pin_units_.clear();
        pin_state_.reset();
        return true;
    }
    if (!complement_ready_ || complement_arena_ == nullptr || !complement_partial_ ||
        complement_pin_limit_ != complement_bytes_ || complement_device_ == nullptr ||
        complement_device_ != complement_host_) {
        err = "the RAM copy is not one registered range read at its host addresses";
        return false;
    }
    for (size_t i = 0; i < complement_slice_at_.size(); ++i)
        if (complement_slice_dev_[i] != complement_host_ + complement_slice_at_[i]) {
            err = "the RAM copy is not registered at its host addresses";
            return false;
        }
    repin_join();
    unregister_complement();
    unpinned_ = true;
    pin_units_.clear();   // laid out again at the next WAKE (adaptive swaps may have moved blobs since)
    pin_state_.reset();
    return true;
}

void FileExpertSource::repin_start(int threads) {
    if (!unpinned_ || !pin_threads_.empty() || complement_arena_ == nullptr || complement_bytes_ == 0) return;
    // A failed wake may still have had outstanding peer copies. A later retry runs after those copies are done.
    if (pin_state_) {
        unregister_complement();
        pin_state_.reset();
        pin_units_.clear();
    }
    if (pin_units_.empty()) {
        // the ranges end where a blob starts on a page boundary, about 1 GiB apart (a blob never spans two ranges,
        // so every copy from one stays a copy from registered memory); the last one ends where the load registered
        const uint64_t page = std::max<uint64_t>(1, platform::system_page_size());
        constexpr uint64_t kUnit = 1ull << 30, kHuge = 2ull << 20;
        const uint64_t end_align = std::max<uint64_t>(kHuge, page);
        if (complement_bytes_ > std::numeric_limits<uint64_t>::max() - (end_align - 1)) return;
        const uint64_t end = (complement_bytes_ + end_align - 1) / end_align * end_align;
        std::vector<uint64_t> starts;
        for (uint64_t off : complement_offsets_)
            if (off != kNoComplement && off < complement_bytes_ && off % page == 0) starts.push_back(off);
        std::sort(starts.begin(), starts.end());
        pin_units_.push_back(0);
        for (uint64_t s : starts)
            if (s >= pin_units_.back() + kUnit) pin_units_.push_back(s);
        pin_units_.push_back(end);
    }
    const size_t n = pin_units_.size() - 1;
    pin_state_.reset(new std::atomic<int>[n]);
    for (size_t i = 0; i < n; ++i) pin_state_[i].store(0);
    pin_next_.store(0);
    for (int t = 0; t < std::max(1, threads); ++t)
        pin_threads_.emplace_back([this, n] {
            for (;;) {
                const size_t i = pin_next_.fetch_add(1);
                if (i >= n) return;
                const cudaError_t e = cudaHostRegister((uint8_t*) complement_arena_ + pin_units_[i],
                                                       (size_t) (pin_units_[i + 1] - pin_units_[i]),
                                                       cudaHostRegisterPortable | cudaHostRegisterMapped);
                if (e != cudaSuccess) (void) cudaGetLastError();
                pin_state_[i].store(e == cudaSuccess ? 1 : 2, std::memory_order_release);
            }
        });
}

bool FileExpertSource::repin_wait(const void* p, uint64_t n) const {
    if (!unpinned_) return true;
    const uint8_t* base = (const uint8_t*) complement_arena_;
    const uint8_t* q = (const uint8_t*) p;
    if (q < base || q >= base + complement_bytes_) return true;   // not in the copy (a RAM home)
    if (!pin_state_ || pin_units_.size() < 2) return false;
    const uint64_t lo = (uint64_t) (q - base), hi = std::min<uint64_t>(lo + n, pin_units_.back());
    size_t i = (size_t) (std::upper_bound(pin_units_.begin(), pin_units_.end(), lo) - pin_units_.begin()) - 1;
    for (; i + 1 < pin_units_.size() && pin_units_[i] < hi; ++i) {
        int s;
        while ((s = pin_state_[i].load(std::memory_order_acquire)) == 0) std::this_thread::yield();
        if (s != 1) return false;
    }
    return true;
}

bool FileExpertSource::repin_finish(std::string& err) {
    if (!unpinned_) return true;
    repin_join();
    if (!pin_state_ || pin_units_.size() < 2) { err = "the RAM copy was not registered again"; return false; }
    for (size_t i = 0; i + 1 < pin_units_.size(); ++i)
        if (pin_state_[i].load(std::memory_order_acquire) != 1) {
            // Other cards may still be copying registered ranges. Retain them for unpin, close or a later retry.
            err = "the driver refused to register the RAM copy again";
            return false;
        }
    unpinned_ = false;
    return true;
}

}  // namespace xolotl::core
