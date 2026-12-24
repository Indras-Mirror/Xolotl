#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "xolotl/kernels/cpu/expert_layout.hpp"
#include "context.hpp"

namespace xolotl::models::qwen4exp::generate {

int resident_load(Context& context) {
    auto& o = *context.o;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& profile = *context.profile;
    auto& expert_total_bytes = *context.expert_total_bytes;
    auto& ss = *context.ss;
    auto& stages = *context.stages;
    auto& profile_all = *context.profile_all;
    auto& src = *context.src;
    auto& srcp = *context.srcp;
    auto& auto_resident_bytes = *context.auto_resident_bytes;
    auto& xcache = *context.xcache;
    auto& kv_tail_slots = *context.kv_tail_slots;
    auto& cache_fill_bytes = *context.cache_fill_bytes;
    auto& peer = *context.peer;
    auto& measure_pinned_share = context.measure_pinned_share;
    auto& lend_pct_for_share = context.lend_pct_for_share;
    auto& auto_lend_pct = *context.auto_lend_pct;
    auto& kMaxAutoChunk = *context.kMaxAutoChunk;
    auto& auto_ceiling = *context.auto_ceiling;
    auto& adapt_fast_on = *context.adapt_fast_on;
    auto& lend_from = *context.lend_from;
    auto& stage_held = *context.stage_held;
    auto& peer_only = *context.peer_only;
    auto& peer_only_bytes = *context.peer_only_bytes;

    // ---- the resident RAM mode (--resident-experts / --resident-cpu-experts): copy as many experts outside the GPU
    // cache into RAM as fit.  Decode, prompts and adaptive swaps can read the rest from the file.  Built here,
    // after the prompt path's lend plan is known: the slots it may lend (the cache's last ones) have their experts
    // streamed during a prompt and copied back after it, so those are kept in RAM too as far as RAM allows.  The
    // bytes are the file's bytes and the placement is the same, so the answers are the plain mmap mode's; the
    // share-of-pinned figure above (which sizes the prompt path) is left as the mmap mode's for the same reason.
    if (o.resident_cpu_experts) {
        // the RAM copy is sized from the available RAM: without a reading the experts would silently stay in the file
        if (xolotl::platform::HostMemory hm; !xolotl::platform::host_available_memory(hm))
            return fatal_start_error(
                "cannot determine the available RAM (no MemAvailable in /proc/meminfo, or a malformed cgroup memory "
                "limit or memory.stat), which the resident RAM mode (--resident-experts) sizes its copy of the "
                "experts from");
        // --peer-exclusive: peer swaps take places too (an evicted peer expert goes to one)
        if (adapt_fast_on)
            src.set_spares(o.peer_exclusive ? o.adapt_swaps * kSatBoost + std::max(o.peer_adapt_swaps, o.adapt_swaps)
                                            : o.adapt_swaps * kSatBoost);
        // the copy leaves the reserve free (or the legacy headroom, when larger), and the driver's tracking of the
        // buffers whose RAM is held for them
        const uint64_t reserve = xolotl::core::plan_reserve(xolotl::platform::ram_reserve());
        uint64_t resident_headroom =
            std::max(o.resident_headroom, reserve) + xolotl::core::pin_tracking_bytes(xolotl::core::host_plan_bytes());
        // the adaptive swaps' exchange buffers, before the copy reads the free memory
        if (o.adapt_every > 0 && o.adapt_swaps > 0 && !adapt_fast_on &&
            !src.reserve_exchanges(std::min<int64_t>(o.adapt_swaps, 96), err)) {
            xolotl::log::error("xolotl", "CPU expert residency: %s", err.c_str());
            return 1;
        }
        // The experts no GPU tier holds, and the RAM there is for them: when the copy cannot hold them all, the rest
        // are read from the file through the OS file cache, which keeps its floor free beside the reserve.  Every
        // host buffer the engine takes later is allocated or held by now, so the copy takes what is above that, less
        // the driver's tracking of its own pages.
        src.set_file_cache(*context.file_cache);
        {
            const uint64_t gpu_held = std::min(expert_total_bytes, cache_fill_bytes + peer_only_bytes);
            const uint64_t complement = expert_total_bytes - gpu_held;
            xolotl::platform::HostMemory hm;
            const bool have_hm = xolotl::platform::host_available_memory(hm);
            const uint64_t avail = have_hm ? (o.resident_pin ? hm.pinnable : hm.available) : 0;
            const uint64_t total = xolotl::platform::total_physical_memory();
            const uint64_t cgroup = have_hm ? hm.cgroup_limit : ~0ull;
            const uint64_t physical = std::min(total > 0 ? total : avail, cgroup);
            uint64_t cache_keep =
                xolotl::core::file_cache_keep(avail, resident_headroom, o.resident_pin, complement, *context.file_cache);
            if (o.resident_pin) cache_keep = xolotl::core::pinned_cache_keep(cache_keep, hm.available - hm.pinnable);
            resident_headroom += cache_keep;
            const uint64_t room_avail = xolotl::core::ram_tier_room(avail, resident_headroom, o.resident_pin);
            const uint64_t room_total = xolotl::core::ram_tier_room(physical, resident_headroom, o.resident_pin);
            const uint64_t requested = o.resident_budget > 0 ? std::min(o.resident_budget, complement) : 0;
            const uint64_t copy = o.resident_budget > 0 ? requested : std::min({auto_resident_bytes, complement, room_avail});
            const uint64_t file_bytes = complement - std::min(copy, room_total);
            if (o.resident_budget > 0 && requested > room_avail) {
                constexpr double kGiB = 1073741824.0;
                xolotl::log::warn("xolotl generate", "--resident-budget-gib %s exceeds available-room estimate %s (%.1f GiB "
                                     "available, %.1f GiB reserve/cache/driver overhead); total-room cap %s",
                             gib_text(o.resident_budget).c_str(), gib_text(room_avail).c_str(), (double) avail / kGiB,
                             (double) (avail > room_avail ? avail - room_avail : 0) / kGiB,
                             gib_text(room_total).c_str());
            }
            if (avail > 0) {
                constexpr double kGiB = 1073741824.0;
                xolotl::log::info("xolotl generate", "RAM floor %.1f GiB (%.1f file cache) of %.1f GiB free, %.1f GiB "
                                     "experts on SSD, RAM copy target %.1f GiB",
                                  (double) (avail - room_avail) / kGiB, (double) cache_keep / kGiB, (double) avail / kGiB,
                                  (double) file_bytes / kGiB, (double) copy / kGiB);
            }
        }
        std::vector<std::pair<int32_t, int32_t>> gpu_only = peer_only;
        gpu_only.insert(gpu_only.end(), stage_held.begin(), stage_held.end());
        const auto& rank = stages.empty() ? profile : profile_all;
        // Only split stages read FileExpertSource device aliases from another card; single/peer read from the main card.
        src.set_complement_all_devices(!stages.empty());
        if (o.serve) xolotl::platform::stop_memory_watchdog();
        // Peer-exclusive victim quota (see #2339): per layer, reserve eligible eviction victims the prompt
        // backing may not consume, so peer promotions keep a cold, unbacked victim available in each layer.
        std::vector<int64_t> victim_quota;
        const std::vector<int64_t>* victim_quota_ptr = nullptr;
        int64_t prompt_lend_from = -1, prompt_lend_hi = -1;
        if (o.peer_exclusive && adapt_fast_on && stages.empty() && o.prefill_auto_fit && lend_from >= 0) {
            prompt_lend_from = lend_from;
            // Live elastic-KV reclaim unmaps whole tail segments and can overshoot the planned tail;
            // keep quota candidates a margin below the planned boundary.
            constexpr int64_t kKvTailMarginSlots = 64;
            prompt_lend_hi = kv_tail_slots > 0
                                 ? std::max<int64_t>(lend_from, xcache.full_slots() - kv_tail_slots - kKvTailMarginSlots)
                                 : xcache.full_slots();
            victim_quota.assign((size_t) g.n_layers, 0);
            std::vector<int64_t> peer_only_l((size_t) g.n_layers, 0), prompt_prim((size_t) g.n_layers, 0);
            const auto& lay = xolotl::kernels::cpu::expert_layout();
            bool uniform_capacity = true;
            for (int32_t layer = 0; layer < g.n_layers; ++layer)
                uniform_capacity = uniform_capacity && !lay.has_per_expert(layer);
            for (const auto& pr : peer_only)
                if (pr.first >= 0 && pr.first < g.n_layers) ++peer_only_l[(size_t) pr.first];
            for (int32_t layer = 0; layer < g.n_layers; ++layer)
                for (int32_t e = 0; e < g.n_expert; ++e) {
                    const int64_t slot = xcache.slot_of(layer, e);
                    if (slot >= prompt_lend_from && slot < prompt_lend_hi) ++prompt_prim[(size_t) layer];
                }
            for (int32_t layer = 0; layer < g.n_layers; ++layer) {
                // A saturated round attempts 4*adapt_swaps promotions in total; reserving adapt_swaps/4 per
                // layer covers the demand concentrated in hot layers, bounded by the peer population and
                // the prompt-region primaries the layer can supply.
                victim_quota[(size_t) layer] =
                    std::min({(int64_t) o.adapt_swaps / 4, peer_only_l[(size_t) layer],
                              prompt_prim[(size_t) layer]});
            }
            // Variable-capacity (per-expert-sized) layers: a reserved slot may be too small for the
            // incoming expert, so the reserve validity is unproven there; stay quota-free.
            if (uniform_capacity) victim_quota_ptr = &victim_quota;
        }
        bool resident_ok = src.plan_cache_complement(*context.reads, xcache, err, o.resident_pin, gpu_only, lend_from,
                                                     resident_headroom, o.resident_budget, &rank,
                                                     false, o.gpus.mode != xolotl::program::GpuMode::One,
                                                     victim_quota_ptr, prompt_lend_from, prompt_lend_hi);
        std::string whole_err;
        if (!resident_ok && o.resident_soft) {
            whole_err = err;
            resident_ok = src.plan_cache_complement(*context.reads, xcache, err, o.resident_pin, gpu_only, -1, resident_headroom,
                                                    xolotl::core::FileExpertSource::kResidentWhatFits, &rank, o.serve);
            if (resident_ok) {
                xolotl::log::warn("xolotl generate", "the whole complement does not fit in RAM (%s); the hottest %.2f GiB "
                                     "are kept in RAM", whole_err.c_str(), (double) src.resident_bytes() / 1073741824.0);
            }
            else
                err = whole_err + "; " + err;
        }
        if (o.serve) xolotl::platform::start_memory_watchdog(o.resident_budget > 0 ? 0 : (1ull << 30));
        if (resident_ok && o.prefill_auto_fit && lend_from >= 0) {
            // A lent slot whose expert the complement holds is refilled from RAM; the others are read from the file.
            // Allow the backed slots plus a fixed amount of file reading per prompt.  Those reads are evictable page
            // cache that the refill passes through once, so two chunks' worth are funded; the read-time cap
            // (kMaxAutoChunk) bounds the chunk, so the ceiling stops there too.
            const int64_t allow = std::max<int64_t>(0, src.resident_lent_slots() - kv_tail_slots) +
                                  (int64_t) (2 * xolotl::platform::kPromptFileReadBytes / std::max<uint64_t>(1, xolotl::kernels::cpu::expert_layout().max_blob));
            const auto funded = [&](int64_t t) { return serve_loans::lend_slots(xcache, g, ss, t) <= allow; };
            const int64_t cap = std::min<int64_t>(auto_ceiling, kMaxAutoChunk);
            int64_t chunk_cap = engine_local::biggest_chunk(cap, funded);
            const int64_t up = (cap + 255) / 256 * 256;   // the grid step above the ceiling, when the slots fund it
            if (up > cap && funded(up)) chunk_cap = up;
            auto_ceiling = std::max<int64_t>(8192, chunk_cap);
        }
        if (resident_ok) {
            // the copy is registered with the driver once the pass has filled it, and what it pinned then sizes the loans
            context.after->push_back([&](std::string& e) {
                if (!src.finish_complement(context.loader->unbuffered(), e)) return false;
                if (o.serve) xolotl::platform::watch_resident_ram(true, src.resident_bytes());
                xolotl::log::info("xolotl generate", "resident RAM mode: %.2f GiB of experts in RAM (%s), %lld in the GPU "
                                     "cache; adaptive swaps %s",
                             (double) src.resident_bytes() / 1073741824.0,
                             src.complement_pinned() ? "page-locked" : src.locked_bytes() > 0 ? "locked" : "pageable",
                             (long long) xcache.resident(),
                             o.adapt_every > 0 && o.adapt_swaps > 0 ? "on" : "off");
                measure_pinned_share();   // the loans sized from here on see the pinned complement
                auto_lend_pct = lend_pct_for_share();
                if (o.prefill_auto)
                    xolotl::log::info("xolotl generate", "prompt path lends at most %lld%% of the cache (%.0f%% of the expert "
                                         "bytes pinned)", (long long) auto_lend_pct,
                                 100.0 * xolotl::prefill::Prefill::pinned_share());
                return true;
            });
        } else if (o.resident_soft) {
            xolotl::log::warn("xolotl generate", "the resident RAM mode does not fit (%s)", err.c_str());
        } else if (o.resident_budget > 0) {
            // a RAM budget that cannot be kept is not a reason to stop - the experts it would have held are read from
            // the files like the ones outside it (pin_cache_complement leaves nothing half-built)
            xolotl::log::warn("xolotl generate", "the RAM budget (--resident-budget-gib) cannot be kept (%s)",
                         err.c_str());
        } else {
            xolotl::log::error("xolotl generate", "CPU expert residency: %s", err.c_str());
            return 1;
        }
    }
    // the peer's swaps keep their experts in RAM or on a GPU, never only in the file
    if (o.peer_exclusive && peer.valid() && srcp == &src && src.complement_ready()) peer.set_exclusive(&src);
    return prompt_split(context);
}

}
