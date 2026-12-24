// src/models/qwen4exp/serve/memory.cpp - memory operations for the persistent engine.
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "xolotl/platform/vram_backing.hpp"
#include "engine.hpp"

#include "xolotl/core/host_plan.hpp"

namespace xolotl::models::qwen4exp::serve {

// Windows: the commit WDDM charges for every GPU allocation is given back between requests, once more has been
// allocated since the last sweep
void Engine::vram_commit_sweep() {
    if (!o.release_vram_commit || !xolotl::platform::vram_backing_supported()) return;
    // the walk over the address space costs a request that comes right after the last one: only when the
    // device holds more than at the last sweep
    size_t free_b = 0, total_b = 0;
    if (xolotl::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const size_t used = total_b - free_b;
    if (used <= vram_sweep_used) return;
    vram_sweep_used = used;
    const xolotl::platform::BackingSweep sweep = xolotl::platform::release_vram_backing();
    if (sweep.released_bytes >= (64ull << 20))
        xolotl::log::info("xolotl serve", "VRAM commit: %.2f GiB more given back (%.2f GiB in all)",
                          (double) sweep.released_bytes / 1073741824.0, (double) sweep.total_released / 1073741824.0);
}

// the prompt path's loan with `live` slots: its chunk as large as fits, and the first slot it covers
int32_t Engine::loan_plan(const PfPart& p, int64_t live, int64_t& chunk) {
    auto fits = [&](int64_t c) {
        const int64_t k = part_slots(p, c);
        return k > 0 && k + 128 <= live && !(o.prefill_auto && k * 100 > auto_lend_pct * live);
    };
    // auto: the largest chunk on the start-up's 256-token grid, so a few slots lent away cost a few tokens
    // of chunk, not half of it
    int64_t c = chunk_full;
    if (o.prefill_auto && !fits(c)) {
        c = engine_local::biggest_chunk(chunk_full, fits);
        if (c == 0) c = 256;
    }
    while (c > 256 && !fits(c)) c = std::max<int64_t>(256, c / 2 / 256 * 256);
    chunk = c;
    return (int32_t) std::max<int64_t>(0, live - part_slots(p, c));
}

void Engine::relend() {   // the prompt path's loans: each part's end of the slots left; one chunk for all of them
    bool any = false;
    for (const PfPart& p : pf_parts) any = any || p.first >= 0;
    if (!any) return;
    // each loaned part's largest chunk on its own card and cache; the shared chunk is the least of them
    int64_t shared = INT64_MAX;
    for (const PfPart& p : pf_parts) {
        if (p.first < 0) continue;
        const xolotl::core::OnDevice on(p.dev);   // a stage's card (CUDA0: no switch)
        int64_t c = 0;
        loan_plan(p, p.cache->slots(), c);
        shared = std::min<int64_t>(shared, c);
    }
    for (PfPart& p : pf_parts) {
        if (p.first < 0) continue;
        const xolotl::core::OnDevice on(p.dev);
        p.first = (int32_t) std::max<int64_t>(0, p.cache->slots() - part_slots(p, shared));
        p.first_now = -1;   // laid out again at the next loan
    }
    o.prefill_chunk = shared;
}

// The resident RAM mode holds only the experts no slot holds, so an expert in a slot about to go has no RAM
// copy: it is copied from its slot into a RAM home first and read from there like the compact copy's.  Refused
// (nothing copied) when the RAM above the floor cannot take them.  `live`: the slots that stay.
bool Engine::home_given_up(int64_t live, std::string& e) {
    if (!src.complement_ready()) return true;
    // the slots the loan will overwrite keep a RAM copy too, so a prompt never costs a file read
    int64_t from = live;
    if (!pf_parts.empty() && pf_parts[0].first >= 0) {
        int64_t c = 0;
        from = std::min<int64_t>(live, loan_plan(pf_parts[0], live, c));
    }
    std::vector<std::pair<int32_t, int32_t>> give;
    std::vector<int32_t> slots;
    for (size_t i = 0; i < host_res.size(); ++i) {
        const int64_t layer = (int64_t) i / g.n_expert, ex = (int64_t) i % g.n_expert;
        if (host_res[i] >= from && !src.has_resident(layer, ex)) {
            give.emplace_back((int32_t) layer, (int32_t) ex);
            slots.push_back(host_res[i]);
        }
    }
    if (give.empty()) return true;
    std::vector<uint8_t*> dst;
    if (!src.homes_take(give, e, dst)) return false;
    for (size_t k = 0; k < give.size(); ++k) {
        const size_t bytes = (size_t) xolotl::kernels::cpu::expert_layout().blob_size(give[k].first, give[k].second);
        if (cudaMemcpyAsync(dst[k], xcache.device_slot(slots[k]), bytes, cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
            e = std::string("copying an expert to RAM failed: ") + cudaGetErrorString(cudaGetLastError());
            (void) cudaDeviceSynchronize();   // queued copies stop writing before their regions are freed
            (void) cudaGetLastError();
            src.homes_abort();
            return false;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("copying the experts to RAM failed: ") + cudaGetErrorString(cudaGetLastError());
        (void) cudaDeviceSynchronize();
        (void) cudaGetLastError();
        src.homes_abort();
        return false;
    }
    src.homes_commit();
    xolotl::log::info("xolotl serve", "VRAM: %zu experts moved from the cache to RAM (%.0f MiB held)", give.size(),
                 (double) src.homes_bytes() / 1048576.0);
    return true;
}

// `for_sleep` (SLEEP and WAKE): the cache goes to its smallest size and comes back to the same placement, with no
// request between the two, so neither --vram-elastic (any segmented cache does) nor a peer card's tier stands in
// the way
bool Engine::vram_command(const std::string& cmd, std::string& e, bool for_sleep, std::string* reply,
                          const std::function<bool(std::string&)>& before_reclaim) {
    // `VRAM` alone: the reserve the engine started with (--vram-reserve-mib)
    char* end = nullptr;
    const bool bare = cmd.find_first_not_of(' ', 4) == std::string::npos;
    const long long reserve = bare ? (long long) o.vram_reserve_mib : std::strtoll(cmd.c_str() + 4, &end, 10);
    if (!bare && (end == cmd.c_str() + 4 || reserve < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
    if (reserve < vram_floor_mib() && !for_sleep) {
        e = "VRAM: a reserve below " + std::to_string(vram_floor_mib()) + " MiB is too small for what is allocated "
            "after loading; the smallest safe value is " + std::to_string(vram_floor_mib());
        return false;
    }
    // a layer split: each card's cache and its rows of the residency table are its own, and this command walks CUDA0's
    // cache over the whole table
    if (!stages.empty()) {
        e = for_sleep ? "SLEEP and WAKE: not with a layer split (--gpu-mode split)" : "VRAM: not with a layer split (--gpu-mode split)";
        return false;
    }
    if ((!o.vram_elastic && !for_sleep) || !xcache.segmented()) {
        e = for_sleep ? "SLEEP needs a segmented expert cache (an elastic KV cache or --vram-elastic)"
                      : "VRAM needs an engine started with --vram-elastic (one NVIDIA GPU, --serve)";
        return false;
    }
    if (peer.valid() && !for_sleep) { e = "VRAM: not with a peer card (gpu-mode peer)"; return false; }
    if (!finish_loan_return(true, e)) return false;
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) { e = "VRAM: a prompt's loan is still out"; return false; }
    if (!ver.wait_commit(e)) return false;
    apply_pending(true);                     // the adaptive tier's swaps in flight land first
    if (!xq_drain()) { e = "VRAM: an adaptive swap failed"; return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("VRAM: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const auto t0 = Clock::now();
    size_t free_b = 0, total_b = 0;
    xolotl::core::gpu_mem_info(&free_b, &total_b);
    const int64_t want_free = (int64_t) reserve << 20, mapped = xcache.mapped_bytes();
    const int64_t before = xcache.slots();
    // Release homes of victim-quota-reserved experts (and occupants of reserved slots): they must stay
    // unbacked across SLEEP/WAKE and reclaim cycles, or the reserve silently converts to backed experts.
    auto release_quota_homes = [&]() {
        if (!src.complement_ready()) return;
        const int64_t quota_hi = src.quota_floor_slots();
        if (quota_hi <= 0) return;
        for (size_t j = 0; j < host_res.size(); ++j) {
            const int64_t layer = (int64_t) j / g.n_expert, ex = (int64_t) j % g.n_expert;
            if (src.quota_reserved(layer, ex) || (host_res[j] >= 0 && host_res[j] < quota_hi))
                src.home_release(layer, ex);
        }
        for (const auto& [i, slot] : vram_evicted)
            if (slot < quota_hi)
                src.home_release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
    };
    // what stays at least: the prompt path's smallest loan (256 tokens) and the 128 slots it must leave
    const int64_t floor_slots = std::min<int64_t>(xcache.full_slots(),
        128 + (pf_parts.empty() || pf_parts[0].first < 0 ? 0 : part_slots(pf_parts[0], 256)));
    std::string note;
    if ((int64_t) free_b < want_free) {
        const int64_t floor_b = xcache.bytes_of(floor_slots);
        int64_t keep = mapped - (want_free - (int64_t) free_b);
        if (keep < floor_b) {
            keep = floor_b;
            note = " (the cache keeps its smallest size: the prompt path's buffers)";
        }
        if (!home_given_up(xcache.slots_after_shrink(keep), e)) { e = "VRAM: " + e + " (nothing changed)"; return false; }
        // the homes are committed by now: whatever the shrink left or took is followed from the cache itself
        const bool shrunk = xcache.shrink(keep, e);
        const int64_t live = xcache.slots();
        for (size_t i = 0; i < host_res.size(); ++i)
            if (host_res[i] >= live) {
                vram_evicted.emplace_back((int32_t) i, host_res[i]);
                host_res[i] = xolotl::core::kNotResident;
            }
        res_upload();
        if (!shrunk) { release_quota_homes(); return false; }
    } else if (mapped < xcache.full_bytes() || !vram_evicted.empty()) {
        std::string gerr;
        if (!xcache.grow(mapped + ((int64_t) free_b - want_free), gerr)) note = " (" + gerr + ")";
        const int64_t live = xcache.slots();
        const auto& lay = xolotl::kernels::cpu::expert_layout();
        const uint64_t* soff = xcache.slot_offsets();
        auto fits_slot = [&](int32_t sl, int64_t l, int64_t ex) {
            if (soff == nullptr) return true;
            const uint64_t end = sl + 1 < xcache.full_slots() ? soff[sl + 1] : (uint64_t) xcache.full_bytes();
            return lay.blob_size(l, ex) <= end - soff[sl];
        };
        std::string ferr;
        std::vector<std::pair<int32_t, int32_t>> keep_out;
        struct Fill { int32_t slot; const uint8_t* b; int64_t bytes; int64_t pick; };
        std::vector<Fill> fills;
        std::vector<char> filled(host_res.size(), 0);   // picks queued below; host_res updates land after the sync
        for (const auto& [i, slot] : vram_evicted) {
            if (slot >= live) { keep_out.emplace_back(i, slot); continue; }
            const int64_t layer = i / g.n_expert;
            int64_t pick = (host_res[(size_t) i] < 0 && !filled[(size_t) i] &&
                            fits_slot(slot, layer, i % g.n_expert)) ? i : -1;
            // Below the victim quota's floor, only the slot's own expert may refill it: a backed
            // substitute would spend the reserve the quota exists to keep.
            if (pick < 0 && slot < src.quota_floor_slots()) { keep_out.emplace_back(i, slot); continue; }
            if (pick < 0) {   // back already (the adaptive tier): the layer's most-routed miss that fits the slot
                float best = -1.0f;
                for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                    const size_t j = (size_t) (layer * g.n_expert + ex);
                    if (host_res[j] >= 0 || filled[j] || (src.complement_ready() && !src.has_resident(layer, ex)) ||
                        !fits_slot(slot, layer, ex)) continue;
                    const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[j];
                    if (u > best) { best = u; pick = (int64_t) j; }
                }
            }
            if (pick < 0) continue;
            const uint8_t* b = srcp->blob(layer, pick % g.n_expert);
            if (b == nullptr) {
                e = "VRAM: refilling the cache failed: an expert has no RAM copy";
                release_quota_homes();
                return false;
            }
            fills.push_back({slot, b, (int64_t) lay.blob_size(layer, pick % g.n_expert), pick});
            filled[(size_t) pick] = 1;
        }
        // after a SLEEP the RAM copy is registered again in address order (WAKE): the copies follow it
        const bool repinning = src.complement_unpinned();
        if (repinning)
            std::sort(fills.begin(), fills.end(),
                      [](const Fill& x, const Fill& y) { return std::less<const uint8_t*>()(x.b, y.b); });
        for (const Fill& f : fills) {
            if (repinning && !src.repin_wait(f.b, (uint64_t) f.bytes)) {
                e = "VRAM: the RAM copy could not be registered again";
                release_quota_homes();
                return false;
            }
            if (!xcache.fill_slot_queued(f.slot, f.b, ferr, f.bytes)) {
                e = "VRAM: refilling the cache failed: " + ferr;
                release_quota_homes();
                return false;
            }
        }
        if (!xcache.sync_queued(ferr)) { e = "VRAM: " + ferr; release_quota_homes(); return false; }
        for (const Fill& f : fills) {
            host_res[(size_t) f.pick] = f.slot;
            xcache.restore(f.pick / g.n_expert, f.pick % g.n_expert, f.slot);   // the shrink retired the cache's entry
        }
        vram_evicted.swap(keep_out);
        res_upload();
        relend();
        // the slots hold the experts again: every expert in a slot below the loan has its RAM home freed (the
        // copy is the slots' now: those given up, those the loan range kept, and those the adaptive tier moved
        // back).  The loan's own slots keep theirs: a prompt overwrites them and reads those experts from RAM.
        // Quota-reserved experts (and occupants of reserved slots) release theirs here too: regrow must not
        // restore them backed, or the victim reserve is lost.
        if (src.complement_ready()) {
            // Peer wake copies may still refer to these RAM homes. Wait before moving or freeing them.
            if (before_reclaim && !before_reclaim(e)) return false;
            const int64_t loan_from = pf_parts.empty() || pf_parts[0].first < 0 ? INT64_MAX : pf_parts[0].first;
            const int64_t quota_hi = src.quota_floor_slots();
            size_t released = 0;
            for (size_t j = 0; j < host_res.size(); ++j) {
                const int64_t layer = (int64_t) j / g.n_expert, ex = (int64_t) j % g.n_expert;
                if (src.quota_reserved(layer, ex) ||
                        (host_res[j] >= 0 && (host_res[j] < loan_from || host_res[j] < quota_hi))) {
                    if (src.home_release(layer, ex)) ++released;
                }
            }
            // Deferred (not refilled) experts whose slot is in the reserve range lose their homes too:
            // KV regrow would otherwise restore them backed and spend the reserve.
            for (const auto& [i, slot] : vram_evicted)
                if (slot < quota_hi)
                    src.home_release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
            const uint64_t freed = src.homes_reclaim() + src.homes_compact();
            xolotl::log::info("xolotl serve", "VRAM: %zu RAM homes released, %.0f MiB freed, %.0f MiB kept for the "
                              "prompt loan (slots from %lld)", released, (double) freed / 1048576.0,
                              (double) src.homes_bytes() / 1048576.0,
                              (long long) std::min<int64_t>(loan_from, xcache.slots()));
        }
    }
    release_quota_homes();
    relend();
    xolotl::core::gpu_mem_info(&free_b, &total_b);
    // a SLEEP asks for all the cache can give: the reserve it passes for that is no figure to print
    const std::string asked = for_sleep && !bare ? std::string("VRAM given back for the sleep")
                                                 : "VRAM " + std::to_string(reserve) + " MiB kept free";
    xolotl::log::info("xolotl serve", "%s: the expert cache %lld -> %lld of %lld slots "
                         "(%.2f of %.2f GiB), %lld MiB free now, prompt chunk %lld, in %.0f ms%s",
                 asked.c_str(), (long long) before, (long long) xcache.slots(), (long long) xcache.full_slots(),
                 (double) xcache.mapped_bytes() / 1073741824.0, (double) xcache.full_bytes() / 1073741824.0,
                 (long long) (free_b >> 20), (long long) o.prefill_chunk,
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), note.c_str());
    char line[400];
    std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld expert_slots=%lld expert_slots_full=%lld "
                  "expert_cache_mib=%lld expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%lld "
                  "ram_homes_mib=%lld\n", reserve, (long long) gpu_slots(), (long long) xcache.full_slots(),
                  (long long) (xcache.mapped_bytes() >> 20), (long long) (xcache.full_bytes() >> 20),
                  (long long) (free_b >> 20), (long long) o.prefill_chunk, (long long) (src.homes_bytes() >> 20));
    if (reply != nullptr) *reply = line;
    else std::fputs(line, stdout);
    return true;
}

int Engine::init_memory() {
    // the load's own buffers and the RAM held for buffers nothing made are gone: RAM still free keeps the next-hottest
    // experts the copy left out
    if (const uint64_t held = xolotl::core::host_plan_release(); held > 0)
        xolotl::log::info("xolotl serve", "RAM: %.2f GiB held for host buffers not made, given back",
                          (double) held / 1073741824.0);
    if (g.dense()) return 0;   // no experts: no RAM copy to top up, no tiers to report
    if (srcp == &src && src.complement_ready() && o.resident_budget == 0) {
        int64_t n_top = 0;
        const uint64_t add = src.top_up(stages.empty() ? profile : profile_all, [&](int32_t l, int32_t e) {
            return host_res[(size_t) l * g.n_expert + (size_t) e] >= 0 || (peer.valid() && peer.has(l, e));
        }, o.resident_pin, n_top);
        if (add > 0) {
            xolotl::platform::watch_resident_ram(true, src.resident_bytes() + add);
            xolotl::log::info("xolotl generate", "RAM top-up: +%.2f GiB, %lld experts (total %.2f GiB)",
                         (double) add / 1073741824.0, (long long) n_top,
                         (double) (src.resident_bytes() + add) / 1073741824.0);
        }
    }
    report_expert_tiers();
    // a VRAM shrink's RAM homes stop 256 MiB above the reserve
    src.set_homes_reserve(256ull << 20);
    if (const uint64_t avail = xolotl::platform::available_memory(); avail > 0)
        xolotl::log::info("xolotl serve", "RAM %.2f GiB free", (double) avail / 1073741824.0);
    return 0;
}

}  // namespace xolotl::models::qwen4exp::serve
