// src/program/serve/session_park.cpp - the session server's idle conversations: which leave VRAM, and their way to the
// disk tier.
#include "park_due.hpp"
#include "session_runtime.hpp"

namespace xolotl::program::serve {

size_t SessionRuntime::spill_to_disk(bool at_exit, size_t limit) {
    ckd_finish();   // a turn checkpoint's state may still be on its way to the host
    size_t written = 0;
    if (at_exit)
        while (conversations->size() > 0) {
            xolotl::core::SavedConversation s = conversations->take(conversations->size() - 1);
            if (disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.cvec)) continue;
            disk.flush();   // each alone in the writer's queue, so none is lost to the ones ahead of it
            if (disk.put(std::move(s), disk_queue_cap())) ++written;
        }
    const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20, disk_floor);
    const auto spill = [&](const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, bool cvec) {
        if (at_exit) disk.flush();   // one image in RAM at a time
        const int64_t positions = (int64_t) ids.size();
        const uint64_t snapshot = session().running_bytes() + session().cells_bytes(positions);
        // RAM does not admit the image: written from the session, with no image of it in RAM; the writer's queue
        // holds none of it, so its cap does not apply (write_streamed asks the disk tier whether it takes it)
        if (session().streams_cells() && !capture_admit(snapshot, floor)) {
            const auto t0 = Clock::now();
            std::string se;
            if (!write_streamed(ids, imgs, cks, cvec, std::max<uint64_t>(guard_floor, xolotl::platform::ram_reserve()), "disk write", se)) return;
            // between requests the caller goes on while one was written: only what it will not find to write again
            if (at_exit || disk_has(ids, imgs, cks, cvec)) ++written;
            if (!at_exit)
                xolotl::log::info("xolotl serve", "conversation cache: %zu tokens to disk between requests "
                                  "(written from the session in %.0f ms)", ids.size(),
                                  std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            return;
        }
        if (!disk.fits(snapshot, disk_queue_cap())) return;   // no copy the writer drops
        if (!disk.takes(snapshot, disk_queue_cap())) return;   // nor one its queue refuses now (the next idle spell asks again)
        if (!admit_parking(snapshot, floor, "disk write", ids.size(), snapshot)) return;
        xolotl::core::SavedConversation image;
        std::string se;
        if (!capture(image, ids, imgs, cks, cvec, se)) {
            xolotl::log::warn("xolotl serve", "conversation cache: not written to disk (%s)", se.c_str());
            return;
        }
        if (disk.put(std::move(image), disk_queue_cap())) ++written;
    };
    const int active = active_;
    const bool slot0_cached = o.batch > 0 && !bs.empty() && bs[0].cached;
    if (live_ok && !live.empty() && !slot0_cached && !disk_has(live, live_imgs, checks, cvec_cached)) {
        set_active(0);
        spill(live, live_imgs, checks, cvec_cached);
    }
    for (int b = 0; b < (int) bs.size() && written < limit; ++b) {
        BSlot& sl = bs[(size_t) b];
        if (!sl.cached || sl.active || sl.partial || disk_has(sl.ids, sl.imgs, sl.checks, sl.cvec)) continue;
        set_active(b);
        spill(sl.ids, sl.imgs, sl.checks, sl.cvec);
    }
    set_active(active);
    if (at_exit) disk.flush();
    // the disk tier's figures leave the engine on report_conversations()'s line and nowhere else: a conversation
    // this wrote from the session is otherwise counted in the store and absent from every figure outside it.
    if (written > 0) report_conversations();
    return written;
}

// Idle sessions holding elastic KV past their start base, oldest-idle first (batch slot >= 0, or -1 for solo).
std::vector<std::pair<double, int>> SessionRuntime::idle_slots(int exclude_session, bool any) const {
    std::vector<std::pair<double, int>> idle;
    const double now = busy_now();
    auto holds = [&](int idx, double since) {
        return idx != exclude_session && (any || now - since >= kParkAfterBusy) &&
               sessions_[(size_t) idx]->kv_above_base();
    };
    const bool solo = solo_out != nullptr ? solo_out->live_ok && !solo_out->live.empty()
                                          : !solo_busy && live_ok && !live.empty();
    for (int b = 0; b < (int) bs.size(); ++b) {
        const BSlot& sl = bs[(size_t) b];
        if (b == 0 && slot0_solo() && !sl.cached && (solo || solo_busy)) continue;
        if (!sl.active && !sl.partial && b != park_keep && holds(b, sl.idle_busy))
            idle.emplace_back(sl.idle_busy, b);
    }
    if (solo && !(slot0_solo() && !bs.empty() && (bs[0].cached || bs[0].active || park_keep == 0)) &&
        holds(0, solo_idle_busy))
        idle.emplace_back(solo_idle_busy, -1);
    std::sort(idle.begin(), idle.end());
    return idle;
}

// The earliest conversation that could be parked but is not ripe yet: the `kParkAfterBusy` grace still running on
// the least-idle candidate.  0 when something is ripe and `park_idle_engine` would not take it (the tiers refused
// it, or its KV is no more than its base), which is no reason to keep the idle wait open.
double SessionRuntime::next_park_due() const {
    return park_due_after(idle_slots(-1, /*any=*/true), busy_now(), kParkAfterBusy);
}
// Move an idle elastic-KV session's conversation out of VRAM (to RAM, or disk if already stored) and trim its KV to base.
bool SessionRuntime::park_idle_slot(int b) {
    ckd_finish();
    const int idx = b >= 0 ? b : 0;
    const int prev_active = active_;
    struct RestoreActive {
        SessionRuntime* rt;
        int prev;
        ~RestoreActive() { rt->set_active(prev); }
    } guard{this, prev_active};
    set_active(idx);

    std::vector<int32_t>& ids = b >= 0 ? bs[(size_t) b].ids : solo_out != nullptr ? solo_out->live : live;
    std::vector<ImgKey>& imgs = b >= 0 ? bs[(size_t) b].imgs : solo_out != nullptr ? solo_out->live_imgs : live_imgs;
    std::vector<ConvCheckpoint>& cks = b >= 0 ? bs[(size_t) b].checks : solo_out != nullptr ? solo_out->checks : checks;
    const bool cvec = b >= 0 ? bs[(size_t) b].cvec : solo_out != nullptr ? solo_out->cvec : cvec_cached;
    const std::string who = b >= 0 ? "slot " + std::to_string(b) : std::string("the solo session");
    const auto t0 = Clock::now();

    const bool has_conv = b >= 0 ? (bs[(size_t) b].cached && !ids.empty()) : !ids.empty();
    const int64_t positions = has_conv ? (int64_t) ids.size() : 0;
    const size_t warm_credit = has_conv ? park_warm_credit(positions, active_slot()) : 0;
    const size_t cell_est = has_conv ? (session().running_bytes() + session().cells_bytes(positions) +
                            ids.size() * sizeof(int32_t) + imgs.size() * sizeof(ImgKey)) : 0;
    const uint64_t floor = std::max({(uint64_t) o.conversation_cache_min_free_mib << 20,
                                     disk.enabled() ? disk_floor : 0, xolotl::platform::ram_reserve()});
    const bool keep = has_conv && (o.conversation_cache_min_tokens <= 0 || positions >= o.conversation_cache_min_tokens);
    const bool merge_solo = b == 0 && slot0_solo() && solo_cvec() == cvec;
    bool to_ram = keep && conversations->enabled() && slot_park_fits(cell_est, cks, merge_solo, warm_credit) && capture_admit(
        cell_est - std::min(cell_est, warm_credit) + park_prefault_inflight_bytes(), floor);
    if (keep && conversations->enabled() && !to_ram) {
        shed_park_pool();
        to_ram = slot_park_fits(cell_est, cks, merge_solo) && capture_admit_shedding(cell_est + park_prefault_inflight_bytes(), floor);
    }
    size_t bytes = 0;
    if (to_ram) {
        try {
            xolotl::core::SavedConversation image;
            const std::vector<ConvCheckpoint> none;
            std::string se;
            if (!capture(image, ids, imgs, none, cvec, se)) {
                xolotl::log::warn("xolotl serve", "%s's idle conversation stays in VRAM (%s)", who.c_str(), se.c_str());
                return false;
            }
            if (!xolotl::core::conversation_memory_admit(xolotl::core::conversation_available_memory(), 0, floor)) {
                xolotl::log::info("xolotl serve", "%s's idle conversation stays in VRAM: RAM below the %llu MiB floor "
                                  "after its capture", who.c_str(), (unsigned long long) (floor >> 20));
                return false;
            }
            to_ram = slot_park_fits(image.bytes(), cks, merge_solo);
            if (to_ram) {
                image.checkpoints = std::move(cks);
                if (merge_solo) {
                    merge_prefix_checkpoints(
                        solo_checks(), image.checkpoints, ids, imgs,
                        [this](const std::vector<ImgKey>& m, int64_t l) { return imgs_below(m, l); },
                        [](const int32_t* a, size_t n_ids, const int32_t* d) {
                            return xolotl::core::conversation_ids_equal(a, n_ids, d);
                        });
                }
                bytes = image.bytes();
                conversations->put_slot(std::move(image), std::max<size_t>(bs.size(), 1));
                for (auto& sc : conversations->take_spilled())
                    if (!disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec)) disk.put(std::move(sc), disk_queue_cap());
                // the park's evictions and sheds freed host memory the allocator holds; hand it to the OS once
                // for the round, so an idle engine's RSS follows the parked set down without waiting for the
                // RAM guard's shed to notice (#2568)
                release_park_heap();
            }
        } catch (const std::bad_alloc&) {
            xolotl::log::warn("xolotl serve", "%s's idle conversation stays in VRAM: allocation failed", who.c_str());
            return false;
        }
    }
    double& noted = b >= 0 ? bs[(size_t) b].park_noted : solo_park_noted;
    const double since = b >= 0 ? bs[(size_t) b].idle_busy : solo_idle_busy;
    bool on_disk = keep && !to_ram && disk.enabled() && positions >= disk_min_floor() &&
                   disk_has(ids, imgs, cks, cvec);
    // RAM does not admit its image: the disk tier takes it from the session
    bool written = false;
    size_t written_bytes = 0;
    // Why the disk tier was never asked for it. Said with the RAM figure: without it a conversation that stayed
    // because its model copies its cells, or one under the tier's token floor, reads as a shortage of RAM.
    std::string why_disk;
    if (keep && !to_ram && !on_disk) {
        if (!disk.enabled()) why_disk = "there is no disk tier";
        else if (positions < disk_min_floor()) why_disk = "its conversation is below the disk tier's token floor";
        else if (!session().streams_cells())
            why_disk = "this model copies its cells rather than writing them a piece at a time";
    }
    if (keep && !to_ram && !on_disk && disk.enabled() && positions >= disk_min_floor() && session().streams_cells()) {
        std::string se;
        written_bytes = least_written(positions);
        written = write_streamed(ids, imgs, cks, cvec, std::max<uint64_t>(guard_floor, xolotl::platform::ram_reserve()), "disk write", se,
                                 noted != since);
        on_disk = written;
        if (!written && why_disk.empty()) why_disk = se.empty() ? "the disk tier would not take it" : se;
    }
    if (!to_ram && !on_disk && keep) {
        if (noted != since) {
            if (why_disk.empty())
                xolotl::log::info("xolotl serve", "%s's idle conversation stays in VRAM: %zu MiB do not fit in RAM above "
                                  "the %llu MiB floor", who.c_str(), cell_est >> 20, (unsigned long long) (floor >> 20));
            else
                xolotl::log::info("xolotl serve", "%s's idle conversation stays in VRAM: %zu MiB do not fit in RAM above "
                                  "the %llu MiB floor, and the disk tier does not keep it: %s", who.c_str(),
                                  cell_est >> 20, (unsigned long long) (floor >> 20), why_disk.c_str());
        }
        noted = since;
        return false;
    }

    if (b >= 0) bs[(size_t) b].cached = false;
    else if (solo_out != nullptr) solo_out->live_ok = false;
    else live_ok = false;
    ids.clear();
    imgs.clear();
    cks.clear();
    if (b == 0 && slot0_solo()) clear_solo_book();

    const int64_t freed = session().trim_kv(0);
    char where[96];
    if (!has_conv) std::snprintf(where, sizeof where, "uncached");
    else if (to_ram) std::snprintf(where, sizeof where, "to RAM (%.0f MiB, %llu MiB of the tier page-locked)",
                                   (double) bytes / 1048576.0, (unsigned long long) (conversations->locked_bytes() >> 20));
    else if (written) std::snprintf(where, sizeof where, "to disk from the session (%.0f MiB)", (double) written_bytes / 1048576.0);
    else if (on_disk) std::snprintf(where, sizeof where, "kept on disk only");
    else std::snprintf(where, sizeof where, "dropped, below the %d token minimum", o.conversation_cache_min_tokens);
    xolotl::log::info("xolotl serve", "%s's idle conversation, %lld tokens, %s in %.0f ms: %lld KV cells back",
                      who.c_str(), (long long) positions, where,
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), (long long) freed);
    if (to_ram || written) report_conversations();   // the tier's figures leave the engine only on this line
    return freed > 0;
}

void SessionRuntime::park_idle_for(int exclude_session, int64_t kv_need) {
    if (kv_need <= 0) return;
    while (true) {
        const int64_t ceil = sessions_[(size_t) exclude_session]->kv_ceiling();
        if (ceil < 0 || kv_need <= ceil) break;
        // no grace here: this runs only once the ceiling is already short of what the request needs, so an idle conversation
        // goes rather than the request being refused; the cells it frees cannot come from anywhere else
        const auto cand = idle_slots(exclude_session, /*any=*/true);
        bool parked = false;
        for (const auto& it : cand) {
            if (park_idle_slot(it.second)) {
                kv_ceiling_note();
                parked = true;
                break;
            }
        }
        if (!parked) break;
    }
}

bool SessionRuntime::park_idle_engine(std::string&) {
    const auto cand = idle_slots(-1, /*any=*/false);
    if (cand.empty()) return false;
    const auto slots_now = [&]() -> int64_t {
        const auto cards = sessions_[0]->experts_by_card();
        return cards.empty() ? -1 : cards[0].slots;
    };
    const int64_t before = slots_now();
    for (const auto& it : cand) {
        if (park_idle_slot(it.second)) {
            const int64_t after = slots_now();
            if (before >= 0 && after >= 0)
                xolotl::log::info("xolotl serve", "idle: the expert cache %lld -> %lld slots",
                                  (long long) before, (long long) after);
            kv_ceiling_note();
            return true;
        }
    }
    return false;
}

void SessionRuntime::kv_ceiling_note() {
    const int64_t n = sessions_[0]->kv_ceiling();
    if (n < 0 || n == kv_ceiling_sent_) return;
    kv_ceiling_sent_ = n;
    std::printf("INFO elastic_kv_ceiling=%lld\n", (long long) n);
    std::fflush(stdout);
}

LookupCounts SessionRuntime::lookup_counts() {
    const xolotl::model::ModelSession::ExpertCounts c = sessions_[0]->expert_counts();
    return {c.hits, c.lookups, c.offloaded, c.files};
}

}  // namespace xolotl::program::serve
