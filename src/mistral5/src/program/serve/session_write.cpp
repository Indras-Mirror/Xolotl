// src/program/serve/session_write.cpp - the session server's writes of a conversation: its capture, the streamed write
// and the one beside the slots' windows, parking, the slots' copies and the checkpoints.
#include "card_kv.hpp"
#include "session_runtime.hpp"

#include <cstdint>
#include <vector>

namespace xolotl::program::serve {

std::vector<SessionRuntime::CardFacts> SessionRuntime::card_facts() {
    std::vector<CardFacts> out;
    std::vector<int> devices;
    for (const xolotl::model::ModelSession::CardExperts& c : sessions_[0]->experts_by_card()) {
        out.push_back({c.device, c.slots, 0.0, c.bytes, 0});
        devices.push_back(c.device);
    }
    // every KV byte a card holds: its sessions' pages and a KV floor's that none maps
    std::vector<std::vector<xolotl::model::ModelSession::CardKv>> mapped;
    for (const auto& s : sessions_) mapped.push_back(s->kv_by_card());
    const std::vector<int64_t> kv = card_kv_bytes(devices, mapped, sessions_[0]->kv_unmapped_by_card());
    for (size_t i = 0; i < out.size(); ++i) out[i].kv_bytes = kv[i];
    return out;
}

/// The session's conversation as an image: its running state and its positional state by layer.
bool SessionRuntime::capture(xolotl::core::SavedConversation& image, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
             const std::vector<ConvCheckpoint>& cks, bool cvec, std::string& e,
             xolotl::core::ConversationSegmentPool* pool, bool reuse_restored) {
    const int64_t positions = (int64_t) ids.size();
    const bool retained = reuse_restored && conversations->peek_reuse(&session()) != nullptr;
    // A retained capture admits its growth peak; warm credit only funds fresh captures.
    const bool warm = o.conversation_cache_prefault_mib > 0 && pool == nullptr && !retained;
    if (warm) {
        finish_park_prefault(true);
        pool = &conversations->segment_pool();
    }
    struct ClearWarm {
        xolotl::core::ConversationSegmentPool* pool;
        ~ClearWarm() { if (pool) pool->clear(false); }
    } clear_warm{warm ? pool : nullptr};
    const size_t warm_before = warm ? pool->bytes() : 0;
    image.live.ids = ids;
    image.live.imgs = imgs;
    state_refused = false;
    xolotl::model::Result r = save_running_now(image.live.state_a, positions);
    if (!r.ok()) state_refused = true;   // a model that keeps no running state, or none at this position
    if (r.ok()) {
        // Only callers admitting the retained buffers' allocation peak may reuse them.
        auto reuse = conversations->take_reuse(&session());
        if (!reuse_restored) reuse = {};
        size_t reused = 0;
        r = pool ? session().save_park_cells(image.kv, positions, pool)
                 : reuse_restored ? session().save_reusing_cells(image.kv, positions, reuse, &reused)
                                  : session().save_cells(image.kv, positions);
        if (r.ok() && reused) {
            size_t payload = 0;
            for (const auto& layer : image.kv)
                payload += layer.k.size() + layer.v.size() + layer.k_scale.size() + layer.v_scale.size() + layer.pooled.size();
            xolotl::log::info("xolotl serve", "park KV: retained_bytes=%zu copied_bytes=%zu unchanged_tokens=%lld",
                              reused, payload - reused, (long long) reuse.unchanged_tokens);
        }
    }
    if (!r.ok() && r.status == xolotl::model::Status::NotImplemented) state_refused = true;
    if (!r.ok()) { e = r.message; return false; }
    if (warm) {
        const size_t reused = warm_before - pool->bytes();
        xolotl::log::info("xolotl serve", "park KV: reused %zu KiB warm allocations", reused >> 10);
    }
    image.checkpoints = cks;
    image.cvec = cvec;
    return true;
}

bool SessionRuntime::slot_park_fits(size_t bytes, std::vector<ConvCheckpoint>& cks, bool merge_solo, size_t warm_credit) {
    if (!conversations->enabled()) return true;
    // Charge the checkpoints before moving them out of a still-live conversation. The solo prefix merge can
    // retain at most all its checkpoints; reserve their metadata so capture cannot exceed this bound on append.
    if (merge_solo) {
        try {
            cks.reserve(cks.size() + solo_checks().size());
        } catch (const std::bad_alloc&) {
            return false;
        }
    }
    bytes += cks.capacity() * sizeof(ConvCheckpoint);
    for (const auto& c : cks) bytes += c.bytes();
    if (merge_solo)
        for (const auto& c : solo_checks()) bytes += c.bytes();
    return conversations->can_fit_slot(bytes, warm_credit);
}

/// The session's conversation written to the disk tier from where it is, a write buffer at a time: its running state
/// copied out, its cells read from the session's buffers (ModelSession::cells_source), no image of it in RAM.  The
/// request waits for the write, whose progress is its heartbeat.  With `failed` the batch slots decode beside it
/// (write_beside) when they can; `failed` then tells a failed window, which ends the request.  True when the disk
/// tier holds it afterwards.
bool SessionRuntime::write_from_session(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                        const std::vector<ConvCheckpoint>& cks, bool cvec, std::string& e, bool* failed) {
    const int64_t positions = (int64_t) ids.size();
    xolotl::core::SavedConversation head;   // the running state: the tokens and checkpoints are read where they are
    head.cvec = cvec;
    try {
        if (const xolotl::model::Result r = save_running_now(head.live.state_a, positions); !r.ok()) {
            e = r.message;
            return false;
        }
        xolotl::core::ConversationSource src = xolotl::core::conversation_image_source(head);
        src.ids = &ids;
        src.imgs = &imgs;
        for (const ConvCheckpoint& c : cks) src.checkpoints.push_back(&c);
        if (const xolotl::model::Result r = session().cells_source(src.kv, positions); !r.ok()) {
            e = r.message;
            return false;
        }
        if (failed != nullptr && writes_beside(src)) return write_beside(src, e, *failed);
        // no window runs in this write, so nothing trims the checkpoints `src` points at: checks_read is write_beside's
        return disk.write(src, e, [] { xolotl::core::progress_beat(); });
    } catch (const std::bad_alloc&) {
        e = "allocation failed";
        return false;
    }
}

/// Whether the batch slots can decode beside a write of the active session's `src`: some run, none of them is that
/// session, and no layer of it reads a buffer their windows write.
bool SessionRuntime::writes_beside(const xolotl::core::ConversationSource& src) const {
    if (!batch_running() || ((size_t) active_ < bs.size() && bs[(size_t) active_].active)) return false;
    for (const xolotl::core::ConversationKvSource& k : src.kv)
        if (k.shared) {
            xolotl::log::info("xolotl serve", "conversation cache: the slots wait for a write from the session "
                              "(a layer of it is read where their windows write)");
            return false;
        }
    return true;
}

/// disk.write of `src` with the batch slots' windows between its pieces, as between a prompt's chunks
/// (prompt_decode_windows, after each kBesideWriteGap of writing), and while it waits for the writer thread as often
/// as the store calls back: a write of gigabytes holds them back a piece at a time instead of for its whole length.
/// The windows run the other sessions and leave this one's buffers alone; no idle conversation leaves VRAM in them
/// (pool_idle), whose park would wait for this write.  `failed`: a window failed, which ends the write.
bool SessionRuntime::write_beside(xolotl::core::ConversationSource& src, std::string& e, bool& failed) {
    failed = false;
    auto seg = Clock::now();
    int64_t windows = 0;
    double window_ms = 0;
    const auto tick = [&] {
        xolotl::core::progress_beat();
        if (failed || Clock::now() - seg < kBesideWriteGap) return;
        const auto t0 = Clock::now();
        try {   // (the store takes an allocation failure for its own write's: one in a window ends the request)
            failed = !prompt_decode_windows(seg, [&] { return read_window_ready(); }, [&] {
                ++windows;
                return next_batch_window();
            });
        } catch (const std::bad_alloc&) {
            failed = true;
        }
        window_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        seg = Clock::now();
    };
    const auto stop = [&failed](xolotl::core::ConversationBytes& b) {   // a window that failed ends the write
        if (b.read)
            b.read = [r = std::move(b.read), &failed](uint64_t o, uint8_t* d, uint64_t n) { return !failed && r(o, d, n); };
        if (b.view)
            b.view = [v = std::move(b.view), &failed](uint64_t o, uint64_t n) -> const uint8_t* {
                return failed ? nullptr : v(o, n);
            };
    };
    for (auto& b : src.live) stop(b);
    for (auto& k : src.kv)
        for (auto& b : k.parts) stop(b);
    checks_read = true;   // `src` points at the checkpoints: a turn end a window saves waits with its trim
    const uint64_t bytes = src.bytes();
    const bool ok = disk.write(src, e, tick);
    checks_read = false;
    trim_check_pool();   // `src` is not read past this
    if (windows > 0)
        xolotl::log::info("xolotl batch", "%lld windows (%.0f ms) beside a disk-tier write of %.2f GB", (long long) windows,
                          window_ms, (double) bytes / 1e9);
    if (failed) e = kBesideFailed;
    return ok && !failed;
}

/// write_from_session after what decides before anything makes room for it: a write the disk tier refuses at once
/// is not begun, and RAM for it is made as for any step of the disk tier (admit_streamed).  `what` names the step
/// in the log; `say`: whether a refusal or a failure is said (an idle conversation is asked again and again).
/// Refused without a word while a write from a session is going on (a window beside it asks): the disk tier takes
/// one at a time, and making room would wait for that one.  `failed` as write_from_session's.
bool SessionRuntime::write_streamed(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                    const std::vector<ConvCheckpoint>& cks, bool cvec, uint64_t floor, const char* what, std::string& e,
                    bool say, bool* failed) {
    if (disk.writing_here()) {
        e = "a write from a session is going on";
        return false;
    }
    const size_t least = least_written((int64_t) ids.size());
    if (!disk.may_take(least)) {
        if (say)
            xolotl::log::info("xolotl serve", "conversation cache: %zu tokens not written to disk (%zu MiB do not fit "
                              "the disk tier)", ids.size(), least >> 20);
        return false;
    }
    // the write's buffers and the running state, which is copied out first
    const uint64_t need = xolotl::core::ConversationStore::write_bytes(ids.size()) + session().running_bytes();
    xolotl::core::Admission why;
    if (!admit_streamed(need, floor, &why)) {
        if (say) refuse_parking(why, what, ids.size(), need);
        return false;
    }
    parking_admitted();
    if (!write_from_session(ids, imgs, cks, cvec, e, failed)) {
        if (say && !(failed && *failed)) xolotl::log::warn("xolotl serve", "conversation cache: not written to disk (%s)", e.c_str());
        return false;
    }
    return true;
}

// The outgoing conversation leaves the session for the RAM tier, or the disk tier when there is no RAM tier or
// no room in it.  One written from the session has the batch slots decode beside it (write_beside).
bool SessionRuntime::park_current(size_t held, int64_t kept) {
    ckd_finish();   // a turn checkpoint's state may still be on its way to the host
    if (!live_ok || live.empty()) return true;
    if (o.conversation_cache_min_tokens > 0 && (int64_t) live.size() < o.conversation_cache_min_tokens) return true;
    if (xolotl::core::conversation_keeps_latest_turn(checks, kept)) return true;
    const bool ram_on = conversations->enabled();
    if (!ram_on && !disk.enabled()) return park_untiered();
    const auto t0 = ram_on ? Clock::now() : Clock::time_point{};
    if (ram_on) {
        const auto cover = conversations->covers_park(live, live_imgs, checks, cvec_cached);
        const size_t dropped = cover
            ? conversations->refresh_park(*cover, live, live_imgs, checks, cvec_cached)
            : conversations->drop_superseded(live, live_imgs, checks, cvec_cached);
        if (dropped)
            xolotl::log::info("xolotl serve", "conversation cache: dropped %zu superseded cop%s of this "
                              "conversation; parked=%zu", dropped, dropped == 1 ? "y" : "ies", conversations->size());
        release_park_heap();
        if (cover) {
            if (dropped) report_conversations();
            return true;
        }
    }
    const bool disk_wants = disk.enabled() && !disk_has(live, live_imgs, checks, cvec_cached);
    bool to_disk = !ram_on;
    if (to_disk && !disk_wants) return true;
    const int64_t positions = (int64_t) live.size();
    size_t warm_credit = park_warm_credit(positions, active_slot());
    if (conversations->peek_reuse(&session())) {
        // Restored buffers save D2H copies. Do not credit warm segments they will not consume.
        shed_park_pool();
        warm_credit = 0;
    }
    size_t cell_peak = session().cells_capture_bytes(positions, conversations->peek_reuse(&session()));
    if (cell_peak == SIZE_MAX) {
        conversations->limit_reuse(0);
        cell_peak = session().cells_bytes(positions);
    }
    size_t estimate = session().running_bytes() + cell_peak +
                      live.size() * sizeof(int32_t) + live_imgs.size() * sizeof(ImgKey);
    for (const ConvCheckpoint& c : checks) estimate += c.bytes();
    size_t warm_extra = o.conversation_cache_prefault_mib > 0
        ? conversations->prefault_bytes() - warm_credit : 0;
    // Discard the optional reserve before it could displace a useful park.
    if (warm_extra && estimate > conversations->prefault_room() + warm_credit) {
        shed_park_pool();
        warm_credit = 0;
    }
    const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20, disk.enabled() ? disk_floor : 0);
    // what the disk tier needs held in RAM is only until the writer has it, so it asks the RAM guard's floor, not the
    // RAM tier's
    const uint64_t guard = std::max<uint64_t>(guard_floor, xolotl::platform::ram_reserve());
    // RAM does not admit the whole image: what the disk tier takes is written from the session instead, before the
    // RAM tier makes room for an image that will not come
    if (disk_wants && session().streams_cells() && !capture_admit(estimate, floor)) {
        const auto t0 = Clock::now();
        std::string se;
        bool failed = false;
        const bool stored = write_streamed(live, live_imgs, checks, cvec_cached, guard, "parking", se, true, &failed);
        if (failed) {   // as a failed window beside a prompt read: the request ends
            err = se;
            return false;
        }
        xolotl::log::info("xolotl serve", "conversation cache: %s %zu tokens in %.1f ms; parked=%zu bytes=%zu "
                          "evictions=%zu (to disk, written from the session)", stored ? "parked" : "skipped",
                          live.size(), std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                          conversations->size(), conversations->bytes(), conversations->evictions());
        report_conversations();
        return true;
    }
    const bool ram_room = !to_disk && conversations->make_room(estimate, held, warm_credit);
    release_park_heap();
    if (!to_disk && !ram_room && disk_wants) to_disk = true;
    size_t disk_estimate = estimate + (o.conversation_cache_prefault_mib > 0
        ? conversations->segment_pool().bytes() - warm_credit : 0);
    if (to_disk && disk_estimate > estimate &&
        (!disk.fits(disk_estimate, disk_queue_cap()) || !disk.takes(disk_estimate, disk_queue_cap()))) {
        // Optional unused warm buffers must not prevent a useful disk capture.
        shed_park_pool();
        warm_credit = 0;
        disk_estimate = estimate;
    }
    if (to_disk && !disk.fits(disk_estimate, disk_queue_cap())) return true;   // no copy off the card that the writer drops
    if (to_disk && !disk.takes(disk_estimate, disk_queue_cap())) {
        xolotl::log::warn("xolotl serve", "conversation cache: the outgoing conversation of %zu tokens (%llu MiB) is "
                          "not written to disk: %llu MiB still wait for the writer, whose queue holds %lld MiB "
                          "(--conversation-cache-disk-queue-mib)", live.size(), (unsigned long long) (estimate >> 20),
                          (unsigned long long) (disk.queued_bytes() >> 20),
                          (long long) o.conversation_cache_disk_queue_mib);
        return true;
    }
    if (!to_disk && !ram_room) return true;
    // Try the RAM tier after dropping its optional reserve, then the disk tier's guard floor.
    auto capture_need = [&]() {
        return estimate - std::min(estimate, warm_credit) + park_prefault_inflight_bytes();
    };
    if (!capture_admit(capture_need(), to_disk ? guard : floor)) {
        shed_park_pool();
        warm_credit = 0;
    }
    const size_t need = capture_need();
    // RAM short for the RAM tier: the disk tier takes it, its image held only until the writer has it (pool_park)
    if (!to_disk && disk_wants && !capture_admit(need, floor) && disk.fits(estimate, disk_queue_cap()) &&
        disk.takes(estimate, disk_queue_cap()) && capture_admit(need, guard))
        to_disk = true;
    // The outgoing conversation arrives at a full RAM tier: shed the parked conversations that fit least before
    // refusing it. Without this the physical-RAM gate closes on every new park while every old one keeps its
    // space, and the request re-reads its whole prompt on the next turn (#1129, whose shed the shared park path
    // dropped). The disk tier, where it can take the image, was already preferred above.
    if (!admit_parking(need, to_disk ? guard : floor, "parking", live.size(), estimate, /*shed=*/!to_disk)) return true;
    xolotl::core::SavedConversation image;
    if (!capture(image, live, live_imgs, checks, cvec_cached, err, nullptr, true)) {
        if (!state_refused) return false;
        // not a failure of the request: the conversation is read again if it comes back
        note_state_refused("parking a conversation", err);
        err.clear();
        return true;
    }
    if (to_disk) {
        (void) disk.put(std::move(image), disk_queue_cap());
    } else {
        const size_t bytes = image.bytes();
        if (conversations->put(std::move(image), held))
            xolotl::log::info("xolotl serve", "conversation cache: the outgoing conversation of %zu tokens went to RAM (%.0f MiB) in %.0f ms",
                              live.size(), (double) bytes / 1048576.0,
                              std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    report_conversations();
    for (auto& s : conversations->take_spilled())
        if (!disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.cvec)) disk.put(std::move(s), disk_queue_cap());
    release_park_heap();
    return true;
}

// With neither tier on, a one-slot server keeps the outgoing conversation in RAM as pool_park keeps an idle slot's:
// outside the RAM tier's budget, one at a time, while RAM stays above its floor. The turn after a request on another
// prefix then resumes from it instead of reading it again.
bool SessionRuntime::park_untiered() {
    if (bs.size() != 1) return true;
    const auto t0 = Clock::now();
    size_t full_segments = 0;
    const size_t cells = session().park_cells_bytes((int64_t) live.size(), full_segments);
    size_t est = session().running_bytes() + cells + live.size() * sizeof(int32_t) + live_imgs.size() * sizeof(ImgKey);
    for (const ConvCheckpoint& c : checks) est += c.bytes();
    est += park_prefault_inflight_bytes();   // cancellation can leave a segment in flight
    const uint64_t floor = untiered_park_floor();
    auto& pool = conversations->segment_pool();
    constexpr size_t segment = xolotl::core::ConversationBuffer::segment_bytes;
    const size_t target = std::min(full_segments, est / segment);
    pool.trim(target, /*reclaim_heap=*/false);
    const size_t before_pool = pool.bytes();
    const size_t before_slot = conversations->slot_bytes();
    const bool dropped = conversations->drop_untiered_park(target * segment);
    const size_t recycled = pool.bytes() - std::min(pool.bytes(), before_pool);
    if (dropped && (!pool.bytes() || before_slot - std::min(before_slot, recycled) >= segment)) {
        (void) conversations->take_freed();
        xolotl::platform::release_free_heap();
    }
    if ((!pool.bytes() || !capture_admit(est - pool.bytes(), floor)) && !capture_admit_shedding(est, floor)) {
        xolotl::platform::release_free_heap();
        if (dropped) report_conversations();
        else report_park_pool();
        return true;
    }
    const size_t warm_bytes = pool.bytes();
    xolotl::core::SavedConversation image;
    bool captured = false;
    try {
        captured = capture(image, live, live_imgs, checks, cvec_cached, err, warm_bytes ? &pool : nullptr);
    } catch (const std::bad_alloc&) {
        err = "out of memory";
    }
    const size_t reused = warm_bytes - pool.bytes();
    pool.clear(/*reclaim_heap=*/false);
    if (!captured) {
        image = {};
        xolotl::platform::release_free_heap();
        note_state_refused("parking an untiered conversation", err);
        err.clear();
        if (dropped) report_conversations();
        else report_park_pool();
        return true;
    }
    image.recycle_segments = full_segments != 0;
    const size_t bytes = image.bytes();
    conversations->put_slot(std::move(image), bs.size());
    xolotl::log::info("xolotl serve", "conversation cache: the outgoing conversation of %zu tokens went to RAM (%.0f MiB) in %.0f ms",
                      live.size(), (double) bytes / 1048576.0, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    if (reused) xolotl::log::info("xolotl serve", "park KV: reused %zu MiB", reused >> 20);
    report_conversations();
    return true;
}

// A checkpoint of slot `b`, or its committed live end if the source is idle.
bool SessionRuntime::copy_from_slot(int b, const ConvCheckpoint* at, std::string& e) {
    ckd_finish();
    if (at == nullptr) {
        const BSlot& src = bs[(size_t) b];
        const int64_t pos = (int64_t) src.ids.size();
        if (!src.cached || src.active || src.partial || src.swapped || !src.imgs.empty() || pos == 0 ||
            !slot_copy_possible(b, pos)) { e = "the idle prefix is no longer available"; return false; }
        auto r = session().copy_idle_end(*sessions_[(size_t) b], pos);
        if (!r.ok()) { e = r.message; return false; }
        return true;
    }
    const int64_t pos = (int64_t) at->ids.size();
    xolotl::model::Result r = session().copy_cells_from(*sessions_[(size_t) b], pos);
    if (r.ok()) r = restore_running_from(at->state_a, pos);
    if (!r.ok()) { e = r.message; return false; }
    return true;
}

// slot 0 is the solo session, the only way a request reaches this with its state elsewhere
bool SessionRuntime::copy_to_slot(int b, const std::vector<int32_t>&, std::string& e) {
    if (b == 0) return true;
    e = "this model's slots copy no cells";
    return false;
}

/// The running state at `to`, kept in the chain; the oldest goes first past --prompt-cache.
bool SessionRuntime::checkpoint_at(int64_t to, ConvCheckpoint::Source source, const std::vector<int64_t>& prompt) {
    // a session with no running state (running_bytes() == 0, adapter.hpp) has nothing to checkpoint;
    // skip it the way reserve_checkpoints() already does, instead of failing the request with the
    // adapter's "this model keeps no checkpoint"
    if (o.prompt_cache <= 0 || to < 1 || session().running_bytes() == 0) return true;
    ckd_finish();   // the save before this one lands first; one that failed has left the chain
    if (touch_check(to, source)) return true;
    const std::vector<int32_t> ids(prompt.begin(), prompt.begin() + to);
    ConvCheckpoint c;
    if (!capture_check(session(), to, source, ids.data(), imgs_below(req_imgs, to), c)) {
        if (!state_refused) return false;
        note_state_refused("a prompt-cache checkpoint", err);
        err.clear();
        return true;
    }
    keep_check(std::move(c));
    return true;
}

/// The running state as it is now, into `to`: when this returns it has landed.
xolotl::model::Result SessionRuntime::save_running_now(xolotl::core::CheckpointBytes& to, int64_t pos) {
    xolotl::core::RunningState rs;
    if (const xolotl::model::Result r = session().running_state(pos, true, rs); !r.ok()) return r;
    to.resize(rs.bytes());
    std::memcpy(to.data(), rs.head.data(), rs.head.size());
    std::string e;
    if (!xolotl::core::running_copy_out(rs, to.data(), e)) return {xolotl::model::Status::Error, e};
    return {};
}

/// The bytes a running state saved at `pos` holds (0: the model keeps none there): a ring's cells up to the position,
/// so less than running_bytes(), the most any position holds, until the rings wrap.
size_t SessionRuntime::running_bytes_at(int64_t pos) {
    xolotl::core::RunningState rs;
    return session().running_state(pos, false, rs).ok() ? rs.bytes() : 0;
}

}  // namespace xolotl::program::serve
