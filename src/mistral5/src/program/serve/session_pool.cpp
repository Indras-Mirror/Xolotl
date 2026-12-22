// src/program/serve/session_pool.cpp - the session server over a KV pool: a conversation's cells leaving VRAM and coming
// back, the yields, and the memory replies.
#include "session_runtime.hpp"

namespace xolotl::program::serve {

/// A checkpoint's or a parked conversation's running state back into the session.
xolotl::model::Result SessionRuntime::restore_running_from(const xolotl::core::CheckpointBytes& from, int64_t pos) {
    xolotl::core::RunningState rs;
    if (const xolotl::model::Result r = session().running_state(pos, false, rs); !r.ok()) return r;
    if (from.size() != rs.bytes()) return {xolotl::model::Status::Error, "a checkpoint's running state has the wrong size"};
    std::string e;
    const uint8_t* at = from.data() + rs.head.size();
    if (!ckd.restore({{at, rs.regions}}, (cudaStream_t) rs.stream, e)) return {xolotl::model::Status::Error, e};
    if (!rs.peer_regions.empty()) {
        const xolotl::core::OnDevice on(rs.peer_device);
        if (!ckd_peer.restore({{at + rs.regions_bytes(), rs.peer_regions}}, (cudaStream_t) rs.peer_stream, e))
            return {xolotl::model::Status::Error, e};
    }
    size_t skip = rs.head.size() + rs.regions_bytes() + xolotl::core::RunningState::sum(rs.peer_regions);
    int fi = 0;
    for (const xolotl::core::RunningState::LaterCard& later : rs.further) {
        if (later.regions.empty()) continue;
        if (fi >= kFurtherCkpt) return {xolotl::model::Status::Error, "a layer split runs on at most 8 cards"};
        const xolotl::core::OnDevice on(later.device);
        const std::vector<xolotl::core::RestoreSegment> later_seg{{from.data() + skip, later.regions}};
        if (!ckd_further[fi].restore(later_seg, (cudaStream_t) later.stream, e))
            return {xolotl::model::Status::Error, e};
        skip += xolotl::core::RunningState::sum(later.regions);
        ++fi;
    }
    return session().running_restored(pos, from.data());
}

/// The pool every chain's checkpoints share (page-locked host blocks, their pages written: what --checkpoint-pool-mib
/// fits and the RAM left for the load) and the device buffer a save is snapshotted into, held before the models' RAM
/// and VRAM tiers are sized so they plan beside them.  False when the device or the asked pool fails the load.
bool SessionRuntime::reserve_checkpoints() {
    if (o.prompt_cache <= 0) return true;
    const size_t bytes = session().running_bytes();
    check_bytes = bytes;
    if (bytes == 0) return true;
    const size_t asked = xolotl::program::conv_cache::pool_checkpoints((uint64_t) o.checkpoint_pool_mib << 20, bytes,
                                                                       o.prompt_cache, o.batch);
    check_pool = asked;
    if (asked == 0) {
        xolotl::log::error("xolotl serve", "--checkpoint-pool-mib %lld fits fewer than two checkpoints of this model "
                           "(%zu MiB each): raise it, or turn checkpoints off with --prompt-cache 0",
                           (long long) o.checkpoint_pool_mib, (bytes + (1u << 20) - 1) >> 20);
        return false;
    }
    // The blocks a model's load reserved before its RAM tiers read the free memory (the solo chain's, so a RAM copy
    // plans beside them) are the pool's first; the rest take what the load left: the host RAM that exists, less what
    // a request and a deferred save still need after it.
    const size_t held = xolotl::core::CheckpointBytes::allocator_type::reserved_bytes() / bytes;
    bool known = false;
    const uint64_t budget = xolotl::platform::ram_budget(&known);
    const uint64_t reserve_ram = xolotl::platform::ram_reserve();
    const uint64_t free_ram = known ? budget + reserve_ram : 0;
    const uint64_t headroom = xolotl::platform::kRamHardFloor + xolotl::core::CheckpointDeferral::kBounceBytes;
    size_t pool = asked;
    if (known) {
        const uint64_t allowed = budget > headroom ? budget - headroom : 0;
        const uint64_t fit = held + allowed / bytes;   // one block stays for the save in flight
        pool = fit > 1 ? (size_t) std::min<uint64_t>(asked, fit - 1) : 0;
    }
    size_t pinned = 0;
    if (pool == 0) {
        xolotl::log::warn("xolotl serve", "checkpoint pool off: %llu MiB of host RAM free, %.1f MiB per "
                           "checkpoint, %llu MiB kept by --ram-reserve-mib, --checkpoint-pool-mib %lld fits "
                           "fewer than two with the load's headroom",
                           (unsigned long long) (free_ram >> 20), (double) bytes / 1048576.0,
                           (unsigned long long) (reserve_ram >> 20), (long long) o.checkpoint_pool_mib);
        check_pool = 0;
        check_bytes = 0;
    } else if (pool + 1 > held &&
               !xolotl::core::CheckpointBytes::allocator_type::reserve(bytes, pool + 1 - held, &xolotl::core::kCheckpointPin)) {
        xolotl::log::warn("xolotl serve", "checkpoint blocks not reserved: out of host memory");
    } else {
        check_pool = pool;
        pinned = bytes * (pool + 1);
        xolotl::log::info("xolotl serve", "checkpoint pool: %zu checkpoints of %.1f MiB and one for a save, %.0f MiB page-locked",
                          check_pool, (double) bytes / 1048576.0, (double) pinned / 1048576.0);
    }
    if (std::string e; !ckd.reserve(bytes, e)) xolotl::log::warn("xolotl serve", "deferred checkpoint copy off: %s", e.c_str());
    xolotl::core::RunningState rs;   // a split model's second card keeps a spare of its own part
    if (session().running_state(0, false, rs).ok() && !rs.peer_regions.empty()) {
        const xolotl::core::OnDevice on(rs.peer_device);
        ckd_peer_dev = rs.peer_device;
        if (std::string e; !ckd_peer.reserve(xolotl::core::RunningState::sum(rs.peer_regions), e))
            xolotl::log::warn("xolotl serve", "deferred checkpoint copy off on the second card: %s", e.c_str());
    }
    int fi = 0;
    for (const xolotl::core::RunningState::LaterCard& later : rs.further) {
        if (later.regions.empty()) continue;
        if (fi >= kFurtherCkpt) break;
        const xolotl::core::OnDevice on(later.device);
        ckd_further_dev[fi] = later.device;
        if (std::string e; !ckd_further[fi].reserve(xolotl::core::RunningState::sum(later.regions), e))
            xolotl::log::warn("xolotl serve", "deferred checkpoint copy off on CUDA%d: %s", later.device, e.c_str());
        ++fi;
    }
    ckd_further_n = fi;
    // A reserve failure above is handled by its own path; this stops the load only for a fault still pending on the device.
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        xolotl::log::error("xolotl serve", "startup: the GPU reported %s after the checkpoint pool "
                           "(%llu MiB page-locked, %llu MiB of host RAM free)",
                           cudaGetErrorString(e), (unsigned long long) (pinned >> 20),
                           (unsigned long long) (free_ram >> 20));
        return false;
    }
    return true;
}

// ---- the KV pool (model/adapter.hpp kv_back): a session backs its cells from one pool as its conversation grows, so
// every slot reaches the whole context while the pool has room. When it is short, idle conversations leave VRAM, the
// longest idle first: a cached batch slot's, or the solo session's (-1) while no request works in slot 0. None leaves
// in a window beside a write from a session (write_beside): its park would wait for that write, and the window's
// slot waits for room instead, as one does for a slot's end.
std::vector<std::pair<double, int>> SessionRuntime::pool_idle(int keep, bool solo) const {
    std::vector<std::pair<double, int>> idle;
    if (disk.writing_here()) return idle;
    for (int b = 0; b < (int) bs.size(); ++b) {
        const BSlot& sl = bs[(size_t) b];
        if (b != keep && sl.cached && !sl.active && !sl.partial) idle.emplace_back(sl.idle_busy, b);
    }
    if (solo && keep != 0 && !solo_busy && solo_out == nullptr && live_ok && !live.empty() &&
        (bs.empty() || (!bs[0].cached && !bs[0].active)))
        idle.emplace_back(solo_idle_busy, -1);
    std::sort(idle.begin(), idle.end());
    return idle;
}

/// Idle conversation `b` (a batch slot, -1: the solo session's) out of VRAM and its cells back to the pool: into the RAM
/// tier within its budget when enabled and RAM admits its capture (ConversationCache::put_slot), else kept only where the disk tier
/// holds it, else dropped (a running request needs the room more than an idle one). A yield (`yield`: room a request
/// can run without - the experts', a read's buffers of its own) drops nothing: a conversation neither tier keeps stays
/// in VRAM, as park_idle_slot keeps it, noted for its idle spell (park_refused). True when the conversation left VRAM.
/// Written from the session outside a window, the batch slots decode beside the write (write_beside); `failed`, when
/// given, is set when one of those windows failed (the conversation has left VRAM then, too).
bool SessionRuntime::pool_park(int b, bool yield, bool* failed) {
    ckd_finish();   // a turn checkpoint's state may still be on its way to the host
    const auto t0 = Clock::now();
    std::vector<int32_t>& ids = b >= 0 ? bs[(size_t) b].ids : live;
    std::vector<ImgKey>& imgs = b >= 0 ? bs[(size_t) b].imgs : live_imgs;
    std::vector<ConvCheckpoint>& cks = b >= 0 ? bs[(size_t) b].checks : checks;
    const bool cvec = b >= 0 ? bs[(size_t) b].cvec : cvec_cached;
    const std::string who = b >= 0 ? "slot " + std::to_string(b) : std::string("the solo session");
    const int active = active_;
    set_active(b >= 0 ? b : 0);
    const int64_t tokens = (int64_t) ids.size();
    const size_t est = session().running_bytes() + session().cells_bytes(tokens) + ids.size() * sizeof(int32_t) +
                       imgs.size() * sizeof(ImgKey);
    const uint64_t floor = std::max({(uint64_t) o.conversation_cache_min_free_mib << 20, disk.enabled() ? disk_floor : 0,
                                     xolotl::platform::ram_reserve()});
    const bool keep = o.conversation_cache_min_tokens <= 0 || tokens >= o.conversation_cache_min_tokens;
    if (!keep) ++park_figures.not_stored;   // below the token minimum: never stored, and until now silent
    const size_t warm_credit = park_warm_credit(tokens, active_slot());
    const bool merge_solo = b == 0 && slot0_solo() && solo_cvec() == cvec;
    bool to_ram = keep && slot_park_fits(est, cks, merge_solo, warm_credit) &&
        capture_admit(est - std::min(est, warm_credit) + park_prefault_inflight_bytes(), floor);
    if (keep && !to_ram) {
        shed_park_pool();
        to_ram = slot_park_fits(est, cks, merge_solo) && capture_admit_shedding(est + park_prefault_inflight_bytes(), floor);
    }
    size_t bytes = 0;
    if (to_ram) {
        xolotl::core::SavedConversation image;
        std::string e;
        if (capture(image, ids, imgs, {}, cvec, e) && slot_park_fits(image.bytes(), cks, merge_solo)) {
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
            const auto lock = conversations->put_slot(std::move(image), bs.size());
            if (lock.skipped)
                xolotl::log::warn("xolotl serve", "KV pool: %s's parked conversation page-locked %llu MiB of the %llu MiB asked; %llu MiB skipped (the lock cap or the OS refused it)",
                                  who.c_str(), (unsigned long long) (lock.locked >> 20),
                                  (unsigned long long) ((lock.locked + lock.skipped) >> 20),
                                  (unsigned long long) (lock.skipped >> 20));
            for (auto& sc : conversations->take_spilled())
                if (!disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec)) disk.put(std::move(sc), disk_queue_cap());
            release_park_heap();
        } else {
            if (!e.empty()) xolotl::log::warn("xolotl serve", "KV pool: %s's idle conversation could not be captured (%s)", who.c_str(), e.c_str());
            to_ram = false;
        }
    }
    // RAM short and not on disk yet: written straight to the disk tier. A session that streams its cells writes it from
    // the session; any other captures its image, held only until the writer has it. Either needs only the RAM guard's
    // floor, not the RAM tier's.
    const uint64_t guard = std::max<uint64_t>(guard_floor, xolotl::platform::ram_reserve());
    bool to_disk = false, written = false, beside_failed = false;
    const bool stored = !to_ram && keep && disk.enabled() && disk_has(ids, imgs, cks, cvec);
    if (!to_ram && !stored && keep && disk.enabled() && tokens >= disk_min_floor()) {
        if (session().streams_cells()) {
            std::string se;
            written = write_streamed(ids, imgs, cks, cvec, guard, "disk write", se, true, in_window_ ? nullptr : &beside_failed);
        } else if (disk.fits(est, disk_queue_cap()) && disk.takes(est, disk_queue_cap()) && capture_admit(est, guard)) {
            xolotl::core::SavedConversation image;
            std::string e;
            if (capture(image, ids, imgs, {}, cvec, e)) {
                image.checkpoints = cks;
                bytes = image.bytes();
                to_disk = disk.put(std::move(image), disk_queue_cap());
            } else {
                xolotl::log::warn("xolotl serve", "KV pool: %s's idle conversation could not be captured (%s)", who.c_str(), e.c_str());
            }
        }
    }
    if (failed) *failed = beside_failed;
    const bool on_disk = stored || written || to_disk;
    if (yield && keep && !to_ram && !on_disk && !idle_expired(b)) {
        set_active(active);
        double& noted = b >= 0 ? bs[(size_t) b].park_noted : solo_park_noted;
        const double since = b >= 0 ? bs[(size_t) b].idle_busy : solo_idle_busy;
        if (noted != since)
            xolotl::log::info("xolotl serve", "KV pool: %s's idle conversation of %lld tokens stays in VRAM: neither RAM (%zu MiB "
                              "above the %llu MiB floor) nor the disk tier keeps it; %s", who.c_str(), (long long) tokens,
                              est >> 20, (unsigned long long) (floor >> 20), sessions_[0]->kv_pool_line().c_str());
        noted = since;
        return false;
    }
    session().kv_trim(0);
    set_active(active);
    if (b >= 0) bs[(size_t) b].cached = false;
    else live_ok = false;
    ids.clear();
    imgs.clear();
    cks.clear();
    if (b == 0 && slot0_solo()) clear_solo_book();
    char where[96];
    // The tier's locked total after this park: what the OS cannot take back while the conversation stays parked.
    if (to_ram) std::snprintf(where, sizeof where, "to RAM (%.0f MiB, %llu MiB of the tier page-locked)",
                              (double) bytes / 1048576.0, (unsigned long long) (conversations->locked_bytes() >> 20));
    else if (written) std::snprintf(where, sizeof where, "to disk from the session");
    else if (to_disk) std::snprintf(where, sizeof where, "to disk (%.0f MiB)", (double) bytes / 1048576.0);
    else std::snprintf(where, sizeof where, "%s", on_disk ? "kept on disk only" : keep ? "dropped (no RAM or disk park)" : "dropped (below the token minimum)");
    xolotl::log::info("xolotl serve", "KV pool: %s's idle conversation of %lld tokens left VRAM %s in %.0f ms; %s", who.c_str(),
                      (long long) tokens, where, std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                      sessions_[0]->kv_pool_line().c_str());
    if (to_ram || written || to_disk) report_conversations();
    return true;
}

/// Slot `b`'s session backs `positions` positions; while the experts want room back (pool_yield) or the pool is short,
/// idle conversations (other than b's, the solo one only with `solo`) leave VRAM. Refused when none is left to go; an
/// error when a window beside one's write failed (pool_park).
xolotl::model::Result SessionRuntime::pool_back(int b, int64_t positions, bool solo) {
    xolotl::model::ModelSession& s = *sessions_[(size_t) b];
    bool failed = false;
    const bool yielded = pool_yield(b, positions, solo, failed);
    if (failed) return {xolotl::model::Status::Error, kBesideFailed};
    xolotl::model::Result r = s.kv_back(positions);
    if (r.ok() && yielded) s.kv_room_take();
    if (r.status != xolotl::model::Status::Refused) return r;
    bool noted = false;
    for (const auto& idle : pool_idle(b, solo)) {
        if (!noted) {
            xolotl::log::info("xolotl serve", "KV pool short: slot %d needs %lld positions; idle conversations leave VRAM (%s)", b,
                              (long long) positions, s.kv_pool_line().c_str());
            ++park_figures.yield_short;
        }
        noted = true;
        bool beside_failed = false;
        pool_park(idle.second, false, &beside_failed);
        if (beside_failed) return {xolotl::model::Status::Error, kBesideFailed};
        r = s.kv_back(positions);
        if (r.status != xolotl::model::Status::Refused) return r;
    }
    return r;
}

/// Before slot `b` backs `positions` positions: while the model's experts want room back (kv_room_wanted), idle
/// conversations other than b's leave VRAM, the longest idle first, so that cached KV never holds the card that the
/// experts give up to running conversations - each to RAM or the disk tier: one neither keeps stays (pool_park's
/// yield), since its next turn would read it all again, and is not offered again in that idle spell (park_refused).
/// True when one left: the experts then take the room the back leaves. `failed`: a window beside a write failed
/// (pool_park), and no other conversation leaves.
bool SessionRuntime::pool_yield(int b, int64_t positions, bool solo, bool& failed) {
    // An idle conversation keeps its KV until the work beside it has run kParkAfterBusy seconds (state.hpp): until then
    // the cells a back needs come from the expert cache, a few slots against moving the conversation out and back at its
    // next turn (both stall the running slot, and each move halves the expert cache for a moment). Past that time it goes
    // before the expert cache, as the design says; one no tier keeps stays (pool_park's yield).
    const double now = busy_now();
    std::vector<std::pair<double, int>> idle;
    for (const auto& it : pool_idle(b, solo))
        if (now - it.first >= kParkAfterBusy || idle_expired(it.second)) idle.push_back(it);
    if (idle.empty()) return false;
    xolotl::model::ModelSession& s = *sessions_[(size_t) b];
    int parked = 0;
    for (const auto& it : idle) {
        if (s.kv_room_wanted(positions) == 0) break;
        if (park_refused(it.second) && !idle_expired(it.second)) continue;
        bool beside_failed = false;
        if (pool_park(it.second, true, &beside_failed)) ++parked;
        failed = beside_failed;
        if (failed) break;
    }
    if (parked > 0)
        xolotl::log::info("xolotl serve", "KV pool: %d idle conversations left VRAM for the experts (%s)", parked,
                          s.kv_pool_line().c_str());
    return parked > 0;
}

/// Before slot `b` reads `tokens` prompt tokens: while the read lacks room for buffers of its own (prompt_room_wanted),
/// idle conversations other than b's leave VRAM, the longest idle first - a read without that room borrows the
/// experts' and gives them back after it, which costs more than parking cached KV. As in pool_yield, one neither RAM
/// nor the disk tier keeps stays (pool_park's yield): its next turn would read it all again. False when a window beside
/// one's write failed (pool_park), and no other conversation leaves.
bool SessionRuntime::pool_yield_read(int b, int64_t tokens) {
    xolotl::model::ModelSession& s = *sessions_[(size_t) b];
    if (s.prompt_room_wanted(tokens) == 0) return true;
    int parked = 0;
    bool ok = true;
    for (const auto& it : pool_idle(b, b != 0)) {
        // the same grace as pool_yield: a conversation idle for less than kParkAfterBusy keeps its KV, and the read borrows the
        // experts' slots for its buffers as it does with no idle conversation beside it (a request's first read is a few tokens:
        // evicting for it cost the other session a restore at every turn)
        if (!idle_expired(it.second) && (park_refused(it.second) || busy_now() - it.first < kParkAfterBusy)) continue;
        bool beside_failed = false;
        const bool left = pool_park(it.second, true, &beside_failed);
        ok = !beside_failed;
        if (left) ++parked;
        if (!ok || (left && s.prompt_room_wanted(tokens) == 0)) break;
    }
    if (parked > 0)
        xolotl::log::info("xolotl serve", "KV pool: %d idle conversations left VRAM for a read of %lld tokens (%s)", parked,
                          (long long) tokens, s.kv_pool_line().c_str());
    return ok;
}

/// Idle conversations without a turn for --conversation-idle-seconds leave VRAM: to a tier that takes them, else
/// dropped (pool_park). pool_idle offers every model's, where idle_slots needs a session that reports kv_above_base.
/// True when one left.
bool SessionRuntime::expire_idle_conversations() {
    if (o.conversation_idle_seconds <= 0) return false;
    int left = 0;
    for (const auto& it : pool_idle(-1, true)) {
        const int b = it.second;
        if (!idle_expired(b)) continue;
        xolotl::log::info("xolotl serve", "KV pool: %s's idle conversation had no turn for %.0f s",
                          b >= 0 ? ("slot " + std::to_string(b)).c_str() : "the solo session", idle_wall_s(b));
        bool failed = false;
        if (pool_park(b, false, &failed)) ++left;
        if (failed) break;
    }
    if (left > 0) kv_ceiling_note();
    return left > 0;
}

/// The active slots that sat out the last round for want of room (none: a new batch request is admitted).
int SessionRuntime::pool_waiting() const {
    int n = 0;
    for (size_t b = 0; b < pool_ready_.size() && b < bs.size(); ++b) n += bs[b].active && !pool_ready_[b];
    return n;
}

/// Whether any batch slot runs a request (one that may yet give its room back).
bool SessionRuntime::batch_running() const {
    for (const BSlot& sl : bs)
        if (sl.active) return true;
    return false;
}

/// --draft-log FILE, opened once.
FILE* SessionRuntime::draft_log() {
    static FILE* const f = xolotl::platform::open_file_utf8(xolotl::core::diagnostics().draft_log, "a");
    return f;
}

// one reply line per command: the model's own when it writes one, else the short line
bool SessionRuntime::model_reply(long long reserve, int64_t slots, std::string* reply) {
    std::string own = session().take_vram_line();
    if (own.empty()) return memory_reply(reserve, slots, reply);
    if (reply != nullptr) *reply = own;
    else std::fputs(own.c_str(), stdout);
    return true;
}

bool SessionRuntime::memory_reply(long long reserve, int64_t slots, std::string* reply) {
    size_t free_b = 0, total_b = 0;
    xolotl::core::gpu_mem_info(&free_b, &total_b);
    char line[160];
    char held[48] = "";   // a session with no cache names no slots
    if (slots >= 0) std::snprintf(held, sizeof held, " expert_slots=%lld", (long long) slots);
    std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld%s vram_free_mib=%lld\n", reserve, held,
                  (long long) (free_b >> 20));
    if (reply != nullptr) *reply = line;
    else std::fputs(line, stdout);
    return true;
}

}  // namespace xolotl::program::serve
