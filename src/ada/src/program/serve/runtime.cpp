// src/program/serve/runtime.cpp - lifecycle of the persistent engine.
#include "state.hpp"
#include "prompt_parts.hpp"

#include "xolotl/core/on_device.hpp"
#include "xolotl/core/trace_recorder.hpp"
#include "xolotl/platform/cpu.hpp"
#include "xolotl/platform/process.hpp"

#include <new>
#include <system_error>

namespace xolotl::program::serve {

Runtime::~Runtime() {
    finish_park_prefault(false);
    if (park_prefault_worker_.joinable()) {
        park_prefault_stop_.store(true);
        wake_park_prefault();
        park_prefault_worker_.join();
    }
    stop_split_pipeline();
    reader_stop_.store(true);
    if (reader_.joinable()) reader_.join();
    // a save still in flight lands before the chains it writes into are freed (members go in reverse order: `bs`
    // before the deferrals); solo_out is nulled, its request is gone; skipped when the GPU never confirmed its work
    if (!xolotl::core::gpu_left_running().load()) {
        solo_out = nullptr;
        ckd_finish();
    }
    if (xolotl::core::trace::Recorder::get().running()) xolotl::core::trace::Recorder::get().stop();
}

void Runtime::wake_park_prefault() {
    ++park_prefault_wake_;
    park_prefault_wake_.notify_one();
}

void Runtime::run_park_prefault() {
    if (!xolotl::platform::lower_thread_priority()) {
        park_prefault_disabled_.store(true);
        return;
    }
    const uint64_t floor = std::max(untiered_park_floor(), disk.enabled() ? disk_floor : 0);
    bool logged = false;
    for (;;) {
        const uint64_t wake = park_prefault_wake_.load();
        if (park_prefault_stop_.load()) return;
        if (auto job = park_prefault_job_.load()) {
            for (;;) {
                const bool filled = job->fill_one([&](size_t bytes) {
                    park_prefault_inflight_.store(bytes);
                    return capture_admit(bytes, floor);
                });
                park_prefault_inflight_.store(0);
                if (!filled) break;
                if (!logged && job->full()) {
                    xolotl::log::info("xolotl serve", "park KV: %zu MiB faulted ahead", job->filled_bytes() >> 20);
                    logged = true;
                }
                // Let foreground work run between batches of faults.
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        park_prefault_wake_.wait(wake);
    }
}

bool Runtime::park_pool_active() const {
    return conversations && (conversations->segment_pool().bytes() != 0 ||
                             (park_prefault_ && !park_prefault_disabled_.load()));
}

void Runtime::finish_park_prefault(bool keep) {
    if (!keep || o.conversation_cache_prefault_mib <= 0) park_prefault_pos_ = -1;
    if (!park_prefault_) return;
    const size_t closed_bytes = park_prefault_->close(keep ? &conversations->segment_pool() : nullptr);
    park_prefault_job_.store(nullptr);
    park_prefault_.reset();
    if (keep) report_park_pool();
    else if (closed_bytes != 0) xolotl::platform::release_free_heap();
}

bool Runtime::shed_park_pool() {
    park_prefault_idle_ = false;
    if (!park_prefault_ && !park_pool_active()) return false;
    finish_park_prefault(false);
    conversations->segment_pool().clear();
    report_park_pool();
    return true;
}

void Runtime::report_park_pool() {
    if (!conversations) return;
    const size_t bytes = conversations->segment_pool().bytes();
    const size_t segments = bytes / xolotl::core::ConversationBuffer::segment_bytes;
    const size_t previous = park_pool_reported_segments_;
    const size_t change = std::max(segments, previous) - std::min(segments, previous);
    if (change == 0 || (change < 4 && segments != 0 && previous != 0)) return;
    park_pool_reported_segments_ = segments;
    xolotl::log::info("xolotl serve", "park KV: pool %zu segments, %zu MiB", segments, bytes >> 20);
}

size_t Runtime::park_prefault_inflight_bytes() const {
    return park_prefault_inflight_.load();
}

bool Runtime::check_park_pool_ram() {
    xolotl::core::Admission room;
    if (capture_admit(0, untiered_park_floor(), &room)) return true;
    if (room.check == xolotl::core::AdmitCheck::BelowGuard) shed_if_low();
    else shed_park_pool();
    return false;
}

size_t Runtime::park_prefault_segments(int64_t positions) {
    size_t target = 0;
    if (positions > 0 && positions >= o.conversation_cache_min_tokens)
        (void) slot_session(0).park_cells_bytes(positions, target);
    return target;
}

void Runtime::set_park_prefault_target(int64_t positions, bool exact, int slot) {
    if (o.conversation_cache_prefault_mib > 0) {
        if (!conversations || o.prompt_cache <= 0 || park_prefault_disabled_.load() ||
            positions < o.conversation_cache_min_tokens || positions <= 0) return;
        // One reserve across all slots. Its complete plan is charged before the producer starts;
        // the worker never reads mutable cache or slot accounting.
        if (park_prefault_ || conversations->segment_pool().bytes()) {
            // Keep a useful reserve for nearby positions. A consumed reserve has
            // neither a producer nor ready bytes, so repeated parks replenish it.
            if (park_prefault_pos_ >= 0 && positions <= park_prefault_pos_ + 256) return;
            finish_park_prefault(true);
        }
        if (!check_park_pool_ram()) return;
        auto sizes = conversations->segment_pool().retain_for(slot_session(slot).park_prefault_sizes(positions));
        report_park_pool();
        if (sizes.empty()) {
            park_prefault_pos_ = positions;
            return;
        }
        const size_t cap = (size_t) o.conversation_cache_prefault_mib << 20;
        const size_t outstanding = conversations->prefault_bytes();
        size_t limit = cap - std::min(cap, outstanding);
        if (conversations->enabled()) limit = std::min(limit, conversations->prefault_room());
        if (limit == 0) return;
        for (size_t& n : sizes) n += std::min<size_t>(65536, xolotl::core::ConversationBuffer::segment_bytes - n);
        size_t held = 0;
        sizes.erase(std::remove_if(sizes.begin(), sizes.end(), [&](size_t n) {
            if (n > limit - held) return true;
            held += n;
            return false;
        }), sizes.end());
        if (sizes.empty()) return;
        try {
            park_prefault_ = std::make_shared<xolotl::core::ConversationPrefault>(std::move(sizes), conversations->prefault_counter());
            if (!park_prefault_worker_.joinable())
                park_prefault_worker_ = std::thread([this] { run_park_prefault(); });
        } catch (const std::bad_alloc&) {
            finish_park_prefault(false);
            return;
        } catch (const std::system_error&) {
            finish_park_prefault(false);
            park_prefault_disabled_.store(true);
            return;
        }
        park_prefault_pos_ = positions;
        park_prefault_job_.store(park_prefault_);
        wake_park_prefault();
        return;
    }
    if (bs.size() != 1 || !conversations || conversations->enabled() || disk.enabled() ||
        o.prompt_cache <= 0 || park_prefault_disabled_.load()) return;
    if (!exact && park_prefault_pos_ >= 0 && positions >= park_prefault_pos_ &&
        positions - park_prefault_pos_ < 256) return;
    const size_t target = conversations->untiered_prefault_target(park_prefault_segments(positions));
    if (target == 0 && !park_pool_active()) {
        park_prefault_pos_ = positions;
        return;
    }
    if (!check_park_pool_ram()) return;
    if (park_prefault_ && target < park_prefault_->target()) finish_park_prefault(true);
    park_prefault_pos_ = positions;
    auto& pool = conversations->segment_pool();
    pool.trim(target);
    report_park_pool();
    const size_t base = pool.bytes() / xolotl::core::ConversationBuffer::segment_bytes;
    if (base == target) return;
    if (park_prefault_ && park_prefault_->target() == target) return;
    try {
        if (!park_prefault_) park_prefault_ = std::make_shared<xolotl::core::ConversationPrefault>(base);
        if (!park_prefault_worker_.joinable())
            park_prefault_worker_ = std::thread([this] { run_park_prefault(); });
    } catch (const std::bad_alloc&) {
        finish_park_prefault(false);
        return;
    } catch (const std::system_error&) {
        finish_park_prefault(false);
        park_prefault_disabled_.store(true);
        return;
    }
    park_prefault_->grow_to(target);
    park_prefault_job_.store(park_prefault_);
    wake_park_prefault();
}

void Runtime::prefault_during_prefill(int64_t positions, int slot) {
    if (o.conversation_cache_prefault_mib > 0) set_park_prefault_target(positions, true, slot);
}

size_t Runtime::park_warm_credit(int64_t positions, int slot) {
    if (o.conversation_cache_prefault_mib <= 0) return 0;
    finish_park_prefault(true);
    return conversations->segment_pool().reusable_bytes(slot_session(slot).park_prefault_sizes(positions));
}

void Runtime::prefault_during_decode(int64_t positions, int slot) {
    park_prefault_idle_ = true;
    set_park_prefault_target(positions, false, slot);
}

void Runtime::prefault_during_idle() {
    if (!park_prefault_idle_ || bs.size() != 1) return;
    if (bs.front().cached) set_park_prefault_target((int64_t) bs.front().ids.size(), true);
    else if (live_ok) set_park_prefault_target((int64_t) live.size(), true);
    else shed_park_pool();
}

int Runtime::next_idle_line(int ms) {
    while (park_pool_active() && ms != 0) {
        const int wait = ms < 0 ? 100 : std::min(100, ms);
        if (const int got = next_line_within(line, wait); got != 0) return got;
        (void) check_park_pool_ram();
        if (ms > 0) ms -= wait;
    }
    if (ms < 0) return next_line(line) ? 1 : -1;
    return ms > 0 ? next_line_within(line, ms) : 0;
}

void Runtime::start_guard() {
    xolotl::platform::stop_memory_watchdog();
    const uint64_t reserve = xolotl::platform::ram_reserve();
    guard_floor = xolotl::platform::ram_guard_line(reserve);
    if (guard_floor > 0) xolotl::platform::start_ram_guard(guard_floor);
    disk_floor = reserve + (1ull << 30);
    shed_drop = 0;
    // Shed stale RAM right after the start when the load left the box below its floor, so the
    // RAM guard does not flag a dip that the load itself caused: parked conversations,
    // checkpoint blocks kept for reuse and the free heap.
    if (xolotl::platform::available_memory() < guard_floor && conversations) {
        shed_park_pool();
        const size_t parked = conversations->size();
        const size_t freed = conversations->clear();
        (void) conversations->take_freed();   // the guard reclaims the heap below
        size_t to_disk = 0;
        for (auto& sc : conversations->take_spilled())
            if (disk.enabled() && !disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec) &&
                disk.put(std::move(sc), disk_queue_cap()))
                ++to_disk;
        if (freed > 0)
            xolotl::log::info("xolotl serve", "RAM guard at start: %zu parked conversations (%zu MiB) leave RAM, %zu of them "
                              "to disk", parked, freed >> 20, to_disk);
        // The tier's figures leave the engine on report_conversations()'s line and nowhere else, so a conversation this
        // wrote to the disk tier is invisible to the server until some later, unrelated event reports.
        if (to_disk > 0) report_conversations();
        if (const size_t pooled = xolotl::core::CheckpointBytes::allocator_type::release_pooled(); pooled > 0)
            xolotl::log::info("xolotl serve", "RAM guard at start: freed %zu MiB of checkpoint blocks kept for reuse",
                              pooled >> 20);
        const uint64_t before = xolotl::platform::available_memory();
        xolotl::platform::release_free_heap();
        const uint64_t after = xolotl::platform::available_memory();
        xolotl::log::info("xolotl serve", "RAM guard at start: free heap returned to the OS, %lld MiB free now (%+lld MiB)",
                          (long long) (after >> 20), ((long long) after - (long long) before) / (1ll << 20));
    }
    // what a stop's error compares against, to tell the engine's own growth from other programs'
    ready_avail = xolotl::platform::available_memory();
    ready_footprint = (uint64_t) xolotl::platform::process_memory().footprint_mib << 20;
}

void Runtime::clear_conversation_cache() {
    finish_park_prefault(false);   // no job fills a block of the pool while it is emptied
    size_t parked = 0, ram_bytes = 0;
    if (conversations) {
        parked = conversations->size();
        ram_bytes = conversations->clear();
        (void) conversations->take_spilled();   // what leaves is not written to the disk tier
        conversations->segment_pool().clear();
        (void) conversations->take_freed();
        (void) xolotl::core::CheckpointBytes::allocator_type::release_pooled();
        xolotl::platform::release_free_heap();
    }
    const xolotl::core::ConversationStore::Cleared gone = disk.clear();
    xolotl::log::info("xolotl serve", "conversation cache cleared: %zu parked conversations (%zu MiB) and %zu on disk "
                      "(%llu MiB)", parked, ram_bytes >> 20, gone.conversations, (unsigned long long) (gone.bytes >> 20));
    std::printf("CACHE conversations=%zu ram_mib=%zu disk_conversations=%zu disk_mib=%llu\n", parked, ram_bytes >> 20,
                gone.conversations, (unsigned long long) (gone.bytes >> 20));
    std::fflush(stdout);
    report_conversations();
}

void Runtime::shed_if_low() {
    if (xolotl::platform::ram_guard_level() == xolotl::platform::RamLevel::Ok) {
        park_shed_drop_.reset();
        return;
    }
    const uint64_t drop = xolotl::platform::ram_guard_drops();
    if (shed_park_pool()) park_shed_drop_ = drop;
    if (park_shed_drop_ == drop) {
        xolotl::core::Admission room;
        (void) capture_admit(0, untiered_park_floor(), &room);
        if (room.available >= std::max(room.guard_floor, room.floor)) return;
    }
    if (drop == shed_drop) return;
    shed_drop = drop;
    if (conversations) {
        const size_t parked = conversations->size();
        const size_t freed = conversations->clear();
        (void) conversations->take_freed();   // the guard reclaims the heap below
        size_t to_disk = 0;
        for (auto& sc : conversations->take_spilled())
            if (disk.enabled() && !disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec) &&
                disk.put(std::move(sc), disk_queue_cap()))
                ++to_disk;
        if (freed > 0)
            xolotl::log::info("xolotl serve", "RAM guard: %zu parked conversations (%zu MiB) leave RAM, %zu of them "
                              "to disk", parked, freed >> 20, to_disk);
        if (to_disk > 0) report_conversations();   // as above: nothing else carries the disk tier's figures out
    }
    const long long got = trim_ram();
    xolotl::log::info("xolotl serve", "RAM guard: memory given back, %lld MiB free now (%+lld MiB)",
                      (long long) (xolotl::platform::available_memory() >> 20), got);
}

long long Runtime::trim_ram() {
    const uint64_t before = xolotl::platform::available_memory();
    xolotl::platform::ram_guard_reclaim_now();   // the mapped experts view, whatever the reading
    if (const size_t pooled = xolotl::core::CheckpointBytes::allocator_type::release_pooled(); pooled > 0)
        xolotl::log::info("xolotl serve", "trim: freed %zu MiB of checkpoint blocks kept for reuse", pooled >> 20);
    xolotl::platform::release_free_heap();
    xolotl::platform::trim_working_set();
    const uint64_t after = xolotl::platform::available_memory();
    return ((long long) after - (long long) before) / (1ll << 20);
}

std::pair<long long, long long> Runtime::trim(bool deep, const char* why) {
    const long long before = (long long) (xolotl::platform::available_memory() >> 20);
    (void) shed_park_pool();
    size_t parked = 0, to_disk = 0, freed = 0, live = 0;
    if (conversations) {
        parked = conversations->size();
        freed = conversations->clear();
        for (auto& sc : conversations->take_spilled())
            if (disk.enabled() && !disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec) &&
                disk.put(std::move(sc), disk_queue_cap()))
                ++to_disk;
    }
    // between requests the live conversation also goes to the disk tier, so a restart resumes it from there
    if (deep && disk.enabled()) live = spill_to_disk(false, SIZE_MAX);
    const long long got = trim_ram();
    const long long after = (long long) (xolotl::platform::available_memory() >> 20);
    xolotl::log::info("xolotl serve", "trim (%s): %zu parked conversations (%zu MiB) left RAM, %zu to disk, %zu live "
                      "written to disk; %lld MiB free now (%+lld MiB, %+lld MiB from the give-backs)", why, parked,
                      freed >> 20, to_disk, live, after, after - before, got);
    return {before, after};
}

void Runtime::release_park_heap() {
    if (!conversations || conversations->take_freed() == 0) return;
    (void) xolotl::core::CheckpointBytes::allocator_type::release_pooled();
    xolotl::platform::release_free_heap();
}

bool Runtime::admit_streamed(uint64_t need, uint64_t floor, xolotl::core::Admission* verdict) {
    if (capture_admit(need, floor, verdict)) return true;
    if (!disk.enabled() || !conversations) return false;
    const auto t0 = Clock::now();
    const auto beat = [] { xolotl::core::progress_beat(); };
    // what holds RAM beside the parked conversations: the K/V kept for the next park, the images on their way to disk
    (void) conversations->take_reuse();
    for (auto& sc : conversations->take_spilled())
        if (!disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec)) disk.put(std::move(sc), disk_queue_cap());
    disk.flush(beat);
    const auto moved = xolotl::core::conversation_cache_to_store(
        *conversations, disk, std::max<int64_t>(disk_min_floor(), o.conversation_cache_min_tokens),
        [&](const xolotl::core::SavedConversation& c) {
            return disk_has(c.live.ids, c.live.imgs, c.checkpoints, c.cvec);
        },
        [&] {   // with what was just given up back at the OS
            (void) xolotl::core::CheckpointBytes::allocator_type::release_pooled();
            xolotl::platform::release_free_heap();
            return capture_admit(need, floor, verdict);
        },
        beat);
    if (moved.left > 0) {
        xolotl::log::info("xolotl serve", "conversation cache: %zu parked conversations (%zu MiB) leave RAM to admit "
                          "%llu MiB above the %llu MiB floor, %zu of them written to disk in %.0f ms", moved.left,
                          moved.bytes >> 20, (unsigned long long) (need >> 20), (unsigned long long) (floor >> 20),
                          moved.written, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        // Conversations this wrote to disk are counted in the store, and the store's figures leave the engine only on
        // report_conversations()'s line: without this the RAM tier's pressure emptying itself onto the disk tier is
        // a write the disk tier never tells anyone about.
        if (moved.written > 0) report_conversations();
    }
    return moved.admitted;
}

bool Runtime::ckd_inflight(const void* key) const {
    if (key == nullptr) return false;
    if (ckd.pending() == key || ckd_peer.pending() == key) return true;
    for (int i = 0; i < ckd_further_n; ++i) if (ckd_further[i].pending() == key) return true;
    return false;
}

void Runtime::ckd_finish() {
    // every card's key first: a failed part belongs to whichever checkpoint its bytes were saved into
    std::vector<const void*> keys;
    if (const void* dst = ckd.pending()) keys.push_back(dst);
    if (const void* dst = ckd_peer.pending()) keys.push_back(dst);
    for (int i = 0; i < ckd_further_n; ++i) if (const void* dst = ckd_further[i].pending()) keys.push_back(dst);
    std::string ce;
    bool ok = true;
    const bool any = !keys.empty();
    if (ckd.pending() != nullptr) ok = ckd.finish(ce);
    if (ckd_peer.pending()) {
        const xolotl::core::OnDevice on(ckd_peer_dev);
        ok = ckd_peer.finish(ce) && ok;
    }
    for (int i = 0; i < ckd_further_n; ++i) if (ckd_further[i].pending()) {
        const xolotl::core::OnDevice on(ckd_further_dev[i]);
        ok = ckd_further[i].finish(ce) && ok;
    }
    if (!any || ok) return;
    xolotl::log::error("xolotl serve", "%s", ce.c_str());
    // the failed checkpoint lives in one of the chains the pool trims: a turn checkpoint sits in its slot's
    std::vector<std::vector<ConvCheckpoint>*> chains{&checks};
    if (solo_out != nullptr) chains.push_back(&solo_out->checks);
    for (BSlot& s : bs) chains.push_back(&s.checks);
    for (std::vector<ConvCheckpoint>* ch : chains)
        ch->erase(std::remove_if(ch->begin(), ch->end(),
                                 [&](const ConvCheckpoint& k) {
                                     return std::find(keys.begin(), keys.end(), k.state_a.data()) != keys.end();
                                 }), ch->end());
}

bool Runtime::touch_check(int64_t to, ConvCheckpoint::Source source) {
    for (ConvCheckpoint& c : checks)
        if ((int64_t) c.ids.size() == to) {   // a turn end or the root outranks a stride that landed on it
            c.used = ++check_clock;
            if (source > c.source) c.source = source;
            return true;
        }
    return false;
}

void Runtime::keep_check(ConvCheckpoint&& c) {
    c.used = ++check_clock;
    checks.push_back(std::move(c));
    while ((int) checks.size() > o.prompt_cache) {
        std::vector<uint64_t> stamps;
        stamps.reserve(checks.size());
        for (const ConvCheckpoint& k : checks) stamps.push_back(k.used);
        const size_t victim = xolotl::program::conv_cache::eviction_victim(stamps.data(), stamps.size(), o.prompt_cache);
        if (ckd_inflight(checks[victim].state_a.data())) {
            ckd_finish();   // a failed save drops its own checkpoint: look again
            continue;
        }
        checks.erase(checks.begin() + (std::ptrdiff_t) victim);
    }
    trim_check_pool();
}

bool Runtime::capture_check(xolotl::model::ModelSession& s, int64_t to, ConvCheckpoint::Source source, const int32_t* ids,
                            std::vector<ImgKey> imgs, ConvCheckpoint& c) {
    c.source = source;
    c.ids.assign(ids, ids + to);
    c.imgs = std::move(imgs);
    xolotl::core::RunningState rs;
    state_refused = false;
    if (const xolotl::model::Result r = s.running_state(to, true, rs); !r.ok()) {
        err = r.message;
        state_refused = true;
        return false;
    }
    c.state_a.resize(rs.bytes());
    std::memcpy(c.state_a.data(), rs.head.data(), rs.head.size());
    // each card's part on its own device
    const std::vector<xolotl::core::SaveSegment> seg{{c.state_a.data() + rs.head.size(), rs.regions}};
    // every caller drains the pending save first (ckd_finish), so nothing but this checkpoint's own part is in flight here
    if (!ckd.save(seg, (cudaStream_t) rs.stream, c.state_a.data(), err)) return false;
    // a later card's part can fail while an earlier one is still on its way into these bytes, and the caller destroys
    // `c` (it is in no chain yet, so ckd_finish must not run here): let every part keyed to them land first
    const void* key = c.state_a.data();
    const auto settle = [this, key](std::string& fe) {
        if (ckd.pending() == key) ckd.finish(fe);
        if (ckd_peer.pending() == key) {
            const xolotl::core::OnDevice on(ckd_peer_dev);
            ckd_peer.finish(fe);
        }
        for (int i = 0; i < kFurtherCkpt; ++i) if (ckd_further[i].pending() == key) {
            const xolotl::core::OnDevice on(ckd_further_dev[i]);
            ckd_further[i].finish(fe);
        }
    };
    if (!rs.peer_regions.empty()) {
        const xolotl::core::OnDevice on(rs.peer_device);
        ckd_peer_dev = rs.peer_device;
        const std::vector<xolotl::core::SaveSegment> ps{{c.state_a.data() + rs.head.size() + rs.regions_bytes(), rs.peer_regions}};
        if (!ckd_peer.save(ps, (cudaStream_t) rs.peer_stream, c.state_a.data(), err)) {
            std::string fe;
            settle(fe);
            return false;
        }
    }
    size_t skip = rs.head.size() + rs.regions_bytes() + xolotl::core::RunningState::sum(rs.peer_regions);
    int fi = 0;
    for (const xolotl::core::RunningState::LaterCard& later : rs.further) {
        if (later.regions.empty()) continue;
        if (fi >= kFurtherCkpt) {
            ckd_further_n = fi;
            err = "a layer split runs on at most 8 cards";
            std::string fe;
            settle(fe);
            return false;
        }
        const xolotl::core::OnDevice on(later.device);
        ckd_further_dev[fi] = later.device;
        const std::vector<xolotl::core::SaveSegment> later_seg{{c.state_a.data() + skip, later.regions}};
        if (!ckd_further[fi].save(later_seg, (cudaStream_t) later.stream, c.state_a.data(), err)) {
            std::string fe;
            settle(fe);
            return false;
        }
        skip += xolotl::core::RunningState::sum(later.regions);
        ++fi;
    }
    for (int i = fi; i < ckd_further_n; ++i) if (ckd_further[i].pending()) {
        const xolotl::core::OnDevice on(ckd_further_dev[i]);
        if (!ckd_further[i].finish(err)) {
            std::string fe;
            settle(fe);
            return false;
        }
    }
    ckd_further_n = fi;
    return true;
}

void Runtime::note_state_refused(const char* what, const std::string& why) {
    static std::vector<std::string> said;
    const std::string key = std::string(what) + ": " + why;
    for (const std::string& k : said)
        if (k == key) return;
    said.push_back(key);
    xolotl::log::warn("xolotl serve", "%s skipped: %s (the conversation is read again when it returns)", what, why.c_str());
}

bool Runtime::slot_turn_checkpoint(int b) {
    BSlot& sl = bs[(size_t) b];
    if (o.prompt_cache <= 0) return true;
    ckd_finish();   // the save before this one lands first
    ConvCheckpoint c;
    if (!capture_check(slot_session(b), sl.p, ConvCheckpoint::kTurnEnd, sl.ids.data(), sl.imgs, c)) {
        if (!state_refused) return false;
        note_state_refused("a turn checkpoint", err);
        err.clear();
        return true;
    }
    c.used = ++check_clock;
    // Keep the root, the latest turn ends, and the optional media boundaries under the shared pool budget.
    const int64_t media_prefix = sl.imgs.size() > 1 ? sl.imgs.back().start : -1;
    const int64_t media_end = media_end_boundary(sl.imgs, sl.ids, o.image_pad_id, o.video_pad_id);
    const bool has_media_prefix = std::any_of(sl.checks.begin(), sl.checks.end(), [&](const ConvCheckpoint& k) {
        return (int64_t) k.ids.size() == media_prefix;
    });
    const bool has_media_end = media_end != media_prefix && std::any_of(sl.checks.begin(), sl.checks.end(), [&](const ConvCheckpoint& k) {
        return (int64_t) k.ids.size() == media_end && k.imgs == sl.imgs;
    });
    // the anchor stays beside the root and the latest turn ends; a new one replaces it
    if (sl.pend_anchor)
        for (ConvCheckpoint& k : sl.checks) k.anchor = false;
    const bool has_anchor = std::any_of(sl.checks.begin(), sl.checks.end(), [](const ConvCheckpoint& k) { return k.anchor; });
    const size_t most = xolotl::program::conv_cache::kSlotCheckpoints + (has_media_prefix ? 1 : 0) +
                        (has_media_end ? 1 : 0) + (has_anchor ? 1 : 0);
    while (sl.checks.size() >= most) {
        const size_t oldest = slot_checkpoint_victim(sl.checks, media_prefix, media_end);
        sl.checks.erase(sl.checks.begin() + (std::ptrdiff_t) oldest);
    }
    c.anchor = sl.pend_anchor;
    sl.checks.push_back(std::move(c));
    trim_check_pool();
    return true;
}

namespace {
// A checkpoint's running-state bytes, every card's part.
uint64_t state_bytes(const ConvCheckpoint& c) {
    uint64_t n = c.state_a.size() + c.state_b.size() + c.state_c.size() + c.state_d.size() + c.state_e.size();
    for (const ConvCheckpoint& p : c.stage_parts) n += state_bytes(p);
    return n;
}
}  // namespace

void Runtime::trim_check_pool() {
    if (checks_read) return;
    for (;;) {   // the pool every chain shares: the solo session's, the one a request in another slot set aside, every slot's
        std::vector<std::vector<ConvCheckpoint>*> chains{&checks};
        if (solo_out != nullptr) chains.push_back(&solo_out->checks);
        for (BSlot& s : bs) chains.push_back(&s.checks);
        std::vector<std::vector<uint64_t>> stamps(chains.size());
        size_t held = 0;
        uint64_t held_bytes = 0;
        for (size_t i = 0; i < chains.size(); ++i) {
            for (const ConvCheckpoint& k : *chains[i]) {
                stamps[i].push_back(k.used);
                held_bytes += state_bytes(k);
            }
            held += chains[i]->size();
        }
        const size_t most = xolotl::program::conv_cache::pool_most(o.prompt_cache, o.batch);
        if (held <= most && (check_bytes == 0 || held_bytes <= check_pool * check_bytes)) return;
        const auto [chain, at] = xolotl::program::conv_cache::pool_victim(stamps);
        std::vector<ConvCheckpoint>& ch = *chains[chain];
        if (ckd_inflight(ch[at].state_a.data())) {
            ckd_finish();   // a failed save drops its own checkpoint: look again
            continue;
        }
        ch.erase(ch.begin() + (std::ptrdiff_t) at);
    }
}

void Runtime::trace_error_dump() {
    auto& rec = xolotl::core::trace::Recorder::get();
    if (!rec.running()) return;   // no recorder, or none left: a dump here would push the useful ones out
    if (!xolotl::core::take_last_look()) return;   // this process's one look: an exit reached after this dump (a
                                                   // hard_exit calling last_look) must not write a second one
    rec.stop();   // dump_now wants the recorder's thread stopped; its last drain is the rings' last
    std::string path, e;
    if (rec.dump_now("error", path, e)) xolotl::log::warn("xolotl trace", "error dump %s", path.c_str());
    else xolotl::log::warn("xolotl trace", "error dump failed: %s", e.c_str());
}

int Runtime::execute() {
    init_stay_awake();
    xolotl::core::trace::bind_lane(0);   // this thread's events are lane 0's, the recorder's "command" lane
    if (const double s = xolotl::core::diagnostics().trace_ring_s; s > 0) {
        std::string rerr;
        const std::string dir = xolotl::core::diagnostics().trace_dir.empty() ? "xolotl-traces"
                                                                              : xolotl::core::diagnostics().trace_dir;
        if (!xolotl::core::trace::Recorder::get().start(s, dir, rerr))
            xolotl::log::warn("xolotl serve", "--trace-ring ignored: %s", rerr.c_str());
    } else if (xolotl::core::diagnostics().trace_gap_ms > 0) {
        xolotl::log::warn("xolotl serve", "--trace-gap-ms without --trace-ring: the gap trigger needs "
                          "--trace-ring and stays off");
    }
    // every abrupt exit (end_engine, a GPU-left-running hard_exit, a CUDA fault) gets its one bounded last look at the
    // rings through core::last_look; with no recorder running the dump returns at once
    xolotl::core::last_look_fn().store(&last_look_dump);
    if (const int code = init_before_input()) { trace_error_dump(); return code; }
    if (const int code = init_protocol()) { trace_error_dump(); return code; }
    if (const int code = announce()) { trace_error_dump(); return code; }
    if (const int code = init_after_input()) { trace_error_dump(); return code; }
    const int code = run_requests();
    if (code != 0) trace_error_dump();   // the ERR path that ends the engine; a clean exit (0) dumps nothing
    return code;
}

int Runtime::run_requests() {
    for (;;) {
        Flow flow = Flow::error;
        try {
            flow = dispatch();
        } catch (const std::bad_alloc&) {
            // A failed host allocation (Windows refuses one when the commit limit is reached while RAM still looks
            // free) ends the engine here, with its cause in the log and on the protocol, not as an unhandled C++
            // exception that the process reports as a crash.
            xolotl::log::error("xolotl serve", "out of memory: the host refused an allocation (%llu MiB free of RAM%s); "
                               "the engine stops", (unsigned long long) (xolotl::platform::available_memory() >> 20),
                               xolotl::platform::commit_headroom_note().c_str());
            std::printf("ERR out of memory: the host refused an allocation\n");
            std::fflush(stdout);
        }
        if (flow == Flow::error) {
            if (xolotl::core::gpu_left_running().load()) {   // the teardown would wait for the stuck window forever
                xolotl::log::error("xolotl serve", "the GPU did not finish a released window: ending without the CUDA teardown");
                xolotl::core::last_look("error");   // the recorder's last look before the process is gone
                std::fflush(stdout);
                std::fflush(xolotl::log::stream());
                xolotl::platform::hard_exit(1);
            }
            return 1;
        }
        if (flow == Flow::quit) return shutdown();
    }
}

// Whether the disk tier needs no new copy of a conversation: it is short (below the disk's minimum, which
// --conversation-cache-disk-min-tokens sets, or below --conversation-cache-min-tokens when that is higher),
// or all its checkpoints are restorable. With no checkpoints, a recent copy of the live prefix suffices.
bool Runtime::disk_has(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, bool cvec) {
    if ((int64_t) ids.size() < std::max<int64_t>(disk_min_floor(), o.conversation_cache_min_tokens)) return true;
    if (!cks.empty()) return disk.holds_checkpoints(cks, cvec);
    const auto m = disk.best(ids.data(), ids.size(), imgs, cvec);
    return m.tokens > 0 && m.tokens + kDiskStaleTokens >= (int64_t) ids.size();
}

int Runtime::shutdown() {
    if (xolotl::core::gpu_left_running().load()) {   // the teardown would wait for unconfirmed GPU work forever
        xolotl::log::error("xolotl serve", "the GPU did not confirm earlier work: ending without the CUDA teardown");
        xolotl::core::last_look("error");   // the recorder's last look before the process is gone
        std::fflush(stdout);
        std::fflush(xolotl::log::stream());
        xolotl::platform::hard_exit(1);
    }
    (void) drain_split_pipeline();
    stop_split_pipeline();
    // the conversations this process holds go to the disk tier before it ends
    if (disk.enabled()) {
        const auto t0 = Clock::now();
        const size_t written = spill_to_disk(true, SIZE_MAX);
        const auto st = disk.stats();
        xolotl::log::info("xolotl serve", "conversation cache: %zu conversations written to disk at exit in %.0f ms; "
                          "on disk %zu (%.2f GiB); since the start written %zu (%.2f GiB, %.2f GiB with the shared "
                          "files they reuse), read back %zu (%.2f GiB), evicted %zu, dropped %zu", written,
                          std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), st.files,
                          (double) st.bytes / 1073741824.0, st.written, (double) st.written_bytes / 1073741824.0,
                          (double) st.whole_bytes / 1073741824.0, st.restored, (double) st.read_bytes / 1073741824.0,
                          st.evicted, st.dropped);
    }
    at_exit();
    return 0;
}

}  // namespace xolotl::program::serve
