// include/basalt/core/trace_ring.hpp - the per-lane SPSC event rings trace::Scope and trace::mark feed (the consumer
// is the flight recorder).  One fixed ring per orchestration lane: lane 0 is the command thread, lanes 1..15
// are reserved for the other orchestration threads.  The rings live in one static table, allocated once by
// enable_rings(), which may run while the producer threads already run, and freed by disable_rings() after the
// threads are joined; a ring is never owned by a
// thread_local, only the lane index is per thread.  A producer never blocks and never allocates: a full ring drops
// the new event (drop-newest) and counts it; an unbound thread's event is dropped the same way and counted in
// unbound_dropped().  With ring_on false (the default) a Scope/mark costs one relaxed bool load and
// a branch: no clock read, no store.  Header-only; no CUDA, no NVTX.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace basalt::core::trace {

/// One trace event, 32 bytes.  Times are steady_clock ns since its epoch (CLOCK_MONOTONIC, the clock nsys uses).
struct Event {
    uint64_t t0_ns = 0, t1_ns = 0;   ///< a mark has t1_ns == t0_ns
    int64_t payload = 0;
    uint8_t site = 0;                ///< trace::Site
    uint8_t kind = 0;                ///< 0 range, 1 mark
    uint8_t lane = 0;
    uint8_t pad = 0;
    int32_t slot = -1;
};
static_assert(sizeof(Event) == 32);

constexpr int kLanes = 16;               ///< 0 the command thread; 1..15 reserved (other orchestration threads)
constexpr size_t kRingEntries = 16384;   ///< per lane (512 KiB)

/// Single producer, single consumer, fixed power-of-two capacity, drop-newest.
class Ring {
public:
    explicit Ring(size_t entries) {   // entries rounded up to a power of two
        size_t cap = 1;
        while (cap < entries) cap <<= 1;
        buf_ = std::make_unique<Event[]>(cap);
        mask_ = cap - 1;
    }
    Ring(const Ring&) = delete;
    Ring& operator=(const Ring&) = delete;
    /// producer only; false (and ++dropped) when full
    bool push(const Event& e) {
        const uint64_t h = head_.load(std::memory_order_relaxed);   // only the producer writes it
        const uint64_t t = tail_.load(std::memory_order_acquire);   // the consumer's progress
        if (h - t >= mask_ + 1) { dropped_.fetch_add(1, std::memory_order_relaxed); return false; }
        buf_[(size_t) (h & mask_)] = e;
        head_.store(h + 1, std::memory_order_release);              // publishes the event at slot h
        return true;
    }
    /// consumer only; copies up to max oldest-first, frees them
    size_t drain(Event* out, size_t max) {
        const uint64_t h = head_.load(std::memory_order_acquire);   // the producer's progress
        const uint64_t t = tail_.load(std::memory_order_relaxed);   // only the consumer writes it
        uint64_t n = h - t;
        if (n > max) n = max;
        for (uint64_t i = 0; i < n; ++i) out[i] = buf_[(size_t) ((t + i) & mask_)];
        tail_.store(t + n, std::memory_order_release);              // frees the events up to t
        return (size_t) n;
    }
    uint64_t dropped() const { return dropped_.load(std::memory_order_relaxed); }
    size_t capacity() const { return mask_ + 1; }

private:
    std::unique_ptr<Event[]> buf_;
    size_t mask_;
    alignas(64) std::atomic<uint64_t> head_{0};   // written by the producer (release), read by the consumer (acquire)
    alignas(64) std::atomic<uint64_t> tail_{0};   // written by the consumer (release), read by the producer (acquire)
    alignas(64) std::atomic<uint64_t> dropped_{0};
};

/// set once by enable_rings, which may run while the producers already run: the store is release, so a producer
/// that sees it also sees the rings it allocated (push_event loads it with acquire).  Cleared by disable_rings
/// only after every producer AND the consumer (the flight recorder) are joined, never toggled again (a dump
/// request never flips it).  Scope/mark may read it relaxed for the "read the clock?" decision.
inline std::atomic<bool> ring_on{false};
constexpr uint8_t kUnbound = 0xFF;                    ///< thread_lane before bind_lane (or after an out-of-range bind)
inline thread_local uint8_t thread_lane = kUnbound;   ///< the calling thread's lane (bind_lane)
inline std::atomic<uint64_t> unbound_drops{0};        ///< events dropped because their thread bound no lane

/// the table, never destroyed, for the reason given at Recorder::get(): an exit with the recorder on must not free it
/// under the thread that may still be draining it or under a producer that may still push.  disable_rings() still
/// frees the rings themselves on a normal stop.
inline std::array<std::unique_ptr<Ring>, kLanes>& rings() {
    static auto* const table = new std::array<std::unique_ptr<Ring>, kLanes>();
    return *table;
}

/// the lane's ring, or nullptr (no such lane, or the rings are not enabled)
inline Ring* lane_ring(int lane) {
    return (lane >= 0 && lane < kLanes) ? rings()[(size_t) lane].get() : nullptr;
}

/// allocates every lane's ring, then sets ring_on with release; once, at any time (the recorder may enable the
/// rings while the producers already run)
inline void enable_rings(size_t entries = kRingEntries) {
    for (int lane = 0; lane < kLanes; ++lane) rings()[lane] = std::make_unique<Ring>(entries);
    ring_on.store(true, std::memory_order_release);
}

/// clears ring_on and frees the rings; only after every producer AND the consumer are joined (see ring_on)
inline void disable_rings() {
    ring_on.store(false, std::memory_order_relaxed);
    for (auto& r : rings()) r.reset();
}

/// binds the calling thread to a lane; out of [0, kLanes) it unbinds (kUnbound)
inline void bind_lane(int lane) {
    thread_lane = (lane >= 0 && lane < kLanes) ? (uint8_t) lane : kUnbound;
}

/// steady_clock ns since its epoch (CLOCK_MONOTONIC, the clock nsys uses)
inline uint64_t now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

/// events dropped because their thread bound no lane (or bound one out of range)
inline uint64_t unbound_dropped() { return unbound_drops.load(std::memory_order_relaxed); }

/// builds the event with lane = thread_lane and pushes it to that lane's ring; a no-op with ring_on false;
/// an unbound thread's event is dropped and counted in unbound_dropped()
inline void push_event(uint8_t kind, uint64_t t0_ns, uint64_t t1_ns, uint8_t site, int64_t payload,
                       int32_t slot = -1) {
    if (!ring_on.load(std::memory_order_acquire)) return;   // acquire: seeing the flag means seeing the rings
    const uint8_t lane = thread_lane;
    if (lane >= kLanes) { unbound_drops.fetch_add(1, std::memory_order_relaxed); return; }   // unbound thread
    Ring* const r = rings()[lane].get();
    if (r == nullptr) return;
    const Event e{t0_ns, t1_ns, payload, site, kind, lane, 0, slot};
    r->push(e);
}

}  // namespace basalt::core::trace
