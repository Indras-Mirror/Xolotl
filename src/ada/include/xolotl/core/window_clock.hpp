// include/xolotl/core/window_clock.hpp - header-only timers that say where a decode window's host time went, for
// every model: a Timer around each span adds its nanoseconds to that thread's own part total, and fill() hands the
// calling thread's parts (plus the process-wide side totals) to the serve code as WindowParts.
// The parts (gpu_wait, cpu_offload, launch) are per owner thread: only a thread holding an Owner adds to its own
// part totals, so several threads can own windows at the same time - a pool worker per card, a pipeline stage on
// another thread - and each window's parts count only its own thread's work, never another owner's.  fill() and
// read() see the parts of the thread that calls them, so they must run on the thread that owns the window (the serve
// code does).  A helper thread doing work for someone else's window takes no Owner, so its work goes to the side
// totals - and so does the owner thread's OWN work outside its Owner scope: a KV-room sync before the window, a
// drafter launch after it.  What a Timer adds to is decided by the t_owner flag, never by which thread runs.
// The side totals (side_gpu_wait, side_cpu) gather exactly that work done outside any window's Owner scope, on
// another thread or on the serve thread between windows, process-wide over every window, so they are informational
// only: they describe no one window, never count into a window's parts and never pick a cause.
// An owner Timer now costs two steady_clock reads and one plain add per call (an add with no Owner open stays a
// relaxed atomic): no allocation, locks, strings or syscalls (the hot-path rules of trace.hpp).  NVTX sees every span (a
// trace::Range is always open when XOLOTL_NVTX is on), but the flight recorder gets a ring event only for spans of
// at least kRingMinNs: one short span per layer per window on a MoE model would crowd the recorder's history with
// events no one looks at.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

#include "xolotl/core/trace.hpp"
#include "xolotl/core/window_parts.hpp"

namespace xolotl::core::window_clock {

enum class Part : uint8_t { gpu_wait, cpu_offload, launch };

// a Timer pushes a ring event only when its span reaches this (200 us): short spans would crowd the flight
// recorder's history - on a MoE model a Timer runs on every layer of every window, one event per layer per window
inline constexpr int64_t kRingMinNs = 200000;

// this thread's own running part totals in nanoseconds: per owner thread so concurrent owners don't cross-count;
// only the owning thread reads and writes them, so they need no atomics
inline thread_local int64_t gpu_wait{0};      ///< this thread waiting for the GPU
inline thread_local int64_t cpu_offload{0};   ///< this thread computing offloaded work
inline thread_local int64_t launch{0};        ///< this thread launching graphs/kernels
inline thread_local int64_t second_card{0};   ///< this thread waiting for a second card's experts (WaitSpan)
inline thread_local int64_t drive{0};         ///< this thread waiting for experts read from the file (WaitSpan)
// process-wide side totals in nanoseconds: work done outside any window's Owner scope - another thread's work, or a
// thread's own between its windows; informational only, so they only ever grow
inline std::atomic<int64_t> side_gpu_wait{0};  ///< waiting for the GPU outside any Owner scope
inline std::atomic<int64_t> side_cpu{0};       ///< offload and launch work outside any Owner scope

inline thread_local bool t_owner = false;   // this thread owns the window being timed

/// marks the current thread as the window owner for its scope; nesting works (the dtor restores the previous flag)
class Owner {
public:
    explicit Owner() : prev(t_owner) { t_owner = true; }
    Owner(const Owner&) = delete;
    Owner& operator=(const Owner&) = delete;
    ~Owner() { t_owner = prev; }

private:
    bool prev;
};

/// an open Owner adds to its thread's own part, no Owner adds to the process-wide side totals whichever thread runs
/// it (the owner thread's own work outside its Owner scope is side work too): gpu_wait on the side stays gpu_wait,
/// offloaded work and launches on the side are both host work and go to one side_cpu total
inline void add(Part p, int64_t ns) {
    if (t_owner) {
        switch (p) {
            case Part::gpu_wait: gpu_wait += ns; break;
            case Part::cpu_offload: cpu_offload += ns; break;
            case Part::launch: launch += ns; break;
        }
    } else if (p == Part::gpu_wait) {
        side_gpu_wait.fetch_add(ns, std::memory_order_relaxed);
    } else {
        side_cpu.fetch_add(ns, std::memory_order_relaxed);   // offloaded work and launches outside any Owner scope
    }
}

/// one span of one part: two clock reads and one add (plain with an Owner open, a relaxed atomic outside it);
/// the trace::Range keeps NVTX seeing every span, and the flight recorder gets a ring event only when the span
/// reaches kRingMinNs and the rings are on
class Timer {
public:
    explicit Timer(Part p) : part(p), site(site_of(p)), range(site), t0(trace::Clock::now()) {}
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
    ~Timer() {
        const trace::Clock::time_point t1 = trace::Clock::now();
        const int64_t ns = (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        add(part, ns);
        if (ns >= kRingMinNs && trace::ring_on.load(std::memory_order_relaxed))
            trace::push_event(0, trace::ns_of(t0), trace::ns_of(t1), (uint8_t) site, 0, -1);
    }

private:
    static trace::Site site_of(Part p) {
        switch (p) {
            case Part::gpu_wait: return trace::Site::gpu_wait;
            case Part::cpu_offload: return trace::Site::cpu_offload;
            case Part::launch: return trace::Site::launch;
        }
        return trace::Site::gpu_wait;   // unreachable
    }
    Part part;
    trace::Site site;
    trace::Range range;
    trace::Clock::time_point t0;
};

/// one wait of the window's owner added to `total` (second_card or drive); nothing without an Owner open
class WaitSpan {
public:
    explicit WaitSpan(int64_t& total) : total(total), t0(trace::Clock::now()) {}
    WaitSpan(const WaitSpan&) = delete;
    WaitSpan& operator=(const WaitSpan&) = delete;
    ~WaitSpan() {
        if (t_owner) total += (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(trace::Clock::now() - t0).count();
    }

private:
    int64_t& total;
    trace::Clock::time_point t0;
};

/// what the calling thread's windows have waited for so far, in ms: a reply's shares are the difference of two of these
struct Waits {
    double gpu = 0, cpu = 0, second = 0, drive = 0;
    Waits since(const Waits& a) const { return {gpu - a.gpu, cpu - a.cpu, second - a.second, drive - a.drive}; }
};
inline Waits waits() {
    return {(double) gpu_wait / 1e6, (double) cpu_offload / 1e6, (double) second_card / 1e6, (double) drive / 1e6};
}

struct Totals { int64_t gpu_wait, cpu_offload, launch, side_gpu_wait, side_cpu; };

/// the calling thread's own part totals plus the process-wide side totals; the parts are only meaningful on the
/// thread that owns a window
inline Totals read() {
    return {gpu_wait, cpu_offload, launch, side_gpu_wait.load(std::memory_order_relaxed),
            side_cpu.load(std::memory_order_relaxed)};
}

/// this thread's part totals and the process-wide side totals in milliseconds; host_ms is left alone (nothing times
/// it yet).  Call this on the thread that owns the window: the parts are per owner thread (the serve code does)
inline void fill(xolotl::core::WindowParts& p) {
    constexpr double kNsPerMs = 1e6;
    p.gpu_wait_ms = (double) gpu_wait / kNsPerMs;
    p.cpu_offload_ms = (double) cpu_offload / kNsPerMs;
    p.launch_ms = (double) launch / kNsPerMs;
    p.side_gpu_wait_ms = (double) side_gpu_wait.load(std::memory_order_relaxed) / kNsPerMs;
    p.side_cpu_ms = (double) side_cpu.load(std::memory_order_relaxed) / kNsPerMs;
}

}  // namespace xolotl::core::window_clock
