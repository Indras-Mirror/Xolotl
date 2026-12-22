// include/basalt/core/progress.hpp - whether a request is still moving, and where it is.
//
// The engine's host loop and the GPU wait on each other through flags; a protocol bug there does not crash, it
// spins forever (the GPU "100%", one CPU core busy, no tokens).  `--serve` runs a watchdog thread over this: a
// request whose heartbeat stops for `WATCHDOG_S` seconds (default 60; 0 = off) ends the engine with the
// stage it was stuck in, and the server starts it again instead of hanging.  Tokens, prompt chunks and verify
// windows beat; the stage is two relaxed stores per layer, which the token path does not notice.
#pragma once

#include "basalt/log.hpp"
#include "basalt/platform/process.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace basalt::core {

struct Progress {
    std::atomic<uint64_t> beats{0};
    std::atomic<bool> busy{false};
    std::atomic<const char*> where{"idle"};
    std::atomic<int64_t> detail{-1};
    std::atomic<int64_t> chunk{-1};      ///< the prompt chunk (its first position) a batched-read stage is in
    std::atomic<int64_t> since_ms{0};    ///< when `where` was set (steady clock): how long a stage has lasted
    std::atomic<uint64_t> ticks{0};      ///< layers served: a window that still moves, slowly, against one that stopped
};

inline int64_t progress_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// What the watchdog prints about a part of the engine when it fires (the expert pool, the verify window).
using DiagFn = void (*)(std::FILE*);
inline std::atomic<DiagFn>& diag_pool_fn() { static std::atomic<DiagFn> f{nullptr}; return f; }
inline std::atomic<DiagFn>& diag_verify_fn() { static std::atomic<DiagFn> f{nullptr}; return f; }
/// What a path that ends the engine runs first - it releases the GPU's spin waits on host flags (the verify
/// window's), so no kernel stays resident while the process goes away (a resident kernel can leave the GPU unusable).
inline std::atomic<DiagFn>& release_gpu_fn() { static std::atomic<DiagFn> f{nullptr}; return f; }
inline void release_gpu_waits(std::FILE* f) {
    if (auto fn = release_gpu_fn().load()) fn(f);
}
/// Set when a release's GPU did not finish: the CUDA teardown of an ending engine would wait for that work forever,
/// so an engine ending on an error leaves without it.
inline std::atomic<bool>& gpu_left_running() { static std::atomic<bool> f{false}; return f; }
/// What every abrupt exit runs once before it leaves - the serve code points it at the flight recorder's bounded
/// last dump (host-only work, bounded by the callee, and never called with a lock held).
using LastLookFn = void (*)(const char* why);
inline std::atomic<LastLookFn>& last_look_fn() { static std::atomic<LastLookFn> f{nullptr}; return f; }
inline std::atomic<bool>& last_look_done() { static std::atomic<bool> done{false}; return done; }
/// Takes the once flag: the winner of the exchange dumps, every other caller (two exits racing, a nested exit) has
/// already lost and returns at once - it never waits for the dump.
inline bool take_last_look() { return !last_look_done().exchange(true, std::memory_order_acq_rel); }
inline void last_look(const char* why) {
    const LastLookFn fn = last_look_fn().load();
    if (fn == nullptr) return;   // no recorder hooked up: nothing to look at
    if (!take_last_look()) return;
    fn(why);
}
/// Declared after the GPU's owners: a scope left (a return or an exception) with gpu_left_running() set ends the engine
/// there, before their teardown runs.
struct GpuLeftRunningExit {
    ~GpuLeftRunningExit() {
        if (!gpu_left_running().load()) return;
        basalt::log::error("basalt", "the GPU did not finish its work: ending without the CUDA teardown");
        last_look("error");   // the recorder's last look, before the process is gone
        std::fflush(stdout);
        std::fflush(basalt::log::stream());
        basalt::platform::hard_exit(1);
    }
};

inline Progress& progress() {
    static Progress p;
    return p;
}

inline void progress_at(const char* where, int64_t detail = -1, int64_t chunk = -1) {
    Progress& p = progress();
    p.where.store(where, std::memory_order_relaxed);
    p.detail.store(detail, std::memory_order_relaxed);
    p.chunk.store(chunk, std::memory_order_relaxed);
    p.since_ms.store(progress_now_ms(), std::memory_order_relaxed);
}

inline void progress_beat() { progress().beats.fetch_add(1, std::memory_order_relaxed); }
inline void progress_tick() { progress().ticks.fetch_add(1, std::memory_order_relaxed); }

/// The exit code of an engine a watchdog stopped (a stall), so the server's death note says so.
constexpr int kStallExit = 70;

/// Ends the engine on purpose: the recorder gets its one last look first (bounded by the callee, never waited for by
/// another exit), the GPU's spin waits are released next, so no kernel outlives the process, and the exit is a return,
/// not a fault.  A fault report of a process holding tens of GB of host and device memory is written
/// from that process's own memory, so it stays - and keeps the device memory - until the report finishes or is dropped.
[[noreturn]] inline void end_engine(int code) {
    last_look(code == kStallExit ? "stall" : "error");
    release_gpu_waits(basalt::log::stream());
    std::fflush(stdout);
    std::fflush(basalt::log::stream());
    basalt::platform::hard_exit(code);
}

}  // namespace basalt::core
