// pipe_gate.hpp - the gate between the serving thread and the stage-1 thread of the batch pipeline.
// open() marks a stage 0 that is done and not yet closed by its stage 1. enter()/close() bracket the stage-1 work on
// its thread. land() lets the serving thread wait until no stage 1 is open before the caches or the slots move.
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace xolotl::models::qwen4exp::serve {

class PipeGate {
public:
    /// A stage 0 is done: its stage 1 is still to run.
    void open() {
        std::lock_guard<std::mutex> g(m_);
        ++open_;
    }
    /// Stage 1 starts on this thread.
    void enter() {
        std::lock_guard<std::mutex> g(m_);
        owner_ = std::this_thread::get_id();
        entered_ = true;
    }
    /// Stage 1 ended; wakes the waiters.
    void close() {
        {
            std::lock_guard<std::mutex> g(m_);
            if (open_ > 0) --open_;
            entered_ = false;
        }
        cv_.notify_all();
    }
    /// True while stage 1 runs on the calling thread.
    bool entered_here() const {
        std::lock_guard<std::mutex> g(m_);
        return entered_ && owner_ == std::this_thread::get_id();
    }
    /// True when no stage 1 is open (at once on the stage-1 thread itself). Waits up to `limit`; on a timeout the gate
    /// is broken and every later call is false at once.
    bool land(std::chrono::milliseconds limit) {
        std::unique_lock<std::mutex> lk(m_);
        if (broken_) return false;
        if (open_ == 0 || (entered_ && owner_ == std::this_thread::get_id())) return true;
        if (cv_.wait_for(lk, limit, [this] { return open_ == 0; })) return true;
        broken_ = true;
        return false;
    }

private:
    mutable std::mutex m_;
    std::condition_variable cv_;
    int64_t open_ = 0;
    bool entered_ = false;
    bool broken_ = false;
    std::thread::id owner_{};
};

/// True when no expert of [lo, hi) is out of VRAM: a negative entry of the residency table is an expert with no slot.
/// The range is clamped to the table.
inline bool experts_home(const std::vector<int32_t>& res, int64_t lo, int64_t hi) {
    const int64_t end = std::min<int64_t>(hi, (int64_t) res.size());
    for (int64_t i = std::max<int64_t>(lo, 0); i < end; ++i)
        if (res[(size_t) i] < 0) return false;
    return true;
}

}  // namespace xolotl::models::qwen4exp::serve
