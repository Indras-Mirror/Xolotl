#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <utility>

namespace basalt::core {

// The request's marks are independent of the sums reset by --profile.
struct DecodeHostTiming {
    using Clock = std::chrono::steady_clock;
    enum : int { kCommit = 4, kEmit = 5, kDraftLaunch = 7, kDraftWait = 8, kAdaptJoin = 16,
                 kObserve = 17, kApplyPending = 18, kWindowSetup = 19, kHostPhases = 20 };
    static constexpr const char* names[] = {
        "peer/copy sync", "profile read", "host sample", "run tail", "commit", "emit",
        "draft stage", "draft launch", "draft wait", "draft sync", "draft prof read",
        "run entry", "stage+ple", "dm_sync", "peer launch", "graph launch",
        "adapt join", "observe", "apply_pending", "window/penalty", "adapt thread",
        "", "", "", "", "", "", "", "commit GPU", "commit>draft", "verify>commit", ""
    };
    struct AdaptStats {
        uint64_t in_bytes{}, out_bytes{}, worker_ns{};
    };

    std::array<double, kHostPhases> ms{};
    Clock::time_point last{};
    inline static thread_local DecodeHostTiming* current = nullptr;

    struct Scope {
        DecodeHostTiming* previous;
        explicit Scope(DecodeHostTiming* timing) : previous(std::exchange(current, timing)) {}
        ~Scope() { current = previous; }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    };

    static void mark(int phase) {
        if (current == nullptr) return;
        const auto now = Clock::now();
        if (phase >= 0 && phase < kHostPhases && current->last != Clock::time_point{})
            current->ms[phase] += std::chrono::duration<double, std::milli>(now - current->last).count();
        current->last = now;
    }
};

}  // namespace basalt::core
