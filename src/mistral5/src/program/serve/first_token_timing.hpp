// src/program/serve/first_token_timing.hpp - where one request pass's time to its first token goes, by phase.
#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>

namespace basalt::program::serve {

/// Each mark charges the time since the previous mark to one phase, so the phases sum to the total. The clock starts
/// when the engine takes the request and stops at the first token it writes, from the request's own loop or a slot's.
struct FirstTokenTiming {
    using Clock = std::chrono::steady_clock;
    enum Phase {
        Wait,         ///< a save the previous request left lands
        Match,        ///< the prompt is matched against the live, slot, parked and stored conversations
        Ram,          ///< the RAM guard's wait
        Disk,         ///< a stored conversation is read from disk
        Park,         ///< the current and idle conversations are parked for room
        Restore,      ///< a slot's, a parked or a checkpointed conversation is mounted
        Kv,           ///< the prompt's KV room is backed
        Read,         ///< prompt chunks and pictures through the model's prompt path
        Slots,        ///< running slots' windows between this read's chunks
        Windows,      ///< the prompt's last part as decode windows (counted)
        Commit,       ///< those windows' commits
        Checkpoint,   ///< the conversation checkpoints the read takes
        PromptEnd,    ///< the prompt path's buffers given back
        Other,        ///< time between the named phases
        Setup,        ///< from the read's end to the first decode window
        First,        ///< the first window, to its token's write
        Count
    };

    explicit FirstTokenTiming(Clock::time_point start) : last(start) {}

    void mark(Phase phase, Clock::time_point now) {
        ms[phase] += std::chrono::duration<double, std::milli>(now - last).count();
        last = now;
    }
    /// The first token is out: the time since the last mark is its window's.
    void first_token(Clock::time_point now) {
        if (emitted) return;
        mark(First, now);
        emitted = true;
    }
    double total_ms() const {
        double total = 0;
        for (const double phase_ms : ms) total += phase_ms;
        return total;
    }
    /// The log text, without its tag.
    std::string line() const {
        char b[512];
        std::snprintf(b, sizeof b,
                      "to the first token %.0f ms: wait %.1f, match %.1f, ram %.1f, disk %.1f, park %.1f, restore %.1f, "
                      "kv %.1f, read %.1f, slots %.1f, windows %.1f (%lld), commit %.1f, checkpoint %.1f, prompt end %.1f, "
                      "other %.1f; decode setup %.1f, first window %.1f",
                      total_ms(), ms[Wait], ms[Match], ms[Ram], ms[Disk], ms[Park], ms[Restore], ms[Kv], ms[Read], ms[Slots],
                      ms[Windows], (long long) windows, ms[Commit], ms[Checkpoint], ms[PromptEnd], ms[Other], ms[Setup],
                      ms[First]);
        return b;
    }

    std::array<double, Count> ms{};
    Clock::time_point last;
    int64_t windows{};   ///< the decode windows that read prompt tokens
    bool emitted{};
};

}  // namespace basalt::program::serve
