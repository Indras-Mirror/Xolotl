// src/program/serve/idle_expiry.hpp - when an idle conversation has had no turn for --conversation-idle-seconds, apart
// from the runtime, so the rule can be tested without an engine.
//
// The time is the wall clock's: the busy clock stands still while nothing runs, which is when an abandoned
// conversation waits.
#pragma once

#include <chrono>

namespace basalt::program::serve {

/// Wall seconds from `since` (when the conversation last became idle) to `now`; 0 for a zero `since` (never idle).
inline double idle_wall_seconds(std::chrono::steady_clock::time_point since, std::chrono::steady_clock::time_point now) {
    if (since == std::chrono::steady_clock::time_point{}) return 0.0;
    return std::chrono::duration<double>(now - since).count();
}

/// Whether a conversation idle since `since` has expired at `now` under `limit_s` seconds (0 or less: never).
inline bool idle_expired_at(std::chrono::steady_clock::time_point since, std::chrono::steady_clock::time_point now,
                            int limit_s) {
    return limit_s > 0 && idle_wall_seconds(since, now) >= limit_s;
}

}  // namespace basalt::program::serve
