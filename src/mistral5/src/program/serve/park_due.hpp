// src/program/serve/park_due.hpp - how long the idle wait stays open for the next conversation to ripen for parking.
// The idle loop (commands.cpp) and the candidate list (session_park.cpp) meet in these two functions, so the decision
// about the wait's length is one place that a CPU test can call: the runtime's ladder needs a loaded model to reach.
#pragma once

#include <utility>
#include <vector>

namespace basalt::program::serve {

/// Seconds until the earliest entry of `idle` (idle-since seconds on the busy clock, as `idle_slots` returns them,
/// oldest first) has been idle for `grace` seconds; <0 when the list is empty, so nothing is waiting to ripen; and 0
/// when one is ripe already - the park ladder saw that candidate and did not take it (both tiers refused it, or its
/// KV is no more than its base), which is no reason to keep the idle wait open.
inline double park_due_after(const std::vector<std::pair<double, int>>& idle, double now, double grace) {
    double due = -1.0;
    for (const auto& candidate : idle) {
        const double left = grace - (now - candidate.first);
        if (left <= 0.0) return 0.0;                    // ripe and still standing there: the wait ends here
        if (due < 0.0 || left < due) due = left;        // the earliest to ripen, not the first in the list
    }
    return due;
}

/// The pipe wait that covers a candidate ripening `due` seconds from now. 0 for a `due` that gives the loop no reason
/// to stay open - nothing waiting, or something ripe the ladder will not take. The 50 ms guard is the wake's own
/// latency, so the loop wakes at the ripening rather than a whole timeout after it.
inline int park_wait_ms_for(double due) { return due <= 0.0 ? 0 : (int) (due * 1000.0) + 50; }

}  // namespace basalt::program::serve
