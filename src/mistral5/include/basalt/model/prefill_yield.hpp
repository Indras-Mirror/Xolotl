// include/basalt/model/prefill_yield.hpp - cooperative prompt reads at resumable chunk boundaries.
#pragma once

#include <functional>

namespace basalt::model {

struct PrefillYield {
    /// Called before another chunk is queued. True asks for a resumable return, not a cancellation.
    std::function<bool(int, int)> requested;
    /// Filled only after every queued row, running state and draft context has committed and workspaces are returned.
    int tokens = 0;
    int chunk_rows = 0;
};

/// Keep the original partition when a read continues: balancing the remainder would move its chunk boundaries.  A read
/// that resumes with less room than it started with (a wide read resuming in prompt windows beside decoding slots)
/// partitions its remainder anew.
inline int prefill_chunk_rows(int tokens, int capacity, int resumed = 0) {
    if (resumed > 0 && resumed <= capacity) return resumed;
    const int chunks = (tokens + capacity - 1) / capacity;
    return (tokens + chunks - 1) / chunks;
}

}  // namespace basalt::model
