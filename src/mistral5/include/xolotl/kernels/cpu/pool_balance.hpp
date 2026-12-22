// include/xolotl/kernels/cpu/pool_balance.hpp - wait-loop yielding and multi-L3 worker balancing for ExpertPool.
#pragma once

#include "xolotl/platform/compiler.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

namespace xolotl::kernels::cpu {

/// Pauses on short waits without reading the clock, then yields the core once every `yield_every` so a worker
/// preempted behind this spinner is not held up for a full OS scheduler slice.
template <class Period>
class YieldSpin {
public:
    explicit YieldSpin(Period yield_every) : yield_every_(yield_every) {}

    void operator()() {
        xolotl::platform::cpu_relax();
        if ((++spins_ & 63u) != 0) return;
        const auto now = std::chrono::steady_clock::now();
        if (!armed_) {
            armed_ = true;
            yield_at_ = now + yield_every_;
            return;
        }
        if (now >= yield_at_) {
            std::this_thread::yield();
            yield_at_ = now + yield_every_;
        }
    }

private:
    Period yield_every_;
    uint32_t spins_ = 0;
    bool armed_ = false;
    std::chrono::steady_clock::time_point yield_at_{};
};

/// Plans multi-core L3-cache group masks for `n_workers` pool threads across `l3_groups`, restricted to the allowed
/// primary physical cores in `allowed_cores` (which includes `host_core`).
///
/// Returns one CPU list per worker (each containing at least 2 CPUs so no worker is ever pinned to a single core),
/// or an empty vector when balancing does not apply (single L3 cache, hybrid CPU, worker count exceeding physical
/// cores so SMT threads remain available, or any active group narrower than two cores). Workers are interleaved across
/// groups proportionally to each group's capacity, reserving one core on the host thread's group so the unpinned host
/// thread has room without forcing cross-L3 collocation.
inline std::vector<std::vector<int>> plan_l3_worker_groups(int n_workers, int host_cpu,
                                                           const std::vector<std::vector<int>>& l3_groups,
                                                           const std::vector<int>& allowed_cores) {
    if (n_workers <= 1 || l3_groups.size() < 2 || allowed_cores.empty()) return {};

    int max_cpu = -1;
    for (int c : allowed_cores)
        if (c > max_cpu) max_cpu = c;
    if (max_cpu < 0) return {};

    std::vector<char> allowed((size_t) max_cpu + 1, 0);
    for (int c : allowed_cores)
        if (c >= 0) allowed[(size_t) c] = 1;

    std::vector<std::vector<int>> active;
    size_t host_g = 0;
    bool found_host_g = false;
    for (const auto& g : l3_groups) {
        std::vector<int> cur;
        for (int c : g) {
            if (c >= 0 && (size_t) c < allowed.size() && allowed[(size_t) c]) cur.push_back(c);
        }
        if (!cur.empty()) {
            if (!found_host_g && std::find(g.begin(), g.end(), host_cpu) != g.end()) {
                host_g = active.size();
                found_host_g = true;
            }
            active.push_back(std::move(cur));
        }
    }
    if (active.size() < 2) return {};
    // Keep every worker on a multi-core mask (never single-core pinning) and within one Windows processor group.
    int total_cores = 0;
    for (const auto& g : active) {
        if (g.size() < 2) return {};
        const int pgrp = g.front() / 64;
        for (int c : g)
            if (c / 64 != pgrp) return {};
        total_cores += (int) g.size();
    }
    if (n_workers > total_cores) return {};

    std::vector<int> quota(active.size(), 0);
    int total_quota = 0;
    for (size_t gi = 0; gi < active.size(); ++gi) {
        quota[gi] = (int) active[gi].size() - (gi == host_g ? 1 : 0);
        if (quota[gi] < 1) quota[gi] = 1;
        total_quota += quota[gi];
    }
    if (total_quota <= 0) return {};

    // Interleave workers proportionally across active L3 groups so any prefix 0..k-1 (from set_active_workers) stays
    // balanced across caches. Prefer groups with larger remaining relative capacity (non-host groups start first).
    std::vector<int> assigned(active.size(), 0);
    std::vector<std::vector<int>> plan((size_t) n_workers);
    for (int i = 0; i < n_workers; ++i) {
        size_t best = 0;
        bool have = false;
        for (size_t gi = 0; gi < active.size(); ++gi) {
            if (!have) {
                best = gi;
                have = true;
                continue;
            }
            // Compare (assigned[gi] + 1) / quota[gi] < (assigned[best] + 1) / quota[best] in exact integer arithmetic.
            const int64_t lhs = (int64_t) (assigned[gi] + 1) * quota[best];
            const int64_t rhs = (int64_t) (assigned[best] + 1) * quota[gi];
            if (lhs < rhs || (lhs == rhs && quota[gi] > quota[best])) best = gi;
        }
        ++assigned[best];
        plan[(size_t) i] = active[best];
    }
    return plan;
}

}  // namespace xolotl::kernels::cpu
