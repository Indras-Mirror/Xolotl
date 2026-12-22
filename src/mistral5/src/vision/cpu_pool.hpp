// src/vision/cpu_pool.hpp - persistent worker pool for CPU vision kernels.
#pragma once

#include <memory>
#include <type_traits>

namespace basalt::vision {

/// Runs `thunk(ctx, lo, hi)` over disjoint `[lo, hi)` shards partitioning `[0, units)` with up to `threads` threads.
/// Shard 0 executes inline on the calling thread; additional shards run on persistent pool workers.
/// Nested or concurrent calls while the pool is busy execute inline to avoid deadlock and oversubscription.
void vision_parallel_for_raw(int units, int threads, void (*thunk)(void*, int, int), void* ctx);

template <class Fn>
inline void vision_parallel_for(int units, int threads, Fn&& fn) {
    if (units <= 0) return;
    const int n = threads < 1 ? 1 : (threads > units ? units : threads);
    if (n == 1) {
        fn(0, units);
        return;
    }
    using F = std::remove_reference_t<Fn>;
    auto thunk = [](void* p, int lo, int hi) { (*static_cast<F*>(p))(lo, hi); };
    vision_parallel_for_raw(units, n, thunk, const_cast<void*>(static_cast<const void*>(std::addressof(fn))));
}

}  // namespace basalt::vision
