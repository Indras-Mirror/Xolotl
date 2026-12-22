// include/basalt/model/beside.hpp - a prompt read beside decode windows: the serving thread and the chunk's worker thread
// share these (session_engine.cpp read_beside, a model's paced prefill_chunk).
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

namespace basalt::model {

/// Set while the serving thread runs a round's short serial work (each session's drafts and their reads): a prompt chunk
/// reading beside (on another thread) launches no further layers until it clears, so those small launches find the card
/// free instead of queueing behind the chunk's long blocks. The chunk's bits do not change: the same launches, later.
inline std::atomic<bool>& beside_yield() {
    static std::atomic<bool> yield{false};
    return yield;
}

/// The step budget of a prompt read beside decode windows, in prompt tokens: vLLM's chunked-prefill policy (each step
/// serves every running request's rows first, drafts included, then prompt tokens up to max_num_batched_tokens, 2048 on a
/// card of this class). After each round of `rows` rows the chunk may read step_tokens(rows) prompt tokens, then the next
/// round runs, so no decoder waits longer than one step. A chunk reading beside spends a slice of its layers' share of its
/// rows from the credit and waits while it is spent.
constexpr int64_t kStepTokens = 2048;
inline int64_t step_tokens(int rows) { return kStepTokens > rows ? kStepTokens - rows : 0; }
inline std::atomic<int64_t>& beside_credit() {
    static std::atomic<int64_t> credit{0};
    return credit;
}
/// Set by the chunk while it waits for credit: the serving thread then runs the next step's round.
inline std::atomic<bool>& beside_waiting() {
    static std::atomic<bool> waiting{false};
    return waiting;
}

/// A slice of a chunk read beside decode windows: waits while a round's short work runs (beside_yield) or the step's credit
/// holds less than `cost` prompt tokens (beside_waiting set meanwhile), then spends them.
inline void beside_take(int64_t cost) {
    while (beside_yield().load(std::memory_order_acquire) || beside_credit().load(std::memory_order_acquire) < cost) {
        beside_waiting().store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    beside_waiting().store(false, std::memory_order_release);
    beside_credit().fetch_sub(cost, std::memory_order_acq_rel);
}

}  // namespace basalt::model
