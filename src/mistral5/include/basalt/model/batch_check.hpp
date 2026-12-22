// include/basalt/model/batch_check.hpp - the batch conformance check every batching model passes (docs/architecture/batching.md):
// through the session interface only, so it names no model. `basalt --model FILE --max-running N --tokens-file F
// --diag-batch-check` runs it.
#pragma once

#include "basalt/model/adapter.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::model {

struct BatchCheck {
    int compared = 0;     ///< windows compared, row by row and their last logits
    int differ = 0;       ///< of them, those whose bits are not the solo window's
    int unstable = 0;     ///< windows a session's two runs alone from a fresh start gave different bits (check_batch)
    int control_differ = 0;   ///< windows of the control pass (the company pass run again) not bitwise the company pass's
    int staged_differ = 0;    ///< windows of the staged pass (stage 0 then stage 1) not bitwise the company pass's
    int overlap_differ = 0;   ///< windows of the overlapped pass (stage 0 beside the call before's stage 1) not bitwise the alone run's
    std::string report;   ///< one line per batch shape tried, and one per pass
    bool failed() const { return differ > 0 || unstable > 0 || control_differ > 0 || staged_differ > 0 || overlap_differ > 0; }
    std::string summary() const;   ///< the closing line: counts and PASSED or FAILED
};

/// Sessions ss[0..n) (n >= 2) of one batching model each read `prompt` from a different start (session i skips its first
/// i * 7 tokens). A window's bits can depend on the session's history (a drafter's or a recurrent layer's state moves with
/// every window), so a window is only compared with one that followed the same windows: each session's windows (1, 2 or 3
/// rows: its last token and drafts that are mostly rejected, fixed by the session's own window index) run alone from a fresh
/// start (the prompt read again from position 0), twice (the two runs must agree, else the session is not repeatable and
/// `unstable` counts it), and then all sessions start fresh and the same windows run in company, in several compositions
/// (all sessions in order, in reverse order: another leader and every segment elsewhere in the call, and each pair). Every
/// row's pick and each window's logits must be bitwise the alone run's: a row's bits do not depend on the other rows of its
/// call nor on its place among them. Then two more passes, each from a fresh start over the same calls in company: the
/// control (the company pass again: must be bitwise the first) and, when the sessions split their pipeline, the staged pass
/// (each call as stage 0 then stage 1: must be bitwise the company pass). When the sessions allow it (split_pipeline_overlap_check), a last pass runs two disjoint groups of sessions in turn, each call's stage 0 beside the stage 1 of the call before it on a second thread: each window must be bitwise the alone run's. Each session keeps its first pick after a window.
/// Error: a session failed.
Result check_batch(ModelSession* const* ss, int n, const std::vector<int32_t>& prompt, int steps, int64_t n_vocab, BatchCheck& out);

/// The mixed-step check: a prompt read and decode windows in the same step. Session ss[0] reads a prompt of several chunks of
/// the canonical grid (`prompt` repeated) alone, and its first window's picks and logits are kept. The other sessions read
/// `prompt` from their own starts. Then ss[0] reads the same prompt again from its start, its chunks on a worker thread, while
/// this thread runs rounds of the others: each round their windows alone (decode_window) and then as one batch, all beside the
/// chunk in flight. Every window must be bitwise its solo run, and ss[0]'s first window after the read bitwise the one after
/// the read alone: a prompt chunk's rows and a decode window's rows do not change each other's bits. n >= 3.
Result check_mixed(ModelSession* const* ss, int n, const std::vector<int32_t>& prompt, int64_t n_vocab, BatchCheck& out);

}  // namespace basalt::model
