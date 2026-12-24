// src/models/qwen4exp/load/late_bytes.hpp - what a serve start allocates on its main card after the expert cache is sized,
// from the pack's geometry and the flags alone. The start sizes its cache beside it (cache_size) and --gpu-plan counts
// it (memory_plan); neither reads a loaded object.
#pragma once

#include "xolotl/models/qwen4exp/decode/native_head.hpp"
#include "xolotl/models/qwen4exp/decode/layout.hpp"

#include <cstdint>

namespace xolotl::models::qwen4exp::generate {

/// The start's facts after its sessions, before its cache.
struct LateAsk {
    const xolotl::core::ModelGeometry* g = nullptr;
    const xolotl::core::NativeHead::Form* head = nullptr;   ///< the native head's form; null without one
    int64_t n_vocab = 0;
    int64_t k = 0;               ///< the routed experts a token reads
    int64_t max_cells = 0;       ///< the main session's cells (its first QSA state's)
    bool serve = false;
    bool one_card = true;        ///< the card holds the head and captures the solo windows' graphs
    bool slot0_is_solo = false;  ///< slot 0 is the solo session: its graphs beside the home session's
    bool mtp = false;            ///< the MTP drafter runs (its graphs)
    bool prompt_reads = false;   ///< the prompt path reads in chunks (--prefill-chunk > 0)
    int window_slots = 0;        ///< the slots whose sessions run the batch windows (init_slots); 0: none
    int64_t checkpoint_layers = 0;   ///< the first card's layers with a prompt cache (its spare running state); 0: none
    uint64_t draft_bind = 0;     ///< the drafter's bind (MtpDrafter, Dflash2Drafter, DmtpDrafter::bind_bytes)
    uint64_t pinned = 0;         ///< the host bytes locked after the cache (pinned_after_cache)
    uint64_t peer_prompt = 0;    ///< the main card's peer prompt-share buffers and host mappings
};

/// The verify windows' device buffers at `rows` rows: the window arena and, beside it, the slots' (init_slots).
uint64_t window_bytes(const LateAsk& a, int rows);

/// The late allocations at `rows` window rows and a batch-graph budget of `graph_budget` bytes, item by item.
struct LateBytes {
    uint64_t windows = 0;        ///< window_bytes
    uint64_t hist = 0;           ///< the penalty history
    uint64_t solo_graphs = 0;    ///< the home session's windows' graphs, and slot 0's
    uint64_t draft_graphs = 0;   ///< the MTP drafter's graphs
    uint64_t runtime = 0;        ///< the CUDA runtime's own (streams, modules, rounding)
    uint64_t checkpoint = 0;     ///< the deferred checkpoint copy's spare running state
    uint64_t pin_map = 0;        ///< the device side of the locked host memory's mapping
    uint64_t draft_bind = 0;
    uint64_t batch_graphs = 0;   ///< the batch windows' graphs the start captures: their budget when sizing, the measured take
                                 ///< (kBatchGraphBytes a count, within the budget) when counting what the start holds
    uint64_t first = 0;          ///< what the first requests add: the prompt path's scratch and the sampler's wide rows
    /// What the card holds by the time the start places the KV floor (everything above but `first`).
    uint64_t held() const {
        return windows + hist + solo_graphs + draft_graphs + runtime + checkpoint + pin_map + draft_bind + batch_graphs;
    }
};

/// The batch windows' graph budget at `rows` rows: what `left` beside every expert allows, at most kGraphBytesPerCount
/// for each of the rows' buckets; 0 without batch windows (`batch_windows`: the batch runs its windows on one card's
/// solo slot 0).
uint64_t batch_graph_budget(int rows, int64_t left, bool batch_windows);

/// `taken`: count the batch graphs as the start takes them (kBatchGraphBytes a count of `rows`' buckets, at most the
/// budget) rather than as the budget it sizes beside.
LateBytes late_bytes(const LateAsk& a, int rows, uint64_t graph_budget, bool taken);

/// What a server of `batch` >= 2 slots whose cache has no elastic KV tail leaves out of that cache for the slots' first use
/// (it cannot shrink later): the batch windows' graphs (`slot_windows`) past the `graph_budget` the start captures within,
/// and the other slots' block-drafter rings of `ring_set` bytes each (0: no block drafter on the batch windows), in whole
/// granules of `gran`. Counted beside `LateBytes::first`.
uint64_t batch_first_bytes(bool slot_windows, int rows, uint64_t graph_budget, int batch, uint64_t ring_set, uint64_t gran);

}  // namespace xolotl::models::qwen4exp::generate
