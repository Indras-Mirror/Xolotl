// src/models/qwen4exp/load/late_bytes.cpp - the late allocations of a serve start (late_bytes.hpp).
#include "late_bytes.hpp"
#include "split_budget.hpp"

#include "xolotl/core/ram_load.hpp"
#include "xolotl/kernels/sampler.hpp"
#include "xolotl/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "xolotl/models/qwen4exp/decode/verify.hpp"
#include "models/qwen4exp/serve/runtime_figures.hpp"

#include <algorithm>

namespace xolotl::models::qwen4exp::generate {

namespace {
/// The most a count of batch-window rows may take of the budget the start sets aside for their graphs.
constexpr int64_t kGraphBytesPerCount = 22ll << 20;
}  // namespace

uint64_t window_bytes(const LateAsk& a, int rows) {
    if (!a.serve) return 0;
    return xolotl::core::Verifier::arena_bytes(*a.g, a.head, a.n_vocab, a.k, a.max_cells, rows) +
           xolotl::core::Verifier::slots_arena_bytes(*a.g, a.k, a.window_slots, rows);
}

uint64_t batch_graph_budget(int rows, int64_t left, bool batch_windows) {
    if (!batch_windows) return 0;
    const int64_t counts = xolotl::core::Verifier::batch_graph_count(rows);
    return (uint64_t) std::max<int64_t>(0, std::min<int64_t>(left, counts * kGraphBytesPerCount));
}

LateBytes late_bytes(const LateAsk& a, int rows, uint64_t graph_budget, bool taken) {
    LateBytes b;
    b.pin_map = xolotl::core::pin_mapping_bytes(a.pinned);
    if (!a.serve) return b;
    b.windows = rows > 0 ? window_bytes(a, rows) : 0;
    b.draft_bind = a.draft_bind;
    b.runtime = serve::kStartRuntimeBytes + a.peer_prompt;
    if (a.prompt_reads) b.first += serve::kPromptLateBytes;
    if (a.one_card) {
        b.hist = serve::kHistSlots * sizeof(int32_t);
        b.solo_graphs = serve::kSoloGraphBytes * (a.slot0_is_solo ? 2 : 1);
        b.first += xolotl::kernels::sampler_wide_bytes((int) a.n_vocab);
    }
    if (a.mtp) b.draft_graphs = serve::kDraftGraphBytes;
    if (a.checkpoint_layers > 0)
        b.checkpoint = xolotl::core::conversation_checkpoint_bytes(*a.g, 0, a.checkpoint_layers) + xolotl::core::kRunningHeadBytes;
    b.batch_graphs = taken ? std::min<uint64_t>(graph_budget, (uint64_t) xolotl::core::Verifier::batch_graph_count(rows) *
                                                                  serve::kBatchGraphBytes)
                           : graph_budget;
    return b;
}

uint64_t batch_first_bytes(bool slot_windows, int rows, uint64_t graph_budget, int batch, uint64_t ring_set, uint64_t gran) {
    if (batch < 2) return 0;
    uint64_t b = 0;
    const uint64_t graphs = (uint64_t) xolotl::core::Verifier::batch_graph_count(rows) * (uint64_t) kBatchGraphReservePerCount;
    if (slot_windows && graphs > graph_budget) b += graphs - graph_budget;
    if (ring_set > 0) {
        gran = std::max<uint64_t>(gran, 1);
        b += (ring_set + gran - 1) / gran * gran * (uint64_t) (batch - 1);
    }
    return b;
}

}  // namespace xolotl::models::qwen4exp::generate
