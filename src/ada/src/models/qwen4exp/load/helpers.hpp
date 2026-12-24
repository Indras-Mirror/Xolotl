#pragma once

#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "dependencies.hpp"

namespace xolotl::models::qwen4exp::generate {

using xolotl::models::qwen4exp::serve::vram_floor_mib;
using xolotl::models::qwen4exp::engine_local::kSatBoost;


using Clock = std::chrono::steady_clock;

using xolotl::models::qwen4exp::Options;
namespace cli = xolotl::models::qwen4exp::cli;
namespace engine_local = xolotl::models::qwen4exp::engine_local;
namespace serve_loans = xolotl::models::qwen4exp::serve;
using engine_local::Drive;
using engine_local::GpuStage;
using engine_local::JobRunner;
using engine_local::PromptStage;
using engine_local::SlotDelete;
using engine_local::SlotSession;
using engine_local::SplitDrive;
using engine_local::LayerSplit;
using engine_local::TierPeers;
using engine_local::drive_pool;
using engine_local::drive_pool_multi;
using engine_local::peer_hot_share_order;



std::string gib_text(uint64_t bytes);
int fatal_start_error(const std::string& text);
std::string vram_free_note();
// A checkpoint's bytes over every session (the primary, then each stage's) and each session's part the checkpoint pool
// reserves page-locked blocks of (0: none, for a session whose sizes are unknown or a part too small to pool).
void checkpoint_parts(const xolotl::core::ModelGeometry& g, const xolotl::core::SessionState& ss,
                      const std::vector<std::unique_ptr<GpuStage>>& stages, uint64_t& bytes, std::vector<uint64_t>& parts);
bool for_each_index_name(const xolotl::core::FileRange& index, const std::function<void(const std::string&)>& f);
/// The tensors the weight arena leaves out because another copy serves them: the native shards' projections, those the pack
/// holds as int8 copies (meta.dense_i8), the head and the token embedding; a PLE key the dense index holds in BF16 stays.
/// The start's arena and --gpu-plan's count.
bool arena_skip(const std::vector<std::string>& shards, const xolotl::core::Json& meta, const xolotl::core::PackFiles& pack,
                std::set<std::string>& skip, std::string& err);
int argmax(const std::vector<float>& v);
double pcie_frac_for_gbps(double gbps, double base);
int adapt_swaps_for_gbps(double gbps, int base, int floor);
int64_t stream_all_min_for_gbps(double gbps, int64_t base, int64_t cap);
double link_gbps(bool reproducible, std::string* how = nullptr);

// The resident RAM mode and the adaptive tier.  A swap copies `in` (held in RAM) into the slot of `out` (held only
// by that slot).  Before the slot is overwritten, `out`'s bytes are copied back from it into an exchange buffer, so
// the CPU computes `out` from RAM while the swap is in flight; when the swap has landed, `commit_exchanges` moves
// them into `in`'s place in RAM.  The RAM copy then again holds exactly the experts no core slot does, and no swap
// reads the file.  Swaps that need no exchange (`out` in the lend region is held in RAM already; or `in` is not) go
// on as before; ones beyond the buffers' room wait for a later round.  Runs on the adaptive tier's thread while the
// GPU commits and drafts: `copy_back(layer, out, slot, dst)` queues the copy of a slot of the layer's own cache (a layer
// split keeps one cache per card) into the buffer, and `wait` waits for every queued copy before the refills are queued.
template <class Swap, class CopyBack, class Wait>
bool resident_stage_swaps(xolotl::core::FileExpertSource& src, const std::vector<int32_t>& host_res, int64_t n_expert,
                          std::vector<Swap>& swaps, CopyBack&& copy_back, Wait&& wait) {
    if (!src.complement_ready() || swaps.empty()) return true;
    struct Staged { int32_t layer, in, out; int64_t q; };
    std::vector<Staged> staged;
    std::vector<Swap> kept;
    kept.reserve(swaps.size());
    const auto& lay = xolotl::kernels::cpu::expert_layout();
    for (const Swap& s : swaps) {
        if (!src.has_resident(s.layer, s.in) || src.has_resident(s.layer, s.out)) { kept.push_back(s); continue; }
        if (lay.has_per_expert(s.layer) && lay.blob_size(s.layer, s.out) > lay.blob_size(s.layer, s.in)) continue;
        const int64_t q = (int64_t) staged.size();
        if (q >= src.exchange_capacity()) continue;
        const int32_t slot = host_res[(size_t) s.layer * (size_t) n_expert + (size_t) s.out];
        if (slot < 0) continue;
        if (!copy_back(s.layer, s.out, slot, src.exchange_buffer(q))) return false;
        staged.push_back({s.layer, s.in, s.out, q});
        kept.push_back(s);
    }
    if (!staged.empty()) {
        if (!wait()) return false;
        for (const Staged& x : staged)
            if (!src.stage_exchange(x.layer, x.in, x.out, x.q)) return false;
    }
    swaps.swap(kept);
    return true;
}


}
