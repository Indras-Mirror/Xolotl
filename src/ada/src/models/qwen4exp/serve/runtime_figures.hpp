// src/models/qwen4exp/serve/runtime_figures.hpp - the persistent driver over startup's loaded engine.
#pragma once

#include "xolotl/core/pooled_kv.hpp"
#include "pool_floor_room.hpp"
#include "xolotl/model/stage_tuner.hpp"
#include "xolotl/models/qwen4exp/decode/dflash2.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include "xolotl/models/qwen4exp/decode/dmtp.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "../../../program/serve/state.hpp"
#include "../load/dense_patch.hpp"
#include "../load/engine_local.hpp"
#include "xolotl/program/expert_spill.hpp"
#include "xolotl/program/grammar/guard.hpp"
#include "xolotl/platform/system.hpp"

#include <functional>
#include <optional>

namespace xolotl::core {
class ModelFile;
class MtpDrafter;
}  // namespace xolotl::core
namespace xolotl::kernels { class PleTable; }
namespace xolotl::kernels::cpu { class ExpertPool; }
namespace xolotl::vision { class CudaEncoder; }

namespace xolotl::models::qwen4exp {
struct Options;
namespace serve {

/// The reserve (MiB) that the pipelined batch's second chain takes beyond the model's spare, on the first card.
inline constexpr int kPipeReserveMib = 280;
/// The device memory a slot's set of solo window graphs is charged (every window width's graph and the commit's).
inline constexpr uint64_t kSoloGraphBytes = 48ull << 20;
/// The device memory the draft layer's graphs take (MtpDrafter::prewarm: each draft-head tier's, every window width).
inline constexpr uint64_t kDraftGraphBytes = 56ull << 20;
/// The device memory the CUDA runtime itself takes while the windows are set up: their streams and events, the kernel
/// modules their first launches load, the host buffers mapped for them, and the allocator's rounding of each buffer.
inline constexpr uint64_t kStartRuntimeBytes = 32ull << 20;
/// The device memory the first prompt read leaves allocated (the prompt path's MMQ scratch and its streams).
inline constexpr uint64_t kPromptLateBytes = 16ull << 20;
/// The device memory one batch-window row count's graphs take as the start captures them (Engine::warm_batch_graphs), as
/// measured on Qwen4-35B-A3B: 164 MiB for the 32 counts of 32 rows, 206 MiB for the 40 of 128 rows. The driver sizes a
/// graph's memory from its nodes, which no shape gives; the dry run counts this figure for each count the budget covers.
inline constexpr uint64_t kBatchGraphBytes = 21ull << 18;
/// The device memory the prompt path's cuBLAS handle and the verify windows' kernel tables take on the main card before
/// its cache is sized (Gemm::prepare_handle, Verifier::prepare_device), as measured on Qwen4-35B-A3B; the dry run counts
/// this figure.
inline constexpr uint64_t kPromptHandleBytes = 62ull << 20;
/// The penalty history's entries: a window of the widest penalty span for every row of the widest verify window.
inline constexpr size_t kHistSlots = (size_t) xolotl::program::serve::Runtime::kPenaltyWindowCap * (size_t) xolotl::kernels::kVerifyMaxT;

// All engine objects belong to startup and outlive run(). Callbacks borrow the same objects.
struct Context {
    Options& o;
    std::string& ppl_base;
    std::string& ppl_out;
    xolotl::core::ModelFile& model_file;
    std::vector<int64_t>& split_at;
    std::vector<int>& split_devs;
    bool& split_same;
    bool& multi_gpu;
    const bool& pipe_batch_want;
    const bool& no_spec;
    std::string& err;
    double& main_link_gbps;
    xolotl::core::ModelGeometry& g;
    int64_t& K;
    std::vector<std::pair<int32_t, int32_t>>& profile;
    double& peer_hot_share;
    std::vector<std::pair<int32_t, int32_t>>& profile_loaded;
    const bool& pf_borrow;
    xolotl::core::WeightTable& wt;
    int32_t*& d_mrope;
    std::vector<int32_t>& mrope_host;
    std::string& cvec_summary;
    std::string& ablate_summary;
    const DensePatch& dense_patch;   ///< the fine-tunes mixed into the projections
    xolotl::core::SessionState& ss;
    cudaStream_t& main_stream;
    void* const& main_cs;
    xolotl::kernels::PleTable& ple_table;
    xolotl::vision::CudaEncoder& vis_enc;
    std::vector<std::unique_ptr<engine_local::GpuStage>>& stages;
    engine_local::GpuStage* const& last_st;
    std::function<int(int64_t)> stage_of;
    std::vector<std::pair<int32_t, int32_t>>& profile_all;
    const int64_t& kv_floor;
    /// the KV floor's pool on each card (--kv-pool full|N; 0: CUDA0, k: stage k - 1), empty without one
    std::vector<std::unique_ptr<xolotl::core::SharedKvPool>>& kv_pools;
    std::vector<std::vector<engine_local::SlotSession>>& bslot_ss;
    std::vector<int64_t>& slot_cap;
    bool& slot0_is_solo;
    xolotl::core::MtpDrafter& mtp;
    const bool& mtp_on;
    xolotl::core::Dflash2Drafter& dflash2;   ///< the block drafter, in place of the MTP (df_on)
    const bool& df_on;
    const uint64_t window_arena_planned;   ///< the verify window's arena the auto cache was sized for (0: not sized)
    xolotl::core::DmtpDrafter& dmtp;   ///< the DMTP drafter: the MTP's T1 plus a block for T2..T7 (dm_on)
    const bool& dm_on;
    const xolotl::core::QsaState* const& mtp_kv;
    const int64_t& n_vocab;
    std::optional<xolotl::program::grammar::PackVocab>& grammar_vocab;
    xolotl::core::NativeHead& native_head;
    xolotl::core::NativeHead& mtp_head;
    xolotl::core::FileExpertSource& src;
    xolotl::core::ExpertSource*& srcp;
    xolotl::core::ExpertCache& xcache;
    xolotl::core::PeerExperts& peer;
    std::vector<std::unique_ptr<xolotl::core::PeerExperts>>& xpeers;
    engine_local::Drive& drive;
    std::vector<int32_t>& host_res;
    std::function<cudaError_t(int32_t*)> res_put;
    int32_t*& d_res;
    xolotl::core::TokenHits& thits;
    const bool& graph_hits;
    int64_t& auto_lend_pct;
    int64_t& auto_ceiling;
    xolotl::kernels::cpu::ExpertPool& pool;
    std::vector<std::unique_ptr<engine_local::PromptStage>>& pstages;
    std::function<int64_t()> read_cap;
    const int64_t& kSplitRefCells;
    int64_t& split_hand_rows;
    int64_t& split_chunk_cap;
    int64_t& split_peer_rows;
    std::function<engine_local::SplitPart(int64_t, int64_t, int64_t)> split_part;
    std::function<std::string(int, const std::vector<int>&)> split_layers_text;
    const std::vector<int>& split_cuts;
    xolotl::model::StageTuner& split_tuner;
    int& split_stages;
    xolotl::program::ExpertSpill& tier_spill;
    std::function<void()> report_expert_tiers;
};

// Serves until QUIT or stdin closes; returns the process exit code.
int run(Context& context);

}  // namespace serve
}  // namespace xolotl::models::qwen4exp
