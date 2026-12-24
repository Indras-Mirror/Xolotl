#pragma once

#include "xolotl/core/loader.hpp"
#include "xolotl/core/pooled_kv.hpp"
#include "xolotl/model/stage_tuner.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "dense_i8.hpp"
#include "dense_patch.hpp"
#include "helpers.hpp"
#include "xolotl/models/qwen4exp/decode/dflash2.hpp"
#include "xolotl/models/qwen4exp/decode/dmtp.hpp"

namespace xolotl::models::qwen4exp::generate {

// Startup phases keep their resources on the stack until the following phases return.
// This view borrows those resources without changing their construction or destruction order.
struct Context {
    // The start's one pass: the phases decide and allocate, and queue every byte they place in `reads`; the last of them
    // (prompt_split) places the plan, then runs `after` in order: what needs the bytes landed (checks, forms made from them).
    xolotl::core::LoadPlan* reads = nullptr;
    std::vector<std::function<bool(std::string&)>>* after = nullptr;
    xolotl::core::Loader* loader = nullptr;   ///< the pass's, prepared before anything is sized
    Options* o = nullptr;
    std::string* ppl_base = nullptr;
    std::string* ppl_out = nullptr;
    std::vector<xolotl::program::GpuCard>* chosen_cards = nullptr;
    xolotl::core::ModelSources* srcs = nullptr;
    xolotl::core::ModelFile* model_file = nullptr;
    const xolotl::core::PackFiles* pack_files = nullptr;
    const xolotl::core::ExpertFiles* expert_files = nullptr;
    bool* split_want = nullptr;
    std::vector<int64_t>* split_at = nullptr;
    std::vector<int>* split_devs = nullptr;
    bool* split_same = nullptr;
    const DenseI8* dense_i8 = nullptr;   ///< the int8 projections by layer (meta.dense_i8)
    const DensePatch* dense_patch = nullptr;   ///< the fine-tunes mixed into them
    LayerSplit* split = nullptr;   ///< gpu-mode split: the stages' cut, behind the shared SplitHooks driver
    bool* multi_gpu = nullptr;
    bool* pipe_batch_want = nullptr;
    const int* kPairMib0 = nullptr;
    const bool* no_spec = nullptr;
    xolotl::kernels::RopeScaling* rope_cfg = nullptr;
    std::string* err = nullptr;
    double* main_link_gbps = nullptr;
    xolotl::core::ModelGeometry* g = nullptr;
    int64_t* K = nullptr;
    std::set<std::string>* skip = nullptr;
    std::vector<std::pair<int32_t, int32_t>>* profile = nullptr;
    double* peer_hot_share = nullptr;
    std::vector<std::pair<int32_t, int32_t>>* profile_loaded = nullptr;
    const bool* pf_borrow = nullptr;
    const std::set<std::string>* skip_base = nullptr;
    const bool* stage_trim = nullptr;
    std::function<void (int64_t, int64_t, std::set<std::string> &)> add_foreign;
    std::set<std::string>* hc8_names = nullptr;
    uint64_t* pool_bytes = nullptr;
    uint64_t* model_bytes = nullptr;
    uint64_t* expert_total_bytes = nullptr;
    uint64_t* cuda0_fixed_bytes = nullptr;
    uint64_t cuda0_post_sessions_bytes = 0;   ///< CUDA0 fixed allocations after sessions() (drafter, head)
    void ** arena = nullptr;
    xolotl::core::WeightTable* wt = nullptr;
    int32_t ** d_mrope = nullptr;
    std::vector<int32_t>* mrope_host = nullptr;
    std::string* cvec_summary = nullptr;
    std::string* ablate_summary = nullptr;
    xolotl::core::SessionState* ss = nullptr;
    void ** sbuf = nullptr;
    cudaStream_t* main_stream = nullptr;
    void *const* main_cs = nullptr;
    xolotl::core::Doorbell* db = nullptr;
    xolotl::kernels::PleTable* ple_table = nullptr;
    xolotl::vision::CudaEncoder* vis_enc = nullptr;
    float ** d_parts = nullptr;
    std::vector<std::unique_ptr<GpuStage>>* stages = nullptr;
    GpuStage *const* last_st = nullptr;
    std::function<int(int64_t)> stage_of;
    std::vector<std::pair<int32_t, int32_t>>* profile_all = nullptr;
    const int64_t* kv_floor = nullptr;
    /// The KV floor (--kv-pool full|N) over the elastic KV: one pool a card (0: CUDA0, k: stage k - 1) whose reservoir
    /// the card's sessions take their pages from. Empty without a floor. Owned here so it outlives every session.
    std::vector<std::unique_ptr<xolotl::core::SharedKvPool>> kv_pools;
    std::vector<std::vector<SlotSession>>* bslot_ss = nullptr;
    std::vector<int64_t>* slot_cap = nullptr;
    uint64_t* slot_kv_cuda0 = nullptr;
    bool* slot0_is_solo = nullptr;
    xolotl::core::MtpDrafter* mtp = nullptr;
    const bool* mtp_on = nullptr;
    xolotl::core::Dflash2Drafter* dflash2 = nullptr;
    const bool* df_on = nullptr;
    uint64_t window_arena_planned = 0;   ///< the verify window's arena the auto cache was sized for (0: not sized)
    uint64_t pin_map_bytes = 0;          ///< per-card device page tables for portable pinned host memory
    xolotl::core::DmtpDrafter* dmtp = nullptr;
    const bool* dm_on = nullptr;
    const xolotl::core::QsaState *const* mtp_kv = nullptr;
    const int64_t* n_vocab = nullptr;
    std::optional<xolotl::program::grammar::PackVocab>* grammar_vocab = nullptr;
    xolotl::core::NativeHead* native_head = nullptr;
    xolotl::core::NativeHead* mtp_head = nullptr;
    float ** d_logits = nullptr;
    xolotl::core::FileExpertSource* src = nullptr;
    xolotl::core::ArenaExpertSource* arena_src = nullptr;
    xolotl::core::ExpertSource ** srcp = nullptr;
    std::optional<xolotl::kernels::cpu::ExpertPool>* pool_store = nullptr;
    uint64_t* auto_resident_bytes = nullptr;
    const xolotl::core::FileCache* file_cache = nullptr;
    std::function<uint64_t()> peer_prompt_bytes;
    xolotl::core::ExpertCache* xcache = nullptr;
    const int64_t* kv_tail_slots = nullptr;
    uint64_t* cache_fill_bytes = nullptr;
    std::function<int64_t(int)> peer_split_bytes;
    std::function<uint64_t()> peer_expert_room;
    xolotl::core::PeerExperts* peer = nullptr;
    std::vector<std::unique_ptr<xolotl::core::PeerExperts>>* xpeers = nullptr;
    TierPeers* peers = nullptr;   ///< gpu-mode peer: the tiers above, behind the shared PeerHooks driver
    Drive* drive = nullptr;
    std::FILE ** routing = nullptr;
    xolotl::core::SessionGraphs* gr = nullptr;
    float ** d_emb = nullptr;
    int ** d_next = nullptr;
    const xolotl::kernels::SamplerParams* sp = nullptr;
    std::vector<int64_t>* produced = nullptr;
    double* total_ms = nullptr;
    double* prefill_ms = nullptr;
    const Clock::time_point* t_start = nullptr;
    double* ttft_ms = nullptr;
    const int64_t* n_prompt = nullptr;
    int64_t* tok = nullptr;
    xolotl::core::TokenGraph* tgraph = nullptr;
    std::vector<int32_t>* host_res = nullptr;
    std::function<cudaError_t(int32_t *)> res_put;
    int32_t ** d_res = nullptr;
    xolotl::core::TokenHits* thits = nullptr;
    const bool* graph_hits = nullptr;
    double* ms_ple = nullptr;
    double* ms_embed = nullptr;
    double* ms_layers = nullptr;
    double* ms_head = nullptr;
    double* ms_readback = nullptr;
    double* ms_sample = nullptr;
    int64_t* phase_tokens = nullptr;
    std::function<void ()> measure_pinned_share;
    std::function<int64_t()> lend_pct_for_share;
    int64_t* auto_lend_pct = nullptr;
    const int64_t* kMaxAutoChunk = nullptr;
    int64_t* auto_ceiling = nullptr;
    std::function<int()> open_peer;   ///< 0, or the start's exit code
    const bool* adapt_fast_on = nullptr;
    int64_t* lend_from = nullptr;
    std::vector<std::pair<int32_t, int32_t>>* stage_held = nullptr;
    xolotl::kernels::cpu::ExpertPool* pool = nullptr;
    std::vector<std::pair<int32_t, int32_t>>* peer_only = nullptr;
    uint64_t* peer_only_bytes = nullptr;
    std::vector<std::unique_ptr<PromptStage>>* pstages = nullptr;
    std::function<int64_t()> read_cap;
    const int64_t* kSplitRefCells = nullptr;
    int64_t* split_hand_rows = nullptr;
    int64_t* split_chunk_cap = nullptr;
    int64_t* split_peer_rows = nullptr;
    std::function<engine_local::SplitPart(int64_t, int64_t, int64_t)> split_part;
    std::function<std::string (int, const std::vector<int> &)> split_layers_text;
    const std::vector<int>* split_cuts = nullptr;
    xolotl::model::StageTuner* split_tuner = nullptr;
    int* split_stages = nullptr;
    int64_t* spec_pos = nullptr;
};

int model(Context& context);
int layer_plan(Context& context);
int weights(Context& context);
int vision(Context& context);
int sessions(Context& context);
int sources(Context& context);
int cache_size(Context& context);
int cache_fill(Context& context);
int64_t elastic_kv_floor(Context& context);
void chain_b_off(Context& context, int dev);
int token_path(Context& context);
int resident_plan(Context& context);
int split_plan(Context& context);
int resident_load(Context& context);
int prompt_split(Context& context);
int dispatch(Context& context);
int prefill(Context& context);
int decode(Context& context);

}
