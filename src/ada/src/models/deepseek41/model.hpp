// src/models/deepseek41/model.hpp - a loaded DeepSeek-V4.1 pack: dense tensors on the GPU, the experts section and the
// Engram table as file ranges. gpu-mode split (model/split_hooks.hpp) divides the layers between two cards: card 0 runs the
// first layers, card 1 the rest with the output head, and the drafter rides with whichever card's expert tier the byte
// balance leaves the larger slots (cards(), card_of()).
#pragma once

#include "xolotl/kernels/ablation.hpp"
#include "xolotl/kernels/lora.hpp"
#include "xolotl/core/expert_tier.hpp"
#include "xolotl/core/pooled_kv.hpp"
#include "xolotl/core/ram_table.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/model/adapter.hpp"
#include "xolotl/model/batch_driver.hpp"
#include "xolotl/model/memory_plan.hpp"
#include "xolotl/model/split_hooks.hpp"
#include "xolotl/ngram/ple_reader.hpp"
#include "xolotl/models/deepseek41/attn_index.hpp"
#include "xolotl/models/deepseek41/vision.hpp"
#include "xolotl/vision/mmproj.hpp"
#include "models/deepseek41/card_window.hpp"
#include "models/deepseek41/pack.hpp"
#include "models/deepseek41/prompt_host.hpp"
#include "models/deepseek41/prefill_plan.hpp"

#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace xolotl::core {
class ExpertTier;
struct ExpertTierSpec;
}

namespace xolotl::kernels::cpu {
class ExpertPool;
}

namespace xolotl::models::deepseek41 {

struct DevTensor {
    void* ptr = nullptr;
    int type = 0;
    uint64_t bytes = 0;
    int device = 0;
    std::vector<uint64_t> shape;
};

/// y[c][r] = W[r] . x[c] for `ncols` float columns, quantized through `scratch_q8_1`, whatever W's type.
inline void dense_f32(const DevTensor& w, const float* x, void* scratch_q8_1, float* y, int n_in, int n_out, int ncols,
                      void* stream) {
    kernels::native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    kernels::native_mmvq(w.type, w.ptr, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

class DsparkDrafter;

/// The most second cards whose expert tiers a start uses (gpu-mode peer takes no more cards than the main card and these).
constexpr int kMaxSecondCards = 4;

/// The drafter's weights ride with the card that runs it (context_policy.hpp's choose_drafter_card): its scratch takes
/// this much beside them whatever the session count.
constexpr uint64_t kDrafterScratch = 1ull << 30;
/// The device bytes `name` takes as it loads (the tensor loop's own roundings: the BF16 routers widen to F32).
uint64_t tensor_dev_bytes(const std::string& name, const TensorRef& t);
/// The device bytes the drafter's weights take on its card (its scratch is kDrafterScratch beside them): the dspark
/// section's tensors at their payload sizes, each expert matrix scaled to the kept experts when a ranking profile trims
/// it and padded as dspark_load.cpp allocates it.
bool dspark_weight_bytes(const Pack& pack, int draft_experts, const std::string& profile_dir, uint64_t& bytes, std::string& err);
/// The device bytes of a session's drafter feature rows (DsparkDrafter::feature_floats over its window), 0 for a pack with
/// no drafter.
uint64_t dspark_feature_bytes(const Pack& pack);
/// Whether a drafter's file holds only some of its experts (tools/draft_train writes such files): it has made the choice --draft-experts makes.
bool dspark_file_is_trimmed(const GgufFile& g);

/// The dense products of a layer a LoRA adapter can sit beside, in the order of XOLOTL_LORA_GAINS.
enum class LoraSite { Qa, Qb, Kv, Oa, Ob, Gate, Up, Down };
constexpr int kLoraSites = 8;

class DsModel final : public model::LoadedModel, private model::SplitHooks {
public:
    ~DsModel() override;
    /// The dense tensors (every one but the token embedding, read per token from the file), the context, the sessions and
    /// then the expert tier, sized from what they leave; every read queued in `reads`.
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    /// The expert tier, its experts landed: pinned, its copies seeded and grown.
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    /// The start's reads while it plans (null after): what the sessions' shared parts (the tier, the drafter) queue into.
    core::LoadPlan* planning() const { return planning_; }

    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_ ? ctx_ : ctxp_default(); }
    /// The second cards are the expert tier's (model/peer_hooks.hpp).
    model::PeerHooks* peer() const override;
    /// What each card holds of a split, for the start line (model/multi_gpu.hpp gpu_parts_line).
    std::string gpu_report(int card) const override;
    /// Fixes the context from --max-context (`set`) or the model's maximum, bounded by the free device memory. Called
    /// once the dense tensors are allocated, before a session is made. False with `err` when the request cannot be honoured.
    bool resolve_context(int64_t requested, std::string& err);
    /// The caches' format (--kv); set before resolve_context.
    CacheFormat cache_format() const { return cache_format_; }
    void set_cache_format(CacheFormat f) { cache_format_ = f; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    /// Device tensor `blk.<layer>.<suffix>` or a global name; null when absent.
    const DevTensor* tensor(const std::string& name) const;
    const DevTensor* tensor(int layer, const char* suffix) const { return tensor("blk." + std::to_string(layer) + "." + suffix); }
    /// The layer's ablation (--ablate; q null: none): site 0 its attention's output, site 1 its shared expert's.
    kernels::Abl abl(int il) const { return abl_.empty() ? kernels::Abl{} : abl_[(size_t) il]; }
    /// What is added to the layer's attention output, times the session's strength (XOLOTL_STEER=FILE[:SCALE]; null: nothing).
    /// XOLOTL_STEER_LIVE=1: reads the steering file again when it has changed; called before a prompt's first chunk, never inside an answer.
    void refresh_steering();
    /// XOLOTL_EXPERT_BIAS=FILE: values added to every layer's expert-selection bias (KEP1, i32 layers, i32 experts, then
    /// f32 [layers][experts]); a large negative one takes the expert out. Selection only, the weights stay the router's.
    /// Read before the first prompt and again when the file has changed; removing the file gives the pack's bias back.
    void refresh_expert_bias();
    /// The layer's LoRA adapter beside one of its dense products (XOLOTL_LORA=FILE[:SCALE]; none: no adapter).
    kernels::Lora lora(int il, LoraSite s) const { return lora_.empty() ? kernels::Lora{} : lora_[(size_t) il * kLoraSites + (size_t) s]; }
    /// XOLOTL_LORA_GAINS=FILE: n_layers x kLoraSites numbers, each product's share of the adapter's strength (layer by layer, in LoraSite's
    /// order); read before a prompt's first chunk when the file has changed, never inside an answer.
    void refresh_lora();
    const float* steer(int il) const { return steer_.empty() ? nullptr : steer_[(size_t) il]; }
    bool steers() const { return !steer_.empty(); }
    /// The strength of a request that names none.
    float steer_scale() const { return steer_scale_; }
    /// XOLOTL_STEER_SKIP=FILE (one byte a token id): a written token of byte 1 runs without the push (numbers and the signs of a
    /// calculation: under it the last digits come out wrong), one of byte 2 only behind a token of byte 1 (the point in 1.5).
    bool steer_skips() const { return steers() && !steer_skip_.empty(); }
    bool steer_skip(int32_t token, int32_t before) const {
        const auto of = [&](int32_t t) { return t >= 0 && (size_t) t < steer_skip_.size() ? steer_skip_[(size_t) t] : (uint8_t) 0; };
        return of(token) == 1 || (of(token) == 2 && of(before) == 1);
    }
    /// 2-bit proxy and shared scratch for kernels::q6k_vhead (live on card_device(head_card())); null when absent.
    void* vhead_proxy() const { return vhead_proxy_; }
    void* vhead_ws() const { return vhead_ws_; }
    /// One token-embedding row, dequantised into `out` (n_embd floats).
    bool embedding_row(int32_t token, float* out, std::string& err) const;
    /// Asks the OS file cache for the whole token embedding: a window reads a row per token, the drafter's anchor
    /// first, and a row the cache lacks waits for the disk.
    void warm_token_table() const;
    ngram::PleReader& engram_reader() const { return *engram_; }
    int experts_fd() const { return experts_fd_; }
    const std::string& path() const { return path_; }
    /// Diagnostics (off by default): replay recorded expert outputs; dump per-layer tensors.
    const std::string& diag_dump() const { return diag_dump_; }
    void set_diag_dump(std::string dump) { diag_dump_ = std::move(dump); }
    /// Fixed expert-tier sizes per layer for repeatable runs (-1 = sized from free memory).
    int diag_tier_ram() const { return diag_tier_ram_; }
    int diag_tier_vram() const { return diag_tier_vram_; }
    void set_diag_tier(int ram, int vram) { diag_tier_ram_ = ram; diag_tier_vram_ = vram; }
    /// The expert tier and the pinned rows it shares with a second card: one per model card of a layer split, whatever the sessions.
    struct SharedTier {
        std::shared_ptr<core::ExpertTier> tier;
        float* h_x = nullptr;
        float* h_rows = nullptr;
    };
    SharedTier& shared_tier(int card = 0) const { return shared_tier_[(size_t) card]; }
    /// Card `card`'s decode indexer workspace (it grows with the context): one call's scratch, so every session's ops share it
    /// (a session call syncs before it returns); allocated by the first session's ops on the card.
    std::shared_ptr<void>& decode_iws(int card) const { return decode_iws_[(size_t) card]; }
    /// What every session's windows share on card `card`: windows run one at a time, each to its end, so their rows, the
    /// attention's and the experts' scratch (the layer ops') and the window rows (the session's) live once a card, sized for a
    /// batch window. Made by the first session on the card.
    std::shared_ptr<void>& ops_scratch(int card) const { return ops_scratch_[(size_t) card]; }
    std::shared_ptr<void>& window_rows(int card) const { return window_rows_[(size_t) card]; }
    /// The session whose short read's workspaces stay between its reads (the tier plans room for one such set): a session
    /// about to make prompt workspaces has the holder give its set back first.
    void*& short_prompt_holder() const { return short_holder_; }
    /// Card `card`'s KV pool: the compressed caches of every session whose layers stand on it, sized at the start from what
    /// the weights and the sessions leave (the expert tier gives its copies way to the caches as before).
    core::SharedKvPool& kv_pool(int card) const { return kv_pool_[(size_t) card]; }
    /// What the sessions' batch windows share (model/batch_driver.hpp).
    model::BatchShared& batch_shared() const { return batch_; }
    /// The drafter the sessions share, while one holds it.
    std::weak_ptr<DsparkDrafter>& shared_drafter() const { return shared_drafter_; }
    /// The sessions that will hold a context each.
    int sessions() const { return tiers_.sessions > 0 ? tiers_.sessions : 1; }
    /// Rows of the sessions' batch windows (model::batch_window_rows): every session's window side by side, at most kMaxRows.
    int batch_rows() const { return deepseek41::window_rows(sessions()); }
    /// What the flags ask of the expert tiers.
    const model::LoadRequest& tiers() const { return tiers_; }
    void set_tiers(const model::LoadRequest& req) { tiers_ = req; }
    /// The CUDA device the dense tensors live on.
    int device() const { return device_; }
    /// The cards the run splits its layers over: 1, or 2 with gpu-mode split.
    int cards() const { return cut_ > 0 ? 2 : 1; }
    /// The card that runs layer `l` and owns its caches (0 with one card).
    int card_of(int l) const { return cut_ > 0 && l >= cut_ ? 1 : 0; }
    /// The CUDA device card `card` runs on (the main device with one card, and with --diag-gpu-same for both).
    int card_device(int card) const { return card == 0 || second_ < 0 ? device_ : second_; }
    /// The layer card 1's part starts at (0: no split).
    int split_at() const { return cut_; }
    /// The card that runs the output head, the logits and the sampling: the second one with a split.
    int head_card() const { return cut_ > 0 ? 1 : 0; }
    /// The card the drafter runs on: the head card, or the first one where the split's byte balance leaves the larger
    /// expert slots (context_policy.hpp's choose_drafter_card); 0 without a split.
    int drafter_card() const { return cut_ > 0 ? drafter_card_ : 0; }
    /// The sizes the prompt path's workspaces depend on.
    prefillp::Dims prompt_dims() const;
    /// Device bytes of the compressed caches of a full context.
    uint64_t context_bytes() const;
    /// Device bytes of card `card`'s compressed caches of a full context (its kv-source layers only).
    uint64_t context_bytes(int card) const;
    /// Device bytes the caches of a full context take beyond what the load reported for a new sequence.
    uint64_t context_room() const { return context_room_; }
    /// Positions a new sequence keeps backed of `backed` (prefill_plan.hpp's keep_positions with this model's caches).
    int64_t keep_positions(int64_t backed) const;
    /// ... of card `card`'s caches.
    int64_t keep_positions(int64_t backed, int card) const;
    /// Opens the image projector: the diagnostic standalone file when set, else the pack's vision section.
    /// False with `err` set when neither exists.
    bool open_mmproj(vision::Mmproj& mp, std::string& err) const;
    /// The dry run of a start (memory_plan.hpp).
    static void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);
    /// The device bytes a card's sessions take before its expert tier opens: the tier's expert staging.
    uint64_t session_bytes() const;
    /// The device bytes of the rows a session keeps in its fixed region of card `card`'s KV pool beside its layers' state:
    /// the logits on the head card and, drafting, the drafter's feature rows (`logits_only`: the logits alone).
    uint64_t session_rows_bytes(int card, bool logits_only = false) const;
    /// The device memory a session past the first allocates on card `card` beside its pool pages (its ops' rotary
    /// frequency tables; the scratch and window rows are the first session's), which the start takes out of the card's
    /// pool budget for each such slot and --gpu-plan counts the same way.
    uint64_t slot_buffer_bytes(int card) const;
    /// The KV floor (--kv-pool full|N) on card `card` (core::KvFloorShape) from the pack and the flags alone, the one the
    /// start holds and --gpu-plan lays out: a conversation maps a session's fixed region of the card's pool and its
    /// kv-source layers' compressed rows; the expert tier, opened after it, keeps its least placement beside the staging.
    core::KvFloorShape kv_floor_shape(int card) const;
    /// What card `card`'s expert tier leaves free beside its slots (ExpertTier::Reserve).
    core::ExpertTier::Reserve tier_reserve(int card) const;
    /// What card `card`'s expert tier is told of this model's experts and flags (its host buffers are `prompt_host()`).
    core::ExpertTierSpec tier_spec(int card = 0) const;
    /// The global layer index card `card`'s tier layer 0 covers (0 with one card, where every layer is the tier's).
    int tier_lo(int card = 0) const { return tier_lo_[(size_t) card]; }
    /// The layer count of card `card`'s tier (every layer with one card).
    int tier_layers(int card = 0) const { return tier_n_[(size_t) card]; }
    /// The prompt path's and the images' host buffers, allocated before the RAM tier is sized.
    PromptHost& prompt_host() const { return prompt_host_; }
    /// The VRAM the NVMe drive writes experts into, or null.
    const FileWindow* file_window() const { return file_window_.get(); }
    /// The VRAM the second card reaches directly, or null.
    const CardWindow* card_window(int peer_device) const { return card_window_ && card_window_->peer_device == peer_device ? card_window_.get() : nullptr; }
    /// The image encoders' cuBLAS handle, opened by the expert tier at load when images are on.
    VisionBlas& vision_blas() const { return vision_blas_; }

private:
    // ---- gpu-mode split: the layer split's hooks (model/split_hooks.hpp)
    model::SplitSpec split_spec(const model::GpuCards& c) const override;
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override;

    /// Opens the pack and allocates every dense tensor, their reads queued in `reads`.
    bool load(core::LoadPlan& reads, bool ple_ram, std::string& err);

    core::LoadPlan* planning_ = nullptr;
    CacheFormat cache_format_ = CacheFormat::Fp8;
    Pack pack_;
    model::ModelDesc desc_;
    std::map<std::string, DevTensor> dev_;
    bool load_ablation(const std::string& file, std::string& err);
    std::vector<kernels::Abl> abl_;          ///< [layer], each Q on the layer's card
    bool load_lora(const std::string& spec, std::string& err);
    bool set_lora_gains(const std::vector<float>& by, std::string& err);
    std::vector<kernels::Lora> lora_;        ///< [layer][site], on the layer's card
    std::vector<float> lora_unit_;           ///< the gain of strength 1: SCALE x alpha / rank
    long long lora_stamp_ = 0;               ///< XOLOTL_LORA_GAINS: the file's time of change (ns) when last applied
    bool load_steering(const std::string& spec, std::string& err);
    std::string steer_spec_;                 ///< XOLOTL_STEER_LIVE=1: the file read again when it changes; empty: read once
    long long steer_stamp_ = 0;              ///< its time of change (ns) when it was last read
    long long bias_stamp_ = -1;              ///< XOLOTL_EXPERT_BIAS: the file's time of change (ns) when last applied
    std::map<std::string, std::vector<float>> bias_own_;   ///< the pack's own exp_probs_b values
    std::vector<const float*> steer_;        ///< [layer] n_embd values on the layer's card; null: none
    float steer_scale_ = 1.0f;
    std::vector<uint8_t> steer_skip_;        ///< [token id] XOLOTL_STEER_SKIP; empty: none
    void* vhead_proxy_ = nullptr;             ///< 2-bit proxy of Q6_K output.weight on card_device(head_card())
    void* vhead_ws_ = nullptr;                ///< shared 256 KiB scratch for kernels::q6k_vhead on head_card()
    std::string diag_dump_, path_;
    int diag_tier_ram_ = -1, diag_tier_vram_ = -1;
    model::GpuCards gpus_;                    ///< the cards the load received
    int device_ = 0, cut_ = 0, second_ = -1;  ///< the split: card 1's first layer and its CUDA device (-1: no split)
    int drafter_card_ = 0;                    ///< gpu-mode split: the card the drafter runs on (0 or 1, the head card by default)
    mutable uint64_t split_dsp_head_ = 0;     ///< gpu-mode split: the drafter's bytes on the head card (0: no drafter counted)
    mutable uint64_t split_dsp_card0_ = 0;    ///< ... on card 0, its copy of the output matrix included
    std::vector<uint64_t> split_need_;        ///< the split's bytes on each card, as the cut counted them
    mutable std::vector<uint64_t> split_room_;   ///< what each card had for the model at the cut
    mutable model::SplitSpec split_spec_;     ///< the spec split_spec built, kept so a moved cut can re-count both cards' bytes
    const model::LoadRequest* req_ = nullptr; ///< what split_spec reads while plan runs
    std::array<int, 2> tier_lo_ {0, 0};       ///< the first global layer each card's tier covers
    std::array<int, 2> tier_n_ {0, 0};        ///< the MoE layers each card's tier holds
    model::LoadRequest tiers_;
    std::unique_ptr<FileWindow> file_window_;
    std::unique_ptr<CardWindow> card_window_;   // outlives the sessions and the tier
    mutable PromptHost prompt_host_;   // before the tier: the tier goes first
    mutable uint32_t split_ram_only_mask_ = 0;   // bits of cards whose tiers reported 0 file-backed experts
    mutable std::array<SharedTier, 2> shared_tier_;
    mutable std::array<std::shared_ptr<void>, 2> decode_iws_;
    mutable std::array<std::shared_ptr<void>, 2> ops_scratch_, window_rows_;
    mutable void* short_holder_ = nullptr;
    mutable std::shared_ptr<kernels::cpu::ExpertPool> split_pool_;   // gpu-mode split: one CPU pool both cards' tiers join
    mutable std::weak_ptr<DsparkDrafter> shared_drafter_;
    mutable model::BatchShared batch_;
    mutable std::array<core::SharedKvPool, 2> kv_pool_;
    mutable VisionBlas vision_blas_;
    int64_t ctx_ = 0;
    uint64_t context_room_ = 0;
    static int64_t ctxp_default();
    int embd_fd_ = -1;
    int experts_fd_ = -1;
    core::RamTable engram_ram_;   // --ple-io ram: the table whole in memory, which the reader below reads
    std::unique_ptr<ngram::PleReader> engram_;
};

}  // namespace xolotl::models::deepseek41
