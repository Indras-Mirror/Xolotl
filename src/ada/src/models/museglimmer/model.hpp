// src/models/museglimmer/model.hpp - a loaded Muse Glimmer pack: every weight on the main card as the release stores it
// (NVFP4 planes: the attention's stacked [q; gate; k; v] and output projections, the MLP, the token embedding and the
// head), the norms as fp32 factors made from their BF16 weights at load.
#pragma once
#include "xolotl/kernels/ablation.hpp"
#include "xolotl/kernels/zha.hpp"

#include "xolotl/core/pooled_kv.hpp"
#include "xolotl/model/adapter.hpp"
#include "xolotl/model/memory_plan.hpp"
#include "xolotl/kernels/window_gemm.hpp"
#include "xolotl/model/batch_driver.hpp"
#include "xolotl/model/split_hooks.hpp"
#include "xolotl/models/museglimmer/kernels.hpp"
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/split.hpp"
#include "models/museglimmer/vision/encoder.hpp"

#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace xolotl::models::museglimmer {

constexpr int64_t kDefaultContext = 8192;
/// Rows of a prompt chunk (prompt.hpp): a window layer's ring holds its window and a chunk.
constexpr int kChunk = 2048;
inline int prompt_chunk(const Geometry& g) { return g.exl3 ? 1024 : g.native ? 256 : kChunk; }
/// The layers whose residual outputs the DFlash 2 drafter reads (its target_layer_ids), tap j after layer kTapLayers[j].
constexpr int kTaps = 5;
constexpr int kTapLayers[kTaps] = {1, 13, 25, 37, 49};

/// The type id of an EXL3 record in a pack: kExl3Type + 2 K (kernels/cpu/exl3_cpu.hpp's numbering).
constexpr int kExl3Type = 160;
/// A [rows][K] matrix in NVFP4 planes with a device tensor scale, in native GGUF blocks or as an EXL3 record.
struct Mat {
    const uint8_t* w = nullptr;
    const float* scale = nullptr;
    int64_t rows = 0, K = 0;
    int type = 45;
    float gguf_scale = 1.0f;  // GGUF NVFP4 per-matrix multiplier, in addition to block scales
    bool pairs = false;       // EXL3: the rows are a head's rotary pairs, the products write them as its two halves
    bool paired = false;      // EXL3: the tiles were put in reading order on the card
    bool native() const { return type != 45; }
    int exl3() const { return type > kExl3Type && type <= kExl3Type + 16 ? type - kExl3Type : 0; }   // 2 K, 0 = not EXL3
};

// A fixed address for each cached projection, including across replays of captured graphs.
struct VisionCopy {
    Mat* mat;
    const void* host;
    uint64_t bytes, offset = 0;
};
uint64_t place_vision_copies(std::vector<VisionCopy>& copies, uint64_t prompt, uint64_t region);

void embedding_rows(const Mat& m, const int32_t* ids, int rows, float eps, float* out, cudaStream_t st, bool norm = true);
/// Products of one activation: y[i] = m[i] act, rows packed.  EXL3 matrices of one bitrate share a launch.
struct NativeOut {
    const Mat* m;
    float* y;
};
void native_products(const NativeOut* out, int n, const void* act, int rows, float* work, cudaStream_t st);
void native_product(const Mat& m, const void* act, float* y, int rows, const kernels::wgemm::Workspace& ws, cudaStream_t st);
void native_swiglu(const Mat& gate, const Mat& up, const void* act, void* bf16, float* y, int rows,
                   const kernels::wgemm::Workspace& ws, cudaStream_t st);

struct LayerWeights {
    LayerShape sh;
    RopeTab rope;                         ///< the layer kind's rotary tables (a global layer's rotate nothing)
    /// the norms' factors: 1 + w of the release's centered BF16 weights, in fp32 (on a split attn_norm sits on the card
    /// of the layer before, whose ffn_end applies it)
    const float *attn_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffw = nullptr;
    Mat q, attn_gate, k, v;               ///< separate projections in a native pack
    Mat qgkv, o, gate, up, down;          ///< qgkv: rows q [n_head hd], gate [n_head hd], k [n_kv hd], v [n_kv hd]
    /// the release's static activation scales of the MLP (device fp32 scalars), for the prompt path's W4A4 MLP: gate's
    /// (the release gives up the same one) and down's
    const float *in_gate_up = nullptr, *in_down = nullptr;
};

/// The dry run of a start (memory_plan.hpp), from the pack's tensor table.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);

class PromptPath;
struct DraftWeights;

class MuseGlimmerModel final : public model::LoadedModel, public model::SplitHooks {
public:
    MuseGlimmerModel();
    ~MuseGlimmerModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    std::string gpu_report(int card) const override { return card < 0 ? std::string() : split_report((size_t) card); }

    const Pack& pack() const { return pack_; }
    zha::Cache& hierarchy() const { return hierarchy_; }
    const Geometry& geo() const { return pack_.geo; }
    const LayerWeights& layer(int l) const { return layers_[(size_t) l]; }
    const Mat& embedding() const { return embd_; }            ///< NVFP4 [vocab_rows][n_embd]
    const Mat& head() const { return head_; }                 ///< NVFP4 [vocab_rows][n_embd]
    const float* output_norm() const { return output_norm_; }
    KvType kv_type() const { return kv_; }
    /// The format layer `l`'s cells take (kernels.hpp layer_kv: --kv nvfp4 keeps the window layers fp16).
    KvType layer_kv_type(int l) const { return layer_kv(kv_, pack_.geo.swa[(size_t) l]); }
    int device() const { return device_; }
    int sessions() const { return flags_.sessions > 0 ? flags_.sessions : 1; }
    const model::LoadRequest& flags() const { return flags_; }
    /// The pack holds a drafter (its dflash.* tensors) and it is loaded (drafter.hpp; --spec 2 or more).
    bool has_drafter() const { return draft_ != nullptr; }
    const DraftWeights& drafter() const { return *draft_; }
    /// What the sessions share (session_internal.hpp's Shared): made by the first, gone with the last.
    std::weak_ptr<void>& shared() { return shared_; }
    /// Each layer's projection bytes on the card (the server's weight map).
    const std::vector<uint64_t>& layer_bytes() const { return layer_bytes_; }
    /// --ablate: layer `l`'s projection (k 0: none), and the probes that switch it per prompt (host values).
    const kernels::Abl& ablation(int l) const { return abl_[(size_t) l]; }
    const std::vector<kernels::AblFile::Gate>& switch_probes() const { return probes_; }
    uint64_t weight_bytes() const { return weight_bytes_; }   ///< the card's weight bytes (the load log's figure)
    int window_rows() const { return museglimmer::window_rows(sessions()); }
    /// [split] Where the layers run (split.hpp): one card unless gpu-mode split.
    const CardCut& cut() const { return cut_; }
    int card_of(int l) const { return cut_.card_of(l); }
    int device_of(int card) const { return cut_.device_of(card); }
    /// Card `card`'s KV pool: the cells of its layers (and on the main card the sessions' fixed regions).
    core::SharedKvPool& kv_pool(int card = 0) { return *pools_[(size_t) card]; }
    const core::SharedKvPool& kv_pool(int card = 0) const { return *pools_[(size_t) card]; }
    /// New pool pages of card `card` are cleared here (the greatest priority).
    cudaStream_t clear_stream(int card = 0) const { return clear_streams_[(size_t) card]; }
    /// What a running session takes from the pool at least (set by each session made).
    void set_least(uint64_t bytes) { least_ = bytes; }
    /// [vision] The image encoder (staged with --vision, else empty) and the card's spare its region's room is lent beside.
    vision::ImageEncoder& encoder() const { return vis_; }
    uint64_t card_spare() const { return card_spare_; }
    uint8_t* shared_region() const { return shared_region_; }
    bool restore_projections() const;
    /// The global layers' bytes of one position (on card `card`; -1: every card).
    uint64_t position_bytes(int card = -1) const;

private:
    float* norm(const std::string& name, bool centered, std::string& err);
    bool mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err);
    float* small_f32(const std::string& name, core::LoadPlan& reads, int file, std::string& err);
    bool load_switch(const std::string& spec, std::string& err);
    // drafter_load.cpp
    bool load_drafter(core::LoadPlan& reads, int file, std::string& err);
    float* f32_of_bf16(const std::string& name, int64_t n, std::string& err);
    const uint16_t* bf16_as_stored(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file, std::string& err);
    void* device_buf(uint64_t bytes);
    uint64_t pool_room(int card = 0) const;   ///< the device memory card `card`'s pool may take now
    // [split] split.cpp: the hooks (model/split_hooks.hpp), each card's fit at the context and its pool's budget
    model::SplitSpec split_spec(const model::GpuCards& c) const override;
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override;
    model::Result split_fit(int64_t want, uint64_t vision_extra);
    model::Result split_pools();
    std::vector<uint64_t> split_free_;      ///< each card's free bytes before the load
    int64_t split_want_ = 0;
    uint64_t split_vision_ = 0;

    mutable zha::Cache hierarchy_;
    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<LayerWeights> layers_;
    std::vector<kernels::Abl> abl_;      ///< [layer]
    std::vector<kernels::AblFile::Gate> probes_;
    std::vector<Mat*> exl3_;             ///< the EXL3 matrices on the card (attach puts their tiles in reading order)
    std::set<std::string> mapped_;
    std::vector<void*> pinned_;
    std::vector<VisionCopy> mapped_copies_, vision_copies_;
    uint8_t* shared_region_ = nullptr;   // prompt scratch followed by projection copies, reused for pictures
    std::vector<std::pair<int, void*>> dev_; ///< every device allocation and its device, freed with the model
    int load_dev_ = 0;                       ///< the device mat()/norm()/device_buf() allocate on (the layer's card)
    Mat embd_, head_;
    std::unique_ptr<DraftWeights> draft_;
    float* output_norm_ = nullptr;
    std::vector<RopeTab> rope_swa_;          ///< per card
    RopeTab rope_full_;
    uint64_t weight_bytes_ = 0;
    std::vector<uint64_t> layer_bytes_;
    KvType kv_ = KvType::F16;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    std::weak_ptr<void> shared_;
    int64_t kv_floor_ = 0;
    CardCut cut_;
    std::vector<std::unique_ptr<core::SharedKvPool>> pools_;   // per card
    std::vector<cudaStream_t> clear_streams_;                  // per card
    std::vector<uint64_t> pool_spares_;                        // per card: what its pool leaves free
    uint64_t least_ = 0;
    std::vector<uint64_t> floor_extras_;     ///< per card: what the KV floor adds beside one conversation
    core::KvFloorShape floor_shape_;
    std::vector<core::KvFloorShape> floor_shapes_;   ///< per card: its cells' share of a conversation
    mutable vision::ImageEncoder vis_;       ///< [vision]
    uint64_t card_spare_ = 0;
};

/// [vision] The device bytes a request's pictures take beyond the prompt path's buffers they borrow (0 without --vision or
/// with a pack without the tower).
uint64_t vision_room(const Pack& pack, bool vision, bool drafter);

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(MuseGlimmerModel& model, std::string& err);

/// What a session keeps beside the pool on the main card (the sampling buffers and staging).
constexpr uint64_t kSessionOwn = 16ull << 20;
/// The device bytes a running slot's window graphs take, counted in the pool beside its pages.
constexpr uint64_t kSessionGraphs = 48ull << 20;
uint64_t conversation_budget(const Pack& pack, int64_t context, KvType kv, int sessions, bool drafter, uint64_t gran);
/// The device bytes every session shares once on the card: the forward's scratch and the prompt path's.
uint64_t shared_bytes(const Geometry& g, int64_t context, KvType kv, int sessions, bool drafter);
/// A window layer's ring: the window and a chunk, rounded up to whole tiles of the prompt attention's keys (32 and 48), so
/// a tile's cells never wrap.
inline int64_t ring_cells(const Geometry& g) { return ((int64_t) g.window + kChunk + 95) / 96 * 96; }
/// A session's per-position caches as it lays them side by side (core::PooledKv::add_cells), each one's bytes a position:
/// the global layers' K and V in `full` (over the context), the window layers' in `ring` (over `ring_cap` positions,
/// ring_cells). Layers [l0, l1) (l1 -1: to the last), the cells a card of a split holds.
void pool_cells(const Geometry& g, KvType kv, std::vector<uint64_t>& full, std::vector<uint64_t>& ring, int64_t& ring_cap,
                int l0 = 0, int l1 = -1);
/// The device bytes the start's attach allocates for `sessions` slots beside the pool: the forward's scratch and the
/// prompt path's buffers the first session makes, and every session's own buffers.
uint64_t attach_bytes(const Pack& pack, int64_t context, KvType kv, int sessions, bool drafter);
/// A session's fixed region of the pool, mapped while it holds a conversation: its logits and the head's padded rows, then
/// with the drafter (`drafter`) its rings (pool_draft_rings).
uint64_t pool_fixed_bytes(const Geometry& g, bool drafter);
/// The drafter's rings in a fixed region at `at` (its bytes past the logits): layer l's keys at [2 l], values at [2 l + 1].
void pool_draft_rings(const Geometry& g, uint8_t* at, std::vector<uint16_t*>& dk, std::vector<uint16_t*>& dv);
/// The KV floor (--kv-pool full|N, core::KvFloorShape) from the pack and the flags alone.
/// Layers [l0, l1) only, and the fixed region only on the `main` card: a card of a split.
core::KvFloorShape kv_floor_shape(const Pack& pack, KvType kv, int64_t context, int sessions, bool drafter, uint64_t gran,
                                  int l0 = 0, int l1 = -1, bool main = true);
/// [split] A later card's device bytes beside its layers and pool: its forward scratch (no head) and its prompt path's
/// buffers (session.cpp).
uint64_t later_card_bytes(const Geometry& g, int sessions, bool drafter);
/// The drafter's weights on the main card when it runs: its BF16 vectors as fp32, the rest as stored (model.cpp).
uint64_t drafter_card_bytes(const Pack& pack);
/// The split-K workspace of the decode window's products (floats of partial sums, tickets).
void window_workspace(const Geometry& g, size_t& partial, size_t& tickets);

}  // namespace xolotl::models::museglimmer
