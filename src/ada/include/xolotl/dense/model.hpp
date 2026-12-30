// include/xolotl/dense/model.hpp - a dense decoder of hybrid layers: each layer a token mixer (gated delta-net or
// gated grouped-query attention) and a dense SwiGLU FFN, with offset RMS norms, an fp32 residual and an untied head.
//
// Shared code: a model folder reads its pack into `Geometry` and `Weights` (device pointers it owns) and gets
// sessions from `make_session`, which the shared session engine serves (parallel slots, conversation cache,
// drafting, grammar, logprobs, images).  Nothing here names a model; every width comes from the geometry.
//
// Products: decode windows (up to 8 rows) on q8_1 activations through the shared MMVQ (Q8_0, NVFP4); prompt chunks
// through llama.cpp's MMQ on int8 tensor cores.  An NVFP4 matrix's fp32 tensor scale is applied after its product.
#pragma once

#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/model/batch_rows.hpp"
#include "xolotl/core/kv_floor.hpp"
#include "xolotl/core/model_file.hpp"
#include "xolotl/model/multi_gpu.hpp"
#include "xolotl/kernels/dense_ops.hpp"
#include "xolotl/kernels/gdn_window.hpp"
#include "xolotl/kernels/window_gemm.hpp"
#include "xolotl/model/adapter.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xolotl::dense {

// the most rows a batch window (several sessions' windows) holds: two of the window products' groups (wgemm::kRows), so
// many sessions' windows share one read of the weights; a start holds window_rows(sessions) of them
constexpr int kBatch = 128;
constexpr int kWindow = 32;   // rows one session's decode window holds
/// The rows a batch window of `sessions` sessions holds (model::batch_window_rows): every session's window side by side, at
/// most kBatch, in whole groups of the window products.
constexpr int window_rows(int sessions) {
    return (model::batch_window_rows(sessions, kWindow, kBatch) + kernels::wgemm::kRows - 1) / kernels::wgemm::kRows *
           kernels::wgemm::kRows;
}

enum class Mixer { Gdn, Attention };

/// One projection: `rows` outputs of `cols` inputs, ggml blocks of `type` (Q8_0 8, NVFP4 40, F8_E4M3 44: one E4M3 code
/// per value, rows of `cols` bytes) on the device; `scale` an NVFP4 or F8 matrix's fp32 tensor scale (device), null for 1.
/// An NVFP4 product leaves the scale to the step after it; an F8 product applies it itself.  The head alone may be F8
/// with a scale per row (`row_scales`, fp32 [rows] on the device, `scale` then null): it runs on the window gemm only.
struct Linear {
    int type = -1;
    const void* w = nullptr;
    int64_t rows = 0, cols = 0;
    const float* scale = nullptr;
    const float* row_scales = nullptr;
};

struct Layer {
    Mixer kind = Mixer::Gdn;
    const float* attn_norm = nullptr;   ///< the mixer's input norm, offset folded (1 + w)
    const float* ffn_norm = nullptr;    ///< the FFN's
    // gated delta-net: value heads in the order where value head h meets key head h % k_heads
    Linear qkv, z, out;
    const uint16_t* w_ab = nullptr;     ///< bf16 [2 v_heads][n_embd]: the alpha rows, then the beta rows
    const float *dt = nullptr, *ssm_a = nullptr, *conv = nullptr, *gamma = nullptr;
    // attention: q gives [query | gate] per head
    Linear q, k, v, o;
    const float *q_norm = nullptr, *k_norm = nullptr;
    // FFN (for a routed-expert layer, Geometry::moe_experts > 0, the shared expert: n_ff wide)
    Linear gate, up, down;
    // routed experts: the router's rows then the shared expert's gate row (bf16 [moe_experts + 1][n_embd]), and the experts'
    // blobs (kernels/moe_ffn.hpp)
    const uint16_t* router = nullptr;
    const uint8_t* experts = nullptr;
    const unsigned long long* expert_blobs = nullptr;   ///< device [moe_experts]: each expert's blob address (moe_plan's)
    // EXL3 experts (Geometry::moe_exl3), a bitrate for each: [moe_experts] offsets from `experts` and descriptors, on the host and
    // (expert_descs) on the device
    std::vector<uint64_t> expert_at;
    std::vector<kernels::Exl3ExpertDesc> expert_desc;
    const kernels::Exl3ExpertDesc* expert_descs = nullptr;
    /// gpu-mode peer: [moe_experts] the device address on the helper card of each expert it holds, else 0 (empty: none of this
    /// layer's); expert_at is kElsewhere for those.
    static constexpr uint64_t kElsewhere = ~0ull;
    std::vector<unsigned long long> helper_at;
    int index = -1;                     ///< the layer's number, set with helper_at
};

/// The drafter layer a pack may carry (multi-token prediction): fc(concat(norm_e(embed(next)), norm_h(hidden))),
/// one attention layer with its FFN, a final norm, the main head.
struct Mtp {
    bool present = false;
    Linear fc;
    const float *norm_e = nullptr, *norm_h = nullptr, *norm = nullptr;
    Layer layer;
};

/// A block drafter (DFlash 2): the target's rows at a few layers, projected and normed, are the context (K/V in a
/// sliding window) of a few non-causal attention layers that read a block [anchor, mask, ...] and give every slot's
/// candidates at once; a selector walks one path through them.  The head is the target's.
struct BlockDrafter {
    struct Layer {
        const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        const float *base_a = nullptr, *base_f = nullptr;   // the two convolutions' base kernels [2][2][n_embd]
        Linear q, k, v, o, gate, up, down, conv_a, conv_f;
    };
    bool present = false;
    int block = 0, mask_id = 0, conv_group = 0, rank = 0, top_k = 0, window = 0;
    int n_head = 0, n_kv = 0, head_dim = 0;
    float theta = 0.0f, eps = 1e-6f;
    std::vector<int> target_layers;          ///< the target layers whose outputs it reads, in order
    std::vector<Linear> fc;                  ///< per target layer, its block of the feature projection
    const float *hidden_norm = nullptr, *norm = nullptr;
    std::vector<Layer> layers;
    const uint16_t *sel_h = nullptr, *pred = nullptr, *succ = nullptr;   // bf16 [rank][n_embd], [vocab][rank] x 2
    const float *sel_u_scale = nullptr, *sel_c_scale = nullptr;          // optional fp32 [block - 1] depth scales (UBTree)
};

struct Geometry {
    int n_layers = 0, n_embd = 0, n_ff = 0, n_vocab = 0;
    int moe_experts = 0, moe_used = 0, moe_ff = 0;   ///< routed experts a layer holds, those a token uses, their width (0: dense FFN)
    bool moe_exl3 = false;               ///< the routed experts are EXL3 blobs of mixed bitrates, else NVFP4
    int n_head = 0, n_kv = 0, head_dim = 0;
    kernels::RopeSpec rope;
    int gdn_state = 0, gdn_k_heads = 0, gdn_v_heads = 0, gdn_conv = 0;
    kernels::GdnGate gdn_gate = kernels::GdnGate::Silu;
    float eps = 1e-6f;
    std::vector<Mixer> kinds;
    int64_t context_length = 0;          ///< the longest context the model supports
    int gdn_layers() const;
    int attn_layers() const;
    int conv_channels() const { return 2 * gdn_k_heads * gdn_state + gdn_v_heads * gdn_state; }
    int value_width() const { return gdn_v_heads * gdn_state; }
    /// Empty when the shared kernels take this geometry, else why not.
    std::string check() const;
};

struct Weights {
    std::vector<Layer> layers;
    const uint16_t* embd = nullptr;     ///< bf16 [n_vocab][n_embd], device-visible (may be mapped host memory)
    const float* out_norm = nullptr;
    Linear head;
    Mtp mtp;
    BlockDrafter dflash;
};

/// Which drafter a model's sessions run.
enum class Drafter { None, Mtp, Block };

struct Options {
    int64_t max_context = 0;            ///< cells each session holds
    int sessions = 1;
    int spec = 0;                       ///< rows a decode window may hold (0 or 1: one)
    bool draft = false;                 ///< run the pack's drafter
    Drafter drafter = Drafter::None;    ///< which one
    uint64_t host_embedding_bytes = 0;  ///< the token embedding the adapter keeps in page-locked RAM (a row lookup per token)
    uint64_t gpu_weight_bytes = 0;      ///< the weights the adapter put on the main card (its "GiB on the GPU" load figure, no KV cache)
    std::vector<uint64_t> layer_bytes;  ///< each layer's weight bytes in the pack (the server's weight map; empty: none)
    bool vision = false;                ///< requests may carry images
    int helper = -1;                    ///< the CUDA device of a card that holds some of the EXL3 experts (Layer::helper_at), -1: none
    bool keep_hidden = false;           ///< decode windows hand out the rows under the head (model::DecodeRequest::hidden)
    std::vector<int32_t> sheet_marks;   ///< model::LoadRequest::sheet_marks
    bool kv_int8 = false;               ///< the attention layers' K/V as int8 codes with a scale per 64 values
    bool kv_fp4 = false;                ///< with kv_int8: NVFP4 codes in those buffers instead (kernels::KvInt8::fp4)
    bool kv_k8v5 = false;               ///< rotated Q8_0 K + rotated Q5_1 V blocks (kernels::KvInt8::k8v5)
    /// The attention cache is quantized (int8, NVFP4 or K8V5) instead of fp16.
    bool kv_quantized() const { return kv_int8 || kv_k8v5; }
    /// The cache format the size helpers take: 0 fp16, 1 int8, 2 NVFP4, 3 K8V5.
    int kv_format() const { return kv_k8v5 ? 3 : kv_fp4 ? 2 : kv_int8 ? 1 : 0; }
    /// K/V streaming: each attention layer keeps its first kv_resident cells on the card and the rest in page-locked RAM,
    /// read over the bus by every decode window and staged to the card for each prompt chunk (0, or at least max_context:
    /// all on the card)
    int64_t kv_resident = 0;
    /// The last session's own context (a live conversation's, 0: max_context).  With streaming, one that fits the resident
    /// cells keeps just its own cells, all on the card (last_cells).
    int64_t last_context = 0;
    /// The KV pool: every session's per-position cells (the attention layers' and the MTP drafter's) are backed from one
    /// pool on the card as its conversation grows (core::ElasticArray over the whole context, core::KvPool), so a session
    /// costs its recurrent state and small buffers alone until it holds cells. One card, every cell on it.
    bool kv_pool = false;
    /// With the KV pool: --kv-pool full|N, the KV held from start as a floor (core/kv_floor.hpp; 0: none, the pool is elastic).
    int64_t kv_floor = 0;
    /// The layers this card holds and runs, [layer_begin, layer_end) (layer_end 0: to the last); its sessions keep the cells
    /// and recurrent state of those layers only.
    int layer_begin = 0, layer_end = 0;
    core::FileRange mmproj;             ///< the vision projector (vision/mmproj)
    std::string arch;                   ///< the architecture name, for messages
};

class Model;
void destroy(Model* m);
struct ModelDeleter {
    void operator()(Model* m) const { destroy(m); }
};
using ModelPtr = std::unique_ptr<Model, ModelDeleter>;

/// The model's shared state: geometry, weights, and what its sessions use one at a time (scratch, the image encoder).
/// Sessions run one after another on the serving thread; each call leaves its stream idle. The decode windows of several
/// sessions (at most kWindow rows in all) run as one batch through `ModelSession::decode_batch`.
/// What a card with some of the experts (Options::helper) needs beside them, for one session.
uint64_t helper_device_bytes(const Geometry& g);
ModelPtr make_model(const Geometry& g, const Weights& w, const Options& o, std::string& err);
/// Once the weights have landed (make_model takes them still to be read): the forms decode windows read made from them
/// (the block drafter's planes and copies).
bool attach_drafter(Model& m, std::string& err);
/// `last`: the session Options::last_context speaks of.
std::unique_ptr<model::ModelSession> make_session(Model& m, std::string& err, bool last = false);
/// With the KV pool, once every session is made: the prompt workspaces placed, then the pool sized from the device memory
/// left past `reserve` bytes and the spare the batch windows' graphs take; it holds one session of the whole context and the
/// floor --kv-pool asks for the slots asked (kv_floor_shape) beside their graphs, or fails (core::kv_pool_context_refusal,
/// core::check_kv_floors: the floor's refusal names the largest count this start holds). Without it nothing.
bool size_kv_pool(Model& m, uint64_t reserve, std::string& err);
/// With the KV pool: the device memory a slot's own window graphs take while it runs (one per window length it runs
/// alone, a few MiB each), counted in the pool's budget beside its pages (core::PooledKv::set_unmapped).
constexpr uint64_t kSessionGraphs = 32ull << 20;
/// With the KV pool: the per-position caches of a session on the card that holds layers [o.layer_begin, o.layer_end), each
/// one's bytes a position in the order the session lays them side by side (core::PooledKv::add_cells): every attention
/// layer's K and V (and their scales), then the MTP drafter's on the card that holds layer 0.
std::vector<uint64_t> pool_cells(const Geometry& g, const Options& o);
/// With the KV pool: the KV floor (--kv-pool full|N, core::KvFloorShape) from the geometry and the options alone, the one
/// size_kv_pool holds and --gpu-plan lays out. A conversation maps the first session's own region (its recurrent state with
/// the second GDN buffer, logits, drafters' state) and its cells, in whole granules of `gran`; the floor is held last.
core::KvFloorShape kv_floor_shape(const Geometry& g, const Options& o, const BlockDrafter& bd, uint64_t gran);
/// With the KV pool: whether one more session (its device memory outside the pool) still leaves the pool one conversation of
/// the whole context (true without). A floor (--kv-pool full|N) is not counted: it is sized for
/// the slots asked and refused in size_kv_pool, so a refused start and one with the count it names make the same slots. Sessions
/// cost the pool nothing idle: running ones are admitted by its pages, and the newest give way to a conversation the pool
/// cannot otherwise hold (preemption).
bool room_for_session(Model& m, uint64_t reserve);
/// Layers a prompt split's card may hold (the last ones): the most its share's cut puts there.
constexpr int kPromptSplitLayers = 20;
/// The prompt split: CUDA device `dev` reads layers [l_min, n_layers) of long prompts' chunks while the main card reads the
/// next chunk's first layers.  `w` holds the weights of those layers on `dev` (the others empty), still to be read.
/// Allocates the stage (its session, buffers and hand-off memory); called with the main card current, before any session
/// is made.  True with no stage when the context is too short for one.
bool plan_prompt_split(Model& m, int dev, int l_min, const Weights& w, std::string& err);
/// Once the stage's weights have landed: one chunk of zero rows through its layers, so that its kernels are loaded before the first
/// prompt reads them (a lazily loaded kernel stalls the main card's queue).  Its state is left empty.  True with no stage.
bool warm_prompt_split(Model& m, std::string& err);
/// The layer split: CUDA device `dev` holds layers [cut, end) of `w` (their weights already on `dev`, the others empty) with
/// their cells and recurrent state, and runs them in every decode window and prompt chunk of `m`, which holds the layers
/// before `cut`.  `end` 0 runs through the last layer.  A card that already forwards to another keeps that hand-off; the
/// card attached here takes the new one.  Called with the parent card current (the main card, for the first stage), before
/// any session is made.  Products are planned as the card that holds layer 0, so every stage matches that card to the bit.
bool attach_split(Model& m, int dev, int cut, const Weights& w, std::string& err, int layer_end = 0);
/// Layers across `n_cards` (3 or more). `bounds` has `n_cards + 1` entries (0 .. n_layers), `devs[c]` is the CUDA device of
/// card c (`devs[0]` is the main card), and `ws[c]` holds that card's layers. Card 0 is `m`, already built.
bool attach_split_chain(Model& m, const int* devs, const int* bounds, const Weights* ws, int n_cards, std::string& err);
/// Main-card bytes a second card's stage keeps (its hand-off buffers and the drafter features it holds back).
uint64_t stage_main_bytes(const Geometry& g, const BlockDrafter& drafter);
/// Main-card bytes a prompt split keeps (its hand-off buffers and the drafter features it holds back); 0 when a context of
/// `max_context` cells is too short for one.
uint64_t prompt_split_main_bytes(const Geometry& g, const BlockDrafter& drafter, int64_t max_context);
/// The cells of each attention layer a session keeps on the card (kv_resident's rule).
int64_t resident_cells(int64_t max_context, int64_t kv_resident);
/// Device bytes one session takes (its KV cells on the card, recurrent states and window rows) on a card that holds layers
/// [lb, le) (le 0: to the last); the logits and the drafter's state on the card that holds layer 0.
uint64_t session_bytes(const Geometry& g, int64_t max_context, bool mtp, int kv = 0, int64_t kv_resident = 0, int lb = 0,
                       int le = 0);
/// Device bytes one session's cells and recurrent state take in layer `il`.
uint64_t session_layer_bytes(const Geometry& g, int il, int64_t max_context, int kv, int64_t kv_resident);
/// Page-locked host bytes one session's streamed K/V takes (0 without streaming).
uint64_t session_host_bytes(const Geometry& g, int64_t max_context, int kv, int64_t kv_resident);
/// The cells the last session holds when it keeps only its own (Options::last_context), else 0.
int64_t last_cells(const Options& o);
/// Device and page-locked bytes of all of `o`'s sessions without the KV pool.
uint64_t sessions_bytes(const Geometry& g, const Options& o, bool mtp, int lb = 0, int le = 0);
uint64_t sessions_host_bytes(const Geometry& g, const Options& o);
/// Device bytes the model's shared scratch takes for `sessions` sessions (with streaming, the VRAM copy a prompt chunk reads
/// one layer's far cells from).
uint64_t shared_bytes(const Geometry& g, int64_t max_context, int sessions, int kv = 0, int64_t kv_resident = 0);
/// Device bytes a session's block drafter keeps (its context ring and its window rows); 0 without one.
uint64_t block_session_bytes(const Geometry& g, const BlockDrafter& bd);
/// Device bytes one position of context takes from the KV pool: every attention layer's cell on the card, and the MTP
/// drafter's.
uint64_t position_bytes(const Geometry& g, const Options& o);
/// What the KV pool leaves free beside the reserve for what the engine allocates later (the batch windows' graphs, the image
/// encoder's per-request buffers).
uint64_t pool_spare_bytes(const Options& o);
/// The bytes of the Q8_0 planes copy the decode windows read of a matrix of `type` (decode_planes, decode_drafter): a
/// Q8_0 matrix whose rows are whole 256-value groups; 0 for any other, which they read as it is.
uint64_t q8_planes_bytes(int type, int64_t rows, int64_t cols);
/// The rows of the MTP drafter's head (mtp_vocab): the first 65536 tokens of an F8 or NVFP4-planes head, else every row.
int64_t mtp_head_rows(int head_type, int64_t head_rows, int64_t n_vocab);
/// Device bytes a one-card start of `o` holds beside its weights and its sessions: the decode windows' arena, the prompt
/// workspaces of a full chunk, the routed experts' scratch, and the prompt copies of streamed or NVFP4 cells.
uint64_t start_scratch_bytes(const Geometry& g, const Options& o, const BlockDrafter& bd);
/// What a two-card layer split divides for `o` (its sessions, context and drafter): per layer its weights (`layer_weights`)
/// and every slot's cells and state there; per card what it holds whatever its layers: the main card `main_weights` (head,
/// norms, drafter), the shared scratch, each slot's rest and the hand-off buffers, the second card its scratch and landing
/// residuals. The rooms are the caller's.
model::SplitSpec split_spec(const Geometry& g, const Options& o, const BlockDrafter& bd, const std::vector<uint64_t>& layer_weights,
                            uint64_t main_weights, int n_cards = 2);

}  // namespace xolotl::dense
