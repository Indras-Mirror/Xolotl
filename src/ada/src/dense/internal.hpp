// src/dense/internal.hpp - the dense stack's model, session state and forward passes (see xolotl/dense/model.hpp).
#pragma once

#include "helper.hpp"
#include "xolotl/core/pooled_kv.hpp"
#include "xolotl/dense/model.hpp"
#include "xolotl/kernels/window_gemm.hpp"
#include "xolotl/model/batch_driver.hpp"
#include "xolotl/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace xolotl::vision {
class Mmproj;
class CudaEncoder;
}

namespace xolotl::dense {

constexpr int kNarrow = 8;        // the narrower MMQ tile for windows of up to 8 rows
constexpr int kDraftQ = 20;       // candidates a block drafter's position keeps at most (its selector's top_k)
constexpr int64_t kDraftVocab = 262144;   // vocabulary rows the block drafter's head scores (a multiple of 128)
constexpr int64_t kMtpVocab = 65536;      // and the MTP drafter's: its picks are proposals the full head verifies
constexpr int kChunk = 4096;      // tokens a prompt chunk reads at once (at most: see Model::chunk)
constexpr int kMinChunk = 512;    // the fewest a chunk is cut down to on a card short of memory
constexpr size_t kChunkHeadroom = 256ull << 20;   // device memory a cut-down chunk leaves for the windows' graphs
constexpr int kAttnSplits = 3;    // key splits the prompt attention may use: the most its plan picks for a full chunk
constexpr int kTypeF8 = 44;       // F8_E4M3 projections (Linear::type)
constexpr int kTypeQ8P = 108;     // Q8_0 in planes (window_gemm Format::Q8), made at load for the decode window
constexpr int kTypeNvfp4Planes = 45;   // NVFP4_PLANES matrices (Linear::type, nvfp4_planes.hpp)

/// The priority of every stream a decode window runs on: the lowest. A prompt chunk read beside windows (pre_stream, the
/// greatest) takes the card first, so a newcomer's prompt reads about as fast as alone; the windows run in what it leaves,
/// and the chunk holds its next layers while a round's drafts run (model::beside_yield), so decoding never stalls.
inline int decode_priority() {
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    return lo;
}

/// Device buffers carved from one allocation.
class Arena {
public:
    ~Arena();
    bool reserve(size_t bytes);
    /// The arena over `bytes` at `base`, memory it does not own (a session's pooled region).
    void adopt(void* base, size_t bytes);
    template <class T> T* take(size_t n) { return static_cast<T*>(take_bytes(n * sizeof(T))); }
    void* take_bytes(size_t n);
    void rewind(size_t mark) { used_ = mark; }
    size_t mark() const { return used_; }
    size_t size() const { return size_; }
private:
    uint8_t* base_ = nullptr;
    size_t size_ = 0, used_ = 0;
    bool owned_ = true;
};

/// A batch window's device table: per window segment its GDN state, its GDN row destinations, and shared attention segment geometry.
struct BatchTable {
    kernels::SegRow first[kBatch];   // per segment its first row's entry, and where its GDN rows go
    kernels::SegDst sdst[kBatch];
    kernels::AttnBatchMeta ameta;
};

/// The decode window's scratch (Model::rows rows).
struct WindowScratch {
    uint16_t* x = nullptr;                       // the residual rows, BF16 (every add in fp32, rounded once)
    uint16_t* x0 = nullptr;                      // the rows before a write, for --ablate (forward_ops.hpp AblRows)
    float *xn = nullptr, *tmp = nullptr;
    void* xq = nullptr;                          // the window gemm's activations (bf16 rows)
    void* hq = nullptr;                          // the down product's (SwiGLU's bf16 rows)
    void* x8 = nullptr;                          // MMQ's (q8_1 rows)
    kernels::wgemm::Workspace w8;                // the window gemm's split-K sums
    float* dacc = nullptr;                       // a batch window's block drafter features, packed
    float *z = nullptr;
    float *qfull = nullptr, *k = nullptr, *v = nullptr, *qo = nullptr, *ao = nullptr, *ag = nullptr;
    float *g = nullptr, *u = nullptr, *h = nullptr;
    float* attn = nullptr;                       // gqa_decode_attn's partial sums
    int32_t *tok = nullptr, *pos = nullptr;      // the window's tokens and [row][3] positions (device)
    float* cat = nullptr;                        // the drafter's [embedding | hidden] rows
    float *lp = nullptr, *lp_scratch = nullptr;  // the drafter's picks (row_logprobs rows) and their scratch
    float *y = nullptr, *hl = nullptr;           // the GDN output rows; the drafter's head rows
    int32_t *iota = nullptr, *bounds = nullptr;  // the products' row map and the window's rows
    int32_t* pos0 = nullptr;                     // the window's first cell (device), read by its attention
    // a batch window's: the packed GDN rows of the layer in hand (before they go to each session), its table
    float* rq = nullptr;
    float* gab = nullptr;                        // its GDN gates (dec_gdn_gates): alpha [rows][h_v], then beta
    // a window's GDN rows per layer until each session's commit ([layer][Model::rows][...]): a session's rows start at its
    // SessionState::rec_row (committed at ModelSession::decode_kept, before any other window runs)
    float *rec_qkv = nullptr, *rec_h = nullptr, *rec_gate = nullptr, *rec_beta = nullptr;
    BatchTable* btab = nullptr;
    kernels::AttnSegKv* attn_kv = nullptr;       // [Model::rows][n_attn]: per-segment KV cache addresses uploaded in stage_batch
    // the block drafter's: its rows' q, k, v, attention and convolution coefficients, the selector's projection
    float *bq = nullptr, *bk = nullptr, *bv = nullptr, *bqo = nullptr, *bao = nullptr, *dyn = nullptr, *bh = nullptr;
    float *battn = nullptr, *blp = nullptr, *bsel = nullptr;
    float* bpairs = nullptr;                     // the draft tree's selector dots of every candidate pair
    int32_t* bpos = nullptr;
};

/// A routed-expert layer's scratch for up to kMoeTile rows at a time (a prompt chunk's) or Model::rows (a decode window's).
/// The rows' class picks the experts' arithmetic, never their count: a prompt chunk's rows always run as grouped FP4
/// products, a decode window's always as W4A16 tensor-core products, so a row's bits do not depend on what shares its step.
constexpr int kMoeTile = 4096;   // one prompt chunk: about 128 rows an expert, so the grouped products take a wide tile
constexpr int kMoeTileExl3 = 512;   // EXL3 experts run a chunk through the windows' plan, which takes 4096 pairs (kPlanMaxPairs)
constexpr int kTypeNvfp4Blocks = 40;          // ggml NVFP4: 64 values in 36 bytes (the routed experts' matrices)
struct MoeScratch {
    float* gu = nullptr;         // [tile * used][2 ff]: the grouped products' FP16 SwiGLU rows (in expert order)
    void* a4x = nullptr;         // the chunk's rows as FP4 token planes, and their token scales
    float* gsx = nullptr;
    void* a4h = nullptr;         // the SwiGLU rows as FP4 planes by expert tile, and their scales
    float* gsh = nullptr;
    int32_t *tile_off = nullptr, *blk_off = nullptr;   // [experts + 1] each: the tiles and GEMM blocks by expert
    int32_t *bounds = nullptr, *tok = nullptr, *dst = nullptr, *exp = nullptr;   // the pairs by expert
    float* logits = nullptr;     // [tile][experts + 1]: the router's outputs, then the shared expert's gate
    int32_t* idx = nullptr;      // [tile][used]
    float *wgt = nullptr, *y = nullptr;   // [tile][used], [tile * used][hidden]
    uint16_t *xh = nullptr, *h16 = nullptr;   // a decode window's tensor-core experts: [tile][hidden] f16 rows, [tile * used][ff] f16 h
    unsigned long long* ptr = nullptr;   // moe_plan's groups: [tile * used] blobs, start [tile * used + 2], n_groups [1]
    int32_t *start = nullptr, *n_groups = nullptr;
    void* x3 = nullptr;          // exl3_expert_grouped_v8_dev's scratch for [tile * used] pairs
};
/// The rows a prompt chunk's routed experts take at a time.
inline int moe_tile_rows(const Geometry& g) { return g.moe_exl3 ? kMoeTileExl3 : kMoeTile; }

/// The prompt chunk's scratch (kChunk rows), its mixer and FFN buffers sharing memory.
struct ChunkScratch {
    float *x = nullptr, *xn = nullptr, *tmp = nullptr;
    void* xq = nullptr;                           // MMQ activations
    float *qkv = nullptr, *z = nullptr, *gate = nullptr, *beta = nullptr, *ab = nullptr;
    float *y = nullptr, *yn = nullptr;
    void* work = nullptr;
    float *qfull = nullptr, *k = nullptr, *v = nullptr, *qo = nullptr, *ao = nullptr, *ag = nullptr;
    float* attn_split = nullptr;                  // gqa_prompt_attn's key-split scratch (kAttnSplits splits)
    float *g = nullptr, *u = nullptr, *h = nullptr;
    float *hn = nullptr, *cat = nullptr;          // the drafter's history: main's normed rows, its input rows
    float* dacc = nullptr;                        // the block drafter's projected features of the chunk's rows
    void* a4 = nullptr;                           // the FP4 activations (fp4_dense), their token scales
    float* gs = nullptr;
    float* hmax = nullptr;                        // each row's largest |H| (the SwiGLU product's), for its FP4 rounding
    int32_t *tok = nullptr, *pos = nullptr, *iota = nullptr, *bounds = nullptr;
};

struct SessionState;
/// A second card that holds the model's last layers and reads them for the main card: the prompt split reads a long prompt's
/// chunks through them while the main card reads the next chunk's first layers (stage_prompt_split.cpp).
class Stage;
struct StageDeleter {
    void operator()(Stage* p) const;
};
using StagePtr = std::unique_ptr<Stage, StageDeleter>;

/// The layer split's decode hand-off, page-locked and device-mapped: each card's window graph writes and reads its rows with
/// kernels and raises the other card's flag (the host lowers both before a window).
struct SplitHand {
    uint16_t* fwd = nullptr;       ///< [Model::rows][n_embd] BF16: the main card's residual after its last layer
    uint16_t* ret = nullptr;       ///< [1 + taps][Model::rows][n_embd] BF16: the second card's after the last layer, then after each tap
    uint32_t* flag = nullptr;      ///< [0]: fwd is in; [1]: ret is in
    std::vector<int> taps;         ///< the block drafter's target layers on the second card, in order
    size_t first_tap = 0;          ///< the first of them among the drafter's target layers
};

class Model {
public:
    Geometry g;
    Weights w;
    Weights wd;   // the weights decode windows read: w, with a routed-expert model's dense Q8_0 matrices as Q8 planes (copies)
    Options o;
    Arena dec_arena, pre_arena, moe_arena, wmoe_arena;
    MoeScratch moe;                              // a prompt chunk's routed experts (kMoeTile rows)
    std::unique_ptr<ExpertHelper> helper;        // a second card with some of the experts (null: none)
    MoeScratch wmoe;                             // a decode window's (rows): a chunk and windows may run at once
    int rows = kBatch;                           // rows a batch window holds: window_rows(o.sessions)
    WindowScratch ws;
    ChunkScratch cs;
    bool chunk_ready = false;
    int chunk = kChunk;                          // rows a prompt chunk reads at once, set by ensure_chunk
    // K/V streaming: the VRAM copy of one attention layer's far cells a prompt chunk reads (at = the resident cells; at
    // INT64_MAX without streaming), filled on stage_side from stage_free (the stage's last reader done) to stage_ready
    kernels::KvFar stage;
    // an NVFP4 cache: the int8 copy of one attention layer's cells a prompt chunk reads (prompt_cells)
    kernels::KvInt8 kv8;
    cudaStream_t stage_side = nullptr;
    cudaEvent_t stage_free = nullptr, stage_ready = nullptr;
    core::SharedKvPool kv_pool;                  // with Options::kv_pool: the bytes every session's cells are backed from
    int sessions_made = 0;                       // with the KV pool only the first session keeps the one-row windows' second
                                                 // GDN buffer (batch windows commit instead), so a slot costs less
    std::unique_ptr<prefill::mmq::Context> mmq;        // the decode windows' MMQ products
    std::unique_ptr<prefill::mmq::Context> mmq_chunk;  // the prompt chunks' (their stream-k scratch apart from the windows')
    // a prompt chunk runs on pre_stream, at the greatest priority: decode windows of other sessions (at the lowest) run
    // beside it in what it leaves
    cudaStream_t pre_stream = nullptr;
    cudaStream_t clear_stream = nullptr;         // new KV pages are cleared here, at the greatest priority, behind nothing
    cudaEvent_t pre_in = nullptr, pre_out = nullptr;
    cudaEvent_t pace[2] = {};                    // a paced chunk's last two slices of layers
    int lb = 0, le = 0;                          // the layers this card runs: [lb, le)
    int n_gdn = 0, n_attn = 0;                   // the GDN and attention layers among them
    std::vector<int> gdn_index, attn_index;      // per layer: its index among the card's GDN or attention layers (-1)
    // the batch windows' graphs, one per composition (model/batch_driver.hpp captures them on one card; a layer split's
    // forward_batch keeps each card's here itself)
    model::BatchShared batch;
    // a batch window's GDN gates run on gate_side beside the qkv/z product, from gate_fork to gate_join
    cudaStream_t gate_side = nullptr;
    cudaEvent_t gate_fork = nullptr, gate_join = nullptr;
    // a decode window's shared expert runs on ffn_side beside the router and the routed experts, from ffn_fork to ffn_join
    cudaStream_t ffn_side = nullptr;
    cudaEvent_t ffn_fork = nullptr, ffn_join = nullptr;
    cudaEvent_t ws_done = nullptr;               // orders non-captured multi-stream accesses to shared ws
    // the GDN commits since the last window (each on its session's side stream, reading the window scratch's GDN rows): the
    // next window waits for them before it writes those rows again (rec_wait), the commits themselves run side by side
    std::vector<cudaEvent_t> commit_ev;
    size_t commit_n = 0;
    std::unique_ptr<vision::Mmproj> mmproj;
    std::unique_ptr<vision::CudaEncoder> encoder;
    BlockDrafter bd_dec;                         // the block drafter as decode windows run it (its products in Q8 planes)
    Linear mtp_head;                             // the MTP drafter's head rows (mtp_vocab) as NVFP4 planes, when made (w null: none)
    std::vector<void*> owned;                    // device buffers the model allocated (Q8 plane copies, a wider workspace)
    std::vector<std::function<bool(void*)>> drafter_steps;   // bd_dec's forms, made once the weights have landed (attach_drafter)
    size_t drafter_tmp = 0;                      // the scratch they go through
    void* enc_arena = nullptr;
    size_t enc_bytes = 0;
    StagePtr prompt_split;                       // the prompt split: a second card reading long prompts' last layers (null: none)
    StagePtr split;                              // the layer split's second card: layers [le, n) (null: none)
    SplitHand* hand = nullptr;                   // the layer split's decode hand-off, on both cards' models (null: none)
    Model* split_model = nullptr;                // the split's second card's model, and its CUDA device
    int split_dev = -1;
    int dev = 0;                                 // the CUDA device this card's weights live on
    int home = 0;                                // the device of the card that holds layer 0; later cards' products plan as it
    ~Model();
    bool ensure_chunk(std::string& err);
    /// llama.cpp's MMQ readied for every product of the model (its kernels loaded for each format and height).
    bool ready_products(std::string& err);
    /// The image encoder placed in device memory for pictures of up to `tokens` merged tokens.
    bool vision_attach(int tokens, std::string& err);
    /// Its memory goes back.
    void vision_detach();
};

/// The decode windows' forms of the weights, which make_model makes (model_planes.cpp): the block drafter's matrices, and a
/// routed-expert model's dense matrices as Q8 planes.
bool decode_drafter(Model& m, std::string& err);
bool decode_planes(Model& m, std::string& err);

struct SessionState;
struct PeerStateDeleter {
    void operator()(SessionState* s) const;
};
/// One conversation's device state.
/// The vocabulary rows the MTP drafter's head scores: its pick is a proposal the full head verifies, so on an F8 or NVFP4
/// planes head the first kMtpVocab rows do (the drafter's logits row keeps -inf beyond them).
inline int64_t mtp_vocab(const Model& m) {
    const Linear& hd = m.w.head;
    return mtp_head_rows(hd.type, hd.rows, m.g.n_vocab);
}

struct SessionState {
    cudaStream_t stream = nullptr;
    cudaStream_t side = nullptr;                  // the GDN commit, beside the block drafter
    cudaEvent_t fork = nullptr, join = nullptr;   // the commit's start (after the window) and end
    Arena arena;
    float* gdn = nullptr;                        // per GDN layer: state [S][h_v][S], then conv history [C][3]
    // the other state buffer: a one-row window writes its state after the row there (alt_ready), and keeping the row
    // swaps the two instead of committing.  Every window graph reads the state where it was captured: wg[1] holds the
    // graphs captured while gdn was the second buffer
    float* gdn_alt = nullptr;
    float* gdn_first = nullptr;                  // the buffer gdn started as
    bool alt_ready = false;
    bool state_written = false;                  // a batch window of one row wrote its state in place: the commit is the conv history's
    size_t gdn_floats = 0;                       // per layer
    std::vector<uint16_t*> kc, vc;               // per attention layer: [cell][n_kv][head_dim] fp16 (null with int8)
    std::vector<kernels::KvInt8> kq;             // per attention layer: the int8 cache ({} with fp16)
    // per attention layer, with K/V streaming: the cells from Options::kv_resident on, in page-locked host memory
    // (device-mapped); {} without.  kc/vc/kq then hold only the first kv_resident cells
    std::vector<kernels::KvFar> far_kv;
    void* far_host = nullptr;
    int64_t cells = 0;                           // the session's own context when shorter than the model's, all on the card (0: max_context)
    // the row of the window scratch's GDN rows (WindowScratch::rec_qkv ...) where the last window put its rows, until its commit
    int rec_row = 0;
    int32_t* n_keep = nullptr;                   // device
    float* logits = nullptr;                     // [kWindow][n_vocab]
    int32_t* picks = nullptr;                    // device [kWindow]
    int64_t rope_delta = 0;                      // rope position - cell index for the next text token
    cudaGraphExec_t wg[2][kWindow + 1] = {};     // the decode window of T rows, captured once per T and state buffer
    cudaGraphExec_t tree_wg[2][kWindow + 1] = {}; // same for UBTree tree-verify windows
    cudaGraphExec_t bd_wg[2] = {};               // single-session block_draft graph ([0] linear, [1] UBTree)
    cudaGraphExec_t bctx_wg[kWindow + 1] = {};   // block_ctx_window graph per row count n
    cudaGraphExec_t mtp_wg[kWindow] = {};        // the drafter chain's step k (one row), captured on its first run
    // the drafter (null without one): its KV, the last window's normed hidden rows, and the row waiting for the
    // token after it (cell tail_cell, -1 none)
    uint16_t *mtp_kc = nullptr, *mtp_vc = nullptr;
    float *hid = nullptr, *tail = nullptr, *chain = nullptr;   // chain: [2][n_embd]
    float* lp = nullptr;                         // the drafter's picks [kWindow][kLogprobStride]
    int32_t* win_tok = nullptr;                  // the last window's tokens (device)
    int64_t tail_cell = -1;
    int32_t tail_pos3[3] = {};                   // 3D M-RoPE coordinates of tail_cell
    // the block drafter: its context K/V per layer (cyclic, dctx_cap cells), the last window's projected features,
    // its picks and their confidence, and the proposal each pick came from ([kWindow][top_k] candidates and their q)
    std::vector<uint16_t*> dk, dv;
    int64_t dctx_cap = 0, dctx_from = 0;         // cells; the first position its context holds
    float* dacc = nullptr;
    int32_t* dids = nullptr;
    float* dconf = nullptr;
    int32_t* dq_ids = nullptr;
    float* dq_p = nullptr;
    kernels::DraftTree* dtree = nullptr;   // UBTree draft proposal (node 0 = anchor, up to kWindow nodes)
    kernels::TreeVerifyOut* dtree_out = nullptr;   // GPU SpecInfer multi-child rejection sampling output
    // how the block drafter picks (temperature 0: its best candidates; above, drawn), set by the request's sampling
    float dtemp = 0.0f;
    bool dgreedy = true;   // sampled requests verify a causal chain so draws stay indexed by token position
    uint64_t dseed = 0;
    // the layer split: the second card's state of this conversation (its layers' cells and recurrent state; null: none),
    // and the device a second card's state lives on
    std::unique_ptr<SessionState, PeerStateDeleter> peer;
    int dev = -1;
    // with the KV pool: the per-position caches' reserved ranges (the kc/vc/kq/mtp pointers point into them)
    core::PooledKv pooled;
};

/// One session's device state on the card of model `m` (its layers' cells and recurrent state; on the card that holds layer
/// 0 also the logits, the picks and the drafter's state), on the current device; free_state releases it there.
bool init_state(Model& m, SessionState& st, std::string& err);
void free_state(SessionState& st);
/// The layer split's second card's state of the session `st` of model `m` (st.peer).
bool split_session(Model& m, SessionState& st, std::string& err);
/// Tokens [pos, pos + n) of the session `st` across the layer split's cards, the chunks pipelined (the second card reads a
/// chunk's later layers while the main card reads the next one's first layers); `progress` and `stop` as prompt_split_read's.
/// A session with an MTP drafter reads its prompt chunk by chunk (split_chunk): that drafter reads every chunk's last rows.
bool split_read(Model& m, SessionState& st, const int32_t* tokens, int n, int64_t pos, const std::function<void(int)>& progress,
                const std::function<bool()>& stop, std::string& err);
/// A prompt chunk across the layer split's cards, one after the other (forward_chunk's arguments).
bool split_chunk(Model& m, SessionState& st, const int32_t* tokens, const float* rows, int T, int64_t pos, const int32_t* pos3,
                 std::string& err);

/// Runs a decode window of T rows at cells pos..pos+T-1 (`pos3` [T][3] their rope positions); leaves the logits in
/// st.logits and the GDN rows for the commit.
bool forward_window(Model& m, SessionState& st, const int32_t* tokens, int T, int64_t pos, const int32_t* pos3,
                    std::string& err, const kernels::DraftTree* tree = nullptr);
/// One window of S sessions as one batch: segment k is segs[k].T rows (tokens and pos3 [row][3] packed in segment order, at
/// most Model::rows in all) at cells segs[k].pos.. of its session; runs on the first session's stream. stage_batch puts the
/// rows' inputs, segment geometry and per-layer cache pointers on the card; batch_body launches the window from them into
/// WindowScratch (capturable by shape alone, independent of which sessions are in the batch); forward_batch runs both on a
/// layer split's cards, each card's graphs in its model's batch.
struct BatchSeg {
    SessionState* st = nullptr;
    int T = 0;
    int64_t pos = 0;
    const kernels::DraftTree* tree = nullptr;
};
model::GraphLru<core::CapturedGraph>::Key batch_graph_key(const Model& m, const BatchSeg* segs, int S);
void stage_batch(Model& m, const BatchSeg* segs, int S, const int32_t* tokens, const int32_t* pos3);
void batch_body(Model& m, const BatchSeg* segs, int S);
bool forward_batch(Model& m, const BatchSeg* segs, int S, const int32_t* tokens, const int32_t* pos3, std::string& err);
/// Runs a prompt chunk; rows are token embeddings, or `rows` (fp32 [T][n_embd]) when given.  `pos3` [T][3].
/// `paced`: decode windows run beside it (PrefillRequest::beside): its layers go out a few at a time, at most two slices in
/// flight, and none while model::beside_yield() is set.
bool forward_chunk(Model& m, SessionState& st, const int32_t* tokens, const float* rows, int T, int64_t pos,
                   const int32_t* pos3, std::string& err, bool paced = false);
/// A prompt chunk in phases (forward_chunk runs them in turn).  chunk_start: the bounds (host [2], null: {0, T}) and
/// positions, then the input rows into the BF16 residual (token embeddings, or `rows`; neither: the caller places it).
void chunk_start(Model& m, SessionState& st, const int32_t* tokens, const float* rows, int T, const int32_t* pos3,
                 const int32_t* bounds = nullptr);
/// Layers [l0, l1) of the chunk in m.cs; with `taps`, the block drafter's features of its target layers in the range
/// into cs.dacc (the first target layer's written, the later ones' added).  The last layer's rows are made in full when
/// something reads them (`read_last`, a drafter), else only its cells.
void chunk_layers(Model& m, SessionState& st, int T, int64_t pos, int l0, int l1, const BlockDrafter* taps, bool read_last = false);
/// The block drafter's feature projection j of the rows in cs.x into cs.dacc (j == 0 writes it, later ones add).
void chunk_tap(Model& m, SessionState& st, int T, const BlockDrafter& taps, size_t j);
/// After the last layer: the block drafter's context from cs.dacc, or the MTP history.
bool chunk_finish(Model& m, SessionState& st, int T, int64_t pos, std::string& err, const int32_t* pos3 = nullptr);
/// The block drafter's context cells at positions pos .. pos + n - 1 from n rows of features `dacc` (device).
void block_ctx_chunk(Model& m, SessionState& st, const float* dacc, int n, int64_t pos);

/// The stage on CUDA device `dev` with layers [l_min, n_layers) of `w` (their weights on `dev`, the other layers empty):
/// its memory, before the weights land.
StagePtr make_prompt_split(Model& main, int dev, int l_min, const Weights& w, std::string& err);
/// Reads tokens [pos, pos + n) of the session `st` (of model `main`) across the cards, true; false with empty `err` when the
/// read is too short for it (more than two chunks) or the session cannot take it (the caller reads them on the main card).
/// `stop` is asked between chunks on both cards: true ends the read where it is (the session then holds a part of the prompt
/// only, as after a stopped read on the main card), true returned.
bool prompt_split_read(Stage& stage, Model& main, SessionState& st, const int32_t* tokens, int n, int64_t pos,
                      const std::function<void(int)>& progress, const std::function<bool()>& stop, std::string& err);

/// The commit of the last window's first n rows into the recurrent state.
void commit_window(Model& m, SessionState& st, int n, cudaStream_t s, bool conv_only = false);

/// The block drafter's context from the last window's first n rows (st.dacc) at positions pos.. .
bool block_ctx_window(Model& m, SessionState& st, int n, int64_t pos, std::string& err);
/// The block drafter's pass after `anchor` at `pos`: its picks for slots 1 .. block-1 into st.dids / st.dconf.
/// The block is `width` rows (the drafter's block or wider, up to kWindow: one anchor, then mask tokens).
bool block_draft(Model& m, SessionState& st, int32_t anchor, int64_t pos, int width, std::string& err);
/// The same pass for S sessions at once (session k's block of widths[k] rows, at least the drafter's block, at most Model::rows
/// in all), on `stream` (null: the first session's).
bool block_draft_batch(Model& m, SessionState* const* sts, const int32_t* anchors, const int64_t* pos, const int* widths, int S,
                       std::string& err, cudaStream_t stream = nullptr);

/// The drafter over n rows of (hidden, next token) pairs at cells c0..c0+n-1: `hid` device rows [n][n_embd] (main's
/// normed hidden, or the drafter's own output), `tok` device ids of the tokens after them.  Writes its KV; with
/// `out` (device [n][n_embd]) also its normed output rows and, for the last row, the head's pick and probability
/// into lp_row (row_logprobs layout, device).  n <= kWindow.  `pos3` (optional, [n][3]): explicit M-RoPE positions.  Runs on
/// `stream` (null: the session's).
bool mtp_window(Model& m, SessionState& st, const float* hid, const int32_t* tok, int n, int64_t c0, float* out,
                float* lp_row, std::string& err, const int32_t* pos3 = nullptr, cudaStream_t stream = nullptr);
/// Step k of the drafter's chain (mtp_window of one row with `out`): its kernels run as a graph, captured on the step's first
/// run, whose positions come from the device like a decode window's.
bool mtp_step(Model& m, SessionState& st, int k, const float* hid, const int32_t* tok, int64_t c0, float* out, float* lp_row,
              std::string& err, const int32_t* pos3 = nullptr, cudaStream_t stream = nullptr);
/// One drafter step (mtp_step) for S sessions at once, a row each: row i reads `hid` (device [n_embd]) and the token at `tok`
/// (device), at cell c0 of its session's drafter cache (`pos3`: its rope position, null: text), and leaves its output row
/// in `out` and its pick in `lp` (row_logprobs layout). Each row's bits are its mtp_step's: the drafter's products, norms and
/// experts are row-invariant and its attention reads the row's own session's cache. Runs on `s`.
struct MtpRow {
    SessionState* st = nullptr;
    const float* hid = nullptr;
    const int32_t* tok = nullptr;
    int64_t c0 = 0;
    const int32_t* pos3 = nullptr;
    float* out = nullptr;
    float* lp = nullptr;
};
bool mtp_batch(Model& m, const MtpRow* rows, int S, cudaStream_t s, std::string& err);
/// The drafter's history of several sessions' kept windows at once (each session's mtp_window calls of its settle): session
/// i's `n` kept rows of the window at `pos` (its hid rows and win_tok), after its waiting row (`tail`). KV only; each row's
/// cells the bits its mtp_window writes.
struct MtpHist {
    SessionState* st = nullptr;
    int n = 0;
    int64_t pos = 0;
    bool tail = false;
};
bool mtp_history_batch(Model& m, const MtpHist* hs, int S, cudaStream_t s, std::string& err);
/// The drafter's history over a prompt chunk's pairs (n <= kChunk), KV only: hidden rows `hid`, next tokens `tok`
/// (device ids) or next rows `emb` (device [n][n_embd]).  `pos3` (optional, [n][3]): explicit M-RoPE positions.
bool mtp_chunk(Model& m, SessionState& st, const float* hid, const int32_t* tok, const float* emb, int n, int64_t c0,
               std::string& err, const int32_t* pos3 = nullptr);

}  // namespace xolotl::dense
