// include/xolotl/models/qwen4exp/decode/dflash2.hpp - the DFlash 2 block drafter on the GPU (the pack's `dflash2` section,
// meta.dflash2; tools/convert/dflash2_attach.py).
//
// Its context is the target: for a few target layers (the taps), the next layer's block input (the hyper-connection
// read's mixed rows, before attention), per position, projected (fc over the taps side by side), normed (hidden_norm)
// and, per drafter layer, keyed (k_proj, k_norm, RoPE) and valued (v_proj) into that layer's ring of `window`
// positions.  A draft is one block of `block` rows at the positions pos .. pos + block - 1: the target's embedding of
// the anchor (the token at pos), then of the mask token.  Each sliding-window layer wraps its attention and its SwiGLU
// MLP in a two-tap grouped dynamic convolution along the block's rows (prepare on the normed input, finish on the
// sublayer's output); the attention reads the context and the block's own keys, causal over the block when the drafter
// is.  Rows 1 .. block - 1, normed (norm), are scored by the target's head: their top candidates (with the pack's int8 head, its
// 16 best rows per column on tensor cores without the logits, head_topk.hpp; the selector's softmax over a row's
// candidates does not change with the row's log-sum-exp, so their raw scores stand for their log probabilities), and the
// selector's rank-`rank` bilinear walk (candidate_path) picks one path through them, each draft with its chance.
//
// Projections run on the window gemm as the pack stores them: BF16 as in the checkpoint, or rounded by the converter (q,
// k, v, o and the MLP's NVFP4 planes, the others Q8_0, read as Q8 planes); drafts only, every draft is verified exactly.
// The head is the target's own.  With the pack's draft vocabulary (its mtp/draft_vocab: the base tier) the head scores
// only the listed tokens' rows and kCtxRows context rows, read from the target's head through an id map: the context
// rows hold the tokens the list lacks that the conversations used (each draft's anchor, a prompt's latest ones), the
// oldest replaced first.  The candidates are the best of those rows, each the value the whole head gives it, so a draft
// changes only where a token outside the scored rows would have been among them.  The selector's codebooks then keep the
// listed tokens' rows on the device and the whole tables in mapped host memory, read for the other tokens (the same
// values, so the same picks).  One ring set per session (a batch slot
// or the main sequence).  Every call runs on the stream it is given.
#pragma once

#include "xolotl/kernels/q8_mma.hpp"

#include "xolotl/core/model_file.hpp"
#include "xolotl/kernels/dense_ops.hpp"
#include "xolotl/kernels/sampler.hpp"
#include "xolotl/kernels/window_gemm.hpp"
#include "xolotl/models/qwen4exp/decode/dflash2_vocab_map.hpp"
#include "xolotl/models/qwen4exp/decode/layout.hpp"
#include "xolotl/models/qwen4exp/decode/native_head.hpp"

#include <algorithm>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace xolotl::core {


inline void bind_batch_drawn_row(kernels::SamplerParams& sp, int t, int j, int n, const int32_t* tokens) {
    if (sp.n_drawn > 0 && j < sp.n_drawn && j + 1 < n && sp.q_ids && sp.q_p && sp.q_n > 0) {
        sp.n_drawn = 1;
        sp.drafts = tokens + t + 1;
        sp.q_ids += (size_t) j * sp.q_n;
        sp.q_p += (size_t) j * sp.q_n;
    } else {
        sp.n_drawn = sp.q_n = 0;
        sp.drafts = sp.q_ids = nullptr;
        sp.q_p = nullptr;
    }
}

struct Dflash2Config {
    int layers = 0, block = 0, mask_id = 0, window = 0, n_head = 0, n_kv = 0, head_dim = 0, ff = 0, conv_group = 0;
    int rank = 0, top_k = 0;
    bool causal = false;
    float theta = 0.0f, eps = 1e-6f;
    std::vector<int> targets;   ///< zero-based ids of the target layers it taps (each through the next layer's block input), in the fc's order
    /// meta.dflash2 of a pack, checked against the target's widths; false with `err` when it cannot run.
    static bool from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, Dflash2Config& out,
                          std::string& err);
};

class Dflash2Drafter {
public:
    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// The bytes `load` and `bind` place on the device for `sessions` sessions and windows of up to `window_rows` rows
    /// (weights, session 0's ring set, the lanes, the scratch of `sessions` batch slots, the head's top-k scratch for an
    /// int8 head of `head_bytes`); the other sessions' ring sets come on their first use (`rings_for`).
    static uint64_t plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, int window_rows,
                               uint64_t section_bytes, uint64_t head_bytes);
    /// Reads the section's weights to the current device and holds `sessions` sessions, session 0's ring set allocated
    /// (the others' on their first use, `rings_for`); `vocab`: the draft vocabulary (int32 ids), empty for none;
    /// `window_rows`: the most rows a verify window writes to lane 0's taps.
    bool load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g, int sessions,
              int window_rows, std::string& err, bool mapped_shared = false);
    /// One session's ring set, in bytes as it is allocated (one allocation).
    uint64_t ring_set_bytes() const { return ring_set_bytes(c_); }
    /// The same from the drafter's config alone (--gpu-plan counts it).
    static uint64_t ring_set_bytes(const Dflash2Config& c);
    /// A ring's cells: a window and a block past it, so a block's own cells never cover a position the window still reads.
    static int64_t ring_cells(const Dflash2Config& c) { return c.window + 64; }
    /// Session `sess` holds its ring set.
    bool has_rings(int sess) const { return sess >= 0 && (size_t) sess < rings_.size() && rings_[(size_t) sess][0].k != nullptr; }
    /// Allocates session `sess`'s ring set, zeroed before it returns, unless it holds one; on failure nothing is held. The
    /// caller makes room for it first (the server counts it against the expert cache); commit, commit_window, draft and
    /// draft_batch refuse a session without one.
    bool rings_for(int sess, std::string& err);
    /// A slot copy leaves its drafter's rings behind. Start attention at the copied position; 0 clears the floor.
    void forget_before(int sess, int64_t pos);
    /// Keep a copied slot's history contiguous when a prompt chunk only commits its tail.
    void skip_prompt_gap(int sess, int64_t tail);
    /// The target's head (Q8_0 rows the native MMVQ takes) and its vocabulary.
    bool bind(const NativeHead* head, int64_t n_vocab, std::string& err);
    /// The device bytes `bind` allocates after a `load` of this config, draft vocabulary and `sessions`, for a head of this
    /// form and `n_vocab` rows: the int8 head's top-k scratch, or the logits and their log-prob scratch. From the pack and
    /// the flags alone: the start sizes its expert cache beside it, and --gpu-plan counts it.
    static uint64_t bind_bytes(const Dflash2Config& c, const FileRange& vocab, int64_t n_embd, int sessions, const NativeHead::Form& head,
                               int64_t n_vocab);
    /// A request's prompt: its latest tokens the list lacks take context rows (with a draft vocabulary).
    void note_prompt(const int32_t* ids, int64_t n);
    bool on() const { return w_ != nullptr; }
    const Dflash2Config& config() const { return c_; }
    int drafts() const { return c_.block - 1; }

    /// The taps: [tap_rows(lane)][targets][n_embd] fp32 on the device, one set a lane: lane 0 the windows' (the serving
    /// thread's drafts; a window's rows), lane 1 the prompt reads' (kTapRows rows of a chunk; a read may run beside other
    /// slots' windows).  Row r's tap of target slot k is at taps(lane) + (r * targets + k) * n_embd.
    static constexpr int kTapRows = 2048;
    static constexpr int kPromptCommitChunk = 256;
    float* taps(int lane) const { return lane_[lane].taps; }
    int tap_rows(int lane) const { return lane_[lane].rows; }
    int64_t tap_ld() const { return (int64_t) c_.targets.size() * n_embd_; }
    /// The tap slot that reads completed layer `l`, or -1.
    int tap_slot(int64_t l) const;

    /// Context: tap rows [row0, row0 + n) of `lane` are positions pos .. pos + n - 1 of session `sess`.  Lane 1 runs on the
    /// drafter's own stream and returns once it has run.
    bool commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err,
                const float* taps_override = nullptr);
    /// commit(0, sess, 0, n, ...) on the drafter's early stream once `after` has fired (a solo window's taps), and work
    /// queued on `s` from now on waits for it.  The window's rejected rows land at positions the next draft's block
    /// writes before it reads them (pos + kept onwards, fewer than a block), so a window's rows commit before the host
    /// knows how many it keeps.
    bool commit_after(cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err);
    /// A batch window's context on lane 0 at once: slot i's tap rows [row0[i], row0[i] + n[i]) are positions pos[i] ..
    /// of session sess[i].  One pass of the projections over the window's rows (each row's result is its own, so the
    /// same as `commit` slot by slot), then each slot's rows into its rings.
    bool commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count, cudaStream_t s,
                       std::string& err, const float* taps_override = nullptr);
    /// A block from `anchor` at `pos` for session `sess`: its drafts land in pinned memory, read by `take` once `s` has run.
    /// When `draw` is non-null with temperature > 0, draws drafts from softmax(score / draw->temperature) and writes the
    /// exact top-k proposal distribution and tokens into the dedicated solo bank.
    bool draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err,
               const kernels::CandidateDraw* draw = nullptr);
    static constexpr int kBatchSlots = 64;
    static size_t bank_offset(int bank, int drafts, int top_k) { return (size_t) bank * drafts * top_k; }
    const int32_t* slot_q_ids_dev(int sess, int out_bank = 0) const {
        return q_ids_bank_[mapped_shared_ ? (out_bank & 1) : 0] + bank_offset(sess, drafts(), c_.top_k);
    }
    const float* slot_q_p_dev(int sess, int out_bank = 0) const {
        return q_p_bank_[mapped_shared_ ? (out_bank & 1) : 0] + bank_offset(sess, drafts(), c_.top_k);
    }
    const int32_t* solo_ids_dev() const { return solo_ids_; }
    const int32_t* solo_q_ids_dev() const { return slot_q_ids_dev(kBatchSlots, 0); }
    const float* solo_q_p_dev() const { return slot_q_p_dev(kBatchSlots, 0); }
    static void bind_draw_bank(kernels::CandidateDraw& draw, const int* sess, int i, int drafts, int top_k, int32_t* ids, float* p) {
        const size_t off = bank_offset(sess ? sess[i] : kBatchSlots, drafts, top_k);
        draw.q_ids = draw.temperature > 0.0f ? ids + off : nullptr;
        draw.q_p = draw.temperature > 0.0f ? p + off : nullptr;
    }
    /// The last draft's tokens and chances (block - 1 of them, at most max_n); syncs `s`.
    bool take(cudaStream_t s, int32_t* ids, float* conf, int max_n, int& out_n, std::string& err);
    static bool batch_plan_valid(const int* sess, int count) {
        if (count < 1 || count > kBatchSlots) return false;
        bool seen[kBatchSlots] = {};
        for (int i = 0; i < count; ++i) {
            if (sess[i] < 0 || sess[i] >= kBatchSlots || seen[sess[i]]) return false;
            seen[sess[i]] = true;
        }
        return true;
    }
    /// The slots one pass takes: the projections' activation quantize holds at most kPassRows rows (a block each).
    static constexpr int kPassRows = 320;
    static int pass_slots(int block) { return std::max(1, std::min(kBatchSlots, kPassRows / block)); }
    /// The block a batch draft of `count` slots runs: the rows a slot's window takes in a full round (the anchor and its drafts),
    /// plus the anchor's own row, never more than the pack's block.
    int batch_block(int count) const;
    /// Each session drafts from anchor[i] at pos[i] using its own rings and proposal bank sess[i].
    /// Passes stage readbacks in compact launch order without waiting between passes.
    bool draft_batch(const int* sess, const int32_t* anchor, const int64_t* pos, int count, cudaStream_t s, std::string& err,
                     const kernels::CandidateDraw* draws = nullptr, int out_bank = 0);
    uint64_t launch_gen() const { return launch_gen_; }
    /// Read compact row i of launch gen. Its first read waits for the entire batch.
    bool take_batch(uint64_t gen, int i, cudaStream_t s, int32_t* ids, float* conf, int max_n, int& out_n, std::string& err);

    double ms_draft = 0;
    int64_t rounds = 0;

private:
    /// A projection as the window gemm reads it: BF16 rows, Q8 planes or NVFP4 planes (`scale` its FP32 multiplier).
    struct Mat {
        const uint8_t* w = nullptr;
        const float* scale = nullptr;
        kernels::wgemm::Format fmt = kernels::wgemm::Format::Bf16;
    };
    struct Layer {
        Mat q, k, v, o, gate, up, down, conv_a, conv_f;
        float *attn_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *base_a = nullptr, *base_f = nullptr;
    };
    struct Ring { uint16_t *k = nullptr, *v = nullptr; };
    // many rows of a Q8 projection take q8_mma.hpp's tiles, picked from `table`
    void gemm(const Mat* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act, int T,
              const kernels::wgemm::Workspace& ws, cudaStream_t s,
              kernels::q8mma::Table table = kernels::q8mma::Table::Split) const;
    void* dev(size_t bytes, bool& ok);
    /// One pass of draft_batch: its sessions are slots out0 .. out0 + count - 1 of the call.
    bool draft_pass(const int* sess, const int32_t* anchor, const int64_t* pos, int count, int out0, cudaStream_t s,
                    std::string& err, const kernels::CandidateDraw* draws = nullptr, int out_bank = 0);
    bool emit_draft_pass(const int* sess, const int64_t* pos, int count, int out0, bool use_pos_dev, cudaStream_t s, std::string& err);
    bool retire_scratch(std::string& err);
    void destroy_batch_graphs();
    void pre_attn(int l, cudaStream_t s);    // layer l from its input up to q, k and v
    void post_attn(int l, cudaStream_t s);   // layer l from its attention's output to its output
    void head_pick(cudaStream_t s, const kernels::CandidateDraw* draw_in);   // the head's candidates and the path through them
    void part(int k, cudaStream_t s, const kernels::CandidateDraw* draw_in = nullptr);
    void run_part(int k, cudaStream_t s);

    Dflash2Config c_;
    int64_t n_embd_ = 0, n_vocab_ = 0, cap_ = 0;
    std::vector<void*> allocs_;
    uint8_t* w_ = nullptr;   // the section's bytes on the device
    Mat fc_, sel_h_;
    const uint16_t *pred_ = nullptr, *succ_ = nullptr;   // the selector's codebooks on the device, or their listed rows
    // with a draft vocabulary: token id's row of pred_ / succ_ (-1: read from the whole tables in mapped host memory)
    const int32_t* col_of_ = nullptr;
    const uint16_t *pred_all_ = nullptr, *succ_all_ = nullptr;   // the whole tables' device view
    void *pred_host_ = nullptr, *succ_host_ = nullptr;           // pinned
    bool map_selector_codebooks(const uint16_t* pred, const uint16_t* succ, size_t bytes);
    bool shortlist_selector(const uint16_t* pred, const uint16_t* succ, const std::vector<int32_t>& listed,
                            std::string& err);
    float *hidden_norm_ = nullptr, *norm_ = nullptr;
    std::vector<Layer> L_;
    std::vector<std::vector<Ring>> rings_;   // [session][layer]
    std::vector<int64_t> from_;              // [session] the lowest position its rings hold of its conversation
    const NativeHead* head_ = nullptr;
    // scratch: a lane's taps and commit buffers, lane 0's also the draft's
    struct Lane {
        int rows = 0;      // tap rows: a commit's rows
        int work_rows = 0; // max rows processed per commit chunk
        int kv_rows = 0;   // rows of kb and vb
        float* taps = nullptr;
        void* act = nullptr;   // bf16 rows for the window gemm: `rows` x (targets * n_embd), lane 0's also a draft's rows
        float *ctx = nullptr, *kb = nullptr, *vb = nullptr;   // kb / vb: the K and V rows of kv_layers' layers at once
        int32_t* pos3 = nullptr;
        int32_t* h_pos = nullptr;   // pinned, a ring of kStages * rows rows: the commits between two syncs fit in it
        int64_t at = 0;
        kernels::wgemm::Workspace ws;
    };
    static constexpr int kStages = 4;
    Lane lane_[2];
    int kv_layers(const Lane& ln, int T) const;
    void kv_project(Lane& ln, int T, int l0, int l1, cudaStream_t s) const;
    cudaStream_t own_ = nullptr;   // lane 1's stream
    cudaStream_t early_ = nullptr;   // commit_after's
    cudaEvent_t early_done_ = nullptr;
    void* act_ = nullptr;
    void head_logits(const void* x_q8_1, int rows, cudaStream_t s);
    float *xn_ = nullptr, *kb_ = nullptr, *vb_ = nullptr;
    float *x_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qo_ = nullptr, *tmp_ = nullptr;
    float *g_ = nullptr, *u_ = nullptr, *att_scr_ = nullptr, *logits_ = nullptr, *lp_ = nullptr, *lp_scr_ = nullptr;
    float* selh_ = nullptr;
    float* mask_x_ = nullptr;   // the mask token's embedding, rows 1 .. block - 1 of every solo draft's input
    bool mask_x_set_ = false;   // mask_x_ holds the bound embedding's rows (load and bind clear it)
    float* pairs_ = nullptr;    // candidate_path's pair scores
    void* hq_ = nullptr;
    void* topk_scr_ = nullptr;   // the int8 head's top-k scratch (head_topk.hpp; a pack with the head_i8 section)
    const uint8_t* i8_planes_ = nullptr;   // the int8 head as bit planes (NativeHead::i8p)
    const float* i8_scales_ = nullptr;
    // the draft vocabulary: position p of the head's list is token map[p]: the base list, the context rows (a ring), -1 padding
    FileRange vocab_;
    Dflash2VocabMap vocab_map_;
    std::mutex from_mu_;                ///< guards from_, the per-session ring floor: the serving thread (slot ops, decode
                                        ///< windows) and the prompt-read thread both RMW it for the same session, and a
                                        ///< stale value makes attn_qk_prepare's slot p % cap_ land outside what was
                                        ///< projected (an OOB ring write)
    static constexpr int kOutBanks = 2;
    bool mapped_shared_ = false;
    void* solo_ids_host_ = nullptr;
    void* ids_host_[kOutBanks] = {};
    void* q_ids_host_[kOutBanks] = {};
    void* q_p_host_[kOutBanks] = {};
    int32_t* ids_bank_[kOutBanks] = {};
    int32_t* q_ids_bank_[kOutBanks] = {};
    float* q_p_bank_[kOutBanks] = {};
    cudaEvent_t lane0_ev_ = nullptr;
    bool lane0_ev_recorded_ = false;
    int32_t *tok_ = nullptr, *picks_ = nullptr, *ids_ = nullptr;
    int32_t* solo_ids_ = nullptr;
    int32_t* q_ids_ = nullptr;   // [physical slots + solo][block-1][top_k]
    float* q_p_ = nullptr;
    kernels::CandidateDraw* d_draws_ = nullptr;   // [kBatchSlots] per-slot CandidateDraw on device
    kernels::CandidateDraw* h_draws_ = nullptr;   // pinned host staging for d_draws_
    int64_t sel_rows_ = 0;
    float* conf_ = nullptr;
    int32_t *h_meta_ = nullptr, *h_ids_ = nullptr;   // pinned
    float* h_conf_ = nullptr;
    int64_t att_cells_ = 0;
    int rows_max_ = 0;          // the rows the draft scratch holds (block x batch slots)
    int blk_ = 0;               // the block of the batch draft in flight (batch_block), its drafts blk_ - 1 a slot
    uint64_t launch_gen_ = 0;
    int batch_count_ = 0;
    bool batch_synced_ = true, batch_failed_ = false, scratch_in_flight_ = false;
    cudaStream_t scratch_stream_ = nullptr;
    // per-slot-set CUDA graph capture for draft_batch (--exp df_batch_graph=1, default on)
    bool df_batch_graph_on_ = true;
    bool batch_warmed_ = false;
    struct BatchGraph {
        std::vector<int> key;   // [out0, sess[0..count-1]]
        cudaGraphExec_t exec = nullptr;
        bool tried = false;
    };
    std::vector<BatchGraph> batch_graphs_;
    std::vector<cudaGraphExec_t> parts_;   // a draft's parts between its attention calls, as graphs
    bool graphs_ = true;
};

}  // namespace xolotl::core
