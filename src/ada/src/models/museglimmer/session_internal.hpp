// src/models/museglimmer/session_internal.hpp - one conversation of Muse Glimmer: its caches (a window ring per sliding-window
// layer, a cell per position for each global layer) and the forward of a decode window, replayed from a CUDA graph per
// window shape.
//
// A row's result does not depend on the other rows of its call: the products take a fixed reduction order per row, the
// attention splits a row's keys by its own key count and the glue runs a block per row. The positions and tokens are read
// on the card, and the global layers' launch bound (a power of two of keys) only sizes their grid. A batch window
// (docs/architecture/batching.md) is the same forward over several sessions' rows, each segment's attention reading and
// writing its own session's caches.
#pragma once

#include "xolotl/core/conversation_cache.hpp"
#include "xolotl/core/device_copy.hpp"
#include "xolotl/core/expert_map.hpp"
#include "xolotl/core/graph.hpp"
#include "xolotl/core/head_draws.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/core/window_sync.hpp"
#include "xolotl/kernels/logprobs.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/kernels/sampler.hpp"
#include "xolotl/kernels/window_gemm.hpp"
#include "xolotl/log.hpp"
#include "xolotl/model/batch_driver.hpp"
#include "xolotl/models/museglimmer/kernels.hpp"
#include "xolotl/program/expert_spill.hpp"
#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/prompt.hpp"
#include "models/museglimmer/split_run.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace xolotl::models::museglimmer {

namespace bk = xolotl::kernels;
namespace wg = xolotl::kernels::wgemm;

constexpr int kStage = 4;   // pinned staging slots for a call's tokens and positions

// The forward scratch every session of the model shares (one call at a time: each call syncs its stream before it
// returns, and a batch window syncs every session's stream before it starts) for R rows, and the batch windows' graphs.
// The main one holds a batch window's rows and the prompt path; `side` a decode window's, for a slot's short prompt chunk
// read beside the batch windows (on the reading thread). One session runs no batch window and reads nothing beside one:
// it has neither `side` nor the batch logits.
struct Shared {
    int R = kRows;
    float *x = nullptr, *tmp = nullptr, *mlp = nullptr, *xn = nullptr;   // [R][E]
    float *qg = nullptr, *qp = nullptr;                                  // [R][qgkv rows], [R][n_head hd]
    void* act = nullptr;                                                 // wgemm activations
    void* act_h = nullptr;                                               // the SwiGLU's bf16 rows for the down product
    wg::Workspace ws;                                                    // the products' split-K sums
    float* attn_scr = nullptr;
    float* hraw = nullptr;                                               // the head's rows [R][vocab rows]
    float* blog = nullptr;                                               // a batch's logits [R][V]
    int32_t* io = nullptr;                                               // tokens [R], positions [R]
    int32_t* tree = nullptr;                                             // a tree window's key tables [kRows][kTreeSlots], then its rows' depths [kRows]
    model::BatchShared batch;
    DraftScratch draft;                                                  // with a drafter (drafter.hpp)
    cudaEvent_t draft_done = nullptr;                                    // the last drafter pass on `draft`
    PromptPath prompt;
    std::unique_ptr<Shared> side;
    std::unique_ptr<SplitShared> split;                                  // [split] the later cards' (split_run.hpp)
    std::vector<void*> bufs;
    // session.cpp; `head`: the head's rows (not on a split's later card)
    ~Shared();
    bool init(const MuseGlimmerModel& m, int rows, bool main, std::string& err, bool head = true);
};

class Session final : public model::BatchSession {
public:
    explicit Session(MuseGlimmerModel& m) : m_(m), g_(m.geo()) {}
    // session.cpp
    ~Session() override;
    bool init(std::string& err);
    // session_decode.cpp
    model::Result decode_window(const model::DecodeRequest& r) override;
    /// The drafter's view of the target's states: tap j (0..kTaps-1) is the residual after layer kTapLayers[j], `rows`
    /// fp32 rows of n_embd at `x`, projected into the scratch's tap sum (drafter.cpp). A no-op without a drafter.
    void drafter_tap(int j, const float* x, int rows);

    int batch_rows() const override { return sh_->R; }
    /// From kOneRowSlots running slots a round takes one row a slot, no drafts: the drafter's passes (a block of 16 rows
    /// and the head over each of them) cost more than the drafts a slot's share of the rows can take (measured: the slots'
    /// aggregate at 16 and 32 drafted is about two thirds of undrafted, at 8 about the same).
    int round_rows(int slots) const override { return slots >= kOneRowSlots ? slots : batch_rows(); }
    static constexpr int kOneRowSlots = 16;
    /// A batch window of one row a slot from kOneRowSlots slots drafts nothing after it: its rows skip the drafter's taps and
    /// context (their cost was the gap to undrafted rounds), and a slot's rings start again from the first window that
    /// commits once it drafts (note_commit), the block reading the context from there.
    static bool no_context(const model::BatchView& v) { return v.n >= kOneRowSlots && v.w.rows == v.n; }
    /// Two to kFullWindowSlots running slots each draft and verify their whole window's share of the rows: two slots' full
    /// windows outrun the confident rule's two to four drafts a slot (measured: two slots +13% together, three +3%, four
    /// and eight 5-8% below it). A lone slot keeps its own window.
    bool full_draft_windows(int slots) const override { return slots >= 2 && slots <= kFullWindowSlots; }
    static constexpr int kFullWindowSlots = 3;

protected:
    // the hooks of the shared driver (model/batch_driver.hpp)
    const char* batch_name() const override { return "museglimmer"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return sh_->batch; }
    cudaStream_t batch_stream() const override { return stream_; }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override;
    bool batch_forward(const model::BatchView& v, std::string&) override;
    // a split runs its windows' graphs itself, one a card (split_window)
    bool batch_captured() const override { return !m_.cut().split(); }
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override {
        return draw(v.reqs[i], 0, v.head[i], err, v.stream);
    }
public:
    // session_prompt.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    // [vision] a picture's rows: the encoder's region borrows the prompt path's buffers (and the room planned beside the
    // caches) while a request's pictures are read; images_done gives it back
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override;
    void images_done() override;
    model::Result encode_video(const std::string& path, double fps, int max_frames,
                               const std::function<bool(const std::vector<float>& rows, int n)>& group, int& groups,
                               model::ImageGrid& grid, std::vector<double>& times) override;
    bool reads_video() const override { return m_.encoder().staged(); }
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid,
                                     const model::PrefillCallbacks&) override;
    // session_decode.cpp
    model::Result set_logit_bias(const float* bias) override;
    // the ablation's per-prompt switch (--ablate): on for the rows run from here
    bool has_prompt_switch() const override { return !m_.switch_probes().empty(); }
    void set_control_vector(bool on) override {
        abl_on_ = on && has_prompt_switch();
        sh_->prompt.set_ablation(abl_on_);
    }
    model::Result prompt_switch_score(int32_t token, int64_t pos, float& score) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    std::string info_words() const override;
    bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    model::Result set_low_memory(bool, int64_t&) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    int max_verify_window() const override { return kRows; }
    // a window's rows verify drafts once the model holds a drafter (--spec N: N rows a window, at most kRows)
    int max_window() const override { return m_.has_drafter() ? std::clamp(m_.flags().spec, 1, kRows) : 1; }
    // prompt lookup and grammar drafts: any window's rows verify alike
    bool copy_drafts() const override { return max_window() > 1; }
    // drafter.cpp: the block drafter's drafts after `anchor`, the token at `pos`
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    // batch_draft.cpp: the blocks of several sessions of this model in passes through the shared scratch
    model::Result draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                              int count) override;

    // ---- conversations: the global layers' cells by position (save_cells / restore_cells), the window rings by checkpoint
    // (running_state). A checkpoint at `pos` holds a ring's cells of the window's positions before `pos`, the only ones a
    // row at `pos` or later reads; the ring holds them while the session has not run more than kChunk rows past `pos`.
    // session_state.cpp
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override;
    model::Result running_restored(int64_t pos, const uint8_t*) override;

    /// The parked cells' format (ConversationKv::format: 3 fp16, 1 E4M3, 4 scaled int8, 5 NVFP4) and a global layer's cell bytes
    int cell_format() const {
        const KvType t = m_.kv_type();
        if (g_.hierarchical) return 6;   // keep approximate histories separate from ordinary INT8
        return t == KvType::N4 ? 5 : t == KvType::I8 ? 4 : t == KvType::F8 ? 1 : 3;
    }
    size_t cell_bytes() const { return (size_t) kv_cell_bytes(layer_kv(m_.kv_type(), false), g_.n_kv, g_.hd); }
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    // a split reads its prompts between the windows (its prompt chunks cross the cards on their streams)
    int prefill_window_rows() const override { return m_.cut().split() ? 0 : kChunk; }
    int prefill_beside_rows() const override { return 1; }
    std::vector<CardKv> kv_by_card() const override;
    std::vector<CardKv> kv_unmapped_by_card() const override;

private:
    model::Result lend_encoder();   // session_prompt.cpp: the encoder's room from the prompt path's buffers
    static model::Result stale() {
        return {model::Status::Error, "museglimmer: a failed read left the conversation's state unknown: start it over or restore a checkpoint"};
    }
    // session_forward.cpp
    void* alloc(size_t bytes, bool& ok);
    static int64_t full_keys_of(int64_t last);
    int64_t stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions);
    /// `tree`: the rows' key tables staged in tree_h_ (a tree window's rows; positions then each row's own)
    bool forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err, const int32_t* positions = nullptr,
                 bool tree = false);
    bool check(std::string& err);
    KvSegs kv_segs(int l) const;
    void attn_rows(const Attn& a, int64_t qd, int rows, cudaStream_t st);
    void product(const Shared& x, const Mat& m, float* y, int64_t ld_y, int rows, const void* act, cudaStream_t st);
    void body(int rows, int head, int64_t full_keys, float* logits, bool tree = false);
    // layers l0 .. l1 - 1 on the rows in x (x.act holds layer l0's attention input; after the last layer x.xn holds the
    // final norm's output, else x.act the next layer's attention input), on stream st
    void layers(Shared& x, int l0, int l1, int rows, int64_t full_keys, cudaStream_t st, bool tree = false);
    // session_decode.cpp: a solo window over the drafter's tree (the request's leading tree nodes); false when the window
    // is not one (the caller runs it as a path)
    bool tree_window(const model::DecodeRequest& r, model::Result& res);
    core::HeadRows head_rows() const { return {logits_, stream_, d_hist_, history_len_}; }
    // A window may return with its drafter commit still running when the model has one session: no other session's call
    // can touch the shared scratch, and the next call on this stream (the drafter's block) queues behind it. With more
    // sessions every call syncs its stream before it returns (Shared). The picks are read after their own sync.
    bool alone() const { return m_.sessions() == 1; }
    // `offsets`: each row's draw offset on the card (a tree window's depths), null: its row index
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st,
                        const int32_t* offsets = nullptr);
    // drafter.cpp: n rows at pos (their tap sum `dacc`) into the drafter's rings; the rings' content set to start at pos
    void draft_commit(const float* dacc, int n, int64_t pos, cudaStream_t s);
    void draft_reset(int64_t pos);
    // [split] split_forward.cpp: the session's part of the split, a window's graphs over the cards (`key`: the window's
    // shape, or the batch's composition from view_), a prompt chunk's or a picture's rows over the cards' prompt paths
    bool split_init(std::string& err);
    bool split_window(int rows, int head, int64_t full_keys, float* logits, uint64_t shape, std::string& err);
    void split_card_body(int card, int rows, int64_t full_keys);
    void split_main_body(int rows, int head, int64_t full_keys, float* logits);
    void split_prompt(const int32_t* tokens, const float* rows, int n, int64_t pos0);
    bool split_sync() const;
    // batch_draft.cpp: draft_begin of ss[0..count) (sessions of this model), as passes of as many blocks as the main
    // scratch's rows hold
    model::Result draft_blocks(Session* const* ss, const int32_t* anchors, const int64_t* pos, const int* n, int count);
    // batch_draft.cpp: a batch window's rows (their tap sums in the main scratch) into each segment's session's rings
    void batch_commit(const model::BatchView& v);

    MuseGlimmerModel& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    std::vector<void*> bufs_;
    std::vector<void*> pinned_;
    std::vector<SegKv> caches_;              // [layer]
    std::vector<core::PooledKv> pooled_;     // per card: its global layers' cells and rings; the main card's the logits too
    std::shared_ptr<Shared> sh_;
    Shared* x_ = nullptr;                    // the scratch this session's forward runs on: sh_'s, or its side one
    std::map<uint64_t, core::CapturedGraph> graphs_;   // by window shape: global layers' bound, head rows, rows
    std::set<uint64_t> direct_;                        // the shapes whose first window has run
    std::map<uint64_t, std::vector<core::CapturedGraph>> split_graphs_;   // [split] by window shape, one a card
    const int32_t* staged_h_ = nullptr;                // the last stage's tokens and positions (pinned)
    const model::BatchView* view_ = nullptr;
    float* logits_ = nullptr;
    float* lp_ = nullptr;
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    int32_t* tree_h_ = nullptr;   // pinned staging of a tree window's key tables and depths (Shared::tree's layout)
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    std::vector<int32_t> hist_;
    bool stale_ = false;
    bool abl_on_ = false;                    // the ablation's projection runs (set_control_vector)
    float* probe_ = nullptr;                 // [probes][E]: while set, layers() copies the residual each probe reads there
    float* probe_d_ = nullptr;               // its buffer, made by the first score
    core::HeadDraws draws_;                  // the request's bias and the requests on the last window's head rows
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    bk::SamplerParams sampling_;
    int head_rows_ = 0;
    std::unique_ptr<DraftState> ds_;         // with a drafter: the rings and the last block's drafts
};

}  // namespace xolotl::models::museglimmer
