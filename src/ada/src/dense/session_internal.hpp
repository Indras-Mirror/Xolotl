// src/dense/session_internal.hpp - a conversation of the dense stack as a model::ModelSession.
#pragma once

#include "xolotl/core/device_copy.hpp"
#include "internal.hpp"

#include "xolotl/core/conversation_cache.hpp"
#include "xolotl/core/diag.hpp"
#include "xolotl/core/expert_map.hpp"
#include "xolotl/core/head_draws.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/core/window_sync.hpp"
#include "xolotl/kernels/logprobs.hpp"
#include "xolotl/kernels/sampler.hpp"
#include "xolotl/log.hpp"
#include "xolotl/program/expert_spill.hpp"
#include "xolotl/vision/encoder_cuda.hpp"
#include "xolotl/vision/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace xolotl::dense {

// The session's own helpers: their namespace keeps these names apart from the same names in the dense stack's other files.
namespace session_detail {

using model::Result;
using model::Status;

inline Result fail(const std::string& m) { return {Status::Error, m}; }

inline bool sync_chain(const SessionState& st) {
    if (cudaStreamSynchronize(st.stream) != cudaSuccess) return false;
    for (const SessionState* p = st.peer.get(); p != nullptr; p = p->peer.get())
        if (cudaStreamSynchronize(p->stream) != cudaSuccess) return false;
    return true;
}

}  // namespace session_detail
using namespace session_detail;

// The session's own window graphs gone (session.cpp).
void drop_graphs(SessionState& st);

class Session final : public model::BatchSession {
public:
    explicit Session(Model& m, int64_t cells = 0) : m_(m), g_(m.g) { st_.cells = cells; }
    // session.cpp
    ~Session() override;
    bool init(std::string& err);

    int max_window() const override {
        return block_ || drafter_ ? std::clamp(m_.o.spec, 1, kWindow) : 1;
    }

    bool copy_drafts() const override { return max_window() > 1; }
    MtpHist* hist_out_ = nullptr;   // set by a batched settle: the drafter's history is collected here, not run
    int block_width(int n) const;
    // session_draft.cpp
    Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    Result draft_chain(int32_t anchor, int64_t pos, int n, cudaStream_t s);
    Result draft_batch_mtp(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count);
    Result draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                       int count) override;
    Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override;
    // session_decode.cpp
    Result decode_window(const model::DecodeRequest& r) override;

    int batch_rows() const override { return m_.rows; }
    Result decode_kept(model::ModelSession* const* sessions, const int* kept, int n) override;
    int round_rows(int slots) const override;

protected:
    // ---- several sessions' windows as one batch, on model/batch_driver.hpp: each session is settled (its commit on its side
    // stream, all of them side by side) and its draw prepared as decode_window does, the rows run together on the first
    // session's stream, each session draws from its own logits

    const char* batch_name() const override { return m_.o.arch.c_str(); }
    bool batch_ready() const override { return max_window() <= kernels::kDecMaxT; }
    int64_t batch_context() const override { return context(); }
    /// The positions this session may hold: the model's, or its own shorter context.
    int64_t context() const { return st_.cells > 0 ? st_.cells : m_.o.max_context; }
    model::BatchShared& batch_shared() override { return m_.batch; }
    cudaStream_t batch_stream() const override { return st_.stream; }
    // a layer split's forward runs its two cards' graphs itself (forward_batch)
    bool batch_captured() const override { return !m_.split; }
    bool batch_key_per_seg() const override { return false; }
    bool batch_key_sessions() const override { return false; }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    static BatchSeg seg_of(const model::BatchView& v, int i);
    void batch_pack(const model::BatchView& v, std::vector<BatchSeg>& segs, std::vector<int32_t>& pos3) const;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override;
    bool batch_forward(const model::BatchView& v, std::string& err) override;
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override;

public:
    int prefill_window_rows() const override { return m_.split || m_.prompt_split ? 0 : kChunk; }
    // session_prompt.cpp
    Result prefill_chunk(const model::PrefillRequest& r) override;

    bool reads_patches() const override { return m_.encoder != nullptr; }
    Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override;
    Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override;

    void images_done() override { m_.vision_detach(); }
    Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid image_grid,
                              const model::PrefillCallbacks&) override;
    Result prefill_placed(const int32_t* tokens, const float* rows, int n, int64_t pos, const int32_t* places, int64_t next) override;

    // The running state for the shared checkpoint transfer: the head {rope_delta, pos, tail_cell, valid} on the host,
    // then the regions the engine moves itself: the GDN state, the drafter's waiting row, and the block drafter's
    // context rings per layer (K, V) whole as they lie. A ring holds cell c at slot c % capacity, so a restore at the
    // same position finds every cell where it was; `valid` says how many cells below the position are this
    // conversation's.
    static constexpr size_t kHeadBytes = 4 * sizeof(int64_t);
    size_t block_ring_bytes() const { return (size_t) st_.dctx_cap * m_.w.dflash.n_kv * m_.w.dflash.head_dim * sizeof(uint16_t); }
    size_t running_bytes() const override;
    // session_state.cpp
    Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    Result running_restored(int64_t pos, const uint8_t* head) override;
    Result set_low_memory(bool, int64_t&) override;

    // a layer's cells: fp16 K and V (format 1), or int8 codes with fp16 scales per 64 values (format 2); the MTP
    // drafter's own layer is fp16 and comes last
    size_t row_bytes(bool int8) const { return (size_t) g_.n_kv * g_.head_dim * (int8 ? 1 : 2); }
    size_t q_row() const;
    // K8V5's V blocks are not the same size as its K blocks; every other format's V row matches its K row
    size_t v_row() const {
        return m_.o.kv_k8v5 ? kernels::kv8_value_bytes((size_t) g_.n_kv * g_.head_dim) : q_row();
    }
    size_t q_per_scale() const { return m_.o.kv_fp4 ? 8 : 32; }
    // the format a parked conversation's layer records: fp16 1, int8 2, NVFP4 3, K8V5 4
    int q_format() const { return m_.o.kv_k8v5 ? 4 : m_.o.kv_fp4 ? 3 : 2; }
    size_t kv_layers() const;
    const SessionState& kv_state(size_t& i) const;
    Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    size_t cells_bytes(int64_t positions) const override;
    Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    Result set_logit_bias(const float* bias) override;
    // session_decode.cpp
    Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    Result copy_logits(int row, float* out) override;
    bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;
    int64_t disk_min_tokens() const override { return 4096; }

private:
    // Every card after the one that holds layer 0: its model, its session, and the device that session lives on.
    // False when the chain is longer than 8 cards.
    template <class Fn>
    bool each_later_card(Fn fn) {
        Model* model = m_.split_model;
        SessionState* st = st_.peer.get();
        int dev = m_.split_dev;
        for (int n = 0; model != nullptr && st != nullptr; ++n) {
            if (n >= 7) return false;   // seven cards after the main one is an 8-card split
            fn(*model, *st, dev);
            dev = model->split_dev;
            model = model->split_model;
            st = st->peer.get();
        }
        return true;
    }
    bool join_commit();
    Result settle(int64_t pos, bool defer = false);
    Result commit_rows(int n, int T);
    core::HeadRows head_rows() const { return {st_.logits, st_.stream, d_hist_, history_len_, output_row_}; }
    bool lp_buffers(std::string& err);
    bool prepare_draw(const model::DecodeRequest& r, std::string& err);

    void draw(int T) { draw(T, st_.stream); }
    void draw(int T, cudaStream_t stream);

    struct DevFree {
        void operator()(void* p) const { cudaFree(p); }
    };

    static constexpr int kHistoryCap = 4096;
    static constexpr int kOneRowSlots = 16;
    static constexpr int kRoundRows = 64;   // the rows a round of few slots fills (one window gemm group)
    Model& m_;
    const Geometry& g_;
    SessionState st_;
    int32_t* h_picks_ = nullptr;
    bool drafter_ = false, block_ = false;
    int n_draft_ = 0;
    kernels::DraftTree h_dtree_{};
    bool has_tree_ = false;
    bool batch_use_tree_ = false;
    long long shape_windows_ = 0, shape_nodes_ = 0, shape_branches_ = 0;
    int output_row_[kWindow]{};
    cudaEvent_t done_ = nullptr;   // a batched drafter pass, for the other sessions' streams
    bool commit_pending_ = false;  // the GDN commit runs on st_.side, not yet joined to st_.stream
    bool wide_ = false;            // the last settled window kept most of a block (block - 2 rows or more)
    int64_t pend_pos_ = 0;
    int pend_T_ = 0;
    int committed_ = -1;           // the last window's rows decode_kept committed (-1: none yet, settle does it)
    kernels::SamplerParams sampling_{};
    core::HeadDraws draws_;        // the request's bias and the requests on the last window's head rows
    int history_len_ = 0;
    float* lp_buf_ = nullptr;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_cap_ = 0;
    std::vector<int> lp_scratch_;
    std::vector<std::unique_ptr<void, DevFree>> owned_;
};

}  // namespace xolotl::dense
