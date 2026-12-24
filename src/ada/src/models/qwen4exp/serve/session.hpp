// src/models/qwen4exp/serve/session.hpp - a Flash-Next slot as a session of the shared engine: its windows on the engine's
// verifier over the slot's own state, its cells and running state, its prompt reads and its drafts.
#pragma once

#include "engine.hpp"
#include "xolotl/core/head_draws.hpp"
#include <limits>

namespace xolotl::models::qwen4exp::serve {

class Session final : public xolotl::model::BatchSession {
public:
    static constexpr int kBetweenRows = 8192;   ///< a read's chunk while other slots decode (prefill_window_rows)
    static constexpr int kBetweenRowsPeer = 4096;   ///< with a peer card (= Engine::kBesideChunkFloor)
    static constexpr int kAloneRows = 65536;    ///< a read's part while none does (prefill_alone_rows)
    static constexpr int kAloneMinRows = 16384; ///< the fewest rows of such a part (prefill_alone_min_rows)
    Session(Engine& e, int b);
    ~Session() override;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    int slot() const { return b_; }

    xolotl::model::Result decode_window(const xolotl::model::DecodeRequest& r) override;
    xolotl::model::Result prefill_chunk(const xolotl::model::PrefillRequest& r) override;
    void end_prompt() override;
    void admissions_follow(bool more) override { e_.keep_own_ = more; }
    int prefill_window_rows() const override;
    // alone, a read goes in parts of whole chunks, so that it can give way to a shorter request (BYIELD) between two
    int prefill_alone_rows() const override;
    // a short part's chunks run the experts below the streamed chunk's size, on another path with other bits
    int prefill_alone_min_rows() const override { return kAloneMinRows; }
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }   // between rounds, never beside
    int64_t prefill_between_min_rows() const override {
        const int w = prefill_window_rows();
        return 2 * (int64_t) (w > 0 ? w : kBetweenRows);
    }
    bool prefill_mixed_images() const override { return !e_.mrope_host.empty(); }
    int prefill_mixed_chunk_rows() const override { return (int) std::max<int64_t>(e_.o.prefill_chunk, 0); }
    xolotl::model::Result prepare() override;
    void between_requests() override;
    int batch_rows() const override;
    int batch_capacity() const override;
    int round_rows(int slots) const override;
    int window_rows_class(int rows) const override;
    bool timed_windows() const override { return false; }
    bool measured_rounds() const override { return false; }   // one group a round (batch_groups): no split from measured times
    bool full_draft_windows(int) const override { return true; }
    std::pair<int, int> routed_experts() const override;
    xolotl::model::Result round_begin(int running) override;
    xolotl::model::Result decode_kept(xolotl::model::ModelSession* const* sessions, const int* kept, int n) override;
    int max_window() const override;
    int prompt_fold_window() const override;
    int64_t prompt_fold_turn_limit() const override { return e_.o.short_read; }
    int own_window(const float* chance, int n) const override;
    bool copy_drafts() const override { return max_window() > 1; }   // a window of one row has nothing to copy
    xolotl::model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    void set_draft_launch_hook(const std::function<void()>* hook) override { e_.solo_hook_ = hook; }
    xolotl::model::Result draft_batch(xolotl::model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos,
                                      const int* n, int count) override;
    xolotl::model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    xolotl::model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    xolotl::model::Result copy_logits(int row, float* out) override;
    xolotl::model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    xolotl::model::Result set_logit_bias(const float* bias) override;
    xolotl::core::DecodeHostTiming::AdaptStats decode_adapt_stats() const override;
    void set_control_vector(bool on) override {
        // a bank-only load (--ablate with no --control-vector*) never toggles per request: the refusal bank's
        // switch is a config change and a restart, and the request's cvec key is the vector's, not the bank's
        if (e_.o.cvec_files.empty()) return;
        xolotl::kernels::cvec_set_enabled(on);
    }
    bool window_parts(xolotl::core::WindowParts& p) const override { return e_.window_parts(p); }
    bool slot_logit_bias() const override { return true; }
    bool split_pipeline_overlap_check() const override;

    // the cells and the running state
    xolotl::model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    std::vector<CardKv> kv_by_card() const override;
    std::vector<CardKv> kv_unmapped_by_card() const override;
    uint64_t kv_room_wanted(int64_t positions) override;
    uint64_t prompt_room_wanted(int64_t tokens) override;
    void kv_room_take() override;
    int64_t kv_ceiling() override;
    std::string take_vram_line() override;

    void vram_commit_sweep() override;
    size_t running_bytes() const override;
    xolotl::model::Result running_state(int64_t pos, bool save, xolotl::core::RunningState& s) override;
    xolotl::model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    bool reuses_restored_cells() const override { return true; }
    size_t cells_capture_bytes(int64_t positions, const xolotl::core::ConversationKvReuse* reuse) const override;
    xolotl::model::Result save_cells(std::vector<xolotl::core::ConversationKv>& kv, int64_t positions) override;
    size_t park_cells_bytes(int64_t positions, size_t& full_segments) const override;
    std::vector<size_t> park_prefault_sizes(int64_t positions) const override;
    xolotl::model::Result save_park_cells(std::vector<xolotl::core::ConversationKv>& kv, int64_t positions,
                                         xolotl::core::ConversationSegmentPool* pool) override;
    xolotl::model::Result save_reusing_cells(std::vector<xolotl::core::ConversationKv>& kv, int64_t positions,
                                              xolotl::core::ConversationKvReuse& reuse, size_t* reused_bytes) override;
    xolotl::model::Result restore_cells(const std::vector<xolotl::core::ConversationKv>& kv, int64_t positions) override;
    bool copies_cells() const override;
    int64_t idle_copy_limit() const override;
    xolotl::model::Result copy_idle_end(xolotl::model::ModelSession& from, int64_t positions) override;
    bool can_copy_cells_from(const xolotl::model::ModelSession& from, int64_t positions) const override;
    xolotl::model::Result copy_cells_from(xolotl::model::ModelSession& from, int64_t positions) override;
    bool streams_cells() const override;
    xolotl::model::Result cells_source(std::vector<xolotl::core::ConversationKvSource>& kv, int64_t positions) override;
    xolotl::model::Result restore_cells_read(const std::vector<xolotl::core::ConversationKv>& shapes,
                                             xolotl::core::ConversationKvRead& kv, int64_t positions) override;
    uint64_t weights_identity() const override { return e_.dense_patch.identity(); }
    int64_t disk_row_cells() const override { return xolotl::kernels::qsa_real_shapes().idx_block; }
    xolotl::model::Result set_history(const int32_t* tokens, int64_t n) override;

    // pictures
    bool reads_patches() const override;
    void images_begin(const std::vector<ImageKvHold>& holds) override { e_.vis_kv_holds = holds; }
    xolotl::model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                       xolotl::model::ImageGrid& grid) override;
    xolotl::model::Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override;
    void images_done() override;
    xolotl::model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, xolotl::model::ImageGrid grid,
                                             const xolotl::model::PrefillCallbacks&) override;

    // the engine's facts
    xolotl::model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    xolotl::model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override;
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;

    /// A new request in the slot: its drafter's length rule and draft share start over.
    void reset();

protected:
    const char* batch_name() const override { return "qwen4exp"; }
    int64_t batch_context() const override;
    xolotl::model::BatchShared& batch_shared() override;
    cudaStream_t batch_stream() const override;
    bool batch_reserve(const xolotl::model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const xolotl::model::BatchView&, xolotl::model::GraphLru<xolotl::core::CapturedGraph>::Key&, std::string&) override {
        return true;
    }
    bool batch_forward(const xolotl::model::BatchView& v, std::string& err) override;
    bool batch_captured() const override { return false; }
    void batch_take(const xolotl::model::BatchView& v, int i) override;
    const int32_t* batch_draw(const xolotl::model::BatchView& v, int i, std::string& err) override;
    // the 2-card split-pipeline hooks: the batch check's staged passes, and serve's two-group pipeline (chain B on, pipe_batch_on)
    bool batch_stage0_capable() const override;
    cudaStream_t batch_stream_stage0() const override;
    cudaStream_t batch_stream_stage1() const override;
    bool batch_reserve_stage0(const xolotl::model::DecodeRequest& r, std::string& err) override;
    bool batch_reserve_stage1(const xolotl::model::DecodeRequest& r, std::string& err) override;
    bool batch_forward_stage0(const xolotl::model::BatchView& v, std::string& err) override;
    bool batch_forward_stage1(const xolotl::model::BatchView& v, std::string& err) override;

private:
    friend class Engine;
    Engine& e_;
    const int b_;
    xolotl::core::HeadDraws draws_;
    void* bias_buffer_ = nullptr;   // draws_ takes this slot's buffer on the head card at its first biased request
    xolotl::kernels::SamplerParams sampling(const xolotl::model::DecodeRequest& r) const {
        xolotl::kernels::SamplerParams sp;
        if (r.sampling != nullptr) sp = *r.sampling;
        else sp.greedy = true;
        sp.logit_bias = draws_.bias();
        return sp;
    }
    // its segment of the last window: first row, rows, position, whether the drafts were its drafter's, the rows kept
    int r0_ = 0, rows_ = 0, kept_ = 0;
    int64_t pos0_ = 0;
    bool own_ = false;
    bool reading_win_ = false;   ///< the last batch window was a forced prompt-fold read (not speculative drafts)
    int chain_ = 0;   ///< the window chain (Engine::chain) its last batch window ran on: every hook after the window reads this one
    // the drafter's side: the draft-length rule, the share of drafts accepted and the windows since it last drafted (who
    // takes a draft chain when not every slot can), the drafts it made and their probabilities
    xolotl::core::DraftCumAdapt cum_{e_.draft_table()};
    double acc_ = 0.6;
    int64_t since_draft_ = 0;
    int32_t dr_[xolotl::spec::DraftPolicy::kMaxT] = {};
    float dp_[xolotl::spec::DraftPolicy::kMaxT] = {};
    int n_dr_ = 0;
    int take_i_ = -1;   // the block drafter's drafts of this slot are still in the pass's pinned buffer (draft_end reads them)
    xolotl::kernels::SamplerParams last_sp_{};
    int64_t drawn_pos_ = -1;
    int32_t drawn_anchor_ = -1;
    uint64_t take_gen_ = 0;
    bool drawn_pending_ = false, drawn_valid_ = false;
    int drawn_n_ = 0;
    int drawn_bank_ = 0;
    void clear_drawn() {
        take_i_ = -1;
        take_gen_ = 0;
        drawn_pending_ = drawn_valid_ = false;
        drawn_pos_ = drawn_anchor_ = -1;
        drawn_n_ = 0;
        drawn_bank_ = 0;
    }
    bool solo_now() const { return e_.solo() || solo_win_; }
    /// Every expert of every layer has a slot on the main card, which plans each window's experts on the device: the
    /// batch rounds can draft their slots in one pass.
    bool experts_all_resident() const;
    bool solo_win_ = false;   ///< the last window ran on the verifier's solo path
    float batch_scale_ = 1.0f;   ///< the factor on the slot's draft threshold in its last batch round
    bool reading_ = false;   ///< a prompt read of this slot is open (its parts after the first, end_prompt)
};

}  // namespace xolotl::models::qwen4exp::serve
