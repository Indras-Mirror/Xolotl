// src/program/serve/request_base.hpp - one request's state and the phases every model shares.
#pragma once

#include "state.hpp"

namespace xolotl::program::serve {

class Request {
public:
    explicit Request(Runtime& runtime) : runtime_(runtime) {}
    virtual ~Request() = default;
    Flow execute();

protected:
    Runtime& runtime_;
    using BSlot = Runtime::BSlot;
    using SlotHeld = Runtime::SlotHeld;
    bool geni{};
    char* endp{};
    long long max_new{};
    float req_temperature{};
    float req_think_temperature{-1.0f};   // think_temp=F: the thinking block's temperature (<0 disables the phase)
    int32_t req_think_close{-1};          // think_close=N: the `</think>` token id (<0 disables the phase)
    int32_t req_think_close_seq[4]{-1, -1, -1, -1};   // think_close_seq=a,b,c: the tag spelled as ordinary tokens
    int32_t req_think_close_seq_n{0};
    float req_top_p{};
    int req_top_k{};
    unsigned long long req_seed{};
    bool req_seed_given{};
    float req_min_p{};
    float req_penalty_repeat{};
    float req_penalty_freq{};
    float req_penalty_present{};
    int req_penalty_last_n{};
    // the horde/koboldcpp truncation filters and the temperature stage's dynamic temperature + smoothing
    // (SamplerParams in xolotl/kernels/sampler.hpp has the semantics); request_parse refuses the filters
    // on the wide path (top_k 0 or over 64)
    float req_tfs{};
    float req_typical{};
    float req_top_a{};
    float req_xtc_prob{};
    float req_xtc_thresh{};
    float req_dyna_low{};
    float req_dyna_high{};
    float req_dyna_exp{};
    float req_smooth_factor{};
    float req_smooth_curve{};
    std::string req_bias_text{};   // logit_bias=id:value,...: added to the verifier's logits (see ver.set_logit_bias)
    bool req_bias_present{};
    int64_t req_gprompt{};
    int64_t req_reply{};   ///< reply=N: the first N ids are the prompt, the rest the reply being written (no turn begins there)
    /// The tokens of the reply that come before this run (past reply=N): a seeded draw counts on from them, so a reply
    /// that continues in a new run (a batch slot, the solo path again) draws what it would have drawn without the move.
    int64_t reply_drawn() const { return req_reply > 0 && req_reply < n ? n - req_reply : 0; }
    std::string req_grammar_text{};   // grammar=<compact ASCII JSON, spaces as \u0020>: the request's grammar (--grammar on)
    int req_cvec{};
    float req_relax{};
    float req_steer = -1.0f;
    int req_ppl{};
    int req_ppl_t{};
    int req_ppl_score{};   ///< ppl_score=0: force the same windows without scoring or writing rows (a timing mode)
    int req_ppl_force{};   ///< ppl_force=1: draft and size windows as decode does, judged against the chunk's tokens
    long long req_score{};
    int req_score_top{};
    int req_clip{};
    int req_logprobs{};   // logprobs=K: a P line ahead of every sent pick, with the K likeliest tokens (-1: off)
    std::vector<float> req_bias{};
    std::string emb_path{};
    std::vector<int64_t> ids{};
    std::string pe{};
    bool ids_ok{};
    bool from_text{};
    int64_t n{};
    std::unique_ptr<xolotl::program::grammar::Guard> gguard{};
    xolotl::program::ScriptGuard script_guard{};
    bool grammar_dead{};   // the grammar allowed no token: the reply ends as an error
    int64_t grammar_resamples{};
    xolotl::program::PplGate* ppl{};
    bool bad{};
    std::vector<int32_t> ids32{};
    Clock::time_point r0{};
    bool want_cvec{};
    int slot_b{};
    bool in_slot{};
    bool slot_swapped{};
    bool slot_bound{};
    bool solo_req{};
    bool batch_first{};   // the batch windows give this request its first token (it reads in its slot, or slot 0 defers its prompt's tail)
    using SoloBook = Runtime::SoloBook;
    SoloBook solo_book{};
    bool solo_moved{};
    bool own_partial{};
    bool own_partial_from0{};
    int64_t own_partial_chunk{};
    int64_t resume{};
    bool from_live{};
    int slot_source{};
    int64_t slot_tokens{};
    bool resumed_partial{};
    bool resumed_from0{};
    int64_t resumed_chunk{};
    const ConvCheckpoint* slot_ck{};
    const std::vector<ConvCheckpoint>* slot_chain{};   ///< the chain slot_ck (or the slot's root) comes from
    int own_slot{};
    xolotl::core::ConversationCache::Match parked{};
    std::optional<xolotl::core::SavedConversation> incoming{};
    bool incoming_lent{};   ///< `incoming` is another conversation that shares this prompt's start: it goes back to the cache
    /// The incoming image's K/V while a disk read has left it in its files (see disk_kv_in_files).
    std::unique_ptr<xolotl::core::ConversationKvRead> incoming_kv{};
    /// The incoming image goes, with what holds its K/V.
    void drop_incoming() {
        incoming.reset();
        incoming_kv.reset();
    }
    int64_t in_tokens{};
    bool in_live{};
    xolotl::core::ConversationStore::Match on_disk{};
    bool from_disk{};
    Clock::time_point restore_t0{};
    int64_t read_from{};

    // per-request sampling (greedy when temperature is absent)
    xolotl::kernels::SamplerParams req_sp{};
    bool cancelled{};
    std::vector<int32_t> window{};
    std::vector<int32_t> outv{};
    bool first_window{};
    int hist_n{};
    int64_t p{};
    int32_t x{};
    // what the session holds once this request is done: the prompt read so far, then every committed token
    std::vector<int32_t> consumed{};
    const char* finish{};
    std::string kv_stop{};   // the next window could not be backed: the request ends on this error
    int64_t produced_n{};
    int64_t draft_offered{};
    int64_t draft_accepted{};
    int64_t windows{};   ///< the decode windows this run took, for DONE (the server's tokens per window)
    /// --decode-timing: this pass's time to its first token, by phase; it goes to the batch slot that writes that token.
    std::optional<FirstTokenTiming> first_token_timing{};
    /// The time since the last mark goes to `phase`, until the first token is out.
    void mark_first_phase(FirstTokenTiming::Phase phase) {
        if (first_token_timing && !first_token_timing->emitted) first_token_timing->mark(phase, Clock::now());
    }
    double decode_ms{};
    Clock::time_point d0{};
    xolotl::core::window_clock::Waits waits0;   ///< the thread's waits at d0
    int64_t fresh{};
    int64_t read_n{};
    bool ram_out{};
    // "12288 of 98179" when cancelled mid-read, the rate from what was read
    char read_txt[64]{};
    /// DONE's tier fields.
    struct DoneCounts { int64_t hits = 0, lookups = 0, ram_blobs = 0, file_blobs = 0; double file_mb = 0; int64_t offloaded = 0; };
    int64_t yielded_at{};
    int yielded_slot{};
    int64_t turn_at{};
    /// The turn checkpoint at `turn_at` becomes the chain's anchor (ConversationCheckpoint::anchor): this request did
    /// not continue the conversation it found token for token (it resumed from a checkpoint, or read from the start).
    bool turn_anchor{};
    int64_t root_at{};
    int64_t media_at{};
    int64_t media_prefix_at{};
    /// Whether the read stops at `to` with a conversation checkpoint: the root, either edge of the last picture, the turn.
    bool part_checkpoint(int64_t to) const { return to == turn_at || to == root_at || to == media_at || to == media_prefix_at; }
    int64_t at{};
    int64_t fold_p0{};
    /// A batch admission's short prompt part that its slot reads in the batch windows (BSlot::pend): its first position,
    /// or -1 (read here)
    int64_t defer_read{-1};
    /// A text part this short before the prompt's last token is read as decode windows (both the solo request and a batch
    /// slot, so their replies are the same): many slots' prompts then share one pass over the weights.
    static constexpr int64_t kWindowReadMax = 128;
    double prompt_ms{};
    Clock::time_point read_t0{};   ///< the RESUME that starts the read: the net read's clock starts here
    /// The net prompt read: from that RESUME to the read's end, without the restore's time.
    double read_ms{};
    bool starts_with(const std::vector<int32_t>& pre, const std::vector<ImgKey>& pre_imgs);
    /// The prompt, with the ids a held conversation wrote standing for the tokens that spell the same bytes.
    void respell_prompt();
    Flow restore();
    Flow parse();
    Flow prepare_prompt();
    virtual Flow prepare_image() = 0;
    /// Once the prompt is known and fits the context: the room its slot's KV takes (Flow::next: the request does not run now).
    virtual Flow admit_room() { return Flow::proceed; }
    /// `ppl=K`: opens chunk K of the gate's base, with at most `most_rows` scored per window; `score=N`: the request's
    /// ids as the stream, its prompt cut to ids[0..N].
    Flow begin_quality_gate(const std::string& base, const std::string& out, int most_rows);
    Flow read_prompt();
    virtual Flow decode() = 0;
    bool leave_in_slot();
    Flow complete();
    template <class B> Flow decode_loop(B& b);
    virtual bool parse_begin() { return true; }
    virtual float default_relax() const { return 0.0f; }
    // ---- the end of a request
    virtual Flow complete_begin() { return Flow::proceed; }
    virtual DoneCounts done_counts() { return {}; }
    virtual bool tiers_settle() { return true; }
    virtual bool admit_draft() { return true; }
    virtual void slot_state_back(int) {}
    virtual bool slot_draft_keep(int) { return true; }
    virtual void slot_set_sampling(int) {}
    virtual void slot_init(BSlot&) {}
    virtual bool slot_leave() { return true; }
    virtual void report_request(const DoneCounts&) {}
    /// The decode's expert cache line; the server's Experts panel shows the same counts from DONE.
    void report_expert_counts(const DoneCounts& dc) const;
    // ---- reading the prompt, per part.  read_to: Flow::quit when a stop ended the read.
    virtual bool prompt_begin() { return true; }
    virtual Flow set_sampling() = 0;
    virtual void limit_parts() {}
    virtual void prompt_parts_begin() {}
    virtual Flow read_to(int64_t to) = 0;
    virtual Flow prompt_end() { return Flow::proceed; }
    /// A template whose turn token opens the user's turn: the turn's checkpoint sits before the prompt's last token.
    virtual bool turn_checkpoint_at_last_token() const { return false; }
    // ---- restoring a conversation: what it does to the model's sessions.  Per request.
    /// `cvec=0|1`: whether this request runs the control vector the engine loaded (on when the key is absent).
    virtual bool cvec_wanted() { return req_cvec != 0; }
    /// The prompt is read: whether it is read once more with the vector on (a model that switches it per prompt).
    virtual bool prompt_reads_again() { return false; }
    /// Switch the loaded vector to `want_cvec` before the prompt is read.
    virtual void set_cvec() {}
    virtual void select_view() {}
    virtual bool slot_draft_in(int) { return true; }
    virtual void drop_stale_reuse() {}
    virtual bool release_room() = 0;
    virtual bool checkpoint_mount(const ConvCheckpoint& c) = 0;
    virtual bool restore_begin() { return true; }
    virtual void slot_draft_out() {}
    virtual Flow slot_bind() { return Flow::proceed; }
    virtual void validate_incoming() {}
    virtual Flow make_room() { return Flow::proceed; }
    virtual Flow restore_image() { return Flow::proceed; }
    /// Whether a conversation on disk is read with its K/V left in its files, for restore_image to copy into the
    /// session from there (incoming_kv); asked with whether RAM admits its whole image.
    virtual bool disk_kv_in_files(bool) const { return false; }
    virtual void adopt_checkpoints() {}
    virtual void retain_image() {}
    virtual bool session_reset() { return true; }
    virtual void draft_begin() {}
    virtual void prompt_parts_reset() {}
};

}  // namespace xolotl::program::serve
