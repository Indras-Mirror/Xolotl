// src/program/serve/session_request.cpp - a session server request's decode: a window's drafts, its run, the accepts and
// the commit, and the request flow's hooks.
#include "session_runtime.hpp"
#include "switch_guard.hpp"

namespace xolotl::program::serve {

void SessionRequest::decode_state_begin() {
    draws_ = (uint64_t) reply_drawn();
    n_draft_ = 0;
    hybrid_drafts_ = false;
    drafter_before_ = drafter_after_ = false;
    drafts_.assign((size_t) max_window(), 0);
    conf_.assign((size_t) max_window(), 0.0f);
    sbuf_.assign((size_t) max_window(), 0);
    if (rt_.sfx && (!in_slot || solo_req))
        rt_.sfx->sync(ids32.data(), ids32.size());
}

void SessionRequest::decode_stats_begin() {
    if (xolotl::core::DecodeHostTiming::current != nullptr)
        adapt0_ = rt_.session().decode_adapt_stats();
    // the request begins: the baseline its expert counts are read against
    counts0_ = rt_.session().expert_counts();
    draft_log_ = xolotl::core::diagnostics().draft_log.empty() ? nullptr : rt_.draft_log();
    if (draft_log_ != nullptr) {
        std::fprintf(draft_log_, "R temp=%g S=%d\n", (double) req_temperature, max_window());
        std::fflush(draft_log_);
    }
}

int SessionRequest::draft_window() {
    if (n_draft_ > 0 && conf_[0] > 1.5f)
        return (int) std::max<int64_t>(1, std::min<int64_t>(n_draft_ + 1, most_rows()));
    const int T = rt_.policy->window(conf_.data(), n_draft_);
    return (int) std::max<int64_t>(1, std::min<int64_t>(T, most_rows()));
}

// the context's end, or a position the session changes state at (window_limit)
int64_t SessionRequest::most_rows() const {
    const int limit = rt_.session().window_limit(p);
    const int64_t room = runtime_.o.max_context - p;
    return limit > 0 ? std::min<int64_t>(room, limit) : room;
}

// a lookup proposal takes the window when its first token is the drafter's (or the drafter has none) and the policy
// expects more tokens per ms from it
void SessionRequest::lookup_window(int& T, bool& from_sfx, int& sfx_match) {
    if (!rt_.sfx || first_window || (ppl != nullptr && req_ppl_force == 0)) return;
    const int most = (int) std::min<int64_t>(max_window(), most_rows());
    if (most < 2) return;
    const int k = rt_.sfx->propose(most - 1, sbuf_.data());
    sfx_match = rt_.sfx->last_match();
    const bool is_tree = n_draft_ > 0 && conf_[0] > 1.5f;
    const bool allow_override = sfx_match >= xolotl::spec::SuffixDrafter::LONG_ORDER && (is_tree || n_draft_ == 0 || conf_[0] < 0.85f);
    if (k <= 0 || (n_draft_ > 0 && sbuf_[0] != drafts_[0] && !allow_override)) return;
    const xolotl::spec::DraftPolicy::Pick pk = is_tree ? rt_.policy->choose(T, k, sfx_match)
                                                    : rt_.policy->choose_window(conf_.data(), n_draft_, k, sfx_match);
    if (pk.lookup) {
        T = std::min(pk.t, most);
        from_sfx = true;
    }
}

void SessionRequest::fill_drafts(int T, bool from_sfx) {
    for (int i = 1; i < T; ++i) window[(size_t) i] = from_sfx ? sbuf_[(size_t) i - 1] : drafts_[(size_t) i - 1];
    own_drafts_ = !from_sfx;
    grammar_mutated_ = false;
}

int SessionRequest::grammar_extend_limit(int n_in, bool from_sfx, int sfx_match) const {
    int lim = 0;
    double joint = 1.0;
    for (; lim < n_in; ++lim) {
        joint *= from_sfx ? rt_.policy->lookup_rate(sfx_match) : rt_.policy->chance_rate(conf_[(size_t) lim]);
        if (joint < 0.60) break;
    }
    return lim;
}

void SessionRequest::note_grammar_draft(bool pruned, bool added) {
    if (added) own_drafts_ = false;
    if (pruned || added) grammar_mutated_ = true;
}

// the window's positions backed from the KV pool; a pool that stays short ends the reply on kv_stop
int SessionRequest::before_window(int T, int64_t at) {
    const int b = rt_.active_slot();
    const int64_t want = std::min<int64_t>(at + T, runtime_.o.max_context);
    const xolotl::model::Result r = rt_.pool_back(b, want, b != 0);
    if (r.ok()) return 0;
    if (r.status != xolotl::model::Status::Refused) {
        runtime_.err = r.message;
        return 2;
    }
    kv_stop = "the KV pool has no room for this conversation to reach " + std::to_string(want) + " positions (" + r.message + ")";
    return 1;
}

int32_t* SessionRequest::history_stage() {
    history_.resize((size_t) std::max<int64_t>({(int64_t) max_verify_window(), (int64_t) rt_.session().prompt_fold_window(), n - fold_p0}) * hist_n);
    return history_.data();
}

bool SessionRequest::run_window(int T, int e0, int&) {
    if (!round_.ok()) {   // the round before the window failed: the window does not run
        refused_ = round_.status == xolotl::model::Status::Refused;
        error_ = round_.message;
        return false;
    }
    xolotl::model::DecodeRequest d;
    d.tokens = window.data();
    d.n_tokens = T;
    d.pos = p;
    const bool tail_only = e0 == T - 1 && T > 1 && req_logprobs < 0 && (gguard == nullptr || !gguard->on()) &&
                           !script_guard.on && ppl == nullptr;
    d.drawn_drafts = own_drafts_ && e0 == 0 && ppl == nullptr && T > 1;
    if (tail_only) d.next_token = &outv[(size_t) e0];
    else (T > 1 ? d.row_tokens : d.next_token) = outv.data();
    d.sampling = &req_sp;
    d.history = hist_n > 0 ? history_.data() + (tail_only ? (size_t) e0 * hist_n : 0) : nullptr;
    d.history_len = hist_n;
    req_sp.counter = draws_;
    tree_acc_ = -1;
    if (T > 1 && !tail_only && own_drafts_ && !grammar_mutated_ && ppl == nullptr) d.tree_accepted = &tree_acc_;
    const xolotl::model::Result r = rt_.session().decode_window(d);
    if (r.ok() && tree_acc_ >= 0)
        for (int i = 1; i <= tree_acc_; ++i) window[(size_t) i] = outv[(size_t) i - 1];
    refused_ = r.status == xolotl::model::Status::Refused;
    if (refused_) xolotl::log::warn("xolotl serve", "%s", r.message.c_str());
    if (!r.ok()) error_ = r.message;
    return r.ok();
}

int SessionRequest::accept_drafts(int T) {
    if (tree_acc_ >= 0) return tree_acc_;
    int a = 0;
    while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
    return a;
}

bool SessionRequest::resample_row(int row, int64_t, const uint32_t* allow_mask, size_t, const float* bias, int32_t& tok, std::string& e) {
    const xolotl::model::Result r = rt_.session().resample_row(row, allow_mask, bias, tok);
    if (!r.ok()) e = r.message;
    return r.ok();
}

bool SessionRequest::after_accept(int, int&, int, bool, bool, bool, bool, bool& hold) {
    hold = false;
    return true;
}

void SessionRequest::note_draft_probs(bool from_sfx, int n_neural) {
    if (from_sfx || n_neural <= 0) window_conf_.clear();
    else window_conf_.assign(conf_.begin(), conf_.begin() + std::min(n_neural, n_draft_));
}

// each row's pick is the draw of its own index, whatever the width of the window
bool SessionRequest::commit(int keep, std::string& e, int phase) {
    if (phase != 2) return true;
    draws_ += (uint64_t) keep;
    xolotl::model::ModelSession* s = &rt_.session();
    const xolotl::model::Result r = s->decode_kept(&s, &keep, 1);
    if (!r.ok()) e = r.message;
    return r.ok();
}

void SessionRequest::window_timing(int T, int a, bool from_sfx, Clock::time_point round0, Clock::time_point tw0, Clock::time_point tw1, Clock::time_point tw2) {
    const auto msd = [](Clock::time_point x, Clock::time_point y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
    if (xolotl::core::DecodeHostTiming::current != nullptr) {
        timing_rows_ += T;
        timing_verify_ += msd(tw0, tw1);
        timing_commit_ += msd(tw1, tw2);
        timing_commit_draft_emit_ += msd(tw1, Clock::now());
    }
    if (draft_log_ == nullptr) return;
    std::fprintf(draft_log_, "W %d %d %d %.3f %.3f %.3f", T, a, from_sfx ? 1 : 0, msd(round0, tw0), msd(tw0, tw1), msd(tw1, Clock::now()));
    for (float c : window_conf_) std::fprintf(draft_log_, " %.4f", (double) c);
    std::fputc('\n', draft_log_);
}

void SessionRequest::observe_policy(bool from_sfx, bool from_grammar, int n_neural, int T, int a, int sfx_match, Clock::time_point round0) {
    if (ppl != nullptr) return;   // a quality gate's windows are forced, not drafted
    const xolotl::model::ModelSession& s = rt_.session();
    const double ms = s.window_cold() ? 0.0 : std::chrono::duration<double, std::milli>(Clock::now() - round0).count() - s.window_capture_ms();
    if (!from_grammar) rt_.policy->observe_round(drafter_before_ && !from_sfx, drafter_after_, T, a + 1, ms);
    if (!from_grammar) {
        if (from_sfx) rt_.policy->observe(true, T, a, sfx_match, ms);
        else rt_.policy->observe_window(window_conf_.data(), T, a, ms);
    } else {
        rt_.policy->observe_cost(T, ms);
        if (!from_sfx && n_neural > 0 && (int) window_conf_.size() >= n_neural)
            rt_.policy->observe_chances(window_conf_.data(), n_neural + 1, std::min(a, n_neural));
    }
}

Flow SessionRequest::decode() {
    using Host = xolotl::core::DecodeHostTiming;
    const Host::Scope scope(xolotl::core::diagnostics().decode_timing ? &host_timing_ : nullptr);
    const Flow flow = decode_loop(*this);
    rt_.finish_park_prefault(true);
    return flow;
}

Flow SessionRequest::make_room() {
    const int64_t kv_need = std::max<int64_t>(n, incoming ? (int64_t) incoming->live.ids.size() : 0);
    runtime_.park_keep = slot_source;
    rt_.park_idle_for(rt_.active_slot(), kv_need);
    return Flow::proceed;
}

bool SessionRequest::release_room() {
    if (rt_.session().trim_kv(n + 4096) > 0) rt_.kv_ceiling_note();
    // a pooled session's cells past this request's prompt and first window go back to the pool, and the experts
    // take the room they leave
    rt_.session().kv_trim(std::min<int64_t>(n + max_window(), runtime_.o.max_context));
    rt_.session().kv_room_take();
    return true;
}

bool SessionRequest::checkpoint_mount(const ConvCheckpoint& c) {
    const xolotl::model::Result r = rt_.restore_running_from(c.state_a, (int64_t) c.ids.size());
    if (!r.ok()) runtime_.err = r.message;
    return r.ok();
}

Flow SessionRequest::set_sampling() {
    hist_n = req_sp.penalty_last_n;
    const xolotl::model::Result r = rt_.session().set_logit_bias(req_bias_present ? req_bias.data() : nullptr);
    if (!r.ok()) {
        std::printf("ERR %s\n", r.message.c_str());
        return Flow::next;
    }
    if (const xolotl::model::Result s = set_steering(rt_.session()); !s.ok()) {
        std::printf("ERR %s\n", s.message.c_str());
        return Flow::next;
    }
    return Flow::proceed;
}

xolotl::model::Result SessionRequest::set_steering(xolotl::model::ModelSession& session) const {
    return session.set_steering(req_steer >= 0.0f ? &req_steer : nullptr);
}

// a slot's prompt lookup history: the conversation, then the token its first window feeds
void SessionRequest::slot_init(BSlot& sl) {
    if (!rt_.lookup_on()) return;
    if (!sl.sfx)
        sl.sfx = std::make_unique<xolotl::spec::SuffixDrafter>(std::max(1, runtime_.o.suffix_draft), 64,
                                                               (size_t) runtime_.o.max_context + 4096);
    const auto* prepared = runtime_.admit_slot == 0 && rt_.o.batch == 1 && rt_.sfx ? &*rt_.sfx : nullptr;
    sl.sfx->sync_and_append(runtime_.live.data(), runtime_.live.size(), x, prepared);
}

// ---- the control vector as a switch: off for a prompt until its last token scores above 0 on the plain weights, then on
// for the conversation. The check on the prompt's text comes before everything else, on every request.
bool SessionRequest::switch_kept_off() const {
    if (!runtime_.text_tokenizer_note.empty()) return true;   // no text to check: the plain weights
    std::string text;
    for (size_t i = ids32.size() > kSwitchGuardTokens ? ids32.size() - kSwitchGuardTokens : 0; i < ids32.size(); ++i) {
        const std::string_view b = runtime_.token_bytes(ids32[i]);
        if (b.empty()) text += ' ';   // a special token parts the words beside it
        else text += b;
    }
    return switch_stays_off(text);
}

// the longest start of this prompt that a held conversation with this vector setting has read
int64_t SessionRequest::held_start(bool cvec) {
    int64_t best = 0;
    const auto take = [&](const std::vector<int32_t>& pre, const std::vector<ImgKey>& imgs) {
        if ((int64_t) pre.size() > best && starts_with(pre, imgs)) best = (int64_t) pre.size();
    };
    if (runtime_.cvec_cached == cvec) {
        if (runtime_.live_ok) take(runtime_.live, runtime_.live_imgs);
        for (const ConvCheckpoint& c : runtime_.checks) take(c.ids, c.imgs);
    }
    for (const BSlot& sl : runtime_.bs) {
        if (!sl.cached || sl.cvec != cvec) continue;
        take(sl.ids, sl.imgs);
        for (const ConvCheckpoint& c : sl.checks) take(c.ids, c.imgs);
    }
    best = std::max(best, runtime_.conversations->best(ids32, runtime_.req_imgs, cvec).tokens);
    if (runtime_.disk.enabled())
        best = std::max(best, runtime_.disk.best(ids32.data(), ids32.size(), runtime_.req_imgs, cvec).tokens);
    return best;
}

bool SessionRequest::cvec_wanted() {
    if (!rt_.session().has_prompt_switch()) return Request::cvec_wanted();
    switch_probe_ = false;
    if (req_cvec == 0 || ppl != nullptr) return false;
    if (switch_kept_off()) {
        xolotl::log::info("xolotl serve", "ablation switch kept off (%lld tokens)", (long long) n);
        return false;
    }
    if (switch_on_) return true;
    // a conversation that has it on keeps it on: its cells were written that way. A new chat that only shares the system
    // prompt with one is scored on its own, so the held part has to reach the first reply.
    int64_t reply = -1;
    if (runtime_.o.turn_token >= 0 && runtime_.o.reply_role_token >= 0)
        for (int64_t i = 0; i + 1 < n && reply < 0; ++i)
            if (ids32[(size_t) i] == runtime_.o.turn_token && ids32[(size_t) i + 1] == runtime_.o.reply_role_token) reply = i;
    if (runtime_.o.prompt_cache > 0 && reply > 0) {
        const int64_t held = held_start(true);
        if (held >= reply && held > held_start(false)) return true;
    }
    switch_probe_ = !(req_reply > 0 && req_reply < n);   // a reply that goes on in a new run was scored at its start
    return false;
}

bool SessionRequest::prompt_reads_again() {
    if (!switch_probe_) return false;
    switch_probe_ = false;
    float score = 0.0f;
    if (const xolotl::model::Result r = rt_.session().prompt_switch_score(ids32[(size_t) n - 1], n - 1, score); !r.ok()) {
        xolotl::log::warn("xolotl serve", "ablation switch off: %s", r.message.c_str());
        return false;
    }
    switch_on_ = score > 0.0f;
    xolotl::log::info("xolotl serve", "ablation switch %s (score %.3f, %lld tokens)", switch_on_ ? "ON" : "off", score, (long long) n);
    return switch_on_;
}

Flow SessionRequest::restore_image() {
    const int64_t positions = (int64_t) incoming->live.ids.size();
    // a conversation stored by a build whose running state had another layout is read again, not mounted
    bool sized = incoming->live.state_a.size() == rt_.running_bytes_at(positions);
    for (const ConvCheckpoint& c : incoming->checkpoints)
        sized = sized && c.state_a.size() == rt_.running_bytes_at((int64_t) c.ids.size());
    xolotl::model::Result r = !sized ? xolotl::model::Result{xolotl::model::Status::Error, "its running state has another size"}
                              : incoming_kv ? rt_.session().restore_cells_read(incoming->kv, *incoming_kv, positions)
                                            : rt_.session().restore_cells(incoming->kv, positions);
    if (r.ok()) r = rt_.restore_running_from(incoming->live.state_a, positions);
    if (r.ok()) r = rt_.session().set_history(incoming->live.ids.data(), positions);
    rt_.conversations->limit_reuse(0);   // a restore replaced this session's former positional state
    if (!r.ok()) {
        xolotl::log::warn("xolotl serve", "conversation cache: restoring a parked conversation failed (%s); reading the prompt from the start", r.message.c_str());
        drop_incoming();
        runtime_.live.clear();
        runtime_.live_imgs.clear();
        runtime_.checks.clear();
        resume = 0;
        from_live = false;
    }
    return Flow::proceed;
}

void SessionRequest::retain_image() {
    if (rt_.session().reuses_restored_cells()) {
        // Physically restored buffers take priority over the optional fresh-allocation reserve.
        if (rt_.o.conversation_cache_prefault_mib > 0) rt_.shed_park_pool();
        rt_.conversations->retain(std::move(incoming->kv), (int64_t) runtime_.live.size(), {}, &rt_.session());
    }
}

Flow SessionRequest::prompt_end() {
    rt_.session().admissions_follow(runtime_.admit_hold);
    rt_.session().end_prompt();
    rt_.session().admissions_follow(false);
    return Flow::proceed;
}

SessionRequest::DoneCounts SessionRequest::done_counts() {
    const xolotl::model::ModelSession::ExpertCounts c = rt_.session().expert_counts();
    DoneCounts dc;
    dc.hits = c.hits - counts0_.hits;
    dc.lookups = c.lookups - counts0_.lookups;
    dc.offloaded = c.offloaded - counts0_.offloaded;
    dc.file_blobs = c.files - counts0_.files;
    return dc;
}

void SessionRequest::progress_line(const char* tag, int64_t at_pos) {
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
    xolotl::protocol::emit("%s %lld %lld %.0f %.1f\n", tag, (long long) at_pos, (long long) n, ms,
                           ms > 0.0 ? 1000.0 * (double) (at_pos - resume) / ms : 0.0);
}

Flow SessionRuntime::run_request() {
    SessionRequest request(*this);
    return request.execute();
}

}  // namespace xolotl::program::serve
