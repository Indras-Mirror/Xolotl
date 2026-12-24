#include "xolotl/models/qwen4exp/kernels/ngram.hpp"
// src/models/qwen4exp/serve/solo.cpp - a start without slots (a KV format whose attention cannot run batch windows): the
// one conversation's windows run on the verifier's solo path, its kept rows commit at once, and the draft layer drafts from
// the window's rows, all behind the same session hooks as a slot.
#include "xolotl/core/diag.hpp"
#include "xolotl/kernels/logprobs.hpp"
#include "xolotl/core/device_copy.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "session.hpp"

#include <utility>

namespace xolotl::models::qwen4exp::serve {

using xolotl::model::Result;
using xolotl::model::Status;

bool Engine::solo_enter(int b, int64_t pos) {
    (void) pos;
    if (solo_off_ || bslot_ss.empty() || !stages.empty() || ((slots_running_ > 1 || read_others_) && !turns)) return false;
    std::string e;
    if (solo_bound_ != nullptr && solo_b_ == b) return true;
    clear_solo_proposal();
    if (!commit_settle(e) || !ver.wait_commit(e)) return false;
    // the slot's own state under the solo windows: a view carrying it, slot 0's too (bound to the solo session itself, a slot-0
    // window differs from the same window in a batch)
    if (solo_bound_ != nullptr) solo_leave(e);
    make_view(rviews[(size_t) b], b);
    xolotl::core::SessionState* view = &rviews[(size_t) b];
    // each slot that runs alone keeps its own set of solo graphs, up to kSoloSets of them (a slot past that takes the least
    // recently used slot's set, pointed at it); a set takes device memory out of the expert cache.  With the elastic KV the
    // cache's tail gives it, as for a batch window's graphs.  A cache that cannot shrink was sized to leave the first set's
    // room (cache_size), so that set only has to leave the driver's floor free; a further set is captured only on a card
    // with room to spare beyond the reserve and beyond what the plan left for the first requests' own allocations
    if (!ver.has_solo_set(view)) {
        constexpr int kSoloSets = 4;
        constexpr int64_t kSoloSpareBytes = 208ll << 20;
        const int sets = ver.solo_set_count();
        bool fresh = sets < kSoloSets;
        if (fresh) {
            size_t fb = 0, tb = 0;
            xolotl::core::gpu_mem_info(&fb, &tb);
            const int64_t keep = sets == 0 ? (int64_t) vram_floor_mib() << 20
                                           : ((int64_t) o.vram_reserve_mib << 20) + o.first_request_bytes + kSoloSpareBytes;
            fresh = (kv_floor > 0 || (int64_t) fb >= keep + (int64_t) kSoloGraphBytes) && graph_room(kSoloGraphBytes, e);
            if (!fresh && sets == 0 && e.empty() && !solo_short_noted_) {   // (graph_room names its own refusal)
                solo_short_noted_ = true;
                e = "no room for their graphs (" + std::to_string(fb >> 20) + " MiB of VRAM free, they take " +
                    std::to_string(kSoloGraphBytes >> 20) + " MiB above the " + std::to_string(vram_floor_mib()) + " MiB floor)";
            }
        }
        if ((!fresh && sets == 0) || !ver.warm_session(view, e, fresh)) {
            if (!e.empty()) xolotl::log::warn("xolotl serve", "slot %d's solo windows: %s", b, e.c_str());
            return false;
        }
    }
    if (!ver.bind_session(view, e) || (mtp_on && batch_spec && !mtp.use_store(b, e))) return false;
    if (mtp_on) mtp.set_ple_session(view);
    solo_bound_ = view;
    solo_b_ = b;
    return true;
}

// The first slot's solo windows' graphs captured at the start, the first conversation's room for them made
// then, so no prompt's first window waits on them: the same graphs the first window would capture.
void Engine::warm_solo_graphs() {
    if (!solo_enter(0, 0)) return;
    std::string e;
    solo_leave(e);
}

// The block drafter's commit kernels' first launch is taken here, at the start and on an idle device.  The engine
// loads kernels lazily (CUDA_MODULE_LOADING=LAZY unless overridden, cli/startup.cpp) and the commit's kernels are
// the commit is this engine's first use of the window_gemm module on a turns/solo start — whose first prompt is read
// through the verify windows, skipping the prompt-path warm — that first launch runs inside the first window's
// begin (the taps hook) and loads the module, which synchronizes with the context behind the window just launched
// (the hazard startup.cpp works around with EAGER for the batch reader, and the reason the MTP drafter's graphs
// upload explicitly at capture, mtp/graphs.cpp) — while the window waits for this host to serve it.  The launch
// waits for the window, the window for the launch; the stall watchdog is the only way out.  One committed row
// (session 0, position 0, the taps zeroed at load) takes the module load before any window exists; the first
// window's commit of the same position overwrites the row before any draft reads it.  Lane 1's commit returns once
// its kernels ran, so the warm is over before serving starts.  A skip logs a warning and serving goes on as before.
void Engine::warm_dflash2_commit() {
    if (!df_on) return;
    std::string e;
    if (!df_rings(0, e) || !dflash2.commit(1, 0, 0, 1, 0, nullptr, e)) {
        df_early_off = true;   // the warm failed: leave the taps hook unset, so commits take the post-window
        xolotl::log::warn("xolotl serve", "the block drafter's commit warm skipped: %s", e.c_str());
    }
}

// the batch windows run again: the verifier on the stage's own session, the PLE window the solo commits advanced back in the slot
void Engine::solo_leave(std::string& e) {
    clear_solo_proposal();
    if (solo_bound_ == nullptr) {   // without slot sessions the windows ran on the main session: their commit lands now
        if (solo()) (void) ver.wait_commit(e);
        return;
    }
    (void) ver.wait_commit(e);
    if (solo_bound_ != &ss) {
        xolotl::core::SessionState& t = slot_state(solo_b_);
        t.ple_prev[0] = solo_bound_->ple_prev[0];
        t.ple_prev[1] = solo_bound_->ple_prev[1];
        t.ple_token = solo_bound_->ple_token;
    }
    (void) ver.bind_session(&ss, e);
    if (mtp_on) mtp.set_ple_session(&ss);
    solo_bound_ = nullptr;
    solo_b_ = -1;
}

Result Engine::solo_window(const Session& slot, const xolotl::model::DecodeRequest& r) {
    const int b = slot.slot();
    constexpr int MR = xolotl::kernels::kVerifySegMaxT;
    const int owner = solo_b_ >= 0 ? solo_b_ : b;
    const int drawn_n = std::exchange(solo_drawn_n_, 0);
    std::string e;
    if (r.n_tokens < 1 || r.n_tokens > MR) return {Status::Error, "a window of " + std::to_string(r.n_tokens) + " rows"};
    if (!df_rings(b, e)) return {kv_short ? Status::Refused : Status::Error, e};
    if (r.pos == 0 && (!commit_settle(e) || !ver.wait_commit(e) || !zero_slot(b, e))) return {Status::Error, e};
    if (r.pos == 0 && solo_bound_ != nullptr && solo_bound_ != &ss) make_view(*solo_bound_, b);   // (zeroed: the view's PLE window too)
    if (df_on && r.sampling == nullptr) dflash2.note_prompt(r.tokens, r.n_tokens);   // folded prompt read: rare words for the draft list
    const bool rounded = std::exchange(round_ran_, false);
    if (bslot_ss.empty()) {   // a start without slots has no batch round to run these: a window no round came before runs its own
        if (mtp_on && !mtp.use_main(e)) return {Status::Error, e};
        if (!rounded && !round_begin(1, e)) return {Status::Error, e};
    } else if (solo_bound_ != &ss && solo_bound_ != &rviews[(size_t) b]) {
        return {Status::Error, "qwen4exp: a solo window of a slot that is not bound"};
    }
    if (!finish_loan_return(!ver.loan_cpu_misses(), e)) return {Status::Error, e};
    xolotl::kernels::SamplerParams sp = slot.sampling(r);
    solo_sp_ = sp;
    sp.n_drawn = 0;
    sp.drafts = nullptr;
    sp.q_ids = nullptr;
    sp.q_p = nullptr;
    sp.q_n = 0;
    const float draw_scale = (float) xolotl::core::exp_flag("df2_draw_temp", 0.4);
    if (df_on && draw_scale > 0.0f && sp.draw_drafts && !sp.greedy && sp.temperature > 0.0f && r.drawn_drafts &&
        r.n_tokens > 1 && solo_drawn_slot_ == owner && solo_drawn_pos_ == r.pos && solo_drawn_anchor_ == r.tokens[0] &&
        r.n_tokens - 1 <= drawn_n) {
        bool match = true;
        for (int j = 0; j < r.n_tokens - 1; ++j)
            if (r.tokens[j + 1] != solo_draft_[j]) { match = false; break; }
        if (match) {
            sp.n_drawn = r.n_tokens - 1;
            sp.drafts = dflash2.solo_ids_dev();
            sp.q_ids = dflash2.solo_q_ids_dev();
            sp.q_p = dflash2.solo_q_p_dev();
            sp.q_n = dflash2.config().top_k;
        }
    }
    ver.set_sampling(sp);
    // a list longer than the top_k kernels keep is sampled through sorted rows: their buffers before the window
    if (!sp.greedy && xolotl::kernels::sampler_list_len(sp.top_k, (int) n_vocab) > xolotl::kernels::kSamplerNarrowMax &&
        !ver.reserve_wide_sampler(e))
        return {Status::Error, e};
    // the penalty histories: one row of hist_n per window row, -1 in front
    const int hn = r.history != nullptr ? r.history_len : 0;
    if (hn > 0) {
        const int rows = r.n_tokens;
        for (int j = 0; j < rows; ++j) {
            int32_t* row = hist_stage.data() + (size_t) j * (size_t) hn;
            std::copy(r.history + (size_t) j * hn, r.history + (size_t) (j + 1) * hn, row);
        }
        const xolotl::core::OnDevice on_h(hist_dev);
        if (xolotl::core::device_copy(d_hist, hist_stage.data(), (size_t) rows * (size_t) hn * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
            return {Status::Error, "the penalty histories could not be staged"};
    }
    ver.set_history(hn > 0 ? d_hist : nullptr, hn);
    {   // the slot's rows of the image position table, as its batch windows read them; a solo request drafts on the
        // main sequence, which takes the same rows
        const int32_t ro = vis_rope_offset(b);
        ver.set_solo_rope_offset(ro);
        if (mtp_on) mtp.set_rope_offset(mtp.main_store(), ro);
    }
    drive.d.layers = 0;
    drive.d.experts = 0;
    drive.d.failed = false;
    // the block drafter's commit of the window's rows starts from the graph's taps event, beside the window's head
    solo_early_ = false;
    solo_early_err_.clear();
    if (((df_on && !df_early_off) || dm_on) && ver.df_taps_event() != nullptr) {
        const int sess = solo_b_ >= 0 ? solo_b_ : 0, n = r.n_tokens;
        const int64_t pos = r.pos;
        ver.set_taps_hook([this, sess, n, pos] {
            solo_early_ = df_on ? dflash2.commit_after(ver.df_taps_event(), sess, n, pos, ver.stream(), solo_early_err_)
                                : dmtp.commit_after(ver.df_taps_event(), sess, n, pos, ver.stream(), solo_early_err_);
            if (!solo_early_ && solo_early_err_.empty())
                solo_early_err_ = df_on ? "dflash2: the early commit failed" : "dmtp: the early commit failed";
        });
    }
    const bool ran = ver.run(r.n_tokens, r.tokens, r.pos, win_pool_fn, win_pool_user, solo_out, e);
    ver.set_taps_hook(nullptr);
    if (!ran || drive.d.failed) {
        if (drive.d.failed && drive.d.fail) e = drive.d.fail;
        return {Status::Error, e};
    }
    if (loan_return_.state.active()) ++loan_return_.windows;
    if (!solo_early_err_.empty()) return {Status::Error, solo_early_err_};
    solo_T_ = r.n_tokens;
    solo_pos_ = r.pos;
    solo_own_ = r.drawn_drafts;
    if (r.row_tokens != nullptr) std::copy(solo_out, solo_out + r.n_tokens, r.row_tokens);
    if (r.next_token != nullptr) *r.next_token = solo_out[r.n_tokens - 1];
    if (r.logits != nullptr && !ver.copy_logits(r.n_tokens - 1, r.logits)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

// the rows the request keeps: the draft length rule learns from them, then they commit: the commit graph goes out once the
// drafts' kernels are launched (solo_draft), or before whatever needs it first, so the draft runs ahead of it
Result Engine::solo_kept(int keep) {
    std::string e;
    solo_kept_ = keep;
    if (solo_T_ > 1 && solo_own_) solo_cum_.observe(solo_conf_, solo_T_ - 1, keep - 1);
    if (solo_rule_on_) solo_rule_.observe(solo_own_ ? solo_T_ - 1 : 0, solo_own_ ? keep - 1 : 0);
    if (solo_rule_on_ && solo_rule_.use_top1 && solo_T_ == 1) {   // a window without drafts: the target's confidence
        float lp[xolotl::kernels::kLogprobStride];
        if (ver.row_logprobs(0, 1, solo_out, 1, lp, true)) solo_rule_.top1 = expf(lp[3]);
    }
    // the block drafter's context takes every window's kept rows, drafted after or not
    if (df_on && !solo_early_ && !dflash2.commit(0, solo_b_ >= 0 ? solo_b_ : 0, 0, keep, solo_pos_, ver.stream(), e,
                                                 multi_gpu ? df_tap_dev[0] : nullptr))
        return {Status::Error, e};
    if (dm_on && !solo_early_ && !dmtp.commit(0, solo_b_ >= 0 ? solo_b_ : 0, 0, keep, solo_pos_, ver.stream(), e)) return {Status::Error, e};
    if (!ver.commit_defer(keep, e)) return {Status::Error, e};
    return {};
}

// the draft layer takes the window's rows and drafts on from the last row kept
Result Engine::solo_draft(int32_t anchor, int64_t pos, int n) {
    (void) n;
    std::string e;
    solo_n_ = 0;
    if (dm_on) return solo_draft_dmtp(anchor, pos);
    if (df_on) return solo_draft_block(anchor, pos);
    if (!mtp_on) return {Status::NotImplemented, "this model has no drafter"};
    const int a = solo_kept_ - 1;
    if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    solo_out[a] = anchor;
    mtp.set_cum_th(solo_cum_.th());
    mtp.set_host_th(solo_cum_.th());
    if (solo_rule_on_) {
        // a round runs from one draft's start to the next's: its chain and the window it drew, priced by that
        // window's rows (timed from window start to window start, a window's drafts would price the one before it)
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - solo_w0_).count();
        if (solo_dpos_ >= 0 && solo_pos_ == solo_dpos_ && solo_T_ > 0 && ms < 50.0)
            solo_rule_.observe_ms(solo_skipped_ ? 0 : solo_T_, ms);
        solo_w0_ = now;
        solo_dpos_ = pos;
        solo_rule_.fill(solo_rule_now_);
        if (solo_skip_on_ && mtp.can_defer() && xolotl::core::DraftRuleAdapt::skip_drafts(solo_rule_now_, S_mtp)) {
            // no drafts: the kept rows wait in the main sequence's store for the next round that drafts (NInfer's
            // bypass), and the commit goes out now
            solo_skipped_ = true;
            if (!mtp.defer_rows(mtp.main_store(), ver.final_R_all(), solo_out, a + 1, solo_pos_, e) || !mtp.idle(e))
                return {Status::Error, e};
            std::string fe;
            const bool flushed = ver.commit_flush(fe);
            if (solo_hook_ != nullptr) (*solo_hook_)();
            if (!flushed) return {Status::Error, fe};
            return {};
        }
        solo_skipped_ = false;
        if (solo_skip_on_ && mtp.can_defer()) {   // the skipped rounds' rows, when they lead up to this window
            const int ms_id = mtp.main_store();
            if (mtp.kept_end(ms_id) != solo_pos_) mtp.drop_rows(ms_id);
            else if (!mtp.flush(ms_id, e)) return {Status::Error, e};
        }
        mtp.set_rule(&solo_rule_now_);
    }
    if (const int32_t* top = ver.top_ids()) mtp.note_candidates(top, (a + 1) * xolotl::core::Verifier::kTopIds);
    std::string ce;
    bool flushed = true;
    mtp.set_launch_hook([this, &ce, &flushed, hook = solo_hook_] {
        flushed = ver.commit_flush(ce);
        if (hook != nullptr) (*hook)();
        rank_ahead();   // the host waits on the drafts from here
    });
    const bool drafted = mtp.draft_from(ver.final_R_all(), solo_T_, solo_out, solo_pos_, a, solo_draft_, e, solo_conf_, &solo_chain_);
    mtp.set_launch_hook(nullptr);
    mtp.set_rule(nullptr);   // (a batch window's chains keep the threshold)
    if (!drafted) return {Status::Error, e};
    if (!flushed || !ver.commit_flush(ce)) return {Status::Error, ce};
    solo_n_ = solo_chain_;
    return {};
}

// the block drafter: the window's kept rows join its context, then one block from the anchor
Result Engine::solo_draft_block(int32_t anchor, int64_t pos) {
    std::string e, ce;
    clear_solo_proposal();
    if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    const int sess = solo_b_ >= 0 ? solo_b_ : 0;
    const cudaStream_t s = ver.stream();
    const float draw_scale = (float) xolotl::core::exp_flag("df2_draw_temp", 0.4);
    xolotl::kernels::CandidateDraw draw{};
    const xolotl::kernels::CandidateDraw* draw_ptr = nullptr;
    if (draw_scale > 0.0f && solo_sp_.draw_drafts && !solo_sp_.greedy && solo_sp_.temperature > 0.0f) {
        draw.temperature = solo_sp_.temperature * draw_scale;
        draw.seed = solo_sp_.seed;
        draw.pos0 = pos;
        draw_ptr = &draw;
    }
    if (!dflash2.draft(sess, anchor, pos, s, e, draw_ptr))
        return {Status::Error, e};
    using Host = xolotl::core::DecodeHostTiming;
    Host::mark(Host::kDraftLaunch);
    const bool flushed = ver.commit_flush(ce);
    if (solo_hook_ != nullptr) (*solo_hook_)();
    if (!flushed) return {Status::Error, ce};
    // The commit has advanced the bound slot's history. Only the anchor is certain
    // before the draft completes; verify checks the keys and appends the chosen tail.
    auto* state = solo_bound_ ? solo_bound_ : &ss;
    if (state->ple.ready() && state->ple.table && state->ple.table->mode() == xolotl::kernels::PleIo::Direct) {
        uint32_t rows[xolotl::kernels::PLE_N_HEADS];
        xolotl::kernels::ngram_rows(&anchor, state->ple_prev, 1, state->ple.consts, rows);
        state->ple.table->prefetch_batch(rows, 1);
    }
    if (!dflash2.take(s, solo_draft_, solo_conf_, xolotl::core::kMtpChainMax, solo_n_, e)) {
        clear_solo_proposal();
        return {Status::Error, e};
    }
    Host::mark(Host::kDraftWait);
    if (draw_ptr != nullptr) {
        solo_drawn_slot_ = sess;
        solo_drawn_pos_ = pos;
        solo_drawn_anchor_ = anchor;
        solo_drawn_n_ = solo_n_;
    }
    return {};
}

// the DMTP drafter: the MTP round goes out fire-and-forget (the host no longer waits for T1), then the block's
// draft graph on the verifier's stream behind the MTP's event; the round's proposals [T1, d1..d6] and their chances
// arrive with the one read at its end
Result Engine::solo_draft_dmtp(int32_t anchor, int64_t pos) {
    std::string e, ce;
    if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    const int sess = solo_b_ >= 0 ? solo_b_ : 0;
    const int a = solo_kept_ - 1;
    solo_out[a] = anchor;
    mtp.set_cum_th(0.0f);   // the first draft always runs; its chance joins the window's
    auto* state = solo_bound_ ? solo_bound_ : &ss;
    // A prompt read may have restored the main session. Use the verifier's slot history for the anchor.
    const bool issue = state->ple.ready() && state->ple.table && state->ple.table->mode() == xolotl::kernels::PleIo::Direct;
    if (issue) mtp.set_ple_session(state);
    mtp.set_async(true);
    if (const int32_t* top = ver.top_ids()) mtp.note_candidates(top, (a + 1) * xolotl::core::Verifier::kTopIds);
    bool flushed = true;
    mtp.set_launch_hook([this, &ce, &flushed, hook = solo_hook_] {
        flushed = ver.commit_flush(ce);
        if (hook != nullptr) (*hook)();
    });
    const bool drafted = mtp.draft_from(ver.final_R_all(), solo_T_, solo_out, solo_pos_, a, solo_draft_, e);
    mtp.set_launch_hook(nullptr);
    mtp.set_async(false);
    if (!drafted) return {Status::Error, e};
    if (!flushed || !ver.commit_flush(ce)) return {Status::Error, ce};
    const cudaStream_t s = ver.stream();
    cudaEvent_t done = mtp.done_event();
    if (done) cudaStreamWaitEvent(s, done, 0);   // the block reads the MTP's outputs
    if (!dmtp.draft(sess, anchor, pos, s, e)) return {Status::Error, e};
    // Queue the block first. While it runs, append T1 to the anchor prefix. Verify rechecks the row keys.
    if (issue && done && cudaEventSynchronize(done) == cudaSuccess) {
        int32_t ids[xolotl::core::kMtpChainMax]{};
        if (mtp.draft_more(0, ids, nullptr) > 0) {
            int32_t prev[2] = {state->ple_prev[1], anchor};
            uint32_t rows[xolotl::kernels::PLE_N_HEADS];
            xolotl::kernels::ngram_rows(ids, prev, 1, state->ple.consts, rows);
            state->ple.table->prefetch_rows(rows);
        }
    }
    solo_n_ = dmtp.take(s, solo_draft_, solo_conf_, 1 + dmtp.drafts());
    return {};
}

Result Engine::solo_draft_end(int32_t* ids, float* conf, int max_n, int& n) {
    n = std::min(solo_n_, max_n);
    std::copy(solo_draft_, solo_draft_ + n, ids);
    std::copy(solo_conf_, solo_conf_ + n, conf);
    return {};
}

}  // namespace xolotl::models::qwen4exp::serve
