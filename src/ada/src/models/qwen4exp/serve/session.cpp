// src/models/qwen4exp/serve/session.cpp - a slot as a session of the shared engine: its windows on the verifier, its kept
// rows committed at once, its drafts from the drafter's store of the slot, its cells, state and prompt reads.
#include "xolotl/core/diag.hpp"
#include "xolotl/log.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "session.hpp"
#include <utility>
#include <vector>

namespace xolotl::models::qwen4exp::serve {

using xolotl::model::Result;
using xolotl::model::Status;

namespace {
// stable insertion sort for the few slots a window holds
template <class Less>
void sort_small(int* v, int n, Less less) {
    for (int i = 1; i < n; ++i) {
        const int x = v[i];
        int j = i;
        for (; j > 0 && less(x, v[j - 1]); --j) v[j] = v[j - 1];
        v[j] = x;
    }
}
// A batch slot's MTP threshold (host and device) is its own times this while some expert has no slot on the main
// card: its windows then wait on host or peer expert work, so a row one slot adds delays every slot of the round. With
// every expert resident, and in a lone slot's rounds, the threshold stays its own.
constexpr float kPartialResidencyBatchScale = 1.4f;
}  // namespace

bool Session::experts_all_resident() const {
    const int64_t experts = e_.g.n_layers * e_.g.n_expert;
    return e_.stages.empty() && !e_.peer.valid() && e_.xpeers.empty() && e_.ver.zero_doorbell() && experts > 0 &&
           (int64_t) e_.host_res.size() == experts && experts_home(e_.host_res, 0, experts);
}

Session::Session(Engine& e, int b) : e_(e), b_(b) {
    draws_.init((int) e_.n_vocab, [this](size_t bytes) -> void* {
        return cudaMalloc(&bias_buffer_, bytes) == cudaSuccess ? bias_buffer_ : nullptr;
    });
}

Session::~Session() {
    if (bias_buffer_ != nullptr) {
        const xolotl::core::OnDevice head(e_.hist_dev);
        cudaFree(bias_buffer_);
    }
}

void Session::reset() {
    cum_ = xolotl::core::DraftCumAdapt(e_.draft_table());
    if (solo_now()) e_.solo_cum_ = xolotl::core::DraftCumAdapt(e_.draft_table());
    acc_ = 0.6;
    since_draft_ = 0;
    n_dr_ = 0;
    clear_drawn();
}

// a start without slots (a KV format whose windows cannot batch) runs the verifier's solo windows: no batch rows
// A window of more rows than the device-planned expert tail holds plans its experts on the host, which costs a round more
// than its drafts return: drafts fill a round up to the device-planned rows, past them a slot takes one row.
// With every expert resident (the zero-doorbell graph) no row is host-planned: drafts fill the whole window, and slots whose
// whole draft windows fill two windows or more run as that many full windows a round (a window reads every expert once,
// so a draft row it holds costs little; one window would cut each slot to a few rows).
int Session::round_rows(int slots) const {
    if (e_.ver.zero_doorbell()) {
        const int b = batch_rows(), want = slots * max_window();
        return b > 0 && want >= 2 * b ? want / b * b : b;
    }
    const int dm = e_.ver.dm_rows() > 0 ? e_.ver.dm_rows() : xolotl::kernels::kVerifyHostPlanRows;
    return std::min(batch_rows(), std::max(slots, dm));
}

// the batch windows' bucketed row counts captured at the start (Verifier::batch_graph_bucket): trim speculative
// drafts down to a warmed count so decode avoids padding, while un-trimmable windows (prompt folding, C > 32)
// pad up in Verifier::stage_batch with zero mid-run captures
int Session::window_rows_class(int rows) const {
    if (!e_.batch_graphs_warm || rows <= xolotl::core::Verifier::kBatchGraphDense) return rows;
    const int step = rows <= xolotl::core::Verifier::kBatchGraphMid ? xolotl::core::Verifier::kBatchGraphMidStep
                                                                    : xolotl::core::Verifier::kBatchGraphStep;
    return rows / step * step;
}

std::pair<int, int> Session::routed_experts() const {
    return e_.g.dense() ? std::pair<int, int>{0, 0} : std::pair<int, int>{(int) e_.g.n_expert, (int) e_.g.n_expert_used};
}

// a round packs a window whose experts the host plans to at most kVerifyHostMaxT rows
int Session::batch_rows() const {
    if (e_.solo() || e_.turns) return 0;
    return std::min(e_.ver.zero_doorbell() ? xolotl::kernels::kVerifyMaxT : xolotl::kernels::kVerifyHostMaxT, e_.ver.max_t());
}
// a window holds up to the verifier's rows in either mode: experts leaving VRAM between a window's packing and its run turn
// it into a host-planned one, whose tables hold as many rows (expert_dispatch.cpp's kMaxWindowRows)
int Session::batch_capacity() const {
    if (e_.solo() || e_.turns) return 0;
    return std::min(xolotl::kernels::kVerifyMaxT, e_.ver.max_t());
}
int Session::max_window() const { return e_.solo() ? (e_.mtp_on || e_.df_on ? e_.S : 1) : e_.batch_spec ? e_.S : 1; }
// fold short prompts (<= kWindowReadMax) into batched decode windows when dflash2 handles the drafter context in
// decode_kept (mtp/dmtp require slot_read's prefill/begin_request path; solo, turns and --short-read 0 stay on slot_read)
int Session::prompt_fold_window() const {
    return !e_.solo() && !e_.turns && e_.o.short_read > 0 && e_.df_on && !e_.mtp_on && e_.batch_spec ? e_.S : 1;
}
int64_t Session::batch_context() const { return e_.slot_cap[(size_t) b_]; }
xolotl::model::BatchShared& Session::batch_shared() { return e_.slot_shared; }
cudaStream_t Session::batch_stream() const { return e_.ver.stream(); }

// the last window's commit lands before this window's rows are staged
bool Session::batch_reserve(const xolotl::model::DecodeRequest& r, std::string& err) {
    if (r.pos == 0) clear_drawn();
    if (!e_.commit_settle(err)) return false;
    return r.pos > 0 || e_.zero_slot(b_, err);
}

bool Session::batch_forward(const xolotl::model::BatchView& v, std::string& err) {
    Session* ss[xolotl::kernels::kVerifyMaxT] = {};
    if (v.n > xolotl::kernels::kVerifyMaxT) { err = "a batch of more slots than the verifier's window"; return false; }
    for (int i = 0; i < v.n; ++i) {
        ss[i] = static_cast<Session*>(v.ss[i]);   // the driver checked they are this model's
        ss[i]->solo_win_ = false;                    // (a slot that ran alone before runs in this window's rows now)
    }
    return e_.slot_windows(ss, v.reqs, v.n, err);
}

void Session::batch_take(const xolotl::model::BatchView& v, int i) {
    const xolotl::model::DecodeRequest& r = v.reqs[i];
    if (r.logits != nullptr) e_.chain(chain_).v0->copy_logits(r0_ + rows_ - 1, r.logits);
}

// The 2-card split-pipeline hooks (batch_driver.hpp), with chain B on (pipe_batch_on) on two cards with the drafter on card 0.
// Every condition is here and none is in batch_ready() or in a reserve/forward hook: a refused stage 0 is an ERR for the
// round, and batch_ready() false would put the serial batch in turn mode. No term changes between two stage-0 calls that
// follow one check: pipe_ok_ is set in round_begin, the job count moves after the driver's own check, and a prompt read
// (the two last terms) starts from a command, which drains the pipeline first. On a split, a prompt read is one part on
// the serving thread.
bool Session::batch_stage0_capable() const {
    if (!e_.pipe_batch_on || e_.n_stages != 2 || (!e_.mtp_on && !e_.df_on) || e_.dm_on || e_.turns) return false;
    if (e_.o.diag_batch_check) return e_.ver.zero_doorbell() && e_.stage_ver(1).zero_doorbell();   // the batch check's staged passes
    // (the held flag first: while a prompt chunk reads beside the rounds, its thread writes reading_claims)
    return e_.pipe_batch_on && e_.pipe_ok_ && e_.pipe_since_upkeep_ < Engine::kPipeUpkeepJobs && !e_.o.reproducible &&
           !xolotl::model::batch_capture_held().load() && e_.reading_claims.empty();
}
// the batch check's overlapped pass needs the two chains in turn (one call's stage 0 beside the other chain's stage 1)
bool Session::split_pipeline_overlap_check() const {
    return e_.stage_alt_ && batch_stage0_capable();
}
cudaStream_t Session::batch_stream_stage0() const { return e_.chain(chain_).v0->stream(); }
cudaStream_t Session::batch_stream_stage1() const { return e_.n_stages == 2 ? e_.chain(chain_).v1->stream() : e_.ver.stream(); }
bool Session::batch_reserve_stage0(const xolotl::model::DecodeRequest& r, std::string& err) {
    chain_ = e_.stage_chain();   // the chain this call's stage 0 takes: the driver syncs this session's stream on it
    e_.chain(chain_).unkept = true;
    return batch_reserve(r, err);
}
bool Session::batch_reserve_stage1(const xolotl::model::DecodeRequest&, std::string&) { return true; }

// stage 0 is the card-0 half of a batch window (its segments' state, the rings, the card-0 layers); stage 1 is the rest
bool Session::batch_forward_stage0(const xolotl::model::BatchView& v, std::string& err) {
    Session* ss[xolotl::kernels::kVerifyMaxT] = {};
    if (v.n > xolotl::kernels::kVerifyMaxT) { err = "a batch of more slots than the verifier's window"; return false; }
    for (int i = 0; i < v.n; ++i) {
        ss[i] = static_cast<Session*>(v.ss[i]);
        ss[i]->solo_win_ = false;
    }
    // the staged calls alternate the two chains when the engine says so (Engine::stage_chain: call k runs chain k%2);
    // the serial path is chain 0
    const int c = e_.stage_chain();
    ++e_.stage_calls_;
    Engine::WinArgs& w = e_.split_w_[c];
    w.piped = true;
    if (!e_.o.diag_batch_check) {   // a serve job (after the driver's own capable check): the upkeep count and the log line's
        ++e_.pipe_since_upkeep_;
        ++e_.bt_pipe;
        ++e_.bt_chain[c];
    }
    const Clock::time_point t0 = Clock::now();
    const bool ok = e_.slot_windows_s0(ss, v.reqs, v.n, c, w, err);
    e_.bt_s0 += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (ok && e_.pipe_batch_on) e_.pipe_gate_.open();   // its stage 1 closes the gate (batch_forward_stage1)
    return ok;
}
bool Session::batch_forward_stage1(const xolotl::model::BatchView&, std::string& err) {
    e_.pipe_gate_.enter();
    struct Leave {   // closes the gate on every exit, a failed window too
        PipeGate& g;
        ~Leave() { g.close(); }
    } leave{e_.pipe_gate_};
    const xolotl::core::OnDevice on(e_.stages[0]->dev);   // this may be a worker thread: the tail's card is its current one
    const Clock::time_point t0 = Clock::now();
    const bool ok = e_.slot_windows_s1(e_.split_w_[chain_], err);
    e_.bt_s1 += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return ok;
}

// the window's picks are on the host already (the verifier draws every row with the slot's sampling)
const int32_t* Session::batch_draw(const xolotl::model::BatchView& v, int i, std::string&) {
    return e_.chain(chain_).out + r0_ + rows_ - v.head[i];
}

Result Session::decode_window(const xolotl::model::DecodeRequest& r) {
    Session* self = this;
    std::string err;
    // a lone running slot takes the verifier's solo windows (captured graphs, no segment tables): faster than a batch window of one
    solo_win_ = e_.solo() || e_.solo_enter(b_, r.pos);
    if (solo_win_ || r.pos == 0) clear_drawn();
    if (solo_win_) return e_.solo_window(*this, r);
    if (e_.turns) return {Status::Error, "qwen4exp: the slot's solo windows could not start (no room for their graphs?)"};
    if (r.pos == 0 && !e_.commit_settle(err)) return {Status::Error, err};
    if (r.pos == 0 && !e_.zero_slot(b_, err)) return {Status::Error, err};
    if (!e_.slot_windows(&self, &r, 1, err)) return {Status::Error, err};
    if (r.row_tokens != nullptr) std::copy(e_.chain(0).out, e_.chain(0).out + r.n_tokens, r.row_tokens);
    if (r.next_token != nullptr) *r.next_token = e_.chain(0).out[r.n_tokens - 1];
    if (r.logits != nullptr && !e_.ver.copy_logits(r.n_tokens - 1, r.logits)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

// The rows each segment of the last window keeps: the drafter's length rule and draft share learn from them, then the
// commit, beside the drafts when they follow (draft_batch waits for it), else at once.
Result Session::decode_kept(xolotl::model::ModelSession* const* sessions, const int* kept, int n) {
    if (static_cast<Session*>(sessions[0])->solo_now()) return e_.solo_kept(kept[0]);
    Engine& rt = e_;
    const int kc = static_cast<Session*>(sessions[0])->chain_;   // the window's chain: every session of a call ran on one
    Engine::Chain& ch = rt.chain(kc);
    ch.unkept = false;
    if (n != ch.segs) return {Status::Error, "qwen4exp: the kept rows do not match the last window's segments"};
    int nk[xolotl::kernels::kVerifyMaxT] = {};
    for (int i = 0; i < n; ++i) {
        Session& s = *static_cast<Session*>(sessions[i]);
        if (kept[i] < 1 || kept[i] > s.rows_) return {Status::Error, "qwen4exp: a kept row count out of range"};
        nk[i] = s.kept_ = kept[i];
        const int a = kept[i] - 1, Tw = s.rows_;
        if (Tw > 1 && s.own_) s.cum_.observe(s.dp_, Tw - 1, a);
        if (Tw > 1 && !s.reading_win_) s.acc_ = 0.8 * s.acc_ + 0.2 * ((double) a / (double) (Tw - 1));
        rt.bt_slotwin += 1;
        rt.bt_tokens += kept[i];
        if (!s.reading_win_) {
            rt.bt_dr_off += Tw - 1;
            rt.bt_dr_acc += a;
        }
        if (rt.logit_hash)
            for (int e = 0; e < kept[i]; ++e)
                xolotl::log::raw("LH %d %lld %016llx\n", s.b_, (long long) (s.pos0_ + e), (unsigned long long) rt.row_hash(kc, s.r0_ + e));
    }
    std::string err;
    if (rt.df_on) {   // the block drafter's context takes every window's kept rows, all slots in one pass
        int sb[xolotl::kernels::kVerifyMaxT], r0[xolotl::kernels::kVerifyMaxT], nn[xolotl::kernels::kVerifyMaxT];
        int64_t p0[xolotl::kernels::kVerifyMaxT];
        for (int i = 0; i < n; ++i) {
            const Session& s = *static_cast<Session*>(sessions[i]);
            sb[i] = s.b_; r0[i] = s.r0_; nn[i] = s.kept_; p0[i] = s.pos0_;
        }
        const xolotl::core::OnDevice on_df(0);
        if (!rt.dflash2.commit_window(sb, r0, nn, p0, n, ch.v0->stream(), err,
                                      rt.multi_gpu ? rt.df_tap_dev[rt.pipe_batch_on ? (kc & 1) : 0] : nullptr))
            return {Status::Error, err};
    }
    if (rt.dm_on) {   // the DMTP drafter's context: the same rows, all slots in one pass
        int sb[xolotl::kernels::kVerifyMaxT], r0[xolotl::kernels::kVerifyMaxT], nn[xolotl::kernels::kVerifyMaxT];
        int64_t p0[xolotl::kernels::kVerifyMaxT];
        for (int i = 0; i < n; ++i) {
            const Session& s = *static_cast<Session*>(sessions[i]);
            sb[i] = s.b_; r0[i] = s.r0_; nn[i] = s.kept_; p0[i] = s.pos0_;
        }
        if (!rt.dmtp.commit_window(sb, r0, nn, p0, n, ch.v0->stream(), err)) return {Status::Error, err};
    }
    const Clock::time_point c0 = Clock::now();
    if (rt.batch_spec) {
        if (!ch.v0->commit_slots_begin(nk, err)) return {Status::Error, err};
        ch.commit_open = true;
    } else if (!ch.v0->commit_slots(nk, err)) {
        return {Status::Error, err};
    }
    rt.bt_commit += std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
    return {};
}

Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (solo_now()) return e_.solo_draft(anchor, pos, n);
    xolotl::model::ModelSession* self = this;
    return draft_batch(&self, &anchor, &pos, &n, 1);
}

// The next windows' drafts of the slots that go on, one slot at a time on its own draft K/V, beside the last window's
// commit.  When not every slot can verify drafts (the window holds as many rows as slots), the slots likeliest to use
// them draft and the others only advance their draft K/V.
Result Session::draft_batch(xolotl::model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* want, int count) {
    constexpr int MR = xolotl::kernels::kVerifyMaxT;
    Engine& rt = e_;
    if (count < 1 || count > MR) return {Status::Error, "qwen4exp: drafts for more slots than a window holds"};
    Session* ss[MR] = {};
    for (int i = 0; i < count; ++i) {
        ss[i] = static_cast<Session*>(peers[i]);
        ss[i]->clear_drawn();
    }
    if (count == 1 && ss[0]->solo_now()) return rt.solo_draft(anchors[0], pos[0], 1);
    if (!rt.batch_spec) return {Status::NotImplemented, "qwen4exp: the slots draft nothing"};
    for (int i = 0; i < count; ++i) {
        if (pos[i] != ss[i]->pos0_ + ss[i]->kept_)
            return {Status::Error, "qwen4exp: drafts after a window the slot did not keep (slot " + std::to_string(ss[i]->b_) + ", asked " + std::to_string((long long) pos[i]) + ", window " + std::to_string((long long) ss[i]->pos0_) + "+" + std::to_string(ss[i]->kept_) + ", " + std::to_string(i) + " of " + std::to_string(count) + ")"};
    }
    const int dc = ss[0]->chain_;   // the drafting slots' window chain (one job's slots: one chain)
    Engine::Chain& ch = rt.chain(dc);
    const Clock::time_point d0 = Clock::now();
    std::string err;
    int ord[MR];
    for (int i = 0; i < count; ++i) ord[i] = i;
    sort_small(ord, count, [&](int x1, int x2) {
        return ss[x1]->acc_ + 0.05 * (double) ss[x1]->since_draft_ > ss[x2]->acc_ + 0.05 * (double) ss[x2]->since_draft_;
    });
    const int nfull = std::min(count, MR - count);
    if (rt.dm_on) {   // the MTP proposes T1 per slot, the DMTP block drafts T2..T7 behind it: proposals [T1, d1..d6]
        const cudaStream_t st = ch.v0->stream();
        const float* Rw = rt.mtp.keep_rows(ch.v0->final_R_all(), ch.rows, err);
        if (Rw == nullptr) return {Status::Error, err};
        const int64_t HCN = (int64_t) rt.g.hc * rt.g.n_embd;
        for (int ci = 0; ci < count; ++ci) {
            Session& s = *ss[ord[ci]];
            const float* rows = Rw + (size_t) s.r0_ * HCN;
            int32_t picks[MR] = {};
            for (int r = 0; r < s.rows_; ++r) picks[r] = ch.out[s.r0_ + r];
            if (anchors != nullptr && s.kept_ > 0 && s.kept_ <= MR) picks[s.kept_ - 1] = anchors[ord[ci]];
            rt.mtp.set_ple_session(rt.bslot_ss[0][(size_t) s.b_].get());
            s.n_dr_ = 0;
            if (ci < nfull) {
                rt.mtp.set_cum_th(0.0f);   // the first draft always runs; its chance joins the window's
                rt.mtp.set_async(true);   // fire-and-forget: the block's graph waits on the event, not the host
                if (!rt.mtp.draft_seq(s.b_, rows, s.rows_, picks, s.pos0_, s.kept_ - 1, s.dr_, err, nullptr, nullptr))
                    return {Status::Error, err};
                rt.mtp.set_async(false);
                s.since_draft_ = 0;
                if (cudaEvent_t ev = rt.mtp.done_event()) cudaStreamWaitEvent(st, ev, 0);   // the block reads the MTP's outputs
                if (!rt.dmtp.draft(s.b_, picks[s.kept_ - 1], pos[ord[ci]], st, err)) return {Status::Error, err};
                s.n_dr_ = rt.dmtp.take(st, s.dr_, s.dp_, MR);   // T1 first, then the block's drafts
            } else {
                ++s.since_draft_;
                if (!rt.mtp.defer_rows(s.b_, rows, picks, s.kept_, s.pos0_, err)) return {Status::Error, err};
            }
        }
        rt.mtp.set_ple_session(rt.rsp);
        if (!rt.mtp.idle(err)) return {Status::Error, err};   // (the kept rows are copied)
        rt.bt_draft += std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
        if (!rt.commit_settle(err)) return {Status::Error, err};
        return {};
    }
    if (rt.df_on) {   // the block drafter: each slot's kept rows join its context, then a block from its anchor
        // Order the selected drafting slots canonically by slot id so the batch draft CUDA graph key depends
        // only on the active slot set, not their fluctuating acceptance-rate sort order.
        sort_small(ord, nfull, [&](int x1, int x2) { return ss[x1]->b_ < ss[x2]->b_; });
        const cudaStream_t st = ch.v0->stream();
        // every drafting slot's block in one call of the drafter (its passes)
        int sb[MR];
        int32_t an[MR];
        int64_t ps[MR];
        int nd = 0;
        static const bool check = xolotl::core::exp_flag("dflash2_batch_check", 0) != 0;
        xolotl::kernels::CandidateDraw dr_cfg[MR];
        int checked_n = 0;
        for (int ci = 0; ci < count; ++ci) {
            Session& s = *ss[ord[ci]];
            s.n_dr_ = 0;
            if (ci < nfull) {
                sb[nd] = s.b_;
                an[nd] = anchors != nullptr ? anchors[ord[ci]] : ch.out[s.r0_ + s.kept_ - 1];
                ps[nd] = pos[ord[ci]];
                ++nd;
                s.since_draft_ = 0;
            } else {
                ++s.since_draft_;
            }
        }
        if (nd > 0) {
            const float draw_scale = (float) xolotl::core::exp_flag("df2_draw_temp", 0.4);
            bool any_draw = false;
            for (int ci = 0; ci < nd; ++ci) {
                Session& s = *ss[ord[ci]];
                if (draw_scale > 0.0f && s.last_sp_.draw_drafts && !s.last_sp_.greedy && s.last_sp_.temperature > 0.0f) {
                    dr_cfg[ci].temperature = s.last_sp_.temperature * draw_scale;
                    dr_cfg[ci].seed = s.last_sp_.seed;
                    dr_cfg[ci].pos0 = ps[ci];
                    s.drawn_pos_ = ps[ci];
                    s.drawn_anchor_ = an[ci];
                    s.drawn_bank_ = rt.pipe_batch_on ? (dc & 1) : 0;
                    any_draw = true;
                }
            }
            const xolotl::core::OnDevice on_df(0);
            if (!rt.dflash2.draft_batch(sb, an, ps, nd, st, err, any_draw ? dr_cfg : nullptr,
                                        rt.pipe_batch_on ? (dc & 1) : 0))
                return {Status::Error, err};
            const uint64_t gen = rt.dflash2.launch_gen();
            // the drafts stay in the pinned buffer for draft_end to read (the first read waits for the GPU), so the
            // host's per-slot work between the windows runs while the drafter does
            for (int ci = 0; ci < nd; ++ci) {
                Session& s = *ss[ord[ci]];
                if (check) {
                    if (!rt.dflash2.take_batch(gen, ci, st, s.dr_, s.dp_, MR, checked_n, err)) return {Status::Error, err};
                } else {
                    s.take_i_ = ci;
                    s.take_gen_ = gen;
                    s.drawn_pending_ = dr_cfg[ci].temperature > 0.0f;
                }
            }
            if (check && nd > 1) {
                static int64_t seen = 0, differ = 0, slots = 0, slots_differ = 0;
                for (int ci = 0; ci < nd; ++ci) {
                    Session& s = *ss[ord[ci]];
                    int32_t ids[MR];
                    float conf[MR];
                    const xolotl::kernels::CandidateDraw* solo_dr =
                        (any_draw && dr_cfg[ci].temperature > 0.0f) ? &dr_cfg[ci] : nullptr;
                    if (!rt.dflash2.draft(sb[ci], an[ci], ps[ci], st, err, solo_dr)) return {Status::Error, err};
                    int n = 0;
                    if (!rt.dflash2.take(st, ids, conf, MR, n, err)) return {Status::Error, err};
                    int d = 0;
                    for (int k = 0; k < std::min(n, checked_n); ++k) d += ids[k] != s.dr_[k];
                    seen += n;
                    differ += d;
                    ++slots;
                    slots_differ += d > 0;
                }
                if (slots % 256 < (int64_t) nd)
                    xolotl::log::info("xolotl batch", "dflash2 batch check: %lld of %lld drafts differ from the slot's own "
                                      "draft (%lld of %lld slots)", (long long) differ, (long long) seen,
                                      (long long) slots_differ, (long long) slots);
            }
        }
        rt.bt_draft += std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
        if ((check || nd == 0) && !rt.commit_settle(dc, err)) return {Status::Error, err};
        if (check) {
            for (int ci = 0; ci < nd; ++ci) {
                Session& s = *ss[ord[ci]];
                s.n_dr_ = checked_n;
                if (dr_cfg[ci].temperature > 0.0f) {
                    s.drawn_valid_ = true;
                    s.drawn_n_ = s.n_dr_;
                }
            }
        }
        return {};
    }
    // Only MTP uses the residency adjustment. Block drafters keep their own window rule.
    const bool resident = experts_all_resident();
    const float bscale = resident ? 1.0f : kPartialResidencyBatchScale;
    for (int i = 0; i < count; ++i) ss[i]->batch_scale_ = bscale;
    const float* Rw = rt.mtp.keep_rows(ch.v0->final_R_all(), ch.rows, err);
    if (Rw == nullptr) return {Status::Error, err};
    const int64_t HCN = (int64_t) rt.g.hc * rt.g.n_embd;
    struct HostTh {   // the host threshold a lone slot set, scaled for this round's slots and restored after
        xolotl::core::MtpDrafter& m;
        float th;
        ~HostTh() { m.set_host_th(th); }
    } host_back{rt.mtp, rt.mtp.host_th()};
    if (host_back.th >= 0.0f) rt.mtp.set_host_th(bscale * host_back.th);
    // the drafting slots' first drafts in one pass and their chains in passes over the slots still drafting, each in
    // its own store (MtpDrafter::draft_slots); slot by slot otherwise.
    // The current end-to-end gain is verified on a single card with every target expert resident. Keep the
    // slot-by-slot draft path when the verifier has host or peer expert work, including during a cache loan.
    bool one_pass = nfull >= 2 && resident;
    int pass_check = 0;
#ifdef XOLOTL_MTP_SLOT_CHECKS
    // Test engine only: --exp mtp_slot_pass: 0 slot by slot; 2 the
    // passes checked against slot by slot, 3 with rounds on tier 1, 4-6 with a planted fault the check must count (a
    // slot's K/V appends; a slot's context limit; a chain step's input), 7 with a planted failure after a chain depth
    static const int pass_mode = (int) xolotl::core::exp_flag("mtp_slot_pass", 1);
    one_pass = pass_mode >= 2 ? nfull >= 2 : pass_mode != 0 && one_pass;
    pass_check = pass_mode >= 2 ? pass_mode - 1 : 0;
#endif
    std::vector<xolotl::core::MtpDrafter::SlotDraft> sd;
    std::vector<int32_t> pk;
    if (one_pass) {
        sd.resize((size_t) nfull);
        pk.assign((size_t) nfull * MR, 0);
        for (int ci = 0; ci < nfull; ++ci) {
            Session& s = *ss[ord[ci]];
            int32_t* picks = pk.data() + (size_t) ci * MR;
            for (int r = 0; r < s.rows_; ++r) picks[r] = ch.out[s.r0_ + r];
            if (anchors != nullptr && s.kept_ > 0 && s.kept_ <= MR) picks[s.kept_ - 1] = anchors[ord[ci]];
            xolotl::core::MtpDrafter::SlotDraft& d = sd[(size_t) ci];
            d.id = s.b_; d.R_rows = Rw + (size_t) s.r0_ * HCN; d.T = s.rows_; d.tokens = picks; d.p = s.pos0_;
            d.a = s.kept_ - 1; d.cap = want != nullptr ? want[ord[ci]] : 0; d.cum_th = bscale * s.cum_.th();
            d.ple = rt.bslot_ss[0][(size_t) s.b_].get();
            d.drafts = s.dr_; d.probs = s.dp_; d.n_drafts = &s.n_dr_;
        }
        one_pass = rt.mtp.slots_ok(sd.data(), nfull);
    }
    if (one_pass) {
        if (!rt.mtp.draft_slots(sd.data(), nfull, err, pass_check)) return {Status::Error, err};
        rt.mtp.set_cum_th(sd.back().cum_th);   // the setters as the loop below leaves them
        rt.mtp.set_draft_cap(0);
        for (int ci = 0; ci < nfull; ++ci) ss[ord[ci]]->since_draft_ = 0;
    }
    for (int ci = one_pass ? nfull : 0; ci < count; ++ci) {
        Session& s = *ss[ord[ci]];
        const float* rows = Rw + (size_t) s.r0_ * HCN;
        int32_t picks[MR] = {};
        for (int r = 0; r < s.rows_; ++r) picks[r] = ch.out[s.r0_ + r];
        if (anchors != nullptr && s.kept_ > 0 && s.kept_ <= MR) picks[s.kept_ - 1] = anchors[ord[ci]];
        rt.mtp.set_ple_session(rt.bslot_ss[0][(size_t) s.b_].get());
        s.n_dr_ = 0;
        if (ci < nfull) {
            rt.mtp.set_cum_th(bscale * s.cum_.th());
            rt.mtp.set_draft_cap(want != nullptr ? want[ord[ci]] : 0);   // the drafts the next round can take
            int nd = 0;
            const bool ok = rt.mtp.draft_seq(s.b_, rows, s.rows_, picks, s.pos0_, s.kept_ - 1, s.dr_, err, s.dp_, &nd);
            rt.mtp.set_draft_cap(0);
            if (!ok) return {Status::Error, err};
            s.n_dr_ = nd;
            s.since_draft_ = 0;
        } else {
            ++s.since_draft_;
            if (!rt.mtp.defer_rows(s.b_, rows, picks, s.kept_, s.pos0_, err)) return {Status::Error, err};
        }
    }
    rt.mtp.set_ple_session(rt.rsp);
    if (!rt.mtp.idle(err)) return {Status::Error, err};   // (the kept rows are copied)
    rt.bt_draft += std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
    if (!rt.commit_settle(dc, err)) return {Status::Error, err};
    return {};
}

// every draft the chain made (a lookup proposal is matched against the first)
Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    if (solo_now()) return e_.solo_draft_end(ids, conf, max_n, n);
    if (take_i_ >= 0) {   // the block drafter's pass: the first read waits for the GPU, then the last window's commit lands
        const int idx = std::exchange(take_i_, -1);
        const uint64_t gen = std::exchange(take_gen_, 0);
        const bool pending = std::exchange(drawn_pending_, false);
        std::string err;
        const xolotl::core::OnDevice on_df(0);
        if (gen == e_.df_settle_failed_gen_ ||
            !e_.dflash2.take_batch(gen, idx, e_.chain(chain_).v0->stream(), dr_, dp_, xolotl::kernels::kVerifyMaxT, n_dr_, err) ||
            !e_.commit_settle(chain_, err)) {
            clear_drawn();
            n = n_dr_ = 0;
            if (err.empty()) err = "qwen4exp: the draft batch's commit failed";
            return {Status::Error, err};
        }
        if (pending) {
            drawn_valid_ = true;
            drawn_n_ = n_dr_;
        }
    }
    n = std::min(n_dr_, max_n);
    std::copy(dr_, dr_ + n, ids);
    std::copy(dp_, dp_ + n, conf);
    return {};
}

// the drafts the draft-length rule keeps, as the chain applied it, within the drafter's windows
int Session::own_window(const float* chance, int n) const {
    const int cap = (e_.df_on || e_.dm_on) ? e_.S : e_.S_mtp;
    if (solo_now() && e_.solo_rule_on_ && !e_.df_on && !e_.dm_on) return xolotl::core::DraftRuleAdapt::window(e_.solo_rule_now_, chance, n, cap);
    int T = 1;
    const xolotl::core::DraftCumAdapt& cum = solo_now() ? e_.solo_cum_ : cum_;
    // DMTP has already paid for both T1 and the parallel block. Keep more of that block when the extra verification
    // rows cost less than another round. The 0.7 on every block drafter is the factor a sweep of 0.5-1.4 on a RTX 5090
    // put at the best conversation and prose rates (+2% and +3.5%) with structured output level.
    constexpr float kBlockKeep = (XOLOTL_CUDA_CC >= 90) ? 0.7f : 1.0f;
    const float th = solo_now() ? cum.th() : batch_scale_ * cum.th();
    const float threshold = (e_.dm_on ? 0.65f : 1.0f) * ((e_.df_on || e_.dm_on) ? kBlockKeep : 1.0f) * th;
    while (T < cap && T - 1 < n && xolotl::core::draft_keep(cum.table, chance, T - 1, threshold)) ++T;
    return T;
}

Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (solo_now()) return e_.ver.row_logprobs(row0, n, picks, top, out) ? Result{} : Result{Status::Error, "logprobs: the head logits read failed"};
    if (row0 < 0 || row0 + n > rows_) return {Status::Error, "qwen4exp: logprobs of rows outside the slot's window"};
    if (!(*e_.chain(chain_).v0).row_logprobs(r0_ + row0, n, picks, top, out)) return {Status::Error, "logprobs: the head logits read failed"};
    return {};
}

Result Session::copy_logits(int row, float* out) {
    if (solo_now()) return e_.ver.copy_logits(row, out) ? Result{} : Result{Status::Error, "qwen4exp: the logits read failed"};
    if (row < 0 || row >= rows_ || !(*e_.chain(chain_).v0).copy_logits(r0_ + row, out)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    const size_t n_words = allow_mask != nullptr ? ((size_t) e_.n_vocab + 31u) / 32u : 0u;
    if (solo_now()) {
        std::string err;
        if (!e_.ver.resample_row(row, e_.solo_pos_, allow_mask, n_words, bias, token, err)) return {Status::Error, err};
        return {};
    }
    if (row < 0 || row >= rows_) return {Status::Error, "qwen4exp: a draw outside the slot's window"};
    std::string err;
    if (!(*e_.chain(chain_).v0).resample_row(r0_ + row, pos0_, allow_mask, n_words, bias, token, err)) return {Status::Error, err};
    e_.chain(chain_).out[r0_ + row] = token;
    return {};
}


Result Session::set_logit_bias(const float* bias) {
    if (bias == nullptr && !draws_.bias_on()) return {};
    const xolotl::core::OnDevice head(e_.hist_dev);
    const cudaStream_t stream = e_.stage_ver(e_.n_stages - 1).stream();
    std::string err;
    if (!draws_.set_bias(bias, stream, err)) return {Status::Error, err};
    // A pipelined slot can draw on either chain's head stream after admission.
    if (bias != nullptr && e_.pipe_batch_on && cudaStreamSynchronize(stream) != cudaSuccess)
        return {Status::Error, "qwen4exp: the logit bias upload failed"};
    return {};
}

// ---- the cells and the running state

Result Session::kv_back(int64_t positions) { return e_.slot_kv_back(b_, positions); }

void Session::kv_trim(int64_t positions) {
    if (positions == 0) {
        clear_drawn();
        if (e_.solo_b_ == b_ || (b_ == 0 && e_.solo_b_ < 0)) e_.clear_solo_proposal();
    }
    e_.slot_kv_trim(b_, positions);
}

std::string Session::kv_pool_line() const { return e_.kv_line(b_); }

std::vector<Session::CardKv> Session::kv_by_card() const { return e_.slot_kv_by_card(b_); }

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const { return e_.kv_unmapped_by_card(); }

uint64_t Session::kv_room_wanted(int64_t positions) { return e_.slot_room_wanted(b_, positions); }

uint64_t Session::prompt_room_wanted(int64_t tokens) { return e_.read_room_wanted(tokens); }

void Session::kv_room_take() { e_.room_take(); }

int64_t Session::kv_ceiling() { return e_.kv_ceiling(); }
std::string Session::take_vram_line() { return std::exchange(e_.vram_line_, std::string()); }

void Session::vram_commit_sweep() { e_.vram_commit_sweep(); }

size_t Session::running_bytes() const { return e_.running_bytes(b_); }

Result Session::running_state(int64_t pos, bool save, xolotl::core::RunningState& s) {
    if (!save) clear_drawn();
    std::string err;
    if (!e_.slot_running_state(b_, pos, save, s, err)) return {Status::Error, err};
    return {};
}

Result Session::running_restored(int64_t pos, const uint8_t* head) {
    clear_drawn();
    std::string err;
    if (!e_.slot_running_restored(b_, pos, head, err)) return {Status::Error, err};
    return {};
}

size_t Session::cells_bytes(int64_t positions) const { return e_.slot_cells_bytes(b_, positions); }

size_t Session::cells_capture_bytes(int64_t positions, const xolotl::core::ConversationKvReuse* reuse) const {
    size_t bytes = cells_bytes(positions);
    if (!reuse) return bytes;
    size_t i = 0;
    for (size_t k = 0; k <= e_.stages.size(); ++k) {
        const auto& u = e_.stage_state(k, b_);
        for (int64_t j = 0; j < u.qsa_alloc; ++j, ++i) {
            if (i >= reuse->kv.size()) return SIZE_MAX;
            const auto& st = u.qsa_states[u.qsa_ord0 + j];
            size_t peak = 0;
            std::string err;
            if (!xolotl::core::conversation_kv_capture_bytes(reuse->kv[i], st, e_.g, positions, true, peak, err, reuse->unchanged_tokens > 0))
                return SIZE_MAX;
            const size_t fresh = xolotl::core::conversation_kv_bytes(st, e_.g, positions, true);
            const size_t extra = peak > fresh ? peak - fresh : 0;
            if (extra > SIZE_MAX - bytes) return SIZE_MAX;
            bytes += extra;
        }
    }
    return bytes;
}

Result Session::save_cells(std::vector<xolotl::core::ConversationKv>& kv, int64_t positions) {
    return save_park_cells(kv, positions, nullptr);
}

size_t Session::park_cells_bytes(int64_t positions, size_t& full_segments) const {
    full_segments = 0;
    return e_.slot_cells_bytes(b_, positions, &full_segments);
}

std::vector<size_t> Session::park_prefault_sizes(int64_t positions) const {
    std::vector<size_t> sizes;
    (void) e_.slot_cells_bytes(b_, positions, nullptr, &sizes);
    return sizes;
}

Result Session::save_park_cells(std::vector<xolotl::core::ConversationKv>& kv, int64_t positions,
                                  xolotl::core::ConversationSegmentPool* pool) {
    std::string err;
    if (!e_.slot_save_cells(b_, kv, positions, err, pool)) return {Status::Error, err};
    return {};
}

Result Session::save_reusing_cells(std::vector<xolotl::core::ConversationKv>& kv, int64_t positions,
                                     xolotl::core::ConversationKvReuse& reuse, size_t* reused_bytes) {
    std::string err;
    if (!e_.slot_save_cells(b_, kv, positions, err, nullptr, &reuse, reused_bytes)) return {Status::Error, err};
    return {};
}

Result Session::restore_cells(const std::vector<xolotl::core::ConversationKv>& kv, int64_t positions) {
    clear_drawn();
    std::string err;
    if (!e_.slot_restore_cells(b_, kv, positions, err)) return {Status::Error, err};
    return {};
}

bool Session::copies_cells() const {
    return e_.o.batch > 1 && (!e_.draft_cells() || e_.batch_spec);
}

bool Session::can_copy_cells_from(const xolotl::model::ModelSession& from, int64_t positions) const {
    const auto* f = dynamic_cast<const Session*>(&from);
    return f != nullptr && &f->e_ == &e_ && f->b_ != b_ && copies_cells() &&
           (!e_.draft_cells() || e_.mtp.can_copy_store(f->b_, positions));
}

Result Session::copy_cells_from(xolotl::model::ModelSession& from, int64_t positions) {
    clear_drawn();
    const Session* f = dynamic_cast<const Session*>(&from);
    if (f == nullptr || &f->e_ != &e_) return {Status::Error, "cells copy only from another slot of this engine"};
    std::string err;
    if (!e_.slot_copy_cells(f->b_, b_, positions, err)) return {Status::Error, err};
    return {};
}

int64_t Session::idle_copy_limit() const {
    if (!copies_cells() || e_.multi_gpu || !e_.stages.empty() || e_.df_on || e_.dm_on || e_.peer.valid() ||
        !e_.xpeers.empty() || !e_.batch_spec || !e_.mtp_on || e_.o.kv != "int8") return 0;
    return e_.o.short_read;
}

Result Session::copy_idle_end(xolotl::model::ModelSession& from, int64_t positions) {
    if (idle_copy_limit() <= 0 || !can_copy_cells_from(from, positions))
        return {Status::Error, "cannot copy this idle slot"};
    if (auto r = copy_cells_from(from, positions); !r.ok()) return r;
    // Reuse the checkpoint layout on both sides. Only the small state header passes through host memory.
    xolotl::core::RunningState src, dst;
    if (auto r = from.running_state(positions, true, src); !r.ok()) return r;
    if (auto r = running_state(positions, false, dst); !r.ok()) return r;
    if (src.head.size() != dst.head.size() || src.regions.size() != dst.regions.size())
        return {Status::Error, "idle slot state layout mismatch"};
    for (size_t i = 0; i < src.regions.size(); ++i) {
        const auto& a = src.regions[i];
        const auto& b = dst.regions[i];
        if (a.bytes != b.bytes || (a.bytes && (!a.dev || !b.dev))) return {Status::Error, "idle slot region mismatch"};
    }
    for (size_t i = 0; i < src.regions.size(); ++i) {
        const auto& a = src.regions[i];
        if (a.bytes && cudaMemcpyAsync(dst.regions[i].dev, a.dev, a.bytes, cudaMemcpyDeviceToDevice, nullptr) != cudaSuccess) {
            (void) cudaStreamSynchronize(nullptr);
            return {Status::Error, "copying idle slot state failed"};
        }
    }
    const auto r = running_restored(positions, src.head.data());
    // A failed restore can fall back to reading the prompt while the copies are still queued.
    if (!r.ok()) (void) cudaStreamSynchronize(nullptr);
    return r;
}

// a layer split's later stages hold cells these do not reach
bool Session::streams_cells() const { return e_.n_stages <= 1; }

Result Session::cells_source(std::vector<xolotl::core::ConversationKvSource>& kv, int64_t positions) {
    std::string err;
    if (!streams_cells()) return {Status::NotImplemented, "a layer split's cells are copied"};
    if (!e_.slot_cells_source(b_, kv, positions, err)) return {Status::Error, err};
    return {};
}

Result Session::restore_cells_read(const std::vector<xolotl::core::ConversationKv>& shapes,
                                      xolotl::core::ConversationKvRead& kv, int64_t positions) {
    clear_drawn();
    std::string err;
    if (!streams_cells()) return {Status::NotImplemented, "a layer split's cells are copied"};
    if (!e_.slot_restore_cells_read(b_, shapes, kv, positions, err)) return {Status::Error, err};
    return {};
}

Result Session::set_history(const int32_t* tokens, int64_t n) {
    clear_drawn();
    e_.slot_set_history(b_, tokens, n);
    return {};
}

// ---- the prompt

// While other slots decode, a prompt reads in chunks on the serving thread and their windows run between the chunks (as
// deepseek41's past its grid), each chunk's loan going back before them (read_pause). The prompt path lends the expert
// cache's tail and the CPU pool the windows use, so a chunk never reads beside them on another thread. A read of two
// chunks or less stays one part (prefill_between_min_rows): its stall is about a split read's longest anyway (measured:
// 1.3 s against ~1.8 s for 16K). With a layer split or a K/V format whose windows run solo (turns), read_pause returns
// every stage's loan and commit_settle/solo_leave settle the windows between chunks.
// With one non-exclusive peer card whose start left the prompt split off, chunks of kBetweenRowsPeer read on CUDA0 (as
// every read there does) and the windows run between them. With the split on, a read stays one part across the cards:
// chunks on CUDA0 alone would read the queued prompts of a burst about three times slower than the split does.
int Session::prefill_window_rows() const {
    if (e_.o.batch <= 1) return 0;
    if (!e_.peer.valid()) return kBetweenRows;
    return e_.xpeers.empty() && !e_.o.peer_exclusive && !e_.split_ready ? kBetweenRowsPeer : 0;
}

int Session::prefill_alone_rows() const {
    if (prefill_window_rows() <= 0 || !e_.stages.empty() || e_.turns || e_.peer.valid() || !e_.xpeers.empty() ||
        !e_.ver.zero_doorbell())
        return 0;
    const int64_t experts = e_.g.n_layers * e_.g.n_expert;
    // A forced zero-doorbell verifier or a transient loan is not a guarantee that every expert is resident.
    if (experts <= 0 || (int64_t) e_.host_res.size() != experts || !experts_home(e_.host_res, 0, experts)) return 0;
    // Yield only while the single-card prompt can keep its full-sized inner chunk in memory of its own.
    const int64_t chunk = e_.read_cap();
    if (chunk <= 0 || e_.own_chunk_shortfall(chunk) != std::optional<uint64_t>(0)) return 0;
    return kAloneRows;
}

// Positions [pos, pos + n) read into the slot, on the main card (or across the cards): the prompt path's buffers are
// lent from the expert cache for the part and stay lent until end_prompt, while the read goes on in more parts.
Result Session::prefill_chunk(const xolotl::model::PrefillRequest& r) {
    clear_drawn();
    std::string err;
    // any read that is not beside a round settles the last window's commit first: on a layer split the later stages commit at
    // the settle, and a commit that lands after a read writes the old window into the slot's state (at position 0 it zeroes it)
    if (!r.beside && !e_.commit_settle(err)) return {Status::Error, err};
    if (r.pos == 0 && !e_.zero_slot(b_, err)) return {Status::Error, err};
    if (!reading_ && !e_.drive.d.usage.empty() && e_.stages.empty()) e_.sp.route_hist_reset();   // counts this prompt's routing for the usage seed
    reading_ = true;
    const int64_t stopped = e_.slot_read(b_, r, err, this);
    if (stopped == 0) {
        // windows run before the next chunk on the whole expert cache: the loan goes back
        if (r.between && r.rows_after > 0 && !e_.read_pause(err)) return {Status::Error, err};
        return {};
    }
    if (stopped == 2) return {Status::Refused, err};
    if (r.stop && r.stop()) {   // the engine ends a cancelled read
        // cancels are ordinary traffic, so the level is info; the message stays because it may be the first
        // witness of a device error
        xolotl::log::info("xolotl serve", "a prompt read stopped (code %lld, pos %lld): %s", (long long) stopped,
                          (long long) r.pos, err.empty() ? "no message" : err.c_str());
        return {};
    }
    return {Status::Error, err};
}

void Session::end_prompt() {
    if (!reading_) return;
    reading_ = false;
    std::string err;
    std::vector<uint32_t> hist;
    int64_t hist_tokens = 0;
    if (!e_.read_finish(b_, hist, hist_tokens, err)) xolotl::log::warn("xolotl serve", "the prompt path's buffers: %s", err.c_str());
    // the prompt's pictures are read: the slot's text cells rotate by the shifted identity rows, and its range of the
    // image position table is the next picture read's
    if (!e_.mrope_host.empty()) (void) e_.vis_set(b_, e_.vis_slot[(size_t) b_].imgs, false, err);
    // a request decoded alone starts its adaptation from the experts its own prompt routed to
    if (!hist.empty() && e_.slots_running_ <= 1)
        seed_usage_from_prompt(e_.drive.d.usage, hist, hist_tokens, e_.host_res, e_.loan_return_.state.protected_experts,
                               e_.g.n_expert, e_.peer);
}

Result Session::round_begin(int running) {
    std::string err;
    if (!e_.round_begin(running, err)) return {Status::Error, err};
    e_.round_ran_ = true;
    return {};
}

xolotl::core::DecodeHostTiming::AdaptStats Session::decode_adapt_stats() const {
    return {e_.adapt_in_bytes.load(std::memory_order_relaxed), e_.adapt_out_bytes.load(std::memory_order_relaxed),
            e_.adapt_worker_ns.load(std::memory_order_relaxed)};
}

// ---- the engine's facts

Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    std::string err;
    if (!e_.sleep_cache(low, expert_slots, err)) return {Status::Error, err};
    return {};
}

Result Session::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    std::string err;
    if (!e_.vram_reserve(mib, expert_slots, err)) return {Status::Error, err};
    return {};
}

Session::ExpertCounts Session::expert_counts() const {
    const xolotl::program::serve::LookupCounts c = e_.lookup_counts_now();
    ExpertCounts o;
    o.hits = c.hits;
    o.lookups = c.lookups;
    o.offloaded = c.offloaded;
    o.files = c.files;
    return o;
}

std::vector<Session::CardExperts> Session::experts_by_card() const { return e_.cards_experts(); }

bool Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    return e_.expert_map(total, homes, routed);
}

std::string Session::info_words() const { return e_.info_words(); }

}  // namespace xolotl::models::qwen4exp::serve
