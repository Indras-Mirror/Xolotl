// src/program/serve/slot_window.cpp - a batch slot's window: its begin, finish, accept, emit and end, and the slot's end and drop.
#include "slot_window.hpp"
#include "batch_plan.hpp"
#include "logprobs.hpp"
#include "prompt_parts.hpp"
#include "state.hpp"

#include "xolotl/core/diag.hpp"
#include "xolotl/core/trace.hpp"
#include "xolotl/core/window_clock.hpp"
#include "xolotl/model/batch_driver.hpp"
#include "xolotl/platform/file.hpp"
#include "xolotl/protocol.hpp"

#include <cstdlib>
#include <iterator>

namespace xolotl::program::serve {

// The slot's next window: its anchor and the drafts its drafter left (as many as the draft policy takes, as its drafter's
// own length rule keeps, or in a confident window as many as the limit).
void Runtime::slot_window_begin(int b, SlotWin& w, int limit) {
    BSlot& sl = bs[(size_t) b];
    xolotl::model::ModelSession& s = slot_session(b);
    w.reading = !sl.pend.empty();
    if (w.reading) {   // forced rows as the solo request reads them (SessionRequest::read_windows): the anchor and the next ones
        w.T = folded_prompt_rows(sl.p, (int64_t) sl.pend.size(), sl.pend_check, s.max_window());
        w.from_sfx = false;
        w.from_grammar = false;
        w.n_neural = 0;
        w.match = 0;
        w.win.assign((size_t) w.T, 0);
        w.out.assign((size_t) w.T, -1);
        w.win[0] = sl.x;
        std::copy(sl.pend.begin(), sl.pend.begin() + (w.T - 1), w.win.begin() + 1);
        w.history.clear();
        w.d = {};
        w.d.tokens = w.win.data();
        w.d.n_tokens = w.T;
        w.d.pos = sl.p;
        w.d.next_token = &w.out[(size_t) w.T - 1];
        return;
    }
    const int own_limit = s.window_limit(sl.p);
    const int most = (int) std::min<int64_t>({(int64_t) s.max_window(), slot_context(b) - sl.p, (int64_t) std::size(sl.dr) + 1, (int64_t) limit,
                                              own_limit > 0 ? (int64_t) own_limit : INT64_MAX});
    const int own = s.own_window(sl.dprob, sl.n_dr);
    const bool is_tree = sl.n_dr > 0 && sl.dprob[0] > 1.5f;
    w.T = std::max(1, std::min(is_tree ? sl.n_dr + 1 : own > 0 ? own : w.confident ? sl.n_dr + 1 : bpolicy->window(sl.dprob, sl.n_dr), most));
    w.from_sfx = false;
    w.from_grammar = false;
    w.n_neural = 0;
    w.match = 0;
    if (sl.sfx && most >= 2) {   // a lookup proposal, as in the solo loop; a lone slot's long match may take the window from the drafts
        const int k = sl.sfx->propose(most - 1, sl.sbuf);
        w.match = sl.sfx->last_match();
        const bool allow_override = lone_round && w.match >= xolotl::spec::SuffixDrafter::LONG_ORDER && (is_tree || sl.n_dr == 0 || sl.dprob[0] < 0.85f);
        if (k > 0 && (sl.n_dr == 0 || sl.sbuf[0] == sl.dr[0] || allow_override)) {
            const xolotl::spec::DraftPolicy::Pick pk = own > 0 || is_tree ? bpolicy->choose(w.T, k, w.match)
                                                           : bpolicy->choose_window(sl.dprob, std::min(sl.n_dr, most - 1), k, w.match);
            if (pk.lookup) {
                w.T = std::min(pk.t, most);
                w.from_sfx = true;
            }
        }
    }
    int T = w.T;
    std::copy(sl.dprob, sl.dprob + std::min(T - 1, sl.n_dr), w.chance);
    w.win.assign((size_t) std::max(T, most), 0);
    w.win[0] = sl.x;
    std::copy(w.from_sfx ? sl.sbuf : sl.dr, (w.from_sfx ? sl.sbuf : sl.dr) + (T - 1), w.win.begin() + 1);
    xolotl::kernels::SamplerParams& sp = slot_sampling[(size_t) b];
    bool grammar_added = false;
    w.n_neural = w.from_sfx ? 0 : (T - 1);
    if (sl.guard != nullptr && sl.guard->on() && most >= 2 && !(is_tree && !w.from_sfx)) {
        const int n_in = T - 1;
        const int cap = (int) std::min<int64_t>((int64_t) (most - 1), std::max<int64_t>(0, sl.max_new - sl.produced - 1));
        const bool allow_extend = w.from_sfx || sp.greedy || sp.temperature <= 0.0f;
        int max_extend_kept = 0;
        if (allow_extend) {
            double joint = 1.0;
            for (; max_extend_kept < n_in; ++max_extend_kept) {
                joint *= w.from_sfx ? bpolicy->lookup_rate(w.match) : bpolicy->chance_rate(w.chance[max_extend_kept]);
                if (joint < 0.60) break;
            }
        }
        // Sessions returning copy_drafts() == false are pruning-only under grammars by design (no forced appends).
        const auto gr = sl.guard->refine_drafts(w.win.data() + 1, n_in, cap, s.copy_drafts(), allow_extend, false, max_extend_kept);
        if (gr.pruned || gr.added) {
            T = w.T = gr.n + 1;
            w.from_grammar = true;
            grammar_added = gr.added;
            if (!w.from_sfx) w.n_neural = gr.kept;
        }
    }
    w.win.resize((size_t) T);
    w.out.assign((size_t) T, -1);
    w.d = {};
    w.d.tokens = w.win.data();
    w.d.n_tokens = T;
    w.d.pos = sl.p;
    (T > 1 ? w.d.row_tokens : w.d.next_token) = w.out.data();
    w.tree_acc = -1;
    if (T > 1 && !w.from_sfx && !w.from_grammar) w.d.tree_accepted = &w.tree_acc;
    w.d.sampling = &sp;
    w.d.drawn_drafts = !w.from_sfx && !grammar_added && T > 1;
    if (sl.pen_n > 0) {
        w.history.resize((size_t) T * sl.pen_n);
        xolotl::kernels::penalty_rows(sl.ids.data(), (int64_t) sl.ids.size(), w.win.data(), T, sl.pen_n, w.history.data());
        w.d.history = w.history.data();
        w.d.history_len = sl.pen_n;
    }
    sp.counter = (uint64_t) (sl.drawn0 + sl.produced);
}

// The slot's window is drawn: the accepted drafts, the grammar's mask, the logprobs, the tokens out, the rows it keeps, the
// slot's next drafts (made while the tokens go out), and its end.
bool Runtime::slot_window_finish(int b, SlotWin& w) {
    if (!slot_window_accept(b, w)) return false;
    xolotl::model::ModelSession* s = &slot_session(b);
    const Clock::time_point kept0 = Clock::now();
    if (const xolotl::model::Result r = s->decode_kept(&s, &w.kept, 1); !r.ok()) {
        std::printf("ERR %s\n", r.message.c_str());
        return false;
    }
    gap_work_ms += std::chrono::duration<double, std::milli>(Clock::now() - kept0).count();
    if (w.want > 0) {
        const Clock::time_point draft0 = Clock::now();
        const xolotl::model::Result r = s->draft_begin(bs[(size_t) b].x, bs[(size_t) b].p, w.want);
        gap_work_ms += std::chrono::duration<double, std::milli>(Clock::now() - draft0).count();
        if (!r.ok() && r.status != xolotl::model::Status::NotImplemented) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        w.drafting = r.ok();
    }
    return slot_window_end(b, w);
}

// The window's accepted drafts, grammar, logprobs and tokens; the rows it keeps (w.kept); whether drafts follow (w.want).
bool Runtime::slot_window_accept(int b, SlotWin& w) {
    if (w.reading) {   // every row stays; the slot's next token is the prompt's next one
        BSlot& sl = bs[(size_t) b];
        const int T = w.T;
        sl.ids.insert(sl.ids.end(), w.win.begin(), w.win.end());
        if (sl.sfx)
            for (int i = 0; i < T; ++i) sl.sfx->append(sl.pend[(size_t) i]);
        sl.p += T;
        sl.x = sl.pend[(size_t) T - 1];
        sl.pend.erase(sl.pend.begin(), sl.pend.begin() + T);
        w.kept = T;
        w.a = 0;
        w.line.clear();
        w.fin = nullptr;
        w.want = 0;
        w.drafting = false;
        return true;
    }
    std::vector<float> lp_rows;   // a logprobs slot's kept rows (row_logprobs)
    bool grammar_dead = false;    // the grammar allowed no token: the slot ends as an error after this window
    const auto failed = [&](const std::string& m) {
        std::printf("ERR %s\n", m.c_str());
        return false;
    };
    BSlot& sl = bs[(size_t) b];
    xolotl::model::ModelSession& s = slot_session(b);
    const int T = w.T;
    std::vector<int32_t>& win_ = w.win;
    std::vector<int32_t>& out_ = w.out;
    int a = 0;
    if (w.tree_acc >= 0) a = w.tree_acc;
    else while (a < T - 1 && win_[(size_t) a + 1] == out_[(size_t) a]) ++a;
    const int64_t ctx = slot_context(b);
    int emit_a = a;   // last row whose pick is emitted (-1 if grammar hits a dead end on row 0)
    if (sl.script_guard.on && script_vocab) {
        const int max_emit = (int) std::min<int64_t>(std::max<int64_t>(0, sl.max_new - sl.produced),
                                                     std::max<int64_t>(1, ctx - sl.p - 1));
        std::string why;
        if (!sl.script_guard.check_window(
                script_vocab.get(), out_.data(), 0, emit_a, a, max_emit, o.eos_ids, sl.bias,
                [&](int miss, const std::vector<float>& bias, int32_t& t) {
                    const xolotl::model::Result r = s.resample_row(miss, nullptr, bias.data(), t);
                    if (!r.ok()) why = r.message;
                    return r.ok();
                }))
            return failed(why.empty() ? "the script filter draw failed" : why);
    }
    if (sl.guard != nullptr && sl.guard->on()) {
        std::shared_ptr<const std::vector<float>> g_sb;
        std::vector<float> g_comb;
        const std::vector<float>* g_bias_ptr = &sl.bias;
        const bool script_bias_on = sl.script_guard.on && script_vocab;
        if (script_bias_on) {
            if (sl.bias.empty()) {
                g_sb = script_vocab->bias(sl.script_guard.banned_mask, sl.script_guard.hard_ban);
                g_bias_ptr = g_sb.get();
            } else {
                script_vocab->combined_bias(sl.bias, sl.script_guard.banned_mask, sl.script_guard.hard_ban, g_comb);
                g_bias_ptr = &g_comb;
            }
        }
        const float* redraw_bias = (script_bias_on && g_bias_ptr->size() == (size_t) n_vocab)
                                       ? g_bias_ptr->data()
                                       : nullptr;
        const xolotl::kernels::SamplerParams& sp = slot_sampling[(size_t) b];
        const bool cont_ok = w.tree_acc < 0 && (!w.d.drawn_drafts || sp.greedy || sp.temperature <= 0.0f);
        int scan_from = 0;
        bool first_scan = true;
        while (scan_from <= a) {
            // Only scan picks this window would actually emit (stop at EOS, cancel, max_new, or context limit).
            int scan_rows = scan_from;
            for (int i = scan_from; i <= a; ++i) {
                ++scan_rows;
                const int32_t y = out_[(size_t) i];
                const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
                if (eos || sl.stop || sl.produced + scan_rows >= sl.max_new || sl.p + scan_rows + 2 > ctx) break;
            }
            // the first pick the grammar refuses is drawn again under its mask, and the window ends there; with no token
            // allowed at all the slot ends after the valid picks before it, as an error
            const int miss = sl.guard->scan(out_.data(), scan_rows, scan_from, first_scan);
            first_scan = false;
            if (miss < 0) break;
            int32_t y = -1;
            std::string why;
            const xolotl::program::grammar::Redraw verdict = sl.guard->redraw(
                *g_bias_ptr,
                [&](const uint32_t* allow_mask, size_t, int32_t& t) {
                    const xolotl::model::Result r = s.resample_row(miss, allow_mask, redraw_bias, t);
                    if (!r.ok()) why = r.message;
                    return r.ok();
                },
                [&](std::vector<float>& lg) {
                    lg.resize((size_t) n_vocab);
                    const xolotl::model::Result r = s.copy_logits(miss, lg.data());
                    if (!r.ok()) why = r.message;
                    return r.ok();
                },
                y);
            if (verdict == xolotl::program::grammar::Redraw::failed) return failed(why.empty() ? "the masked draw failed" : why);
            if (verdict == xolotl::program::grammar::Redraw::dead) {
                grammar_dead = true;
                emit_a = miss - 1;
                a = std::max(0, miss - 1);
                break;
            }
            out_[(size_t) miss] = y;
            emit_a = a = miss;
            ++sl.grammar_resamples;
            // If the masked pick equals the next already-verified linear draft token, rows miss+1.. ran on the exact
            // same prefix, KV state, penalty history, and RNG counter; keep accepting and scanning them in this pass.
            const bool y_eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
            if (!cont_ok || miss + 1 >= T || win_[(size_t) miss + 1] != y || y_eos || sl.stop ||
                sl.produced + (miss + 1) >= sl.max_new || sl.p + (miss + 1) + 2 > ctx)
                break;
            a = miss + 1;
            while (a < T - 1 && win_[(size_t) a + 1] == out_[(size_t) a]) ++a;
            emit_a = a;
            scan_from = miss + 1;
        }
    }
    sl.drafts_offered += T - 1;
    sl.drafts_accepted += std::max(0, emit_a);
    ++sl.windows;
    std::string line = emit_a >= 0 ? ("BT " + std::to_string(b)) : std::string();
    const char* fin = nullptr;
    const int64_t sent0 = sl.produced;
    if (sl.lp_top >= 0 && emit_a >= 0) {   // the kept rows' logprobs, read before the drafts touch the head
        lp_rows.resize((size_t) (emit_a + 1) * xolotl::kernels::kLogprobStride);
        if (const xolotl::model::Result r = s.row_logprobs(0, emit_a + 1, out_.data(), sl.lp_top, lp_rows.data()); !r.ok())
            return failed(r.message);
    }
    for (int i = 0; i <= emit_a && fin == nullptr; ++i) {
        const int32_t y = out_[(size_t) i];
        if (sl.lp_top >= 0)   // ahead of the BT line
            xolotl::protocol::emit_text("BP " + std::to_string(b) +
                                        logprob_fields(lp_rows.data() + (size_t) i * xolotl::kernels::kLogprobStride, y, sl.lp_top) + "\n");
        sl.ids.push_back(i == 0 ? win_[0] : (w.tree_acc >= 0 ? out_[(size_t) i - 1] : win_[(size_t) i]));
        ++sl.produced;
        ++sl.p;
        sl.x = y;
        if (sl.sfx) sl.sfx->append(y);
        line += " " + std::to_string(y);
        const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
        fin = eos ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new || sl.p + 2 > ctx ? "length" : nullptr;
    }
    if (grammar_dead && fin == nullptr) fin = "error";
    const int emitted = (int) (sl.produced - sent0);
    w.kept = emitted;
    if (w.kept == 0) {
        // Grammar dead-ended on row 0: commit row 0 (the previously emitted token) without emitting the forbidden pick.
        sl.ids.push_back(win_[0]);
        ++sl.p;
        w.kept = 1;
    }
    stats_window(b, T - 1, std::max(0, emit_a), emitted);
    sl.n_dr = 0;
    w.a = a;
    w.line = line;
    w.fin = fin;
    w.want = fin == nullptr && s.max_window() > 1 ? drafts_ahead(T, s.max_window()) : 0;
    // a lone slot as the solo loop: no drafter pass when prompt lookup already holds a long, reliable match at the new tail
    // (the token test is the window's own room, not LONG_ORDER: a lookup proposal never holds more than max_window() - 1
    // tokens, so a fixed LONG_ORDER test could only pass from a window of 9 up, never in a window of 8)
    if (w.want > 0 && sl.sfx && lone_round) {
        const int k = sl.sfx->propose(s.max_window() - 1, sl.sbuf);
        const int m = sl.sfx->last_match();
        // a request whose grammar is on never skips: refine_drafts may prune every lookup proposal, and the launch is
        // what leaves the neural drafts behind them
        const bool grammar_window = sl.guard != nullptr && sl.guard->on();
        if (xolotl::spec::SuffixDrafter::replaces_launch(m, k, s.max_window(), bpolicy->lookup_rate(m) >= 0.90, grammar_window)) {
            w.want = 0;
            w.sfx_skip = m;
            w.sfx_skip_k = k;
        }
    }
    w.drafting = false;
    return true;
}

// The tokens go out: the write itself is timed for the gap warning's emit.
void Runtime::slot_window_emit(int b, SlotWin& w) {
    if (w.reading || w.emitted) return;
    w.emitted = true;
    double emit_ms_w = 0;
    {
        const xolotl::core::trace::Scope es(xolotl::core::trace::Site::emit, &emit_ms_w);
        if (!w.line.empty()) xolotl::protocol::emit_text(w.line + "\n");
    }
    gap_emit_ms += emit_ms_w;
    if (auto& timing = bs[(size_t) b].decode_timing) timing->emit_ms += emit_ms_w;
    if (auto& first = bs[(size_t) b].first_token_timing; first && !first->emitted && !w.line.empty()) {
        // the time before this window's round is the wait for a batch round
        if (w.round0 >= first->last) first->mark(FirstTokenTiming::Other, w.round0);
        first->first_token(Clock::now());
    }
}

// The tokens go out while the drafts run; then the drafts are read, and the slot ends or goes on.
bool Runtime::slot_window_end(int b, SlotWin& w) {
    BSlot& sl = bs[(size_t) b];
    xolotl::model::ModelSession& s = slot_session(b);
    const int T = w.T, a = w.a;
    const char* fin = w.fin;
    if (w.reading) {   // the prompt read: its turn checkpoint, as the solo request takes it
        auto& first = sl.first_token_timing;
        if (first && !first->emitted) {
            if (w.round0 >= first->last) first->mark(FirstTokenTiming::Other, w.round0);
            first->mark(FirstTokenTiming::Windows, Clock::now());
            ++first->windows;
        }
        if (sl.p == sl.pend_check) {
            if (!slot_turn_checkpoint(b)) {
                std::printf("ERR saving a conversation checkpoint failed: %s\n", err.c_str());
                return false;
            }
            // The reply header can advance the same state on a different stream. Let the snapshot land first.
            if (!sl.pend.empty()) ckd_finish();
            if (first && !first->emitted) first->mark(FirstTokenTiming::Checkpoint, Clock::now());
        }
        if (sl.pend.empty()) {
            const Clock::time_point now = Clock::now();
            sl.pend_read_ms = std::chrono::duration<double, std::milli>(now - sl.t0).count();
            sl.t0 = now;
            sl.waits0 = xolotl::core::window_clock::waits();
        }
        sl.gap_armed = false;   // the first window after a read is not judged
        return true;
    }
    slot_window_emit(b, w);
    if (auto& timing = sl.decode_timing) {
        timing->rows += w.T;
        timing->verify_ms += w.win_ms;
        timing->launch_ms += w.parts.launch_ms;
        timing->host_ms += w.parts.host_ms;
    }
    {   // the decode gap warnings: judge this window's gap since the slot's previous emit, and keep its baselines
        const Clock::time_point now = Clock::now();
        WindowRecord rec;
        rec.slot = b;
        rec.site = "batch_window";
        rec.emitted = now;
        rec.emit_ms = gap_emit_ms - sl.emit0;
        rec.gap_ms = sl.gap_armed ? std::chrono::duration<double, std::milli>(now - sl.last_emit).count() : -1;
        rec.window_ms = w.win_ms;
        rec.round_ms = std::max(0.0, gap_work_ms - sl.work0 - w.win_ms);
        // the same difference of the offload total, without this window's own offload as it went into it: the other
        // decode work inside round_ms that computed CPU experts instead of waiting for the GPU
        const double own_off_ms = w.have_parts ? std::min(w.win_ms, std::max(0.0, w.parts.cpu_offload_ms)) : 0;
        rec.round_offload_ms = std::max(0.0, gap_offload_ms - sl.off0 - own_off_ms);
        rec.kv_ms = 0;
        rec.idle_ms = gap_idle_ms - sl.idle0;
        // the between-rounds span holds the idle wait too: the command time is what is left of it
        rec.command_ms = std::max(0.0, (gap_between_ms - sl.between0) - rec.idle_ms);
        rec.have_parts = w.have_parts;
        rec.parts = w.parts;
        rec.excluded = s.window_cold();
        if (gaps.on_window(rec)) xolotl::core::trace::mark(xolotl::core::trace::Site::gap_over_bar, (int64_t) rec.gap_ms);
        trace_on_gap(rec);   // --trace-gap-ms: a gap this long dumps the flight recorder
        sl.last_emit = now;
        sl.idle0 = gap_idle_ms;
        sl.between0 = gap_between_ms;
        sl.work0 = gap_work_ms;
        sl.off0 = gap_offload_ms;
        sl.emit0 = gap_emit_ms;
        sl.gap_armed = true;
        if (!w.line.empty()) decode_tokens += w.kept;   // an empty line: the grammar's dead end on row 0 sent no token
    }
    xolotl::core::progress_beat();
    if (w.drafting) {
        const int max_n = std::min(s.max_window() - 1, (int) std::size(sl.dr));
        const auto need = [&](const float* c, int j, int m) { return (j == 0 && sl.sfx) || w.confident || bpolicy->may_verify(c, j, m); };
        const Clock::time_point draft0 = Clock::now();
        if (const xolotl::model::Result r = s.draft_end(sl.dr, sl.dprob, max_n, sl.n_dr, need); !r.ok()) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        gap_work_ms += std::chrono::duration<double, std::milli>(Clock::now() - draft0).count();
        // a lone slot as the solo loop: confident drafts that re-enter text the conversation holds go on from it (prompt lookup)
        if (lone_round && sl.sfx && sl.n_dr >= 4 && sl.n_dr < max_n) {
            double joint = 1.0;
            for (int i = 0; i < sl.n_dr; ++i) joint *= (double) sl.dprob[i];
            if (joint >= 0.60) {
                int tail_match = 0;
                const int ext = sl.sfx->propose_after(sl.dr, (size_t) sl.n_dr, max_n - sl.n_dr, sl.dr + sl.n_dr, &tail_match);
                if (ext > 0 && tail_match >= 6) {
                    const float q = (float) bpolicy->lookup_rate(tail_match);
                    for (int j = 0; j < ext; ++j) sl.dprob[sl.n_dr + j] = q;
                    sl.n_dr += ext;
                }
            }
        }
    } else {
        sl.n_dr = 0;   // drafts are the next window's only: a round that drafted nothing leaves none behind
    }
    // The policy's lesson for this window, as the solo loop's observe_policy takes it. A window whose launch the lookup
    // skipped is a lookup window too and must reach the rate, or the rate freezes at the value that started the skipping
    // and a bad decision can never be unlearned. (w.sfx_skip is the NEXT window's match, never this one's.)
    if (fin == nullptr) {
        if (w.solo || !w.drafting) {
            const double ms = s.window_cold() ? 0.0 : std::chrono::duration<double, std::milli>(Clock::now() - w.round0).count() - s.window_capture_ms();
            if (!w.from_grammar) {
                if (w.from_sfx) bpolicy->observe(true, T, a, w.match, ms);
                else bpolicy->observe_window(w.chance, T, a, ms);
            } else {
                bpolicy->observe_cost(T, ms);
                if (!w.from_sfx && w.n_neural > 0) bpolicy->observe_chances(w.chance, w.n_neural + 1, std::min(a, w.n_neural));
            }
        } else if (!w.from_sfx) {
            if (!w.from_grammar) bpolicy->observe_chances(w.chance, T, a);
            else if (w.n_neural > 0) bpolicy->observe_chances(w.chance, w.n_neural + 1, std::min(a, w.n_neural));
        }
    }
    if (!xolotl::core::diagnostics().draft_log.empty()) {
        static FILE* const f = xolotl::platform::open_file_utf8(xolotl::core::diagnostics().draft_log, "a");
        if (f != nullptr) {
            const auto msd = [](Clock::time_point x, Clock::time_point y) {
                return std::chrono::duration<double, std::milli>(y - x).count();
            };
            const Clock::time_point tw0 = w.tw0 != Clock::time_point{} ? w.tw0 : w.round0;
            const Clock::time_point tw1 = w.tw1 != Clock::time_point{} ? w.tw1 : Clock::now();
            std::fprintf(f, "W %d %d %d %.3f %.3f %.3f", T, a, w.from_sfx ? 1 : 0, msd(w.round0, tw0), msd(tw0, tw1),
                         msd(tw1, Clock::now()));
            for (int i = 0; i < T - 1; ++i) std::fprintf(f, " %.4f", (double) w.chance[i]);
            std::fputc('\n', f);
            // one line per skipped drafter launch (the K counter)
            if (w.sfx_skip > 0) std::fprintf(f, "K %d %d %d\n", w.sfx_skip, w.sfx_skip_k, s.max_window());
            if (fin != nullptr) std::fflush(f);
        }
    }
    if (fin != nullptr) end_slot(b, fin);
    std::fflush(stdout);
    return true;
}

void Runtime::end_slot(int b, const char* fin) {
    BSlot& sl = bs[(size_t) b];
    for (const std::string& l : gaps.take_lines()) xolotl::log::raw_text(l);   // the last gap warning lines first
    if (const std::string sum = gaps.take_request_summary(b); !sum.empty()) xolotl::log::raw_text(sum);
    // the request's expert lookups (hits, lookups, offloaded): the windows it ran in, shared ones counted for each slot
    const SlotTally* tl = stats.slot(b);
    const LookupCounts lc = tl != nullptr ? tl->look : LookupCounts{};
    const Clock::time_point now = Clock::now();
    if (!sl.pend.empty()) {
        sl.pend_read_ms += std::chrono::duration<double, std::milli>(now - sl.t0).count();
        sl.t0 = now;
    }
    const double ms = std::chrono::duration<double, std::milli>(now - sl.t0).count();
    const xolotl::core::window_clock::Waits waited = xolotl::core::window_clock::waits().since(sl.waits0);
    std::printf("BDONE %d %lld %s %.1f %lld %lld %lld %lld %lld %lld %lld %.1f %.1f %.1f %.1f %.1f\n", b, (long long) sl.produced, fin, ms,
                (long long) sl.drafts_accepted, (long long) sl.drafts_offered, (long long) sl.windows,
                (long long) lc.hits, (long long) lc.lookups, (long long) lc.offloaded, (long long) lc.files, sl.pend_read_ms,
                waited.gpu, waited.cpu, waited.second, waited.drive);
    if (sl.decode_timing && sl.windows > 0) {
        const auto& timing = *sl.decode_timing;
        const auto adapt = slot_session(b).decode_adapt_stats();
        const double w = (double) sl.windows;
        xolotl::log::info("xolotl decode timing", "%lld windows, slot %d, avg T %.2f, %.2f tokens/window, "
                          "%.2f ms/window: shared verify %.2f", (long long) sl.windows, b, timing.rows / w,
                          (sl.produced - timing.first_tokens) / w, ms / w, timing.verify_ms / w);
        xolotl::log::info("xolotl decode host", "ms/window: shared graph launch %.3f, shared verify host %.3f, "
                          "emit %.3f; shared adapt thread %.3f; shared swaps copied %.1f MiB in, %.1f MiB out",
                          timing.launch_ms / w, timing.host_ms / w, timing.emit_ms / w,
                          (double) (adapt.worker_ns - timing.adapt0.worker_ns) / (w * 1e6),
                          (double) (adapt.in_bytes - timing.adapt0.in_bytes) / 1048576.0,
                          (double) (adapt.out_bytes - timing.adapt0.out_bytes) / 1048576.0);
    }
    if (!sl.sum_prompt.empty()) {   // the request's summary, as a solo request prints it
        if (sl.first_token_timing && sl.first_token_timing->emitted)
            xolotl::log::info("xolotl serve", "%s", sl.first_token_timing->line().c_str());
        const double all_ms = sl.sum_ms + ms;
        xolotl::log::info("xolotl serve", "%s, %lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld, %zu checkpoints%s",
                          sl.sum_prompt.c_str(), (long long) sl.produced, all_ms, all_ms > 0 ? 1000.0 * sl.produced / all_ms : 0.0,
                          (long long) (sl.sum_drafts_accepted + sl.drafts_accepted), (long long) (sl.sum_drafts_offered + sl.drafts_offered),
                          sl.checks.size(), std::strcmp(fin, "cancel") == 0 ? " (cancelled)" : "");
        log_expert_counts(sl.sum_hits + lc.hits, sl.sum_lookups + lc.lookups, sl.sum_offloaded + lc.offloaded);
    }
    const bool was_swapped = sl.swapped;
    sl.swapped = false;
    sl.swap.clear();
    sl.swap_state.clear();
    sl.active = false;
    sl.gap_armed = false;   // the slot's next request starts its gaps afresh (its first window is never judged)
    sl.cached = !was_swapped && o.prompt_cache > 0;
    if (!sl.cached) drop_slot(b);
    sl.idle_busy = busy_now();
    sl.idle_wall = Clock::now();
    if (sl.guard != nullptr) log_grammar_counts(*sl.guard, sl.grammar_resamples);
    sl.guard.reset();
    sl.grammar_resamples = 0;
    sl.decode_timing.reset();
    sl.first_token_timing.reset();
}

void Runtime::drop_slot(int b) {
    BSlot& sl = bs[(size_t) b];
    sl.ids.clear();
    sl.imgs.clear();
    sl.checks.clear();
    slot_session(b).kv_trim(0);
    if (b == 0 && slot0_solo()) clear_solo_book();
}

void Runtime::release_unheld_slots() {
    for (int b = 0; b < (int) bs.size(); ++b) {
        const BSlot& sl = bs[(size_t) b];
        if (sl.active || sl.cached || (b == 0 && slot0_solo() && (live_ok || !checks.empty()))) continue;
        drop_slot(b);
    }
}

void Runtime::log_grammar_counts(const xolotl::program::grammar::Guard& g, int64_t resamples) {
    xolotl::log::info("xolotl grammar",
                      "%lld windows checked, %lld masked resamples, %lld drafts pruned, %lld forced, %.3f ms in grammar code (%.2f us/window)",
                      (long long) g.windows(), (long long) resamples,
                      (long long) g.drafts_pruned(), (long long) g.drafts_proposed(), g.ms(),
                      g.windows() > 0 ? g.ms() * 1000.0 / (double) g.windows() : 0.0);
}

}  // namespace xolotl::program::serve
