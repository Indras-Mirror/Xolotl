// src/models/qwen4exp/serve/batch.cpp - the batch slots' rounds on Flash-Next: the shared rounds (batch_round.cpp) over
// the slots' sessions (slot_session.cpp), with the elastic KV and the adaptive tier between rounds.
#include "xolotl/core/device_copy.hpp"
#include "xolotl/core/diag.hpp"
#include "xolotl/core/decode_host_timing.hpp"
#include "xolotl/core/window_clock.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "session.hpp"

namespace xolotl::models::qwen4exp::serve {

uint64_t Engine::row_hash(int c, int t) {
    lh_buf.resize((size_t) n_vocab);
    if (!chain(c).v0->copy_logits(t, lh_buf.data())) return 0;
    uint64_t h = 1469598103934665603ull;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(lh_buf.data());
    for (size_t i = 0; i < lh_buf.size(); ++i) { h ^= w[i]; h *= 1099511628211ull; }
    return h;
}

// Before each round of the shared engine: the adaptive tier follows what all the slots' rows route (a round every
// --adapt-every windows).  Its steps are taken once their copies are done; the copies out of the RAM tier (which may read the
// experts file) are queued from a worker thread beside the windows, so no window waits for one.
bool Engine::round_begin(int running, std::string& e) {
    if (loan_return_.residency_pending && !finish_loan_return(true, e)) return false;
    if (pipe_since_upkeep_ > 0) {   // round_begin runs only on the serial path, so a count here is exactly one drain
        ++bt_drain;
        if (pipe_since_upkeep_ >= Engine::kPipeUpkeepJobs) ++bt_drain_upkeep;
    }
    pipe_since_upkeep_ = 0;   // (nothing is in flight here: the pipeline's upkeep is this call)
    pipe_ok_ = false;
    if (!keep_own_) {   // the buffers a read kept for the admission that followed it: reclaimed only while no read is open
        release_kept_own();
    }
    const Clock::time_point rb0 = Clock::now();
    if (last_window_end_ != Clock::time_point{}) bt_gap += std::chrono::duration<double, std::milli>(rb0 - last_window_end_).count();
    if (bt_windows >= 256) {   // the engine's share of a round and the window's, over the last 256 windows
        const double w = (double) bt_windows;
        const double st0_ms = ver.ms_stage_run + (pipe_batch_on ? ver_b.ms_stage_run : 0.0);
        const double st1_ms = n_stages > 1 ? stage_ver(1).ms_stage_run + (pipe_batch_on ? stage_verb(1).ms_stage_run : 0.0) : 0.0;
        const double pj = (double) std::max<int64_t>(1, bt_pipe);
        xolotl::log::info("xolotl batch", "%lld windows, %.2f rows each: window %.2f ms (commit %.2f, draft %.2f), between windows %.2f ms, "
                          "round upkeep %.2f ms, stage0 %.2f ms, stage1 %.2f ms, pipelined %lld (chain A %lld, chain B %lld), s0 %.2f ms, s1 %.2f ms, drains %lld (%lld for upkeep)",
                          (long long) bt_windows, bt_rows / w, bt_run / w, bt_commit / w, bt_draft / w, bt_gap / w, bt_up / w, st0_ms / w, st1_ms / w,
                          (long long) bt_pipe, (long long) bt_chain[0], (long long) bt_chain[1], bt_s0 / pj, bt_s1 / pj,
                          (long long) bt_drain, (long long) bt_drain_upkeep);
        for (int st = 0; st < n_stages; ++st) stage_ver(st).ms_stage_run = 0;
        if (pipe_batch_on)
            for (int st = 0; st < 2; ++st) stage_verb(st).ms_stage_run = 0;
        bt_pipe = bt_chain[0] = bt_chain[1] = 0;
        bt_drain = bt_drain_upkeep = 0;
        bt_s0 = bt_s1 = 0;
        {   // the windows' host side by section, and the experts the CPU served, a window and a layer
            const auto& d = drive.d;
            const DispSnap n1{ver.ms_wait, ver.ms_pool, ver.ms_host, d.ms_plan, d.ms_actq, d.ms_jobs, d.ms_run, d.multi_misses, d.multi_entries, d.cache_hits, d.pcie_experts, d.peer_entries};
            const double L = (double) g.n_layers;
            xolotl::log::info("xolotl batch", "per window: GPU-reach wait %.2f ms, host per layer %.2f ms (plan %.2f, activations %.2f, jobs %.2f, CPU run %.2f), stage %.2f; "
                              "per layer: %.2f CPU experts (%.2f entries), %.2f VRAM hits, %.2f over PCIe, %.2f on the peer GPU; staged copies %.1f GB/s measured",
                              (n1.wait - bt_ds.wait) / w, (n1.pool - bt_ds.pool) / w, (n1.plan - bt_ds.plan) / w, (n1.actq - bt_ds.actq) / w,
                              (n1.jobs - bt_ds.jobs) / w, (n1.run - bt_ds.run) / w, (n1.host - bt_ds.host) / w,
                              (double) (n1.misses - bt_ds.misses) / (w * L), (double) (n1.entries - bt_ds.entries) / (w * L),
                              (double) (n1.hits - bt_ds.hits) / (w * L), (double) (n1.pcie - bt_ds.pcie) / (w * L), (double) (n1.peer - bt_ds.peer) / (w * L), link_gbps_);
            bt_ds = n1;
        }
        const std::string pr = ver.profile_report();   // --profile: the window's GPU stages
        if (!pr.empty()) xolotl::log::raw("xolotl batch GPU stages (ms/window):%s\n", pr.c_str());
        xolotl::log::info("xolotl batch", "per window: %.2f slots, %.2f tokens kept, %.2f drafts offered, %.2f accepted",
                          (double) bt_slotwin / w, (double) bt_tokens / w, (double) bt_dr_off / w, (double) bt_dr_acc / w);
        bt_slotwin = bt_tokens = bt_dr_off = bt_dr_acc = 0;
        bt_windows = bt_rows = 0;
        bt_run = bt_commit = bt_draft = bt_gap = bt_up = 0;
    }
    slots_running_ = running;
    kv_keep_routed = running > 1;   // a fit while slots decode keeps their routed experts
    chains_[1].unkept = false;   // nothing is in flight here: a stage 0 that failed after its reserve must not hold the flag
    if (give_back_due_) {
        give_back_due_ = false;
        std::string ge;
        if (!pipe_give_back(ge) && !ge.empty()) xolotl::log::warn("xolotl serve", "pipe batch: chain B keeps its VRAM (%s)", ge.c_str());
    }
    trims_due_apply();
    room_take();
    using Host = xolotl::core::DecodeHostTiming;
    Host::mark(-1);
    apply_pending(o.reproducible);   // --reproducible: swaps take their next phase at each round
    Host::mark(Host::kApplyPending);
    if (batch_adapt) {
        const Clock::time_point ta = Clock::now();
        bool ok = true, acted = false;
        ++ba_win;
        // each step lands at its window count, whether or not the copies are done (the window waits for them): which
        // experts the GPU computes and which the CPU does round differently, so a swap landing when a copy happens to
        // finish would change a row's bits from run to run
        if (ba_job) {
            Host::mark(-1);
            ba_join();
            Host::mark(Host::kAdaptJoin);
        }
        {
            auto spawn_copies = [&] {
                if (std::function<void()> copies = ver.take_post_launch()) {
                    if (xolotl::core::diagnostics().decode_timing) {
                        ba_thr.run([this, copies = std::move(copies)] {
                            const auto start = Clock::now();
                            copies();
                            adapt_worker_ns.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                          Clock::now() - start).count(), std::memory_order_relaxed);
                        });
                    } else {
                        ba_thr.run(std::move(copies));
                    }
                    ba_job = true;
                }
            };
            if (xq_stage != 0) {
                const int was = xq_stage;
                ok = xq_advance(o.reproducible || running > 1, true);
                // the copies are taken here, on the windows' thread, so the next window's launch cannot reach
                // for them while the worker runs them
                if (ok && was == 1 && xq_stage == 2) spawn_copies();
                acted = true;
            } else if (ba_win % o.adapt_every == 0) {
                const int64_t np0 = xq_noplace;
                ok = xq_round(true);
                ba_swaps += (int64_t) xq.size();
                ba_noplace += xq_noplace - np0;
                ++ba_rounds;
                if (ok && xq_stage == 1) spawn_copies();
                acted = true;
            }
        }
        std::string perr;
        if (ok && acted && !ver.dm_presync(perr)) xolotl::log::warn("xolotl serve", "%s", perr.c_str());
        if (!ok) { e = "an adaptive refill failed"; return false; }
        ba_ms += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
        if (ba_win % 2000 == 0 && ba_win > 0) {   // the swap rate and the hit rate over the last 2000 windows
            const int64_t h = drive.d.cache_hits, m = drive.d.multi_misses;
            xolotl::log::info("xolotl batch adapt", "window %lld: %lld swaps in %lld rounds, VRAM hits %.2f and CPU "
                                 "experts %.2f per layer-window, %lld rounds ranked during the drafts, %lld swaps without a RAM place", (long long) ba_win,
                         (long long) (ba_swaps - ba_swaps_l), (long long) (ba_rounds - ba_rounds_l),
                         (double) (h - ba_h_l) / (2000.0 * g.n_layers), (double) (m - ba_m_l) / (2000.0 * g.n_layers),
                         (long long) (ba_ahead - ba_ahead_l), (long long) ba_noplace);
            ba_swaps_l = ba_swaps; ba_rounds_l = ba_rounds; ba_h_l = h; ba_m_l = m; ba_ahead_l = ba_ahead;
        }
    } else if (multi_gpu && !drive.d.usage.empty() && o.adapt_every > 0) {
        // a layer split: the plain round; each swap stays inside its layer's own stage cache
        const Clock::time_point ta = Clock::now();
        if (++ba_win % o.adapt_every == 0 && pending.empty()) {
            if (!adapt()) { e = "an adaptive refill failed"; return false; }
            if (!pending.empty()) {
                res_upload();   // the evicted experts leave every device's table before the next window
                ba_swaps += (int64_t) pending.size();
            }
            ++ba_rounds;
        }
        ba_ms += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
        if (ba_win % 2000 == 0 && ba_win > 0) {   // the swap rate and the hit rate over the last 2000 windows
            const int64_t h = drive.d.cache_hits, m = drive.d.multi_misses;
            xolotl::log::info("xolotl batch adapt", "split window %lld: %lld swaps in %lld rounds, VRAM hits %.2f and CPU "
                                 "experts %.2f per layer-window", (long long) ba_win, (long long) (ba_swaps - ba_swaps_l),
                         (long long) (ba_rounds - ba_rounds_l), (double) (h - ba_h_l) / (2000.0 * g.n_layers),
                         (double) (m - ba_m_l) / (2000.0 * g.n_layers));
            ba_swaps_l = ba_swaps; ba_rounds_l = ba_rounds; ba_h_l = h; ba_m_l = m;
        }
    }
    {   // the pipeline's standing conditions: nothing changes them until the next round_begin (a KV move clears pipe_ok_;
        // swaps start here, loans and reads are commands, which drain the pipeline first, and a window whose graphs are
        // held captures nothing)
        int why = 0, why_v = -1, why_r = 0;
        if (!pipe_batch_on || n_stages != 2) why = 1;
        else if (!mrope_host.empty()) why = 2;
        else if (xq_stage != 0 || ba_job || !pending.empty()) why = 3;
        else if (!pipe_experts_home()) why = 7;
        else {
            xolotl::core::Verifier* const vs[4] = {chains_[0].v0, chains_[0].v1, chains_[1].v0, chains_[1].v1};
            for (int k = 0; k < 4 && why == 0; ++k) {
                if (!vs[k]->zero_doorbell()) why = 4;
                else if (vs[k]->batch_streamed()) why = 5;
                else
                    for (int R = 1; R <= ver.max_t() && why == 0; ++R)
                        if (!vs[k]->batch_rows_held(R)) { why = 6; why_r = R; }
                if (why != 0) why_v = k;
            }
        }
        pipe_ok_ = why == 0;
        if (pipe_batch_on && !o.diag_batch_check && why != pipe_why_) {   // once per change
            static const char* const text[8] = {"on", "off: no second chain", "off: pictures are loaded (the image positions reach one chain)",
                                                "off: an expert swap is in flight", "off: a verifier's windows ring the host (not zero-doorbell)",
                                                "off: a slot's K/V is streamed", "off: a row count's graphs are not captured",
                                                "off: experts are out of VRAM"};
            xolotl::log::info("xolotl batch", "pipe batch: %s (verifier %d of A0 A1 B0 B1, rows %d)", text[why], why_v, why_r);
            pipe_why_ = why;
        }
    }
    bt_up += std::chrono::duration<double, std::milli>(Clock::now() - rb0).count();
    Host::mark(-1);
    return true;
}

// One window of the slots' segments on the verifier: segment i is reqs[i] in slot ss[i]'s state.  The last window's
// commit lands first; each row's pick goes to win_out.  The window is two halves: s0 runs settle, the rings, the slot
// tables and the card-0 stage; s1 runs the stages after it (the chain's tail) and the counters.
bool Engine::slot_windows(Session* const* ss, const xolotl::model::DecodeRequest* reqs, int n, std::string& e) {
    WinArgs w;
    return slot_windows_s0(ss, reqs, n, 0, w, e) && slot_windows_s1(w, e);
}

bool Engine::slot_windows_s0(Session* const* ss, const xolotl::model::DecodeRequest* reqs, int n, int c, WinArgs& w, std::string& e) {
    constexpr int MR = xolotl::kernels::kVerifyMaxT;
    struct SlotDrawn { bool valid; int64_t pos; int32_t anchor; int n; int bank; } drawn[MR];
    for (int i = 0; i < n; ++i) {
        Session& s = *ss[i];
        if (i < MR) drawn[i] = {s.drawn_valid_, s.drawn_pos_, s.drawn_anchor_, s.drawn_n_, s.drawn_bank_};
        s.clear_drawn();
    }
    if (n < 1 || n > MR) { e = "a batch window of " + std::to_string(n) + " segments"; return false; }
    solo_leave(e);
    // both chains settle: the other chain's open commit must land before this window reads the slot state
    if (!commit_settle(e)) return false;
    w.chain = c & 1;
    Chain& ch = chain(c);
    int* const slots = w.slots;
    int* const lens = w.lens;
    int64_t* const pos = w.pos;
    int32_t* const tok = w.tok;
    int R = 0, pen_h = 0;
    for (int i = 0; i < n; ++i)
        if (!df_rings(ss[i]->b_, e)) return false;
    for (int i = 0; i < n; ++i) {
        const xolotl::model::DecodeRequest& r = reqs[i];
        if (r.n_tokens < 1 || R + r.n_tokens > MR) { e = "a batch window of more than " + std::to_string(MR) + " rows"; return false; }
        Session& s = *ss[i];
        s.chain_ = c & 1;
        slots[i] = s.b_;
        {   // the slot's draws: the request's sampling and its draw counter (greedy without one)
            xolotl::kernels::SamplerParams sp = s.sampling(r);
            s.last_sp_ = sp;
            sp.n_drawn = 0;
            sp.drafts = nullptr;
            sp.q_ids = nullptr;
            sp.q_p = nullptr;
            sp.q_n = 0;
            const float draw_scale = (float) xolotl::core::exp_flag("df2_draw_temp", 0.4);
            if (df_on && draw_scale > 0.0f && sp.draw_drafts && !sp.greedy && sp.temperature > 0.0f && r.drawn_drafts &&
                r.n_tokens > 1 && drawn[i].valid && (!pipe_batch_on || drawn[i].bank == (c & 1)) &&
                drawn[i].pos == r.pos && drawn[i].anchor == r.tokens[0] &&
                r.n_tokens - 1 <= drawn[i].n && r.n_tokens - 1 <= s.n_dr_) {
                bool match = true;
                for (int j = 0; j < r.n_tokens - 1; ++j)
                    if (r.tokens[j + 1] != s.dr_[j]) { match = false; break; }
                if (match) {
                    sp.n_drawn = r.n_tokens - 1;
                    sp.q_ids = dflash2.slot_q_ids_dev(s.b_, drawn[i].bank);
                    sp.q_p = dflash2.slot_q_p_dev(s.b_, drawn[i].bank);
                    sp.q_n = dflash2.config().top_k;
                }
            }
            ch.v0->set_slot_sampling(s.b_, sp);
        }
        lens[i] = r.n_tokens;
        pos[i] = r.pos;
        s.r0_ = R;
        s.rows_ = r.n_tokens;
        s.pos0_ = r.pos;
        s.own_ = r.drawn_drafts;
        s.reading_win_ = r.sampling == nullptr;
        if (df_on && s.reading_win_) dflash2.note_prompt(r.tokens, r.n_tokens);   // folded prompt read: rare words for the draft list
        std::copy(r.tokens, r.tokens + r.n_tokens, tok + R);
        R += r.n_tokens;
        if (r.history != nullptr) pen_h = std::max(pen_h, r.history_len);
    }
    // the penalty histories, one row of pen_h per window row: a segment's rows as its window gave them, -1 in front (the
    // sampler reads only a row's last penalty_last_n); a window without penalties hands the sampler no buffer
    int32_t* const dh = (c & 1) != 0 && d_hist_b != nullptr ? d_hist_b : d_hist;   // each chain its own buffer
    if (pen_h > 0) {
        for (int i = 0; i < n; ++i) {
            const xolotl::model::DecodeRequest& r = reqs[i];
            const int hl = r.history != nullptr ? r.history_len : 0;
            for (int j = 0; j < r.n_tokens; ++j) {
                int32_t* row = hist_stage.data() + (size_t) (ss[i]->r0_ + j) * (size_t) pen_h;
                std::fill(row, row + (pen_h - hl), -1);
                if (hl > 0) std::copy(r.history + (size_t) j * hl, r.history + (size_t) (j + 1) * hl, row + (pen_h - hl));
            }
        }
        const xolotl::core::OnDevice on_h(hist_dev);
        if (xolotl::core::device_copy(dh, hist_stage.data(), (size_t) R * (size_t) pen_h * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            e = "batch: the penalty histories could not be staged";
            return false;
        }
    }
    ch.v0->set_batch_history(pen_h > 0 ? dh : nullptr, pen_h);
    if (!w.piped) {   // (a staged window rings no layer: it never reaches the host dispatch, and another thread may)
        drive.d.layers = 0;
        drive.d.experts = 0;
        drive.d.failed = false;
    }
    if (!finish_loan_return(!ver.loan_cpu_misses(R), e)) return false;
    w.n = n;
    w.R = R;
    w.w0 = Clock::now();
    if (!ch.v0->run_slot_segs_one(slots, lens, n, tok, pos, win_pool_fn, w.chain != 0 ? (void*) &split_drive_b : win_pool_user, ch.out, e)) {
        if ((!w.piped || !ch.v0->zero_doorbell()) && drive.d.failed && drive.d.fail) e = drive.d.fail;
        return false;
    }
    return true;
}

// The chain's tail: each stage after the card-0 one runs its window, one after the other, into the same picks.
bool Engine::slot_windows_s1(WinArgs& w, std::string& e) {
    bool ok = true;
    Chain& ch = chain(w.chain);
    for (xolotl::core::Verifier* v = ch.v0; ok && v->continues();) {
        xolotl::core::Verifier* nx = v->next_stage();
        ok = nx->run_slot_segs_one(w.slots, w.lens, w.n, w.tok, w.pos, win_pool_fn, v->next_user(), ch.out, e);
        v = nx;
    }
    const bool rang = !w.piped || !(ch.v0->zero_doorbell() && ch.v1->zero_doorbell());   // a piped window that rang the host
    if (!ok || (rang && drive.d.failed)) {
        if (rang && drive.d.failed && drive.d.fail) e = drive.d.fail;
        return false;
    }
    if (loan_return_.state.active()) ++loan_return_.windows;
    const int R = w.R;
    const int n = w.n;
    ch.rows = R;
    ch.segs = n;
    if (!w.piped) measure_link(w.chain);
    bt_run += std::chrono::duration<double, std::milli>(Clock::now() - w.w0).count();
    ++bt_windows;
    bt_rows += R;
    last_window_end_ = Clock::now();
    return true;
}

void Engine::measure_link(int c) {
    const std::vector<int32_t>& fg = drive.d.fetch_groups;
    xolotl::core::Verifier& cv = *chain(c).v0;
    if (o.reproducible || fg.empty() || chain(c).rows <= (cv.dm_rows() > 0 ? cv.dm_rows() : xolotl::kernels::kVerifyHostPlanRows)) return;   // only the host-planned windows copy inline
    std::vector<unsigned long long> st;
    if (!cv.link_stamps(st)) return;
    const auto& lay = xolotl::kernels::cpu::expert_layout();
    double bytes = 0.0, ns = 0.0;
    for (size_t l = 0; l < fg.size() && 2 * l + 1 < st.size(); ++l) {
        if (fg[l] <= 0 || st[2 * l] == 0 || st[2 * l + 1] <= st[2 * l]) continue;
        bytes += (double) fg[l] * (double) lay.blob_bytes((int64_t) l);
        ns += (double) (st[2 * l + 1] - st[2 * l]);
    }
    if (bytes < 24e6 || ns <= 0.0) return;   // a few blobs: the copy's launch is most of its time
    const double rate = bytes / ns;           // bytes a ns = GB/s
    link_gbps_ = link_n_ == 0 ? rate : link_gbps_ + 0.05 * (rate - link_gbps_);
    ++link_n_;
    drive.d.bus_gbps = link_gbps_;
}

// The last window's commit, when it ran beside the drafts, lands (once).
bool Engine::commit_settle(std::string& e) {
    return commit_settle(0, e) && commit_settle(1, e);
}

bool Engine::commit_settle(int c, std::string& e) {
    Chain& ch = chain(c);
    if (!ch.commit_open) return true;
    ch.commit_open = false;
    const Clock::time_point c0 = Clock::now();
    const bool ok = ch.v0->commit_slots_end(e);
    if (!ok && df_on) df_settle_failed_gen_ = dflash2.launch_gen();
    bt_commit += std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
    return ok;
}

bool Engine::window_parts(xolotl::core::WindowParts& p) const {
    // both chains' stages: the dedup guards against the two chains overlapping or a chain cycling (ver_same can be
    // its own next with split_same), so no Verifier is summed twice and a cycle stops the walk instead of looping
    const xolotl::core::Verifier* seen[16];
    int n_seen = 0;
    const auto add = [&](const xolotl::core::Verifier* v) {
        for (int i = 0; i < n_seen; ++i) {
            if (seen[i] == v) return false;
        }
        if (n_seen == 16) return false;
        seen[n_seen++] = v;
        p.gpu_wait_ms += v->ms_wait;
        p.cpu_offload_ms += v->ms_pool;
        p.host_ms += v->ms_host;
        p.launch_ms += v->ms_launch;
        return true;
    };
    for (const xolotl::core::Verifier* v = &ver; v != nullptr && add(v); v = v->next_stage()) {}
    for (const xolotl::core::Verifier* v = &ver_b; v != nullptr && add(v); v = v->next_stage()) {}
    // the side time is not the verifier chains' own: take it from the shared clock's side totals so the gap lines
    // show measured side time instead of 0
    const xolotl::core::window_clock::Totals w = xolotl::core::window_clock::read();
    p.side_gpu_wait_ms = (double) w.side_gpu_wait / 1e6;
    p.side_cpu_ms = (double) w.side_cpu / 1e6;
    return true;
}

}  // namespace xolotl::models::qwen4exp::serve
