#include "xolotl/core/device_copy.hpp"
#include "common.hpp"
#include "xolotl/core/spin_wait.hpp"
#include "xolotl/platform/compiler.hpp"

namespace xolotl::core {

using namespace mtp_detail;

bool MtpDrafter::draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                       float* probs, int* n_drafts) {
    if (dead_) { err = kDeadMsg; return false; }
    if (relay_src_ != nullptr && T >= 1 && T <= max_t_) {
        const OnDevice on_device(device_);
        if (cudaMemcpyAsync(own_R_, relay_src_, (size_t) T * (size_t) (g_->hc * g_->n_embd) * sizeof(float),
                            cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
            err = "mtp: relaying the window rows failed";
            return false;
        }
    }
    return draft_rows(T, tokens, p, a, drafts, err, probs, n_drafts);
}

bool MtpDrafter::draft_rows(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                            float* probs, int* n_drafts) {
    if (dead_) { err = kDeadMsg; return false; }
    const OnDevice on_device(device_);
    if (T < 1 || T > std::min(max_t_, xolotl::kernels::kVerifySegMaxT) || a < 0 || a >= T) {
        err = "mtp: draft arguments out of range";
        return false;
    }
    note_cells(p, p + T + max_t_ + 1);
    if (n_xcap_ > 0) {   // the window's committed picks (rows 0..a) may hold names the subset lacks
        for (int t = 0; t <= a; ++t) ctx_note(tokens[t]);
        ctx_flush(cs_);
    }
    const int max_steps = std::min(max_t_ - 1, max_drafts_);
    if (!tier2_.empty()) {   // every row for a while after a token only the added rows hold
        for (int t = 0; t < T; ++t)
            if (tokens[t] >= 0 && tokens[t] < (int32_t) tier2_.size() && tier2_[(size_t) tokens[t]]) tier2_recent_ = 32;
        tier_ = tier2_recent_ > 0 ? 1 : 0;
        if (tier2_recent_ > 0) --tier2_recent_;
    }
    // the chain in one graph (falls back to the graphs below for good if it cannot be built)
    const bool cond = !cond_off_ && max_steps > 1 && capture_cond(T, max_steps);
    if (!cond) {
        if (!capture_round(T, err)) return false;
        for (int j = 1; j < max_steps; ++j)
            if (!capture_step(j, err)) return false;
    }
    const Clock::time_point t0 = Clock::now();
    if (cs_busy_) {
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        cs_busy_ = false;
    }
    const int64_t NH = g_->n_head;
    auto put = [&](int row, int64_t cell) {
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = (int32_t) cell + rope_off();
    };
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        put(t, p + t);
    }
    put(2 * max_t_ - 1, p + a);   // p + a: draft 0's cell
    for (int j = 1; j < max_steps; ++j)
        put(max_t_ + j - 1, p + a + j);
    for (int j = 0; j < max_steps; ++j) ((volatile int32_t*) h_out_)[j] = -1;
    h_row_[0] = a;
    h_row_[1] = 0;
    // slot 2 is reserved: the row layout is fixed by the graphs that copy it
    const float cum_th = cum_th_ >= 0.0f ? cum_th_ : draft_cum_base();
    std::memcpy(&h_row_[3], &cum_th, sizeof(float));   // the window's threshold, read by the conditional graph
    std::memcpy(&h_row_[4], &rule_, sizeof(DraftRule));   // and the rule that replaces it when on
    h_row_[4 + kDraftRuleWords] = draft_cap_ > 0 ? draft_cap_ : 0;   // then the chain's draft cap (0: none)
    std::atomic_thread_fence(std::memory_order_seq_cst);

    SessionState* const pss = ple_ss_ ? ple_ss_ : ss_;
    const bool do_ple = pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr;
    int32_t ple_prev[2] = {do_ple ? pss->ple_prev[0] : 0, do_ple ? pss->ple_prev[1] : 0};
    auto prefetch_ple = [&](int32_t tok) {
        if (!do_ple || tok < 0) return;
        uint32_t rows16[xolotl::kernels::PLE_N_HEADS];
        xolotl::kernels::ngram_rows(&tok, ple_prev, 1, pss->ple.consts, rows16);
        ple_prev[0] = ple_prev[1];
        ple_prev[1] = tok;
        pss->ple.table->prefetch_rows(rows16);
    };

    int n = 0;
    if (max_steps > 0) {
        decode_gaps().mark(6);
        const cudaGraphExec_t first = cond ? cond_exec_[tier_][T] : round_exec_[tier_][T];
        decode_events().record(DecodeEvents::kDraftPre, cs_);
        if (cudaGraphLaunch(first, cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        decode_events().record(DecodeEvents::kDraftPost, cs_);
        (void) cudaStreamQuery(cs_);
        decode_gaps().mark(7);
        run_launch_hook();
        prefetch_ple(tokens[a]);
        if (async_) {   // fire-and-forget: the caller's stream waits on done_event(), the host reads nothing here
            chain_steps_ = 1;   // the first mapped id is available after done_event() for DMTP PLE prefetch
            cs_busy_ = true;   // the next round's staging syncs the stream first
        } else {
            auto wait_step = [&](int j) {
                uint32_t spins = 0;
                SpinWait spin;
                while (((volatile int32_t*) h_out_)[j] < 0) {
                    spin();
                    // the stream is the fallback when the graph ends without writing the step: query it more often
                    // once the wait yields, since each check then takes a scheduler round trip
                    if ((++spins & (spin.yielding() ? 63u : 1023u)) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) break;
                }
                xolotl::platform::load_fence();   // the token was seen: its probability is read after it
            };
            wait_step(0);
            // every draft arrived: the graph's kernels are done, only its skipped steps' conditional nodes remain
            bool arrived = cond && ((volatile int32_t*) h_out_)[0] >= 0;
            drafts[0] = ((volatile int32_t*) h_out_)[0];
            float pr[kMtpChainMax];
            float pj = ((volatile float*) h_prob_)[0];
            pr[0] = pj;
            if (probs) probs[0] = pj;
            n = 1;
            const float host_th = host_th_ >= 0.0f ? host_th_ : cum_th;
            const auto keep = [&](const float* q, int j) {
                return rule_.on > 0.5f ? draft_rule_keep(q, j, rule_) : draft_keep(DraftCumTable::Mtp, q, j, host_th);
            };
            const int lim = draft_cap_ > 0 ? std::min(max_steps, draft_cap_) : max_steps;   // the device stops there too
            chain_steps_ = lim;
            for (int j = 1; j < lim && keep(pr, j - 1); ++j) {
                if (!cond) {   // the conditional graph runs step j on the device by the same comparison
#ifdef XOLOTL_MTP_SLOT_CHECKS
                    // The preceding graph prepared the first step's hidden input. Capture it before the next graph
                    // can overwrite it so the planted cross-slot residual fault has an independent reference.
                    if (j == 1 && cur_ == probe_id_) {
                        probe_ok_ = cudaStreamSynchronize(cs_) == cudaSuccess &&
                                    cudaMemcpy(probe_ref_.data(), h2_, probe_ref_.size() * sizeof(float),
                                               cudaMemcpyDeviceToHost) == cudaSuccess;
                        if (!probe_ok_) { err = "mtp: reading the reference step input failed"; return false; }
                    }
#endif
                    if (cudaGraphLaunch(step_exec_[tier_][j], cs_) != cudaSuccess) {
                        cs_busy_ = true;
                        err = std::string("mtp draft step: ") + cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    (void) cudaStreamQuery(cs_);
                }
                prefetch_ple(drafts[j - 1]);
                wait_step(j);
                if (cond && ((volatile int32_t*) h_out_)[j] < 0) {   // the graph ended without it: the sync says why
                    arrived = false;
                    break;
                }
                drafts[j] = ((volatile int32_t*) h_out_)[j];
                pj = ((volatile float*) h_prob_)[j];
                pr[j] = pj;
                if (probs) probs[j] = pj;
                ++n;
            }
            // the last draft is a window row only when it passed the cutoff; a row nobody needs would make the window's
            // PLE collect wait for its SSD read
            if (keep(pr, n - 1)) prefetch_ple(drafts[n - 1]);
            // the skipped steps' nodes finish beside the next window; the profile stamps and the logits copy need the end
            const bool sync = !arrived || gstamp_ != nullptr || diag_ != nullptr;
            if (sync) {
                if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                    err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                cs_busy_ = false;
            } else {
                cs_busy_ = true;
            }
        }
        decode_gaps().mark(8);
    }
    run_launch_hook();   // no graph ran: the hook still runs, once
    for (int j = n; j < max_t_ - 1; ++j) { drafts[j] = 0; if (probs) probs[j] = 0.0f; }
    if (n_drafts) *n_drafts = n;
    decode_gaps().mark(9);
    if (gstamp_ != nullptr && !async_) {   // --profile: the GPU's idle time before the round and the draft's span
        unsigned long long st[2] = {0, 0};
        xolotl::core::device_copy(st, gstamp_, 16, cudaMemcpyDeviceToHost);
        DecodeGaps& dg = decode_gaps();
        if (dg.verify_end != 0 && st[0] > dg.verify_end && st[1] > st[0]) {
            dg.v2d += (double) (st[0] - dg.verify_end);
            dg.draft_gpu += (double) (st[1] - st[0]);
            ++dg.n_v2d;
        }
        dg.draft_end = st[1];
    }
    decode_gaps().mark(10);
    adapt_experts();
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

void MtpDrafter::adapt_experts() {
    if (mtp_vram_slots_ <= 0 || !experts_host_ || !expert_ptrs_ || !h_ehits_) return;
    const bool warm = rounds < 20;
    if (!warm && (rounds & 3) != 0) return;
    const int ne = (int) h_eptr_.size();
    for (int e = 0; e < ne; ++e) {
        const uint32_t cur = ((volatile uint32_t*) h_ehits_)[e];
        const uint32_t d = cur - prev_ehits_[(size_t) e];
        prev_ehits_[(size_t) e] = cur;
        mtp_score_[(size_t) e] = mtp_score_[(size_t) e] * 0.90f + (float) d;
    }
    const int max_swaps = warm ? 4 : 2;
    const uint64_t blob = xolotl::kernels::cpu::q2_blob_bytes(g_->n_embd, g_->n_ff);
    int swapped = 0;
    for (int sw = 0; sw < max_swaps; ++sw) {
        int best_in = -1;
        float best_s = 0.0f;
        for (int e = 0; e < ne; ++e) {
            if (mtp_slot_of_[(size_t) e] >= 0) continue;
            if (mtp_score_[(size_t) e] > best_s) { best_s = mtp_score_[(size_t) e]; best_in = e; }
        }
        if (best_in < 0 || best_s <= 0.0f) break;
        int worst_slot = -1;
        float worst_s = 1e30f;
        for (int s = 0; s < mtp_vram_slots_; ++s) {
            const int oe = mtp_slot_exp_[(size_t) s];
            if (mtp_score_[(size_t) oe] < worst_s) { worst_s = mtp_score_[(size_t) oe]; worst_slot = s; }
        }
        if (worst_slot < 0) break;
        if (worst_s > 0.0f && best_s < worst_s * 1.25f + 0.5f) break;
        const int out = mtp_slot_exp_[(size_t) worst_slot];
        h_eptr_[(size_t) out] = (unsigned long long) (experts_host_dev_ + (uint64_t) out * blob);
        mtp_slot_of_[(size_t) out] = -1;
        cudaMemcpyAsync(experts_ + (size_t) worst_slot * blob, experts_host_ + (size_t) best_in * blob,
                        (size_t) blob, cudaMemcpyHostToDevice, cs_);
        h_eptr_[(size_t) best_in] = (unsigned long long) (experts_ + (size_t) worst_slot * blob);
        mtp_slot_of_[(size_t) best_in] = worst_slot;
        mtp_slot_exp_[(size_t) worst_slot] = best_in;
        ++swapped;
    }
    if (swapped > 0) {
        cudaMemcpyAsync(expert_ptrs_, h_eptr_.data(), h_eptr_.size() * sizeof(unsigned long long),
                        cudaMemcpyHostToDevice, cs_);
    }
}

// The drafts the device made past the ones draft() waited for: its conditional graph runs the chain on while the host
// does other work.  Those that have arrived are taken; the host never waits here, because a window on this card may be
// holding its SMs until the host serves its rings, and the chain's kernels would wait behind it.
cudaEvent_t MtpDrafter::done_event() {
    if (dead_) return nullptr;
    const OnDevice on_device(device_);
    if (ev_done_ == nullptr && cudaEventCreateWithFlags(&ev_done_, cudaEventDisableTiming) != cudaSuccess) return nullptr;
    cudaEventRecord(ev_done_, cs_);
    return ev_done_;
}

int MtpDrafter::draft_more(int have, int32_t* drafts, float* probs) {
    if (dead_) return have;
    int n = have;
    for (; n < chain_steps_ && n < kMtpChainMax; ++n) {
        if (((volatile int32_t*) h_out_)[n] < 0) break;
        xolotl::platform::load_fence();
        drafts[n] = ((volatile int32_t*) h_out_)[n];
        if (probs) probs[n] = ((volatile float*) h_prob_)[n];
    }
    return n;
}

bool MtpDrafter::stage_rows(const float* R_rows, int n, const float** staged, std::string& err) {
    if (dead_) { err = kDeadMsg; return false; }
    *staged = R_rows;
    if (relay_ == nullptr) return true;
    if (n < 1 || n > kRelayRows) { err = "mtp: staging rows out of range"; return false; }
    const OnDevice on_device(device_);
    if (cudaMemcpyAsync(relay_, R_rows, (size_t) n * (size_t) (g_->hc * g_->n_embd) * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
        cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "mtp: staging the window rows failed";
        return false;
    }
    *staged = relay_;
    return true;
}

bool MtpDrafter::draft_from(const float* R_rows, int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts,
                            std::string& err, float* probs, int* n_drafts) {
    if (dead_) { err = kDeadMsg; return false; }
    if (R_rows != window_R_) {
        const OnDevice on_device(device_);
        if (cudaMemcpyAsync((void*) window_R_, R_rows, (size_t) T * (size_t) (g_->hc * g_->n_embd) * sizeof(float),
                            cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
            err = "mtp: staging the window rows failed";
            return false;
        }
    }
    return draft_rows(T, tokens, p, a, drafts, err, probs, n_drafts);
}

}  // namespace xolotl::core
