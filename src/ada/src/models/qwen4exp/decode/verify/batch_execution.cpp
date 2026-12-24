#include "common.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "xolotl/core/device_copy.hpp"
#include "xolotl/core/load_progress.hpp"
#include "xolotl/models/qwen4exp/decode/dflash2.hpp"
#include "xolotl/models/qwen4exp/decode/verify.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/platform/compiler.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/kernels/gdn_window.hpp"
#include "xolotl/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/models/qwen4exp/kernels/ngram.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa.hpp"
#include "xolotl/kernels/sampler.hpp"
#include "xolotl/core/progress.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include "xolotl/kernels/wait_abort.hpp"
#include "xolotl/models/qwen4exp/kernels/dec_moe.hpp"
#include "xolotl/log.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <string>

namespace xolotl::core {
using namespace verify_detail;

uint64_t Verifier::batch_graph_charge() const {
    const auto count = std::count_if(exec_bm_.begin(), exec_bm_.end(), [](const auto& entry) { return entry.second != nullptr; });
    return (uint64_t) count * kBatchGraphBytes;
}

bool Verifier::stage_batch(const int* slots, const int* lens, int S, const int32_t* tokens, const int64_t* pos0,
                           std::string& err) {
    using namespace xolotl::kernels;
    if (!commit_flush(err)) return false;
    if (early_) { err = "verify: commit_early committed a window the session never kept"; return false; }
    int R = 0;
    for (int s = 0; s < S; ++s) R += lens != nullptr ? lens[s] : 1;
    if (S < 1 || S > max_t_ || R < S || R > max_t_) {
        err = "verify: batch rows out of range (init_slots)";
        return false;
    }
    for (int s = 0; s < S; ++s) {
        bool dup = false;
        for (int u = 0; u < s; ++u) dup = dup || slots[u] == slots[s];
        if (slots[s] < 0 || slots[s] >= (int) slots_.size() || dup || (lens != nullptr && lens[s] < 1)) {
            err = "verify: a batch segment's slot is out of range or twice, or its length is empty";
            return false;
        }
    }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU; restart the engine"; return false; }
    if (xolotl::kernels::wait_abort_code() != 0) { err = "verify: a device wait timed out in an earlier window; restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    for (int s = 0; s < S; ++s)
        if (pos0[s] < 0 || pos0[s] + (lens != nullptr ? lens[s] : 1) > slots_[(size_t) slots[s]]->max_cells) {
            err = "verify: slot " + std::to_string(slots[s]) + " runs past its context";
            return false;
        }
    // a row count's graphs are captured by its first window, with room made for them first (they are never warmed). The
    // room can send experts out of the cache, which turns the window from the zero-doorbell graph to the doorbell one: the
    // graph is chosen again after it, the doorbell graph's room made in turn, and the choice made last (#1566)
    const auto room_for = [&] {
        if (!refresh_ar(err)) return false;
        const int rb = batch_graph_rows(R);
        if (!graph_room || (exec_bm_[bkey(rb)] != nullptr && commit_bm_[rb] != nullptr && commit_gm_[rb] != nullptr)) return true;
        if (graph_room(kBatchGraphBytes, err)) return true;
        err.clear();   // the cache cannot give more: a row count that has not run lately gives up its graphs instead
        return evict_batch_graph(rb);
    };
    if (!room_for() || !room_for()) return false;
    if (!refresh_ar(err)) return false;
    const int Rb = batch_graph_rows(R);
    if (!capture_batch(Rb, err) || !capture_commit_batch(Rb, err)) return false;
    bm_used_[Rb] = ++bm_tick_;
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    const int64_t CB = 2 + max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const bool do_ple = ss_->ple.ready() && ple_stage();
    uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];   // (not `rows`: that is the slots of the window's rows)
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < kQsaSegMaxRows + kVerifyMaxT; ++t) h_qseg_[t] = QsaSeg{-1, 0, 0, 0};   // unused until set
    for (int sg = 0, r0 = 0; sg < S; ++sg) {
        const int n = lens != nullptr ? lens[sg] : 1;
        const SessionState& sx = *slots_[(size_t) slots[sg]];
        int32_t prev[2] = {sx.ple_prev[0], sx.ple_prev[1]};
        h_qseg_[kQsaSegMaxRows + sg] = QsaSeg{slots[sg], r0, n, 0};
        int32_t* c = h_commitb_ + (size_t) slots[sg] * CB;   // the commit's rows, all kept until commit_slots says less
        c[0] = n;
        c[1] = n - 1;
        for (int64_t j = 0; j < CB - 2; ++j) c[2 + j] = j < n ? (int32_t) (pos0[sg] + j) : -1;
        for (int j = 0; j < n; ++j) {
            const int t = r0 + j;
            const int64_t pos = pos0[sg] + j;
            h_tok_[t] = tokens[t];
            qsa_step_fill(h_step_ + t * kStepCount, pos, s);
            const int32_t rope_pos = (int32_t) pos + ((size_t) slots[sg] < slot_rope_off_.size() ? slot_rope_off_[(size_t) slots[sg]] : 0);
            for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = rope_pos;
            for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = rope_pos;
            for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = rope_pos;
            if (do_ple) {
                ngram_rows(&tokens[t], prev, 1, ss_->ple.consts, ple_rows + t * PLE_N_HEADS);
                prev[0] = prev[1];
                prev[1] = tokens[t];
            }
            h_qseg_[t] = QsaSeg{slots[sg], r0, n, 0};
            SegRow& e = h_segb_[t];   // the state of layer 0 of the slot's session
            e.gdn = (float*) ((uintptr_t) sx.gdn_state - (uintptr_t) sx.gdn_ord0 * gdn_floats * sizeof(float));
            e.row0 = r0; e.j = j; e.n = n; e.n_keep = n; e.slot = slots[sg]; e.pos = (int32_t) pos;
            e.tree_parent = nullptr;   // a chain, not a tree
            last_rows_[t] = slots[sg];
            last_tokens_[t] = tokens[t];
            last_pos_b_[t] = pos;
        }
        h_segf_[sg] = h_segb_[r0];   // the segment's first row (n_keep: commit_slots_begin sets it)
        last_seg_slot_[sg] = slots[sg];
        last_seg_len_[sg] = n;
        r0 += n;
    }
    for (int t = R; t < Rb; ++t) {   // masked padding rows: valid token/pos for dense/MoE, slot -1 so GDN/QSA/PLE skip them
        h_tok_[t] = 0;
        int32_t* st = h_step_ + t * kStepCount;
        st[kStepPos] = 0;
        st[kStepNKv] = 0;
        st[kStepNBid] = -1;
        st[kStepWidth] = 0;
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = 0;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = 0;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = 0;
        h_segb_[t] = SegRow{};
        h_segb_[t].j = 1;
        h_segb_[t].slot = -1;
    }
    for (int sg = S; sg < segf_cap_; ++sg) { h_segf_[sg] = SegRow{}; h_segf_[sg].j = 1; }   // no segment: its blocks exit
    ple_defer_n_ = 0;
    if (do_ple && Rb > R) std::fill(h_ple_ + (size_t) R * (size_t) g.n_embd, h_ple_ + (size_t) Rb * (size_t) g.n_embd, 0.0f);
    if (do_ple && ar_on() && lb_ == 0) {   // gathered once the graph is launched (run_slot_segs)
        ple_defer_keys_.assign(ple_rows, ple_rows + (size_t) R * PLE_N_HEADS);
        ple_defer_n_ = (size_t) R;
    } else if (do_ple && !ss_->ple.table->gather_batch(ple_rows, (size_t) R, h_ple_, err)) return false;
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = R;
    last_cap_ = Rb;
    in_place_run_ = -1;
    last_nseg_ = S;
    last_batch_ = true;
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::run_slot_segs_one(const int* rows, const int* lens, int S, const int32_t* tokens, const int64_t* pos,
                                 PoolMultiFn pool, void* user, int32_t* out, std::string& err) {
    using namespace xolotl::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    if (gs_live_ && !gs_move(false, err)) return false;
    gs_split_ = false;
    if (!stage_batch(rows, lens, S, tokens, pos, err)) return false;
    const int R = last_t_;   // the window's rows
    const bool dm = tail_on() && batch_dm_ && R <= dm_rows_;
    if (dm && !dm_begin(err, nullptr)) return false;
    order_after_commit();
    set_head_keep(0);   // the slots sample with their own parameters: every row exact
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    const Clock::time_point run0 = Clock::now();
    const cudaError_t le = cudaGraphLaunch(exec_bm_[bkey(last_cap_)], cs_);
    if (le != cudaSuccess) {
        if (dm) { release_gpu_waits(5000); (void) peer_released(); }
        err = std::string("verify: batch launch: ") + cudaGetErrorString(le);
        return false;
    }
    (void) cudaStreamQuery(cs_);
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int64_t steps = ar_on() ? 0 : le_ - lb_;   // the zero-doorbell graph rings no layer
    if (ple_defer_n_ > 0) {   // the GPU runs the window's head while the rows are gathered; the graph waits for the hand-off
        const size_t n = ple_defer_n_;
        ple_defer_n_ = 0;
        if (!ss_->ple.table->gather_batch(ple_defer_keys_.data(), n, h_ple_, err)) {
            ar_handoff();   // the window runs on stale rows and is discarded with the error
            (void) cudaStreamSynchronize(cs_);
            return false;
        }
    }
    if (ar_on()) ar_handoff();
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = lb_ + k;
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify batch: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            xolotl::platform::cpu_relax();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    const bool drained = release_gpu_waits(5000);
                    err = "verify batch: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")" +
                          released_note(drained) + peer_released();
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000)) +
                      peer_released();
                return false;
            }
        }
        xolotl::platform::load_fence();   // the ring was seen: what it covers is read after it
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot();
        progress_at("verify batch: the CPU experts of layer", l);
        if (dm) {   // the ring's own rows and tiers: the pool computes the CPU's entries only
            const xolotl::kernels::DmRing& Rg = dm_->h_ring[k];
            sink_.ext_kind = Rg.kind;
            if (pool != nullptr) pool(user, dm_->h_x + (size_t) k * dm_->x_stride, Rg.ids, R, ss_->k, h_ymiss_, l);
            sink_.ext_kind = nullptr;
        } else if (pool != nullptr) pool(user, h_x_, h_ids_, R, ss_->k, h_ymiss_, l);
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        xolotl::platform::store_fence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        *flag = want;
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    // the sampling is queued behind the window's graph before the host waits for it: the picks' launches overlap the graph's
    // tail instead of following its wait (the stream orders them; a window that fails is discarded whole, its picks with it)
    const bool tail_sample = le_ >= g.n_layers;
    if (tail_sample && !sample_rows(R, err, false)) return false;
    progress_at("verify batch: waiting for the GPU to finish the window", R);
    const cudaError_t se = cudaStreamSynchronize(cs_);
    ms_stage_run += ms_since(run0);
    const bool dm_ok = !dm || dm_end(err);
    if (!window_intact(err) || !dm_ok) return false;
    if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
    if (!xolotl::core::cuda_drain_error("the batch window's end")) {
        err = "verify batch: an error latched at the window's end";
        return false;
    }
    if (!ar_plan_intact(err)) return false;
    if (prof_on_) collect_profile();
    ++windows;
    if (le_ >= g.n_layers) {
        for (int t = 0; t < R; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
        if (phase_.enabled) phase_.observe(reinterpret_cast<const int32_t*>(out), R);
        progress_at("decode");
        progress_beat();
    }
    return true;
}

bool Verifier::run_slot_segs(const int* rows, const int* lens, int S, const int32_t* tokens, const int64_t* pos,
                             PoolMultiFn pool, void* user, int32_t* out, std::string& err) {
    if (!run_slot_segs_one(rows, lens, S, tokens, pos, pool, user, out, err)) return false;
    return le_ >= g_->n_layers || next_ == nullptr || next_->run_slot_segs(rows, lens, S, tokens, pos, pool, next_user_, out, err);
}

bool Verifier::commit_slots(const int* n_keep, std::string& err) {
    return commit_slots_begin(n_keep, err) && commit_slots_end(err);
}

bool Verifier::commit_slots_begin(const int* n_keep, std::string& err) {
    if (!commit_flush(err)) return false;
    const OnDevice on_device(device_);
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    commit_t0_ = Clock::now();
    const int64_t CB = 2 + max_t_;
    if (n_keep != nullptr) {
        for (int sg = 0; sg < last_nseg_; ++sg)
            if (n_keep[sg] < 1 || n_keep[sg] > last_seg_len_[sg]) { err = "verify: commit count out of range"; return false; }
        for (int sg = 0, r0 = 0; sg < last_nseg_; r0 += last_seg_len_[sg], ++sg) {
            const int k = n_keep[sg], n = last_seg_len_[sg];
            for (int j = 0; j < n; ++j) h_segb_[r0 + j].n_keep = k;
            h_segf_[sg].n_keep = k;
            int32_t* c = h_commitb_ + (size_t) last_seg_slot_[sg] * CB;
            c[0] = k;
            c[1] = k - 1;
            for (int j = k; j < n; ++j) c[2 + j] = -1;
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    order_after_commit();
    // the tables, indexer and PLE commits go out on the window's stream, so the drafts behind them wait only for these;
    // the GDN commit follows on the commit stream and runs beside the drafts (commit_slots_end joins it)
    const cudaError_t le = cudaGraphLaunch(commit_bm_[last_cap_], cs_);
    if (le != cudaSuccess) { err = std::string("verify: batch commit launch: ") + cudaGetErrorString(le); return false; }
    if (cudaEventRecord(ev_commit_go_, cs_) != cudaSuccess || cudaStreamWaitEvent(cm_, ev_commit_go_, 0) != cudaSuccess) {
        err = std::string("verify: batch GDN commit fork: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const cudaError_t ge = cudaGraphLaunch(commit_gm_[last_cap_], cm_);
    if (ge != cudaSuccess) { err = std::string("verify: batch GDN commit launch: ") + cudaGetErrorString(ge); return false; }
    if (cudaEventRecord(commit_done_, cm_) != cudaSuccess) { err = "verify: batch GDN commit event failed"; return false; }
    commit_pending_ = true;
    // (the PLE history the commit leaves is known from the tokens: it advances now, the graph runs beside the caller)
    if (ple_stage())
        for (int sg = 0, r0 = 0; sg < last_nseg_; r0 += last_seg_len_[sg], ++sg) {
            SessionState& sx = *slots_[(size_t) last_seg_slot_[sg]];
            const int k = n_keep != nullptr ? n_keep[sg] : last_seg_len_[sg];
            for (int j = 0; j < k; ++j) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = last_tokens_[r0 + j];
            }
        }
    commit_next_keep_.assign(n_keep != nullptr ? n_keep : nullptr, n_keep != nullptr ? n_keep + last_nseg_ : nullptr);
    return true;
}

bool Verifier::commit_slots_end(std::string& err) {
    const OnDevice on_device(device_);
    commit_pending_ = false;
    if (cudaStreamWaitEvent(cs_, commit_done_, 0) != cudaSuccess) { err = "verify: batch commit join failed"; return false; }
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (se != cudaSuccess) { err = std::string("verify: batch commit: ") + cudaGetErrorString(se); return false; }
    ms_commit += ms_since(commit_t0_);
    return next_ == nullptr || next_->commit_slots(commit_next_keep_.empty() ? nullptr : commit_next_keep_.data(), err);
}

bool Verifier::sample_rows(int S, std::string& err, bool sync) {
    // one launch for the sampled rows: each row its own slot's params and position, as its one-row call had
    std::vector<xolotl::kernels::SamplerParams> rows((size_t) S);
    bool any = false, pen_any = false, exact = false;
    for (int t = 0; t < S; ++t) {
        xolotl::kernels::SamplerParams sp = slot_sp_[(size_t) last_rows_[t]];
        exact = exact || needs_exact_head(sp, (int) n_vocab_, !sp.greedy && sp.temperature > 0.0f);

        bind_batch_drawn_row(sp, t, h_segb_[t].j, h_segb_[t].n, tok_);
        if (phase_.active()) { sp.temperature = phase_.think_temperature; sp.greedy = false; }

        const bool pen = bh_d_ != nullptr && sp.penalty_last_n > 0;
        sp.counter = (uint64_t) last_pos_b_[t];   // Philox(seed, position): the solo window's draw for this position
        if (!pen) sp.penalty_last_n = 0;
        pen_any = pen_any || pen;
        rows[(size_t) t] = sp;
    }
    if (exact && !exact_head_rows(S, err)) return false;
    const bool batched = xolotl::kernels::sample_rows_supported(rows.data(), S, (int) n_vocab_, cs_);
    if (batched) {
        xolotl::kernels::sample_rows_sorted(head_logits_, S, (int) n_vocab_, pen_any ? bh_d_ : nullptr,
                                            pen_any ? bh_len_ : 0, rows.data(), m_out_, cs_);
        any = true;
    }
    for (int t = 0; t < S; ++t) {
        const xolotl::kernels::SamplerParams& sp = rows[(size_t) t];
        const bool pen = sp.penalty_last_n > 0;
        const bool greedy = sp.greedy || sp.temperature <= 0.0f;
        if (greedy && !pen && sp.logit_bias == nullptr) continue;   // the recorded greedy pick stands
        if (batched && !greedy) continue;
        xolotl::kernels::sample_tokens(head_logits_ + (size_t) t * (size_t) n_vocab_, 1, (int) n_vocab_,
                                       pen ? bh_d_ + (size_t) t * (size_t) bh_len_ : nullptr, pen ? bh_len_ : 0, sp,
                                       m_out_ + t, cs_);
        any = true;
    }
    if (any && sync && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "verify batch: the row sampling failed"; return false; }
    return true;
}

}  // namespace xolotl::core
