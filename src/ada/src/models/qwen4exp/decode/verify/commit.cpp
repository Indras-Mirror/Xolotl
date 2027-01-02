#include "common.hpp"
#include "expert_plan.hpp"
#include "xolotl/models/qwen4exp/decode/verify.hpp"
#include "xolotl/core/diag.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/platform/compiler.hpp"
#include "xolotl/kernels/elementwise.hpp"
#include "xolotl/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/models/qwen4exp/kernels/ngram.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include <algorithm>
#include <atomic>
#include <exception>
#include <string>

namespace xolotl::core {
using namespace verify_detail;

namespace verify_detail {
bool g_commit_async = false;   // see Verifier::set_commit_async
}

xolotl::kernels::GdnCommitLayers Verifier::commit_gdn_layer(int64_t gdn_index) const {
    using namespace xolotl::kernels;
    const ModelGeometry& g = *g_;
    const SessionState& ss = *ss_;
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    GdnCommitLayers ga;
    ga.state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
    ga.h = h_L_ + (size_t) gdn_index * MT * C; ga.qkv = qkv_L_ + (size_t) gdn_index * MT * C;
    ga.gate = gate_L_ + (size_t) gdn_index * MT * HV; ga.beta = beta_L_ + (size_t) gdn_index * MT * HV;
    ga.state_stride = gdn_floats; ga.h_stride = (size_t) MT * C; ga.gb_stride = (size_t) MT * HV;
    ga.C = (int) C; ga.h_k = (int) g.ssm_k_heads; ga.h_v = (int) HV; ga.n_keep = commit_;
    ga.in_place = commit_ + 2 + MT + gdn_index;
    ga.n_layers = 1;
    return ga;
}

// the stage's GDN layers from its first (only that one when the later ones are lazy)
xolotl::kernels::GdnCommitLayers Verifier::commit_gdn_args() const {
    const ModelGeometry& g = *g_;
    int64_t gdn_index = 0;
    for (int64_t l = 0; l < lb_; ++l) gdn_index += is_qsa_layer(g, l) ? 0 : 1;
    xolotl::kernels::GdnCommitLayers ga = commit_gdn_layer(gdn_index);
    ga.n_layers = 0;
    for (int64_t l = lb_; l < le_; ++l) ga.n_layers += is_qsa_layer(g, l) ? 0 : 1;
    if (lazy_on()) ga.n_layers = std::min(ga.n_layers, 1);
    return ga;
}

bool Verifier::finisher_on() const {
    return g_commit_async && next_ == nullptr && lb_ == 0 && le_ >= g_->n_layers && commit_ctl_ != nullptr &&
           fin_blocks_ > 0;
}

bool Verifier::lazy_on() const {
    return finisher_on() && !prof_on_ && tail_on() && gs_nk0_ == 0 && lz_s_ != nullptr;
}

// one request's window on the one card that holds every layer; newer cards start the next kernel's loads by themselves.
// With experts out of VRAM too: what gdn_commit_lazy reads ahead it reads only while a layer's combine waits for the CPU,
// and with nearly every expert on the card hardly any does.  --exp read_ahead=0: off, 1: only with every expert in VRAM
bool Verifier::read_ahead_on() const {
    static const int mode = (int) xolotl::core::exp_flag("read_ahead", 2);
    return XOLOTL_CUDA_CC < 90 && (ar_on() ? mode >= 1 : tail_on() && mode >= 2) && !g_->dense() && !batch_rec_ && !prof_on_ &&
           alone() && ra_s_ != nullptr;
}

bool Verifier::settle_commit(std::string& err) {
    if (!wait_commit(err)) return false;   // the commit's graph and its lazy layers, in the form they were launched in
    if (!finisher_on()) return true;       // (no window claims from the epoch's counters)
    const OnDevice on_device(device_);
    try {
        // the finisher a window of the same graphs would have started with: nothing is left to claim, it marks the epoch
        xolotl::kernels::gdn_commit_finish(commit_gdn_args(), commit_ctl_, cs_, fin_blocks_);
    } catch (const std::exception& e) {
        err = std::string("verify: settling the commit: ") + e.what();
        return false;
    }
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (se != cudaSuccess) { err = std::string("verify: settling the commit: ") + cudaGetErrorString(se); return false; }
    // the epoch's begin kernel left the lazy claims at zero when its commit took every layer itself
    if (!xolotl::kernels::gdn_commit_lazy_none(commit_ctl_)) { err = "verify: settling the commit: the lazy claims"; return false; }
    return true;
}

// the stage's GDN layers after its first, the lazy ones
xolotl::kernels::GdnCommitLayers Verifier::commit_gdn_lazy_args() const {
    const ModelGeometry& g = *g_;
    int64_t gdn_index = 0, n = 0;
    for (int64_t l = 0; l < lb_; ++l) gdn_index += is_qsa_layer(g, l) ? 0 : 1;
    for (int64_t l = lb_; l < le_; ++l) n += is_qsa_layer(g, l) ? 0 : 1;
    xolotl::kernels::GdnCommitLayers ga = commit_gdn_layer(gdn_index + 1);
    ga.n_layers = (int) std::max<int64_t>(n - 1, 0);
    return ga;
}

// every lazy layer the last commit still owes, on the commit's stream (what a window already took is done)
void Verifier::apply_lazy() {
    if (!lz_pending_) return;
    lz_pending_ = false;
    const xolotl::kernels::GdnCommitLayers la = commit_gdn_lazy_args();
    xolotl::kernels::gdn_commit_lazy(la, commit_ctl_, la.n_layers, nullptr, 0, cm_, fin_blocks_);
    cudaEventRecord(commit_done_, cm_);
    commit_pending_ = true;
}

bool Verifier::commit_begun() const {
    const Clock::time_point t0 = Clock::now();
    while (*(volatile uint32_t*) h_pend_ != commit_epoch_) {
        if (ms_since(t0) > 0.5) return false;
    }
    return true;
}

void Verifier::order_after_commit(bool solo) {
    if (!solo) apply_lazy();
    if (commit_pending_) cudaStreamWaitEvent(cs_, commit_done_, 0);
}

// The commit on its own stream: the epoch's counters, the indexer and PLE commits, then the GDN items from `kCommitBlocks`
// blocks that claim them one at a time (the next window's finisher claims what is left).
bool Verifier::capture_commit(std::string& err) {
    cudaGraphExec_t& exec_c = commit_exec_[lazy_on() ? 1 : 0];
    bool& stale_c = stale_commit_[lazy_on() ? 1 : 0];
    if (exec_c != nullptr && !stale_c) return true;
    using namespace xolotl::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t ID = g.idx_key_dim, MT = max_t_;
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * ple_hc_dim();
    if (cudaStreamBeginCapture(cm_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        if (prof_on_) gpu_stamp(prof_, (int) (g.n_layers * kProfPer + 3), cm_);
        const int64_t nG = g.n_gdn_layers();
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT + nG, cm_);
        gdn_commit_begin(commit_ctl_, m_commit_ + 2 + MT + nG, m_pend_, cm_);
        int64_t qsa_index = 0;
        for (int64_t l = 0; l < lb_; ++l) qsa_index += is_qsa_layer(g, l) ? 1 : 0;
        {   // every QSA layer's indexer appends in one launch, every GDN layer's replay in another
            const GdnCommitLayers ga = commit_gdn_args();
            QsaCommitLayers qa;
            qa.pos = commit_ + 2; qa.epsilon = EPS; qa.n_tok = (int) MT;
            // the kept rows rotate as the window's appends did (pos_ holds them until the next window, after this graph)
            qa.rope_pos = pos_ + MT * g.n_head; qa.rope_stride = (int) g.n_head_kv;
            for (int64_t l = lb_; l < le_ && ok; ++l) {
                if (!is_qsa_layer(g, l)) continue;
                const LayerView v(*wt_, l);
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn || qa.n_layers >= kQsaCommitMaxLayers) { ok = false; break; }
                const QsaState& st = ss.qsa_states[qsa_index + qa.n_layers];
                QsaCommitLayer& q = qa.layer[qa.n_layers++];
                q.raw = idx_raw_L_ + (size_t) ((qsa_index + qa.n_layers - 1) * MT) * ID;
                q.tail_snap = tail_snap_ + (size_t) (qsa_index + qa.n_layers - 1) * TS;
                q.gamma = (const float*) wikn->data;
                q.tail = st.idx_tail; q.dead = st.idx_dead; q.pooled = st.idx_pooled; q.block_pos = st.idx_block_pos;
                q.max_cells = (int) st.max_cells; q.pooled_stride = (int) st.idx_pooled_stride;
            }
            if (ok) native_qsa_indexer_commit_layers(qa, s, rope_scaling(), cm_);
            if (ok && ss.ple.ready() && ple_stage()) copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cm_);
            if (ok) gdn_commit_layers_dyn(ga, commit_ctl_, cm_, kCommitBlocks);
        }
        if (prof_on_) gpu_stamp(prof_, (int) (g.n_layers * kProfPer + 4), cm_);
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cm_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess || !place_graph(exec_c, stale_c, graph, 0)) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphDestroy(graph);
    return true;
}

void Verifier::set_commit_async(bool on) { g_commit_async = on; }

// a one-row solo window keeps its row, and the window already wrote what the commit graph would: every GDN layer's
// state and conv history in place (the mid chain), the indexer appends (on the live tail, as the commit's restore and
// re-append would) and the PLE history (the window's last row)
bool Verifier::commit_in_window() const {
    const ModelGeometry& g = *g_;
    if (last_t_ != 1 || last_batch_ || in_place_run_ < 0 || lazy_on() || gs_split_ || gs_commit_pending_) return false;
    const std::vector<uint8_t>& ip = in_place_[in_place_run_];
    int64_t gi = 0;
    for (int64_t l = 0; l < lb_; ++l) gi += is_qsa_layer(g, l) ? 0 : 1;
    for (int64_t l = lb_; l < le_; ++l) {
        if (is_qsa_layer(g, l)) continue;
        if ((size_t) gi >= ip.size() || ip[(size_t) gi] == 0) return false;
        ++gi;
    }
    return true;
}

void Verifier::stage_commit(int n_keep) {
    const int64_t nG = g_->n_gdn_layers();
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    for (int64_t i = 0; i < nG; ++i)
        h_commit_[2 + max_t_ + i] = in_place_run_ >= 0 && (size_t) i < in_place_[in_place_run_].size() ? in_place_[in_place_run_][(size_t) i] : 0;
    if (++commit_epoch_ == 0) ++commit_epoch_;
    h_commit_[2 + max_t_ + nG] = (int32_t) commit_epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

bool Verifier::commit_defer(int n_keep, std::string& err) {
    if (!commit_flush(err) || !commit(n_keep, err, 2)) return false;
    commit_deferred_ = n_keep;
    // the commit follows the window, not the drafts queued behind it on cs_: its graph runs beside them
    if (cudaEventRecord(ev_commit_go_, cs_) != cudaSuccess) { err = "verify: commit event failed"; return false; }
    go_recorded_ = true;
    return true;
}

bool Verifier::commit_flush(std::string& err) {
    if (commit_deferred_ == 0) return true;
    const int n_keep = commit_deferred_;
    commit_deferred_ = 0;
    return commit(n_keep, err, 1);
}

bool Verifier::commit_early(std::string& err) {
    static const bool on = xolotl::core::exp_flag("commit_early", 0) != 0;
    // the previous epoch's graph has read h_commit_ once its begin kernel ran (h_pend_)
    if (!on || early_ || last_batch_ || last_t_ != 1 || next_ != nullptr || !g_commit_async || gs_split_ ||
        commit_deferred_ != 0 || commit_exec_[lazy_on() ? 1 : 0] == nullptr || !commit_begun())
        return true;
    if (!commit(1, err, 1)) return false;
    early_ = true;
    return true;
}

bool Verifier::commit(int n_keep, std::string& err, int parts) {
    if (!commit_flush(err)) return false;
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    const bool go_recorded = go_recorded_ && (parts & 1);
    if (parts & 1) go_recorded_ = false;
    if (early_ && (parts & 1)) {   // the device side went out behind the window (commit_early)
        early_ = false;
        if (n_keep != 1) { err = "verify: a one-row window keeps its row"; return false; }
        parts &= ~1;
    }
    const Clock::time_point t0 = Clock::now();
    if ((parts & 1) && commit_in_window()) {   // no commit graph and no epoch: the next window's finisher returns at once
        if (!g_commit_async || next_ != nullptr) {
            const cudaError_t se = cudaStreamSynchronize(cs_);
            if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
        } else {
            const cudaError_t re = cudaEventRecord(commit_done_, cs_);
            if (re != cudaSuccess) { err = std::string("verify: commit event: ") + cudaGetErrorString(re); return false; }
            commit_pending_ = true;
        }
        decode_gaps().mark(4);
    } else if (parts & 1) {
        if (gs_commit_pending_) {
            const OnDevice on(gs_dev_);
            gs_commit_pending_ = false;
            const cudaError_t pe = gs_commit_done_ != nullptr ? cudaEventSynchronize(gs_commit_done_) : cudaStreamSynchronize(dm_->ps);
            if (pe != cudaSuccess) { err = std::string("verify: peer commit: ") + cudaGetErrorString(pe); return false; }
        }
        stage_commit(n_keep);
        // after the window that produced the rows, on the commit's own stream
        if (!go_recorded) cudaEventRecord(ev_commit_go_, cs_);
        cudaStreamWaitEvent(cm_, ev_commit_go_, 0);
        decode_events().record(DecodeEvents::kCommitPre, cm_);
        const cudaError_t le = cudaGraphLaunch(commit_exec_[lazy_on() ? 1 : 0], cm_);
        decode_events().record(DecodeEvents::kCommitPost, cm_);
        if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
        if (gs_split_ && gs_live_) {   // the peer's heads, on its stream behind its window
            const OnDevice on(gs_dev_);
            gs_ca_.n_keep = h_commit_;
            xolotl::kernels::gdn_commit_layers(gs_ca_, dm_->ps, kCommitBlocks);
        }
        // set_commit_async: no wait here - the next window's first node waits for the epoch (the host names it in
        // h_pend_), and the drafter (its own stream) reads only this window's final rows and its own K/V.  h_commit_ is
        // next written after the next window's results are read, i.e. after this graph has run.  Everything else waits
        // on commit_done_ (wait_commit).
        if (!g_commit_async || next_ != nullptr) {
            const cudaError_t se = cudaStreamSynchronize(cm_);
            if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
            if (gs_split_ && gs_live_) {
                const OnDevice on(gs_dev_);
                const cudaError_t pe = cudaStreamSynchronize(dm_->ps);
                if (pe != cudaSuccess) { err = std::string("verify: peer commit: ") + cudaGetErrorString(pe); return false; }
            }
        } else {
            const cudaError_t re = cudaEventRecord(commit_done_, cm_);
            if (re != cudaSuccess) { err = std::string("verify: commit event: ") + cudaGetErrorString(re); return false; }
            (void) cudaStreamQuery(cm_);
            commit_pending_ = true;
            lz_pending_ = lazy_on();   // its later GDN layers: the next window, or apply_lazy
            if (gs_split_ && gs_live_) {
                const OnDevice on(gs_dev_);
                if (gs_commit_done_ == nullptr &&
                    cudaEventCreateWithFlags(&gs_commit_done_, cudaEventDisableTiming) != cudaSuccess) {
                    const cudaError_t pe = cudaStreamSynchronize(dm_->ps);
                    if (pe != cudaSuccess) { err = std::string("verify: peer commit: ") + cudaGetErrorString(pe); return false; }
                } else if (cudaEventRecord(gs_commit_done_, dm_->ps) != cudaSuccess) {
                    err = std::string("verify: peer commit event: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                } else {
                    (void) cudaStreamQuery(dm_->ps);
                    gs_commit_pending_ = true;
                }
            }
        }
        decode_gaps().mark(4);
    }
    if ((parts & 2) && ple_stage())   // stages that share one session must advance it once
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return next_ == nullptr || next_->commit(n_keep, err, parts);
}

bool Verifier::wait_commit(std::string& err) {
    if (!commit_flush(err)) return false;
    if (commit_pending_ || lz_pending_) {
        const OnDevice on_device(device_);
        apply_lazy();
        commit_pending_ = false;
        const cudaError_t se = cudaEventSynchronize(commit_done_);
        if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
    }
    if (gs_commit_pending_) {
        const OnDevice on(gs_dev_);
        gs_commit_pending_ = false;
        const cudaError_t pe = gs_commit_done_ != nullptr ? cudaEventSynchronize(gs_commit_done_) : cudaStreamSynchronize(dm_->ps);
        if (pe != cudaSuccess) { err = std::string("verify: peer commit: ") + cudaGetErrorString(pe); return false; }
    }
    if (gs_live_ && !gs_move(false, err)) return false;
    return next_ == nullptr || next_->wait_commit(err);
}

}  // namespace xolotl::core
