#include "xolotl/core/device_copy.hpp"
#include "common.hpp"
#include "expert_plan.hpp"
#include "xolotl/core/load_progress.hpp"
#include "xolotl/models/qwen4exp/decode/verify.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/kernels/gdn_window.hpp"
#include "xolotl/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "xolotl/models/qwen4exp/kernels/ngram.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include "xolotl/log.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace xolotl::core {
using namespace verify_detail;

// ================================ BATCH WINDOWS (see init_slots) ================================

namespace {

// init_slots' device arena for S sessions under windows of up to max_t rows: where each of its parts starts, and its bytes
struct SlotsArena {
    uint64_t tail_snap, segb, segf, qrows, ple_slots, ple_work, qslots, bytes;
    SlotsArena(const ModelGeometry& g, int64_t S, int64_t max_t) {
        using namespace xolotl::kernels;
        const int64_t CB = 2 + max_t, TS = (shapes_of(g).idx_block - 1) * g.idx_key_dim, nQ = std::max<int64_t>(g.n_qsa_layers(), 1);
        const auto up = [](uint64_t v) { return (v + 255) & ~255ull; };
        tail_snap = up((uint64_t) S * CB * 4);
        segb = up(tail_snap + (uint64_t) S * nQ * TS * 4);
        segf = up(segb + (uint64_t) max_t * sizeof(SegRow));
        qrows = up(segf + (uint64_t) std::min<int64_t>(max_t, S) * sizeof(SegRow));
        ple_slots = up(qrows + (uint64_t) (kQsaSegMaxRows + kVerifyMaxT) * sizeof(QsaSeg));
        ple_work = up(ple_slots + (uint64_t) S * sizeof(float*));
        qslots = up(ple_work + (uint64_t) max_t * NG_HIST * ple_hc_dim() * sizeof(float));
        bytes = qslots + (uint64_t) nQ * S * sizeof(QsaSegSlot);
    }
};

}  // namespace

uint64_t Verifier::slots_arena_bytes(const ModelGeometry& g, int64_t k, int slots, int max_t) {
    return slots > 0 ? SlotsArena(g, slots, plan_rows(g, k, max_t)).bytes : 0;
}

bool Verifier::init_slots(const std::vector<SessionState*>& slots, std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr || ss_ == nullptr) { err = "verify: init_slots before init"; return false; }
    if (slots.empty() || (int) slots.size() > xolotl::kernels::kMaxBatchSlots) {
        err = "verify: init_slots needs 1.." + std::to_string(xolotl::kernels::kMaxBatchSlots) + " sessions";
        return false;
    }
    for (SessionState* x : slots) {
        if (x == nullptr || x->layer_lo != ss_->layer_lo || x->layer_hi != ss_->layer_hi ||
            x->max_cells > ss_->max_cells || x->gdn_ord0 != ss_->gdn_ord0 || x->qsa_ord0 != ss_->qsa_ord0) {
            err = "verify: a slot's session is not carved like the stage's own (layer range, a context at most the stage's)";
            return false;
        }
    }
    const xolotl::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t S = (int64_t) slots.size(), CB = 2 + max_t_;
    const int64_t TS = (s.idx_block - 1) * g_->idx_key_dim, nQ = g_->n_qsa_layers();
    void* d = nullptr;
    if (!mapped((size_t) (S * CB * 4 + 16), (void**) &h_commitb_, (void**) &m_commitb_)) {
        err = "verify: the batch commit staging failed";
        return false;
    }
    if (!mapped((size_t) max_t_ * sizeof(xolotl::kernels::SegRow), (void**) &h_segb_, (void**) &m_segb_)) {
        err = "verify: the batch segment staging failed";
        return false;
    }
    segf_cap_ = (int) std::min<int64_t>(max_t_, S);
    if (!mapped((size_t) segf_cap_ * sizeof(xolotl::kernels::SegRow), (void**) &h_segf_, (void**) &m_segf_)) {
        err = "verify: the batch segment head staging failed";
        return false;
    }
    for (int i = 0; i < segf_cap_; ++i) { h_segf_[i] = xolotl::kernels::SegRow{}; h_segf_[i].j = 1; }
    using namespace xolotl::kernels;
    if (!mapped((size_t) (xolotl::kernels::kQsaSegMaxRows + kVerifyMaxT) * sizeof(QsaSeg), (void**) &h_qseg_, (void**) &m_qseg_)) {
        err = "verify: the batch QSA table staging failed";
        return false;
    }
    std::fill_n(h_qseg_, xolotl::kernels::kQsaSegMaxRows + kVerifyMaxT, QsaSeg{});
    // the QSA chain's segment kernels need INT8, K8V5 or NVFP4 K/V (resident or streamed; NVFP4 is rotated, mode 6)
    // in every slot; a batch's slots must all share one of these formats
    if (!(qsa_dec_fused_supported(s))) {
        err = "verify: batch windows need the native QSA kernels";
        return false;
    }
    batch_stream_ = false;
    for (int64_t l = lb_; l < le_; ++l) {
        if (!is_qsa_layer(*g_, l)) continue;
        int64_t qi = 0;
        for (int64_t m = 0; m < l; ++m) qi += is_qsa_layer(*g_, m) ? 1 : 0;
        int mode0 = -1;   // slot 0's K/V format code for this QSA layer
        for (SessionState* x : slots) {
            const QsaState& st = x->qsa_states[qi];
            const bool packed4 = st.kv_q4 && st.kv_rot && st.kv_mode <= 1 && !st.kv_hybrid && !st.kv_k8v5;
            if ((st.kv_mode > 1 || (st.kv_rot && !st.kv_k8v5) || st.kv_hybrid || st.kv_q4) && !packed4) {
                err = "verify: batch windows need INT8, K8V5, NVFP4 or resident FP16 K/V";
                return false;
            }
            const int mode = qsa_kv_mode_code(st);
            if (mode0 < 0) mode0 = mode;
            else if (mode != mode0) {
                err = "verify: batch slots must share one K/V format";
                return false;
            }
            // FP16 is supported by the batch chain only resident: the streamed resolve copies the quantized pools.
            if (!st.kv_int8 && !st.kv_k8v5 && !st.kv_q4 && st.kv_mode != 0) {
                err = "verify: a batch window's FP16 K/V must be resident (drop --kv-resident)";
                return false;
            }
            if (st.kv_mode == 1 && st.n_slots < xolotl::kernels::kKvStreamMinSlots) {
                err = "verify: a streamed slot holds too few pages for the resolve; raise --kv-resident";
                return false;
            }
            batch_stream_ = batch_stream_ || st.kv_mode == 1;
        }
    }
    const SlotsArena at(*g_, S, max_t_);
    if (cudaMalloc(&d, at.bytes) != cudaSuccess) {
        err = "verify: the batch buffers do not fit";
        return false;
    }
    arena_b_ = d;
    commitb_ = (int32_t*) d;
    tail_snap_b_ = (float*) ((uint8_t*) d + at.tail_snap);
    segb_ = (xolotl::kernels::SegRow*) ((uint8_t*) d + at.segb);
    segf_ = (xolotl::kernels::SegRow*) ((uint8_t*) d + at.segf);
    d_qrows_ = (QsaSeg*) ((uint8_t*) d + at.qrows);
    d_qsegs_ = d_qrows_ + xolotl::kernels::kQsaSegMaxRows;
    d_ple_slots_ = (float**) ((uint8_t*) d + at.ple_slots);
    ple_work_ = (float*) ((uint8_t*) d + at.ple_work);
    {   // static per-slot pointers: the PLE histories and, per QSA layer, the slots' caches and indexer state
        std::vector<float*> ph((size_t) S);
        for (int64_t i = 0; i < S; ++i) ph[(size_t) i] = slots[(size_t) i]->ple_hist;
        xolotl::core::device_copy(d_ple_slots_, ph.data(), (size_t) S * sizeof(float*), cudaMemcpyHostToDevice);
        d_qslots_.assign((size_t) nQ, nullptr);
        QsaSegSlot* dev = (QsaSegSlot*) ((uint8_t*) d + at.qslots);
        for (int64_t l = lb_; l < le_; ++l) {
            if (!is_qsa_layer(*g_, l)) continue;
            int64_t qi = 0;
            for (int64_t m = 0; m < l; ++m) qi += is_qsa_layer(*g_, m) ? 1 : 0;
            std::vector<QsaSegSlot> hs((size_t) S);
            for (int64_t i = 0; i < S; ++i) {
                const QsaState& st = slots[(size_t) i]->qsa_states[qi];
                QsaSegSlot& e = hs[(size_t) i];
                e.k_pool = st.k_pool; e.v_pool = st.v_pool; e.k_q = st.k_q; e.v_q = st.v_q;
                e.k_scale = st.k_scale; e.v_scale = st.v_scale; e.k_q80 = st.k_q80; e.v_q51 = st.v_q51;
                e.page_table = st.page_table; e.host = st.host;
                e.k_q4 = st.k_q4; e.v_q4 = st.v_q4; e.kv_fp4 = st.kv_fp4;   // null unless the pools are 4-bit
                if (st.kv_mode == 1) e.map = st.map;   // a resident slot keeps the null map the resolve skips
                e.tail = st.idx_tail; e.dead = st.idx_dead; e.pooled = st.idx_pooled;
                e.tail_snap = tail_snap_b_ + ((size_t) i * nQ + qi) * TS;
                e.block_pos = st.idx_block_pos; e.max_cells = (int32_t) st.max_cells;
                e.pooled_stride = (int32_t) st.idx_pooled_stride;
            }
            xolotl::core::device_copy(dev, hs.data(), (size_t) S * sizeof(QsaSegSlot), cudaMemcpyHostToDevice);
            d_qslots_[(size_t) qi] = dev;
            dev += S;
        }
    }
    slots_ = slots;
    batch_dm_ = dm_ != nullptr;
    slot_sp_.assign(slots.size(), sampling_);   // greedy until set_slot_sampling
    xolotl::log::info("xolotl verify", "batch windows of up to %lld sequences (layers [%lld, %lld))%s", (long long) S,
                 (long long) lb_, (long long) le_, batch_stream_ ? ", the slots' K/V streamed from RAM" : "");
    return true;
}

bool Verifier::bind_session(SessionState* s, std::string& err, bool fresh) {
    if (s == nullptr || ss_ == nullptr) { err = "verify: bind_session without a session"; return false; }
    if (s == ss_) return true;
    if (!wait_commit(err)) return false;   // the last commit still works on the old session's state
    SoloGraphs cur;
    std::copy(std::begin(exec_), std::end(exec_), std::begin(cur.exec));
    std::copy(std::begin(exec_nr_), std::end(exec_nr_), std::begin(cur.exec_nr));
    std::copy(std::begin(commit_exec_), std::end(commit_exec_), std::begin(cur.commit));
    std::copy(std::begin(stale_), std::end(stale_), std::begin(cur.stale));
    std::copy(std::begin(stale_nr_), std::end(stale_nr_), std::begin(cur.stale_nr));
    std::copy(std::begin(stale_commit_), std::end(stale_commit_), std::begin(cur.stale_commit));
    cur.bound = ++bind_tick_;
    if (std::any_of(std::begin(cur.commit), std::end(cur.commit), [](cudaGraphExec_t e) { return e != nullptr; }) ||
        std::any_of(std::begin(cur.exec), std::end(cur.exec), [](cudaGraphExec_t e) { return e != nullptr; }) ||
        std::any_of(std::begin(cur.exec_nr), std::end(cur.exec_nr), [](cudaGraphExec_t e) { return e != nullptr; }))
        solo_sets_[ss_] = cur;   // (a session that captured nothing keeps no set)
    SoloGraphs nx;
    bool other = false;   // the set is another session's: each graph is pointed at `s` before it runs
    auto it = solo_sets_.find(s);
    if (it == solo_sets_.end() && s != home_ss_ && !fresh)   // the least recently bound slot's set
        for (auto j = solo_sets_.begin(); j != solo_sets_.end(); ++j)
            if (j->first != home_ss_ && (it == solo_sets_.end() || j->second.bound < it->second.bound)) it = j;
    if (it != solo_sets_.end()) {
        other = it->first != s;
        nx = it->second;
        solo_sets_.erase(it);
    }
    std::copy(std::begin(nx.exec), std::end(nx.exec), std::begin(exec_));
    std::copy(std::begin(nx.exec_nr), std::end(nx.exec_nr), std::begin(exec_nr_));
    std::copy(std::begin(nx.commit), std::end(nx.commit), std::begin(commit_exec_));
    for (int t = 0; t < 9; ++t) {
        stale_[t] = (other || nx.stale[t]) && exec_[t] != nullptr;
        stale_nr_[t] = (other || nx.stale_nr[t]) && exec_nr_[t] != nullptr;
    }
    for (int f = 0; f < 2; ++f) stale_commit_[f] = (other || nx.stale_commit[f]) && commit_exec_[f] != nullptr;
    ss_ = s;
    return true;
}

int Verifier::solo_set_count() const {
    int n = ss_ != home_ss_ && has_solo_set(ss_) ? 1 : 0;
    for (const auto& kv : solo_sets_) n += kv.first != home_ss_;
    return n;
}

bool Verifier::warm_session(SessionState* s, std::string& err, bool fresh) {
    SessionState* home = ss_;
    if (!bind_session(s, err, fresh)) return false;
    bool ok = refresh_ar(err) && capture_commit(err);
    for (int T = 1; ok && T <= solo_max_t(); ++T) ok = capture(T, err);
    std::string e2;
    if (!bind_session(home, e2) && ok) { err = e2; return false; }
    return ok;
}

bool Verifier::warm_graphs(std::string& err) {
    if (!refresh_ar(err)) return false;
    for (int T = 1; T <= solo_max_t(); ++T)
        if (!capture(T, err)) return false;
    // the batch windows' graphs, one per row count, are captured by their first window (stage_batch), their room made
    // from the expert cache then, so a start holds none of them
    return true;
}

}  // namespace xolotl::core
