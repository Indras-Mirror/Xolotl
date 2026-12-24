// src/models/qwen4exp/decode/dflash2.cpp - the DFlash2 drafter's runtime: bind, commit, draft and take.
#include "xolotl/models/qwen4exp/decode/dflash2.hpp"

#include "xolotl/core/device_take.hpp"
#include "xolotl/core/diag.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/loader.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/kernels/dense_ops.hpp"
#include "xolotl/kernels/gqa_attn.hpp"
#include "xolotl/kernels/logprobs.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/models/qwen4exp/kernels/q80_vhead.hpp"
#include "xolotl/kernels/nvfp4_planes.hpp"
#include "xolotl/kernels/head_topk.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/kernels/window_segs.hpp"
#include "xolotl/log.hpp"
#include "xolotl/models/qwen4exp/decode/dflash2_checks.hpp"
#include "xolotl/models/qwen4exp/decode/native_head.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <optional>
#include <vector>

namespace xolotl::core {
namespace wg = xolotl::kernels::wgemm;

namespace {

constexpr int kGgmlQ8_0 = 8;

bool draft_ok(cudaError_t rc, std::string& err) {
    if (rc == cudaSuccess) return true;
    err = std::string("dflash2: draft: ") + cudaGetErrorString(rc);
    return false;
}

}  // namespace


void Dflash2Drafter::destroy_batch_graphs() {
    for (BatchGraph& g : batch_graphs_)
        if (g.exec != nullptr) cudaGraphExecDestroy(g.exec);
    batch_graphs_.clear();
    batch_warmed_ = false;
    for (cudaGraphExec_t g : parts_)
        if (g) cudaGraphExecDestroy(g);
    parts_.clear();
}

Dflash2Drafter::~Dflash2Drafter() {
    destroy_batch_graphs();
    for (void* p : allocs_) cudaFree(p);
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_conf_) cudaFreeHost(h_conf_);
    if (h_draws_) cudaFreeHost(h_draws_);
    if (pred_host_) cudaFreeHost(pred_host_);
    if (succ_host_) cudaFreeHost(succ_host_);
    for (Lane& ln : lane_)
        if (ln.h_pos) cudaFreeHost(ln.h_pos);
    if (own_) cudaStreamDestroy(own_);
    if (early_) cudaStreamDestroy(early_);
    if (early_done_) cudaEventDestroy(early_done_);
    if (lane0_ev_) cudaEventDestroy(lane0_ev_);
    if (solo_ids_host_) cudaFreeHost(solo_ids_host_);
    for (int b = 0; b < kOutBanks; ++b) {
        if (ids_host_[b]) cudaFreeHost(ids_host_[b]);
        if (q_ids_host_[b]) cudaFreeHost(q_ids_host_[b]);
        if (q_p_host_[b]) cudaFreeHost(q_p_host_[b]);
    }
}

void* Dflash2Drafter::dev(size_t bytes, bool& ok) {
    void* const p = core::device_take(allocs_, bytes, ok);
    if (!p) (void) cudaGetLastError();
    return p;
}

int Dflash2Drafter::tap_slot(int64_t l) const {
    for (size_t k = 0; k < c_.targets.size(); ++k)
        if (c_.targets[k] == l) return (int) k;
    return -1;
}

// the native head's logits for `rows` quantized rows: a Q8_0 head held as bit planes is read by its own kernel
void Dflash2Drafter::head_logits(const void* x_q8_1, int rows, cudaStream_t s) {
    if (head_->planes())
        kernels::q80p_mmvq(head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows, s);
    else
        kernels::native_mmvq(head_->type(), head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows, s);
}

uint64_t Dflash2Drafter::bind_bytes(const Dflash2Config& c, const FileRange& vocab, int64_t n_embd, int sessions,
                                    const NativeHead::Form& head, int64_t n_vocab) {
    if (head.i8 && n_embd == kernels::head_topk::kHidden && c.top_k <= kernels::head_topk::kTop)
        return Dflash2VocabMap::plan_bytes(vocab, n_vocab, c.top_k, c.block * std::min(std::max(sessions, 1), kBatchSlots));
    return (uint64_t) c.block * (uint64_t) n_vocab * 4 + kernels::row_logprobs_scratch_floats(c.block, (int) n_vocab) * 4;
}

bool Dflash2Drafter::bind(const NativeHead* head, int64_t n_vocab, std::string& err) {
    if (head == nullptr || !head->loaded() || (head->i8p() == nullptr && !kernels::native_mmvq_supported(head->type()))) {
        err = "dflash2: the target's head is not in a form the drafter reads";
        return false;
    }
    if (native_embed() == nullptr) { err = "dflash2: the target's embedding is not the native table"; return false; }
    if (sel_rows_ != n_vocab) { err = "dflash2: the selector's vocabulary is not the target's"; return false; }
    head_ = head;
    destroy_batch_graphs();
    mask_x_set_ = false;   // the mask rows again from the embedding bound now
    n_vocab_ = n_vocab;
    bool ok = true;
    const int B = c_.block;
    if (head->i8p() != nullptr && n_embd_ == kernels::head_topk::kHidden && c_.top_k <= kernels::head_topk::kTop) {
        // the int8 rows' 16 best per column, no logits: over the draft vocabulary's rows and the context rows when the pack
        // lists one, else over every row
        if (!vocab_map_.init(vocab_, n_vocab, c_.top_k, "dflash2", err)) return false;
        const int64_t scored = vocab_map_.on() ? vocab_map_.rows() : n_vocab;
        topk_scr_ = dev(kernels::head_topk::scratch_bytes(scored, rows_max_), ok);
        if (!ok) { err = "dflash2: out of device memory for the head's top-k scratch"; return false; }
        i8_planes_ = static_cast<const uint8_t*>(head->i8p());
        i8_scales_ = reinterpret_cast<const float*>(i8_planes_ + (((size_t) n_vocab * (size_t) n_embd_ + 15) & ~(size_t) 15));
        return true;
    }
    if (head->weights() == nullptr) { err = "dflash2: the int8 head's top-k takes a 2048-wide model and top_k 16 or less"; return false; }
    // the other heads score the whole vocabulary: a list given on its own (--draft-vocab) is refused, not ignored
    if (vocab_.held) { err = "dflash2: --draft-vocab: this head scores the whole vocabulary"; return false; }
    logits_ = (float*) dev((size_t) B * n_vocab * 4, ok);
    lp_scr_ = (float*) dev(kernels::row_logprobs_scratch_floats(B, (int) n_vocab) * 4, ok);
    if (!ok) { err = "dflash2: out of device memory for the head's rows"; return false; }
    return true;
}

void Dflash2Drafter::note_prompt(const int32_t* ids, int64_t n) {
    vocab_map_.note_prompt(ids, n);
}

void Dflash2Drafter::gemm(const Mat* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act,
                          int T, const kernels::wgemm::Workspace& ws, cudaStream_t s, kernels::q8mma::Table table) const {
    if (w[0]->fmt == wg::Format::Q8 && kernels::q8mma::takes(table, K, T)) {
        for (int i0 = 0; i0 < n; i0 += kernels::q8mma::kMaxSegs) {   // each matrix's rows are its own in any group
            const int m = std::min(kernels::q8mma::kMaxSegs, n - i0);
            kernels::q8mma::Seg sg[kernels::q8mma::kMaxSegs];
            for (int i = 0; i < m; ++i)
                sg[i] = {w[i0 + i]->w, w[i0 + i]->w + rows[i0 + i] * K, (int) rows[i0 + i], y[i0 + i], rows[i0 + i]};
            kernels::q8mma::run(table, sg, m, K, static_cast<const uint16_t*>(act), T, s);
        }
        return;
    }
    for (int i0 = 0; i0 < n; i0 += wg::kMaxMatrices) {   // each matrix's rows are its own in any group
        wg::Call cl;
        cl.fmt = w[0]->fmt;
        cl.K = K;
        cl.n = std::min(wg::kMaxMatrices, n - i0);
        for (int i = 0; i < cl.n; ++i) cl.m[i] = {w[i0 + i]->w, rows[i0 + i], w[i0 + i]->scale, y[i0 + i], rows[i0 + i]};
        wg::gemm(cl, act, T, ws, s);
    }
}

// layers l0 .. l1 - 1's K and V rows of the committed context (ln.act, T rows) in one launch: layer l's at kb / vb +
// (l - l0) * T * KV.  kv_layers(ln, T): the layers whose rows fit the lane's buffers together, at most kTapRows rows.
int Dflash2Drafter::kv_layers(const Lane& ln, int T) const {
    const int t = std::max(T, 1);
    return std::max(1, std::min({c_.layers, kTapRows / t, ln.kv_rows / t}));
}
void Dflash2Drafter::kv_project(Lane& ln, int T, int l0, int l1, cudaStream_t s) const {
    const int64_t KV = (int64_t) c_.n_kv * c_.head_dim;
    const size_t m = 2 * (size_t) (l1 - l0);
    std::vector<const Mat*> w(m);
    std::vector<int64_t> r(m, KV);
    std::vector<float*> y(m);
    for (int l = l0; l < l1; ++l) {
        const size_t i = 2 * (size_t) (l - l0);
        w[i] = &L_[(size_t) l].k;
        w[i + 1] = &L_[(size_t) l].v;
        y[i] = ln.kb + (size_t) (l - l0) * T * KV;
        y[i + 1] = ln.vb + (size_t) (l - l0) * T * KV;
    }
    gemm(w.data(), r.data(), y.data(), (int) m, n_embd_, ln.act, T, ln.ws, s);
}

uint64_t Dflash2Drafter::ring_set_bytes(const Dflash2Config& c) {
    return (uint64_t) c.layers * 2 * (uint64_t) ring_cells(c) * (uint64_t) c.n_kv * (uint64_t) c.head_dim * 2;
}

void Dflash2Drafter::forget_before(int sess, int64_t pos) {
    std::lock_guard<std::mutex> guard(from_mu_);
    if (sess >= 0 && (size_t) sess < from_.size()) from_[(size_t) sess] = std::max<int64_t>(pos, 0);
}

void Dflash2Drafter::skip_prompt_gap(int sess, int64_t tail) {
    std::lock_guard<std::mutex> guard(from_mu_);
    if (sess >= 0 && (size_t) sess < from_.size() && from_[(size_t) sess] > 0)
        from_[(size_t) sess] = std::max(from_[(size_t) sess], tail);
}

bool Dflash2Drafter::rings_for(int sess, std::string& err) {
    if (sess < 0 || (size_t) sess >= rings_.size()) {
        err = "dflash2: rings for a session the drafter does not hold";
        return false;
    }
    if (has_rings(sess)) return true;
    // one allocation a set: a ring's bytes alone would each round up to the driver's page
    const uint64_t one = (uint64_t) cap_ * (uint64_t) c_.n_kv * (uint64_t) c_.head_dim * 2, bytes = ring_set_bytes();
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        err = std::string("dflash2: a session's rings: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaMemset(p, 0, bytes) != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) {
        err = std::string("dflash2: zeroing a session's rings: ") + cudaGetErrorString(cudaGetLastError());
        cudaFree(p);
        return false;
    }
    allocs_.push_back(p);
    uint8_t* base = (uint8_t*) p;
    std::vector<Ring>& rs = rings_[(size_t) sess];
    for (size_t l = 0; l < rs.size(); ++l) {
        rs[l].k = (uint16_t*) (base + (2 * l) * one);
        rs[l].v = (uint16_t*) (base + (2 * l + 1) * one);
    }
    if (sess > 0)
        xolotl::log::info("xolotl dflash2", "session %d's ring set: %.1f MiB on the device", sess, (double) bytes / 1048576.0);
    return true;
}

bool Dflash2Drafter::commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err,
                            const float* taps_override) {
    if (n <= 0) return true;
    if (lane < 0 || lane > 1 || sess < 0 || (size_t) sess >= rings_.size() || row0 < 0 || row0 + n > lane_[lane].rows) {
        err = "dflash2: a commit outside the drafter's rows";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a commit for a session without its rings"; return false; }
    { std::lock_guard<std::mutex> guard(from_mu_); from_[(size_t) sess] = std::min(from_[(size_t) sess], pos); }
    Lane& ln = lane_[lane];
    if (lane == 1) s = own_;
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    // the staging is a ring: lane 0's stream is synced each round (take), lane 1's commits return once run, and the rows
    // committed between two syncs are far fewer than the ring holds
    const float* src_taps = taps_override != nullptr ? taps_override : ln.taps;
    const int step = std::max(1, ln.work_rows);
    for (int off = 0; off < n; off += step) {
        const int chunk = std::min(step, n - off);
        if (ln.at + chunk > (int64_t) kStages * ln.rows) ln.at = 0;
        int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
        ln.at += chunk;
        for (int t = 0; t < chunk; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = (int32_t) (pos + off + t);
        cudaMemcpyAsync(ln.pos3, hp, (size_t) chunk * 3 * 4, cudaMemcpyHostToDevice, s);
        std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
        wg::pack(src_taps + (size_t) (row0 + off) * K, K, K, chunk, ln.act, s);
        {
            const Mat* w[1] = {&fc_};
            const int64_t r[1] = {N};
            float* y[1] = {ln.ctx};
            gemm(w, r, y, 1, K, ln.act, chunk, ln.ws, s, kernels::q8mma::Table::Fc);
        }
        wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, chunk, ln.act, nullptr, s);
        kernels::RopeSpec rope;
        rope.rot = c_.head_dim;
        rope.theta = c_.theta;
        const int per = kv_layers(ln, chunk);
        for (int l0 = 0; l0 < c_.layers; l0 += per) {
            const int l1 = std::min(c_.layers, l0 + per);
            kv_project(ln, chunk, l0, l1, s);
            for (int l = l0; l < l1; ++l) {
                const Layer& D = L_[(size_t) l];
                const Ring& rg = rings_[(size_t) sess][(size_t) l];
                kernels::attn_qk_prepare(nullptr, ln.kb + (size_t) (l - l0) * chunk * KV,
                                         ln.vb + (size_t) (l - l0) * chunk * KV, nullptr, D.k_norm, c_.eps, rope,
                                         ln.pos3, chunk, 0, c_.n_kv, nullptr, rg.k, rg.v, pos + off, s, c_.head_dim,
                                         false, cap_);
            }
        }
        pdl.reset();
    }
    if (lane == 1 && cudaStreamSynchronize(s) != cudaSuccess) { err = "dflash2: a prompt commit failed"; return false; }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::commit_after(cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err) {
    if (cudaStreamWaitEvent(early_, after, 0) != cudaSuccess) { err = "dflash2: an early commit could not wait"; return false; }
    if (!commit(0, sess, 0, n, pos, early_, err)) return false;
    if (cudaEventRecord(early_done_, early_) != cudaSuccess || cudaStreamWaitEvent(s, early_done_, 0) != cudaSuccess) {
        err = "dflash2: an early commit could not be joined";
        return false;
    }
    return true;
}

bool Dflash2Drafter::commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count,
                                   cudaStream_t s, std::string& err, const float* taps_override) {
    int T = 0;
    for (int i = 0; i < count; ++i) {
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || row0[i] < 0 || n[i] < 0 || row0[i] + n[i] > lane_[0].rows) {
            err = "dflash2: a commit outside the drafter's rows";
            return false;
        }
        if (!has_rings(sess[i])) { err = "dflash2: a commit for a session without its rings"; return false; }
        T = std::max(T, row0[i] + n[i]);
    }
    if (T == 0) return true;
    if (count > kernels::kWindowSegsMax || row0[0] != 0) {
        err = "dflash2: a commit's windows do not start at row 0 or exceed the segments of a launch";
        return false;
    }
    for (int i = 0; i + 1 < count; ++i)
        if (row0[i + 1] <= row0[i]) {
            err = "dflash2: a commit's windows are not in row order";
            return false;
        }
    {
        std::lock_guard<std::mutex> guard(from_mu_);
        for (int i = 0; i < count; ++i)
            if (n[i] > 0) from_[(size_t) sess[i]] = std::min(from_[(size_t) sess[i]], pos[i]);
    }
    Lane& ln = lane_[0];
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    if (ln.at + T > (int64_t) kStages * ln.rows) {
        if (lane0_ev_recorded_ && lane0_ev_ != nullptr) {
            const cudaError_t q = cudaEventQuery(lane0_ev_);
            if (q == cudaErrorNotReady) {
                if (cudaEventSynchronize(lane0_ev_) != cudaSuccess) {
                    err = "dflash2: waiting on prior lane-0 work failed";
                    return false;
                }
            } else if (q != cudaSuccess) {
                err = "dflash2: querying prior lane-0 event failed";
                return false;
            }
        }
        ln.at = 0;
    }
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += T;
    for (int t = 0; t < T; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = 0;   // rows no slot keeps: projected, not stored
    for (int i = 0; i < count; ++i)
        for (int t = 0; t < n[i]; ++t) {
            int32_t* h = hp + (size_t) (row0[i] + t) * 3;
            h[0] = h[1] = h[2] = (int32_t) (pos[i] + t);
        }
    if (lane0_ev_recorded_ && lane0_ev_ != nullptr && cudaStreamWaitEvent(s, lane0_ev_, 0) != cudaSuccess) {
        err = "dflash2: waiting on lane-0 event failed";
        return false;
    }
    cudaMemcpyAsync(ln.pos3, hp, (size_t) T * 3 * 4, cudaMemcpyHostToDevice, s);
    const kernels::PdlScope pdl(true, true);
    const float* src_taps = taps_override != nullptr ? taps_override : ln.taps;
    wg::pack(src_taps, K, K, T, ln.act, s);
    {
        const Mat* w[1] = {&fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, ln.act, T, ln.ws, s, kernels::q8mma::Table::Fc);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, T, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    const int per = kv_layers(ln, T);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const int l0 = l - l % per;
        if (l == l0) kv_project(ln, T, l0, std::min(c_.layers, l0 + per), s);
        const float* kb = ln.kb + (size_t) (l - l0) * T * KV;
        const float* vb = ln.vb + (size_t) (l - l0) * T * KV;
        // every slot's rows in one launch: a segment runs from its first row to the next one's, so a window's rejected rows
        // land in cells past the kept ones, which the next block writes before anything reads them (cap_ holds a window's rows over)
        kernels::PrepSegs ps;
        ps.n = count;
        for (int i = 0; i < count; ++i) {
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            ps.row0[i] = row0[i];
            ps.kc[i] = rg.k;
            ps.vc[i] = rg.v;
            ps.cell_host[i] = pos[i];
        }
        ps.row0[count] = T;
        kernels::attn_qk_prepare_segs(nullptr, kb, vb, nullptr, D.k_norm, c_.eps, rope, ln.pos3, 0, c_.n_kv, nullptr, ps, s,
                                      c_.head_dim, false, cap_);
    }
    if (lane0_ev_ != nullptr) {
        if (cudaEventRecord(lane0_ev_, s) != cudaSuccess) {
            err = "dflash2: recording lane-0 event failed";
            return false;
        }
        lane0_ev_recorded_ = true;
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::retire_scratch(std::string& err) {
    if (!scratch_in_flight_) return true;
    scratch_in_flight_ = false;
    batch_failed_ = !draft_ok(cudaStreamSynchronize(scratch_stream_), err);
    return !batch_failed_;
}

void Dflash2Drafter::pre_attn(int l, cudaStream_t s) {
    const int B = c_.block;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    kernels::WindowSegs segs;
    segs.n = 1;
    segs.row0[1] = B;
    const Layer& D = L_[(size_t) l];
    wg::norm_pack(x_, D.attn_norm, c_.eps, N, B, act_, xn_, s);
    {
        const Mat* w[1] = {&D.conv_a};
        const int64_t r[1] = {4LL * groups};
        float* y[1] = {dyn_};
        gemm(w, r, y, 1, N, act_, B, lane_[0].ws, s);
    }
    kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_a, act_, B, N, c_.conv_group, s, &segs);
    const Mat* w[3] = {&D.q, &D.k, &D.v};
    const int64_t r[3] = {AQ, KV, KV};
    float* y[3] = {q_, kb_, vb_};
    gemm(w, r, y, 3, N, act_, B, lane_[0].ws, s);
}

void Dflash2Drafter::post_attn(int l, cudaStream_t s) {
    const int B = c_.block;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    kernels::WindowSegs segs;
    segs.n = 1;
    segs.row0[1] = B;
    const Layer& D = L_[(size_t) l];
    {
        const Mat* w[1] = {&D.o};
        const int64_t r[1] = {N};
        float* y[1] = {tmp_};
        gemm(w, r, y, 1, AQ, act_, B, lane_[0].ws, s, kernels::q8mma::Table::Projection);
    }
    kernels::dyn_conv2_add(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_a + 2 * N, x_, B, N, c_.conv_group, s, &segs);
    // the MLP, likewise
    wg::norm_pack(x_, D.post_norm, c_.eps, N, B, act_, xn_, s);
    {
        const Mat* w[1] = {&D.conv_f};
        const int64_t r[1] = {4LL * groups};
        float* y[1] = {dyn_};
        gemm(w, r, y, 1, N, act_, B, lane_[0].ws, s);
    }
    kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_f, act_, B, N, c_.conv_group, s, &segs);
    {
        const Mat* w[2] = {&D.gate, &D.up};
        const int64_t r[2] = {c_.ff, c_.ff};
        float* y[2] = {g_, u_};
        gemm(w, r, y, 2, N, act_, B, lane_[0].ws, s, kernels::q8mma::Table::SwiGLU);
    }
    kernels::swiglu_bf16(g_, u_, act_, B, c_.ff, c_.ff, s);
    {
        const Mat* w[1] = {&D.down};
        const int64_t r[1] = {N};
        float* y[1] = {tmp_};
        gemm(w, r, y, 1, c_.ff, act_, B, lane_[0].ws, s, kernels::q8mma::Table::Projection);
    }
    kernels::dyn_conv2_add(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_f + 2 * N, x_, B, N, c_.conv_group, s, &segs);
}

// rows 1 .. B - 1: the head's candidates, the selector's projection, one path through them
void Dflash2Drafter::head_pick(cudaStream_t s, const kernels::CandidateDraw* draw_in) {
    const int D1 = c_.block - 1;
    const int64_t N = n_embd_;
    wg::norm_pack(x_ + N, norm_, c_.eps, N, D1, act_, xn_, s);
    if (topk_scr_ != nullptr) {
        kernels::head_topk::run(static_cast<const uint16_t*>(act_), D1, D1, D1, i8_planes_, i8_scales_, vocab_map_.map(),
                                vocab_map_.on() ? vocab_map_.rows() : n_vocab_, lp_, kernels::kLogprobStride, topk_scr_, s);
    } else {
        kernels::native_quantize_q8_1(xn_, hq_, (int) N, D1, s);
        head_logits(hq_, D1, s);
        kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_, lp_scr_, s);
    }
    {
        const Mat* w[1] = {&sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, D1, lane_[0].ws, s);
    }
    kernels::CandidateDraw draw;
    if (draw_in != nullptr && draw_in->temperature > 0.0f) {
        draw = *draw_in;
        bind_draw_bank(draw, nullptr, 0, D1, c_.top_k, q_ids_, q_p_);
    }
    kernels::candidate_path(lp_, kernels::kLogprobStride, c_.top_k, selh_, pred_, succ_, c_.rank, tok_, D1, solo_ids_, conf_, draw, s,
                            nullptr, nullptr, pairs_, {col_of_, pred_all_, succ_all_});
}

// Part k of a draft between two attention calls: the anchor's embedding and layer 0 up to its attention (k = 0), else
// layer k - 1 past its attention and then layer k up to its attention, or the head after the last layer.
void Dflash2Drafter::part(int k, cudaStream_t s, const kernels::CandidateDraw* draw_in) {
    kernels::PdlScope pdl(true, true);   // each kernel may start while the one before it finishes; the first follows a graph
    if (k == 0) native_embed()->gather_dev(tok_, 1, x_, s);   // rows 1 .. B - 1: the mask rows, copied in by draft
    else post_attn(k - 1, s);
    if (k < c_.layers) pre_attn(k, s);
    else head_pick(s, draw_in);
}

// Runs part k as a graph, captured on its first use; a capture that fails turns the graphs off for good.
void Dflash2Drafter::run_part(int k, cudaStream_t s) {
    if (graphs_ && parts_.size() == (size_t) c_.layers + 1) {
        cudaGraphExec_t& g = parts_[(size_t) k];
        if (!g) {
            cudaGraph_t graph = nullptr;
            bool ok = cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess;
            if (ok) {
                part(k, s);
                ok = cudaStreamEndCapture(s, &graph) == cudaSuccess && cudaGraphInstantiateWithFlags(&g, graph, 0) == cudaSuccess;
            }
            if (graph) cudaGraphDestroy(graph);
            if (!ok) {
                (void) cudaGetLastError();
                if (g) cudaGraphExecDestroy(g);
                g = nullptr;
                graphs_ = false;
                xolotl::log::warn("xolotl dflash2", "the drafter's graphs failed to capture; it launches its kernels one by one");
            }
        }
        if (g && cudaGraphLaunch(g, s) == cudaSuccess) return;
        (void) cudaGetLastError();
        graphs_ = false;
    }
    part(k, s);
}

bool Dflash2Drafter::draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err,
                           const kernels::CandidateDraw* draw_in) {
    if (!retire_scratch(err)) return false;
    ++launch_gen_;
    batch_count_ = 0;
    batch_failed_ = false;
    if (sess < 0 || (size_t) sess >= rings_.size() || head_ == nullptr) {
        err = "dflash2: a draft for a session the drafter does not hold";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a draft for a session without its rings"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const int B = c_.block, D1 = B - 1;
    const int64_t N = n_embd_;
    scratch_in_flight_ = true;
    scratch_stream_ = s;
    h_meta_[0] = anchor;
    for (int t = 0; t < B; ++t) h_meta_[1 + 3 * t] = h_meta_[2 + 3 * t] = h_meta_[3 + 3 * t] = (int32_t) (pos + t);
    if (!mask_x_set_) {   // the mask rows once: a draft gathers only its anchor
        const std::vector<int32_t> mk((size_t) D1, c_.mask_id);
        if (!draft_ok(cudaMemcpyAsync(tok_ + 1, mk.data(), (size_t) D1 * 4, cudaMemcpyHostToDevice, s), err)) return false;
        native_embed()->gather_dev(tok_ + 1, D1, mask_x_, s);
        mask_x_set_ = true;
    }
    // the anchor, then 3 positions a row, in one copy (the mask rows' ids at tok_ + 1 are used once, above)
    if (!draft_ok(cudaMemcpyAsync(tok_, h_meta_, (size_t) (1 + 3 * B) * 4, cudaMemcpyHostToDevice, s), err)) return false;
    const int32_t* pos3 = tok_ + 1;
    // a window keeps drafts (scored tokens), then the anchor: the one kept token the rows may lack
    if (vocab_map_.on() && !vocab_map_.send(&anchor, 1, s, "dflash2", err)) return false;
    if (!draft_ok(cudaMemcpyAsync(x_ + N, mask_x_, (size_t) D1 * N * 4, cudaMemcpyDeviceToDevice, s), err)) return false;
    // the first draft runs its kernels directly, so every kernel has run once before a capture
    if (parts_.empty() && rounds > 0) parts_.assign((size_t) c_.layers + 1, nullptr);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    for (int l = 0; l < c_.layers; ++l) {
        run_part(l, s);
        // attention, between the convolution's two halves: the session's rings and the position, so outside the graphs
        const kernels::PdlScope pdl(true, true);
        const Layer& D = L_[(size_t) l];
        const Ring& rg = rings_[(size_t) sess][(size_t) l];
        kernels::attn_qk_prepare(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3, B, c_.n_head, c_.n_kv, qo_, rg.k, rg.v,
                                 pos, s, c_.head_dim, false, cap_);
        kernels::GqaWindowSeg gs;
        gs.k_cache = rg.k;
        gs.v_cache = rg.v;
        gs.pos0 = pos;
        gs.T = B;
        gs.hi = pos + B;
        gs.window = c_.window;
        gs.cap = cap_;
        gs.causal = c_.causal;
        { std::lock_guard<std::mutex> guard(from_mu_); gs.min_pos = std::min(from_[(size_t) sess], pos); }
        // one segment: every split of the context the plain layout gives (a batch draft's many segments take the wide one)
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, &gs, 1, att_scr_, att_cells_, nullptr, s, false,
                                      static_cast<uint16_t*>(act_));
    }
    // a sampled draft draws per request, so its head runs outside the graphs
    if (draw_in != nullptr && draw_in->temperature > 0.0f) part(c_.layers, s, draw_in);
    else run_part(c_.layers, s);
    if (!draft_ok(cudaMemcpyAsync(h_ids_, solo_ids_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s), err) ||
        !draft_ok(cudaMemcpyAsync(h_conf_, conf_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s), err)) return false;
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: draft failed on the device"; return false; }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    return true;
}

int Dflash2Drafter::batch_block(int count) const {
    const int rows = xolotl::kernels::kVerifyMaxT / std::max(1, count);
    const int per = rows >= 2 && xolotl::kernels::kVerifyMaxT % std::max(1, count) != 0 ? rows + 1 : rows;
    return std::max(2, std::min(c_.block, 1 + per));
}

bool Dflash2Drafter::draft_batch(const int* sess, const int32_t* anchor, const int64_t* pos, int count, cudaStream_t s,
                                 std::string& err, const kernels::CandidateDraw* draws, int out_bank) {
    if (head_ == nullptr || !batch_plan_valid(sess, count)) {
        err = "dflash2: invalid batch draft slots or missing head";
        return false;
    }
    for (int i = 0; i < count; ++i)
        if (!has_rings(sess[i])) {
            err = "dflash2: a draft for a session without its rings";
            return false;
        }
    if (!retire_scratch(err)) return false;
    ++launch_gen_;
    batch_count_ = 0;
    batch_failed_ = batch_synced_ = false;
    scratch_in_flight_ = true;
    scratch_stream_ = s;
    const auto t0 = std::chrono::steady_clock::now();
    if (lane0_ev_recorded_ && lane0_ev_ != nullptr && cudaStreamWaitEvent(s, lane0_ev_, 0) != cudaSuccess) {
        err = "dflash2: waiting on lane-0 event failed";
        return false;
    }
    if (vocab_map_.on() && !vocab_map_.send(anchor, count, s, "dflash2", err)) return false;   // every pass's anchors in one upload
    blk_ = batch_block(count);
    const int pass = pass_slots(blk_);
    for (int i0 = 0; i0 < count; i0 += pass)
        if (!draft_pass(sess + i0, anchor + i0, pos + i0, std::min(pass, count - i0), i0, s, err,
                        draws != nullptr ? draws + i0 : nullptr, out_bank))
            return false;
    batch_count_ = count;
    if (lane0_ev_ != nullptr) {
        if (cudaEventRecord(lane0_ev_, s) != cudaSuccess) {
            err = "dflash2: recording lane-0 event failed";
            return false;
        }
        lane0_ev_recorded_ = true;
    }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rounds += count;
    return true;
}

// Static-shaped body of draft_pass up through sel_h + head_topk: captured per active slot-set key `[out0, sess[0..count-1]]`
// when use_pos_dev is true (reading each slot's position from the uploaded device pos3 buffer).
bool Dflash2Drafter::emit_draft_pass(const int* sess, const int64_t* pos, int count, int out0, bool use_pos_dev,
                                     cudaStream_t s, std::string& err) {
    const int B = blk_, D1 = B - 1, RB = B * count;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    int32_t* ht = h_meta_ + (size_t) 4 * B * out0;
    if (!draft_ok(cudaMemcpyAsync(tok_, ht, (size_t) RB * 4 * 4, cudaMemcpyHostToDevice, s), err)) return false;
    native_embed()->gather_dev(tok_, RB, x_, s);
    const int32_t* pos3 = tok_ + RB;
    kernels::WindowSegs segs;
    segs.n = count;
    for (int i = 0; i <= count; ++i) segs.row0[i] = i * B;
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    kernels::GqaWindowSeg gs[kernels::kWindowSegsMax];
    std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        wg::norm_pack(x_, D.attn_norm, c_.eps, N, RB, act_, xn_, s);
        {
            const Mat* w[1] = {&D.conv_a};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
        }
        kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_a, act_, RB, N, c_.conv_group, s, &segs);
        {
            const Mat* w[3] = {&D.q, &D.k, &D.v};
            const int64_t r[3] = {AQ, KV, KV};
            float* y[3] = {q_, kb_, vb_};
            gemm(w, r, y, 3, N, act_, RB, lane_[0].ws, s);
        }
        kernels::PrepSegs ps;   // the blocks' q/k preparation and ring writes in one launch
        ps.n = count;
        for (int i = 0; i <= count; ++i) ps.row0[i] = i * B;
        for (int i = 0; i < count; ++i) {
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            ps.kc[i] = rg.k;
            ps.vc[i] = rg.v;
            if (use_pos_dev) {
                ps.cell0[i] = pos3 + (size_t) (i * B) * 3;
                ps.cell_host[i] = 0;
            } else {
                ps.cell_host[i] = pos[i];
            }
            kernels::GqaWindowSeg& g = gs[i];
            g = kernels::GqaWindowSeg{};
            g.k_cache = rg.k;
            g.v_cache = rg.v;
            g.pos0 = use_pos_dev ? 0 : pos[i];
            g.T = B;
            g.hi = use_pos_dev ? B : pos[i] + B;
            g.window = c_.window;
            g.cap = cap_;
            g.causal = c_.causal;
            { std::lock_guard<std::mutex> guard(from_mu_);
              g.min_pos = use_pos_dev ? 0 : std::min(from_[(size_t) sess[i]], pos[i]); }
            g.pos_dev = use_pos_dev ? pos3 + (size_t) (i * B) * 3 : nullptr;
        }
        kernels::attn_qk_prepare_segs(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3, c_.n_head, c_.n_kv, qo_, ps, s,
                                      c_.head_dim, false, cap_);
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, gs, count, att_scr_, att_cells_, nullptr, s, true,
                                      static_cast<uint16_t*>(act_));
        {
            const Mat* w[1] = {&D.o};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            gemm(w, r, y, 1, AQ, act_, RB, lane_[0].ws, s, kernels::q8mma::Table::Projection);
        }
        kernels::dyn_conv2_add(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_a + 2 * N, x_, RB, N, c_.conv_group, s, &segs);
        wg::norm_pack(x_, D.post_norm, c_.eps, N, RB, act_, xn_, s);
        {
            const Mat* w[1] = {&D.conv_f};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
        }
        kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_f, act_, RB, N, c_.conv_group, s, &segs);
        {
            const Mat* w[2] = {&D.gate, &D.up};
            const int64_t r[2] = {c_.ff, c_.ff};
            float* y[2] = {g_, u_};
            gemm(w, r, y, 2, N, act_, RB, lane_[0].ws, s, kernels::q8mma::Table::SwiGLU);
        }
        kernels::swiglu_bf16(g_, u_, act_, RB, c_.ff, c_.ff, s);
        {
            const Mat* w[1] = {&D.down};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            gemm(w, r, y, 1, c_.ff, act_, RB, lane_[0].ws, s, kernels::q8mma::Table::Projection);
        }
        kernels::dyn_conv2_add(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_f + 2 * N, x_, RB, N, c_.conv_group, s, &segs);
    }
    // every row through the head's norm (rows 1 .. B - 1 of each block are the candidates), the selector's projection
    wg::norm_pack(x_, norm_, c_.eps, N, RB, act_, xn_, s);
    {
        const Mat* w[1] = {&sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
    }
    if (topk_scr_ != nullptr) {   // rows 1 .. B - 1 of each block
        kernels::head_topk::run(static_cast<const uint16_t*>(act_), count * D1, B, D1, i8_planes_, i8_scales_, vocab_map_.map(),
                                vocab_map_.on() ? vocab_map_.rows() : n_vocab_, lp_, kernels::kLogprobStride, topk_scr_, s);
    } else {   // the head's logits a block at a time (its rows are one block's)
        for (int i = 0; i < count; ++i) {
            const size_t r1 = (size_t) i * B + 1;
            kernels::native_quantize_q8_1(xn_ + r1 * N, hq_, (int) N, D1, s);
            head_logits(hq_, D1, s);
            kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_ + r1 * kernels::kLogprobStride, lp_scr_, s);
        }
    }
    pdl.reset();
    return true;
}

// One pass of draft_batch: the blocks of slots out0 .. out0 + count - 1 of the call.  Each pass stages its tokens and
// positions in its own part of the pinned metadata and lands its drafts in its own part of the pinned drafts, so no pass
// waits for the one before it on the host.
bool Dflash2Drafter::draft_pass(const int* sess, const int32_t* anchor, const int64_t* pos, int count, int out0, cudaStream_t s,
                                std::string& err, const kernels::CandidateDraw* draws, int out_bank) {
    const int B = blk_, D1 = B - 1, RB = B * count;
    if (count < 1 || RB > rows_max_ || count > kernels::kWindowSegsMax || out0 + count > kBatchSlots) {
        err = "dflash2: a batch draft past the drafter's rows";
        return false;
    }
    // the blocks' tokens (the anchor, then the mask token) and positions, one upload
    int32_t* ht = h_meta_ + (size_t) 4 * B * out0;
    int32_t* hp = ht + RB;
    bool pos_ok = true;
    for (int i = 0; i < count; ++i) {
        if (pos[i] < 0 || pos[i] + B > INT_MAX) pos_ok = false;
        // pos_ok gates the unclamped graph path (emit_draft_pass runs with min_pos=0 there), so this
        // read must hold from_mu_ like every other from_ access: a concurrent skip_prompt_gap (read
        // worker) or forget_before (slot checkpoint) can raise from_[sess] for the same session.
        { std::lock_guard<std::mutex> guard(from_mu_);
          if (from_[(size_t) sess[i]] > 0 && pos[i] - c_.window < from_[(size_t) sess[i]]) pos_ok = false; }
        for (int t = 0; t < B; ++t) {
            ht[i * B + t] = t == 0 ? anchor[i] : c_.mask_id;
            int32_t* p3 = hp + (size_t) (i * B + t) * 3;
            p3[0] = p3[1] = p3[2] = (int32_t) (pos[i] + t);
        }
    }
    bool launched_graph = false;
    if (df_batch_graph_on_ && pos_ok && topk_scr_ != nullptr) {
        std::vector<int> key;
        key.reserve((size_t) count + 1);
        key.push_back(out0);
        key.push_back(B);
        for (int i = 0; i < count; ++i) key.push_back(sess[i]);
        BatchGraph* bg = nullptr;
        for (BatchGraph& g : batch_graphs_)
            if (g.key == key) { bg = &g; break; }
        if (bg == nullptr && batch_graphs_.size() < 16) {
            batch_graphs_.push_back(BatchGraph{key, nullptr, false});
            bg = &batch_graphs_.back();
        }
        if (bg != nullptr && bg->exec != nullptr) {
            if (cudaGraphLaunch(bg->exec, s) == cudaSuccess) {
                launched_graph = true;
            } else {
                const cudaError_t le = cudaGetLastError();
                xolotl::log::warn("xolotl dflash2", "batch draft graph launch failed (%s); falling back to eager",
                                  cudaGetErrorString(le));
                cudaGraphExecDestroy(bg->exec);
                bg->exec = nullptr;
            }
        } else if (!batch_warmed_) {
            batch_warmed_ = true;
        } else if (bg != nullptr && !bg->tried) {
            bg->tried = true;
            size_t vfree = 0, vtot = 0;
            const int64_t min_mb = (int64_t) xolotl::core::exp_flag("df_graph_min_mb", 450);
            const bool vram_ok = xolotl::core::gpu_mem_info(&vfree, &vtot) == cudaSuccess &&
                                 (min_mb <= 0 || vfree >= (size_t) min_mb * 1048576ull);
            if (!vram_ok) {
                (void) cudaGetLastError();
            } else if (!draft_ok(cudaStreamSynchronize(s), err)) {
                return false;
            } else if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                kernels::pdl_count() = 0;
                const bool emitted = emit_draft_pass(sess, pos, count, out0, true, s, err);
                const long pdl_n = kernels::pdl_count();
                cudaGraph_t graph = nullptr;
                const cudaError_t ce = cudaStreamEndCapture(s, &graph);
                if (!emitted) {
                    if (graph != nullptr) cudaGraphDestroy(graph);
                    return false;
                }
                cudaGraphExec_t exec = nullptr;
                size_t nnodes = 0;
                if (ce == cudaSuccess && graph != nullptr) {
                    (void) cudaGraphGetNodes(graph, nullptr, &nnodes);
                    const cudaError_t ie = cudaGraphInstantiateWithFlags(&exec, graph, 0);
                    cudaGraphDestroy(graph);
                    graph = nullptr;
                    if (ie == cudaSuccess && exec != nullptr && cudaGraphUpload(exec, s) == cudaSuccess) {
                        if (!draft_ok(cudaStreamSynchronize(s), err)) {
                            cudaGraphExecDestroy(exec);
                            return false;
                        }
                        bg->exec = exec;
                        xolotl::log::info("xolotl dflash2", "captured batch draft graph (count=%d, %zu nodes, %ld PDL)",
                                          count, nnodes, pdl_n);
                        if (cudaGraphLaunch(exec, s) == cudaSuccess) launched_graph = true;
                    } else {
                        (void) cudaGetLastError();
                        if (exec != nullptr) cudaGraphExecDestroy(exec);
                    }
                } else {
                    if (graph != nullptr) cudaGraphDestroy(graph);
                    (void) cudaGetLastError();
                }
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    if (!launched_graph && !emit_draft_pass(sess, pos, count, out0, false, s, err)) return false;
    const int bk = mapped_shared_ ? (out_bank & 1) : 0;
    const kernels::CandidateDraw* d_draws = nullptr;
    if (draws != nullptr) {
        kernels::CandidateDraw* hd = h_draws_ + out0;
        for (int i = 0; i < count; ++i) {
            hd[i] = draws[i];
            bind_draw_bank(hd[i], sess, i, D1, c_.top_k, q_ids_bank_[bk], q_p_bank_[bk]);
        }
        if (!draft_ok(cudaMemcpyAsync(d_draws_ + out0, hd, (size_t) count * sizeof(*hd), cudaMemcpyHostToDevice, s), err)) return false;
        d_draws = d_draws_ + out0;
    }
    int32_t* pass_ids = ids_bank_[bk] + (size_t) out0 * (size_t) D1;
    float* pass_conf = conf_ + (size_t) out0 * (size_t) D1;
    kernels::candidate_path_slots(lp_ + (size_t) kernels::kLogprobStride, kernels::kLogprobStride, c_.top_k, selh_ + (size_t) c_.rank,
                                  pred_, succ_, c_.rank, tok_, D1, pass_ids, pass_conf, count, (int64_t) B * kernels::kLogprobStride,
                                  (int64_t) B * c_.rank, B, D1, s, {col_of_, pred_all_, succ_all_}, d_draws);
    if (!draft_ok(cudaMemcpyAsync(h_ids_ + (size_t) out0 * D1, pass_ids, (size_t) count * D1 * 4, cudaMemcpyDeviceToHost, s), err) ||
        !draft_ok(cudaMemcpyAsync(h_conf_ + (size_t) out0 * D1, pass_conf, (size_t) count * D1 * 4, cudaMemcpyDeviceToHost, s), err)) return false;
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: batch draft failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::take_batch(uint64_t gen, int i, cudaStream_t s, int32_t* ids, float* conf, int max_n, int& out_n, std::string& err) {
    out_n = 0;
    if (gen == 0 || gen != launch_gen_ || batch_failed_ || i < 0 || i >= batch_count_) {
        err = "dflash2: unavailable batch draft readback";
        return false;
    }
    if (!batch_synced_) {
        scratch_in_flight_ = false;
        batch_failed_ = !draft_ok(cudaStreamSynchronize(s), err);
        if (batch_failed_) return false;
        batch_synced_ = true;
    }
    const int D1 = blk_ - 1, n = std::min(D1, max_n);
    std::copy(h_ids_ + (size_t) i * D1, h_ids_ + (size_t) i * D1 + n, ids);
    std::copy(h_conf_ + (size_t) i * D1, h_conf_ + (size_t) i * D1 + n, conf);
    out_n = n;
    return true;
}

bool Dflash2Drafter::take(cudaStream_t s, int32_t* ids, float* conf, int max_n, int& out_n, std::string& err) {
    out_n = 0;
    scratch_in_flight_ = false;
    if (!draft_ok(cudaStreamSynchronize(s), err)) return false;
    const int n = std::min(drafts(), max_n);
    std::copy(h_ids_, h_ids_ + n, ids);
    std::copy(h_conf_, h_conf_ + n, conf);
    out_n = n;
    return true;
}

}  // namespace xolotl::core
