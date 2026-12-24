// src/models/qwen4exp/decode/dmtp.cpp - the DMTP drafter's runtime: bind, mix, commit, draft and capture.
#include "xolotl/models/qwen4exp/decode/dmtp.hpp"

#include "xolotl/core/device_take.hpp"
#include "xolotl/core/loader.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/kernels/dense_ops.hpp"
#include "xolotl/kernels/elementwise.hpp"
#include "xolotl/kernels/gqa_attn.hpp"
#include "xolotl/kernels/head_topk.hpp"
#include "xolotl/kernels/logprobs.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/kernels/nvfp4_planes.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/kernels/q80_screen.hpp"
#include "xolotl/kernels/window_segs.hpp"
#include "xolotl/log.hpp"
#include "xolotl/models/qwen4exp/decode/dmtp_checks.hpp"
#include "xolotl/models/qwen4exp/decode/native_head.hpp"
#include "xolotl/models/qwen4exp/kernels/dmtp_ops.hpp"
#include "xolotl/models/qwen4exp/kernels/q80_vhead.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <fstream>
#include <vector>

namespace xolotl::core {
namespace wg = xolotl::kernels::wgemm;
namespace dk = xolotl::kernels;

namespace {

constexpr int kGgmlQ8_0 = 8;

}  // namespace

DmtpDrafter::~DmtpDrafter() {
    for (cudaGraphExec_t e : gexec_)
        if (e) cudaGraphExecDestroy(e);
    for (void* p : allocs_) cudaFree(p);
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_conf_) cudaFreeHost(h_conf_);
    for (Lane& ln : lane_)
        if (ln.h_pos) cudaFreeHost(ln.h_pos);
    if (case_hist_) cudaFreeHost(case_hist_);
    if (case_emb_) cudaFreeHost(case_emb_);
    if (case_h_) cudaFreeHost(case_h_);
    if (case_tok_) cudaFreeHost(case_tok_);
    if (own_) cudaStreamDestroy(own_);
    if (early_) cudaStreamDestroy(early_);
    if (early_done_) cudaEventDestroy(early_done_);
}

void* DmtpDrafter::dev(size_t bytes, bool& ok) {
    void* const p = core::device_take(allocs_, bytes, ok);
    if (!p) (void) cudaGetLastError();
    return p;
}

int DmtpDrafter::tap_slot(int64_t l) const {
    for (size_t k = 0; k < c_.targets.size(); ++k)
        if (c_.targets[k] == l) return (int) k;
    return -1;
}

// ---- the case dump (--exp dmtp_case=PATH)

void DmtpDrafter::set_case_dump(std::string path) {
    if (case_path_ == path || case_hist_ != nullptr) return;
    case_path_ = std::move(path);
    const size_t ld = (size_t) tap_ld();
    bool ok = cudaHostAlloc((void**) &case_hist_, (size_t) kCaseRows * ld * 4, cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void**) &case_emb_, (size_t) c_.block * (size_t) n_embd_ * 4, cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void**) &case_h_, (size_t) n_embd_ * 4, cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void**) &case_tok_, (size_t) c_.block * 4, cudaHostAllocDefault) == cudaSuccess;
    if (ok) std::memset(case_hist_, 0, (size_t) kCaseRows * ld * 4);
    if (!ok) {
        xolotl::log::warn("xolotl dmtp", "--exp dmtp_case: the staging buffers failed, no case is written");
        case_path_.clear();
    }
}

// A commit's tap rows to the host history, with their positions (the taps are overwritten by the next window).
void DmtpDrafter::case_note(int lane, int row0, int n, int64_t pos, cudaStream_t s) {
    if (case_path_.empty() || case_dumped_ || n <= 0 || case_n_ + n > kCaseRows) return;
    const size_t ld = (size_t) tap_ld();
    if (cudaMemcpyAsync(case_hist_ + case_n_ * ld, lane_[lane].taps + (size_t) row0 * ld, (size_t) n * ld * 4,
                        cudaMemcpyDeviceToHost, s) != cudaSuccess)
        return;
    for (int t = 0; t < n; ++t) case_pos_.push_back(pos + t);
    case_n_ += n;
}

uint64_t DmtpDrafter::bind_bytes(const DmtpConfig& c, const FileRange& vocab, int64_t n_embd, const NativeHead::Form& head,
                                 int64_t n_vocab) {
    const int B = c.block;
    if (head.i8 && n_embd == kernels::head_topk::kHidden && c.top_k <= kernels::head_topk::kTop)
        return Dflash2VocabMap::plan_bytes(vocab, n_vocab, c.top_k, B);
    if (head.type == kGgmlQ8_0 && (!head.planes || n_embd == 2048) && kernels::q80_screen_supported((int) n_embd))
        return kernels::q80_screen_bytes((int) n_embd, n_vocab) + kernels::q80_screen_topk_scratch_bytes(n_vocab, B);
    return (uint64_t) B * (uint64_t) n_vocab * 4 + kernels::row_logprobs_scratch_floats(B, (int) n_vocab) * 4;
}

bool DmtpDrafter::bind(const NativeHead* head, int64_t n_vocab, std::string& err) {
    if (head == nullptr) { head_ = nullptr; return true; }   // the block forward alone
    if (!head->loaded() || (head->i8p() == nullptr && !head->planes() && !kernels::native_mmvq_supported(head->type()))) {
        err = "dmtp: the target's head is not in a form the drafter reads";
        return false;
    }
    if (sel_rows_ != n_vocab) { err = "dmtp: the selector's vocabulary is not the target's"; return false; }
    head_ = head;
    n_vocab_ = n_vocab;
    bool ok = true;
    const int B = c_.block;
    if (head->i8p() != nullptr && n_embd_ == kernels::head_topk::kHidden && c_.top_k <= kernels::head_topk::kTop) {
        if (!vocab_map_.init(vocab_, n_vocab, c_.top_k, "dmtp", err)) return false;
        const int64_t scored = vocab_map_.on() ? vocab_map_.rows() : n_vocab;
        topk_scr_ = dev(kernels::head_topk::scratch_bytes(scored, B), ok);
        if (!ok) { err = "dmtp: out of device memory for the head's top-k scratch"; return false; }
        i8_planes_ = static_cast<const uint8_t*>(head->i8p());
        i8_scales_ = reinterpret_cast<const float*>(i8_planes_ + (((size_t) n_vocab * (size_t) n_embd_ + 15) & ~(size_t) 15));
        return true;
    }
    if (head->weights() == nullptr) { err = "dmtp: the int8 head's top-k takes a 2048-wide model and top_k 16 or less"; return false; }
    // the other heads score the whole vocabulary: a list given on its own (--draft-vocab) is refused, not ignored
    if (vocab_.held) { err = "dmtp: --draft-vocab: this head scores the whole vocabulary"; return false; }
    if (head->type() == kGgmlQ8_0 && (!head->planes() || n_embd_ == 2048) &&
        kernels::q80_screen_supported((int) n_embd_)) {   // screened through a 2-bit copy
        screen_ = dev(kernels::q80_screen_bytes((int) n_embd_, n_vocab), ok);
        screen_scr_ = dev(kernels::q80_screen_topk_scratch_bytes(n_vocab, B), ok);
        if (!ok) { err = "dmtp: out of device memory for the head's 2-bit copy"; return false; }
        kernels::q80_screen_pack(head->weights(), (int) n_embd_, n_vocab, screen_, nullptr, head->planes());
        if (cudaDeviceSynchronize() != cudaSuccess) { err = "dmtp: the head's 2-bit copy failed"; return false; }
        return true;
    }
    logits_ = (float*) dev((size_t) B * n_vocab * 4, ok);
    lp_scr_ = (float*) dev(kernels::row_logprobs_scratch_floats(B, (int) n_vocab) * 4, ok);
    if (!ok) { err = "dmtp: out of device memory for the head's rows"; return false; }
    return true;
}

void DmtpDrafter::note_prompt(const int32_t* ids, int64_t n) {
    vocab_map_.note_prompt(ids, n);
}

void DmtpDrafter::gemm(const Mat* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act, int T,
                       const kernels::wgemm::Workspace& ws, cudaStream_t s) const {
    gemm(wg::Format::Bf16, w, rows, y, n, K, act, T, ws, s);
}

void DmtpDrafter::gemm(wg::Format fmt, const Mat* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act,
                       int T, const kernels::wgemm::Workspace& ws, cudaStream_t s) const {
    wg::Call cl;
    cl.fmt = fmt;
    cl.K = K;
    cl.n = n;
    for (int i = 0; i < n; ++i) cl.m[i] = {w[i].w, rows[i], w[i].scale, y[i], rows[i]};
    wg::gemm(cl, act, T, ws, s);
}

void DmtpDrafter::mix(const Mixer& m, const Mat& inject, int T, cudaStream_t s, float* out, int row0) {
    const int64_t N = n_embd_, wide = (int64_t) c_.hc * N, lr = c_.hc_lowrank;
    dk::dmtp_hc_norm(x_ + (size_t) row0 * wide, m.norm, c_.eps, T, c_.hc, N, xhat_, s);
    wg::pack(xhat_, wide, wide, T, act_, s);
    {
        const Mat w[2] = {m.down, inject};
        const int64_t r[2] = {lr, c_.hc};
        float* y[2] = {z_, inject_};
        if (small_ == wg::Format::Bf16) {   // the down and the inject rows in one call
            gemm(w, r, y, inject.w != nullptr ? 2 : 1, wide, act_, T, lane_[0].ws, s);
        } else {   // the inject rows stay BF16: the two products run apart, both from the same packed rows
            gemm(small_, w, r, y, 1, wide, act_, T, lane_[0].ws, s);
            if (inject.w != nullptr) {
                const Mat wi[1] = {inject};
                const int64_t ri[1] = {c_.hc};
                float* yi[1] = {inject_};
                gemm(wg::Format::Bf16, wi, ri, yi, 1, wide, act_, T, lane_[0].ws, s);
            }
        }
    }
    dk::dmtp_gate_pre(z_, T, lr, c_.hc, gate_, s);
    wg::pack(gate_, lr, lr, T, act_, s);
    {
        const Mat w[1] = {m.up};
        const int64_t r[1] = {wide};
        float* y[1] = {mixw_};
        gemm(small_, w, r, y, 1, lr, act_, T, lane_[0].ws, s);
    }
    dk::dmtp_mix_mean(mixw_, xhat_, T, c_.hc, N, out, s);
}

bool DmtpDrafter::commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err) {
    if (n <= 0) return true;
    if (lane < 0 || lane > 1 || sess < 0 || (size_t) sess >= rings_.size() || row0 < 0 || row0 + n > kTapRows) {
        err = "dmtp: a commit outside the drafter's rows";
        return false;
    }
    Lane& ln = lane_[lane];
    if (lane == 1) s = own_;
    case_note(lane, row0, n, pos, s);
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    // the staging is a ring: lane 0's stream is synced each round (take), lane 1's commits return once run, and the rows
    // committed between two syncs are far fewer than the ring holds
    if (ln.at + n > (int64_t) kStages * kTapRows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += n;
    for (int t = 0; t < n; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(ln.pos3, hp, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s);
    const kernels::PdlScope pdl(true, true);
    wg::pack(ln.taps + (size_t) row0 * K, K, K, n, ln.act, s);
    {
        const Mat w[1] = {fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(small_, w, r, y, 1, K, ln.act, n, ln.ws, s);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, n, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.rotary;
    rope.theta = c_.theta;
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const Mat w[2] = {D.k, D.v};
        const int64_t r[2] = {KV, KV};
        float* y[2] = {ln.kb, ln.vb};
        gemm(big_, w, r, y, 2, N, ln.act, n, ln.ws, s);
        const Ring& rg = rings_[(size_t) sess][(size_t) l];
        kernels::attn_qk_prepare(nullptr, ln.kb, ln.vb, nullptr, D.k_norm, c_.eps, rope, ln.pos3, n, 0, c_.n_kv, nullptr, rg.k,
                                 rg.v, pos, s, c_.head_dim, false, rg.cap);
    }
    if (lane == 1 && cudaStreamSynchronize(s) != cudaSuccess) { err = "dmtp: a prompt commit failed"; return false; }
    if (cudaGetLastError() != cudaSuccess) { err = "dmtp: commit failed on the device"; return false; }
    return true;
}

bool DmtpDrafter::commit_after(cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err) {
    if (cudaStreamWaitEvent(early_, after, 0) != cudaSuccess) { err = "dmtp: an early commit could not wait"; return false; }
    if (!commit(0, sess, 0, n, pos, early_, err)) return false;
    if (cudaEventRecord(early_done_, early_) != cudaSuccess || cudaStreamWaitEvent(s, early_done_, 0) != cudaSuccess) {
        err = "dmtp: an early commit could not be joined";
        return false;
    }
    return true;
}

bool DmtpDrafter::commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count, cudaStream_t s,
                                std::string& err) {
    int T = 0;
    for (int i = 0; i < count; ++i) {
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || row0[i] < 0 || n[i] < 0 || row0[i] + n[i] > kTapRows) {
            err = "dmtp: a commit outside the drafter's rows";
            return false;
        }
        T = std::max(T, row0[i] + n[i]);
    }
    if (T == 0) return true;
    Lane& ln = lane_[0];
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    for (int i = 0; i < count; ++i) case_note(0, row0[i], n[i], pos[i], s);
    if (ln.at + T > (int64_t) kStages * kTapRows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += T;
    for (int t = 0; t < T; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = 0;   // rows no slot keeps: projected, not stored
    for (int i = 0; i < count; ++i)
        for (int t = 0; t < n[i]; ++t) {
            int32_t* h = hp + (size_t) (row0[i] + t) * 3;
            h[0] = h[1] = h[2] = (int32_t) (pos[i] + t);
        }
    cudaMemcpyAsync(ln.pos3, hp, (size_t) T * 3 * 4, cudaMemcpyHostToDevice, s);
    const kernels::PdlScope pdl(true, true);
    wg::pack(ln.taps, K, K, T, ln.act, s);
    {
        const Mat w[1] = {fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(small_, w, r, y, 1, K, ln.act, T, ln.ws, s);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, T, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.rotary;
    rope.theta = c_.theta;
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const Mat w[2] = {D.k, D.v};
        const int64_t r[2] = {KV, KV};
        float* y[2] = {ln.kb, ln.vb};
        gemm(big_, w, r, y, 2, N, ln.act, T, ln.ws, s);
        for (int i = 0; i < count; ++i) {
            if (n[i] <= 0) continue;
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            kernels::attn_qk_prepare(nullptr, ln.kb + (size_t) row0[i] * KV, ln.vb + (size_t) row0[i] * KV, nullptr, D.k_norm,
                                     c_.eps, rope, ln.pos3 + (size_t) row0[i] * 3, n[i], 0, c_.n_kv, nullptr, rg.k, rg.v,
                                     pos[i], s, c_.head_dim, false, rg.cap);
        }
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dmtp: commit failed on the device"; return false; }
    return true;
}

bool DmtpDrafter::draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err) {
    if (sess < 0 || (size_t) sess >= rings_.size()) {
        err = "dmtp: a draft for a session the drafter does not hold";
        return false;
    }
    if (native_embed() == nullptr) { err = "dmtp: the target's embedding is not the native table"; return false; }
    if (head_ == nullptr) { err = "dmtp: a draft before the target's head is bound"; return false; }
    if (gexec_[(size_t) sess] == nullptr) { err = "dmtp: a draft before the graphs are captured"; return false; }
    const int B = c_.block;
    h_meta_[0] = anchor;
    h_meta_[1] = -1;   // T1 comes from the MTP on the device: the graph's copy lands it in the block
    for (int j = 2; j < B; ++j) h_meta_[j] = c_.mask_id + j - 1;   // consecutive mask ids
    // a window keeps drafts (scored tokens), then the anchor: the one kept token the rows may lack
    if (vocab_map_.on() && !vocab_map_.send(&anchor, 1, s, "dmtp", err)) return false;
    const bool dumped = draft_launch(sess, emb_, h_mtp_src_, pos, s, true, err);
    if (dumped && !case_dumped_ && !case_path_.empty() && rounds >= 50 && case_n_ == pos && !case_pos_.empty() &&
        case_pos_.back() == pos - 1) {   // the context's every position is on the host: this round is the case
        case_dumped_ = cudaMemcpyAsync(case_tok_, tok_, (size_t) B * 4, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                       cudaMemcpyAsync(case_emb_, emb_, (size_t) B * (size_t) n_embd_ * 4, cudaMemcpyDeviceToHost, s) ==
                       cudaSuccess &&
                       cudaMemcpyAsync(case_h_, h_mtp_src_, (size_t) n_embd_ * 4, cudaMemcpyDeviceToHost, s) == cudaSuccess;
        case_at_pos_ = pos;
    }
    return dumped;
}

// The block: the T1 conditioner (delta = up (down (RMSNorm (h_mtp)))), then the layers, then the head and the
// selector over the scored rows (the walk starts from T1, read on the device).  The draft graph's body.
void DmtpDrafter::block_seq(int sess, const float* emb, const float* h_mtp, cudaStream_t s) {
    const int B = c_.block, Dn = drafts();
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim, cr = c_.cond_rank;
    const int groups = (int) (N / c_.conv_group);
    const kernels::PdlScope pdl(true, true);
    // the T1 conditioner: delta = up (down (RMSNorm (h_mtp))), no activation
    dk::dmtp_conditioner_norm(h_mtp, cond_norm_, c_.cond_eps, N, hn_, s);
    wg::pack(hn_, N, N, 1, act_, s);
    {
        const Mat w[1] = {cond_down_};
        const int64_t r[1] = {cr};
        float* y[1] = {cd_};
        gemm(small_, w, r, y, 1, N, act_, 1, lane_[0].ws, s);
    }
    wg::pack(cd_, cr, cr, 1, act_, s);
    {
        const Mat w[1] = {cond_up_};
        const int64_t r[1] = {N};
        float* y[1] = {delta_};
        gemm(small_, w, r, y, 1, cr, act_, 1, lane_[0].ws, s);
    }
    dk::dmtp_block_init(emb, delta_, c_.t1_slot, B, c_.hc, N, x_, s);
    kernels::WindowSegs segs;
    segs.n = 1;
    segs.row0[1] = B;
    kernels::RopeSpec rope;
    rope.rot = c_.rotary;
    rope.theta = c_.theta;
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const Ring& rg = rings_[(size_t) sess][(size_t) l];
        const auto conv = [&](const Mat& kp, const float* base) {
            const Mat w[1] = {kp};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(small_, w, r, y, 1, N, act_, B, lane_[0].ws, s);
            kernels::dyn_conv2_bf16(mixed_, dyn_, 4LL * groups, base, act_, B, N, c_.conv_group, s, &segs);
        };
        // attention, between the convolution's two halves; its inject products from the normed streams
        mix(D.mix_a, D.inject_a, B, s, mixed_);
        wg::pack(mixed_, N, N, B, act_, s);
        conv(D.conv_a, D.base_a);
        {
            const Mat w[3] = {D.q, D.k, D.v};
            const int64_t r[3] = {2 * AQ, KV, KV};
            float* y[3] = {qfull_, kb_, vb_};
            gemm(big_, w, r, y, 3, N, act_, B, lane_[0].ws, s);
        }
        // the rope positions and the block's cell0 read on the device (the staging copies land them per round)
        kernels::attn_qk_prepare(qfull_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3_, B, c_.n_head, c_.n_kv, qo_,
                                 rg.k, rg.v, 0, s, c_.head_dim, true, rg.cap, pos3_ + B * 3);
        kernels::GqaWindowSeg gs;
        gs.k_cache = rg.k;
        gs.v_cache = rg.v;
        gs.pos_dev = pos3_ + B * 3;   // the block's pos0 from the device: hi = pos0 + T, base 0
        gs.T = B;
        gs.hi = B;
        gs.window = D.full ? rg.cap : c_.window + 1;   // anchor-relative: the anchor and `window` rows before it
        gs.cap = rg.cap;
        gs.causal = c_.causal;
        gs.min_pos = 0;
        gs.block = true;   // every row shares the anchor's window
        // the sliding layers' budget is their ring (a window and a block past it); the full layer's the context
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, &gs, 1, att_scr_, D.full ? att_cells_ : rg.cap, ao_, s, true);
        kernels::attn_gate(ao_, qfull_, ga_, B, c_.n_head, s);

        wg::pack(ga_, AQ, AQ, B, act_, s);
        {
            const Mat w[1] = {D.o};
            const int64_t r[1] = {N};
            float* y[1] = {out_};
            gemm(big_, w, r, y, 1, AQ, act_, B, lane_[0].ws, s);
        }
        kernels::dyn_conv2(out_, dyn_ + 2 * groups, 4LL * groups, D.base_a + 2 * N, y_, B, N, c_.conv_group, s, &segs);
        dk::dmtp_hc_combine_inj(x_, y_, inject_, B, c_.hc, N, 0.0f, s);
        // the MLP, likewise, its output clamped
        mix(D.mix_m, D.inject_m, B, s, mixed_);
        wg::pack(mixed_, N, N, B, act_, s);
        conv(D.conv_f, D.base_f);
        const void* act_down = act_;
        if (big_ == wg::Format::Nvfp4) {   // the pair's epilogue writes h as down's bf16 rows
            wg::Call cl;
            cl.fmt = big_;
            cl.K = N;
            cl.n = 2;
            cl.epi = wg::Epilogue::SwiGLU;
            cl.m[0] = {D.gate.w, c_.ff, D.gate.scale, nullptr, c_.ff};
            cl.m[1] = {D.up.w, c_.ff, D.up.scale, nullptr, c_.ff};
            cl.act_out = act_h_;
            wg::gemm(cl, act_, B, lane_[0].ws, s);
            act_down = act_h_;
        } else {
            const Mat w[2] = {D.gate, D.up};
            const int64_t r[2] = {c_.ff, c_.ff};
            float* y[2] = {g_, u_};
            gemm(big_, w, r, y, 2, N, act_, B, lane_[0].ws, s);
            kernels::swiglu_scaled(g_, u_, nullptr, nullptr, h_, B, c_.ff, c_.ff, s);
            wg::pack(h_, c_.ff, c_.ff, B, act_, s);
        }
        {
            const Mat w[1] = {D.down};
            const int64_t r[1] = {N};
            float* y[1] = {out_};
            gemm(big_, w, r, y, 1, c_.ff, act_down, B, lane_[0].ws, s);
        }
        kernels::dyn_conv2(out_, dyn_ + 2 * groups, 4LL * groups, D.base_f + 2 * N, y_, B, N, c_.conv_group, s, &segs);
        dk::dmtp_hc_combine_inj(x_, y_, inject_, B, c_.hc, N, c_.clip, s);
    }
    // the final mixer's rows are the hidden the head scores: only the scored rows
    mix(final_, Mat{}, Dn, s, hidden_ + (size_t) c_.scored_first * N, c_.scored_first);
    if (head_ != nullptr) {
        const float* rows = debug_hidden();
        wg::pack(rows, N, N, Dn, act_, s);
        if (topk_scr_ != nullptr) {
            kernels::head_topk::run(static_cast<const uint16_t*>(act_), Dn, Dn, Dn, i8_planes_, i8_scales_,
                                    vocab_map_.map(), vocab_map_.on() ? vocab_map_.rows() : n_vocab_, lp_,
                                    kernels::kLogprobStride, topk_scr_, s);
        } else {
            kernels::native_quantize_q8_1(rows, hq_, (int) N, Dn, s);
            if (screen_ != nullptr) {
                kernels::q80_screen_topk(screen_, head_->weights(), hq_, (int) N, n_vocab_, Dn, c_.top_k, screen_scr_, lp_,
                                         kernels::kLogprobStride, s, head_->planes());
            } else {
                if (head_->planes())
                    kernels::q80p_mmvq(head_->weights(), hq_, logits_, (int) N, (int) n_vocab_, Dn, s);
                else
                    kernels::native_mmvq(head_->type(), head_->weights(), hq_, logits_, (int) N, (int) n_vocab_, Dn, s);
                kernels::row_logprobs(logits_, Dn, (int) n_vocab_, picks_, c_.top_k, lp_, lp_scr_, s);
            }
        }
        {
            const Mat w[1] = {sel_h_};
            const int64_t r[1] = {c_.rank};
            float* y[1] = {selh_};
            gemm(w, r, y, 1, N, act_, Dn, lane_[0].ws, s);
        }
        kernels::CandidateDraw draw;
        kernels::candidate_path(lp_, kernels::kLogprobStride, c_.top_k, selh_, pred_, succ_, c_.rank, tok_ + c_.t1_slot, Dn, ids_,
                                conf_, draw, s);
    }
}

// The session's draft graph, captured on the drafter's own stream (the rings' pointers and the MTP's outputs bake
// in; a graph launches on any stream).  `staged`: the serving round — the tokens' staging, the MTP's T1, the gather
// and the round's outputs are nodes too; else the bare block (the test's entry).
bool DmtpDrafter::capture(int sess, bool staged, const float* emb, const float* h_mtp, std::string& err) {
    const int B = c_.block, Dn = drafts();
    if (staged && !mask_x_set_) {
        std::vector<int32_t> mk((size_t) (B - 2));
        for (int j = 2; j < B; ++j) mk[(size_t) (j - 2)] = c_.mask_id + j - 1;
        cudaMemcpyAsync(tok_ + 2, mk.data(), (size_t) (B - 2) * 4, cudaMemcpyHostToDevice, own_);
        native_embed()->gather_dev(tok_ + 2, B - 2, mask_x_, own_);
        cudaStreamSynchronize(own_);
        mask_x_set_ = true;
    }
    bool ok = cudaStreamBeginCapture(own_, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
    if (ok) {
        // the staging is mapped memory the host writes per round: the copies read it at execution
        dk::copy_i32_from_mapped(tok_, m_meta_, B, own_);
        dk::copy_i32_from_mapped(pos3_, m_meta_ + 8, B * 3 + 1, own_);
        if (staged) {
            dk::copy_i32_from_mapped(tok_ + c_.t1_slot, t1_tok_, 1, own_);   // T1 from the MTP's round
            dk::copy_i32_from_mapped((int32_t*) t1p_, (const int32_t*) t1_prob_, 1, own_);   // its chance
            native_embed()->gather_dev(tok_, 2, emb_, own_);
            cudaMemcpyAsync(emb_ + 2 * n_embd_, mask_x_, (size_t) (B - 2) * (size_t) n_embd_ * 4, cudaMemcpyDeviceToDevice, own_);
        }
        block_seq(sess, staged ? emb_ : emb, h_mtp, own_);
        if (staged && head_ != nullptr) {   // the round's outputs: T1 and its chance first, then the drafts'
            dk::copy_i32_from_mapped(m_ids_, tok_ + c_.t1_slot, 1, own_);
            dk::copy_i32_from_mapped(m_ids_ + 1, ids_, Dn, own_);
            dk::copy_i32_from_mapped((int32_t*) m_conf_, (const int32_t*) t1p_, 1, own_);
            dk::copy_i32_from_mapped((int32_t*) (m_conf_ + 1), (const int32_t*) conf_, Dn, own_);
        }
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(own_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        err = "dmtp: begin capture";
        return false;
    }
    if (ce != cudaSuccess || cudaGraphInstantiate(&gexec_[(size_t) sess], graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("dmtp: draft capture: ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphDestroy(graph);
    // an explicit upload: the first launch's implicit one would run mid-round
    cudaGraphUpload(gexec_[(size_t) sess], own_);
    cudaStreamSynchronize(own_);
    return true;
}

bool DmtpDrafter::draft_launch(int sess, const float* emb, const float* h_mtp, int64_t pos, cudaStream_t s, bool staged,
                               std::string& err) {
    if (sess < 0 || (size_t) sess >= rings_.size()) {
        err = "dmtp: a draft for a session the drafter does not hold";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int B = c_.block;
    for (int t = 0; t < B; ++t) {
        int32_t* h = h_meta_ + 8 + 3 * t;
        h[0] = h[1] = h[2] = (int32_t) (pos + t);
    }
    h_meta_[8 + 3 * B] = (int32_t) pos;   // the block's cell0, the staging's last int
    if (gexec_[(size_t) sess] == nullptr && !capture(sess, staged, emb, h_mtp, err)) return false;
    if (cudaGraphLaunch(gexec_[(size_t) sess], s) != cudaSuccess) {
        err = std::string("dmtp: draft launch: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dmtp: draft failed on the device"; return false; }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    return true;
}

bool DmtpDrafter::draft_core(int sess, const float* emb, const float* h_mtp, int64_t pos, cudaStream_t s, std::string& err) {
    if (head_ != nullptr && vocab_map_.on() && !vocab_map_.send(nullptr, 0, s, "dmtp", err)) return false;
    return draft_launch(sess, emb, h_mtp, pos, s, false, err);
}

int DmtpDrafter::take(cudaStream_t s, int32_t* ids, float* conf, int max_n) {
    cudaStreamSynchronize(s);
    if (case_dumped_) {   // the stream is synced: the case's rows are on the host
        case_write(case_at_pos_);
        case_dumped_ = false;
    }
    const int n = head_ != nullptr ? std::min(1 + drafts(), max_n) : 0;
    std::copy(h_ids_, h_ids_ + n, ids);
    std::copy(h_conf_, h_conf_ + n, conf);
    return n;
}

void DmtpDrafter::set_draft_sources(const int32_t* t1_tok, const float* t1_prob, const float* h_mtp) {
    t1_tok_ = t1_tok;
    t1_prob_ = t1_prob;
    h_mtp_src_ = h_mtp;
}

bool DmtpDrafter::prewarm(std::string& err) {
    if (!loaded_) { err = "dmtp: the drafter is not loaded"; return false; }
    if (t1_tok_ == nullptr || t1_prob_ == nullptr || h_mtp_src_ == nullptr) {
        err = "dmtp: the MTP's draft outputs are not wired";
        return false;
    }
    size_t fb0 = 0, fb1 = 0, tb = 0;
    xolotl::core::gpu_mem_info(&fb0, &tb);
    for (int sess = 0; (size_t) sess < rings_.size(); ++sess)
        if (!capture(sess, true, nullptr, h_mtp_src_, err)) return false;
    xolotl::core::gpu_mem_info(&fb1, &tb);
    xolotl::log::info("xolotl dmtp", "draft graphs: %d sessions, %d KiB", (int) rings_.size(),
                      (int) ((fb0 - fb1) >> 10));
    return true;
}

}  // namespace xolotl::core
