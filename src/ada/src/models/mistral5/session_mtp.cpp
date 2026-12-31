// src/models/mistral5/session_mtp.cpp - the MTP block: its caches over the conversation's rows (each position's entry
// reads the next token's embedding and the model's final state there) and its chain of drafts after an anchor.
#include "models/mistral5/session_internal.hpp"

#include "xolotl/core/window_sync.hpp"
#include "xolotl/kernels/mx_screen.hpp"
#include "xolotl/kernels/logprobs.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/kernels/row_norm.hpp"
#include "xolotl/kernels/sampler.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <stdexcept>

namespace xolotl::models::mistral5 {
namespace bk = xolotl::kernels;

// The MTP caches of positions pos0 .. pos0 + rows: row i reads the embedding of next[i] and the final state h[i].
bool Session::mtp_history(Work& w, int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err) {
    const MtpWeights& mt = *m_.mtp();
    const int E = g_.n_embd;
    const bool chunk = &w != &w_;
    for (int r0 = 0; r0 < rows; r0 += w.R) {
        const int n = std::min(w.R, rows - r0);
        if (chunk) prompt_->stage(next + r0, n, pos0 + r0, stream_);
        else stage(w, next + r0, n, pos0 + r0);
        embed_rows(m_.embedding(), w.io, n, E, w.xr, stream_);
        mtp_concat(w.xr, h + (size_t) r0 * E, mt.enorm, mt.hnorm, g_.rms_eps, n, E, w.proj, stream_);   // proj: 2 E a row and more
        mx8(w, mt.eh, w.proj, n, w.xf);
        bk::rms_norm_rows(w.xf, mt.attn_norm, n, E, g_.rms_eps, w.xa, stream_);
        sdsa_keys(w, mt.sdsa, mtp_cache_, w.xa, n, w.io + w.R, true);
    }
    return check(err);
}

// The chain of `n` drafts of `rows` slots, a row each (the segments segs_ name, launches only), on the batch window's scratch:
// draft_chain's steps on the window kernels, each slot's attention on its own MTP cache.
void Session::draft_rows(int rows, int n, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    BatchScratch& b = m_.batch();
    Work& w = b.w;
    const int E = g_.n_embd, S = m_.batch_rows();
    const float eps = g_.rms_eps;
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    for (int j = 0; j < n; ++j) {
        const int32_t* pos = b.dr.io + (size_t) j * S;
        const int32_t* tok = b.dr.io + (size_t) (kMaxDrafts + j) * S;
        int32_t* pick = b.dr.io + (size_t) (kMaxDrafts + 1 + j) * S;
        embed_rows(m_.embedding(), tok, rows, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? b.dr.hin : w.hn, mt.enorm, mt.hnorm, eps, rows, E, b.dr.cat, stream_);
        mx8(w, mt.eh, b.dr.cat, rows, b.dr.x);
        bk::rms_norm_rows(b.dr.x, mt.moe.norm, rows, E, eps, w.xr, stream_);
        bk::rms_norm_rows(b.dr.x, mt.attn_norm, rows, E, eps, w.xa, stream_);
        sdsa(w, mt.sdsa, mtp_cache_, w.xa, rows, pos, keys, w.upd, false, kMtpState);
        add(b.dr.x, w.upd, b.dr.res, (int64_t) rows * E, stream_);
        bk::rms_norm_rows(b.dr.res, mt.ffn_norm, rows, E, eps, w.xf, stream_);
        shared_expert(w, mt.moe, w.xf, rows, w.upd);
        moe(w, mt.moe, w.xr, rows, false, w.routed);
        add(w.routed, w.upd, w.upd, (int64_t) rows * E, stream_);
        add(w.upd, b.dr.res, w.upd, (int64_t) rows * E, stream_);
        bk::rms_norm_rows(w.upd, mt.norm, rows, E, eps, w.hn, stream_);
        const Mx8& head = m_.draft_head();
        mx8(w, head, w.hn, rows, b.logits);
        float* lp = b.dr.lp + (size_t) j * S * bk::kLogprobStride;   // a subset's probabilities side by side
        if (m_.draft_map() && bk::sample_greedy_top_prob(b.logits, rows, (int) head.rows, m_.draft_map(), pick, lp, stream_))
            continue;
        if (m_.draft_map()) throw std::runtime_error("the draft head's pick needs thread-block clusters");
        bk::sample_tokens(b.logits, rows, (int) head.rows, nullptr, 0, greedy, pick, stream_);
        bk::row_logprobs(b.logits, rows, (int) head.rows, pick, 0, lp, b.dr.lp_scr, stream_);
    }
}

model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                                   int count) {
    if (count <= 1 || !m_.mtp() || m_.batch_rows() < count) return model::ModelSession::draft_batch(peers, anchors, pos, n, count);
    BatchScratch& b = m_.batch();
    const int S = m_.batch_rows();
    std::vector<Session*> on;
    std::vector<int> at;   // the peers' indices
    int most = 0;
    for (int i = 0; i < count; ++i) {
        Session* s = static_cast<Session*>(peers[i]);
        int k = n[i];
        if (model::Result r = s->draft_ready(pos[i], k); !r.ok()) return r;
        if (k == 0) continue;
        m_.draft_ctx(nullptr, 0, anchors[i], stream_);
        s->ds_.pending = k;
        on.push_back(s), at.push_back(i);
        most = std::max(most, k);
    }
    // a row of fewer drafts runs the chain's later steps too, its keys at positions its cells must back
    for (size_t r = 0; r < on.size();) {
        const int i = at[r];
        if (on[r]->ds_.pending == most || (pos[i] + most <= m_.context() && on[r]->ensured(pos[i] + most).ok())) {
            ++r;
            continue;
        }
        on[r]->ds_.pending = 0;
        on.erase(on.begin() + (std::ptrdiff_t) r), at.erase(at.begin() + (std::ptrdiff_t) r);
    }
    int64_t most_keys = 1;
    for (size_t r = 0; r < on.size(); ++r) {
        const int i = at[r];
        for (int j = 0; j < kMaxDrafts; ++j) b.dr.io_h[(size_t) j * S + r] = (int32_t) (pos[i] - 1 + j);
        b.dr.io_h[(size_t) kMaxDrafts * S + r] = anchors[i];
        cudaMemcpyAsync(b.dr.hin + r * (size_t) g_.n_embd, on[r]->h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
        const int64_t sg_keys = on[r]->keys_of(pos[i] + most - 2);
        most_keys = std::max(most_keys, sg_keys);
        segs_.push_back({on[r], (int) r, 1, pos[i], sg_keys});
    }
    if (on.empty()) return {};
    const int rows = (int) on.size();
    std::string err;
    const auto fail = [&](const std::string& e) {
        segs_.clear();
        for (Session* s : on) s->ds_.pending = 0;
        return model::Result{model::Status::Error, "mistral5: the drafter: " + e};
    };
    cudaMemcpyAsync(b.dr.io, b.dr.io_h, (size_t) (kMaxDrafts + 1) * S * 4, cudaMemcpyHostToDevice, stream_);
    const int slot = (int) (b.stage_n++ % kStage);   // the MTP caches' row table, staged as a window's
    core::window_sync::host_sync(b.stage_ev[slot]);
    stage_row_kv(slot, true);
    cudaEventRecord(b.stage_ev[slot], stream_);
    if (!m_.experts()->begin_window(stream_, err, true)) return fail(err);
    try {
        const bk::PdlScope pdl(true, true);
        draft_rows(rows, most, most_keys);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
    segs_.clear();
    for (int r = 0; r < rows; ++r) {   // each slot's picks and their log probabilities, read by its draft_end
        Drafts& d = on[(size_t) r]->ds_;
        cudaMemcpy2DAsync(d.io_h + kMaxDrafts + 1, 4, b.dr.io + (size_t) (kMaxDrafts + 1) * S + r, (size_t) S * 4, 4,
                          (size_t) d.pending, cudaMemcpyDeviceToHost, stream_);
        cudaMemcpy2DAsync(d.lp_h, bk::kLogprobStride * 4, b.dr.lp + (size_t) r * (m_.draft_map() ? 1 : bk::kLogprobStride),
                          (size_t) S * bk::kLogprobStride * 4, bk::kLogprobStride * 4, (size_t) d.pending, cudaMemcpyDeviceToHost,
                          stream_);
    }
    return {};
}

// `n` drafts in a chain (launches only): step j at position io[j] embeds token io[kMaxDrafts + j] beside the state (the
// model's at the anchor's row before for the first step, the block's own after), runs the block and draws its pick
// greedily with its log probability.
void Session::draft_chain(int n, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    Work& w = ds_.w;
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    // On one card the block's experts off it come from the CPU pool as a window's do: one row's few experts cost it far less
    // than the accepted drafts they bring. Beside a second card they add nothing (moe_route).
    const bool full = !m_.experts()->peer();
    for (int j = 0; j < n; ++j) {
        const int32_t* pos = ds_.io + j;
        const int32_t* tok = ds_.io + kMaxDrafts + j;
        embed_rows(m_.embedding(), tok, 1, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? ds_.hin : w.hn, mt.enorm, mt.hnorm, eps, 1, E, ds_.cat, stream_);
        mx8(w, mt.eh, ds_.cat, 1, ds_.x);
        bk::rms_norm_rows(ds_.x, mt.moe.norm, 1, E, eps, w.xr, stream_);
        // the routed experts read the block's input before its mixer: they run on the side stream beside the attention and
        // the shared expert (as a window's blocks)
        cudaEventRecord(fork_ev_, stream_);
        cudaStreamWaitEvent(side_, fork_ev_, 0);
        std::swap(stream_, side_);
        moe_start(w, mt.moe, w.xr, 1, full);
        std::swap(stream_, side_);
        cudaEventRecord(join_ev_, side_);
        bk::rms_norm_rows(ds_.x, mt.attn_norm, 1, E, eps, w.xa, stream_);
        sdsa(w, mt.sdsa, mtp_cache_, w.xa, 1, pos, keys, w.upd);
        add(ds_.x, w.upd, ds_.res, E, stream_);
        bk::rms_norm_rows(ds_.res, mt.ffn_norm, 1, E, eps, w.xf, stream_);
        shared_expert(w, mt.moe, w.xf, 1, w.upd);
        cudaStreamWaitEvent(stream_, join_ev_, 0);
        moe_finish(w, mt.moe, 1, full, w.routed);
        add(w.routed, w.upd, w.upd, E, stream_);
        add(w.upd, ds_.res, w.upd, E, stream_);
        bk::rms_norm_rows(w.upd, mt.norm, 1, E, eps, w.hn, stream_);
        // the draft head through its 2-bit copy: the pick (its token through the draft map), its probability with the
        // map (as sample_greedy_top_prob leaves it), else its log probability (as row_logprobs)
        const Mx8& head = m_.draft_head();
        float* lp = ds_.lp + (size_t) j * bk::kLogprobStride;
        bk::native_quantize_q8_1(w.hn, w.xq, E, 1, stream_);
        bk::mx_screen_top1(m_.head_screen(), head.w, w.xq, E, head.rows, m_.draft_map(), ds_.screen, ds_.io + kMaxDrafts + 1 + j,
                           m_.draft_map() ? lp : nullptr, m_.draft_map() ? nullptr : lp, stream_);
    }
}

model::Result Session::draft_ready(int64_t pos, int& n) {
    ds_.pending = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    n = std::min({n, m_.drafts(), kMaxDrafts});
    if (n < 1 || pos < 1 || pos + n > m_.context() || !ensured(pos + n).ok()) {   // unbacked: no drafts
        n = 0;
        return {};
    }
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    if (stale_ || !settle(pos, err) || mtp_next_ != pos - 1) n = 0;   // the next window reports what is wrong; no state for
    return {};                                                        // the row before the anchor
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (model::Result r = draft_ready(pos, n); !r.ok() || n == 0) return r;
    std::string err;
    for (int j = 0; j < kMaxDrafts; ++j) ds_.io_h[j] = (int32_t) (pos - 1 + j);
    ds_.io_h[kMaxDrafts] = anchor;
    m_.draft_ctx(nullptr, 0, anchor, stream_);
    cudaMemcpyAsync(ds_.io, ds_.io_h, (size_t) (kMaxDrafts + 1) * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(ds_.hin, h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
    if (!m_.experts()->begin_window(stream_, err, true)) return {model::Status::Error, "mistral5: the drafter: " + err};
    const int64_t keys = keys_of(pos + n - 2);
    const uint64_t key = ((uint64_t) keys << 8) | (uint64_t) n;
    try {
        const bk::PdlScope pdl(true, true);
        auto it = ds_.graphs.find(key);
        if (it != ds_.graphs.end()) {
            if (!it->second.launch(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
        } else if (ds_.direct.insert(key).second) {
            draft_chain(n, keys);
        } else {
            core::CapturedGraph gr;
            if (!gr.begin(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
            draft_chain(n, keys);
            if (!gr.end(stream_, err) || !gr.launch(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
            ds_.graphs.emplace(key, std::move(gr));
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("mistral5: the drafter: ") + e.what()};
    }
    cudaMemcpyAsync(ds_.io_h + kMaxDrafts + 1, ds_.io + kMaxDrafts + 1, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(ds_.lp_h, ds_.lp, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_);
    ds_.pending = n;
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    if (ds_.pending == 0) return {};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
    std::string err;
    if (m_.experts()->failed(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    n = std::min(ds_.pending, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ds_.io_h[kMaxDrafts + 1 + i];
        const float v = ds_.lp_h[(size_t) i * bk::kLogprobStride];
        conf[i] = m_.draft_map() ? v : std::exp(v);   // a subset's probability, else a log probability
    }
    ds_.pending = 0;
    return {};
}

}  // namespace xolotl::models::mistral5
