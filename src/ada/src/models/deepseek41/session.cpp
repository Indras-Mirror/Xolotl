// src/models/deepseek41/session.cpp - Session construction, card setup, the drafter, the split hand-offs and the carried feature slots.
#include "models/deepseek41/session_internal.hpp"

namespace xolotl::models::deepseek41 {

Session::~Session() {
    for (int c = 0; c < nc_; ++c) {
        set_card(c);
        if (drafter_ && c == drafter_card_ && stream_) drafter_->after_staging(stream_);
        if (stream_) cudaStreamSynchronize(stream_);
        if (mix_st_) cudaStreamSynchronize(mix_st_);
        if (eng_st_) cudaStreamSynchronize(eng_st_);
        if (row_st_) cudaStreamSynchronize(row_st_);
    }
    set_card(0);
    for (auto& reads : eread_)   // reads still out land in eraw_ before it goes
        for (ngram::PleReader::Ticket& t : reads) finish_read(t);
    vis_.reset();
    if (m_.short_prompt_holder() == this) m_.short_prompt_holder() = nullptr;
    prefill_.reset();
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        op_[(size_t) c].reset();
    }
    for (int c = 0; c < nc_; ++c) free_card(c);
    if (head_q8_) {
        core::OnDevice here(cs_[(size_t) head_].dev);
        cudaFree(head_q8_);
        head_q8_ = nullptr;
    }
    for (float* h : erow_h_) cudaFreeHost(h);
    if (h_next_) cudaFreeHost(h_next_);
    if (h_emb_) cudaFreeHost(h_emb_);
    if (h_drawn_) cudaFreeHost(h_drawn_);
}

// One card's streams, graphs and buffers, freed with that card current: a graph belongs to the context of the
// card whose layer it replays, and a buffer to the device it was allocated on.
void Session::free_card(int c) {
    set_card(c);
    for (void* p : allocs_) cudaFree(p);
    allocs_.clear();
    for (cudaGraphExec_t e : head_g_)
        if (e) cudaGraphExecDestroy(e);
    head_g_.clear();
    for (cudaGraphExec_t e : tail_g_)
        if (e) cudaGraphExecDestroy(e);
    tail_g_.clear();
    for (cudaEvent_t e : mix_ev_)
        if (e) cudaEventDestroy(e);
    if (mix_st_) cudaStreamDestroy(mix_st_);
    for (cudaEvent_t& e : eng_ev_)
        if (e) cudaEventDestroy(e);
    eng_ev_.clear();
    if (eng_go_) cudaEventDestroy(eng_go_);
    if (eng_st_) cudaStreamDestroy(eng_st_);
    if (feat_ev_) cudaEventDestroy(feat_ev_);
    if (feat_xfer_ev_) cudaEventDestroy(feat_xfer_ev_);
    for (cudaEvent_t e : row_ev_)
        if (e) cudaEventDestroy(e);
    if (row_st_) cudaStreamDestroy(row_st_);
    if (stream_) cudaStreamDestroy(stream_);
}

bool Session::init(std::string& err) {
    nc_ = m_.cards() > 1 ? 2 : 1;
    split_ = nc_ > 1;
    xcut_ = m_.split_at();
    head_ = m_.head_card();
    draws_.init((int) g_.n_vocab, [this](size_t bytes) -> void* {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return nullptr;
        allocs_.push_back(v);
        return v;
    });
    drafter_card_ = split_ ? m_.drafter_card() : 0;   // init_drafter lets an explicit --drafter-device override it
    cs_[(size_t) 0].dev = m_.card_device(0);
    if (split_) {
        cs_[(size_t) 1].dev = m_.card_device(1);
        int can = 0;
        cudaDeviceCanAccessPeer(&can, cs_[(size_t) 0].dev, cs_[(size_t) 1].dev);
        peer_ = can != 0;
    }
    dump_dir_ = m_.diag_dump();
    const EngramInfo& en = m_.pack().engram;
    constexpr int W = kMaxWindow;
    const size_t cols = (size_t) en.hash.n_cols() * 256;
    eids_.resize((size_t) en.hash.n_cols() * W);
    erows_.resize(eids_.size());
    eraw_.assign(en.layers.size(), std::vector<uint8_t>(eids_.size() * en.row_bytes));
    eread_.resize(en.layers.size());
    efirst_ = (size_t) (std::min_element(en.layers.begin(), en.layers.end()) - en.layers.begin());
    for (size_t k = 0; k < en.layers.size(); ++k) {   // the dequantized rows: one host piece both cards read
        float* h = nullptr;
        if (cudaHostAlloc((void**) &h, cols * W * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
            err = "out of host memory for the Engram rows";
            return false;
        }
        erow_h_.push_back(h);
    }
    if (cudaHostAlloc((void**) &h_next_, (size_t) W * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &h_emb_, (size_t) g_.n_embd * W * sizeof(float), cudaHostAllocPortable) != cudaSuccess) {
        err = "out of pinned host memory for the session";
        return false;
    }
    // One pass per card: the first builds card 0's state in the members, set_card keeps it while the second
    // builds card 1's, and the session is back on card 0 when they are done.
    if (!init_drafter(err)) return false;   // first: the cards' regions hold its feature rows
    for (int c = 0; c < nc_; ++c) {
        set_card(c);
        if (!init_card(c, err)) return false;
    }
    set_card(0);
    if (drafter_) {
        for (int c = 0; c < nc_; ++c) {
            set_card(c);
            if (cudaEventCreateWithFlags(&feat_ev_, cudaEventDisableTiming) != cudaSuccess ||
                (split_ && cudaEventCreateWithFlags(&feat_xfer_ev_, cudaEventDisableTiming) != cudaSuccess)) {
                err = "out of memory for the drafter's feature rows";
                return false;
            }
        }
        set_card(0);
    }
    // the shared host rows (on the first card's WindowRows): the drafter's features on their way to it, and the split's
    // hand-off staging, each made once
    WindowRows& wr = *rows_[0];
    if (drafter_ && !wr.h_dfeat && !wr.host(wr.h_dfeat, (size_t) drafter_->feature_floats() * kDsparkWindow)) {
        err = "out of memory for the drafter's feature rows";
        return false;
    }
    if (split_ && !wr.h_handoff &&
        (!wr.host(wr.h_handoff, (size_t) m_.batch_rows() * kHcMult * g_.n_embd) || !wr.host(wr.h_coef, (size_t) m_.batch_rows() * kHcCoef) ||
         (drafter_ && !wr.host(wr.h_feat, feat_layers_.size() * m_.batch_rows() * g_.n_embd)))) {
        err = "out of pinned memory for the split hand-off";
        return false;
    }
    h_dfeat_ = wr.h_dfeat;
    h_handoff_ = wr.h_handoff;
    h_coef_ = wr.h_coef;
    h_feat_ = wr.h_feat;
    return true;
}

// One card's streams, events, decode rows, Engram pieces, graphs and layer state, on that card's device.
bool Session::init_card(int card, std::string& err) {
    // the layer's chain runs ahead of the mixes branch, one step below the attention's branches, which hold the chain
    // up on the compressor's layers (graph nodes keep their stream's priority)
    int least = 0, greatest = 0;
    if (cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess ||
        cudaStreamCreateWithPriority(&stream_, cudaStreamDefault, greatest < least ? greatest + 1 : greatest) != cudaSuccess ||
        cudaStreamCreateWithPriority(&mix_st_, cudaStreamNonBlocking, least) != cudaSuccess) {
        err = "cannot create a CUDA stream";
        return false;
    }
    for (cudaEvent_t& e : mix_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create a CUDA event";
            return false;
        }
    const size_t n = (size_t) g_.n_embd;
    head_g_.assign((size_t) g_.n_layers * 2 * kMaxWindow * 2, nullptr);   // [lossy][T - 1][layer][with previous tail]
    tail_g_.assign((size_t) g_.n_layers * kMaxWindow, nullptr);
    constexpr int W = kMaxWindow;
    // the session's own rows that live with its conversation, in the card's region of it: the logits on the head card,
    // the drafter's feature rows on every card whose target layers tap them
    const uint64_t logits_b = m_.session_rows_bytes(card, true), dfeat_b = m_.session_rows_bytes(card) - logits_b;
    op_[card] = make_kernel_ops(m_, err, card, logits_b + dfeat_b);
    ops_ = op_[card].get();
    if (!ops_) return false;
    if (logits_b) logits_ = (float*) ops_->fixed_extra();
    if (dfeat_b) dfeat_ = (float*) ((uint8_t*) ops_->fixed_extra() + logits_b);
    const EngramInfo& en = m_.pack().engram;
    const size_t cols = (size_t) en.hash.n_cols() * 256;
    // the card's window rows, made by the first session on it
    std::shared_ptr<void>& shared = m_.window_rows(card);
    if (!shared) {
        auto w = std::make_shared<WindowRows>();
        w->dev = cs_[(size_t) card].dev;
        const int B = m_.batch_rows();
        bool ok = w->buf(w->x, 4 * n * B) && w->buf(w->x2, 4 * n * B) && w->buf(w->cur, n * B) && w->buf(w->normed, n * B) &&
                  w->buf(w->attn_out, n * B) && w->buf(w->moe_out, n * B) && w->buf(w->sh_out, n * B) &&
                  w->buf(w->ffn_sum, n * B) && w->buf(w->coef_a, kHcCoef * B) && w->buf(w->coef_f[0], kHcCoef * B) &&
                  w->buf(w->coef_f[1], kHcCoef * B) && w->buf(w->hc_ws, hc_mixes_workspace_floats(B)) &&
                  w->buf(w->rlogits, (size_t) g_.n_expert * B) && w->buf(w->rw, (size_t) 8 * B) && w->buf(w->ids, (size_t) 8 * B) &&
                  w->buf(w->gnormed, n * B) && w->buf(w->glogits, (size_t) g_.n_expert * B) && w->buf(w->gw, (size_t) 8 * B) && w->buf(w->gids, (size_t) 8 * B);
        if (card == head_) {   // the head and its draws stand on the card that runs the last layer
            ok = ok && w->buf(w->blogits, (size_t) g_.n_vocab * B) &&
                 w->buf(w->lp_buf, kernels::row_logprobs_scratch_floats(W, (int) g_.n_vocab) + (size_t) W * (kernels::kLogprobStride + 1)) &&
                 w->buf(w->am_dev, (size_t) W);
            uint8_t* ws = nullptr;
            ok = ok && w->buf(ws, argmax_workspace_bytes()) && cudaMemset(ws, 0, argmax_workspace_bytes()) == cudaSuccess;
            w->am_ws = ws;
        }
        for (size_t k = 0; ok && k < en.layers.size(); ++k) {   // a segment's Engram rows at a time (at most W)
            float* kv = nullptr;
            uint8_t* q = nullptr;
            ok = w->buf(kv, 5 * n * W) && w->buf(q, kernels::native_q8_1_bytes((int) cols, W));
            w->ekv.push_back(kv);
            w->eq8.push_back(q);
        }
        uint8_t* q8 = nullptr;
        ok = ok && w->buf(q8, std::max<size_t>(kernels::native_q8_1_bytes((int) std::max<size_t>(cols, n), B), 1 << 16));
        w->q8 = q8;
        if (!ok) {
            err = "out of device memory for the window rows";
            return false;
        }
        shared = w;
    }
    rows_[(size_t) card] = std::static_pointer_cast<WindowRows>(shared);
    const WindowRows& wr = *rows_[(size_t) card];
    x_ = wr.x;
    x2_ = wr.x2;
    cur_ = wr.cur;
    normed_ = wr.normed;
    attn_out_ = wr.attn_out;
    moe_out_ = wr.moe_out;
    sh_out_ = wr.sh_out;
    ffn_sum_ = wr.ffn_sum;
    coef_a_ = wr.coef_a;
    coef_f_[0] = wr.coef_f[0];
    coef_f_[1] = wr.coef_f[1];
    hc_ws_ = wr.hc_ws;
    rlogits_ = wr.rlogits;
    rw_ = wr.rw;
    ids_ = wr.ids;
    gnormed_ = wr.gnormed;
    glogits_ = wr.glogits;
    gw_ = wr.gw;
    gids_ = wr.gids;
    q8_ = wr.q8;
    bool ok = true;
    if (card == head_) {
        blogits_ = wr.blogits;
        lp_buf_ = wr.lp_buf;
        am_dev_ = wr.am_dev;
        am_ws_ = wr.am_ws;
    }
    for (size_t k = 0; ok && k < en.layers.size(); ++k) {
        float* d = nullptr;
        ok = cudaHostGetDevicePointer((void**) &d, erow_h_[k], 0) == cudaSuccess;
        erow_d_.push_back(d);
        ekv_.push_back(wr.ekv[k]);
        eq8_.push_back(wr.eq8[k]);
        eng_ev_.push_back(nullptr);
        ok = ok && cudaEventCreateWithFlags(&eng_ev_.back(), cudaEventDisableTiming) == cudaSuccess;
    }
    ok = ok && cudaStreamCreateWithFlags(&eng_st_, cudaStreamNonBlocking) == cudaSuccess &&
         cudaEventCreateWithFlags(&eng_go_, cudaEventDisableTiming) == cudaSuccess &&
         cudaStreamCreateWithFlags(&row_st_, cudaStreamNonBlocking) == cudaSuccess &&
         cudaEventCreateWithFlags(&row_ev_[0], cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&row_ev_[1], cudaEventDisableTiming) == cudaSuccess;
    if (!ok) {
        err = "out of device memory for the session";
        return false;
    }
    return true;
}

// The shared drafter, once, on its card (where its stages read the target rows): the split's own choice from the
// model, or the device --drafter-device names when it gives one.
bool Session::init_drafter(std::string& err) {
    if (!m_.tiers().draft || m_.pack().dspark.empty()) return true;
    if (m_.tiers().drafter_device >= 0) {
        drafter_dev_ = m_.tiers().drafter_device;
        drafter_card_ = split_ && drafter_dev_ == cs_[(size_t) 1].dev   ? 1
                      : split_ && drafter_dev_ == cs_[(size_t) 0].dev   ? 0
                                                                        : head_;   // beside neither card: the head's rows
    } else {
        drafter_dev_ = m_.card_device(drafter_card_);
    }
    core::OnDevice here(drafter_dev_);
    drafter_ = m_.shared_drafter().lock();
    if (!drafter_) {
        // the ranking that says which experts each stage keeps ships beside the expert profiles
        drafter_ = DsparkDrafter::create(m_, drafter_dev_, dspark_ranking_path(m_.tiers().profile_dir), m_.tiers().draft_experts,
                                         m_.sessions(), err);
        if (!drafter_) return false;
        m_.shared_drafter() = drafter_;
        xolotl::log::info("xolotl deepseek41", "drafter on GPU %d: %.2f GiB, %s, windows of at most %d tokens (--spec 0: off)", drafter_dev_,
                          (double) drafter_->device_bytes() / (1ull << 30), drafter_->kept().c_str(),
                          std::min(max_window(), kDsparkBlock + 1));
    }
    dwin_ = drafter_->open_window();
    if (dwin_ < 0) {
        err = "deepseek41: more sessions than the drafter has windows";
        return false;
    }
    for (int il = 0; il < g_.n_layers; ++il)
        if (const int slot = drafter_->feature_slot(il); slot >= 0) {
            feat_last_ = il;
            if (feat_layers_.size() <= (size_t) slot) feat_layers_.resize((size_t) slot + 1, -1);
            feat_layers_[(size_t) slot] = il;
            if (feat_first_on_[(size_t) m_.card_of(il)] < 0)
                feat_first_on_[(size_t) m_.card_of(il)] = il;   // the taps cross the cut once per window, at the first
        }
    return true;
}

void Session::set_card(int to) {
    if (!split_) return;
    if (to == card_) { cudaSetDevice(cs_[(size_t) to].dev); return; }
    CardState& k = cs_[(size_t) card_];
    CardState& g = cs_[(size_t) to];
#define CARRY(f)               \
    do {                   \
        std::swap(f##_, k.f); \
        std::swap(f##_, g.f); \
    } while (0)
    CARRY(stream); CARRY(mix_st); CARRY(row_st); CARRY(eng_st);
    CARRY(eng_go); CARRY(feat_ev); CARRY(feat_xfer_ev);
    for (int q = 0; q < 4; ++q) { std::swap(mix_ev_[q], k.mix_ev[q]); std::swap(mix_ev_[q], g.mix_ev[q]); }
    for (int q = 0; q < 2; ++q) { std::swap(row_ev_[q], k.row_ev[q]); std::swap(row_ev_[q], g.row_ev[q]); }
    for (int q = 0; q < 2; ++q) { std::swap(coef_f_[q], k.coef_f[q]); std::swap(coef_f_[q], g.coef_f[q]); }
    CARRY(x); CARRY(x2); CARRY(cur); CARRY(normed); CARRY(attn_out); CARRY(moe_out); CARRY(sh_out);
    CARRY(ffn_sum); CARRY(coef_a); CARRY(hc_ws); CARRY(rlogits); CARRY(rw); CARRY(ids); CARRY(gnormed); CARRY(glogits); CARRY(gw); CARRY(gids); CARRY(q8);
    CARRY(dfeat); CARRY(lossy); CARRY(ops);
    CARRY(eng_ev); CARRY(allocs); CARRY(erow_d); CARRY(ekv); CARRY(eq8); CARRY(head_g); CARRY(tail_g);
#undef CARRY
    card_ = to;
    cudaSetDevice(cs_[(size_t) to].dev);
}

// The window's R rows and the last FFN's pre-mix cross to the head card, which runs the cut layer on: card 0's
// part of the window is its last, so the copy waits for nothing but its own stream. Over the peer link where the
// cards reach each other's memory, as a plain copy where both stand on one device (--diag-gpu-same), or through
// pinned staging. Call it with card 0 current, before switching to the head card.
// Card-0 half of a split hand-off (called with card 0 current): drains card 0's stream and, when there is no
// peer link, stages x_ and coef_f_ into pinned host memory before stage 1 reads them on card 1.
bool Session::hand_off_out(int R) {
    const size_t n = (size_t) g_.n_embd;
    const size_t xb = (size_t) R * kHcMult * n * sizeof(float), czb = (size_t) R * kHcCoef * sizeof(float);
    const int pf = (xcut_ - 1) & 1;
    const CardState& o = cs_[(size_t) head_];
    if (!peer_ && cs_[0].dev != o.dev) {
        if (cudaMemcpyAsync(h_handoff_, x_, xb, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaMemcpyAsync(h_coef_, coef_f_[pf], czb, cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
            return fail("the rows' copy to the hand-off staging failed");
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return fail("the hand-off found card 0 still working");
    return true;
}

// Card-1 half of a split hand-off (called with card 1 / head_ current): pulls card 0's finished rows over the
// peer link or from pinned host staging onto card 1's own stream without touching card 0's stream.
bool Session::hand_off_in(int R) {
    const size_t n = (size_t) g_.n_embd;
    const size_t xb = (size_t) R * kHcMult * n * sizeof(float), czb = (size_t) R * kHcCoef * sizeof(float);
    const int pf = (xcut_ - 1) & 1;
    const CardState& c0 = cs_[0];
    const int dst_dev = cs_[(size_t) head_].dev;
    if (peer_) {
        if (cudaMemcpyPeerAsync(x_, dst_dev, c0.x, c0.dev, xb, stream_) != cudaSuccess ||
            cudaMemcpyPeerAsync(coef_f_[pf], dst_dev, c0.coef_f[pf], c0.dev, czb, stream_) != cudaSuccess)
            return fail("the rows' copy over the card link failed");
    } else if (c0.dev == dst_dev) {
        if (cudaMemcpyAsync(x_, c0.x, xb, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(coef_f_[pf], c0.coef_f[pf], czb, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
            return fail("the rows' copy across the cut failed");
    } else {
        if (cudaMemcpyAsync(x_, h_handoff_, xb, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(coef_f_[pf], h_coef_, czb, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail("the rows' copy from the hand-off staging failed");
    }
    return true;
}

bool Session::hand_off_rows(int R) {
    if (!hand_off_out(R)) return false;
    CardState& o = cs_[(size_t) head_];
    const size_t n = (size_t) g_.n_embd;
    const size_t xb = (size_t) R * kHcMult * n * sizeof(float), czb = (size_t) R * kHcCoef * sizeof(float);
    const int pf = (xcut_ - 1) & 1;
    if (peer_) {
        if (cudaMemcpyPeerAsync(o.x, o.dev, x_, cs_[(size_t) 0].dev, xb, o.stream) != cudaSuccess ||
            cudaMemcpyPeerAsync(o.coef_f[pf], o.dev, coef_f_[pf], cs_[(size_t) 0].dev, czb, o.stream) != cudaSuccess)
            return fail("the rows' copy over the card link failed");
    } else if (cs_[(size_t) 0].dev == o.dev) {
        if (cudaMemcpyAsync(o.x, x_, xb, cudaMemcpyDeviceToDevice, o.stream) != cudaSuccess ||
            cudaMemcpyAsync(o.coef_f[pf], coef_f_[pf], czb, cudaMemcpyDeviceToDevice, o.stream) != cudaSuccess)
            return fail("the rows' copy across the cut failed");
    } else {
        core::OnDevice there(o.dev);
        if (cudaMemcpyAsync(o.x, h_handoff_, xb, cudaMemcpyHostToDevice, o.stream) != cudaSuccess ||
            cudaMemcpyAsync(o.coef_f[pf], h_coef_, czb, cudaMemcpyHostToDevice, o.stream) != cudaSuccess)
            return fail("the rows' copy from the hand-off staging failed");
    }
    return true;
}

// The window's feature rows tapped on `src_card`, into the session's rows on `dst_card` so the drafter reads a whole
// row set beside the window. The window's work stands on the calling streams — a session's own in its solo window,
// the leader's in a batch — so the ordering events and the copies are the caller's, the rows the session's. With a
// card link (or both cards on one device) the rows cross on the destination's own stream: it waits on an event of
// the source's, where that stream's taps are its last, and records its own on return, where the next window's taps
// on the source's rows wait. Without one, pinned staging carries them, drained whole before the destination reads
// them; no feature row is ever host-synchronised on the link path. The staging is shared, so one session crosses.
bool Session::carry_feature_slots(Session& s, int T, int src_card, int dst_card) {
    if (!split_ || !drafter_) return true;
    const size_t n = (size_t) g_.n_embd;
    const size_t ff = (size_t) drafter_->feature_floats();
    bool any = false;
    for (size_t sl = 0; sl < feat_layers_.size(); ++sl)
        if (feat_layers_[sl] >= 0 && m_.card_of(feat_layers_[sl]) == src_card) { any = true; break; }
    if (!any) return true;
    const int src_dev = cs_[(size_t) src_card].dev, dst_dev = cs_[(size_t) dst_card].dev;
    const cudaStream_t src_st = stream_on(src_card), dst_st = stream_on(dst_card);
    if (peer_ || src_dev == dst_dev) {
        if (cudaEventRecord(feat_xfer_ev_on(src_card), src_st) != cudaSuccess ||
            cudaStreamWaitEvent(dst_st, feat_xfer_ev_on(src_card), 0) != cudaSuccess)
            return fail("cannot order the feature rows across the cut");
        core::OnDevice here(dst_dev);
        for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
            if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != src_card) continue;
            for (int r = 0; r < T; ++r) {
                const float* src = s.dfeat_on(src_card) + (size_t) r * ff + sl * n;
                float* dst = s.dfeat_on(dst_card) + (size_t) r * ff + sl * n;
                const cudaError_t ce =
                    peer_ ? cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, n * sizeof(float), dst_st)
                          : cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice, dst_st);
                if (ce != cudaSuccess) return fail("the feature rows' copy across the cut failed");
            }
        }
        if (cudaEventRecord(feat_xfer_ev_on(dst_card), dst_st) != cudaSuccess)
            return fail("cannot order the feature rows across the cut");
        return true;
    }
    {
        core::OnDevice here(src_dev);
        for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
            if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != src_card) continue;
            for (int r = 0; r < T; ++r)
                if (cudaMemcpyAsync(h_feat_ + ((size_t) sl * kMaxWindow + r) * n, s.dfeat_on(src_card) + (size_t) r * ff + sl * n,
                                    n * sizeof(float), cudaMemcpyDeviceToHost, src_st) != cudaSuccess)
                    return fail("cannot read the feature rows across the cut");
        }
        if (core::window_sync::host_sync(src_st) != cudaSuccess)
            return fail("cannot read the feature rows across the cut");
    }
    {
        core::OnDevice here(dst_dev);
        for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
            if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != src_card) continue;
            for (int r = 0; r < T; ++r)
                if (cudaMemcpyAsync(s.dfeat_on(dst_card) + (size_t) r * ff + sl * n,
                                    h_feat_ + ((size_t) sl * kMaxWindow + r) * n, n * sizeof(float),
                                    cudaMemcpyHostToDevice, dst_st) != cudaSuccess)
                    return fail("cannot write the feature rows across the cut");
        }
        if (core::window_sync::host_sync(dst_st) != cudaSuccess)
            return fail("cannot write the feature rows across the cut");
    }
    return true;
}

std::unique_ptr<model::ModelSession> make_session_impl(DsModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

uint64_t DsModel::session_rows_bytes(int card, bool logits_only) const {
    const uint64_t logits = card == head_card() ? ((uint64_t) geo().n_vocab * kMaxWindow * sizeof(float) + 255) & ~(uint64_t) 255 : 0;
    return logits + (logits_only || !tiers().draft ? 0 : dspark_feature_bytes(pack()));
}

size_t session_vhead_bytes(int n_embd) { return kernels::native_q8_1_bytes(n_embd, kMaxWindow); }

void Session::attach_vhead() {
    if (head_q8_ || !m_.vhead_proxy() || !m_.vhead_ws()) return;
    core::OnDevice here(cs_[(size_t) head_].dev);
    const size_t bytes = session_vhead_bytes((int) g_.n_embd);
    if (cudaMalloc(&head_q8_, bytes) != cudaSuccess) {
        head_q8_ = nullptr;
        cudaGetLastError();
    }
}

void attach_session_vhead(model::ModelSession& session) { static_cast<Session&>(session).attach_vhead(); }

}  // namespace xolotl::models::deepseek41
