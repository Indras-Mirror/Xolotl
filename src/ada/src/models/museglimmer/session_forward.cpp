// src/models/museglimmer/session_forward.cpp - a Muse Glimmer session's forward: a call's staging, the window's graph, the
// layers' body and the draw.
#include "models/museglimmer/session_internal.hpp"

#include "xolotl/core/device_take.hpp"
#include "xolotl/kernels/ablation.hpp"
#include "xolotl/kernels/dense_ops.hpp"
#include "xolotl/kernels/elementwise.hpp"

namespace xolotl::models::museglimmer {

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(bufs_, bytes, ok); }

// The global layers' launch bound: a power of two at least the keys of the call's last position.
int64_t Session::full_keys_of(int64_t last) {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return k;
}

// A call's tokens and positions to the card (pos0.., or every row's own in `positions`); returns the global layers'
// launch bound.
int64_t Session::stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    const int R = x_->R;
    int32_t* io = io_h_ + (size_t) slot * 2 * kBatchRows;
    int64_t last = 0;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens[i];
        io[R + i] = positions ? positions[i] : (int32_t) (pos0 + i);
        last = std::max<int64_t>(last, io[R + i]);
    }
    cudaMemcpyAsync(x_->io, io, (size_t) 2 * R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
    staged_h_ = io;
    return full_keys_of(last);
}

bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err, const int32_t* positions,
                      bool tree) {
    const int64_t keys = stage(tokens, rows, pos0, positions);
    if (tree)
        cudaMemcpyAsync(x_->tree, tree_h_, (size_t) kRows * (kTreeSlots + 1) * 4, cudaMemcpyHostToDevice, stream_);
    const uint64_t key = ((uint64_t) abl_on_ << 63) | ((uint64_t) tree << 62) | ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
    if (m_.cut().split()) return split_window(rows, head, keys, logits_, key, err) && check(err);
    auto it = graphs_.find(key);
    if (it != graphs_.end()) return it->second.launch(stream_, err) && check(err);
    if (direct_.insert(key).second) {   // a shape's first window runs direct
        body(rows, head, keys, logits_, tree);
        return check(err);
    }
    core::CapturedGraph gr;
    if (!gr.begin(stream_, err)) return false;
    body(rows, head, keys, logits_, tree);
    if (!gr.end(stream_, err)) return false;
    if (!gr.launch(stream_, err)) return false;
    graphs_.emplace(key, std::move(gr));
    return check(err);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// The caches of layer l for the rows of the call: the batch window's segments, or this session's own.
KvSegs Session::kv_segs(int l) const {
    KvSegs s;
    if (!view_) {
        s.c[0] = caches_[(size_t) l];
        return s;
    }
    s.at = view_->w.device_segs();
    for (int i = 0; i < view_->n; ++i) s.c[i] = static_cast<const Session*>(view_->ss[i])->caches_[(size_t) l];
    return s;
}

// The attention of `rows` rows in groups of up to kRows (its split scratch holds kRows rows), each group's segments
// those of its rows: a row's arithmetic does not depend on the rows beside it.
void Session::attn_rows(const Attn& a, int64_t qd, int rows, cudaStream_t st) {
    for (int r0 = 0; r0 < rows; r0 += kRows) {
        const int n = std::min(kRows, rows - r0);
        Attn g = a;
        g.q = a.q + (size_t) r0 * qd;
        g.pos = a.pos + r0;
        g.gate = a.gate + (size_t) r0 * a.ld_gate;
        g.act = static_cast<uint16_t*>(a.act) + (size_t) r0 * qd;
        if (a.tree) g.tree = a.tree + (size_t) r0 * kTreeSlots;
        if (a.kv.at.n > 0) {   // the segments that hold rows r0 .. r0 + n - 1, their first rows from r0
            g.kv.at.n = 0;
            for (int k = 0; k < a.kv.at.n; ++k) {
                const int b = std::max(a.kv.at.row0[k], r0), e = std::min(a.kv.at.row0[k + 1], r0 + n);
                if (b >= e) continue;
                g.kv.c[g.kv.at.n] = a.kv.c[k];
                g.kv.at.row0[g.kv.at.n++] = b - r0;
            }
            g.kv.at.row0[g.kv.at.n] = n;
        }
        attn_decode(g, n, st);
    }
}

void Session::product(const Shared& x, const Mat& m, float* y, int64_t ld_y, int rows, const void* act, cudaStream_t st) {
    if (m.native()) return native_product(m, act, y, rows, x.ws, st);
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = m.K;
    c.m[0] = {m.w, m.rows, m.scale, y, ld_y};
    c.n = 1;
    wg::gemm(c, act, rows, x.ws, st);
}

// The layers and the head over `rows` rows (tokens and positions staged): every row's final normed state into x.xn, the
// head over the last `head` rows into `logits` ([head][V], scaled and softcapped). Every product is the release's NVFP4
// weights against bf16 activations (A16).
void Session::body(int rows, int head, int64_t full_keys, float* logits, bool tree) {
    Shared& x = *x_;
    const int E = g_.n_embd;
    const int32_t* tok = x.io;
    bk::PdlScope pdl(true, true);
    const Mat& em = m_.embedding();
    embedding_rows(em, tok, rows, g_.rms_eps, x.x, stream_);
    wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
    layers(x, 0, g_.n_layers, rows, full_keys, stream_, tree);
    if (head <= 0) return;
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, stream_);
    const Mat& hm = m_.head();
    product(x, hm, x.hraw, hm.rows, head, x.act, stream_);
    softcap_rows(x.hraw, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, stream_);
}

// the keys a decode row's attention finds in L2 (attn_prep's warm_keys): every window layer's, the latest of a global
// layer's
constexpr int64_t kWarmKeys = 8192;

void Session::layers(Shared& x, int l0, int l1, int rows, int64_t full_keys, cudaStream_t st, bool tree) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.hd, kd = (int64_t) g_.n_kv * g_.hd, QG = 2 * qd + 2 * kd;
    const int32_t* pos = x.io + x.R;
    for (int l = l0; l < l1; ++l) {   // a layer starts with its attention's input in x.act
        const LayerWeights& w = m_.layer(l);
        const LayerShape& s = w.sh;
        const bk::Abl ab = abl_on_ ? m_.ablation(l) : bk::Abl{};
        for (size_t i = 0; probe_ && i < m_.switch_probes().size(); ++i)
            if (m_.switch_probes()[i].layer == l)
                cudaMemcpyAsync(probe_ + i * E, x.x + (size_t) (rows - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, st);
        Prep p;
        p.q = x.qg;
        float* gate = x.qg + qd;
        if (g_.native) {
            gate = x.qg + qd * rows;
            float* k = gate + qd * rows;
            float* v = k + kd * rows;
            const NativeOut out[] = {{&w.q, x.qg}, {&w.attn_gate, gate}, {&w.k, k}, {&w.v, v}};
            native_products(out, 4, x.act, rows, x.ws.partial, st);
            p.k = k, p.v = v, p.ldq = qd, p.ldk = p.ldv = kd;
        } else {
            product(x, w.qgkv, x.qg, QG, rows, x.act, st);
            p.k = x.qg + 2 * qd, p.v = x.qg + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG;
        }
        p.pos = pos;
        p.q_scale = g_.q_scale / std::sqrt((float) g_.hd), p.rope = w.rope, p.eps = g_.rms_eps;
        p.sh = s;
        p.kv_type = m_.layer_kv_type(l);
        p.q_out = x.qp;
        p.kv = kv_segs(l);
        p.tree = tree ? x.tree : nullptr;
        p.warm_keys = kWarmKeys;
        attn_prep(p, rows, st);
        Attn a;
        a.q = x.qp, a.pos = pos, a.gate = gate, a.ld_gate = p.ldq, a.sh = s, a.kv_type = m_.layer_kv_type(l);
        a.kv = p.kv;
        a.max_keys = s.window > 0 ? s.window : full_keys;
        a.scratch = x.attn_scr;
        a.act = x.act;
        a.tree = p.tree;
        if (g_.hierarchical && !s.window)
            zha::attend(m_.hierarchy()[l], {a.pos, a.q, s.n_head, 1.f, nullptr, nullptr, nullptr, nullptr,
                                             a.gate, a.ld_gate, a.act}, rows, st);
        else
            attn_rows(a, qd, rows, st);
        product(x, w.o, x.tmp, E, rows, x.act, st);
        // the post-attention norm and residual, then the MLP's input
        if (ab.k > 0) {   // the write on its own, for the projection between its norm and the residual
            bk::rms_norm_rows(x.tmp, w.post_attn, x.mlp, rows, E, g_.post_eps, st);
            bk::abl_project(x.mlp, nullptr, rows, E, ab.q, ab.k, ab.s0, st);
            bk::add_scaled(x.x, x.mlp, nullptr, (int64_t) rows * E, st);
            wg::norm_pack(x.x, w.ffn_norm, g_.rms_eps, E, rows, x.act, nullptr, st);
        } else add_norm_pack(x.x, x.tmp, w.post_attn, g_.post_eps, w.ffn_norm, g_.rms_eps, x.act, rows, E, st);
        // the MLP: gate and up in one call, their SwiGLU out as the down product's bf16 rows
        if (g_.native) {
            native_swiglu(w.gate, w.up, x.act, x.act_h, nullptr, rows, x.ws, st);
        } else {
            wg::Call c;
            c.fmt = wg::Format::Nvfp4;
            c.K = E;
            c.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, nullptr, g_.n_ff};
            c.m[1] = {w.up.w, w.up.rows, w.up.scale, nullptr, g_.n_ff};
            c.n = 2;
            c.epi = wg::Epilogue::SwiGLU;
            c.act_out = x.act_h;
            wg::gemm(c, x.act, rows, x.ws, st);
        }
        product(x, w.down, x.mlp, E, rows, x.act_h, st);
        if (ab.k > 0) {
            bk::rms_norm_rows(x.mlp, w.post_ffw, x.tmp, rows, E, g_.post_eps, st);
            bk::abl_project(x.tmp, nullptr, rows, E, ab.q, ab.k, ab.s1, st);
            bk::add_scaled(x.x, x.tmp, nullptr, (int64_t) rows * E, st);
            if (l + 1 < g_.n_layers) wg::norm_pack(x.x, m_.layer(l + 1).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, st);
            else bk::rms_norm_rows(x.x, m_.output_norm(), x.xn, rows, E, g_.rms_eps, st);
        } else {
            FfnEnd fe;
            fe.x = x.x, fe.mlp = x.mlp, fe.n_post = w.post_ffw, fe.eps_post = g_.post_eps, fe.eps = g_.rms_eps;
            if (l + 1 < g_.n_layers) {   // the next layer's attention input, or the final norm
                fe.next_w = m_.layer(l + 1).attn_norm, fe.act = x.act;
            } else {
                fe.next_w = m_.output_norm(), fe.xn = x.xn;
            }
            ffn_end(fe, rows, E, st);
        }
        for (int j = 0; j < kTaps; ++j) {
            if (kTapLayers[j] != l) continue;
            if (m_.card_of(l) == 0) drafter_tap(j, x.x, rows);
            else if (sh_->split->tap[(size_t) j]) bk::copy_from_mapped(sh_->split->tap[(size_t) j], x.x, (int64_t) rows * E, st);   // [split]
        }
    }
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st,
                             const int32_t* offsets) {
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) kRows * history_len_;
        if (d_hist_len_ < n) {
            bool ok = true;
            d_hist_ = (int32_t*) alloc(n * 4, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return nullptr;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice, st);
    }
    sampling_ = sp;
    sp.row_offsets = offsets;
    bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace xolotl::models::museglimmer
