// src/models/mistral5/session_forward.cpp - a Mistral 5 session's forward: a call's staging, the window's graph, the
// blocks' launches and the draw.
#include "models/mistral5/session_internal.hpp"

#include "xolotl/core/expert_tier.hpp"
#include "xolotl/core/window_sync.hpp"
#include "xolotl/kernels/bf16_gemv.hpp"
#include "xolotl/kernels/route_lossy.hpp"
#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/kernels/expert_plan.hpp"
#include "xolotl/kernels/iq_kernels.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/kernels/router.hpp"
#include "xolotl/kernels/row_norm.hpp"
#include "xolotl/kernels/sampler.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <cmath>
#include <utility>

namespace xolotl::models::mistral5 {
namespace bk = xolotl::kernels;

// A call's tokens and positions (pos0..) to the card.
void Session::stage(Work& w, const int32_t* tokens, int rows, int64_t pos0) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 2 * kRows;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[w.R + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(w.io, io, (size_t) 2 * w.R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// A window of `rows` rows at pos0 (rows <= kRows): its graph by shape, launched once its staging is out. `embeds`
// (device rows) stand in for the tokens' embeddings, launched direct.
bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err) {
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err) || !ex->launch_peers(rows, err)) return false;
    if (m_.tier()->route_lossy()) m_.tier()->publish_held(stream_);   // what this window's tables hold, ahead of its routers
    stage(w_, tokens, rows, pos0);
    const int64_t keys = keys_of(pos0 + rows - 1);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_moe;
    bool ok = true;
    try {
        const bk::PdlScope pdl(true, true);   // the window's kernels launch in the shadow of the ones before them
        if (embeds) {
            replicate_streams(embeds, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true);
        } else {
            const uint64_t key = ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
            auto it = graphs_.find(key);
            if (it != graphs_.end()) {
                ok = it->second.launch(stream_, err);
            } else if (direct_.insert(key).second || nocapture_.count(key) != 0) {   // a shape's first window runs direct, as does one whose graph found no device memory
                embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                body(w_, rows, head, keys, true);
            } else {
                core::CapturedGraph gr;
                ok = gr.begin(stream_, err);
                if (ok) {
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    body(w_, rows, head, keys, true);
                    ok = gr.end(stream_, err) && gr.launch(stream_, err);
                }
                if (ok) {
                    graphs_.emplace(key, std::move(gr));
                } else if (gr.status() == cudaErrorMemoryAllocation) {   // the graph found no device memory and nothing ran: run the window direct
                    (void) cudaGetLastError();
                    err.clear();
                    graphs_.clear();
                    nocapture_.insert(key);
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    body(w_, rows, head, keys, true);
                    ok = true;
                }
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    ex->issue_copies();
    ex->end_window(rows, stream_);
    win_pos_ = pos0;
    win_rows_ = rows;
    win_row0_ = 0;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return ok && check(err) && !ex->failed(err);
}

void Session::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y, bool quantize) {
    if (prompt_rows(rows)) {   // a prompt chunk: the tensor cores
        prompt_->mx8(m, x, rows, y, stream_);
        return;
    }
    if (quantize) bk::native_quantize_q8_1(x, w.xq, (int) m.K, rows, stream_);
    bk::native_mxfp8_mmvq(m.w, w.xq, y, (int) m.K, (int) m.rows, rows, stream_);
}

void Session::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y) {
    if (prompt_rows(rows)) {
        prompt_->bf16(w, n_out, K, x, rows, y, ld_y, stream_);
        return;
    }
    bk::bf16_gemv_fp32_mmvf_multi(x, K, w, y, ld_y, K, n_out, rows, stream_);
}

// The DeltaProduct of the rows' mixer inputs (w.xa) into w.upd. A window leaves the kept state as it is and records its
// rows; a prompt slice's rows are kept as they go. A batch window's products run over every row, the recurrence over each
// segment's rows on its session's state and records.
void Session::gdp(Work& w, const BlockWeights& b, int rows, bool window, bool xq) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    mx8(w, b.gdp.in, w.xa, rows, w.proj, !xq);
    const bool batch = !segs_.empty();
    float* ab = window && !batch ? rec_ab_ + (size_t) b.state * kRows * abw : w.ab;
    const int64_t lab = window ? abw : abw + (int64_t) s.heads * s.rec_n();   // a prompt slice's rows keep their inner products after the decays
    bf16(b.gdp.ab.w, abw, E, w.xa, rows, ab, lab);
    float* st = gs_ + (size_t) b.state * sf;
    float* cst = gconv_ + (size_t) b.state * (s.conv - 1) * cc;
    if (window) {
        if (batch) {   // every segment in one launch each, on its own session's history, records and states
            const GdpOff off{(int64_t) b.state * (s.conv - 1) * cc, (int64_t) b.state * kRows * cc, (int64_t) b.state * kRows * abw,
                             (int64_t) b.state * (int64_t) sf};
            const int nseg = (int) segs_.size();
            gdp_conv_prep_segs(w.proj, P, b.gdp.conv, rows, s, w.ab, abw, b.gdp.a_log, b.gdp.dt_bias, m_.batch().gseg, nseg, off,
                               stream_);
            gdp_scan_segs(abw, s, w.go, m_.batch().gseg, nseg, off, stream_);
        } else {
            float* in = rec_in_ + (size_t) b.state * kRows * cc;
            float* conv = rec_conv_ + (size_t) b.state * kRows * cc;
            // the records keep the inputs and the prepared rows
            gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, conv, in, ab, abw, b.gdp.a_log, b.gdp.dt_bias, stream_);
            gdp_scan(conv, ab, abw, st, gs_win_ + (size_t) b.state * sf, rows, s, w.go, stream_);
        }
    } else {
        gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, nullptr, ab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
        gdp_conv_commit(w.proj, P, 0, cst, 1, rows, s, stream_);
#if XOLOTL_CUDA_CC >= 90
        gdp_gram(w.conv, ab, lab, rows, s, stream_);
#endif
        gdp_scan_prompt(w.conv, ab, lab, st, st, rows, s, w.go, stream_);
    }
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, w.gn, prompt_rows(rows) ? nullptr : w.xq, stream_);
    mx8(w, b.gdp.out, w.gn, rows, w.upd, prompt_rows(rows));
}

const SdsaCache& Session::seg_cache(const Seg& sg, int state) const {
    return state == kMtpState ? sg.s->mtp_cache_ : sg.s->caches_[(size_t) state];
}

// The keys, values and indexer keys of the rows' attention inputs `x` into the cache; the indexer's query codes and head
// weights into w.qf and w.qw unless `keys_only`. In a batch window (`state` the layer's cache index) each segment's rows go
// to its session's cache; the products run over every row.
void Session::sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                        bool keys_only, bool xq, int state) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows, kwr = s.idx_kw.rows;
    const int H = keys_only ? 0 : g_.idx_heads;
    mx8(w, s.qkv, x, rows, w.proj, !xq);
    bf16(s.idx_kw.w, kwr, E, x, rows, w.kw, kwr);
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, stream_);
        mx8(w, s.idx_q, w.xln, rows, w.iq);
    }
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    const auto keys_of_rows = [&](const SdsaCache& sc, int r0, int n) {
        kv_store(w.proj + (size_t) r0 * ld + qd, w.proj + (size_t) r0 * ld + qd + g_.head_dim, ld, pos + r0, n, sc, stream_);
        idx_prepare(w.iq + (size_t) r0 * g_.idx_heads * g_.idx_dim, w.kw + (size_t) r0 * kwr, kwr, s.k_norm, s.k_norm_b,
                    g_.idx_eps, pos + r0, n, H, head_scale, sc, w.qf + (size_t) r0 * g_.idx_heads * g_.idx_dim,
                    w.qw + (size_t) r0 * g_.idx_heads, stream_);
    };
    if (segs_.empty() || state == -1) keys_of_rows(c, 0, rows);
    else
        for (const Seg& sg : segs_) keys_of_rows(seg_cache(sg, state), sg.row0, sg.rows);
}

// The sparse attention of the rows' inputs `x` (positions `pos`, keys below `keys`) into `out`. In a batch window each
// segment's rows read its session's cache (layer `state`) up to its own keys' bound.
void Session::sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   int64_t keys, float* out, bool xq, int state) {
    sdsa_keys(w, s, c, x, rows, pos, false, xq, state);
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows;
    const int H = g_.idx_heads;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const bool use_q8 = !prompt_rows(rows);
    const size_t q8_row_bytes = (size_t) g_.n_head * (size_t) (g_.head_dim / 32) * 36;
    const auto attend = [&](const SdsaCache& sc, int row0, int nrows, int64_t kb) {
        const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(kb, 1)));
        for (int r0 = row0; r0 < row0 + nrows; r0 += pass) {   // the scores' scratch holds a pass
            const int n = std::min(pass, row0 + nrows - r0);
            idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, g_.top_k, sc, kb, w.scores,
                       kb, stream_);
            idx_topk(w.scores, kb, pos + r0, n, g_.top_k, kb, w.sel, w.top_scr, stream_);
            if (use_q8)
                sdsa_attend_q8_1(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc, kb,
                                 w.attn_scr, static_cast<uint8_t*>(w.xq) + (size_t) r0 * q8_row_bytes, stream_);
            else   // a prompt chunk: a block per row, no chunk scratch
                sdsa_attend_rows(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc,
                                 w.att + (size_t) r0 * qd, stream_);
        }
    };
    if (segs_.empty() || state == -1) {
        attend(c, 0, rows, keys);
    } else {
        // each segment's indexer picks into its rows of w.sel, then one attention over every row, each on its own
        // session's cache (the batch's row table): a row's chunks and merge are what its own window's are
        int64_t most = 1;
        for (const Seg& sg : segs_) {
            const SdsaCache& sc = seg_cache(sg, state);
            idx_scores(w.qf + (size_t) sg.row0 * H * g_.idx_dim, w.qw + (size_t) sg.row0 * H, pos + sg.row0, sg.rows, H, g_.top_k,
                       sc, sg.keys, w.scores, sg.keys, stream_);
            idx_topk(w.scores, sg.keys, pos + sg.row0, sg.rows, g_.top_k, sg.keys, w.sel + (size_t) sg.row0 * g_.top_k, w.top_scr,
                     stream_);
            most = std::max(most, sg.keys);
        }
        const SdsaCache& c0 = seg_cache(segs_[0], state);
        sdsa_attend_q8_1(w.proj, ld, pos, w.sel, rows, g_.n_head, g_.top_k, scale, c0, most, w.attn_scr, w.xq, stream_,
                         m_.batch().row_kv + (size_t) (state == kMtpState ? g_.sdsa_layers() : state) * kBatchCap);
    }
    mx8(w, s.out, w.att, rows, out, !use_q8);
}

// The routed experts of the rows' inputs `x` (normed) into `out`: the router, the latent projection, the experts on the
// card from the tier's table (and those off it through the doorbell, `ring`), their weighted sum's norm and the projection
// back. moe_start up to the experts' launch (the CPU's begin at once), moe_finish from their merge: the block reads its
// experts' input before its mixer, so the mixer and the shared expert run while the CPU works.
void Session::moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out) {
    moe_start(w, mw, x, rows, ring);
    moe_finish(w, mw, rows, ring, out);
}

void Session::moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring) {
    const int E = g_.n_embd, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    if (prompt_rows(rows)) {   // a prompt chunk: the products on the tensor cores, every expert on the card or staged
        prompt_->route(x, rows, mw.router.w, mw.bias, ra, mw.lat_down.w, w.rlog, w.ids, w.rw, w.lat, stream_);
        prompt_->experts(mw.layer, w.lat, w.ids, rows, w.ex_rows, stream_);
    } else {
        moe_route(w, mw, x, rows, ring);
        decode_own(w, mw, rows);
    }
}

// `warm`: the next block's first matrix, pulled into L2 while the merge waits on the host.
void Session::moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out, const Mx8* warm) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    if (prompt_rows(rows)) prompt_->join(w.ex_rows, stream_);
    if (!prompt_rows(rows) && ring && m_.experts()->off_card())
        m_.experts()->merge(mw.layer, rows, w.ids, w.ex_rows, stream_, warm ? warm->w : nullptr,
                            warm ? (size_t) warm->rows * (size_t) (warm->K / 128) * 132 : 0);
    else if (!prompt_rows(rows) && m_.experts()->off_card() && m_.experts()->peer())
        m_.experts()->merge_peer(mw.layer, rows, w.ids, w.ex_rows, stream_);
    latent_combine(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.latn, stream_);
    bf16(mw.lat_up.w, E, LT, w.latn, rows, out, E);
}

// A window's routed experts: the router, the latent projection and what leaves the card (the doorbell), then the card's own
// experts from the tier's table. Those off the card are rung through the doorbell (merged by moe_finish); without `ring` (the
// drafter's: a draft only has to be likely, and the window verifies it) those in RAM add nothing and a second card's still come
// (its doorbell visit costs no CPU pool).
void Session::moe_route(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    const core::ExpertTier& t = *m_.tier();
    if (t.route_lossy()) {   // --route-prior, --route-tail-skip
        ra.held = t.held_tabs(mw.layer);
        ra.prior = t.route_prior();
    }
    bk::router_bf16(x, mw.router.w, mw.bias, rows, ra, w.rlog, w.ids, w.rw, stream_);
    if (t.route_tail_skip() > 0 && !prompt_rows(rows))
        bk::route_tail_skip(w.ids, w.rw, ra.held, rows * k, k, t.route_tail_skip(), g_.n_expert, t.route_counts(), stream_);
    bf16(mw.lat_down.w, LT, E, x, rows, w.lat, LT);
    decode_send(w, mw, rows, ring);
}

void Session::decode_send(Work& w, const MoeWeights& mw, int rows, bool ring) {
    const int LT = g_.n_latent, k = g_.n_used;
    TierExperts& ex = *m_.experts();
    const bool off = ex.off_card() && ring;
    if (ring) ex.peer_send(mw.layer, rows, w.lat, w.ids, stream_);   // the second card starts before the card's own experts
    if (off) ex.ring(mw.layer, rows, w.lat, w.ids, stream_);
    else if (ex.off_card()) {   // the cards' alone: a second card's pairs through the doorbell, the RAM tier's left out
        cudaMemsetAsync(w.ex_rows, 0, (size_t) rows * k * LT * 4, stream_);
        if (ex.peer()) ex.ring_peer(mw.layer, rows, w.lat, w.ids, stream_);
    }
}

void grouped_experts(Work& w, const Geometry& g, const ExpertLayer& layer, const unsigned long long* table,
                     const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const int pairs = rows * g.n_used;
    bk::native_quantize_q8_1(lat, w.exq, g.n_latent, rows, st);
    bk::moe_plan(ids, rows, g.n_used, g.n_expert, table, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, st);
    bk::native_expert_grouped(layer.layout, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, std::min(pairs, g.n_expert),
                              pairs, w.exq, w.ex_scr, out, st);
}

void Session::decode_own(Work& w, const MoeWeights& mw, int rows) {
    const ExpertLayer& layer = m_.pack().experts[(size_t) mw.layer];
    if (layer.mixed()) {   // the MXFP4 experts, then the EXL3 ones: each call plans the pairs its table has addresses for
        const TierExperts& ex = *m_.experts();
        const int pairs = rows * g_.n_used;
        grouped_experts(w, g_, layer, ex.tab_mxfp4(mw.layer), w.lat, w.ids, rows, w.ex_rows, stream_);
        bk::moe_plan(w.ids, rows, g_.n_used, g_.n_expert, ex.tab_exl3(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_);
        bk::exl3_gateless_grouped(g_.n_latent, g_.n_ff_exp, g_.clamp, ex.exl3_descs(mw.layer), w.ids, w.ex_ptr, w.ex_start, w.ex_ng,
                                  w.ex_dst, w.ex_tok, std::min(pairs, g_.n_expert), pairs, w.lat, w.ex_scr, w.ex_rows, stream_);
        return;
    }
    grouped_experts(w, g_, m_.pack().experts[(size_t) mw.layer], m_.experts()->tab(mw.layer),
                    w.lat, w.ids, rows, w.ex_rows, stream_);
}

// A window's squared ReLU in place, its q8_1 codes in w.xq for the product after it.
void Session::glu(Work& w, float* h, int64_t n) {
    relu2_q8_1(h, h, w.xq, n, g_.clamp, stream_);
}

void Session::shared_expert(Work& w, const MoeWeights& mw, const float* x, int rows, float* out, bool xq) {
    if (prompt_rows(rows)) {
        prompt_->mlp(mw.sh_up, mw.sh_down, x, rows, out, stream_);
        return;
    }
    mx8(w, mw.sh_up, x, rows, w.ffh, !xq);
    glu(w, w.ffh, (int64_t) rows * mw.sh_up.rows);
    mx8(w, mw.sh_down, w.ffh, rows, out, false);
}

// The blocks and the head over `rows` rows (tokens and positions staged, the streams embedded): every row's final normed
// state into w.hn (and the session's tap with `window`), the head over the last `head` rows into the logits. A
// sublayer's write into the streams waits for the next reads, and goes with them in one stream_step; a window's reads
// for a product also leave their q8_1 codes in w.xq.
void Session::body(Work& w, int rows, int head, int64_t keys, bool window, int only_block) {
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const int32_t* pos = w.io + w.R;
    void* xq = prompt_rows(rows) ? nullptr : w.xq;   // a window's, a batch window's too (w.xq holds its rows)
    const bool fork = !prompt_rows(rows);
    struct Write {
        const float *u = nullptr, *u2 = nullptr, *write = nullptr, *retain = nullptr;
    } pend;
    const auto step = [&](StreamRead a, StreamRead b, int n) {
        const StreamRead rd[2] = {a, b};
        stream_step(w.streams, pend.u, pend.u2, pend.write, pend.retain, g_.max_forget, rd, n, eps, rows, E, stream_);
        pend = {};
    };
    const auto& blocks = m_.blocks();
    const size_t first = only_block < 0 ? 0 : (size_t) only_block;
    const size_t end = only_block < 0 ? blocks.size() : first + 1;
    for (size_t bi = first; bi < end; ++bi) {
        const BlockWeights& b = blocks[bi];
        if (b.b.kind == Kind::Mlp) {
            step({b.ffn.read, b.ffn_norm, w.xf, xq}, {}, 1);
            if (prompt_rows(rows)) {
                prompt_->mlp(b.up, b.down, w.xf, rows, w.upd, stream_);
            } else {
                mx8(w, b.up, w.xf, rows, w.ffh, !xq);
                glu(w, w.ffh, (int64_t) rows * b.up.rows);
                mx8(w, b.down, w.ffh, rows, w.upd, false);
            }
            bk::abl_project(w.upd, nullptr, rows, E, b.abl.q, b.abl.k, b.abl.s1, stream_);
            pend = {w.upd, nullptr, b.ffn.write, b.ffn.retain};
            continue;
        }
        if (b.moe.layer >= 0) {
            step({b.moe.read, b.moe.norm, w.xr, nullptr}, {b.attn.read, b.attn_norm, w.xa, xq}, 2);
            if (fork) {   // the card's own experts beside the mixer
                // The router, the latent projection and what leaves the card go first, on this stream: the mixer's first
                // product fills every SM for a while, and a kernel forked behind it waits for that. The route ends with
                // the doorbell's choice-log copy when experts are off the card, otherwise with the latent projection, a
                // kernel that calls pdl_wait before it reads or writes anything; the product's own pdl_wait therefore
                // still covers everything before it
                moe_route(w, b.moe, w.xr, rows, true);
                cudaEventRecord(fork_ev_, stream_);
                cudaStreamWaitEvent(side_, fork_ev_, 0);
                std::swap(stream_, side_);
                {
                    const bk::PdlScope pdl(true, true);
                    decode_own(w, b.moe, rows);
                }
                std::swap(stream_, side_);
                cudaEventRecord(join_ev_, side_);
            } else {
                moe_start(w, b.moe, w.xr, rows, true);
            }
        } else {
            step({b.attn.read, b.attn_norm, w.xa, xq}, {}, 1);
        }
        if (b.b.kind == Kind::Gdp) gdp(w, b, rows, window, xq != nullptr);
        else sdsa(w, b.sdsa, caches_[(size_t) b.state], w.xa, rows, pos, keys, w.upd, xq != nullptr, b.state);
        bk::abl_project(w.upd, nullptr, rows, E, b.abl.q, b.abl.k, b.abl.s0, stream_);
        pend = {w.upd, nullptr, b.attn.write, b.attn.retain};
        if (b.moe.layer < 0) continue;
        step({b.ffn.read, b.ffn_norm, w.xf, xq}, {}, 1);
        shared_expert(w, b.moe, w.xf, rows, w.upd, xq != nullptr);
        if (fork) cudaStreamWaitEvent(stream_, join_ev_, 0);
        const BlockWeights* nb = bi + 1 < blocks.size() ? &blocks[bi + 1] : nullptr;
        const Mx8* warm = !nb ? nullptr : nb->b.kind == Kind::Gdp ? &nb->gdp.in : nb->b.kind == Kind::Mlp ? &nb->up : &nb->sdsa.qkv;
        moe_finish(w, b.moe, rows, true, w.routed, warm);
        bk::abl_project(w.upd, w.routed, rows, E, b.abl.q, b.abl.k, b.abl.s1, stream_);
        pend = {w.upd, w.routed, b.ffn.write, b.ffn.retain};
    }
    if (only_block >= 0) {
        step({}, {}, 0);   // commit the pending residual before another chunk reuses the scratch
        return;
    }
    step({m_.readout(), m_.output_norm(), w.hn, nullptr}, {}, 1);
    if (!segs_.empty()) {   // a batch window: each segment's taps to its session, every row's logits to the shared rows
        for (const Seg& sg : segs_)
            cudaMemcpyAsync(sg.s->tap_, w.hn + (size_t) sg.row0 * E, (size_t) sg.rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
        if (head > 0) mx8(w, m_.head(), w.hn, rows, m_.batch().logits);
        return;
    }
    if (window) cudaMemcpyAsync(tap_, w.hn, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
    if (head > 0) mx8(w, m_.head(), w.hn + (size_t) (rows - head) * E, head, logits_);
    if (window) cudaMemcpyAsync(tap_, w.hn, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err) {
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
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice,
                        st);
    }
    sampling_ = sp;
    bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace xolotl::models::mistral5
