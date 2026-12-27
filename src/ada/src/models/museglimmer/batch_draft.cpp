// src/models/museglimmer/batch_draft.cpp - the DFlash 2 drafter for several sessions at once: their blocks side by side in
// passes of as many blocks as the shared scratch's rows hold (the slots of a batch round), each block reading its own
// session's rings. A block's rows come out as they would alone (every product and the attention are row-independent,
// the attention's split set by the rings' cells alone), so its drafts are its solo drafts; a pass of one block is
// draft_begin, which also walks the block's best-first tree for a solo window (tree_window).
#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/session_internal.hpp"

namespace xolotl::models::museglimmer {

model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    if (count <= 0) return {};
    std::vector<Session*> ss((size_t) count);
    for (int i = 0; i < count; ++i) {
        ss[(size_t) i] = dynamic_cast<Session*>(peers[i]);
        if (!ss[(size_t) i] || &ss[(size_t) i]->m_ != &m_) return {model::Status::Error, "museglimmer: a draft batch of sessions of another model"};
    }
    return draft_blocks(ss.data(), anchors, pos, n, count);
}

// Session i's block after anchors[i], the token at pos[i]; no block (and no drafts) when n[i] < 1, its rings lack the row
// before pos[i] or the context has no room for a block. Every block offers its B - 1 drafts, capped by the window and the
// context (the policy picks the window from their chances).
model::Result Session::draft_blocks(Session* const* ss, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    if (!m_.has_drafter()) return {model::Status::NotImplemented, "museglimmer: the pack has no drafter"};
    const DraftWeights& w = m_.drafter();
    const DraftGeometry& dg = w.g;
    const int B = dg.block, E = g_.n_embd;
    const int64_t V = g_.n_vocab;
    std::vector<int> act;
    for (int i = 0; i < count; ++i) {
        Session& x = *ss[i];
        DraftState& ds = *x.ds_;
        ds.pending = 0;
        ds.tree_ready = false;
        if (n[i] < 1 || pos[i] < 1 || pos[i] - 1 < ds.from || pos[i] > ds.end || m_.context() - pos[i] < B) continue;
        if (model::Result b = x.kv_back(std::min<int64_t>(pos[i] + B, m_.context())); !b.ok()) {
            if (b.status == model::Status::Refused) continue;
            return b;
        }
        act.push_back(i);
    }
    if (act.empty()) return {};
    // the passes run on the first block's session's stream, after every other session's own work; the main scratch's
    // drafter buffers take one pass at a time
    Shared& sh = *sh_;
    DraftScratch& d = sh.draft;
    const cudaStream_t s = ss[act[0]]->stream_;
    for (size_t a = 1; a < act.size(); ++a)
        if (cudaStreamSynchronize(ss[act[a]]->stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: a session's stream failed"};
    cudaStreamWaitEvent(s, sh.draft_done, 0);
    const int per = std::max(1, std::min(sh.R / B, kernels::kWindowSegsMax));
    for (size_t a0 = 0; a0 < act.size(); a0 += (size_t) per) {
        const int S = (int) std::min<size_t>((size_t) per, act.size() - a0), R = S * B;
        spec::dflash2::Seg seg[kernels::kWindowSegsMax];
        int r0[kernels::kWindowSegsMax + 1] = {};
        for (int k = 0; k < S; ++k) {
            const int i = act[a0 + (size_t) k];
            DraftState& ds = *ss[i]->ds_;
            r0[k + 1] = r0[k] + B;
            ds.tok_h[0] = anchors[i];
            for (int t = 1; t < B; ++t) ds.tok_h[t] = dg.mask_id;
            cudaMemcpyAsync(d.tok + r0[k], ds.tok_h, (size_t) B * 4, cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(ds.anchor, ds.tok_h, 4, cudaMemcpyHostToDevice, s);
            upload_positions(ds.pos_h, d.bpos + (size_t) r0[k] * 3, B, pos[i], s);
            seg[k] = {ds.dk.data(), ds.dv.data(), pos[i], B, ds.cells, ds.from, nullptr};
        }
        // the drafts each block offers: a lone block every one the window and the context take (its tree walks all B - 1
        // rows); a block of a batch round's pass at most what its session asked (its share of the next round's rows: the
        // selector's walk picks draft j from the rows before it, so the first ones are those of the whole block)
        int kd[kernels::kWindowSegsMax], h0[kernels::kWindowSegsMax + 1] = {};
        for (int k = 0; k < S; ++k) {
            const int i = act[a0 + (size_t) k];
            kd[k] = (int) std::min<int64_t>({(int64_t) B - 1, (int64_t) ss[i]->max_window() - 1, m_.context() - pos[i] - 1});
            if (count > 1) kd[k] = std::min(kd[k], n[i]);
            h0[k + 1] = h0[k] + (count == 1 ? B - 1 : kd[k]);
        }
        // the head and the selector over the drafts' rows only: a lone block's rows 1 .. B - 1 in place, a pass's gathered
        const int Rh = h0[S];
        {
            bk::PdlScope pdl(true, true);
            const Mat& em = m_.embedding();
            embedding_rows(em, d.tok, R, g_.rms_eps, d.x, s, false);
            spec::dflash2::Scratch<float> sc;
            sc.x = d.x, sc.xn = d.xn, sc.dyn = d.dyn, sc.bh = d.bh, sc.bq = d.bq, sc.bk = d.bk, sc.bv = d.bv, sc.bqo = d.bqo;
            sc.battn = d.battn, sc.bao = d.bao, sc.tmp = d.tmp, sc.h = d.h, sc.bpos = d.bpos;
            PromptPath* tiles = alone() && sh.prompt.window_products() && w.layers[0].q.native() ? &sh.prompt : nullptr;
            DraftOps ops{w, g_, d.act, d.xn, sh.ws, s, tiles};
            spec::dflash2::block_layers(ops, dg.layers, draft_shape(g_), sc, seg, S, r0, R, d.att_cells, s);
            // the drafts' rows: normed, the model's head (its logits as the model draws from them), the selector's projection
            const float* rows = d.x + E;
            if (S > 1) {
                for (int k = 0; k < S; ++k)
                    cudaMemcpyAsync(d.tmp + (size_t) h0[k] * E, d.x + (size_t) (r0[k] + 1) * E, (size_t) kd[k] * E * 4, cudaMemcpyDeviceToDevice, s);
                rows = d.tmp;
            }
            wg::norm_pack(rows, w.norm, dg.eps, E, Rh, d.act, nullptr, s);
            const Mat& hm = m_.head();
            wg::Call c;
            c.fmt = wg::Format::Nvfp4;
            c.K = E;
            c.m[0] = {hm.w, hm.rows, hm.scale, d.hraw, hm.rows};
            if (hm.native() && tiles && prefill::mmq::fits(hm.type, hm.rows)) tiles->window_product(hm, d.act, d.hraw, Rh, s);
            else if (hm.native()) native_product(hm, d.act, d.hraw, Rh, sh.ws, s);
            else wg::gemm(c, d.act, Rh, sh.ws, s);
            // the head's plain rows score the candidates, as the release's drafter was trained (its candidate logits are
            // the head's output before the model's multiplier and softcap; those leave the model's argmax as it is, but
            // the selector's walk weighs the logprobs' spread: the plain rows accept about a third more drafts); the
            // logprobs read them in place, their first n_vocab of each row
            wg::Call cs;
            cs.fmt = wg::Format::Bf16;
            cs.K = E;
            cs.m[0] = {(const uint8_t*) w.sel_h, dg.rank, nullptr, d.sel, dg.rank};
            wg::gemm(cs, d.act, Rh, sh.ws, s);
        }
        for (int k = 0; k < S; ++k) {   // each block's path through its candidates, then its drafts to its session
            Session& x = *ss[act[a0 + (size_t) k]];
            DraftState& ds = *x.ds_;
            const int64_t row = h0[k];   // the block's first draft row among the head's rows
            if (count == 1) {
                // spec::dflash2::draft_path's two steps (the path's walk over the selector's dots of every candidate pair,
                // all computed first), the candidates' best-first tree for a solo window (tree_window) walked beside the
                // path on the tree's stream (a batch window takes the path)
                bk::row_logprobs(d.hraw, B - 1, V, d.tok + 1, dg.top_k, d.lp, d.lp_scratch, s, m_.head().rows);
                cudaEventRecord(ds.tree_go, s);
                cudaStreamWaitEvent(ds.tree_stream, ds.tree_go, 0);
                bk::candidate_tree(d.lp, bk::kLogprobStride, dg.top_k, d.sel, w.pred, w.succ, dg.rank, ds.anchor, B - 1,
                                   std::min(B, kTreeNodes), ds.tree, ds.tree_stream, ds.tree_scale, ds.tree_scale + kTreeNodes,
                                   d.tree_pairs);
                cudaMemcpyAsync(ds.tree_h, ds.tree, sizeof(bk::DraftTree), cudaMemcpyDeviceToHost, ds.tree_stream);
                cudaEventRecord(ds.tree_done, ds.tree_stream);
                bk::candidate_path(d.lp, bk::kLogprobStride, dg.top_k, d.sel, w.pred, w.succ, dg.rank, ds.anchor, B - 1, ds.ids,
                                   ds.conf, bk::CandidateDraw{}, s, nullptr, nullptr, d.pairs);
                cudaStreamWaitEvent(s, ds.tree_done, 0);
            } else {
                // spec::dflash2::draft_path's two steps, the logprobs over the head's rows in place
                bk::row_logprobs(d.hraw + (size_t) row * m_.head().rows, kd[k], (int) V, d.tok + r0[k] + 1, dg.top_k, d.lp,
                                 d.lp_scratch, s, m_.head().rows);
                bk::candidate_path(d.lp, bk::kLogprobStride, dg.top_k, d.sel + (size_t) row * dg.rank, w.pred, w.succ, dg.rank,
                                   ds.anchor, kd[k], ds.ids, ds.conf, bk::CandidateDraw{}, s, nullptr, nullptr, d.pairs);
            }
            cudaMemcpyAsync(ds.ids_h, ds.ids, (size_t) kd[k] * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(ds.conf_h, ds.conf, (size_t) kd[k] * 4, cudaMemcpyDeviceToHost, s);
            ds.pending = kd[k];
            if (count == 1) ds.tree_ready = true;
        }
    }
    cudaEventRecord(sh.draft_done, s);
    // each session's draft_end syncs its own stream: it waits for the passes
    for (size_t a = 1; a < act.size(); ++a) cudaStreamWaitEvent(ss[act[a]]->stream_, sh.draft_done, 0);
    std::string err;
    if (!check(err)) return {model::Status::Error, "museglimmer: the drafter: " + err};
    return {};
}

// The drafter's context of a batch window, inside its graph: every row's tap sum normed and through each drafter layer's k
// and v products once, then the keys and values prepared into each segment's session's rings in one launch a layer, a
// segment's cells from its first row's position on the card (the window's staged positions). A product's row does not
// depend on the rows beside it and the launch is bitwise one a segment, so each ring holds what its session's own commit of
// the segment writes. The rows' positions [R][3] were staged by batch_stage; batch_take notes each ring's new end.
void Session::batch_commit(const model::BatchView& v) {
    const DraftWeights& w = m_.drafter();
    const DraftGeometry& dg = w.g;
    DraftScratch& d = sh_->draft;
    const cudaStream_t s = v.stream;
    const int R = v.w.rows, E = g_.n_embd;
    wg::norm_pack(d.dacc, w.hidden_norm, dg.eps, E, R, d.dact, nullptr, s);
    DraftOps ops{w, g_, d.dact, nullptr, sh_->ws, s};
    const spec::dflash2::Shape sh = draft_shape(g_);
    kernels::PrepSegs ps;
    ps.n = v.n;
    for (int i = 0; i < v.n; ++i) {
        ps.row0[i] = v.w.segs[(size_t) i].row0;
        ps.cell0[i] = x_->io + x_->R + ps.row0[i];   // the segment's first position (stage)
    }
    ps.row0[v.n] = R;
    for (int l = 0; l < dg.layers; ++l) {
        ops.kv(l, d.dact, d.dk, d.dv, R);
        for (int i = 0; i < v.n; ++i) {
            DraftState& ds = *static_cast<Session*>(v.ss[i])->ds_;
            ps.kc[i] = ds.dk[(size_t) l];
            ps.vc[i] = ds.dv[(size_t) l];
        }
        kernels::attn_qk_prepare_segs(nullptr, d.dk, d.dv, nullptr, ops.layer(l).k_norm, sh.eps, sh.rope, d.cpos, 0, sh.n_kv, nullptr, ps, s,
                                      sh.head_dim, false, ds_->cells);
    }
}

}  // namespace xolotl::models::museglimmer
