// src/models/museglimmer/drafter.cpp - a Muse Glimmer session's drafter (drafter.hpp): the taps of a window's or a chunk's
// rows, their commit to the session's rings, and a block's drafts.
#include "models/museglimmer/drafter.hpp"

#include "xolotl/core/on_device.hpp"
#include "xolotl/spec/dflash2_block.hpp"
#include "models/museglimmer/session_internal.hpp"

#include <cmath>

namespace xolotl::models::museglimmer {
namespace {

// A tap's rows (bf16 in `act`) through its block of the feature projection, added into `dacc` (tap 0 writes it).
void tap_into(const DraftWeights& w, int j, const float* x, int rows, int E, void* act, float* dacc, float* tmp,
              const wg::Workspace& ws, cudaStream_t s) {
    wg::pack(x, E, E, rows, act, s);
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = E;
    c.m[0] = {w.fc[j].w, w.fc[j].rows, w.fc[j].scale, j == 0 ? dacc : tmp, E};
    if (w.fc[j].native()) native_product(w.fc[j], act, j == 0 ? dacc : tmp, rows, ws, s);
    else wg::gemm(c, act, rows, ws, s);
    if (j > 0) bk::add_scaled(dacc, tmp, nullptr, (int64_t) rows * E, s);
}

// The context of n rows (dacc: their projected taps) into the session's rings at pos ..
void commit_rows(const DraftWeights& w, const Geometry& g, DraftState& ds, const float* dacc, int n, int64_t pos, void* act, float* k,
                 float* v, const int32_t* cpos, const wg::Workspace& ws, cudaStream_t s) {
    DraftOps ops{w, g, act, nullptr, ws, s};
    wg::norm_pack(dacc, w.hidden_norm, w.g.eps, g.n_embd, n, act, nullptr, s);
    spec::dflash2::context_layers(ops, w.g.layers, draft_shape(g), act, k, v, cpos, n, ds.dk.data(), ds.dv.data(), pos, ds.cells, s);
    note_commit(ds, pos, n);
}

}  // namespace

void Session::drafter_tap(int j, const float* x, int rows) {
    if (!m_.has_drafter() || (view_ && no_context(*view_))) return;
    DraftScratch& d = x_->draft;
    tap_into(m_.drafter(), j, x, rows, g_.n_embd, d.dact, d.dacc, d.dtmp, x_->ws, stream_);
}

// A chunk's taps and its commit run the prompt path's products (the BF16 tensor cores over the weights' values, as its
// attention's): only the drafts depend on them.
void PromptPath::drafter_tap(int j, const float* x, int rows, cudaStream_t st) {
    if (!m_->has_drafter()) return;
    const int E = m_->geo().n_embd;
    if (main_) {   // [split] a later card: the rows to the main card, whose path runs the tap (the staging free once it has)
        int dev = 0;
        cudaGetDevice(&dev);
        cudaMemcpyPeerAsync(main_->x_rows(), m_->device(), x, dev, (size_t) rows * E * 4, st);
        cudaEventRecord(tap_sent_, st);
        {
            const core::OnDevice on(m_->device());
            cudaStreamWaitEvent(main_st_, tap_sent_, 0);
            main_->drafter_tap(j, main_->x_rows(), rows, main_st_);
            cudaEventRecord(tap_used_, main_st_);
        }
        cudaStreamWaitEvent(st, tap_used_, 0);
        return;
    }
    wg::pack(x, E, E, rows, dact_, st);
    // the chunk's MLP output is spent once its layer has ended
    product(m_->drafter().fc[j], j == 0 ? dacc_ : mlp_, E, dact_, rows, st);
    if (j > 0) bk::add_scaled(dacc_, mlp_, nullptr, (int64_t) rows * E, st);
}

void PromptPath::draft_commit(DraftState& ds, int rows, int64_t pos0, cudaStream_t st) {
    if (!m_->has_drafter()) return;
    const Geometry& g = m_->geo();
    const DraftWeights& w = m_->drafter();
    struct Ops {   // spec::dflash2::context_layers' products: the prompt path's
        PromptPath& p;
        const DraftWeights& w;
        int64_t kd;
        cudaStream_t s;
        spec::dflash2::LayerVecs layer(int l) const {
            const DraftLayer& L = w.layers[(size_t) l];
            return {L.attn_norm, L.ffn_norm, L.q_norm, L.k_norm, L.base_a, L.base_f};
        }
        void kv(int l, const void* a, float* k, float* v, int n) {
            p.product(w.layers[(size_t) l].k, k, kd, a, n, s);
            p.product(w.layers[(size_t) l].v, v, kd, a, n, s);
        }
    };
    const int64_t kd = (int64_t) w.g.n_kv * w.g.hd;
    Ops ops{*this, w, kd, st};
    upload_positions(cpos_h_, cpos_, rows, pos0, st);
    wg::norm_pack(dacc_, w.hidden_norm, w.g.eps, g.n_embd, rows, dact_, nullptr, st);
    spec::dflash2::context_layers(ops, w.g.layers, draft_shape(g), dact_, tmp_, tmp_ + (size_t) rows * kd, cpos_, rows, ds.dk.data(),
                                  ds.dv.data(), pos0, ds.cells, st);
    note_commit(ds, pos0, rows);
}

void Session::draft_commit(const float* dacc, int n, int64_t pos, cudaStream_t s) {
    if (!ds_) return;
    DraftScratch& d = x_->draft;
    upload_positions(ds_->cpos_h, d.cpos, n, pos, s);
    commit_rows(m_.drafter(), g_, *ds_, dacc, n, pos, d.dact, d.dk, d.dv, d.cpos, x_->ws, s);
}

void Session::draft_reset(int64_t pos) {
    if (!ds_) return;
    ds_->from = ds_->end = pos;
    ds_->pending = 0;
}

// One block after `anchor`, the token at `pos`: a pass of one block (batch_draft.cpp).
model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    Session* self = this;
    return draft_blocks(&self, &anchor, &pos, &n, 1);
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    if (!ds_) return {model::Status::NotImplemented, "museglimmer: the pack has no drafter"};
    DraftState& ds = *ds_;
    if (ds.pending == 0) return {};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the drafter failed"};
    if (ds.tree_ready) {
        // a solo window: the whole tree (a row costs a window about 1% of a plain step's time, less than a node far down
        // a likely path is worth), its nodes marked as a tree's by the chance 2: the window takes them all, and its verify
        // reports the kept path's length, as deep as the tree goes
        const bk::DraftTree& tr = *ds.tree_h;
        n = std::min({tr.n_nodes, max_n + 1, ds.pending + 1}) - 1;
        for (int i = 0; i < n; ++i) {
            ids[i] = tr.tokens[i + 1];
            conf[i] = 2.0f;
        }
        ds.tree_offered = n;
        ds.pending = 0;
        return {};
    }
    n = std::min(ds.pending, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ds.ids_h[i];
        conf[i] = ds.conf_h[i];
    }
    ds.pending = 0;
    return {};
}

}  // namespace xolotl::models::museglimmer
