// src/dense/forward_batch.cpp - a batch window of the dense stack: several sessions' rows through the layers in one
// forward, staged and launched as a graph.
#include "forward_ops.hpp"

namespace xolotl::dense {

namespace {

int batch_max_n_bucket(int max_n) {
    if (max_n <= 2) return 2;
    if (max_n <= 4) return 4;
    if (max_n <= 8) return 8;
    return 16;
}

void batch_gdn(Model& m, const Layer& L, int gi, size_t gdn_floats, int S, int rows, int max_n, cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd, C = g.conv_channels();
    const void* xq = wnorm(m, b.x, L.attn_norm, b.xn, L.qkv.type, H, rows, g.eps, s);
    kernels::DecRecArgs a = gdn_args(m, L);
    a.qkv = b.rq;
    a.single_in_place = true;   // a one-row segment's state goes straight back (stage_batch marks its session)
    // the gates once per row and head (they read b.xn only), beside the qkv/z product
    cudaEventRecord(m.gate_fork, s);
    cudaStreamWaitEvent(m.gate_side, m.gate_fork, 0);
    {
        kernels::PdlScope p(true, true);
        kernels::dec_gdn_gates(a, rows, b.gab, m.gate_side);
    }
    cudaEventRecord(m.gate_join, m.gate_side);
    prod_group(m, b.xn, xq, L.qkv.type, {{&L.qkv, b.rq}, {&L.z, b.z}}, rows, s);
    cudaStreamWaitEvent(s, m.gate_join, 0);
    // the raw output in b.y, normed there in place when the out product reads fp32 rows
    a.o = b.y;
    if (on_wg(L.out.type)) { a.y16 = (uint16_t*) b.xq; a.y = nullptr; }
    // a block row a segment, its GDN rows straight into its session's store (the commit's)
    // in a graph the recurrence still starts early behind the product (its edge from the gates is programmatic too,
    // and it reads them after its wait); launched directly it follows the join the plain way
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(s, &cap);
    {
        kernels::PdlScope p(true, cap != cudaStreamCaptureStatusActive);
        kernels::dec_gdn_rec_seg_split(a, b.btab->first, (size_t) gi * gdn_floats, S, max_n, rows, s,
                                       b.btab->sdst, (size_t) gi * m.rows * C, (size_t) gi * m.rows * g.gdn_v_heads, b.gab);
    }
    prod_add(m, L.out, on_wg(L.out.type) ? b.xq : wact(m, b.y, L.out.type, g.value_width(), rows, s), b.x, rows, s);
}

}  // namespace

model::GraphLru<core::CapturedGraph>::Key batch_graph_key(const Model& m, const BatchSeg* segs, int S) {
    int max_n = 1;
    for (int k = 0; k < S; ++k) max_n = std::max(max_n, segs[k].T);
    uint64_t need_xn = 0;
    if (m.lb == 0) {
        bool xn = !on_wg(m.wd.head.type);
        for (int k = 0; k < S && !xn; ++k) xn = segs[k].st->hid != nullptr;
        need_xn = xn ? 1u : 0u;
    }
    const int ntl = m.n_attn > 0 ? batch_attn_ntl(m, segs, S, false) : 1;
    const uint64_t attn_key =
        m.n_attn > 0 ? (((uint64_t) batch_total_tiles(m.g, segs, S, ntl) << 1) | (ntl == 2 ? 1u : 0u)) : 0u;
    return {
        m.n_gdn > 0 ? (uint64_t) S : 0u,
        m.n_gdn > 0 ? (uint64_t) batch_max_n_bucket(max_n) : 0u,
        attn_key,
        need_xn,
    };
}

// The batch window's work on the device, all of it from device inputs (tokens, positions, segment table and per-layer KV
// addresses), so it can be captured once per launch shape and replayed for any combination of sessions and positions.
// Per-session output copies (dacc, hid, logits) run outside the graph in Session::batch_take.
void batch_body(Model& m, const BatchSeg* segs, int S) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const cudaStream_t s = segs[0].st->stream;
    const int H = g.n_embd;
    int rows = 0, max_n = 1;
    for (int k = 0; k < S; ++k) {
        rows += segs[k].T;
        max_n = std::max(max_n, segs[k].T);
    }
    const int ntl = m.n_attn > 0 ? batch_attn_ntl(m, segs, S, false) : 1;
    const int total_tiles = m.n_attn > 0 ? batch_total_tiles(g, segs, S, ntl) : 0;
    const size_t gdn_floats = segs[0].st->gdn_floats;
    const Weights& w = m.wd;
    {
        kernels::PdlScope pdl(true);
        if (m.lb == 0) embed_rows(m, b.tok, rows, s);
        // the block drafter's features packed in b.dacc until Session::batch_take copies each session's rows
        AblRows abl(b.x, b.x0, rows, H, s);
        window_layers(m, rows, b.dacc, [&](int il) {
            const Layer& L = w.layers[(size_t) il];
            abl.before(il);
            if (L.kind == Mixer::Gdn) batch_gdn(m, L, m.gdn_index[(size_t) il], gdn_floats, S, rows, max_n, s);
            else batch_attn(m, L, m.attn_index[(size_t) il], rows, total_tiles, ntl, s);
            abl.after(0);
            win_ffn(m, L, rows, s);
            abl.after(1);
        }, s);
        if (m.lb > 0) return;   // the second card of a split has no head
        bool need_xn = !on_wg(w.head.type);
        for (int k = 0; k < S && !need_xn; ++k) need_xn = segs[k].st->hid != nullptr;
        prod(m, w.head, wnorm(m, b.x, w.out_norm, need_xn ? b.xn : nullptr, w.head.type, H, rows, g.eps, s), b.hl, rows, s);
    }
}

void stage_batch(Model& m, const BatchSeg* segs, int S, const int32_t* tokens, const int32_t* pos3) {
    if (S < 1 || S > kernels::kWindowSegsMax) return;
    WindowScratch& b = m.ws;
    const cudaStream_t s = segs[0].st->stream;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    rec_wait(m, s);
    int rows = 0;
    BatchTable tab{};
    tab.ameta.n = S;
    const int G = m.g.n_kv > 0 ? m.g.n_head / m.g.n_kv : 0;
    const int R = 16 * (m.n_attn > 0 ? batch_attn_ntl(m, segs, S, false) : 1);
    std::vector<kernels::AttnSegKv> host_kv;
    if (m.n_attn > 0) host_kv.resize((size_t) S * (size_t) m.n_attn);
    for (int k = 0; k < S; ++k) {
        SessionState& st = *segs[k].st;
        const int T = segs[k].T;
        st.alt_ready = false;   // the batch recurrence leaves its state to the commit, but a one-row segment's
        st.state_written = T == 1 && m.n_gdn > 0;   // state, which it writes in place (the commit keeps the conv history)
        tab.ameta.row0[k + 1] = rows + T;
        if (G > 0) tab.ameta.tile0[k + 1] = tab.ameta.tile0[k] + (T * G + R - 1) / R;
        tab.ameta.pos0[k] = (int32_t) segs[k].pos;
        tab.ameta.tree_mask[k] = segs[k].tree ? segs[k].tree->mask : nullptr;
        for (int ai = 0; ai < m.n_attn; ++ai)
            host_kv[(size_t) k * (size_t) m.n_attn + (size_t) ai] = {
                st.kc[(size_t) ai], st.vc[(size_t) ai], st.kq[(size_t) ai], st.far_kv[(size_t) ai]};
        tab.first[k] = {st.gdn, rows, 0, T, T, k, (int32_t) segs[k].pos, segs[k].tree ? segs[k].tree->parent : nullptr};
        const size_t C = (size_t) m.g.conv_channels(), HV = (size_t) m.g.gdn_v_heads;
        if (m.n_gdn > 0) tab.sdst[k] = {b.rec_qkv + rows * C, b.rec_h + rows * C, b.rec_gate + rows * HV, b.rec_beta + rows * HV};
        st.rec_row = rows;
        rows += T;
    }
    const int32_t bounds[2] = {0, rows};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.btab, &tab, sizeof tab, cudaMemcpyHostToDevice, s);
    if (!host_kv.empty())
        cudaMemcpyAsync(b.attn_kv, host_kv.data(), host_kv.size() * sizeof(kernels::AttnSegKv), cudaMemcpyHostToDevice, s);
    if (tokens) cudaMemcpyAsync(b.tok, tokens, (size_t) rows * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, pos3, (size_t) rows * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
}

namespace {

// One card of a layer split's batch window (forward_batch); `tokens` null on the second card. Only captured, as
// launch_window's: each card's graph keyed by launch shape alone in its model's batch.
bool launch_batch(Model& m, const BatchSeg* segs, int S, const int32_t* tokens, const int32_t* pos3, std::string& err) {
    const cudaStream_t s = segs[0].st->stream;
    stage_batch(m, segs, S, tokens, pos3);
    int rows = 0;
    for (int k = 0; k < S; ++k) rows += segs[k].T;
    model::GraphLru<core::CapturedGraph>::Key key = batch_graph_key(m, segs, S);
    key.push_back((uint64_t) rows);
    if (core::CapturedGraph* g = m.batch.graphs.find(key)) {
        if (!g->launch(s, err)) return false;
        return cuda_ok("dense batch window", err);
    }
    core::CapturedGraph g;
    if (!g.begin(s, err)) return false;
    batch_body(m, segs, S);
    if (!g.end(s, err)) return false;
    if (!m.batch.graphs.insert(std::move(key), std::move(g)).launch(s, err)) return false;
    return cuda_ok("dense batch window", err);
}

}  // namespace

bool forward_batch(Model& m, const BatchSeg* segs, int S, const int32_t* tokens, const int32_t* pos3, std::string& err) {
    if (S < 1 || S > kernels::kWindowSegsMax) {
        err = "dense batch window of " + std::to_string(S) + " segments exceeds kWindowSegsMax (" +
              std::to_string(kernels::kWindowSegsMax) + ")";
        return false;
    }
    if (m.helper) {
        err = "with experts on a second card one conversation runs at a time";
        return false;
    }
    if (m.split) {   // the later cards' sessions, their graphs first: each waits for the residual from the card before it
        lower_flags(*m.hand);
        if (m.split_model->hand != nullptr && m.split_model->hand != m.hand) lower_flags(*m.split_model->hand);
        std::vector<BatchSeg> ps((size_t) S);
        for (int k = 0; k < S; ++k) ps[(size_t) k] = {segs[k].st->peer.get(), segs[k].T, segs[k].pos};
        const core::OnDevice on(m.split_dev);
        if (!forward_batch(*m.split_model, ps.data(), S, nullptr, pos3, err)) return false;
    }
    return launch_batch(m, segs, S, tokens, pos3, err);
}

}  // namespace xolotl::dense
