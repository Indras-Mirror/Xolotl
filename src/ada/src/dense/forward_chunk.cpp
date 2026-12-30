// src/dense/forward_chunk.cpp - a prompt chunk of the dense stack: its start, its layers, its finish, and the block
// drafter's context from a chunk and from a window.
#include "forward_ops.hpp"

namespace xolotl::dense {

void chunk_start(Model& m, SessionState& st, const int32_t* tokens, const float* rows, int T, const int32_t* pos3,
                 const int32_t* bounds) {
    const Geometry& g = m.g;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    const int32_t own[2] = {0, T};
    cudaMemcpyAsync(b.bounds, bounds ? bounds : own, sizeof own, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, pos3, (size_t) T * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (tokens == nullptr && rows == nullptr) return;   // the residual is placed by the caller
    // the chunk's input rows in FP32 (tmp), then the BF16 residual (the BF16 embedding rows exactly)
    if (tokens == nullptr) {
        cudaMemcpyAsync(b.tmp, rows, (size_t) T * H * sizeof(float), cudaMemcpyHostToDevice, s);
    } else {   // with rows too: they stand where a token is negative
        std::vector<int32_t> ids(tokens, tokens + T);
        for (int32_t& t : ids) t = std::max(t, 0);
        cudaMemcpyAsync(b.tok, ids.data(), (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, b.tok, T, H, b.tmp, s);
        for (int t = 0, e = 0; rows != nullptr && t < T; t = e) {
            for (e = t + 1; e < T && (tokens[e] < 0) == (tokens[t] < 0);) ++e;
            if (tokens[t] < 0)
                cudaMemcpyAsync(b.tmp + (size_t) t * H, rows + (size_t) t * H, (size_t) (e - t) * H * sizeof(float), cudaMemcpyHostToDevice, s);
        }
    }
    kernels::to_bf16(b.tmp, residual(b), (int64_t) T * H, s);
    // the drafter's history needs the chunk's inputs: its next-token embeddings are the chunk's own rows 1..T-1
    if (st.mtp_kc != nullptr) cudaMemcpyAsync(b.cat, b.tmp, (size_t) T * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
}

void chunk_layers(Model& m, SessionState& st, int T, int64_t pos, int l0, int l1, const BlockDrafter* taps, bool read_last) {
    const Geometry& g = m.g;
    const Weights& w = m.w;
    const cudaStream_t s = st.stream;
    // A chunk gives no logits (a prompt's last token runs as a decode window), so the last layer's rows are read only by
    // a drafter: the MTP history takes every row's final hidden state, a block drafter the rows of its target layers.
    // When neither reads them, the last layer leaves only what the session keeps: an attention layer its cells; its FFN
    // is not run.
    const bool last_read = read_last || st.mtp_kc != nullptr ||
                           (taps && std::find(taps->target_layers.begin(), taps->target_layers.end(), g.n_layers - 1) !=
                                        taps->target_layers.end());
    // K/V streaming: the next attention layer that attends gets its earlier far cells staged meanwhile
    const auto prefetch_from = [&](int il0) {
        if (m.stage.at >= pos) return;
        for (int j = il0; j < l1; ++j)
            if (w.layers[(size_t) j].kind == Mixer::Attention) {
                if (j < g.n_layers - 1 || last_read) stage_prefetch(m, st.far_kv[(size_t) m.attn_index[(size_t) j]], pos, s);
                return;
            }
    };
    prefetch_from(l0);
    size_t next_target = 0;
    if (taps)
        while (next_target < taps->target_layers.size() && taps->target_layers[next_target] < l0) ++next_target;
    AblRows abl(residual(m.cs), residual_before(m), T, g.n_embd, s);
    for (int il = l0; il < l1; ++il) {
        const Layer& L = w.layers[(size_t) il];
        const bool unread = il == g.n_layers - 1 && !last_read;
        if (!unread) abl.before(il);
        if (L.kind == Mixer::Gdn) {
            chunk_gdn(m, st, L, m.gdn_index[(size_t) il], T, s);
        } else {
            const int ai = m.attn_index[(size_t) il];
            chunk_attn(m, L, st.kc[(size_t) ai], st.vc[(size_t) ai], T, pos, s, st.kq[(size_t) ai], unread, st.far_kv[(size_t) ai]);
            if (!unread) prefetch_from(il + 1);
        }
        if (unread) break;
        abl.after(0);
        chunk_ffn(m, L, T, s);
        abl.after(1);
        if (taps && next_target < taps->target_layers.size() && taps->target_layers[next_target] == il)
            chunk_tap(m, st, T, *taps, next_target++);
    }
}

void chunk_tap(Model& m, SessionState& st, int T, const BlockDrafter& taps, size_t j) {
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = m.g.n_embd;
    const Linear& fc = taps.fc[j];
    kernels::to_f32(residual(b), b.xn, (int64_t) T * H, s);   // the target layer's rows for the drafter's fc
    chunk_act(m, b.xn, fc.type, H, T, s);
    gemm(m, fc, j == 0 ? b.dacc : b.tmp, T, s);
    if (j > 0) kernels::add_scaled(b.dacc, b.tmp, nullptr, (int64_t) T * H, s);
}

void block_ctx_chunk(Model& m, SessionState& st, const float* dacc, int n, int64_t pos) {
    const BlockDrafter& bd = m.w.dflash;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = m.g.n_embd;
    kernels::rms_norm_rows(dacc, bd.hidden_norm, b.xn, n, H, bd.eps, s);
    chunk_act(m, b.xn, bd.layers[0].k.type, H, n, s);
    std::vector<int32_t> p3;
    text_positions(p3, n, pos, 0);
    cudaMemcpyAsync(b.pos, p3.data(), p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    struct ChunkOps {   // the chunk's products of the keys and values (chunk_act's activations)
        Model& m;
        const BlockDrafter& bd;
        cudaStream_t s;
        spec::dflash2::LayerVecs layer(int l) const {
            const BlockDrafter::Layer& D = bd.layers[(size_t) l];
            return {D.attn_norm, D.ffn_norm, D.q_norm, D.k_norm, D.base_a, D.base_f};
        }
        void kv(int l, const void*, float* k, float* v, int rows) {
            gemm(m, bd.layers[(size_t) l].k, k, rows, s);
            gemm(m, bd.layers[(size_t) l].v, v, rows, s);
        }
    } ops{m, bd, s};
    spec::dflash2::context_layers(ops, (int) bd.layers.size(), block_shape(m, bd), nullptr, b.k, b.v, b.pos, n, st.dk.data(),
                                  st.dv.data(), pos, st.dctx_cap, s);
}

bool chunk_finish(Model& m, SessionState& st, int T, int64_t pos, std::string& err, const int32_t* pos3) {
    const Geometry& g = m.g;
    const Weights& w = m.w;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    if (m.o.drafter == Drafter::Block) block_ctx_chunk(m, st, b.dacc, T, pos);   // the chunk's rows become its context
    if (!cuda_ok("dense chunk", err)) return false;
    if (st.mtp_kc == nullptr) return true;
    // the drafter's pairs (main's normed row at cell c, the input row at c + 1): the waiting tail first
    kernels::rms_norm_rows(residual(b), w.out_norm, b.hn + H, T, H, g.eps, s);
    const bool tail = st.tail_cell == pos - 1 && pos > 0;
    const int32_t prev_tail[3] = {st.tail_pos3[0], st.tail_pos3[1], st.tail_pos3[2]};
    if (tail) cudaMemcpyAsync(b.hn, st.tail, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(st.tail, b.hn + (size_t) T * H, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
    st.tail_cell = pos + T - 1;
    if (pos3 != nullptr) {
        const int32_t* last = pos3 + (size_t) (T - 1) * 3;
        st.tail_pos3[0] = last[0];
        st.tail_pos3[1] = last[1];
        st.tail_pos3[2] = last[2];
    } else {
        st.tail_pos3[0] = st.tail_pos3[1] = st.tail_pos3[2] = (int32_t) (pos + T - 1 + st.rope_delta);
    }
    // the embeddings moved past the normed rows: emb rows [T][H] at b.cat, normed rows at b.hn (+H when no tail)
    const int n = tail ? T : T - 1;
    if (n <= 0) return true;
    std::vector<int32_t> mtp_pos3;
    if (pos3 != nullptr) {
        mtp_pos3.resize((size_t) n * 3);
        size_t dst = 0;
        if (tail) {
            mtp_pos3[0] = prev_tail[0];
            mtp_pos3[1] = prev_tail[1];
            mtp_pos3[2] = prev_tail[2];
            dst = 3;
        }
        if (T > 1) std::copy(pos3, pos3 + (size_t) (T - 1) * 3, mtp_pos3.data() + dst);
    }
    return mtp_chunk(m, st, tail ? b.hn : b.hn + H, nullptr, tail ? b.cat : b.cat + H, n, tail ? pos - 1 : pos, err,
                     pos3 != nullptr ? mtp_pos3.data() : nullptr);
}

bool forward_chunk(Model& m, SessionState& st, const int32_t* tokens, const float* rows, int T, int64_t pos,
                   const int32_t* pos3, std::string& err, bool paced) {
    if (m.split) return split_chunk(m, st, tokens, rows, T, pos, pos3, err);
    if (!m.ensure_chunk(err)) return false;
    chunk_start(m, st, tokens, rows, T, pos3);
    const BlockDrafter* taps = m.o.drafter == Drafter::Block ? &m.w.dflash : nullptr;
    if (!paced) {
        chunk_layers(m, st, T, pos, 0, m.g.n_layers, taps);
    } else {
        constexpr int kSlice = 2;   // layers a slice launches
        for (int l0 = 0, i = 0; l0 < m.g.n_layers; l0 += kSlice, ++i) {
            if (i >= 2) cudaEventSynchronize(m.pace[i % 2]);   // the slice before the last has run
            // the slice's share of the step budget: its rows times its part of the layers
            const int64_t cost = ((int64_t) T * std::min(kSlice, m.g.n_layers - l0) + m.g.n_layers - 1) / m.g.n_layers;
            model::beside_take(cost);
            chunk_layers(m, st, T, pos, l0, std::min(m.g.n_layers, l0 + kSlice), taps);
            cudaEventRecord(m.pace[i % 2], st.stream);
        }
    }
    return chunk_finish(m, st, T, pos, err, pos3);
}

bool block_ctx_window(Model& m, SessionState& st, int n, int64_t pos, std::string& err) {
    if (n <= 0 || n > kWindow) {
        err = "block drafter context: invalid row count";
        return false;
    }
    const BlockDrafter& bd = m.bd_dec;
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    const int H = m.g.n_embd;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    const int32_t bounds[2] = {0, n}, first[2] = {(int32_t) pos, 0};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos0, first, sizeof first, cudaMemcpyHostToDevice, s);
    int32_t p3[kWindow * 3];
    for (int t = 0; t < n; ++t) p3[t * 3] = p3[t * 3 + 1] = p3[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(b.bpos, p3, (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    bool all_wg = on_wg(bd.layers[0].k.type);
    for (const BlockDrafter::Layer& D : bd.layers)
        all_wg = all_wg && D.k.type == bd.layers[0].k.type && D.v.type == bd.layers[0].k.type;
    auto run_body = [&]() {
        kernels::PdlScope pdl(true, true);
        const void* xq = wnorm(m, st.dacc, bd.hidden_norm, all_wg ? nullptr : b.xn, bd.layers[0].k.type, H, n, bd.eps, s);
        BlockOps ops{m, bd, s};
        ops.kx = all_wg ? nullptr : b.xn;
        spec::dflash2::context_layers(ops, (int) bd.layers.size(), block_shape(m, bd), xq, b.bk, b.bv, b.bpos, n,
                                      st.dk.data(), st.dv.data(), pos, st.dctx_cap, s, b.pos0);
    };
    cudaGraphExec_t& ge = st.bctx_wg[n];
    if (ge) {
        if (cudaGraphLaunch(ge, s) != cudaSuccess) return cuda_ok("block drafter context graph", err) && false;
        if (m.ws_done) cudaEventRecord(m.ws_done, s);
        return cuda_ok("block drafter context", err);
    }
    run_body();
    if (!cuda_ok("block drafter context", err)) return false;
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        run_body();
        if (cudaStreamEndCapture(s, &graph) == cudaSuccess && cudaGraphInstantiate(&ge, graph, 0) == cudaSuccess) {
            cudaGraphDestroy(graph);
        } else {
            if (graph) cudaGraphDestroy(graph);
            ge = nullptr;
        }
    }
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("block drafter context", err);
}

}  // namespace xolotl::dense
