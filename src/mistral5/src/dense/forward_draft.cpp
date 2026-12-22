// src/dense/forward_draft.cpp - the dense stack's drafter passes: the block drafter's drafts and the MTP drafter's chunk,
// window, step and batch.
#include "forward_ops.hpp"

namespace xolotl::dense {

bool block_draft(Model& m, SessionState& st, int32_t anchor, int64_t pos, int width, std::string& err) {
    SessionState* sts[1] = {&st};
    return block_draft_batch(m, sts, &anchor, &pos, &width, 1, err);
}

bool block_draft_batch(Model& m, SessionState* const* sts, const int32_t* anchors, const int64_t* pos, const int* widths, int S,
                       std::string& err, cudaStream_t stream) {
    if (S < 1 || S > m.rows) {
        err = "block drafter: a batch of " + std::to_string(S) + " sessions";
        return false;
    }
    const BlockDrafter& bd = m.bd_dec;
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const cudaStream_t s = stream ? stream : sts[0]->stream;
    const int H = g.n_embd;
    // session k's rows: r0[k] .. r0[k] + widths[k] - 1
    int r0[kBatch + 1] = {};
    for (int k = 0; k < S; ++k) {
        if (widths[k] < bd.block || widths[k] > kWindow) {
            err = "block drafter: a block of " + std::to_string(widths[k]) + " rows";
            return false;
        }
        r0[k + 1] = r0[k] + widths[k];
    }
    const int R = r0[S];
    if (R > m.rows) {
        err = "block drafter: a batch of " + std::to_string(R) + " rows";
        return false;
    }
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    // each block: its anchor, then mask tokens, at positions pos ..
    int32_t tok[kBatch];
    int32_t p3[kBatch * 3];
    for (int k = 0; k < S; ++k) {
        tok[r0[k]] = anchors[k];
        for (int i = 1; i < widths[k]; ++i) tok[r0[k] + i] = bd.mask_id;
        for (int i = 0; i < widths[k]; ++i) {
            int32_t* q = &p3[(r0[k] + i) * 3];
            q[0] = q[1] = q[2] = (int32_t) (pos[k] + i);
        }
        cudaMemcpyAsync(sts[k]->win_tok, &tok[r0[k]], sizeof(int32_t), cudaMemcpyHostToDevice, s);
    }
    const int32_t bounds[2] = {0, R};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.tok, tok, (size_t) R * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.bpos, p3, (size_t) R * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    const bool use_tree0 = S == 1 && bd.sel_u_scale != nullptr && sts[0]->dtree != nullptr && sts[0]->dgreedy;
    const bool can_capture = S == 1 && on_wg(m.w.head.type) && bd.window >= m.o.max_context && sts[0]->dctx_from == 0 &&
                             widths[0] == bd.block && sts[0]->dtemp == 0.0f;
    if (can_capture) {
        const int32_t first[2] = {(int32_t) pos[0], 0};
        cudaMemcpyAsync(b.pos0, first, sizeof first, cudaMemcpyHostToDevice, s);
    }
    auto run_body = [&](bool captured) {
    kernels::PdlScope pdl(true, true);   // after the uploads: each product stages its weights during the kernel before
    embed_rows(m, b.tok, R, s);
    spec::dflash2::Seg segs[kBatch];
    int64_t cells = 0;
    for (int k = 0; k < S; ++k) {
        SessionState& st = *sts[k];
        segs[k] = {st.dk.data(), st.dv.data(), pos[k], widths[k], st.dctx_cap, st.dctx_from, captured ? b.pos0 : nullptr};
        cells = std::max<int64_t>(cells, st.dctx_cap);
    }
    spec::dflash2::Scratch<uint16_t> sc;
    sc.x = b.x, sc.xn = b.xn, sc.dyn = b.dyn, sc.bh = b.bh, sc.bq = b.bq, sc.bk = b.bk, sc.bv = b.bv, sc.bqo = b.bqo;
    sc.battn = b.battn, sc.bao = b.bao, sc.tmp = b.tmp, sc.h = b.h, sc.bpos = b.bpos;
    BlockOps ops{m, bd, s};
    spec::dflash2::block_layers(ops, (int) bd.layers.size(), block_shape(m, bd), sc, segs, S, r0, R, cells, s);
    // slots 1 .. B-1 of each block: the head's candidates, then one path through them
    // the head over the vocabulary's first rows only (a BPE vocabulary's ids run roughly by frequency): its picks there
    // for a lone block, skip its unused anchor row 0 through the head and selector
    const bool skip0 = S == 1;
    const int Rh = skip0 ? R - 1 : R;
    const bool head_wg = on_wg(m.w.head.type);
    if (!head_wg && skip0) {
        const int32_t hb[2] = {0, Rh};
        cudaMemcpyAsync(b.bounds, hb, sizeof hb, cudaMemcpyHostToDevice, s);
    }
    const int64_t nv = draft_vocab(m);
    const void* hq = wnorm(m, skip0 ? b.x + (size_t) H : b.x, bd.norm, head_wg ? nullptr : b.xn, m.w.head.type, H, Rh, bd.eps, s);
    if (nv < g.n_vocab) {
        const Linear& hd = m.w.head;   // its first nv rows: F8 rows (and their scales) lead; planes keep the whole scale plane
        wg::Call c = wcall(hd);
        c.m[0] = wmat(hd, b.hl);
        c.m[0].rows = c.m[0].ld_y = nv;
        if (hd.type == kTypeNvfp4Planes) c.m[0].scales = (const uint8_t*) hd.w + kernels::nvfp4p::scale_offset(hd.rows, hd.cols);
        wg::gemm(c, hq, Rh, m.ws.w8, s);
    } else {
        prod(m, m.w.head, hq, b.hl, Rh, s);
    }
    {   // the selector's projection of every row (BF16 weights) on the window gemm; wnorm already packed b.xq when head_wg
        wg::Call c;
        c.fmt = wg::Format::Bf16;
        c.K = H;
        c.m[0] = {(const uint8_t*) bd.sel_h, bd.rank, nullptr, b.bsel, bd.rank};
        if (!head_wg) wg::pack(b.xn, H, H, Rh, b.xq, s);
        wg::gemm(c, b.xq, Rh, m.ws.w8, s);
    }
    for (int k = 0; k < S; ++k) {
        const size_t q0 = (size_t) r0[k];
        const size_t h0 = skip0 ? 0 : q0 + 1;
        const int B = widths[k];
        if (bd.sel_u_scale != nullptr && sts[k]->dtree != nullptr && sts[k]->dgreedy) {
            kernels::row_logprobs(b.hl + h0 * (size_t) nv, B - 1, nv, b.tok + q0 + 1, bd.top_k, b.blp, b.lp_scratch, s);
            kernels::candidate_tree(b.blp, kernels::kLogprobStride, bd.top_k, b.bsel + h0 * (size_t) bd.rank, bd.pred,
                                    bd.succ, bd.rank, sts[k]->win_tok, B - 1, std::clamp(m.o.spec, 2, kWindow), sts[k]->dtree, s, bd.sel_u_scale,
                                    bd.sel_c_scale, b.bpairs);
        } else {
            kernels::CandidateDraw draw;
            draw.temperature = sts[k]->dtemp;
            draw.seed = sts[k]->dseed;
            draw.pos0 = pos[k] + 1;
            draw.q_ids = sts[k]->dq_ids;
            draw.q_p = sts[k]->dq_p;
            spec::dflash2::draft_path(b.hl + h0 * (size_t) nv, (int) nv, B, b.tok + q0 + 1, bd.top_k, b.blp, b.lp_scratch,
                                      b.bsel + h0 * (size_t) bd.rank, bd.pred, bd.succ, bd.rank, sts[k]->win_tok, sts[k]->dids,
                                      sts[k]->dconf, draw, s, bd.sel_u_scale, bd.sel_c_scale);
        }
    }
    };
    if (can_capture) {
        cudaGraphExec_t& ge = sts[0]->bd_wg[use_tree0 ? 1 : 0];
        if (ge) {
            if (cudaGraphLaunch(ge, s) != cudaSuccess) return cuda_ok("block drafter graph", err) && false;
            if (m.ws_done) cudaEventRecord(m.ws_done, s);
            return cuda_ok("block drafter", err);
        }
        run_body(true);
        if (!cuda_ok("block drafter", err)) return false;
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            run_body(true);
            if (cudaStreamEndCapture(s, &graph) == cudaSuccess && cudaGraphInstantiate(&ge, graph, 0) == cudaSuccess) {
                cudaGraphDestroy(graph);
            } else {
                if (graph) cudaGraphDestroy(graph);
                ge = nullptr;
            }
        }
    } else {
        run_body(false);
    }
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("block drafter", err);
}

bool mtp_chunk(Model& m, SessionState& st, const float* hid, const int32_t* tok, const float* emb, int n, int64_t c0,
               std::string& err, const int32_t* pos3) {
    const Geometry& g = m.g;
    const Mtp& d = m.w.mtp;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    (void) tok;
    // the input [n][2H] goes to b.qkv-sized phase memory: b.g holds n_ff >= 2H floats per row
    float* cat = b.g;
    mtp_input(m, emb, hid, cat, n, s);
    const int32_t bounds[2] = {0, n};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    if (pos3 != nullptr) {
        cudaMemcpyAsync(b.pos, pos3, (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    } else {
        std::vector<int32_t> p3;
        text_positions(p3, n, c0, st.rope_delta);
        cudaMemcpyAsync(b.pos, p3.data(), p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    }
    chunk_act(m, cat, d.fc.type, 2 * H, n, s);
    gemm(m, d.fc, b.tmp, n, s);
    kernels::to_bf16(b.tmp, residual(b), (int64_t) n * H, s);   // the chunk path's residual is BF16
    chunk_attn(m, d.layer, st.mtp_kc, st.mtp_vc, n, c0, s, mtp_cells(st), true);
    return cuda_ok("drafter history", err);
}

namespace {
// the drafter window's row bounds, first cell and positions to the device (`pos3`, [n][3]: explicit M-RoPE positions)
void mtp_upload(Model& m, SessionState& st, int n, int64_t c0, const int32_t* pos3, cudaStream_t s) {
    WindowScratch& b = m.ws;
    std::vector<int32_t> p3;
    if (pos3 == nullptr) text_positions(p3, n, c0, st.rope_delta);
    const int32_t bounds[2] = {0, n}, first[2] = {(int32_t) c0, 0};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos0, first, sizeof first, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, pos3 ? pos3 : p3.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
}

// the drafter window's kernels, from device inputs only (the uploads above, `hid` and `tok`)
void mtp_body(Model& m, SessionState& st, const float* hid, const int32_t* tok, int n, int64_t c0, float* out, float* lp_row,
              cudaStream_t s) {
    const Geometry& g = m.g;
    const Mtp& d = m.wd.mtp;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    kernels::PdlScope pdl(true, true);   // as a decode window's (its first launch follows the uploads)
    kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, tok, n, H, b.tmp, s);
    mtp_input(m, b.tmp, hid, b.cat, n, s);
    prod(m, d.fc, wact(m, b.cat, d.fc.type, 2 * H, n, s), b.tmp, n, s);
    kernels::to_bf16(b.tmp, b.x, (int64_t) n * H, s);
    win_attn(m, d.layer, st.mtp_kc, st.mtp_vc, n, c0, s, mtp_cells(st));
    if (out) {
        win_ffn(m, d.layer, n, s);
        // the head's first rows (scaled), of which the last is read: the drafter's pick is a proposal, so it scores fewer rows
        const int64_t nv = mtp_vocab(m);
        const Linear& hd = m.mtp_head.w ? m.mtp_head : m.w.head;   // (its NVFP4 copy has the nv rows alone)
        const void* hq = wnorm(m, b.x, d.norm, b.xn, hd.type, H, n, g.eps, s);
        if (hd.type == kTypeNvfp4Planes && nv < hd.rows) {   // NVFP4 planes keep one scale plane behind all the rows
            wg::Call c = wcall(hd);
            c.m[0] = wmat(hd, b.hl);
            c.m[0].rows = c.m[0].ld_y = nv;
            c.m[0].scales = (const uint8_t*) hd.w + kernels::nvfp4p::scale_offset(hd.rows, hd.cols);
            wg::gemm(c, hq, n, m.ws.w8, s);
        } else {
            Linear head = hd;
            head.rows = nv;
            prod(m, head, hq, b.hl, n, s);
        }
        cudaMemcpyAsync(out, b.xn, (size_t) n * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
        kernels::row_logprobs(b.hl + (size_t) (n - 1) * nv, 1, (int) nv, tok + n - 1, 1, lp_row, b.lp_scratch, s);
    }
}
}  // namespace

bool mtp_window(Model& m, SessionState& st, const float* hid, const int32_t* tok, int n, int64_t c0, float* out,
                float* lp_row, std::string& err, const int32_t* pos3, cudaStream_t stream) {
    if (n <= 0 || n > kWindow) {
        err = "drafter: invalid row count";
        return false;
    }
    const cudaStream_t s = stream ? stream : st.stream;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    mtp_upload(m, st, n, c0, pos3, s);
    mtp_body(m, st, hid, tok, n, c0, out, lp_row, s);
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("drafter", err);
}

namespace {
int stage_mtp_attn(Model& m, const BatchSeg* segs, int S, int ntl, cudaStream_t s) {
    kernels::AttnBatchMeta ameta{};
    ameta.n = S;
    const int G = m.g.n_head / m.g.n_kv, R = 16 * ntl;
    std::vector<kernels::AttnSegKv> kv((size_t) S);
    int row = 0;
    for (int k = 0; k < S; ++k) {
        SessionState& st = *segs[k].st;
        const int T = segs[k].T;
        ameta.row0[k + 1] = row + T;
        ameta.tile0[k + 1] = ameta.tile0[k] + (T * G + R - 1) / R;
        ameta.pos0[k] = (int32_t) segs[k].pos;
        kv[(size_t) k] = {st.mtp_kc, st.mtp_vc, mtp_cells(st), {}};
        row += T;
    }
    cudaMemcpyAsync(const_cast<kernels::AttnBatchMeta*>(batch_ameta(m)), &ameta, sizeof ameta, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(m.ws.attn_kv, kv.data(), kv.size() * sizeof(kernels::AttnSegKv), cudaMemcpyHostToDevice, s);
    return ameta.tile0[S];
}
}  // namespace

bool mtp_batch(Model& m, const MtpRow* rows, int S, cudaStream_t s, std::string& err) {
    const Geometry& g = m.g;
    const Mtp& d = m.wd.mtp;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    if (S < 1 || S > kernels::kWindowSegsMax) {
        err = "a batched drafter step of " + std::to_string(S) + " rows";
        return false;
    }
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    // each row's hidden input (b.y holds S rows of n_embd) and token, its rope position and its cell
    std::vector<int32_t> p3((size_t) S * 3);
    std::vector<BatchSeg> segs((size_t) S);
    for (int i = 0; i < S; ++i) {
        const MtpRow& r = rows[i];
        cudaMemcpyAsync(b.y + (size_t) i * H, r.hid, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(b.tok + i, r.tok, sizeof(int32_t), cudaMemcpyDeviceToDevice, s);
        for (int a = 0; a < 3; ++a) p3[(size_t) i * 3 + a] = r.pos3 ? r.pos3[a] : (int32_t) (r.c0 + r.st->rope_delta);
        segs[(size_t) i] = {r.st, 1, r.c0};
    }
    const int32_t bounds[2] = {0, S};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, p3.data(), p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    const int ntl = batch_attn_ntl(m, segs.data(), S, true);
    const int total_tiles = stage_mtp_attn(m, segs.data(), S, ntl, s);
    {   // the rows through the drafter as mtp_body takes one, each row's attention over its own session's cache
        kernels::PdlScope pdl(true, true);
        kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, b.tok, S, H, b.tmp, s);
        mtp_input(m, b.tmp, b.y, b.cat, S, s);
        prod(m, d.fc, wact(m, b.cat, d.fc.type, 2 * H, S, s), b.tmp, S, s);
        kernels::to_bf16(b.tmp, b.x, (int64_t) S * H, s);
        batch_attn(m, d.layer, -1, S, total_tiles, ntl, s);
        win_ffn(m, d.layer, S, s);
        const int64_t nv = mtp_vocab(m);
        const Linear& hd = m.mtp_head.w ? m.mtp_head : m.w.head;
        const void* hq = wnorm(m, b.x, d.norm, b.xn, hd.type, H, S, g.eps, s);
        if (hd.type == kTypeNvfp4Planes && nv < hd.rows) {
            wg::Call c = wcall(hd);
            c.m[0] = wmat(hd, b.hl);
            c.m[0].rows = c.m[0].ld_y = nv;
            c.m[0].scales = (const uint8_t*) hd.w + kernels::nvfp4p::scale_offset(hd.rows, hd.cols);
            wg::gemm(c, hq, S, m.ws.w8, s);
        } else {
            Linear head = hd;
            head.rows = nv;
            prod(m, head, hq, b.hl, S, s);
        }
        kernels::row_logprobs(b.hl, S, (int) nv, b.tok, 1, b.lp, b.lp_scratch, s);
    }
    for (int i = 0; i < S; ++i) {   // each row's output and pick into its session's chain
        cudaMemcpyAsync(rows[i].out, b.xn + (size_t) i * H, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(rows[i].lp, b.lp + (size_t) i * kernels::kLogprobStride, kernels::kLogprobStride * sizeof(float),
                        cudaMemcpyDeviceToDevice, s);
    }
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("batched drafter", err);
}

bool mtp_history_batch(Model& m, const MtpHist* hs, int S, cudaStream_t s, std::string& err) {
    const Geometry& g = m.g;
    const Mtp& d = m.wd.mtp;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    std::vector<int32_t> p3;
    std::vector<BatchSeg> segs;
    int rows = 0;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    for (int i = 0; i < S; ++i) {
        const MtpHist& h = hs[i];
        SessionState& st = *h.st;
        const int T = h.n - 1 + (h.tail ? 1 : 0);
        if (T <= 0) continue;
        if (rows + T > m.rows || (int) segs.size() >= kernels::kWindowSegsMax) {
            err = "a batched drafter history exceeds batch limits";
            return false;
        }
        const int64_t c0 = h.tail ? h.pos - 1 : h.pos;
        int r = rows;
        if (h.tail) {   // the waiting row with the window's first token
            cudaMemcpyAsync(b.y + (size_t) r * H, st.tail, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
            ++r;
        }
        if (h.n > 1)   // each kept row with the token after it
            cudaMemcpyAsync(b.y + (size_t) r * H, st.hid, (size_t) (h.n - 1) * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(b.tok + rows, st.win_tok + (h.tail ? 0 : 1), (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToDevice, s);
        for (int t = 0; t < T; ++t)
            for (int a = 0; a < 3; ++a) p3.push_back(h.tail && t == 0 ? st.tail_pos3[a] : (int32_t) (c0 + t + st.rope_delta));
        segs.push_back({&st, T, c0});
        rows += T;
    }
    if (rows == 0) return true;
    const int32_t bounds[2] = {0, rows};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, p3.data(), p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    const int ntl = batch_attn_ntl(m, segs.data(), (int) segs.size(), true);
    const int total_tiles = stage_mtp_attn(m, segs.data(), (int) segs.size(), ntl, s);
    {   // as mtp_body without an output: the drafter's cells of every row, each segment in its own session's cache
        kernels::PdlScope pdl(true, true);
        kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, b.tok, rows, H, b.tmp, s);
        mtp_input(m, b.tmp, b.y, b.cat, rows, s);
        prod(m, d.fc, wact(m, b.cat, d.fc.type, 2 * H, rows, s), b.tmp, rows, s);
        kernels::to_bf16(b.tmp, b.x, (int64_t) rows * H, s);
        batch_attn(m, d.layer, -1, rows, total_tiles, ntl, s);
    }
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("batched drafter history", err);
}

bool mtp_step(Model& m, SessionState& st, int k, const float* hid, const int32_t* tok, int64_t c0, float* out, float* lp_row,
              std::string& err, const int32_t* pos3, cudaStream_t stream) {
    const cudaStream_t s = stream ? stream : st.stream;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    mtp_upload(m, st, 1, c0, pos3, s);
    cudaGraphExec_t& ge = st.mtp_wg[k];
    if (ge) {
        if (cudaGraphLaunch(ge, s) != cudaSuccess) return cuda_ok("drafter graph", err) && false;
        if (m.ws_done) cudaEventRecord(m.ws_done, s);
        return cuda_ok("drafter", err);
    }
    // the first run goes as launched (kernels load lazily), then the step is captured for the next ones
    mtp_body(m, st, hid, tok, 1, c0, out, lp_row, s);
    if (!cuda_ok("drafter", err)) return false;
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) != cudaSuccess) return cuda_ok("drafter capture", err);
    mtp_body(m, st, hid, tok, 1, c0, out, lp_row, s);
    if (cudaStreamEndCapture(s, &graph) != cudaSuccess || cudaGraphInstantiate(&ge, graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        ge = nullptr;
        return cuda_ok("drafter capture", err);
    }
    cudaGraphDestroy(graph);
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("drafter", err);
}

}  // namespace xolotl::dense
