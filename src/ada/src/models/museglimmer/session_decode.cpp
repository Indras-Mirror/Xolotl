// src/models/museglimmer/session_decode.cpp - a Muse Glimmer session's decode windows (its own and a batch's) and the sampling
// calls on a window's rows.
#include "models/museglimmer/session_internal.hpp"

namespace xolotl::models::museglimmer {

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "museglimmer: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "museglimmer: the window runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    if (model::Result t; tree_window(r, t)) return t;
    std::string err;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        const int n = std::min(kRows, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (!forward(r.tokens + t0, n, r.pos + t0, head, err)) return {model::Status::Error, "museglimmer: " + err};
        draft_commit(x_->draft.dacc, n, r.pos + t0, stream_);
        for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
        head_rows_ = head;
        if (!want) continue;
        const int32_t* p = draw(r, t0, head, err, stream_);
        if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the pick failed"};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "museglimmer: copying the logits failed"};
    }
    if (!alone() && core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the window failed"};
    return {};
}

// The last prompt token's row on the plain weights, with the residual each probe reads: the mean of w . x + bias. Its cells
// are the ones the first window writes again, the same values; the session's position and the drafter's rings stay.
model::Result Session::prompt_switch_score(int32_t token, int64_t pos, float& score) {
    const auto& probes = m_.switch_probes();
    if (probes.empty() || abl_on_) return {model::Status::Error, "museglimmer: no switch to score"};
    if (stale_ && pos > 0) return stale();
    if (pos + 1 > m_.context()) return {model::Status::Refused, "museglimmer: the prompt runs past the context"};
    if (model::Result b = kv_back(pos + 1); !b.ok()) return b;
    const size_t E = (size_t) g_.n_embd, bytes = probes.size() * E * 4;
    if (!probe_d_) {
        bool ok = true;
        probe_d_ = (float*) alloc(bytes, ok);
        if (!ok) {
            cudaGetLastError();
            probe_d_ = nullptr;
            return {model::Status::Error, "museglimmer: out of device memory for the switch's probes"};
        }
    }
    const int64_t keys = stage(&token, 1, pos, nullptr);
    probe_ = probe_d_;
    body(1, 0, keys, logits_);   // direct: a captured window has no copies in it
    probe_ = nullptr;
    std::vector<float> x(probes.size() * E);
    std::string err;
    if (!check(err) || cudaStreamSynchronize(stream_) != cudaSuccess ||
        core::device_copy(x.data(), probe_d_, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "museglimmer: the switch's score failed" + (err.empty() ? err : ": " + err)};
    double sum = 0;
    for (size_t i = 0; i < probes.size(); ++i) {
        sum += probes[i].bias;
        for (size_t e = 0; e < E; ++e) sum += (double) probes[i].w[e] * x[i * E + e];
    }
    score = (float) (sum / (double) probes.size());
    if (!std::isfinite(score)) return {model::Status::Error, "museglimmer: the switch's score is not a number"};
    return {};
}

// A solo window over the drafter's tree: the request's drafts are the tree's first nodes (draft_end; best-first, so a
// prefix is a tree), row t node t at position pos + depth(t), its k and v in the cell of pos + t, its keys the cells of its
// ancestors (attention.hpp's key table), so each row gets the bits of a path window of its own path. Row t draws at its
// depth, as that window's row would; the kept path runs from the root through the nodes whose token is their parent's
// pick. Its cells, tap sums and logits then move to rows 0 .. L - 1: the session is where a path window of the kept drafts
// leaves it, and the output is the plain decode's. Rows after the tree's (a lookup's tokens the engine appended) are left
// out: the kept path is shorter, never wrong. A split's windows run on several cards, which hold no tree: they verify
// the path.
bool Session::tree_window(const model::DecodeRequest& r, model::Result& res) {
    if (!ds_ || !ds_->tree_ready) return false;
    ds_->tree_ready = false;
    const bk::DraftTree& tr = *ds_->tree_h;
    if (view_ || m_.cut().split() || !r.tree_accepted || !r.row_tokens || r.history_len > 0 || r.n_tokens < 2 || tr.n_nodes > kTreeNodes ||
        r.tokens[0] != tr.tokens[0])
        return false;
    const int most = std::min({r.n_tokens, tr.n_nodes, ds_->tree_offered + 1});
    int N = 1;
    while (N < most && r.tokens[N] == tr.tokens[N]) ++N;
    bool chain = true;   // a chain of nodes is a plain window (with whatever follows it)
    for (int t = 1; t < N && chain; ++t) chain = tr.parent[t] == t - 1;
    if (N < 2 || chain) return false;
    const int32_t* tok = tr.tokens;
    const int32_t* par = tr.parent;
    const int32_t* dep = tr.depth;
    const int E = g_.n_embd;
    const int64_t V = g_.n_vocab;
    int32_t pos[kTreeNodes];
    int32_t* tab = tree_h_;
    int32_t* depth = tree_h_ + (size_t) kRows * kTreeSlots;
    for (int t = 0; t < N; ++t) {
        depth[t] = dep[t];
        pos[t] = (int32_t) (r.pos + dep[t]);
        int32_t* row = tab + (size_t) t * kTreeSlots;
        row[0] = (int32_t) r.pos;
        for (int u = t; u >= 0; u = par[u]) row[1 + dep[u]] = (int32_t) (r.pos + u);
    }
    std::string err;
    if (!forward(tok, N, r.pos, N, err, pos, true)) {
        res = {model::Status::Error, "museglimmer: " + err};
        return true;
    }
    head_rows_ = N;
    const int32_t* p = draw(r, 0, N, err, stream_, x_->tree + (size_t) kRows * kTreeSlots);
    if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) {
        res = {model::Status::Error, "museglimmer: the pick failed"};
        return true;
    }
    // the kept path: path[k] the node at depth k, out[k] the pick after it
    TreeCompact tc;
    int32_t out[kTreeNodes];
    int L = 0;
    for (int cur = 0;;) {
        tc.path[L] = cur;
        out[L++] = p[cur];
        int next = -1;
        for (int c = cur + 1; c < N && next < 0; ++c)
            if (par[c] == cur && tok[c] == p[cur]) next = c;
        if (next < 0) break;
        cur = next;
    }
    tc.len = L;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int k = 0; k < L; ++k) hist_.push_back(tok[tc.path[k]]);
    if (tc.path[L - 1] != L - 1) {   // the path's cells, tap sums and logits to rows 0 .. L - 1, in order
        tc.n = g_.n_layers;
        for (int l = 0; l < g_.n_layers; ++l) {
            tc.c[l] = caches_[(size_t) l];
            tc.cell_bytes[l] = (int32_t) kv_cell_bytes(m_.layer_kv_type(l), g_.n_kv, g_.hd);
        }
        tc.w0 = r.pos;
        tree_compact(tc, stream_);
        float* dacc = x_->draft.dacc;
        for (int k = 1; k < L; ++k)
            if (tc.path[k] != k) {
                cudaMemcpyAsync(dacc + (size_t) k * E, dacc + (size_t) tc.path[k] * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                cudaMemcpyAsync(logits_ + (size_t) k * V, logits_ + (size_t) tc.path[k] * V, (size_t) V * 4, cudaMemcpyDeviceToDevice,
                                stream_);
            }
    }
    draft_commit(x_->draft.dacc, L, r.pos, stream_);
    std::copy(out, out + L, r.row_tokens);
    *r.tree_accepted = L - 1;
    if (r.next_token) *r.next_token = out[L - 1];
    if (r.logits && core::device_copy(r.logits, logits_ + (size_t) (L - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        res = {model::Status::Error, "museglimmer: copying the logits failed"};
        return true;
    }
    if (!alone() && core::window_sync::host_sync(stream_) != cudaSuccess) res = {model::Status::Error, "museglimmer: the window failed"};
    else res = {};
    return true;
}

bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (stale_) {
        err = stale().message;
        return false;
    }
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) {
        err = b.message;
        return false;
    }
    return true;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string&) {
    key.push_back((uint64_t) stage(v.w.tokens.data(), v.w.rows, 0, v.w.positions.data()));
    if (ds_ && !no_context(v)) {   // the drafter context's positions (batch_commit, in the graph)
        int32_t* h = ds_->cpos_h;
        for (int r = 0; r < v.w.rows; ++r) h[r * 3] = h[r * 3 + 1] = h[r * 3 + 2] = v.w.positions[(size_t) r];
        cudaMemcpyAsync(sh_->draft.cpos, h, (size_t) v.w.rows * 3 * 4, cudaMemcpyHostToDevice, stream_);
    }
    return true;
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    view_ = &v;
    bool ok = true;
    if (m_.cut().split()) ok = split_window(v.w.rows, v.w.rows, full_keys_of(v.w.max_pos), sh_->blog, 0, err);
    else body(v.w.rows, v.w.rows, full_keys_of(v.w.max_pos), sh_->blog);
    if (ok && ds_ && !no_context(v)) batch_commit(v);   // every segment's rows into its session's rings (batch_draft.cpp)
    view_ = nullptr;
    return ok;
}

void Session::batch_take(const model::BatchView& v, int i) {
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const int h = v.head[i];
    const int64_t V = g_.n_vocab;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    if (ds_ && !no_context(v)) note_commit(*ds_, r.pos, r.n_tokens);   // batch_commit wrote them
    head_rows_ = h;
    if (h == 0) return;
    cudaMemcpyAsync(logits_, sh_->blog + (size_t) (sg.row0 + sg.rows - h) * V, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
    if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "museglimmer: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "museglimmer: the row is not in the last window"};
    int32_t t = 0;
    if (!draws_.redraw(head_rows(), row, sampling_, allow_mask, bias, false, pick_ + 24, &t, e))
        return {model::Status::Error, "museglimmer: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_) return {model::Status::Error, "museglimmer: the session keeps the last window's logits only"};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    if (draws_.logprobs(head_rows(), row0, n, picks, top, lp_, d_out, pick_ + 16, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "museglimmer: the log probabilities failed"};
    return {};
}

// the KV format and the weights' placement (a community row reads both): every weight on the card
std::string Session::info_words() const {
    return std::string("kv=") + (g_.hierarchical ? "zha" : kv_name(m_.kv_type())) + " gpu_weight_bytes=" + std::to_string(m_.weight_bytes()) + " host_weight_bytes=0 host_embedding_bytes=0 " +
           program::spill_words({});
}

// The weights as the server's map: each layer's projection bytes, all on the one card.
bool Session::weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    const std::vector<uint64_t>& bytes = m_.layer_bytes();
    if (bytes.empty()) return false;
    total = 0;
    for (const uint64_t b : bytes) total += (int64_t) b;
    core::weight_map_build(bytes, std::vector<uint8_t>(bytes.size(), (uint8_t) core::ExpertHome::Vram), homes, routed);
    return true;
}

// SLEEP / WAKE: every weight stays on the card, so the session has nothing to lend: ok, no slots, SLEEP goes on to the
// driver.
model::Result Session::set_low_memory(bool, int64_t&) {
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the session stream failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "museglimmer: no logits for that row"};
    if (core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "museglimmer: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    hist_.assign(tokens, tokens + n);
    return {};
}

}  // namespace xolotl::models::museglimmer
