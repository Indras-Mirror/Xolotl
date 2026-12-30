// src/dense/session_decode.cpp - a dense session's decode windows (its own and a batch's), their settle, and the sampling
// calls on a window's rows.
#include "session_internal.hpp"

namespace xolotl::dense {

Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1 || r.n_tokens > kWindow) return fail(m_.o.arch + ": a decode window of " + std::to_string(r.n_tokens) + " rows");
    if (r.pos + r.n_tokens > context()) return fail(m_.o.arch + ": the window passes the context");
    if (r.hidden && !st_.hid) return fail(m_.o.arch + ": this start keeps no hidden rows");
    if (Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    if (Result s = settle(r.pos); !s.ok()) return s;
    const int T = r.n_tokens;
    const bool use_tree = has_tree_ && r.tree_accepted != nullptr && T >= 2 && T <= h_dtree_.n_nodes && r.tokens[0] == h_dtree_.tokens[0];
    bool branch_tree = false;
    if (use_tree)
        for (int t = 1; t < T; ++t) branch_tree = branch_tree || h_dtree_.parent[t] != t - 1;
    if (use_tree && !core::diagnostics().draft_log.empty()) {
        ++shape_windows_;
        shape_nodes_ += T;
        for (int t = 1; t < T; ++t) shape_branches_ += h_dtree_.parent[t] != t - 1;
    }
    has_tree_ = false;
    int32_t pos3[kWindow * 3];
    for (int t = 0; t < T; ++t) {
        const int32_t p = (int32_t) (r.pos + (use_tree ? h_dtree_.depth[t] : t) + st_.rope_delta);
        pos3[t * 3] = pos3[t * 3 + 1] = pos3[t * 3 + 2] = p;
    }
    std::string err;
    model::DecodeRequest r_draw = r;
    std::vector<int32_t> tree_history;
    if (use_tree) {
        r_draw.drawn_drafts = false;
        if (r.history && r.history_len > 0) {
            const int h = r.history_len;
            tree_history.resize((size_t) T * h);
            std::copy_n(r.history, h, tree_history.data());
            for (int t = 1; t < T; ++t) {
                const int32_t* parent = tree_history.data() + (size_t) h_dtree_.parent[t] * h;
                int32_t* row = tree_history.data() + (size_t) t * h;
                std::copy_n(parent + 1, h - 1, row);
                row[h - 1] = h_dtree_.tokens[t];
            }
            r_draw.history = tree_history.data();
        }
    }
    if (!prepare_draw(r_draw, err)) return fail(err);
    if (use_tree) sampling_.row_offsets = st_.dtree->depth;
    if (drafter_) cudaMemcpyAsync(st_.win_tok, r.tokens, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, st_.stream);
    const bool check_tree = !use_tree && st_.dtree && T > 1 && core::exp_flag("dense-tree-check") > 0;
    kernels::DraftTree chain{};
    if (check_tree) {
        chain.n_nodes = T;
        for (int t = 0; t < T; ++t) {
            chain.tokens[t] = r.tokens[t];
            chain.parent[t] = t - 1;
            chain.depth[t] = t;
            chain.mask[t] = t == 31 ? ~0u : (1u << (t + 1)) - 1;
        }
        if (cudaMemcpyAsync(st_.dtree, &chain, sizeof(chain), cudaMemcpyHostToDevice, st_.stream) != cudaSuccess)
            return fail(m_.o.arch + ": copying the diagnostic tree failed");
    }
    // A tree whose every node extends its predecessor is the ordinary causal window.
    if (!forward_window(m_, st_, r.tokens, T, r.pos, pos3, err, branch_tree || check_tree ? st_.dtree : nullptr)) return fail(err);
    draw(T);
    const bool spec_tree = use_tree && !sampling_.greedy && sampling_.temperature > 0.0f &&
                           sampling_.draw_drafts && st_.dtree_out != nullptr;
    kernels::TreeVerifyOut h_tv{};
    if (spec_tree) {
        kernels::tree_verify_sample(st_.logits, (int) g_.n_vocab, T, st_.dtree, st_.picks,
                                    sampling_.temperature, sampling_.seed, sampling_.counter, st_.dtree_out, st_.stream);
        cudaMemcpyAsync(&h_tv, st_.dtree_out, sizeof(h_tv), cudaMemcpyDeviceToHost, st_.stream);
    }
    if (r.logits && !use_tree) cudaMemcpyAsync(r.logits, st_.logits + (size_t) (T - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                                  cudaMemcpyDeviceToHost, st_.stream);
    if (r.hidden) cudaMemcpyAsync(r.hidden, st_.hid, (size_t) T * g_.n_embd * sizeof(float), cudaMemcpyDeviceToHost, st_.stream);
    cudaMemcpyAsync(h_picks_, st_.picks, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, st_.stream);
    if (core::window_sync::host_sync(st_.stream) != cudaSuccess) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
    if (use_tree) {
        int path[kWindow];
        int32_t out_tok[kWindow];
        int L = 0;
        if (spec_tree) {
            L = std::clamp((int) h_tv.len, 1, T);
            for (int k = 0; k < L; ++k) {
                path[k] = h_tv.path[k];
                out_tok[k] = h_tv.tokens[k];
            }
        } else {
            int cur = 0;
            while (L < T) {
                path[L] = cur;
                const int32_t tok = h_picks_[cur];
                out_tok[L] = tok;
                ++L;
                int child = -1;
                for (int c = cur + 1; c < T; ++c) {
                    if (h_dtree_.parent[c] == cur && h_dtree_.tokens[c] == tok) {
                        child = c;
                        break;
                    }
                }
                if (child < 0) break;
                cur = child;
            }
        }
        // Compact accepted tree path slots (path[k] -> k) for k = 1..L-1 so settle() commits cleanly.
        bool need_compact = false;
        for (int k = 1; k < L; ++k) need_compact = need_compact || (path[k] != k);
        if (need_compact) {
            const cudaStream_t s = st_.stream;
            const int H = g_.n_embd, C = g_.conv_channels(), HV = g_.gdn_v_heads;
            WindowScratch& b = m_.ws;
            kernels::TreePath tp{};
            tp.len = L;
            for (int k = 0; k < L; ++k) tp.idx[k] = path[k];
            kernels::compact_tree_rec(st_.dacc, H, b.rec_h, b.rec_qkv, b.rec_gate, b.rec_beta, m_.n_gdn, m_.rows, C, HV, tp, s);
            const uint64_t kv_row = (uint64_t) g_.n_kv * g_.head_dim;
            kernels::KvCompactPlan plan{};
            auto add_plane = [&](void* ptr, size_t st_b, size_t nb) {
                if (plan.n_planes < kernels::KvCompactPlan::kMaxPlanes) {
                    const int idx = plan.n_planes++;
                    plan.ptr[idx] = (uint8_t*) ptr;
                    plan.stride[idx] = st_b;
                    plan.bytes[idx] = (uint32_t) nb;
                }
            };
            for (int ai = 0; ai < m_.n_attn; ++ai) {
                if (m_.o.kv_quantized()) {
                    const kernels::KvInt8& q8 = st_.kq[(size_t) ai];
                    const size_t cs = q8.cs;
                    if (q8.k8v5) {
                        const size_t kb = kernels::kv8_key_bytes(kv_row), vb = kernels::kv8_value_bytes(kv_row);
                        add_plane(q8.k, cs ? cs : kb, kb);
                        add_plane(q8.v, cs ? cs : vb, vb);
                    } else {
                        const size_t cb = kernels::kv_code_bytes(kv_row, q8.fp4);
                        const size_t sb = kernels::kv_scale_bytes(kv_row, q8.fp4);
                        add_plane(q8.k, cs ? cs : cb, cb);
                        add_plane(q8.v, cs ? cs : cb, cb);
                        add_plane(q8.ks, cs ? cs : sb, sb);
                        add_plane(q8.vs, cs ? cs : sb, sb);
                    }
                } else {
                    const size_t rb = (size_t) kv_row * 2;
                    const size_t st_b = st_.pooled.stride() ? st_.pooled.stride() : rb;
                    add_plane(st_.kc[(size_t) ai], st_b, rb);
                    add_plane(st_.vc[(size_t) ai], st_b, rb);
                }
            }
            kernels::compact_tree_kv(plan, r.pos, tp, s);
        }
        pend_pos_ = r.pos;
        pend_T_ = L;
        for (int k = 0; k < L; ++k) output_row_[k] = path[k];
        if (r.logits && (cudaMemcpyAsync(r.logits, st_.logits + (size_t) path[L - 1] * g_.n_vocab,
                                          (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, st_.stream) != cudaSuccess ||
                         cudaStreamSynchronize(st_.stream) != cudaSuccess))
            return fail(m_.o.arch + ": the accepted tree logits copy failed");
        *r.tree_accepted = L - 1;
        if (r.row_tokens) std::copy(out_tok, out_tok + L, r.row_tokens);
        if (r.next_token) *r.next_token = out_tok[L - 1];
        return {};
    }
    pend_pos_ = r.pos;
    pend_T_ = T;
    if (r.row_tokens) std::copy(h_picks_, h_picks_ + T, r.row_tokens);
    if (r.next_token) *r.next_token = h_picks_[T - 1];
    return {};
}

// the dense stack's products are compute-bound past a few rows: from kOneRowSlots slots a round takes one row a slot
// (no drafts, and a one-row window writes its state in place, so no state commit either)
int Session::round_rows(int slots) const {
    if (g_.moe_experts == 0) return slots >= kOneRowSlots ? slots : kRoundRows;
    return std::min(m_.rows, std::max(kRoundRows, 2 * slots));   // past 32 slots two rows a slot (a draft each)
}

bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (r.n_tokens < 1 || r.n_tokens > kWindow) {
        err = "a decode window of " + std::to_string(r.n_tokens) + " rows";
        return false;
    }
    if (Result b = kv_back(r.pos + r.n_tokens); !b.ok()) {
        err = b.message;
        return false;
    }
    if (Result s = settle(r.pos, true); !s.ok()) {
        err = s.message;
        return false;
    }
    if (!join_commit()) {
        err = m_.o.arch + ": a layer split runs on at most 8 cards";
        return false;
    }
    for (const SessionState* p = st_.peer.get(); p != nullptr; p = p->peer.get())
        if (core::window_sync::host_sync(p->stream) != cudaSuccess) {
        err = cudaGetErrorString(cudaGetLastError());
        return false;
    }
    batch_use_tree_ = has_tree_ && r.tree_accepted != nullptr && r.n_tokens >= 2 &&
                      r.n_tokens <= h_dtree_.n_nodes && r.tokens[0] == h_dtree_.tokens[0];
    has_tree_ = false;
    model::DecodeRequest r_draw = r;
    if (batch_use_tree_) r_draw.drawn_drafts = false;
    if (!prepare_draw(r_draw, err)) return false;
    if (batch_use_tree_) sampling_.row_offsets = st_.dtree->depth;
    return true;
}

BatchSeg Session::seg_of(const model::BatchView& v, int i) {
    Session& se = *static_cast<Session*>(v.ss[i]);
    return {&se.st_, v.w.segs[(size_t) i].rows, v.w.segs[(size_t) i].pos0,
            se.batch_use_tree_ ? se.st_.dtree : nullptr};
}

// every row's token and rope position (its session's offset), the drafter's window tokens
void Session::batch_pack(const model::BatchView& v, std::vector<BatchSeg>& segs, std::vector<int32_t>& pos3) const {
    segs.resize((size_t) v.n);
    pos3.clear();
    for (int i = 0; i < v.n; ++i) {
        const Session& se = *static_cast<const Session*>(v.ss[i]);
        segs[(size_t) i] = seg_of(v, i);
        const SessionState& st = *segs[(size_t) i].st;
        for (int t = 0; t < segs[(size_t) i].T; ++t) {
            const int32_t p = (int32_t) (segs[(size_t) i].pos + (se.batch_use_tree_ ? se.h_dtree_.depth[t] : t) + st.rope_delta);
            pos3.insert(pos3.end(), {p, p, p});
        }
    }
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    if (v.n < 1 || v.n > kernels::kWindowSegsMax) {
        err = "dense batch window of " + std::to_string(v.n) + " segments exceeds kWindowSegsMax (" +
              std::to_string(kernels::kWindowSegsMax) + ")";
        return false;
    }
    for (int i = 0; i < v.n; ++i) {
        Session& se = *static_cast<Session*>(v.ss[i]);
        if (se.drafter_)
            cudaMemcpyAsync(se.st_.win_tok, v.reqs[i].tokens, (size_t) v.reqs[i].n_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, v.stream);
    }
    if (m_.split) return true;   // forward_batch stages both cards
    std::vector<BatchSeg> segs;
    std::vector<int32_t> pos3;
    batch_pack(v, segs, pos3);
    stage_batch(m_, segs.data(), v.n, v.w.tokens.data(), pos3.data());
    key = batch_graph_key(m_, segs.data(), v.n);
    return true;
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    std::vector<BatchSeg> segs;
    std::vector<int32_t> pos3;
    batch_pack(v, segs, pos3);
    if (m_.split) return forward_batch(m_, segs.data(), v.n, v.w.tokens.data(), pos3.data(), err);
    batch_body(m_, segs.data(), v.n);
    return true;
}

void Session::batch_take(const model::BatchView& v, int i) {
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const WindowScratch& b = m_.ws;
    const size_t row = (size_t) sg.row0, T = (size_t) sg.rows, H = (size_t) g_.n_embd;
    if (m_.o.drafter == Drafter::Block)
        cudaMemcpyAsync(st_.dacc, b.dacc + row * H, T * H * sizeof(float), cudaMemcpyDeviceToDevice, v.stream);
    if (st_.hid)
        cudaMemcpyAsync(st_.hid, b.xn + row * H, T * H * sizeof(float), cudaMemcpyDeviceToDevice, v.stream);
    cudaMemcpyAsync(st_.logits, b.hl + row * g_.n_vocab, T * g_.n_vocab * sizeof(float), cudaMemcpyDeviceToDevice, v.stream);
    pend_pos_ = r.pos;
    pend_T_ = r.n_tokens;
    if (r.logits) cudaMemcpyAsync(r.logits, st_.logits + (size_t) (r.n_tokens - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost, v.stream);
    if (r.hidden && st_.hid) cudaMemcpyAsync(r.hidden, st_.hid, T * H * sizeof(float), cudaMemcpyDeviceToHost, v.stream);
}

const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    const model::DecodeRequest& r = v.reqs[i];
    const int T = r.n_tokens;
    draw(T, v.stream);
    cudaMemcpyAsync(h_picks_, st_.picks, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, v.stream);
    if (batch_use_tree_) {
        batch_use_tree_ = false;
        if (cudaStreamSynchronize(v.stream) != cudaSuccess) {
            err = m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError());
            return nullptr;
        }
        int path[kWindow];
        int32_t out_tok[kWindow];
        int cur = 0, L = 0;
        while (L < T) {
            path[L] = cur;
            const int32_t tok = h_picks_[cur];
            out_tok[L] = tok;
            ++L;
            int child = -1;
            for (int c = cur + 1; c < T; ++c) {
                if (h_dtree_.parent[c] == cur && h_dtree_.tokens[c] == tok) {
                    child = c;
                    break;
                }
            }
            if (child < 0) break;
            cur = child;
        }
        bool need_compact = false;
        for (int k = 1; k < L; ++k) need_compact = need_compact || (path[k] != k);
        if (need_compact) {
            const int H = g_.n_embd, C = g_.conv_channels(), HV = g_.gdn_v_heads;
            WindowScratch& b = m_.ws;
            kernels::TreePath tp{};
            tp.len = L;
            for (int k = 0; k < L; ++k) tp.idx[k] = path[k];
            const size_t r0c = (size_t) st_.rec_row * C, r0v = (size_t) st_.rec_row * HV;
            kernels::compact_tree_rec(st_.dacc, H, b.rec_h + r0c, b.rec_qkv + r0c, b.rec_gate + r0v,
                                      b.rec_beta + r0v, m_.n_gdn, m_.rows, C, HV, tp, v.stream);
            const uint64_t kv_row = (uint64_t) g_.n_kv * g_.head_dim;
            kernels::KvCompactPlan plan{};
            auto add_plane = [&](void* ptr, size_t st_b, size_t nb) {
                if (plan.n_planes < kernels::KvCompactPlan::kMaxPlanes) {
                    const int idx = plan.n_planes++;
                    plan.ptr[idx] = (uint8_t*) ptr;
                    plan.stride[idx] = st_b;
                    plan.bytes[idx] = (uint32_t) nb;
                }
            };
            for (int ai = 0; ai < m_.n_attn; ++ai) {
                if (m_.o.kv_quantized()) {
                    const kernels::KvInt8& q8 = st_.kq[(size_t) ai];
                    const size_t cs = q8.cs;
                    if (q8.k8v5) {
                        const size_t kb = kernels::kv8_key_bytes(kv_row), vb = kernels::kv8_value_bytes(kv_row);
                        add_plane(q8.k, cs ? cs : kb, kb);
                        add_plane(q8.v, cs ? cs : vb, vb);
                    } else {
                        const size_t cb = kernels::kv_code_bytes(kv_row, q8.fp4);
                        const size_t sb = kernels::kv_scale_bytes(kv_row, q8.fp4);
                        add_plane(q8.k, cs ? cs : cb, cb);
                        add_plane(q8.v, cs ? cs : cb, cb);
                        add_plane(q8.ks, cs ? cs : sb, sb);
                        add_plane(q8.vs, cs ? cs : sb, sb);
                    }
                } else {
                    const size_t rb = (size_t) kv_row * 2;
                    const size_t st_b = st_.pooled.stride() ? st_.pooled.stride() : rb;
                    add_plane(st_.kc[(size_t) ai], st_b, rb);
                    add_plane(st_.vc[(size_t) ai], st_b, rb);
                }
            }
            kernels::compact_tree_kv(plan, r.pos, tp, v.stream);
        }
        pend_T_ = L;
        for (int k = 0; k < L; ++k) output_row_[k] = path[k];
        if (r.tree_accepted) *r.tree_accepted = L - 1;
        std::copy(out_tok, out_tok + L, h_picks_);
        return h_picks_;
    }
    return h_picks_ + (T - v.head[i]);   // the driver reads the window's last head[i] rows
}

Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (row < 0 || row >= kWindow) return fail("resample_row: row out of range");
    std::string e;
    kernels::SamplerParams sp = sampling_;
    sp.n_drawn = 0;   // the row is drawn again under the mask, whatever its draft was
    if (!draws_.redraw(head_rows(), row, sp, allow_mask, bias, false, st_.picks, h_picks_, e)) return fail(e);
    token = h_picks_[0];
    return {};
}

Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (n <= 0 || row0 < 0 || row0 + n > kWindow) return fail("row_logprobs: rows out of range");
    std::string e;
    if (!lp_buffers(e)) return fail(e);
    float* d_out = lp_buf_ + kernels::row_logprobs_scratch_floats(kWindow, g_.n_vocab);
    int32_t* d_picks = reinterpret_cast<int32_t*>(d_out + (size_t) kWindow * kernels::kLogprobStride);
    switch (draws_.logprobs(head_rows(), row0, n, picks, top, lp_buf_, d_out, d_picks, out)) {
        case core::HeadDraws::Logprobs::picks: return fail("row_logprobs: the picks copy failed");
        case core::HeadDraws::Logprobs::rows: return fail("row_logprobs: the kernel failed");
        case core::HeadDraws::Logprobs::ok: break;
    }
    return {};
}

Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= kWindow) return fail("copy_logits: row out of range");
    cudaStreamSynchronize(st_.stream);
    if (xolotl::core::device_copy(out, st_.logits + (size_t) output_row_[row] * g_.n_vocab, (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return fail("the logits copy failed");
    return {};
}

// The weights as the server's map: each layer's pack bytes, at home on the card that runs it (the main card's VRAM, or a
// later card of the layer split as a peer). The dense stack keeps no layer in RAM (host_weight_bytes=0).
bool Session::weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    const std::vector<uint64_t>& bytes = m_.o.layer_bytes;
    if (bytes.empty()) return false;
    std::vector<uint8_t> home(bytes.size(), (uint8_t) core::ExpertHome::Vram);
    for (size_t il = 0; il < bytes.size(); ++il)
        for (const Model* card = m_.split_model; card != nullptr; card = card->split_model)
            if ((int) il >= card->lb && (int) il < card->le) home[il] = (uint8_t) core::ExpertHome::Peer;
    total = 0;
    for (const uint64_t b : bytes) total += (int64_t) b;
    core::weight_map_build(bytes, home, homes, routed);
    return true;
}

std::string Session::info_words() const {
    const std::string kv = m_.o.kv_k8v5 ? "kv=k8v5" : m_.o.kv_fp4 ? "kv=nvfp4" : m_.o.kv_int8 ? "kv=int8" : "kv=fp16";
    // a dense model has no routed experts, so none can sit on the SSD (the community check reads this)
    // host_weight_bytes: model weights held in host RAM, none for the dense stack (the community check refuses a row if
    // any). gpu_weight_bytes is what the load log calls "GiB on the GPU". The token embedding and the --vision dynamic encoder wait in host RAM by design and are told apart.
    const uint64_t host_vision = m_.encoder ? m_.encoder->weights_bytes() : 0;
    return kv + " gpu_weight_bytes=" + std::to_string(m_.o.gpu_weight_bytes) + " host_weight_bytes=0 host_embedding_bytes=" + std::to_string(m_.o.host_embedding_bytes) +
           " host_vision_bytes=" + std::to_string(host_vision) +
           " " + program::spill_words({}) + (block_ ? " drafter=block" : drafter_ ? " drafter=mtp" : "");
}

// The last window's accepted rows go into the recurrent state once the next call says where it starts.
bool Session::join_commit() {
    if (!commit_pending_) return true;
    if (m_.n_gdn) cudaStreamWaitEvent(st_.stream, st_.join, 0);
    if (!each_later_card([&](Model& card, SessionState& ss, int dev) {
            if (card.n_gdn == 0) return;
            const core::OnDevice on(dev);
            cudaStreamWaitEvent(ss.stream, ss.join, 0);
        })) return false;
    commit_pending_ = false;
    return true;
}

// The rows a window keeps go into its session's recurrent state as soon as they are known: they wait for it in the window
// scratch, where the next window of any session writes its own.
Result Session::decode_kept(model::ModelSession* const* sessions, const int* kept, int n) {
    for (int i = 0; i < n; ++i) {
        Session* s = dynamic_cast<Session*>(sessions[i]);
        if (!s || &s->m_ != &m_) return fail(m_.o.arch + ": the rows of a session of another model");
        if (s->pend_T_ == 0 || s->committed_ >= 0) continue;   // no window since the last commit
        if (kept[i] < 0 || kept[i] > s->pend_T_) return fail(m_.o.arch + ": a window does not hold the rows it keeps");
        if (Result r = s->commit_rows(kept[i], s->pend_T_); !r.ok()) return r;
        s->committed_ = kept[i];
    }
    return {};
}

// `defer`: the commit's join is left to the caller (join_commit), which queues work beside it first
Result Session::settle(int64_t pos, bool defer) {
    if (pos == 0) {   // a new conversation: the running state starts empty
        if (!join_commit()) return fail(m_.o.arch + ": a layer split runs on at most 8 cards");   // after decode_kept's commit
        pend_T_ = 0;
        committed_ = -1;
        st_.rope_delta = 0;
        st_.tail_cell = -1;
        st_.tail_pos3[0] = st_.tail_pos3[1] = st_.tail_pos3[2] = 0;
        st_.dctx_from = 0;
        wide_ = false;
        st_.alt_ready = false;
        st_.state_written = false;
        if (m_.n_gdn &&
            cudaMemsetAsync(st_.gdn, 0, (size_t) m_.n_gdn * st_.gdn_floats * 4, st_.stream) != cudaSuccess)
            return fail("clearing the recurrent state failed");
        bool cleared = true;
        if (!each_later_card([&](Model& card, SessionState& ss, int dev) {
            const core::OnDevice on(dev);
            ss.alt_ready = false;
            ss.state_written = false;
            if (card.n_gdn &&
                cudaMemsetAsync(ss.gdn, 0, (size_t) card.n_gdn * ss.gdn_floats * 4, ss.stream) != cudaSuccess)
                cleared = false;
        })) return fail(m_.o.arch + ": a layer split runs on at most 8 cards");
        if (!cleared) return fail("clearing the recurrent state failed");
        return {};
    }
    if (pend_T_ == 0) {
        st_.alt_ready = false;
        if (!defer && !join_commit()) return fail(m_.o.arch + ": a layer split runs on at most 8 cards");
        if (!each_later_card([&](Model&, SessionState& ss, int) { ss.alt_ready = false; }))
            return fail(m_.o.arch + ": a layer split runs on at most 8 cards");
        return {};
    }
    const int64_t n = pos - pend_pos_;
    const int T = pend_T_, committed = committed_;
    pend_T_ = 0;
    committed_ = -1;
    if (committed >= 0 ? n != committed : n < 0 || n > T)
        return fail(m_.o.arch + ": position " + std::to_string((long long) pos) + " is not reachable from the last window");
    if (committed < 0)
        if (Result r = commit_rows((int) n, T); !r.ok()) return r;
    wide_ = n >= std::max(2, m_.w.dflash.block - 2);
    if (commit_pending_ && !defer && !join_commit()) return fail(m_.o.arch + ": a layer split runs on at most 8 cards");
    if (block_ && n > 0) {   // the kept rows become the block drafter's context
        std::string err;
        if (!block_ctx_window(m_, st_, (int) n, pend_pos_, err)) return fail(err);
    }
    if (drafter_ && n > 0 && hist_out_ != nullptr) {   // the batched settle runs the history for several sessions at once
        *hist_out_ = {&st_, (int) n, pend_pos_, st_.tail_cell == pend_pos_ - 1};
        st_.tail_cell = pend_pos_ + n - 1;   // (the tail row moves once the batch has run)
        st_.tail_pos3[0] = st_.tail_pos3[1] = st_.tail_pos3[2] = (int32_t) (st_.tail_cell + st_.rope_delta);
        return {};
    }
    if (drafter_ && n > 0) {
        // the drafter's history: the waiting row with the window's first token, then each kept row with the next
        std::string err;
        if (st_.tail_cell == pend_pos_ - 1 &&
            !mtp_window(m_, st_, st_.tail, st_.win_tok, 1, pend_pos_ - 1, nullptr, nullptr, err, st_.tail_pos3))
            return fail(err);
        if (n > 1 && !mtp_window(m_, st_, st_.hid, st_.win_tok + 1, (int) n - 1, pend_pos_, nullptr, nullptr, err)) return fail(err);
        cudaMemcpyAsync(st_.tail, st_.hid + (size_t) (n - 1) * g_.n_embd, (size_t) g_.n_embd * sizeof(float),
                        cudaMemcpyDeviceToDevice, st_.stream);
        st_.tail_cell = pend_pos_ + n - 1;
        st_.tail_pos3[0] = st_.tail_pos3[1] = st_.tail_pos3[2] = (int32_t) (st_.tail_cell + st_.rope_delta);
    }
    return {};
}

// The first n of the last window's T rows into the recurrent state, on the side streams (join_commit joins them).
Result Session::commit_rows(int n, int T) {
    // a one-row window wrote the state after the row into the other buffer; keeping the row swaps it in
    const bool keep_row = T == 1 && n == 1;
    const auto take_row = [&](SessionState& s) {
        if (!(keep_row && s.alt_ready)) return false;
        std::swap(s.gdn, s.gdn_alt);
        return true;
    };
    const bool swapped = take_row(st_);
    st_.alt_ready = false;
    // a batch window of one row wrote its state in place: the row is kept (it cannot be undone) and only the conv
    // history is committed
    const bool written = st_.state_written;
    st_.state_written = false;
    if (written && n != 1) return fail(m_.o.arch + ": a one-row window's state was written in place and its row is not kept");
    if (n > 0 && !swapped && m_.n_gdn) {
        cudaEventRecord(st_.fork, st_.stream);
        cudaStreamWaitEvent(st_.side, st_.fork, 0);
        commit_window(m_, st_, n, st_.side, written);
        cudaEventRecord(st_.join, st_.side);
        commit_pending_ = true;
    }
    if (!each_later_card([&](Model& card, SessionState& ss, int dev) {
        const core::OnDevice on(dev);
        const bool card_swapped = take_row(ss);
        ss.alt_ready = false;
        const bool card_written = ss.state_written;
        ss.state_written = false;
        if (n > 0 && !card_swapped && card.n_gdn) {
            cudaEventRecord(ss.fork, ss.stream);
            cudaStreamWaitEvent(ss.side, ss.fork, 0);
            commit_window(card, ss, n, ss.side, card_written);
            cudaEventRecord(ss.join, ss.side);
            commit_pending_ = true;
        }
    })) return fail(m_.o.arch + ": a layer split runs on at most 8 cards");
    return {};
}

bool Session::lp_buffers(std::string& err) {
    if (lp_buf_) return true;
    const size_t f = kernels::row_logprobs_scratch_floats(kWindow, g_.n_vocab) + (size_t) kWindow * (kernels::kLogprobStride + 1);
    void* v = nullptr;
    if (cudaMalloc(&v, f * sizeof(float)) != cudaSuccess) { err = "out of device memory for logprobs"; return false; }
    owned_.emplace_back(v);
    lp_buf_ = (float*) v;
    return true;
}

// How the window's picks are drawn: the shared sampler (greedy when the request does not sample).
bool Session::prepare_draw(const model::DecodeRequest& r, std::string& err) {
    for (int t = 0; t < kWindow; ++t) output_row_[t] = t;
    history_len_ = 0;
    sampling_ = kernels::SamplerParams{};
    sampling_.greedy = true;
    if (r.sampling != nullptr) sampling_ = *r.sampling;
    sampling_.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool narrow = kernels::sampler_list_len(sampling_.top_k, g_.n_vocab) <= kernels::kSamplerNarrowMax;
    st_.dgreedy = (m_.w.dflash.sel_u_scale != nullptr) || !sampled || !sampling_.draw_drafts;
    if (sampled && !narrow && !kernels::sampler_wide_reserve(g_.n_vocab, st_.stream)) {
        err = "out of device memory for the sampler";
        return false;
    }
    // Speculative sampling: the block drafter draws its drafts from its own distribution and a window of them keeps
    // each by min(1, p / q), else draws the residual (sampler.hpp): the tokens are distributed as the model's, and a
    // drafter that spreads its guesses like the model keeps more of them than its best guesses would.  Greedy requests
    // and a request with its own seed keep the drafter's best candidates and the plain draws.
    st_.dtemp = block_ && sampled && sampling_.draw_drafts ? sampling_.temperature : 0.0f;
    st_.dseed = sampling_.seed;
    if (r.drawn_drafts && st_.dtemp > 0.0f && r.n_tokens > 1) {
        sampling_.drafts = st_.dids;
        sampling_.q_ids = st_.dq_ids;
        sampling_.q_p = st_.dq_p;
        sampling_.q_n = m_.w.dflash.top_k;
        sampling_.n_drawn = r.n_tokens - 1;
    }
    if (history_len_ > 0) {
        const size_t need = (size_t) std::max(history_len_, kHistoryCap) * kWindow;
        if (need > d_hist_cap_) {
            core::window_sync::host_sync(st_.stream);
            void* v = nullptr;
            if (cudaMalloc(&v, need * sizeof(int32_t)) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "out of device memory for the penalties";
                return false;
            }
            if (d_hist_) cudaFree(d_hist_);
            d_hist_ = (int32_t*) v;
            d_hist_cap_ = need;
        }
        if (cudaMemcpyAsync(d_hist_, r.history, (size_t) r.n_tokens * (size_t) history_len_ * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st_.stream) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "the penalty history upload failed";
            return false;
        }
    }
    return true;
}

void Session::draw(int T, cudaStream_t stream) {
    kernels::sample_tokens(st_.logits, T, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_,
                           st_.picks, stream);
}

}  // namespace xolotl::dense
