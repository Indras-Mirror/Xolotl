// src/dense/session_draft.cpp - a dense session's drafts: the block drafter's and the MTP chain's, one session's and a
// batch's.
#include "session_internal.hpp"

namespace basalt::dense {

// The drafter's chain after `anchor` (the token at `pos`): step 0 pairs main's last normed row (cell pos - 1) with
// the anchor, each later step its own output with the draft before it; all on the stream, read by draft_end.
Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    n_draft_ = 0;
    // drafts need cells past the next window's: a pool too short for them leaves this window undrafted
    if (Result b = kv_back(std::min<int64_t>(pos + n + 1, m_.o.max_context)); !b.ok())
        return b.status == Status::Refused ? Result{} : b;
    if (block_) {
        // the GDN commit runs beside the drafter (which reads none of its rows); the stream waits for it after
        // the drafter's work, so whatever comes next sees the committed state
        struct Join {
            Session& s;
            ~Join() { s.join_commit(); }
        } join{*this};
        if (Result s = settle(pos, true); !s.ok()) return s;
        if (max_window() < 2) return {};
        std::string err;
        // a block's drafts cost about one pass at any count, so it offers all of them whatever was asked (a wide
        // block the whole window) and the policy picks the window from their chances
        n = wide_ ? max_window() - 1 : std::clamp(n, 1, max_window() - 1);
        int width = block_width(n);
        const int64_t room = m_.o.max_context - pos;
        if (room < m_.w.dflash.block) return {};   // near the context's end: fall back to plain decode
        if (width > room) width = (int) room;
        if (!block_draft(m_, st_, anchor, pos, width, err)) return fail(err);
        n_draft_ = std::min(width - 1, max_window() - 1);
        return {};
    }
    if (!drafter_) return {Status::NotImplemented, m_.o.arch + ": no drafter is loaded"};
    if (Result s = settle(pos); !s.ok()) return s;
    if (Result r = draft_chain(anchor, pos, n, st_.stream); !r.ok()) return r;
    // sessions drafting one at a time share the model's window scratch on their own streams: finish before the next begins
    if (cudaStreamSynchronize(st_.stream) != cudaSuccess) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
    return {};
}

// The MTP chain of n drafts after `anchor` (the token at `pos`), queued on `s`.
Result Session::draft_chain(int32_t anchor, int64_t pos, int n, cudaStream_t s) {
    if (max_window() < 2 || pos < 1 || m_.o.max_context - pos <= 1) return {};
    if (st_.tail_cell != pos - 1) return fail(m_.o.arch + ": the drafter has no row before position " + std::to_string((long long) pos));
    n = (int) std::min<int64_t>(std::clamp(n, 1, max_window() - 1), m_.o.max_context - pos - 1);
    std::string err;
    cudaMemcpyAsync(st_.win_tok, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice, s);
    const float* hid = st_.tail;
    const int32_t* tok = st_.win_tok;
    for (int k = 0; k < n; ++k) {
        float* out = st_.chain + (size_t) (k & 1) * g_.n_embd;
        float* lp = st_.lp + (size_t) k * kernels::kLogprobStride;
        if (!mtp_step(m_, st_, k, hid, tok, pos - 1 + k, out, lp, err, k == 0 ? st_.tail_pos3 : nullptr, s)) return fail(err);
        hid = out;
        tok = reinterpret_cast<const int32_t*>(lp + 2);
    }
    st_.tail_cell = -1;   // cell pos - 1 holds the right pair now
    n_draft_ = n;
    return {};
}

// Several sessions' MTP chains back to back on the first one's stream (they share the model's window scratch): each other
// session's stream hands over what its chain reads, and waits for the chains before its draft_end reads its own.
Result Session::draft_batch_mtp(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    if (count <= 1 || m_.split) return ModelSession::draft_batch(peers, anchors, pos, n, count);
    std::vector<Session*> ss((size_t) count);
    for (int i = 0; i < count; ++i) {
        ss[(size_t) i] = dynamic_cast<Session*>(peers[i]);
        if (!ss[(size_t) i] || &ss[(size_t) i]->m_ != &m_) return ModelSession::draft_batch(peers, anchors, pos, n, count);
    }
    for (int i = 0; i < count; ++i)
        if (!ss[(size_t) i]->done_ && cudaEventCreateWithFlags(&ss[(size_t) i]->done_, cudaEventDisableTiming) != cudaSuccess)
            return fail(m_.o.arch + ": no event");
    // each session's settle (its commit), its drafter history collected; then every history as one batch on the first
    // session's stream, after every session's settle
    const cudaStream_t s0 = ss[0]->st_.stream;
    std::vector<MtpHist> hist((size_t) count);
    for (int i = 0; i < count; ++i) {
        ss[(size_t) i]->hist_out_ = &hist[(size_t) i];
        const Result r = ss[(size_t) i]->settle(pos[i]);
        ss[(size_t) i]->hist_out_ = nullptr;
        if (!r.ok()) return r;
        cudaEventRecord(ss[(size_t) i]->done_, ss[(size_t) i]->st_.stream);
        cudaStreamWaitEvent(s0, ss[(size_t) i]->done_, 0);
    }
    {
        std::vector<MtpHist> act;
        for (const MtpHist& h : hist)
            if (h.st) act.push_back(h);
        std::string err;
        for (size_t a = 0; a < act.size();) {   // passes of at most Model::rows rows and kWindowSegsMax segments
            size_t b = a;
            int rows = 0;
            while (b < act.size() && (int) (b - a) < kernels::kWindowSegsMax && rows + act[b].n + 1 <= m_.rows)
                rows += act[b++].n + 1;
            if (b == a) ++b;
            if (!mtp_history_batch(m_, act.data() + a, (int) (b - a), s0, err)) return fail(err);
            a = b;
        }
        for (const MtpHist& h : act)   // the last kept row waits for the token after it
            cudaMemcpyAsync(h.st->tail, h.st->hid + (size_t) (h.n - 1) * g_.n_embd, (size_t) g_.n_embd * sizeof(float),
                            cudaMemcpyDeviceToDevice, s0);
    }
    // the chains step by step, every chain that goes on as one row of a batched drafter step (mtp_batch)
    std::vector<int> want((size_t) count, 0);
    int most = 0;
    for (int i = 0; i < count; ++i) {
        Session& se = *ss[(size_t) i];
        se.n_draft_ = 0;
        if (se.max_window() < 2 || pos[i] < 1 || m_.o.max_context - pos[i] <= 1) continue;
        if (se.st_.tail_cell != pos[i] - 1) return fail(m_.o.arch + ": the drafter has no row before position " + std::to_string((long long) pos[i]));
        want[(size_t) i] = (int) std::min<int64_t>(std::clamp(n[i], 1, se.max_window() - 1), m_.o.max_context - pos[i] - 1);
        if (Result b = se.kv_back(pos[i] + want[(size_t) i] + 1); !b.ok()) {   // a pool too short for drafts: none
            if (b.status != Status::Refused) return b;
            want[(size_t) i] = 0;
            continue;
        }
        cudaMemcpyAsync(se.st_.win_tok, &anchors[i], sizeof(int32_t), cudaMemcpyHostToDevice, s0);
        most = std::max(most, want[(size_t) i]);
    }
    std::vector<MtpRow> rows;
    std::string err;
    for (int k = 0; k < most; ++k) {
        rows.clear();
        for (int i = 0; i < count; ++i) {
            if (k >= want[(size_t) i]) continue;
            SessionState& st = ss[(size_t) i]->st_;
            const int H = g_.n_embd;
            MtpRow r;
            r.st = &st;
            r.hid = k == 0 ? st.tail : st.chain + (size_t) ((k - 1) & 1) * H;
            r.tok = k == 0 ? st.win_tok : reinterpret_cast<const int32_t*>(st.lp + (size_t) (k - 1) * kernels::kLogprobStride + 2);
            r.c0 = pos[i] - 1 + k;
            r.pos3 = k == 0 ? st.tail_pos3 : nullptr;
            r.out = st.chain + (size_t) (k & 1) * H;
            r.lp = st.lp + (size_t) k * kernels::kLogprobStride;
            rows.push_back(r);
        }
        for (size_t a = 0; a < rows.size(); a += (size_t) kernels::kWindowSegsMax) {
            const int chunk = (int) std::min<size_t>((size_t) kernels::kWindowSegsMax, rows.size() - a);
            if (!mtp_batch(m_, rows.data() + a, chunk, s0, err)) return fail(err);
        }
    }
    for (int i = 0; i < count; ++i)
        if (want[(size_t) i] > 0) {
            ss[(size_t) i]->st_.tail_cell = -1;   // cell pos - 1 holds the right pair now
            ss[(size_t) i]->n_draft_ = want[(size_t) i];
        }
    cudaEventRecord(ss[0]->done_, s0);
    for (int i = 1; i < count; ++i) cudaStreamWaitEvent(ss[(size_t) i]->st_.stream, ss[0]->done_, 0);
    return {};
}

// The block drafter for several sessions in passes of as many blocks as a batch window holds: each session is settled
// on its own stream (m_.ws_done orders shared scratch uses on the GPU), the passes run on the first active session's
// stream, and the others' streams wait for them before their draft_end reads.
Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                   int count) {
    if (count <= 0) return {};
    if (count == 1) return peers[0]->draft_begin(anchors[0], pos[0], n[0]);
    if (drafter_) return draft_batch_mtp(peers, anchors, pos, n, count);
    if (!block_ || 2 * m_.w.dflash.block > m_.rows) return ModelSession::draft_batch(peers, anchors, pos, n, count);
    std::vector<Session*> ss((size_t) count);
    for (int i = 0; i < count; ++i) {
        ss[(size_t) i] = dynamic_cast<Session*>(peers[i]);
        if (!ss[(size_t) i] || &ss[(size_t) i]->m_ != &m_) return fail(m_.o.arch + ": a draft batch of sessions of another model");
        ss[(size_t) i]->n_draft_ = 0;
    }
    struct JoinAll {   // every settled session's commit joins before leaving, even on error
        const std::vector<Session*>& ss;
        ~JoinAll() {
            for (Session* s : ss) s->join_commit();
        }
    } join_all{ss};
    for (int i = 0; i < count; ++i)
        if (Result r = ss[(size_t) i]->settle(pos[i], true); !r.ok()) return r;   // its commit beside the rest
    if (max_window() < 2) return {};
    // a slot's next window shares the batch's rows: no more drafts than its share takes
    const int share = std::max(1, std::min(max_window(), m_.rows / count) - 1);
    std::vector<Session*> act_ss;
    std::vector<SessionState*> act_sts;
    std::vector<int32_t> act_anchors;
    std::vector<int64_t> act_pos;
    std::vector<int> act_width;
    act_ss.reserve((size_t) count);
    act_sts.reserve((size_t) count);
    act_anchors.reserve((size_t) count);
    act_pos.reserve((size_t) count);
    act_width.reserve((size_t) count);
    for (int i = 0; i < count; ++i) {
        const int64_t room = m_.o.max_context - pos[i];
        if (room < m_.w.dflash.block) continue;   // near the context's end: this slot skips drafting
        const int ni = std::clamp(n[i], 1, share);
        int w = ss[(size_t) i]->block_width(ni);
        if (w > room) w = (int) room;
        act_ss.push_back(ss[(size_t) i]);
        act_sts.push_back(&ss[(size_t) i]->st_);
        act_anchors.push_back(anchors[i]);
        act_pos.push_back(pos[i]);
        act_width.push_back(w);
    }
    if (act_ss.empty()) return {};
    if (!done_ && cudaEventCreateWithFlags(&done_, cudaEventDisableTiming) != cudaSuccess) return fail(m_.o.arch + ": no event");
    std::string err;
    const int n_act = (int) act_ss.size();
    const cudaStream_t s0 = act_sts[0]->stream;
    for (int i = 0; i < n_act;) {
        int k = 0, rows = 0;
        while (i + k < n_act && rows + act_width[(size_t) (i + k)] <= m_.rows) rows += act_width[(size_t) (i + k++)];
        if (!block_draft_batch(m_, act_sts.data() + i, act_anchors.data() + i, act_pos.data() + i, act_width.data() + i, k, err, s0)) {
            (void) cudaStreamSynchronize(s0);
            (void) cudaGetLastError();
            return fail(err);
        }
        i += k;
    }
    cudaEventRecord(done_, s0);
    for (int i = 1; i < n_act; ++i) cudaStreamWaitEvent(act_sts[(size_t) i]->stream, done_, 0);
    for (int i = 0; i < count; ++i)
        if (!ss[(size_t) i]->join_commit()) return fail(m_.o.arch + ": a layer split runs on at most 8 cards");
    for (int i = 0; i < n_act; ++i) act_ss[(size_t) i]->n_draft_ = std::min(share, act_width[(size_t) i] - 1);   // all the block's, as solo
    return {};
}

Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    if (block_) {
        if (m_.w.dflash.sel_u_scale != nullptr && st_.dtree != nullptr && st_.dgreedy) {
            if (n_draft_ <= 0) {
                n = 0;
                has_tree_ = false;
                return {};
            }
            if (cudaMemcpyAsync(&h_dtree_, st_.dtree, sizeof(kernels::DraftTree), cudaMemcpyDeviceToHost, st_.stream) != cudaSuccess ||
                cudaStreamSynchronize(st_.stream) != cudaSuccess)
                return fail(m_.o.arch + ": the UBTree drafter failed");
            if (h_dtree_.n_nodes < 2 || h_dtree_.n_nodes > kWindow)
                return fail(m_.o.arch + ": invalid UBTree node count");
            if (h_dtree_.parent[0] != -1 || h_dtree_.depth[0] != 0)
                return fail(m_.o.arch + ": invalid UBTree root");
            int leaf = 0;
            for (int t = 0; t < h_dtree_.n_nodes; ++t) {
                const int pnode = h_dtree_.parent[t];
                if (t > 0 && (pnode < 0 || pnode >= t || h_dtree_.depth[t] != h_dtree_.depth[pnode] + 1))
                    return fail(m_.o.arch + ": invalid UBTree ancestry");
                if (h_dtree_.depth[t] > h_dtree_.depth[leaf]) leaf = t;
            }
            const int length = std::clamp(h_dtree_.depth[leaf] + 1, 1, kWindow);
            // Sparse alternatives do not pay for a tree pass when almost the whole proposal is one causal path.
            if (length < h_dtree_.n_nodes && length * 8 >= h_dtree_.n_nodes * 7) {
                int32_t path[kWindow];
                for (int t = length - 1, u = leaf; t >= 0; --t, u = h_dtree_.parent[u]) path[t] = h_dtree_.tokens[u];
                h_dtree_.n_nodes = length;
                for (int t = 0; t < length; ++t) {
                    h_dtree_.tokens[t] = path[t];
                    h_dtree_.parent[t] = t - 1;
                    h_dtree_.depth[t] = t;
                }
            }
            n = std::min(h_dtree_.n_nodes - 1, max_n);
            for (int i = 0; i < n; ++i) {
                ids[i] = h_dtree_.tokens[i + 1];
                conf[i] = 2.0f;
            }
            has_tree_ = (n > 0);
            return {};
        }
        has_tree_ = false;
        n = std::min(n_draft_, max_n);
        if (n <= 0) {
            n = 0;
            return {};
        }
        if (cudaMemcpyAsync(ids, st_.dids, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost, st_.stream) != cudaSuccess ||
            cudaMemcpyAsync(conf, st_.dconf, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost, st_.stream) != cudaSuccess ||
            cudaStreamSynchronize(st_.stream) != cudaSuccess)
            return fail(m_.o.arch + ": the block drafter failed");
        return {};
    }
    if (!drafter_) return {Status::NotImplemented, m_.o.arch + ": no drafter is loaded"};
    float h[kWindow * kernels::kLogprobStride];
    n = std::min(n_draft_, max_n);
    if (n <= 0) {
        n = 0;
        return {};
    }
    if (cudaMemcpyAsync(h, st_.lp, (size_t) n_draft_ * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost,
                        st_.stream) != cudaSuccess || cudaStreamSynchronize(st_.stream) != cudaSuccess)
        return fail(m_.o.arch + ": the drafter failed");
    for (int k = 0; k < n; ++k) {
        const float* r = h + (size_t) k * kernels::kLogprobStride;
        int32_t id;
        std::memcpy(&id, r + 2, sizeof id);
        ids[k] = id;
        conf[k] = std::exp(r[3]);
    }
    return {};
}

}  // namespace basalt::dense
