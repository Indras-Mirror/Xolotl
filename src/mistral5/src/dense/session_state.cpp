// src/dense/session_state.cpp - a dense session's state out of the forward: the running state's checkpoints, the cells'
// save and restore, and the KV pool's growth and trim.
#include "session_internal.hpp"

namespace basalt::dense {

Result Session::running_state(int64_t pos, bool save, core::RunningState& s) {
    if (save) {
        if (Result r = settle(pos); !r.ok()) return r;
        const int64_t W = block_ ? std::min<int64_t>(m_.w.dflash.window, st_.dctx_cap) : 0;
        const int64_t valid = std::clamp<int64_t>(pos - st_.dctx_from, 0, std::min<int64_t>(W, pos));
        const int64_t head[4] = {st_.rope_delta, pos, st_.tail_cell, valid};
        s.head.assign((const uint8_t*) head, (const uint8_t*) head + sizeof head);
    } else {
        if (!join_commit()) return fail(m_.o.arch + ": a layer split runs on at most 8 cards");
        s.head.assign(kHeadBytes, 0);
    }
    s.regions.clear();
    if (const size_t n = (size_t) m_.n_gdn * st_.gdn_floats * 4) s.regions.push_back({st_.gdn, n});
    if (drafter_) s.regions.push_back({st_.tail, (size_t) g_.n_embd * 4});
    if (block_)
        for (size_t l = 0; l < st_.dk.size(); ++l) {
            s.regions.push_back({st_.dk[l], block_ring_bytes()});
            s.regions.push_back({st_.dv[l], block_ring_bytes()});
        }
    s.stream = st_.stream;
    s.peer_regions.clear();
    s.further.clear();
    bool first_later = true;
    if (!each_later_card([&](Model& card, SessionState& ss, int dev) {
        if (card.n_gdn == 0) return;
        const core::DeviceRegion region{ss.gdn, (size_t) card.n_gdn * ss.gdn_floats * 4};
        if (first_later) {
            s.peer_regions.push_back(region);
            s.peer_stream = ss.stream;
            s.peer_device = dev;
            first_later = false;
            return;
        }
        core::RunningState::LaterCard later;
        later.regions.push_back(region);
        later.stream = ss.stream;
        later.device = dev;
        s.further.push_back(std::move(later));
    })) return fail(m_.o.arch + ": a layer split runs on at most 8 cards");
    return {};
}

Result Session::running_restored(int64_t pos, const uint8_t* head) {
    pend_T_ = 0;
    committed_ = -1;
    int64_t h[4];
    std::memcpy(h, head, sizeof h);
    const int64_t W = block_ ? std::min<int64_t>(m_.w.dflash.window, st_.dctx_cap) : 0;
    if (h[1] != pos || h[3] < 0 || h[3] > W || h[3] > pos) {
        st_.dctx_from = pos;   // the block drafter's cells are not this conversation's
        return fail("restoring the state failed: its head does not match the position");
    }
    st_.rope_delta = h[0];
    st_.tail_cell = h[2];
    st_.tail_pos3[0] = st_.tail_pos3[1] = st_.tail_pos3[2] = (int32_t) (st_.tail_cell + st_.rope_delta);
    st_.dctx_from = pos - h[3];
    return {};
}

// No cache to lend: all it holds is state the driver moves to host memory. Both cards' work is finished first.
Result Session::set_low_memory(bool, int64_t&) {
    if (!join_commit() || !sync_chain(st_)) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
    return {};
}

// a quantized cache's K bytes per position, and how many code bytes one scale byte covers (int8: 32, NVFP4: 8)
size_t Session::q_row() const {
    const size_t values = (size_t) g_.n_kv * g_.head_dim;
    return m_.o.kv_k8v5 ? kernels::kv8_key_bytes(values) : kernels::kv_code_bytes(values, m_.o.kv_fp4);
}

// the conversation's attention layers: the main card's, then the second card's (a layer split); kv_state maps i to its
// card's state and its index there
size_t Session::kv_layers() const {
    size_t n = st_.kc.size();
    for (const SessionState* p = st_.peer.get(); p != nullptr; p = p->peer.get()) n += p->kc.size();
    return n;
}

const SessionState& Session::kv_state(size_t& i) const {
    const SessionState* s = &st_;
    while (s->peer && i >= s->kc.size()) {
        i -= s->kc.size();
        s = s->peer.get();
    }
    return *s;
}

// ---- the KV pool (model/adapter.hpp, core/pooled_kv.hpp): the caches' first `positions` cells backed from the model's pool
Result Session::kv_back(int64_t positions) {
    if (st_.pooled.empty()) return {};
    const core::OnDevice on(m_.dev);
    bool refused = false;
    std::string err;
    // new pages are cleared on the model's clear stream (the greatest priority, nothing queued on it)
    if (st_.pooled.back(std::min<int64_t>(positions, m_.o.max_context), m_.kv_pool, m_.clear_stream, refused, err)) return {};
    return {refused ? Status::Refused : Status::Error, m_.o.arch + ": " + err};
}

// a slot that holds nothing gives back its own buffers and its window graphs (their memory is counted in the pool's)
void Session::kv_trim(int64_t positions) {
    const core::OnDevice on(m_.dev);
    if (positions <= 0 && !st_.pooled.empty()) {
        if (!join_commit() || !sync_chain(st_)) return;
        drop_graphs(st_);
    }
    st_.pooled.trim(positions, m_.kv_pool);
}

std::string Session::kv_pool_line() const {
    if (st_.pooled.empty()) return {};
    char line[200];
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)",
                  (double) m_.kv_pool.pool.free() / 1048576.0, (double) m_.kv_pool.pool.budget() / 1048576.0,
                  (long long) st_.pooled.backed(), (double) st_.pooled.backing() / 1048576.0);
    return line;
}

size_t Session::cells_bytes(int64_t positions) const {
    const size_t main = m_.o.kv_k8v5 ? q_row() + v_row()
                      : m_.o.kv_int8 ? 2 * (q_row() + q_row() / q_per_scale())
                                     : 2 * row_bytes(false);
    return (size_t) positions * (kv_layers() * main + (drafter_ ? 2 * row_bytes(false) : 0));
}

Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.o.max_context) return fail(m_.o.arch + ": invalid cell count");
    if (!sync_chain(st_)) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
    kv.clear();
    // a layer's array: its first `split` bytes on the card (`dev`, cells cs_now apart), the rest streamed (`far`, host memory)
    int64_t cs_now = 0;
    const auto down = [&](const void* dev, const void* far_buf, size_t split, core::ConversationBuffer& to, size_t bytes, size_t row) {
        to.resize_for_overwrite(bytes);
        return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
            const size_t a = at < split ? std::min(n, split - at) : 0;
            return (a == 0 || core::cells_copy(p, (uint8_t*) dev, at, a, row, cs_now, true)) &&
                   (a == n || basalt::core::device_copy(p + a, (const uint8_t*) far_buf + (at + a - split), n - a, cudaMemcpyDefault) == cudaSuccess);
        });
    };
    for (size_t i = 0; i < kv_layers() + (drafter_ ? 1 : 0); ++i) {
        const bool mtp = i == kv_layers();
        size_t j = i;
        const SessionState& ls = mtp ? st_ : kv_state(j);
        const core::OnDevice on(ls.dev);
        cs_now = ls.pooled.stride();
        const bool quant = !mtp && m_.o.kv_quantized();
        const bool k5 = !mtp && m_.o.kv_k8v5;
        core::ConversationKv k;
        k.format = quant ? (k5 ? 4 : q_format()) : 1;
        k.cells = positions;
        k.heads = g_.n_kv;
        k.head_dim = g_.head_dim;
        k.page_size = 1;
        const size_t rows = (size_t) positions * (quant ? q_row() : row_bytes(false));
        const size_t vrows = (size_t) positions * (quant ? v_row() : row_bytes(false));
        const size_t row_one = quant ? q_row() : row_bytes(false);
        const kernels::KvFar f = mtp ? kernels::KvFar{} : ls.far_kv[j];
        const size_t split = (size_t) std::min<int64_t>(f.at, positions) * row_one;
        const size_t vsplit = (size_t) std::min<int64_t>(f.at, positions) * (quant ? v_row() : row_bytes(false));
        bool ok;
        if (quant) {
            const kernels::KvInt8& q = ls.kq[j];
            ok = down(q.k, f.q8.k, split, k.k, rows, q_row()) && down(q.v, f.q8.v, vsplit, k.v, vrows, v_row());
            if (ok && !k5)
                ok = down(q.ks, f.q8.ks, split / q_per_scale(), k.k_scale, rows / q_per_scale(), q_row() / q_per_scale()) &&
                     down(q.vs, f.q8.vs, split / q_per_scale(), k.v_scale, rows / q_per_scale(), q_row() / q_per_scale());
        } else {
            ok = down(mtp ? st_.mtp_kc : ls.kc[j], f.k, split, k.k, rows, row_bytes(false)) &&
                 down(mtp ? st_.mtp_vc : ls.vc[j], f.v, split, k.v, rows, row_bytes(false));
        }
        if (!ok) return fail("reading the KV cells back failed");
        kv.push_back(std::move(k));
    }
    return {};
}

Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (!join_commit() || !sync_chain(st_)) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
    if (kv.size() != kv_layers() + (drafter_ ? 1 : 0)) return fail(m_.o.arch + ": a parked conversation has other caches");
    if (positions < 0 || positions > m_.o.max_context) return fail(m_.o.arch + ": a parked conversation is longer than the context");
    if (Result b = kv_back(positions); !b.ok()) return b;
    int64_t cs_now = 0;
    const auto up = [&](void* dev, void* far_buf, size_t split, const core::ConversationBuffer& from, size_t bytes, size_t row) {
        return from.size() >= bytes && from.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) {
            const size_t a = at < split ? std::min(n, split - at) : 0;
            return (a == 0 || core::cells_copy(const_cast<uint8_t*>(p), (uint8_t*) dev, at, a, row, cs_now, false)) &&
                   (a == n || basalt::core::device_copy((uint8_t*) far_buf + (at + a - split), p + a, n - a, cudaMemcpyDefault) == cudaSuccess);
        });
    };
    for (size_t i = 0; i < kv.size(); ++i) {
        const bool mtp = i == kv_layers();
        size_t j = i;
        const SessionState& ls = mtp ? st_ : kv_state(j);
        const core::OnDevice on(ls.dev);
        cs_now = ls.pooled.stride();
        const bool quant = !mtp && m_.o.kv_quantized();
        const bool k5 = !mtp && m_.o.kv_k8v5;
        const core::ConversationKv& k = kv[i];
        if (k.format != (quant ? (k5 ? 4 : q_format()) : 1) || k.heads != g_.n_kv || k.head_dim != g_.head_dim)
            return fail(m_.o.arch + ": a parked conversation has other caches");
        const size_t rows = (size_t) positions * (quant ? q_row() : row_bytes(false));
        const size_t vrows = (size_t) positions * (quant ? v_row() : row_bytes(false));
        const size_t row_one = quant ? q_row() : row_bytes(false);
        const kernels::KvFar f = mtp ? kernels::KvFar{} : ls.far_kv[j];
        const size_t split = (size_t) std::min<int64_t>(f.at, positions) * row_one;
        const size_t vsplit = (size_t) std::min<int64_t>(f.at, positions) * (quant ? v_row() : row_bytes(false));
        bool ok;
        if (quant) {
            const kernels::KvInt8& q = ls.kq[j];
            ok = up(q.k, f.q8.k, split, k.k, rows, q_row()) && up(q.v, f.q8.v, vsplit, k.v, vrows, v_row());
            if (ok && !k5)
                ok = up(q.ks, f.q8.ks, split / q_per_scale(), k.k_scale, rows / q_per_scale(), q_row() / q_per_scale()) &&
                     up(q.vs, f.q8.vs, split / q_per_scale(), k.v_scale, rows / q_per_scale(), q_row() / q_per_scale());
        } else {
            ok = up(mtp ? st_.mtp_kc : ls.kc[j], f.k, split, k.k, rows, row_bytes(false)) &&
                 up(mtp ? st_.mtp_vc : ls.vc[j], f.v, split, k.v, rows, row_bytes(false));
        }
        if (!ok) return fail(m_.o.arch + ": a parked conversation has other caches");
    }
    pend_T_ = 0;
    committed_ = -1;
    return {};
}

Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, st_.stream, e)) return fail(e);
    return {};
}

}  // namespace basalt::dense
