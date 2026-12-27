// src/models/museglimmer/session_state.cpp - a Muse Glimmer session's state out of the forward: the rings' checkpoints, the
// global layers' cells, the KV pool's growth and trim.
#include "models/museglimmer/session_internal.hpp"

namespace xolotl::models::museglimmer {

size_t Session::running_bytes() const {
    size_t n = 0;
    for (int c = 0; c < m_.cut().cards(); ++c)   // a card's rings in one range
        for (int l = m_.cut().begin(c); l < m_.cut().end(c); ++l)
            if (g_.swa[(size_t) l]) {
                n += (size_t) g_.window * (size_t) caches_[(size_t) l].cs;
                break;
            }
    return n;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (save && stale_) return stale();
    if (save && (int64_t) hist_.size() - pos > kChunk)
        return {model::Status::Error, "museglimmer: the rings have moved on more than " + std::to_string(kChunk) + " positions past the checkpoint"};
    if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "museglimmer: a checkpoint past the session's position"};
    st.peer_regions.clear();
    st.further.clear();
    for (int card = 0; card < m_.cut().cards(); ++card) {
        // a later card's rings: the first one's in peer_regions, the rest's in further
        std::vector<core::DeviceRegion> regions;
        bool rings_done = false;
        for (int l = m_.cut().begin(card); l < m_.cut().end(card); ++l)
            if (g_.swa[(size_t) l]) {
                // cells pos - window .. pos - 1 in ring order: a run to the ring's end, then its start (two pieces at every
                // position; the second is empty when the run does not wrap). Before the window fills, the cells of the
                // negative positions are ones a later row writes before it reads them. Rings side by side in one range (the
                // KV pool): the same two runs hold every window layer's cells.
                const SegKv& c = caches_[(size_t) l];
                if (rings_done) continue;
                rings_done = true;
                uint8_t* base = static_cast<uint8_t*>(c.k);   // the range's first cache
                if (pos < g_.window) {   // (the ring maps only the positions held: cells 0 .. pos - 1)
                    regions.push_back({base, (size_t) pos * c.cs});
                    continue;
                }
                const int64_t w = g_.window, first = ((pos - w) % c.cap + c.cap) % c.cap;
                const int64_t run = std::min(w, c.cap - first);
                regions.push_back({base + (size_t) first * c.cs, (size_t) run * c.cs});
                regions.push_back({base, (size_t) (w - run) * c.cs});
            }
        if (card == 0) {
            st.regions.insert(st.regions.end(), regions.begin(), regions.end());
        } else if (card == 1) {
            st.peer_regions = std::move(regions);
            st.peer_stream = sh_->split->cards[1].stream;
            st.peer_device = m_.device_of(1);
        } else {
            core::RunningState::LaterCard later;
            later.regions = std::move(regions);
            later.stream = sh_->split->cards[(size_t) card].stream;
            later.device = m_.device_of(card);
            st.further.push_back(std::move(later));
        }
    }
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    stale_ = false;
    draft_reset(pos);   // the drafter's rings are not part of a checkpoint: its context starts again here
    return {};
}

size_t Session::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (int l = 0; l < g_.n_layers; ++l)
        if (!g_.swa[(size_t) l]) n += 2 * (size_t) positions * cell_bytes();
    return n;
}

// A global layer's cache is cell-major ([cell][head][dim]): its first `positions` cells are one run.
model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (stale_) return stale();
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "museglimmer: positions past the context"};
    cudaStreamSynchronize(stream_);
    if (!split_sync()) return {model::Status::Error, "museglimmer: a card's stream failed"};
    kv.clear();
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes();
        core::ConversationKv k;
        k.format = cell_format();
        k.page_size = 1;
        k.cells = positions;
        k.heads = s.n_kv;
        k.head_dim = s.hd;
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes();
        const auto down = [&](const void* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(p, (uint8_t*) dev, at, n, row, cs, true);
            });
        };
        k.k.resize_for_overwrite(run);
        k.v.resize_for_overwrite(run);
        const core::OnDevice on(m_.device_of(m_.card_of(l)));   // [split] the cells' card: its pool maps them for it alone
        if (!down(caches_[(size_t) l].k, k.k) || !down(caches_[(size_t) l].v, k.v))
            return {model::Status::Error, "museglimmer: reading a cache back failed"};
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "museglimmer: positions past the context"};
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    cudaStreamSynchronize(stream_);
    draft_reset(positions);
    if (!split_sync()) return {model::Status::Error, "museglimmer: a card's stream failed"};
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes();
        if (i >= kv.size() || kv[i].format != cell_format() || kv[i].cells != positions || kv[i].heads != s.n_kv ||
            kv[i].head_dim != s.hd || kv[i].k.size() < run || kv[i].v.size() < run)
            return {model::Status::Error, "museglimmer: a parked conversation has other caches"};
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes();
        const auto up = [&](void* dev, const core::ConversationBuffer& from) {
            return from.visit(0, run, [&](const uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(const_cast<uint8_t*>(p), (uint8_t*) dev, at, n, row, cs, false);
            });
        };
        const core::OnDevice on(m_.device_of(m_.card_of(l)));
        if (!up(caches_[(size_t) l].k, kv[i].k) || !up(caches_[(size_t) l].v, kv[i].v))
            return {model::Status::Error, "museglimmer: writing a cache back failed"};
        ++i;
    }
    if (g_.hierarchical) m_.hierarchy().rebuild(positions, stream_);
    return {};
}

// ---- the KV pool (model/adapter.hpp, core/pooled_kv.hpp)
model::Result Session::kv_back(int64_t positions) {
    for (int c = 0; c < m_.cut().cards(); ++c) {   // each card's layers from its own pool
        bool refused = false;
        std::string err;
        const core::OnDevice on(m_.device_of(c));
        if (!pooled_[(size_t) c].back(std::min<int64_t>(positions, m_.context()), m_.kv_pool(c), m_.clear_stream(c), refused, err))
            return {refused ? model::Status::Refused : model::Status::Error, "museglimmer: " + err};
    }
    return {};
}

// a slot that holds nothing gives back its rings, logits and window graphs (their memory is counted in the pool's)
void Session::kv_trim(int64_t positions) {
    if (positions <= 0) {
        cudaStreamSynchronize(stream_);
        split_sync();
        graphs_.clear();
        direct_.clear();
        split_graphs_.clear();
        draft_reset(0);   // the drafter's rings go with the fixed region
    }
    for (int c = 0; c < m_.cut().cards(); ++c) {
        const core::OnDevice on(m_.device_of(c));
        pooled_[(size_t) c].trim(positions, m_.kv_pool(c));
    }
}

std::string Session::kv_pool_line() const {
    if (pooled_.empty() || pooled_[0].empty()) return {};
    uint64_t free = 0, budget = 0, backing = 0;
    for (int c = 0; c < m_.cut().cards(); ++c) {
        free += m_.kv_pool(c).pool.free();
        budget += m_.kv_pool(c).pool.budget();
        backing += pooled_[(size_t) c].backing();
    }
    char line[200];
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)", (double) free / 1048576.0,
                  (double) budget / 1048576.0, (long long) pooled_[0].backed(), (double) backing / 1048576.0);
    return line;
}

std::vector<Session::CardKv> Session::kv_by_card() const {
    std::vector<CardKv> v;
    for (int c = 0; c < m_.cut().cards(); ++c) v.push_back({m_.device_of(c), pooled_[(size_t) c].backing()});
    return v;
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    std::vector<CardKv> v;
    for (int c = 0; c < m_.cut().cards(); ++c)
        if (const uint64_t held = m_.kv_pool(c).reservoir.free_bytes()) v.push_back({m_.device_of(c), held});
    return v;
}

}  // namespace xolotl::models::museglimmer
