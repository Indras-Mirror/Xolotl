// src/models/museglimmer/session.cpp - a Muse Glimmer session's setup: the forward scratch its sessions share, the session's
// own buffers, and make_session.
#include "models/museglimmer/session_internal.hpp"
#include "xolotl/core/alloc_granule.hpp"

namespace xolotl::models::museglimmer {

Shared::~Shared() {
    if (draft_done) cudaEventDestroy(draft_done);
    for (void* p : bufs) cudaFree(p);
}

namespace {

// The forward's scratch of `R` rows, one allocation each through `a` (bytes -> pointer, null once one failed): what
// Shared::init allocates and what attach_bytes counts. `blog`: the batch windows' logits; `head`: the head's rows (a split's
// later card runs no head).
template <class A>
void lay_shared(Shared& s, const Geometry& g, int64_t R, bool blog, A&& a, bool head = true, bool drafter = false) {
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, QG = 2 * qd + 2 * (int64_t) g.n_kv * g.hd;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    s.x = f(R * E), s.tmp = f(R * E), s.mlp = f(R * E), s.xn = f(R * E);
    s.qg = f(R * QG), s.qp = f(R * qd);
    s.act = a((size_t) std::max<int64_t>(R, kRows) * std::max<int64_t>(E, qd) * 2);
    s.act_h = a((size_t) std::max<int64_t>(R, kRows) * g.n_ff * 2);
    s.attn_scr = f((int64_t) attn_scratch_floats(kRows, g.n_head, g.hd));   // (attn_rows' groups)
    s.hraw = head ? f(R * g.vocab_rows()) : nullptr;
    s.blog = blog ? f(R * g.n_vocab) : nullptr;
    s.io = (int32_t*) a(2 * R * 4);
    s.tree = (int32_t*) a((size_t) kRows * (kTreeSlots + 1) * 4);
    if (head && drafter && g.draft.layers > 0) lay_draft(s.draft, g, R, a);   // (the drafter runs on the main card)
    window_workspace(g, s.ws.partial_floats, s.ws.tickets_n);
    const int64_t groups = (R + wg::kRows - 1) / wg::kRows;   // a call's groups each take their own part
    s.ws.partial_floats *= (size_t) groups;
    s.ws.tickets_n *= (size_t) groups;
    if (s.ws.partial_floats) s.ws.partial = f((int64_t) s.ws.partial_floats);
    if (s.ws.tickets_n) {
        s.ws.tickets = (int32_t*) a(s.ws.tickets_n * 4);
    }
}

// A session's own buffers beside the pool: the picks and the logprobs' rows; with a drafter, its drafts (its rings are in
// the session's fixed region of the pool).
template <class A>
void lay_own(int32_t*& pick, float*& lp, DraftState* ds, const Geometry& g, A&& a) {
    pick = (int32_t*) a(4 * 32);
    lp = (float*) a((bk::row_logprobs_scratch_floats(kRows, g.n_vocab) + (size_t) kRows * bk::kLogprobStride) * 4);
    const DraftGeometry& d = g.draft;
    if (!ds || d.layers == 0) return;
    ds->cells = draft_ring_cells(d);
    ds->anchor = (int32_t*) a(4);
    ds->ids = (int32_t*) a(kRows * 4);
    ds->conf = (float*) a(kRows * 4);
    ds->tree = (bk::DraftTree*) a(sizeof(bk::DraftTree));
    ds->tree_scale = (float*) a(2 * kTreeNodes * 4);
}

}  // namespace

uint64_t attach_bytes(const Pack& pack, int64_t, KvType, int sessions, bool drafter) {
    const Geometry& g = pack.geo;
    const bool use_draft = drafter && g.draft.layers > 0;
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    {
        Shared s;
        lay_shared(s, g, window_rows(sessions), sessions > 1, count, true, use_draft);
        if (sessions > 1) lay_shared(s, g, kRows, false, count, true, use_draft);   // the side scratch
    }
    sum += core::cuda_malloc_bytes(PromptPath::bytes(g, use_draft));
    if (g.native) {
        int device = 0;
        cudaGetDevice(&device);
        sum += core::cuda_malloc_bytes(prefill::mmq::Context::fixup_bytes(device)) + core::cuda_malloc_bytes(4100);
    }
    int32_t* pick = nullptr;
    float* lp = nullptr;
    DraftState ds;
    for (int i = 0; i < std::max(sessions, 1); ++i) lay_own(pick, lp, use_draft ? &ds : nullptr, g, count);
    return sum;
}

uint64_t later_card_bytes(const Geometry& g, int sessions, bool drafter) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Shared s;
    lay_shared(s, g, window_rows(sessions), false, count, false, false);
    return sum + core::cuda_malloc_bytes(PromptPath::bytes(g, drafter && g.draft.layers > 0));
}

bool Shared::init(const MuseGlimmerModel& m, int rows, bool main, std::string& err, bool head) {
    R = rows;
    bool ok = true;
    auto a = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 256)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bufs.push_back(p);
        return p;
    };
    lay_shared(*this, m.geo(), R, main && m.sessions() > 1, a, head, m.has_drafter());
    if (ok && ws.tickets_n && cudaMemset(ws.tickets, 0, ws.tickets_n * 4) != cudaSuccess) ok = false;
    if (ok && m.has_drafter() && cudaEventCreateWithFlags(&draft_done, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the forward's scratch";
        return false;
    }
    if (!main) return true;
    if (!prompt.init(m, err)) return false;
    if (m.sessions() > 1) {   // a slot's short prompt chunk beside the batch windows
        side = std::make_unique<Shared>();
        if (!side->init(m, kRows, false, err)) return false;
    }
    return true;
}

Session::~Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    split_sync();
    graphs_.clear();
    split_graphs_.clear();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
    for (cudaEvent_t e : stage_ev_)
        if (e) cudaEventDestroy(e);
    if (stream_) cudaStreamDestroy(stream_);
}

bool Session::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    bool ok = true;
    caches_.assign((size_t) g_.n_layers, SegKv{});
    // the caches come from the KV pool as the conversation grows: the global layers' cells side by side in one range of
    // the context, the window layers' rings side by side in one range of the ring; the logits are a fixed region, mapped
    // while the session holds a conversation. On a split each card's layers from its own pool.
    pooled_.clear();
    pooled_.resize((size_t) m_.cut().cards());
    uint8_t* fixed = (uint8_t*) pooled_[0].add_fixed(pool_fixed_bytes(g_, m_.has_drafter()), err);
    if (!fixed) return false;
    for (int card = 0; card < m_.cut().cards(); ++card) {
        const core::OnDevice on(m_.device_of(card));
        core::PooledKv& pooled = pooled_[(size_t) card];
        std::vector<void*> full_at, ring_at;
        int64_t full_cs = 0, ring_cs = 0, ring_cap = 0;
        {
            std::vector<uint64_t> full, ring;
            pool_cells(g_, m_.kv_type(), full, ring, ring_cap, m_.cut().begin(card), m_.cut().end(card));
            if (!full.empty() && (full_cs = pooled.add_cells(full, m_.context(), full_at, err)) == 0) return false;
            if (!ring.empty() && (ring_cs = pooled.add_cells(ring, ring_cap, ring_at, err)) == 0) return false;
        }
        size_t full_next = 0, ring_next = 0;
        for (int l = m_.cut().begin(card); l < m_.cut().end(card); ++l) {
            SegKv& c = caches_[(size_t) l];
            if (g_.swa[(size_t) l]) {
                c.cap = ring_cap;
                c.k = ring_at[ring_next++];
                c.v = ring_at[ring_next++];
                c.cs = c.vcs = ring_cs;
            } else {
                c.cap = m_.context();
                if (g_.hierarchical) {
                    const int step = zha::summary_step(g_.n_kv);
                    auto* ks = static_cast<uint8_t*>(full_at.front()) + full_next * step * zha::chunk;
                    const auto& a = m_.hierarchy().bind(l, ks, ks + step * zha::chunk, (int) full_cs);
                    c.k = a.k, c.v = a.v, c.cs = c.vcs = a.stride;
                    full_next += 2;
                } else {
                    c.k = full_at[full_next++];
                    c.v = full_at[full_next++];
                    c.cs = c.vcs = full_cs;
                }
            }
        }
        pooled.set_unmapped(kSessionGraphs);   // what a running slot takes from the pool at least, its window graphs counted in it
    }
    logits_ = (float*) fixed;
    m_.set_least(pooled_[0].least_backing());
    if (m_.has_drafter()) ds_ = std::make_unique<DraftState>();
    lay_own(pick_, lp_, ds_.get(), g_, [&](size_t bytes) { return alloc(bytes, ok); });
    if (ds_ && ok &&
        (cudaStreamCreateWithFlags(&ds_->tree_stream, cudaStreamNonBlocking) != cudaSuccess ||
         cudaEventCreateWithFlags(&ds_->tree_go, cudaEventDisableTiming) != cudaSuccess ||
         cudaEventCreateWithFlags(&ds_->tree_done, cudaEventDisableTiming) != cudaSuccess))
        ok = false;
    if (ds_ && ok) {
        float sc[2 * kTreeNodes];
        std::fill(sc, sc + 2 * kTreeNodes, 1.0f / kTreeTemp);
        if (cudaMemcpy(ds_->tree_scale, sc, sizeof sc, cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
    }
    if (ds_ && ok) {   // the rings in the fixed region (new pages come cleared); the drafts' and the commits' pinned staging
        pool_draft_rings(g_, fixed, ds_->dk, ds_->dv);
        for (auto [p, n] : {std::pair<void**, size_t>{(void**) &ds_->ids_h, kRows * 4}, {(void**) &ds_->conf_h, kRows * 4},
                            {(void**) &ds_->tok_h, kRows * 4}, {(void**) &ds_->pos_h, kRows * 12}, {(void**) &ds_->cpos_h, kBatchRows * 12},
                            {(void**) &ds_->tree_h, sizeof(bk::DraftTree)}}) {
            if (ok && cudaMallocHost(p, n) != cudaSuccess) ok = false;
            else if (ok) pinned_.push_back(*p);
        }
    }
    draws_.init((int) g_.n_vocab, [this](size_t bytes) {
        bool took = true;
        void* p = alloc(bytes, took);
        if (!took) cudaGetLastError();
        return p;
    });
    if (ok && cudaMallocHost((void**) &pick_h_, 4 * 32) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(pick_h_);
    if (ok && cudaMallocHost((void**) &io_h_, (size_t) kStage * 2 * kBatchRows * 4) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(io_h_);
    if (ok && ds_ && cudaMallocHost((void**) &tree_h_, (size_t) kRows * (kTreeSlots + 1) * 4) != cudaSuccess) ok = false;
    else if (ok && ds_) pinned_.push_back(tree_h_);
    for (cudaEvent_t& e : stage_ev_)
        if (ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the session";
        return false;
    }
    sh_ = std::static_pointer_cast<Shared>(m_.shared().lock());
    if (!sh_) {
        sh_ = std::make_shared<Shared>();
        if (!sh_->init(m_, m_.window_rows(), true, err)) return false;
        sh_->batch.set_slots(m_.sessions());
        m_.shared() = sh_;
    }
    x_ = sh_.get();
    return !m_.cut().split() || split_init(err);
}

std::unique_ptr<model::ModelSession> make_session(MuseGlimmerModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace xolotl::models::museglimmer
