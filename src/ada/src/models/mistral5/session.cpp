// src/models/mistral5/session.cpp - a Mistral 5 session's buffers, the settling of a window's kept rows, make_session and
// session_bytes.
#include "models/mistral5/session_internal.hpp"

#include "xolotl/core/alloc_granule.hpp"
#include "xolotl/core/device_take.hpp"
#include "xolotl/core/window_sync.hpp"
#include "xolotl/kernels/mx_screen.hpp"
#include "xolotl/kernels/expert_plan.hpp"
#include "xolotl/kernels/iq_kernels.hpp"
#include "xolotl/kernels/logprobs.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/prompt_iq.hpp"

#include <algorithm>

namespace xolotl::models::mistral5 {
namespace bk = xolotl::kernels;

namespace {

size_t q8_bytes(int64_t rows, int64_t K) { return (size_t) rows * (size_t) (K / 32) * 36; }

int64_t proj_width(const Geometry& g) {
    return std::max<int64_t>({(int64_t) g.gdp.conv_cols() + g.gdp.out_cols(), (int64_t) g.n_head * g.head_dim + 2 * g.head_dim,
                              2 * (int64_t) g.n_embd});   // the MTP block's concatenated input too
}

// The forward's scratch of `R` rows through `a` (bytes -> pointer). `context`: the keys an attention row reads at most.
// `batch`: a batch window's (every row on the window kernels, the attention a segment of at most kRows rows at a time);
// otherwise more rows than kRows are a prompt chunk's, whose products have their own planes (prompt.hpp).
template <class A>
void lay_work(Work& w, const Geometry& g, int R, int64_t context, A&& a, bool batch = false) {
    const int64_t E = g.n_embd, P = (int64_t) R * g.n_used;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    w.R = R;
    w.streams = f((int64_t) R * kStreams * E);
    w.xa = f(R * E), w.xr = f(R * E), w.xf = f(R * E), w.upd = f(R * E), w.routed = f(R * E), w.hn = f(R * E);
    // In a prompt the routed experts finish before the mixer starts, and the shared MLP
    // follows it on the same stream. A decode window can run the two streams concurrently.
    const bool chunk = R > kRows && !batch;
    const size_t proj = (size_t) R * proj_width(g) * sizeof(float);
    w.proj = (float*) a(chunk ? std::max(proj, ExpertBufs::hidden_bytes(g, R)) : proj);
    // A block uses either DeltaProduct or sparse attention.
    const int64_t att = (int64_t) R * g.n_head * g.head_dim, idx = (int64_t) R * g.idx_heads * g.idx_dim;
    w.conv = f(std::max((int64_t) R * g.gdp.conv_cols(), chunk ? att : 0));
    w.ab = f((int64_t) R * g.gdp.heads * (1 + g.gdp.n + g.gdp.rec_n()));   // a prompt slice's rows also hold their inner products
    const int64_t out = std::max((int64_t) R * g.gdp.out_cols(), chunk ? idx : 0);
    w.go = f(out), w.gn = f(out);
    w.xln = f(R * E), w.iq = chunk ? w.go : f(idx), w.kw = f((int64_t) R * 16 * ((g.idx_dim + g.idx_heads + 15) / 16));
    w.qf = chunk ? w.gn : f(idx), w.qw = f((int64_t) R * kIdxMaxHeads);
    w.att = chunk ? w.conv : f(att);
    const int64_t wide = std::max<int64_t>({g.n_ff, g.n_ff_exp, (int64_t) g.n_head * g.head_dim, 2 * E});
    const int64_t RW = batch ? R : std::min(R, kRows);   // a window's rows
    w.ffh = f(RW * wide);
    w.xq = a(q8_bytes(RW, wide));
    w.rlog = f((int64_t) R * g.n_expert), w.rw = f(P), w.lat = f((int64_t) R * g.n_latent), w.latn = f((int64_t) R * g.n_latent);
    w.ids = (int32_t*) a((size_t) P * 4);
    w.exq = a(q8_bytes(R, g.n_latent));
    w.ex_ptr = (unsigned long long*) a((size_t) P * 8);
    w.ex_start = (int32_t*) a((size_t) (P + 2) * 4);
    w.ex_ng = (int32_t*) a(4);
    w.ex_dst = (int32_t*) a((size_t) P * 4);
    w.ex_tok = (int32_t*) a((size_t) P * 4);
    if (!chunk) w.ex_scr = a(std::max(bk::native_expert_scratch_bytes(RW * g.n_used, g.n_ff_exp),
                                      bk::exl3_gateless_scratch_bytes(RW * g.n_used, g.n_latent, g.n_ff_exp)));
    w.ex_rows = f(P * g.n_latent);
    // a window's passes are its rows; a prompt slice's as many rows as 64 MiB of scores hold (up to 1,024)
    w.score_cap = std::max<int64_t>((int64_t) std::min(R, kRows) * context, chunk ? (int64_t) 1 << 24 : 0);
    w.pass = batch ? kRows : (int) std::min<int64_t>(R, std::max<int64_t>(kRows, std::min<int64_t>(1024, w.score_cap / g.top_k)));
    // A prompt's attention and expert products run serially. The score buffer can hold the grouped scratch.
    size_t score_bytes = (size_t) w.score_cap * sizeof(float);
    if (chunk) {
        const int entries = std::max(iq::kEntries, kRows * g.n_used);
        score_bytes = std::max(score_bytes, bk::native_expert_scratch_bytes(entries, g.n_ff_exp));
    }
    w.scores = (float*) a(score_bytes);
    if (chunk) w.ex_scr = w.scores;
    w.sel = (int32_t*) a((size_t) (batch ? R : w.pass) * g.top_k * 4);   // a batch window's rows' picks side by side
    w.attn_scr = a(attn_scratch_bytes(batch ? R : std::min(w.pass, kRows), g.n_head, g.top_k, context));   // windows only: a chunk's rows take sdsa_attend_rows
    w.top_scr = a(std::max<size_t>(idx_topk_scratch_bytes(batch ? R : w.pass, g.top_k, context), 256));
    w.io = (int32_t*) a((size_t) 2 * R * 4);
}

// A session's per-position cells, side by side in one range of its KV pool (core::PooledKv::add_cells): each sparse
// attention layer's key/value row and indexer key, then the MTP block's.
std::vector<uint64_t> cell_sizes(const Geometry& g, KvFmt kv, bool mtp) {
    std::vector<uint64_t> per;
    for (int i = 0; i < g.sdsa_layers(); ++i) per.insert(per.end(), {(uint64_t) kv_row_bytes(kv), (uint64_t) kIdxRowBytes});
    if (mtp) per.insert(per.end(), {(uint64_t) kv_row_bytes(KvFmt::Bf16), (uint64_t) kIdxRowBytes});
    return per;
}

// A session's own state, one fixed region of its KV pool (core::PooledKv::add_fixed), backed with its first position: the
// DeltaProduct states and records, its window's logits and final states, its picks, its drafter's own rows.
struct Own {
    float *gs = nullptr, *gs_win = nullptr, *gconv = nullptr, *rec_in = nullptr, *rec_conv = nullptr, *rec_ab = nullptr;
    float *logits = nullptr, *tap = nullptr, *h_last = nullptr;
    int32_t* pick = nullptr;
};

template <class A>
void lay_own(Own& o, const Geometry& g, A&& a) {
    const int64_t E = g.n_embd, cc = g.gdp.conv_cols(), ab = (int64_t) g.gdp.heads * (1 + g.gdp.n);
    const int ng = g.gdp_layers();
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t sf = (int64_t) g.gdp.heads * kGdpV * kGdpK;
    o.gs = f(ng * sf), o.gs_win = f(ng * sf), o.gconv = f((int64_t) ng * (g.gdp.conv - 1) * cc);
    o.rec_in = f((int64_t) ng * kRows * cc), o.rec_conv = f((int64_t) ng * kRows * cc), o.rec_ab = f((int64_t) ng * kRows * ab);
    o.logits = f((int64_t) kRows * g.n_vocab);
    o.tap = f(kRows * E), o.h_last = f(E);
    o.pick = (int32_t*) a(4 * 32);
}

// A bump allocator over a region (null: counting only), 256-byte aligned pieces.
struct Bump {
    uint8_t* base = nullptr;
    uint64_t at = 0;
    void* operator()(size_t bytes) {
        alignas(16) static uint8_t mark[16];
        void* p = base ? (void*) (base + at) : (void*) mark;
        at += (std::max<size_t>(bytes, 16) + 255) & ~(size_t) 255;
        return p;
    }
};

// The MTP chain's scratch (one row), shared by the sessions.
template <class A>
void lay_drafts(Drafts& d, const Geometry& g, int64_t context, A&& a) {
    lay_work(d.w, g, 1, context, a);
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t E = g.n_embd;
    d.hin = f(E), d.cat = f(2 * E), d.x = f(E), d.res = f(E), d.logits = f(g.n_vocab);
    d.lp_scr = f((int64_t) bk::row_logprobs_scratch_floats(1, g.n_vocab));
    d.screen = a(bk::mx_screen_scratch_bytes(g.n_vocab));
}
// ... and each session's own: its chain's positions and tokens, its picks' log probabilities.
template <class A>
void lay_draft_own(Drafts& d, A&& a) {
    d.lp = (float*) a((size_t) kMaxDrafts * bk::kLogprobStride * 4);
    d.io = (int32_t*) a((2 * kMaxDrafts + 1) * 4);   // positions [kMaxDrafts], the anchor, the drafts [kMaxDrafts]
}
// The bytes of a session's fixed region.
uint64_t fixed_bytes(const Geometry& g, bool mtp) {
    Bump b;
    Own o;
    lay_own(o, g, b);
    if (mtp) {
        Drafts d;
        lay_draft_own(d, b);
    }
    return b.at;
}

size_t lp_floats(const Geometry& g) {
    return bk::row_logprobs_scratch_floats(kRows, g.n_vocab) + (size_t) kRows * bk::kLogprobStride;
}

}  // namespace

bool work_layout(Work& w, const Geometry& g, int R, int64_t context, std::vector<void*>* bufs, uint64_t* bytes) {
    bool ok = true;
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    lay_work(w, g, R, context, [&](size_t b) -> void* {
        if (!bufs) {
            sum += core::cuda_malloc_bytes(std::max<size_t>(b, 16));
            return mark;
        }
        return core::device_take(*bufs, b, ok);
    });
    if (bytes) *bytes = sum;
    // PromptPath::alloc_all distinguishes a recoverable allocation failure from other CUDA errors.
    return ok;
}

uint64_t cell_bytes(const Geometry& g, KvFmt kv, bool mtp) {
    uint64_t sum = 0;
    for (const uint64_t b : cell_sizes(g, kv, mtp)) sum += (b + 15) / 16 * 16;
    return sum;
}

uint64_t slot_bytes(const Geometry& g, bool mtp) {
    return fixed_bytes(g, mtp) + (64ull << 20);   // and its windows' graphs
}

// The batched drafter's rows (BatchScratch::dr), `rows` at most.
template <class A>
void lay_batch_drafts(BatchScratch& b, const Geometry& g, int rows, A&& a) {
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t E = g.n_embd;
    b.dr.io = (int32_t*) a((size_t) (2 * kMaxDrafts + 1) * rows * 4);
    b.dr.hin = f(rows * E), b.dr.cat = f(rows * 2 * E), b.dr.x = f(rows * E), b.dr.res = f(rows * E);
    b.dr.lp = f((int64_t) kMaxDrafts * rows * bk::kLogprobStride);
    b.dr.lp_scr = f((int64_t) bk::row_logprobs_scratch_floats(rows, g.n_vocab));
}

// The batch's row tables: each sparse attention layer's (and the MTP block's) cache of every row.
template <class A>
void lay_row_kv(BatchScratch& b, const Geometry& g, A&& a) {
    b.row_kv = (const uint8_t**) a((size_t) (g.sdsa_layers() + 1) * kBatchCap * sizeof(void*));
    b.gseg = (GdpSeg*) a((size_t) bk::kWindowSegsMax * sizeof(GdpSeg));
    b.draw_ids = (uint64_t*) a((size_t) 2 * kBatchCap * sizeof(uint64_t));
    b.picks = (int32_t*) a((size_t) kBatchCap * sizeof(int32_t));
}

uint64_t batch_bytes(const Geometry& g, int rows, int64_t context) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Work w;
    lay_work(w, g, kRows, context, count);   // a session window's
    Drafts d;
    lay_drafts(d, g, context, count);
    count(lp_floats(g) * 4);
    if (rows > 0) {
        lay_work(w, g, rows, context, count, true);
        count((size_t) rows * g.n_vocab * 4);
        BatchScratch b;
        lay_batch_drafts(b, g, rows, count);
        lay_row_kv(b, g, count);
    }
    return sum + PromptPath::bytes(g, context) + (rows > 0 ? 256ull << 20 : 0);   // and the batch windows' graphs
}

BatchScratch::~BatchScratch() {
    for (cudaEvent_t& e : stage_ev)
        if (e) cudaEventDestroy(e);
    shared.graphs.clear();
    for (void* p : bufs) cudaFree(p);
    if (io_h) cudaFreeHost(io_h);
    if (dr.io_h) cudaFreeHost(dr.io_h);
    if (row_kv_h) cudaFreeHost(row_kv_h);
    if (gseg_h) cudaFreeHost(gseg_h);
    if (picks_h) cudaFreeHost(picks_h);
}

bool batch_init(BatchScratch& b, const Geometry& g, int rows, int64_t context, int slots, bool mtp, std::string& err) {
    b.shared.set_slots(slots);
    bool ok = true;
    const auto a = [&](size_t n) { return core::device_take(b.bufs, n, ok); };
    lay_work(b.solo, g, kRows, context, a);
    if (mtp) lay_drafts(b.draft, g, context, a);
    b.lp = (float*) a(lp_floats(g) * 4);
    if (ok && rows > 0) {
        lay_work(b.w, g, rows, context, a, true);
        b.logits = (float*) a((size_t) rows * g.n_vocab * 4);
        if (mtp) lay_batch_drafts(b, g, rows, a);
        lay_row_kv(b, g, a);
    }
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the sessions' shared scratch";
        return false;
    }
    if (rows <= 0) return true;
    for (cudaEvent_t& e : b.stage_ev)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create an event";
            return false;
        }
    if (cudaHostAlloc((void**) &b.io_h, (size_t) kStage * 2 * rows * 4, cudaHostAllocDefault) != cudaSuccess) {
        b.io_h = nullptr;
        err = "cannot pin the batch window's staging";
        return false;
    }
    if (cudaHostAlloc((void**) &b.gseg_h, (size_t) kStage * bk::kWindowSegsMax * sizeof(GdpSeg), cudaHostAllocDefault) != cudaSuccess) {
        b.gseg_h = nullptr;
        err = "cannot pin the batch's segment tables";
        return false;
    }
    if (cudaHostAlloc((void**) &b.row_kv_h, (size_t) kStage * (g.sdsa_layers() + 1) * kBatchCap * sizeof(void*), cudaHostAllocDefault) !=
        cudaSuccess) {
        b.row_kv_h = nullptr;
        err = "cannot pin the batch's row tables";
        return false;
    }
    if (cudaHostAlloc((void**) &b.picks_h, (size_t) kBatchCap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        b.picks_h = nullptr;
        err = "cannot pin the batch's picks";
        return false;
    }
    if (mtp && cudaHostAlloc((void**) &b.dr.io_h, (size_t) (2 * kMaxDrafts + 1) * rows * 4, cudaHostAllocDefault) != cudaSuccess) {
        b.dr.io_h = nullptr;
        err = "cannot pin the batched drafter's staging";
        return false;
    }
    return true;
}

// The sessions' one stream, the prompt path and the batch window's scratch.
bool Mistral5Model::shared_init(std::string& err) {
    int prio_least = 0, prio_greatest = 0;
    cudaDeviceGetStreamPriorityRange(&prio_least, &prio_greatest);
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithPriority(&side_, cudaStreamNonBlocking, prio_greatest) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    if (cudaEventCreateWithFlags(&fork_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&join_ev_, cudaEventDisableTiming) != cudaSuccess) {
        err = "cannot create an event";
        return false;
    }
    prompt_ = std::make_unique<PromptPath>(*this);
    if (!prompt_->init(err)) return false;
    batch_ = std::make_unique<BatchScratch>();
    return batch_init(*batch_, geo(), batch_rows_, ctx_, slots_, mtp_, err);
}

Session::~Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    if (backed_ > 0) pk_.trim(0, m_.kv_pool());
    for (cudaEvent_t& e : stage_ev_)
        if (e) cudaEventDestroy(e);
    graphs_.clear();
    ds_.graphs.clear();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(bufs_, bytes, ok); }

bool Session::init(std::string& err) {
    stream_ = m_.stream();   // every session's: a slot's work never runs beside another's on the shared buffers
    side_ = m_.side(), fork_ev_ = m_.fork_ev(), join_ev_ = m_.join_ev();
    for (cudaEvent_t& e : stage_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create an event";
            return false;
        }
    w_ = m_.batch().solo;
    // the cells: every cache's of a position side by side in one range of the pool, backed as the conversation grows
    const bool mtp = m_.mtp() != nullptr;
    std::vector<void*> at;
    cs_ = pk_.add_cells(cell_sizes(g_, m_.kv_fmt(), mtp), m_.context(), at, err);
    if (cs_ == 0) return false;
    cells_ = (uint8_t*) *std::min_element(at.begin(), at.end());
    caches_.assign((size_t) g_.sdsa_layers(), SdsaCache{});
    for (size_t i = 0; i < caches_.size(); ++i)
        caches_[i] = SdsaCache{(uint8_t*) at[2 * i], (uint8_t*) at[2 * i + 1], m_.kv_fmt(), cs_};
    if (mtp) mtp_cache_ = SdsaCache{(uint8_t*) at[2 * caches_.size()], (uint8_t*) at[2 * caches_.size() + 1], KvFmt::Bf16, cs_};
    // the state: one fixed region, backed with the first position (its pages zeroed; settle(0) clears the states)
    uint8_t* fixed = (uint8_t*) pk_.add_fixed(fixed_bytes(g_, mtp), err);
    if (!fixed) return false;
    Bump b{fixed, 0};
    Own o;
    lay_own(o, g_, b);
    if (mtp) {
        const Drafts& d = m_.batch().draft;
        ds_.w = d.w, ds_.hin = d.hin, ds_.cat = d.cat, ds_.x = d.x, ds_.res = d.res, ds_.logits = d.logits, ds_.lp_scr = d.lp_scr, ds_.screen = d.screen;
        lay_draft_own(ds_, b);
    }
    gs_ = o.gs, gs_win_ = o.gs_win, gconv_ = o.gconv, rec_in_ = o.rec_in, rec_conv_ = o.rec_conv, rec_ab_ = o.rec_ab;
    gs_floats_ = (size_t) g_.gdp_layers() * g_.gdp.heads * kGdpV * kGdpK;
    logits_ = o.logits, lp_ = m_.batch().lp, tap_ = o.tap, h_last_ = o.h_last, pick_ = o.pick;
    void* h = nullptr;
    if (cudaHostAlloc(&h, (size_t) kStage * 2 * kRows * 4 + 32 * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "cannot pin the staging";
        return false;
    }
    pinned_.push_back(h);
    io_h_ = (int32_t*) h;
    pick_h_ = io_h_ + (size_t) kStage * 2 * kRows;
    if (m_.mtp()) {
        if (cudaHostAlloc(&h, 64 * 4 + (size_t) kMaxDrafts * bk::kLogprobStride * 4, cudaHostAllocDefault) != cudaSuccess) {
            err = "cannot pin the drafter's staging";
            return false;
        }
        pinned_.push_back(h);
        ds_.io_h = (int32_t*) h;
        ds_.lp_h = (float*) h + 64;
    }
    draws_.init(g_.n_vocab, [this](size_t bytes) {
        bool k = true;
        return alloc(bytes, k);
    });
    prompt_ = &m_.prompt();
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the session's setup failed";
        return false;
    }
    return true;
}

int64_t Session::keys_of(int64_t last) const {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return std::min<int64_t>(k, m_.context());
}

// The last window's first `kept` rows (its position says how many) into the kept DeltaProduct states, and the MTP
// block's caches of the positions whose next token is now known.
bool Session::settle(int64_t pos, std::string& err) {
    if (pos == 0) {   // a new conversation
        win_rows_ = 0;
        mtp_next_ = 0;
        cudaMemsetAsync(gs_, 0, gs_floats_ * 4, stream_);
        cudaMemsetAsync(gconv_, 0, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4, stream_);
        return true;
    }
    if (win_rows_ == 0) {
        if (pos != win_pos_) {
            err = "position " + std::to_string((long long) pos) + " is not where the conversation stands (" +
                  std::to_string((long long) win_pos_) + ")";
            return false;
        }
        return true;
    }
    const int64_t kept = pos - win_pos_;
    if (kept < 1 || kept > win_rows_) {
        err = "position " + std::to_string((long long) pos) + " is not reachable from the last window";
        return false;
    }
    const int n = (int) kept;
    m_.experts()->settle_rows(win_row0_, n);
    const GdpShape& gs = g_.gdp;
    const int64_t cc = gs.conv_cols(), abw = (int64_t) gs.heads * (1 + gs.n);
    const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
    if (n == win_rows_) {
        cudaMemcpyAsync(gs_, gs_win_, gs_floats_ * 4, cudaMemcpyDeviceToDevice, stream_);
    } else {
        for (const BlockWeights& b : m_.blocks())
            if (b.b.kind == Kind::Gdp)
                gdp_scan(rec_conv_ + (size_t) b.state * kRows * cc, rec_ab_ + (size_t) b.state * kRows * abw, abw,
                         gs_ + (size_t) b.state * sf, gs_ + (size_t) b.state * sf, n, gs, nullptr, stream_);
    }
    gdp_conv_commit(rec_in_, cc, (int64_t) kRows * cc, gconv_, g_.gdp_layers(), n, gs, stream_);
    if (m_.mtp()) {
        // the rows whose next token is known: the row before the window (h_last_) and the kept rows but the last
        const int64_t from = std::max(mtp_next_, win_pos_ - 1), to = win_pos_ + n - 1;   // [from, to)
        if (from < to) {
            std::vector<int32_t> next;
            for (int64_t i = from; i < to; ++i) next.push_back(win_tok_[(size_t) (i + 1 - win_pos_)]);
            const float* h = tap_ + (size_t) (from - win_pos_) * g_.n_embd;
            if (from == win_pos_ - 1) {   // the row before the window first: its state is h_last_
                cudaMemcpyAsync(ds_.w.hn, h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
                if (!mtp_history(w_, from, 1, next.data(), ds_.w.hn, err)) return false;
                if (to - from > 1 && !mtp_history(w_, from + 1, (int) (to - from - 1), next.data() + 1, tap_, err)) return false;
            } else if (!mtp_history(w_, from, (int) (to - from), next.data(), h, err)) {
                return false;
            }
        }
        cudaMemcpyAsync(h_last_, tap_ + (size_t) (n - 1) * g_.n_embd, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
        mtp_next_ = to;
    }
    win_pos_ = pos;
    win_rows_ = 0;
    return true;
}

std::unique_ptr<model::ModelSession> make_session(Mistral5Model& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace xolotl::models::mistral5
