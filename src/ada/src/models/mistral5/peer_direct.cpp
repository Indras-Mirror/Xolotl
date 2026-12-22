// src/models/mistral5/peer_direct.cpp - see peer_direct.hpp.
#include "models/mistral5/peer_direct.hpp"

#include "xolotl/core/on_device.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/core/shared_vram.hpp"
#include "xolotl/core/tier_policy.hpp"
#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/kernels/expert_plan.hpp"
#include "xolotl/kernels/iq_kernels.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/log.hpp"
#include "xolotl/platform/compiler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace xolotl::models::mistral5 {
namespace bk = xolotl::kernels;

struct PeerDirect::Impl {
    // one peer card: its words and buffers (per layer where a window's choices and rows differ), its stream, and one graph
    // of its chain per window shape
    struct Side {
        int dev = -1;
        cudaStream_t stream = nullptr;
        unsigned long long *go = nullptr, *last = nullptr, *tab = nullptr, *ptr = nullptr;
        int32_t *ids = nullptr, *start = nullptr, *ng = nullptr, *dst = nullptr, *tok = nullptr;
        float *lat = nullptr, *out = nullptr;
        uint8_t *exq = nullptr, *scr = nullptr;
        unsigned* arrive = nullptr;
        volatile int32_t* lost = nullptr;   // the mapped word, as this card sees it
        bk::Exl3ExpertDesc* desc = nullptr;   // [n_moe][n_expert] of a pack with EXL3 experts
        // cards without peer access: what the main card stores (go, ids, lat) lies in a piece of this card it reaches
        std::unique_ptr<core::SharedVram> in;
        std::vector<void*> bufs;
        std::vector<int> layers;
        struct Exec {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            uint64_t used = 0;   // the launch count when last launched
        };
        std::map<int, Exec> graphs;   // by rows, at most kMaxGraphs
        uint64_t tick = 0;
    };
    // A chain's graph is built the first time its row count runs and the least recently used one goes at the cap: a graph
    // of a chain costs a few MiB of its card (logged at the first), and batch windows take any row count up to kPeerRows.
    static constexpr size_t kMaxGraphs = 12;
    int n_moe = 0, E = 0, k = 0, LT = 0, main_dev = 0;
    const Pack* pack = nullptr;
    unsigned long long *done = nullptr, *sent = nullptr;
    unsigned* arrive = nullptr;
    float* rows = nullptr;
    uint8_t* has = nullptr;
    int32_t* lost_h = nullptr;               // mapped host word
    volatile int32_t* lost = nullptr;        // as the main card sees it
    std::unique_ptr<core::SharedVram> back;  // ... and what the second card stores here (done, rows) in one of the main card
    bool mixed = false;                      // MXFP4 and EXL3 experts: a table each, tab [2][n_moe][n_expert]
    std::vector<uint8_t> x3;                 // [n_moe][n_expert] an EXL3 expert
    std::vector<void*> bufs;
    uint8_t* h_has = nullptr;                // pinned staging of the tables
    unsigned long long* h_ptab = nullptr;
    std::vector<uint8_t> cur_has;            // the tables as set
    std::vector<unsigned long long> cur_ptab;
    bool dirty = true;
    std::vector<Side> sides;
    // the thread that queues the chains of a window: one request at a time
    std::thread th;
    std::atomic<int> req{0};
    std::atomic<bool> quit{false}, sleeping{false}, bad{false};
    std::mutex mu;
    std::condition_variable cv;
    std::string launch_err;

    ~Impl() {
        if (th.joinable()) {
            quit.store(true);
            {
                std::lock_guard<std::mutex> lk(mu);
                cv.notify_all();
            }
            th.join();
        }
        for (Side& s : sides) {
            if (s.dev < 0) continue;
            core::OnDevice on(s.dev);
            if (s.stream) cudaStreamSynchronize(s.stream);
            for (auto& [n, e] : s.graphs) {
                if (e.exec) cudaGraphExecDestroy(e.exec);
                if (e.graph) cudaGraphDestroy(e.graph);
            }
            s.graphs.clear();
            for (void* b : s.bufs) cudaFree(b);
            if (s.stream) cudaStreamDestroy(s.stream);
        }
        for (void* b : bufs) cudaFree(b);
        if (h_has) cudaFreeHost(h_has);
        if (h_ptab) cudaFreeHost(h_ptab);
        if (lost_h) cudaFreeHost(lost_h);
        (void) cudaGetLastError();
    }

    template <class T>
    bool take(std::vector<void*>& from, T*& p, size_t n, std::string& err) {
        void* v = nullptr;
        if (cudaMalloc(&v, std::max<size_t>(n * sizeof(T), 16)) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "no room for the peer exchange's buffers";
            return false;
        }
        from.push_back(v);
        p = static_cast<T*>(v);
        return true;
    }

    // `p` of a shared piece as the card that does not own it addresses it
    template <class T>
    static T* seen(const std::unique_ptr<core::SharedVram>& v, T* p, bool other) {
        return v && other ? (T*) (v->other + ((uint8_t*) p - v->own)) : p;
    }

    PeerLink link(int l) const {
        const Side& s = sides[(size_t) side_of(l)];
        PeerLink x;
        x.go = seen(s.in, s.go, true) + (size_t) l * kPeerFlagStride;
        x.ids = seen(s.in, s.ids, true) + (size_t) l * kPeerPairs;
        x.lat = seen(s.in, s.lat, true) + (size_t) l * kPeerRows * LT;
        x.sent = sent + l;
        x.arrive = arrive;
        x.done = done + (size_t) l * kPeerFlagStride;
        x.rows = rows;
        x.has = has + (size_t) l * E;
        x.lost = lost;
        return x;
    }

    int side_of(int l) const {
        for (size_t i = 0; i < sides.size(); ++i)
            if (std::binary_search(sides[i].layers.begin(), sides[i].layers.end(), l)) return (int) i;
        return 0;
    }

    PeerChain chain_of(const Side& s, int l, bool live) const {
        PeerChain c;
        c.go = s.go + (size_t) l * kPeerFlagStride;
        c.last = s.last + l;
        c.done = seen(back, done, true) + (size_t) l * kPeerFlagStride;
        c.behind = back ? (const unsigned*) seen(back, rows, true) : nullptr;
        c.lost = s.lost;
        c.layer = l;
        c.live = live ? 1 : 0;
        return c;
    }

    // On the peer's device: its chain for `n` rows on its stream (live: with the waits and stores; else only the launches,
    // which load every kernel before any of them spins).
    bool enqueue(Side& s, int n, bool live, std::string& err) {
        const int pairs = n * k;
        bk::PdlScope plain(false);
        const bool dep = bk::native_grouped_set_dependents(false);
        try {
            for (int l : s.layers) {
                const PeerChain c = chain_of(s, l, live);
                peer_take(c, s.stream);
                // the quantizer the host path's peer uses (its division is the IEEE one; native_quantize_q8_1's is fast-math, which
                // rounds a few values of the row the other way): the rows are then bit for bit the host path's
                bk::quantize_q8_1_rows(s.lat + (size_t) l * kPeerRows * LT, n, LT, s.exq, s.stream);
                const Geometry& g = pack->geo;
                const bk::NativeExpertLayout& L = pack->experts[(size_t) l].layout;
                const int64_t groups = std::min(pairs, E), side_by_side = std::min<int64_t>(pairs, core::policy::peer_groups(n));
                if (back) {
                    float* const to = seen(back, rows, true);
                    for (const bool exl3 : {false, true}) {
                        if (exl3 && !mixed) break;
                        const int32_t* const ids = s.ids + (size_t) l * kPeerPairs;
                        bk::moe_plan(ids, n, k, E, s.tab + (exl3 ? (size_t) n_moe * E : 0) + (size_t) l * E, s.ptr, s.start, s.ng, s.dst, s.tok, s.stream);
                        if (exl3)
                            bk::exl3_gateless_grouped(LT, g.n_ff_exp, g.clamp, s.desc + (size_t) l * E, ids, s.ptr, s.start, s.ng, s.dst, s.tok, groups,
                                                      pairs, s.lat + (size_t) l * kPeerRows * LT, s.scr, s.out, s.stream);
                        else
                            bk::native_expert_grouped(L, s.ptr, s.start, s.ng, s.dst, s.tok, groups, pairs, s.exq, s.scr, s.out, s.stream, side_by_side);
                        peer_rows(c, s.out, s.start, s.ng, s.dst, pairs, to, LT, s.stream);
                    }
                    peer_done(c, s.stream);
                    continue;
                }
                bk::moe_plan(s.ids + (size_t) l * kPeerPairs, n, k, E, s.tab + (size_t) l * E, s.ptr, s.start, s.ng, s.dst, s.tok,
                             s.stream);
                bk::native_expert_grouped(L, s.ptr, s.start, s.ng, s.dst, s.tok, groups, pairs, s.exq, s.scr, s.out, s.stream, side_by_side);
                peer_return(c, s.out, rows, (size_t) pairs * LT * sizeof(float), main_dev, s.dev, s.stream);
            }
        } catch (const std::exception& e) {
            bk::native_grouped_set_dependents(dep);
            err = std::string("mistral5 peer exchange: ") + e.what();
            return false;
        }
        bk::native_grouped_set_dependents(dep);
        if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
            err = std::string("mistral5 peer exchange: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    // The chain's kernels for `n` rows launched once over an empty plan (no waits, no stores): their modules load before any chain
    // waits beside them.
    bool warm(Side& s, int n, std::string& err) {
        core::OnDevice on(s.dev);
        if (!enqueue(s, n, false, err)) return false;
        if (const cudaError_t ce = cudaStreamSynchronize(s.stream); ce != cudaSuccess) {
            err = std::string("mistral5 peer exchange: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    bool build(Side& s, int n, std::string& err) {
        core::OnDevice on(s.dev);
        size_t free0 = 0, free1 = 0, total = 0;
        cudaMemGetInfo(&free0, &total);
        if (const cudaError_t ce = cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal); ce != cudaSuccess) {
            err = std::string("mistral5 peer exchange: capture: ") + cudaGetErrorString(ce);
            return false;
        }
        const bool ok = enqueue(s, n, true, err);
        Side::Exec e;
        cudaError_t ce = cudaStreamEndCapture(s.stream, &e.graph);
        if (ce == cudaSuccess && ok) ce = cudaGraphInstantiate(&e.exec, e.graph, nullptr, nullptr, 0);
        // uploaded now, so that a launch never has anything left to set up beside a chain that waits
        if (ce == cudaSuccess && ok) ce = cudaGraphUpload(e.exec, s.stream);
        if (ce == cudaSuccess && ok) ce = cudaStreamSynchronize(s.stream);
        if (!ok || ce != cudaSuccess) {
            if (ok) err = std::string("mistral5 peer exchange: graph: ") + cudaGetErrorString(ce);
            if (e.exec) cudaGraphExecDestroy(e.exec);
            if (e.graph) cudaGraphDestroy(e.graph);
            return false;
        }
        cudaMemGetInfo(&free1, &total);
        if (s.graphs.empty() && !graph_logged) {
            graph_logged = true;
            xolotl::log::info("xolotl mistral5", "peer exchange: a chain's graph takes %.1f MiB of card %d (at most %zu kept)",
                              (double) (free0 > free1 ? free0 - free1 : 0) / 1048576.0, s.dev, kMaxGraphs);
        }
        s.graphs.emplace(n, e);
        return true;
    }
    bool graph_logged = false;

    bool launch(int rows, std::string& err) {
        for (Side& s : sides) {
            auto it = s.graphs.find(rows);
            if (it == s.graphs.end()) {
                if (s.graphs.size() >= kMaxGraphs) {   // the least recently launched goes (its last launch is done with: the exec's destroy waits)
                    auto old = s.graphs.begin();
                    for (auto j = s.graphs.begin(); j != s.graphs.end(); ++j)
                        if (j->second.used < old->second.used) old = j;
                    core::OnDevice on(s.dev);
                    cudaGraphExecDestroy(old->second.exec);
                    cudaGraphDestroy(old->second.graph);
                    s.graphs.erase(old);
                }
                if (!build(s, rows, err)) return false;
                it = s.graphs.find(rows);
            }
            it->second.used = ++s.tick;
            core::OnDevice on(s.dev);
            if (const cudaError_t ce = cudaGraphLaunch(it->second.exec, s.stream); ce != cudaSuccess) {
                err = std::string("mistral5 peer exchange: launch: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        return true;
    }

    // Spins for a while after a request (the next window is a few ms away), then sleeps.
    void run() {
        auto last = std::chrono::steady_clock::now();
        for (;;) {
            if (const int r = req.load(std::memory_order_acquire)) {
                std::string e;
                if (!launch(r, e)) {
                    std::lock_guard<std::mutex> lk(mu);
                    if (launch_err.empty()) launch_err = e;
                    bad.store(true);
                }
                req.store(0, std::memory_order_release);
                last = std::chrono::steady_clock::now();
                continue;
            }
            if (quit.load()) return;
            if (std::chrono::steady_clock::now() - last < std::chrono::milliseconds(20)) {
                xolotl::platform::cpu_relax();
                continue;
            }
            std::unique_lock<std::mutex> lk(mu);
            sleeping.store(true);
            cv.wait_for(lk, std::chrono::milliseconds(1), [&] { return req.load() != 0 || quit.load(); });
            sleeping.store(false);
        }
    }
};

PeerDirect::PeerDirect() : impl_(std::make_unique<Impl>()) {}
PeerDirect::~PeerDirect() = default;

int PeerDirect::layers() const { return impl_->n_moe; }
std::unique_ptr<PeerDirect> PeerDirect::make(core::ExpertTier& tier, const Pack& pack, std::string& why) {
    const Geometry& g = pack.geo;
    const auto& peers = tier.peers();
    if (peers.empty()) {
        why = "no second card";
        return nullptr;
    }
    if (g.n_moe <= 0 || g.n_used * kPeerRows > kPeerPairs || g.n_latent % 4 != 0) {
        why = "the geometry does not fit";
        return nullptr;
    }
    std::unique_ptr<PeerDirect> out(new PeerDirect());
    Impl& p = *out->impl_;
    p.n_moe = g.n_moe, p.E = g.n_expert, p.k = g.n_used, p.LT = g.n_latent;
    if (cudaGetDevice(&p.main_dev) != cudaSuccess) {
        (void) cudaGetLastError();
        why = "no current card";
        return nullptr;
    }
    p.sides.resize(peers.size());
    for (size_t c = 0; c < peers.size(); ++c) p.sides[c].dev = peers[c]->device();
    for (int l = 0; l < p.n_moe; ++l) {
        const int c = tier.peer_card_index(l);
        if (c < 0 || (size_t) c >= peers.size()) {
            why = "layer " + std::to_string(l) + " has no second card";
            return nullptr;
        }
        p.sides[(size_t) c].layers.push_back(l);
    }
    for (Impl::Side& s : p.sides) {
        int a = 0, b = 0;
        if (cudaDeviceCanAccessPeer(&a, p.main_dev, s.dev) != cudaSuccess || cudaDeviceCanAccessPeer(&b, s.dev, p.main_dev) != cudaSuccess ||
            !a || !b) {
            (void) cudaGetLastError();
            why = "cards " + std::to_string(p.main_dev) + " and " + std::to_string(s.dev) + " cannot reach each other";
            if (p.sides.size() > 1) return nullptr;
            // each card gets a piece of the other it only stores into
            const size_t n = (size_t) p.n_moe, words = n * kPeerFlagStride * 8 + 4096;
            std::string e;
            s.in = core::share_vram(s.dev, p.main_dev, words + n * kPeerPairs * 4 + 4096 + n * kPeerRows * p.LT * 4 + 4096, e);
            if (s.in) p.back = core::share_vram(p.main_dev, s.dev, words + (size_t) kPeerPairs * p.LT * 4 + 4096, e);
            if (!s.in || !p.back) {
                why += " (" + e + ")";
                return nullptr;
            }
            why.clear();
            continue;
        }
        const int ways[2][2] = {{p.main_dev, s.dev}, {s.dev, p.main_dev}};
        for (const auto& way : ways) {
            core::OnDevice on(way[0]);
            const cudaError_t ce = cudaDeviceEnablePeerAccess(way[1], 0);
            if (ce != cudaSuccess && ce != cudaErrorPeerAccessAlreadyEnabled) {
                (void) cudaGetLastError();
                why = "peer access refused";
                return nullptr;
            }
            (void) cudaGetLastError();
        }
    }
    const size_t tab_n = (size_t) p.n_moe * p.E;
    for (int l = 0; l < p.n_moe; ++l) p.mixed = p.mixed || pack.experts[(size_t) l].mixed();
    if (p.mixed && !p.back) {
        why = "the pack has EXL3 experts";
        return nullptr;
    }
    const size_t tabs = p.mixed ? 2 * tab_n : tab_n;
    std::vector<bk::Exl3ExpertDesc> desc(p.mixed ? tab_n : 0);
    p.x3.assign(tab_n, 0);
    for (int l = 0; p.mixed && l < p.n_moe; ++l)
        for (int e = 0; e < p.E; ++e) {
            const auto& L = pack.experts[(size_t) l].at(e);
            if (!bk::cpu::exl3_supported(L.gu_type)) continue;
            p.x3[(size_t) l * p.E + e] = 1;
            desc[(size_t) l * p.E + e] = bk::exl3_gateless_desc(L);
        }
    // buffers one after the other in a shared piece, each on a page of its own
    const auto part = [](const std::unique_ptr<core::SharedVram>& v, size_t& at, size_t bytes) {
        uint8_t* const q = v->own + at;
        at = (at + bytes + 4095) / 4096 * 4096;
        return at <= v->bytes ? q : nullptr;
    };
    const size_t q8 = (size_t) kPeerRows * (size_t) (p.LT / 32) * 36;
    p.pack = &pack;
    // the main card's words and rows
    bool ok = cudaHostAlloc((void**) &p.lost_h, sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
              cudaHostAlloc((void**) &p.h_has, tab_n, cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void**) &p.h_ptab, tabs * 8, cudaHostAllocDefault) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        why = "no pinned room for the tables";
        return nullptr;
    }
    *p.lost_h = 0;
    std::memset(p.h_has, 0, tab_n);
    std::memset(p.h_ptab, 0, tabs * 8);
    p.cur_has.assign(tab_n, 0);
    p.cur_ptab.assign(tab_n, 0);
    if (p.back) {
        size_t at = 0;
        p.done = (unsigned long long*) part(p.back, at, (size_t) p.n_moe * kPeerFlagStride * 8);
        p.rows = (float*) part(p.back, at, (size_t) kPeerPairs * p.LT * 4);
        ok = p.done && p.rows;
    } else {
        ok = p.take(p.bufs, p.done, (size_t) p.n_moe * kPeerFlagStride, why) && p.take(p.bufs, p.rows, (size_t) kPeerPairs * p.LT, why);
    }
    ok = ok && p.take(p.bufs, p.sent, (size_t) p.n_moe, why) && p.take(p.bufs, p.arrive, 1, why) && p.take(p.bufs, p.has, tab_n, why);
    if (!ok) return nullptr;
    if (cudaMemset(p.done, 0, (size_t) p.n_moe * kPeerFlagStride * 8) != cudaSuccess || cudaMemset(p.sent, 0, (size_t) p.n_moe * 8) != cudaSuccess ||
        cudaMemset(p.arrive, 0, 4) != cudaSuccess || cudaMemset(p.rows, 0, (size_t) kPeerPairs * p.LT * 4) != cudaSuccess ||
        cudaMemset(p.has, 0, tab_n) != cudaSuccess || cudaHostGetDevicePointer((void**) &p.lost, p.lost_h, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        why = "cannot clear the main card's words";
        return nullptr;
    }
    // each peer card's
    for (Impl::Side& s : p.sides) {
        core::OnDevice on(s.dev);
        const size_t pairs = kPeerPairs;
        if (s.in) {
            size_t at = 0;
            s.go = (unsigned long long*) part(s.in, at, (size_t) p.n_moe * kPeerFlagStride * 8);
            s.ids = (int32_t*) part(s.in, at, (size_t) p.n_moe * pairs * 4);
            s.lat = (float*) part(s.in, at, (size_t) p.n_moe * kPeerRows * p.LT * 4);
            ok = s.go && s.ids && s.lat;
        } else {
            ok = p.take(s.bufs, s.go, (size_t) p.n_moe * kPeerFlagStride, why) && p.take(s.bufs, s.ids, (size_t) p.n_moe * pairs, why) &&
                 p.take(s.bufs, s.lat, (size_t) p.n_moe * kPeerRows * p.LT, why);
        }
        if (ok && p.mixed)
            ok = p.take(s.bufs, s.desc, tab_n, why) && cudaMemcpy(s.desc, desc.data(), tab_n * sizeof(desc[0]), cudaMemcpyHostToDevice) == cudaSuccess;
        const size_t scr = std::max<size_t>(bk::native_expert_scratch_bytes((int64_t) kPeerRows * p.k, g.n_ff_exp),
                                            p.mixed ? bk::exl3_gateless_scratch_bytes((int64_t) kPeerRows * p.k, p.LT, g.n_ff_exp) : 0);
        ok = ok && p.take(s.bufs, s.last, (size_t) p.n_moe, why) &&
             p.take(s.bufs, s.tab, tabs, why) && p.take(s.bufs, s.ptr, pairs, why) &&
             p.take(s.bufs, s.start, pairs + 2, why) && p.take(s.bufs, s.ng, 4, why) && p.take(s.bufs, s.dst, pairs, why) &&
             p.take(s.bufs, s.tok, pairs, why) &&
             p.take(s.bufs, s.out, pairs * p.LT, why) && p.take(s.bufs, s.exq, q8 + 256, why) &&
             p.take(s.bufs, s.scr, scr + 256, why) && p.take(s.bufs, s.arrive, 1, why);
        if (!ok) return nullptr;
        if (cudaMemset(s.go, 0, (size_t) p.n_moe * kPeerFlagStride * 8) != cudaSuccess || cudaMemset(s.last, 0, (size_t) p.n_moe * 8) != cudaSuccess ||
            cudaMemset(s.tab, 0, tabs * 8) != cudaSuccess || cudaMemset(s.ids, 0xff, (size_t) p.n_moe * pairs * 4) != cudaSuccess ||
            cudaMemset(s.lat, 0, (size_t) p.n_moe * kPeerRows * p.LT * 4) != cudaSuccess || cudaMemset(s.arrive, 0, 4) != cudaSuccess ||
            cudaMemset(s.ng, 0, 4) != cudaSuccess || cudaMemset(s.exq, 0, q8) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &s.lost, p.lost_h, 0) != cudaSuccess ||
            cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            why = "cannot set up the peer card's words";
            return nullptr;
        }
    }
    // every kernel of every chain loaded before any of them waits; the graphs come with the row counts that run
    for (Impl::Side& s : p.sides)
        for (int n = 1; n <= kPeerRows; ++n)
            if (!p.warm(s, n, why)) return nullptr;
    // the main card's own kernels once over scratch words, before any chain waits (a kernel first launched beside a waiting
    // one may wait for it to end while it waits for the launch)
    {
        PeerLink w;
        int32_t* ids = nullptr;
        float* lat = nullptr;
        unsigned long long* words = nullptr;
        unsigned* count = nullptr;
        ok = p.take(p.bufs, ids, kPeerPairs, why) && p.take(p.bufs, lat, (size_t) kPeerRows * p.LT, why) &&
             p.take(p.bufs, words, 3 * kPeerFlagStride, why) && p.take(p.bufs, count, 1, why);
        if (!ok) return nullptr;
        if (cudaMemset(ids, 0xff, kPeerPairs * 4) != cudaSuccess || cudaMemset(words, 0, 3 * kPeerFlagStride * 8) != cudaSuccess ||
            cudaMemset(count, 0, 4) != cudaSuccess) {
            (void) cudaGetLastError();
            why = "cannot clear the main card's scratch words";
            return nullptr;
        }
        w.go = words, w.sent = words + kPeerFlagStride, w.done = words + 2 * kPeerFlagStride;
        w.ids = ids, w.lat = lat, w.arrive = count, w.rows = p.rows, w.has = p.has, w.lost = p.lost;
        peer_wait(w, nullptr);   // before the send: its count is still 0
        peer_send(w, ids, lat, 1, p.k, p.LT, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void) cudaGetLastError();
            why = "the main card's exchange kernels failed";
            return nullptr;
        }
    }
    p.th = std::thread([&p] { p.run(); });
    xolotl::log::info("xolotl mistral5", "peer exchange: %d layers' pairs on %zu second card%s go card to card (windows of 1..%d rows)",
                      p.n_moe, p.sides.size(), p.sides.size() == 1 ? "" : "s", kPeerRows);
    return out;
}

bool PeerDirect::set(int layer, int e, const uint8_t* blob) {
    Impl& p = *impl_;
    if (layer < 0 || layer >= p.n_moe) return false;
    const size_t i = (size_t) layer * p.E + e;
    const unsigned long long a = (unsigned long long) blob;
    if (p.cur_ptab[i] == a) return false;
    p.cur_ptab[i] = a;
    p.cur_has[i] = blob != nullptr;
    p.dirty = true;
    return true;
}

bool PeerDirect::push(cudaStream_t main, bool sync, std::string& err) {
    Impl& p = *impl_;
    if (!p.dirty) return true;
    const size_t n = (size_t) p.n_moe * p.E;
    // the last window's chains are done with the staging once their streams are
    for (Impl::Side& s : p.sides) {
        core::OnDevice on(s.dev);
        if (const cudaError_t ce = cudaStreamSynchronize(s.stream); ce != cudaSuccess) {
            err = std::string("mistral5 peer exchange: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    std::memcpy(p.h_has, p.cur_has.data(), n);
    std::memcpy(p.h_ptab, p.cur_ptab.data(), n * 8);
    for (size_t i = 0; p.mixed && i < n; ++i) {   // the first table the MXFP4 experts', the second the EXL3 ones'
        p.h_ptab[n + i] = p.x3[i] ? p.cur_ptab[i] : 0;
        if (p.x3[i]) p.h_ptab[i] = 0;
    }
    cudaError_t ce = cudaMemcpyAsync(p.has, p.h_has, n, cudaMemcpyHostToDevice, main);
    for (Impl::Side& s : p.sides) {
        if (ce != cudaSuccess) break;
        core::OnDevice on(s.dev);
        ce = cudaMemcpyAsync(s.tab, p.h_ptab, (p.mixed ? 2 * n : n) * 8, cudaMemcpyHostToDevice, s.stream);
    }
    if (ce == cudaSuccess && sync) {
        ce = cudaStreamSynchronize(main);
        for (Impl::Side& s : p.sides) {
            if (ce != cudaSuccess) break;
            core::OnDevice on(s.dev);
            ce = cudaStreamSynchronize(s.stream);
        }
    }
    if (ce != cudaSuccess) {
        err = std::string("mistral5 peer exchange: tables: ") + cudaGetErrorString(ce);
        return false;
    }
    p.dirty = false;
    return true;
}

bool PeerDirect::post(int rows, std::string& err) {
    Impl& p = *impl_;
    if (p.bad.load()) {
        std::lock_guard<std::mutex> lk(p.mu);
        err = p.launch_err;
        return false;
    }
    p.req.store(rows, std::memory_order_release);
    if (p.sleeping.load()) {
        std::lock_guard<std::mutex> lk(p.mu);
        p.cv.notify_one();
    }
    return true;
}

bool PeerDirect::settle(std::string& err) {
    Impl& p = *impl_;
    const auto t0 = std::chrono::steady_clock::now();
    while (p.req.load(std::memory_order_acquire) != 0) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(30)) {
            err = "mistral5 peer exchange: the chains were not queued";
            return false;
        }
        xolotl::platform::cpu_relax();
    }
    if (p.bad.load()) {
        std::lock_guard<std::mutex> lk(p.mu);
        err = p.launch_err;
        return false;
    }
    return true;
}

PeerLink PeerDirect::link(int layer) const { return impl_->link(layer); }

void PeerDirect::end(cudaStream_t main) {
    const Impl& p = *impl_;
    for (const Impl::Side& s : p.sides)
        if (!s.layers.empty()) peer_wait(p.link(s.layers.back()), main);
}

int PeerDirect::lost() const { return *(const volatile int32_t*) impl_->lost_h; }

}  // namespace xolotl::models::mistral5
