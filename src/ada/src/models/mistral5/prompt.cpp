// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"

#include "xolotl/core/device_take.hpp"
#include "xolotl/core/expert_tier.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/memcpy_batch.hpp"
#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/elementwise.hpp"
#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/kernels/expert_plan.hpp"
#include "xolotl/kernels/iq_kernels.hpp"
#include "xolotl/kernels/router.hpp"
#include "xolotl/log.hpp"
#include "xolotl/platform/memory.hpp"
#include "xolotl/prefill/moe_mxfp8.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt_iq.hpp"
#include "models/mistral5/prompt_routed.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <cstdlib>

namespace xolotl::models::mistral5 {
namespace bk = xolotl::kernels;
namespace mx = xolotl::prefill::mxfp8;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

// A chunk's own bytes in a pass beside chunk 0: its streams and its rows.
uint64_t pass_row_bytes(const Geometry& g) { return (uint64_t) kStreams * g.n_embd * 4 + 2 * 4; }

}  // namespace

static_assert(PromptPath::kMaxChunk == kGridRows, "a grid chunk is one chunk of the prompt path");

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    if (copy_) cudaStreamSynchronize(copy_);
    free_all();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            cudaStreamSynchronize(bounce_.st[c]);
            cudaStreamDestroy(bounce_.st[c]);
        }
        for (int b = 0; b < 2; ++b)
            if (bounce_.out[c * 2 + b]) cudaEventDestroy(bounce_.out[c * 2 + b]);
        cudaSetDevice(prev);
    }
    if (bounce_.host) cudaFreeHost(bounce_.host);
    if (mirror_.host) cudaFreeHost(mirror_.host);
}

bool PromptPath::open_bounce(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;
    const auto& peers = tier->peers();
    bounce_.st.assign(peers.size(), nullptr);
    bounce_.out.assign(peers.size() * 2, nullptr);
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        cudaSetDevice(peers[c]->device());
        ok = cudaStreamCreateWithFlags(&bounce_.st[c], cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2 + 1], cudaEventDisableTiming) == cudaSuccess;
    }
    cudaSetDevice(prev);
    // a second card whose memory the main card reaches, and the other way: its experts are copied card to card in one hop in
    // place of two through the bounce. Peer access is enabled here for each pair that allows it.
    direct_.assign(peers.size(), 0);
    const auto reach = [&](int from, int to) {
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, from, to) != cudaSuccess || !can) {
            cudaGetLastError();
            return false;
        }
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(from);
        const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
        cudaGetLastError();
        cudaSetDevice(cur);
        return e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
    };
    for (size_t c = 0; c < peers.size(); ++c)
        direct_[c] = reach(m_.device(), peers[c]->device()) && reach(peers[c]->device(), m_.device()) &&
                     core::peer_copy_verified(peers[c]->device(), copy_);
    xolotl::log::info("xolotl mistral5", "the prompt's staging copies the experts of %d of %zu second cards card to card, the others through the host",
                      (int) std::count(direct_.begin(), direct_.end(), 1), peers.size());
    const size_t bytes = (size_t) 2 * tier->peer_homes() * m_.stage_slot();
    if (!ok || cudaHostAlloc((void**) &bounce_.host, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        bounce_.host = nullptr;
        err = "cannot pin the prompt's bounce of the second card's experts (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    bounce_.n = tier->peer_homes();
    return true;
}

// One copy of every expert a second card holds, when that leaves kMirrorFloor of the machine's RAM free. Without it the prompt
// path uses the bounce.
void PromptPath::open_mirror() {
    constexpr uint64_t kMirrorFloor = 12ull << 30;
    core::ExpertTier* tier = m_.tier();
    if (!bounce_.host || std::count(direct_.begin(), direct_.end(), 1) == (std::ptrdiff_t) direct_.size()) return;
    const Geometry& g = m_.geo();
    std::vector<std::vector<Mirror::Place>> places((size_t) g.n_moe);
    std::vector<int32_t> at((size_t) g.n_moe * g.n_expert, -1);
    uint64_t bytes = 0;
    int64_t n = 0;
    for (int l = 0; l < g.n_moe; ++l)
        for (int e = 0; e < g.n_expert; ++e) {
            if (!tier->locate(l, e).peer || tier->host_blob(l, e)) continue;
            const uint64_t b = (m_.pack().experts[(size_t) l].bytes_of(e) + 63) / 64 * 64;
            at[(size_t) l * g.n_expert + e] = (int32_t) places[(size_t) l].size();
            places[(size_t) l].push_back({bytes, b, e});
            bytes += b, ++n;
        }
    if (n == 0) return;
    const uint64_t free = xolotl::platform::pinnable_memory();
    if (free < bytes + kMirrorFloor || cudaHostAlloc((void**) &mirror_.host, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        mirror_.host = nullptr;
        xolotl::log::info("xolotl mistral5", "no RAM copy of the second cards' experts (%.1f GiB, %.1f GiB free): prompts read them "
                          "out of those cards", (double) bytes / (1u << 30), (double) free / (1u << 30));
        return;
    }
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (int l = 0; l < g.n_moe && ok; ++l) {
        if (places[(size_t) l].empty()) continue;
        const size_t card = (size_t) tier->peer_card_index(l);
        cudaSetDevice(tier->peers()[card]->device());
        for (const Mirror::Place& p : places[(size_t) l])
            ok = ok && cudaMemcpyAsync(mirror_.host + p.off, tier->locate(l, p.expert).peer,
                                       m_.pack().experts[(size_t) l].bytes_of(p.expert), cudaMemcpyDeviceToHost,
                                       bounce_.st[card]) == cudaSuccess;
        ok = cudaStreamSynchronize(bounce_.st[card]) == cudaSuccess && ok;
    }
    cudaSetDevice(prev);
    if (!ok) {
        cudaGetLastError();
        cudaFreeHost(mirror_.host);
        mirror_.host = nullptr;
        return;
    }
    mirror_.places = std::move(places);
    mirror_.at = std::move(at);
    xolotl::log::info("xolotl mistral5", "%lld experts of the second cards also in RAM for prompts (%.1f GiB)", (long long) n,
                      (double) bytes / (1u << 30));
}

// The RAM copy of an expert at `peer` on a second card (null: none, and no place whose expert left that card fits it).
const uint8_t* PromptPath::mirrored(int l, int e, const uint8_t* peer) {
    if (!mirror_.host || !peer) return nullptr;
    const int NE = m_.geo().n_expert;
    int32_t* at = &mirror_.at[(size_t) l * NE];
    auto& places = mirror_.places[(size_t) l];
    if (at[e] >= 0) return mirror_.host + places[(size_t) at[e]].off;
    core::ExpertTier* tier = m_.tier();
    const uint64_t bytes = m_.pack().experts[(size_t) l].bytes_of(e);
    for (size_t i = 0; i < places.size(); ++i) {
        Mirror::Place& p = places[i];
        if (p.cap < bytes || tier->locate(l, p.expert).peer) continue;
        const size_t card = (size_t) tier->peer_card_index(l);
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(tier->peers()[card]->device());
        const bool ok = cudaMemcpyAsync(mirror_.host + p.off, peer, bytes, cudaMemcpyDeviceToHost, bounce_.st[card]) == cudaSuccess &&
                        cudaStreamSynchronize(bounce_.st[card]) == cudaSuccess;
        cudaSetDevice(prev);
        at[p.expert] = -1;
        p.expert = ok ? e : p.expert;
        if (!ok) {
            cudaGetLastError();
            p.cap = 0;   // its bytes are no expert's now
            return nullptr;
        }
        at[e] = (int32_t) i;
        return mirror_.host + p.off;
    }
    return nullptr;
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    // The MTP layer runs on the window path. Its MXFP4 weights do not require full-layer prompt staging.
    const auto& layers = m_.pack().experts;
    selective_ = !m_.tier()->peer() && std::none_of(layers.begin(), layers.begin() + m_.geo().n_moe, [](const ExpertLayer& e) {
        return e.gu_type == kTypeMxfp4 && e.d_type == kTypeMxfp4;
    });
    for (int l = 0; l < m_.geo().n_moe; ++l) mixed_ = mixed_ || layers[(size_t) l].mixed();
    // XOLOTL_PROMPT_EXPERTS: staged copies in every expert off the card, bus only those the router chose (no CPU share)
    const char* how = std::getenv("XOLOTL_PROMPT_EXPERTS");
    if (mixed_ && !selective_ && !m_.tier()->peer() && !(how && std::string(how) == "staged")) {
        rt_ = std::make_unique<Routed>();
        if (!rt_->init(m_.geo(), err)) return false;
        rt_->cpu = !(how && std::string(how) == "bus");
        xolotl::log::info("xolotl mistral5", "prompts copy in the experts their router chooses (%.1f GB/s)%s", rt_->bus_gbs,
                          rt_->cpu ? ", the CPU computes those of few rows" : "");
    }
    if (!open_bounce(err)) return false;
    open_mirror();
    return true;
}

uint64_t PromptPath::x3_unit(const Geometry& g) {
    return ((uint64_t) g.n_ff_exp * (g.n_latent / 128) + (uint64_t) g.n_latent * (g.n_ff_exp / 128)) * 132;
}

// The bytes of the buffers alloc_all takes (the staging apart).
uint64_t PromptPath::buffer_bytes(const Geometry& g, int64_t context, int rows) {
    const int64_t R = rows, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    Work w;
    uint64_t sum = 0;
    work_layout(w, g, rows, context, nullptr, &sum);
    sum += mx::act_bytes(R, wide);
    sum += 16 + bk::moe_sort_scratch((int) P, g.n_expert) + 2 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4 + 6 * 256;
    sum += mx::act_bytes(R, LT);
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += (uint64_t) R * g.n_embd * 2 + kBlasWorkspace;
    sum += (uint64_t) kCpuPairs * (g.n_latent * 4 + 8);   // a mixed pack's
    sum += kX3Batch * x3_unit(g) + 4096 + (uint64_t) P * 4 + (uint64_t) g.n_moe * g.n_expert * 4;   // a mixed pack's
    return sum + 32 * kMiB;   // the allocations' granules
}

uint64_t PromptPath::reserve_bytes(const Geometry& g, int64_t context) {
    return buffer_bytes(g, context, kHomeChunk) + kMargin;
}

uint64_t PromptPath::short_read_bytes(const Geometry& g, int64_t context, uint64_t slot) {
    return buffer_bytes(g, context, kMinChunk) + kMargin + 2ull * kX3Batch * slot;
}

uint64_t PromptPath::work_bytes(int rows) const { return buffer_bytes(m_.geo(), m_.context(), rows); }

cudaError_t PromptPath::alloc_all() {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    bool ok = work_layout(*w_, g, rows_, m_.context(), &bufs_, nullptr);
    const auto a = [&](size_t b) { return core::device_take(bufs_, b, ok); };
    xq_ = a(mx::act_bytes(R, wide));
    bounds1_ = (int32_t*) a(8);
    blk1_ = (int32_t*) a(8);
    eb_.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    eb_.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    eb_.tok = (int32_t*) a((size_t) P * 4), eb_.dst = (int32_t*) a((size_t) P * 4), eb_.exp = (int32_t*) a((size_t) P * 4);
    eb_.xq_h = w_->proj;
    eb_.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    xq_lat_ = a(mx::act_bytes(R, LT));
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    xb_ = (uint16_t*) a((size_t) R * g.n_embd * 2);
    blas_ws_ = a(kBlasWorkspace);
    if (mixed_) {
        dec_ = (uint8_t*) a((size_t) (kX3Batch * x3_unit(g) + 4096));   // the products read past the last block
        ids_part_ = (int32_t*) a((size_t) P * 4);
        x3_batch_ = (int32_t*) a((size_t) g.n_moe * g.n_expert * 4);
        if (rt_) {
            cpu_rows_ = (float*) a((size_t) kCpuPairs * g.n_latent * 4);
            cpu_map_ = (int32_t*) a((size_t) 2 * kCpuPairs * 4);
        }
    }
    if (!ok) {
        const cudaError_t status = cudaGetLastError();
        return status == cudaSuccess ? cudaErrorUnknown : status;
    }
    plan_rows_ = 0;
    return cudaSuccess;
}

void PromptPath::free_all() {
    for (void* p : bufs_) cudaFree(p);
    bufs_.clear();
    if (file_buf_) cudaFreeHost(file_buf_);
    file_buf_ = nullptr;
    if (staging_) cudaFree(staging_);
    staging_ = nullptr;
    stage_n_ = 0;
    *w_ = Work{};
    eb_ = ExpertBufs{};
    pass_streams_.clear();
    pass_io_.clear();
    hold_ = false;
}

int PromptPath::pass_limit() const { return selective_ || rt_ ? 1 : kPassChunks; }

void PromptPath::use(int s) {
    w_->streams = pass_streams_[(size_t) s];
    w_->io = pass_io_[(size_t) s];
}

bool PromptPath::begin(cudaStream_t st, int rows, bool& windows, std::string& err) {
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) fit_ = kMaxChunk;   // a fresh read tries the widest buffers again
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && rows_ >= want) return true;
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    const auto fallback = [&] {
        free_all();
        if (!restore_tier(st, err)) return false;
        xolotl::log::warn("xolotl mistral5", "no room for prompt buffers and staging, reading in decode windows");
        windows = true;
        return true;
    };
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        return selective_ ? std::min(most, iq::kGroup) : rt_ ? std::min(most, kX3Batch) : most;
    };
    // the room: the buffers, and two layers' staging of the experts off the card, which grows as the tier lends
    uint64_t own = work_bytes(rows_) + kMargin;
    int most = most_off();
    // the streams of the chunks beside the first one of a pass (a pass copies each layer's experts in once for all of them)
    uint64_t extra = most > 0 ? (uint64_t) (std::min(pass_limit(), (rows + rows_ - 1) / rows_) - 1) * rows_ * pass_row_bytes(g) : 0;
    for (int round = 0;; ++round) {
        const uint64_t need = own + extra + 2 * (uint64_t) most * slot;   // above the tier's floor
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        if (avail >= need) break;
        // lending takes the deepest slots first, so the staging grows only once the layers with the fewest copies give
        // some up: each round asks for what the experts off the card need by then
        const uint64_t short_b = need - avail;
        const bool lent = round < 8 && tier->partial_lend() && tier->lend(need);
        if (!lent && extra > 0) {   // the extra chunks' streams are only worth the room the card can give for them
            extra = 0;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {   // narrower buffers: more chunks, each with the same copies
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            xolotl::log::info("xolotl mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            round = -1;
            continue;
        }
        if (!lent) {
            xolotl::log::warn("xolotl mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            return fallback();
        }
        tier->settle();
        most = most_off();
    }
    // The chunks keep the single-chunk row boundaries (each takes the rows one chunk after the other would), so a pass of
    // several reads the same numbers. Their streams were lent room above where the tier could give it; else the room left.
    int pass = 1;
    if (!selective_ && !rt_ && most > 0 && rows > rows_) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
        const uint64_t need = tier->free_floor() + own + 2 * (uint64_t) most * slot;
        const uint64_t spare = free_b > need ? free_b - need : 0;
        pass = (int) std::min<uint64_t>({(uint64_t) kMaxPass, 1 + spare / (rows_ * pass_row_bytes(g)),
                                        (uint64_t) ((rows + rows_ - 1) / rows_)});
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    cudaError_t status = alloc_all();
    stage_n_ = most;
    if (status == cudaSuccess && most > 0) {
        const size_t bytes = 2 * (size_t) most * slot + 4096;   // zeroed past the last blob: the products read past it
        status = cudaMalloc((void**) &staging_, bytes);
        if (status == cudaSuccess) status = cudaMemsetAsync(staging_, 0, bytes, copy_);
    }
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) return fallback();
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    pass_streams_.assign(1, w_->streams);
    pass_io_.assign(1, w_->io);
    if (selective_ || rt_) {
        if (selective_ && most && tier->reads_open() &&
            cudaHostAlloc((void**) &file_buf_, 2 * (size_t) most * slot, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            file_buf_ = nullptr;   // mapped file fallback
        }
        began_ = true;
        m_.experts()->hold_places(true);
        return true;
    }
    for (int s = 1; s < pass; ++s) {
        bool ok = true;
        float* sb = (float*) core::device_take(bufs_, (size_t) rows_ * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) core::device_take(bufs_, (size_t) 2 * rows_ * 4, ok) : nullptr;
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        pass_streams_.push_back(sb);
        pass_io_.push_back(io);
    }
    if (pass_cap() > 1)
        xolotl::log::info("xolotl mistral5", "prompt path: passes of %d chunks of %d rows (the experts off the card copied in once a "
                          "pass)", pass_cap(), rows_);
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    std::vector<int32_t> part(mixed_ ? (size_t) NL * NE : 0, -1);
    x3_src_.assign(mixed_ ? (size_t) NL : 0, {});
    for (int l = 0; l < NL; ++l) {
        const ExpertLayer& layer = m_.pack().experts[(size_t) l];
        int k = 0, nb = 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                dev = staging_ + ((size_t) (l & 1) * stage_n_ + k) * slot;
                Staged x{k++, tier->host_blob(l, e), layer.bytes_of(e)};
                x.batch = x.host && tier->pinned_blob(l, e) != nullptr;
                if (!x.host && (x.host = mirrored(l, e, src.peer))) x.batch = true;
                if (!x.host) {   // a second card's home
                    if (!src.peer || nb >= bounce_.n) {
                        free_all();
                        err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                        return false;
                    }
                    x.peer = src.peer, x.card = tier->peer_card_index(l), x.bk = nb++;
                }
                ram_[(size_t) l].push_back(x);
            }
            const bool x3 = layer.mixed() && bk::cpu::exl3_supported(layer.at(e).gu_type);
            if (x3) {   // the tables name the place it is decoded to
                auto& src = x3_src_[(size_t) l];
                const int r = (int) src.size();
                src.push_back({e, dev});
                part[(size_t) l * NE + e] = r / kX3Batch;
                dev = dec_ + (size_t) (r % kX3Batch) * x3_unit(g);
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + (x3 ? (size_t) g.n_ff_exp * (g.n_latent / 128) * 132 : layer.at(e).down_off);
        }
    }
    if (mixed_) cudaMemcpyAsync(x3_batch_, part.data(), part.size() * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    began_ = true;
    m_.experts()->hold_places(true);   // the tables above are read by every chunk until end()
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = false;
    m_.experts()->hold_places(false);
    if (rt_ && rt_->job.valid()) rt_->job.wait();
    cudaStreamSynchronize(st);
    cudaStreamSynchronize(copy_);
    free_all();
    if (used_) {
        xolotl::log::info("xolotl mistral5", "prompt experts: %lld used, %lld copied, %lld from file",
                          (long long) used_, (long long) transfers_, (long long) file_count_);
        if (rt_) {
            xolotl::log::info("xolotl mistral5", "prompt experts: %lld by the CPU (%.0f ms, waited for %.0f ms), %lld stay on the card",
                              (long long) rt_->n_cpu, rt_->cpu_ms, rt_->wait_ms, (long long) rt_->n_kept);
            rt_->n_cpu = rt_->n_kept = 0;
            rt_->cpu_ms = rt_->wait_ms = 0;
        }
        used_ = transfers_ = file_count_ = 0;
    }
    return restore_tier(st, err);
}

uint64_t PromptPath::held_bytes() const {
    if (!began_) return 0;
    return work_bytes(rows_) + (staging_ ? 2 * (uint64_t) stage_n_ * m_.stage_slot() + 4096 : 0);
}

bool PromptPath::restore_tier(cudaStream_t st, std::string& err) {
    core::ExpertTier* tier = m_.tier();
    // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
    bool no_room = false;
    if (!tier->reclaim(err, true, &no_room)) {
        if (!no_room) return false;
        xolotl::log::warn("xolotl mistral5", "the caches kept part of the expert copies: %s", err.c_str());
        err.clear();
    }
    tier->grow();
    if (!m_.experts()->prompt_begin(st, err)) return false;
    if (cudaStreamSynchronize(st) == cudaSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::issue(int l) {
    const int b = l & 1;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    // a layer's second-card homes are all on one card; where it reaches the main card they go card to card (below)
    int card = -1;
    for (const Staged& x : ram_[(size_t) l])
        if (!x.host) {
            card = x.card;
            break;
        }
    const bool direct = card >= 0 && !direct_.empty() && direct_[(size_t) card];
    // otherwise a second card's homes go out to the bounce first, on its own link, once the copies in of this half before have landed
    if (card >= 0 && !direct) {
        cudaSetDevice(m_.tier()->peers()[(size_t) card]->device());
        cudaStreamWaitEvent(bounce_.st[(size_t) card], copied_[b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[(size_t) card]);
        cudaEventRecord(bounce_.out[(size_t) card * 2 + b], bounce_.st[(size_t) card]);
        cudaSetDevice(m_.device());
    }
    // the RAM homes: the page-locked ones in one call, any other (a file's memory) a call each
    for (const Staged& x : ram_[(size_t) l]) {
        if (!x.host) continue;
        uint8_t* to = staging_ + ((size_t) b * stage_n_ + x.k) * slot;
        if (x.batch) {
            batch_dst_.push_back(to);
            batch_src_.push_back(x.host);
            batch_len_.push_back(x.bytes);
        } else {
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
        }
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);   // before the wait below: they run while the second card's leg out is on its link
    if (direct) {   // one hop: the second card's memory into the staging, on the main card's copy stream
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToDevice, copy_);
    } else if (card >= 0) {
        cudaStreamWaitEvent(copy_, bounce_.out[(size_t) card * 2 + b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
            batch_src_.push_back(bounce_slot(b, x.bk));
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
    }
    cudaEventRecord(copied_[b], copy_);
}

// The listed copies on `st` as one batched call: one call for a layer's hundreds of experts costs the host far less than a call
// each, which leaves the launches of the kernels behind it waiting. Where the runtime has no batched copy, or refuses the list,
// they go one by one, and so from then on in that direction. The bytes and where they land are the same either way.
void PromptPath::flush_copies(cudaMemcpyKind kind, cudaStream_t st) {
    if (batch_dst_.empty()) return;
    bool& ok = batch_ok_[kind == cudaMemcpyDeviceToHost ? 0 : kind == cudaMemcpyHostToDevice ? 1 : 2];
    if (!(ok && core::memcpy_batch_async(batch_dst_, batch_src_, batch_len_, st))) {
        ok = false;
        for (size_t i = 0; i < batch_dst_.size(); ++i) cudaMemcpyAsync(batch_dst_[i], batch_src_[i], batch_len_[i], kind, st);
    }
    batch_dst_.clear();
    batch_src_.clear();
    batch_len_.clear();
}

void PromptPath::start(cudaStream_t st) {
    if (!staging_ || selective_ || rt_) return;
    cudaEventRecord(done_[0], st);   // the chunk before's last reads of the staging come first
    cudaEventRecord(done_[1], st);
    for (int l = 0; l < std::min(2, m_.geo().n_moe); ++l) issue(l);
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    plan_rows(rows, st);
    mx::quantize_tokens(x, rows, m.K, m.K, xq_, st);
    mx::Product p = one(m, xq_, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st) {
    plan_rows(rows, st);
    mx::quantize_tokens(x, rows, up.K, up.K, xq_, st);
    mx::Product u = one(up, xq_, rows);
    u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
    u.relu2_rows = rows;
    u.relu2_cap = m_.geo().clamp;
    mx::run(u, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, xb_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= xb_ [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y, bool accumulate,
                         cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          xb_, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                       const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    bk::f32_to_bf16_bulk(x, xb_, n, st);
    gemm_xb(lat_down, g.n_latent, E, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, rows, rlog, g.n_expert, false, st);
    bf16_lo(x, xb_, n, st);
    gemm_xb(router, g.n_expert, E, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool mxfp4) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, b.exp, st);
    mx::plan_blocks(b.bounds, NE, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = mxfp4;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

// The layer's EXL3 experts, a batch at a time: decoded to MXFP8 where the tables point, then a product over their pairs.
void PromptPath::x3_experts(int l, int rows, const int32_t* ids, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const ExpertLayer& layer = m_.pack().experts[(size_t) l];
    const auto& src = x3_src_[(size_t) l];
    const auto* up = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * g.n_expert);
    const auto* dn = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * g.n_expert);
    const size_t unit = x3_unit(g), down = (size_t) g.n_ff_exp * (g.n_latent / 128) * 132;
    for (int b = 0; b * kX3Batch < (int) src.size(); ++b) {
        bk::Exl3ExpertDesc desc[kX3Batch];
        const void* blob[kX3Batch];
        uint8_t *ud[kX3Batch], *dd[kX3Batch];
        const int n = std::min(kX3Batch, (int) src.size() - b * kX3Batch);
        for (int i = 0; i < n; ++i) {
            const auto& [e, dev] = src[(size_t) (b * kX3Batch + i)];
            desc[i] = bk::exl3_gateless_desc(layer.at(e));
            blob[i] = dev;
            ud[i] = dec_ + (size_t) i * unit;
            dd[i] = ud[i] + down;
        }
        bk::exl3_gateless_to_mxfp8(desc, blob, ud, n, g.n_latent, g.n_ff_exp, false, st);
        bk::exl3_gateless_to_mxfp8(desc, blob, dd, n, g.n_latent, g.n_ff_exp, true, st);
        choices_of_part(ids, (int64_t) rows * g.n_used, x3_batch_ + (size_t) l * g.n_expert, b, ids_part_, st);
        expert_products(g, eb_, up, dn, xq_lat_, rows, ids_part_, rows, (int64_t) rows * g.n_used, out, st, false);
    }
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    if (selective_) return iq_experts(l, lat, ids, rows, out, st);
    if (rt_) return routed_experts(l, lat, ids, rows, out, st);
    const ExpertLayer& layer = m_.pack().experts[(size_t) l];
    const auto* up = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * g.n_expert);
    const bool mx4 = layer.gu_type == kTypeMxfp4 && layer.d_type == kTypeMxfp4;
    if (mx4) mx::quantize_tokens(lat, rows, g.n_latent, g.n_latent, xq_lat_, st);
    if (staging_) cudaStreamWaitEvent(st, copied_[l & 1], 0);
    if (mx4) {
        const auto* dn = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * g.n_expert);
        if (layer.mixed()) {
            choices_of_part(ids, (int64_t) rows * g.n_used, x3_batch_ + (size_t) l * g.n_expert, -1, ids_part_, st);
            expert_products(g, eb_, up, dn, xq_lat_, rows, ids_part_, rows, (int64_t) rows * g.n_used, out, st);
            x3_experts(l, rows, ids, out, st);
        } else {
            expert_products(g, eb_, up, dn, xq_lat_, rows, ids, rows, (int64_t) rows * g.n_used, out, st);
        }
    } else {
        // The native products use one window of scratch, even for a much longer staged prompt.
        for (int r = 0; r < rows; r += kRows)
            grouped_experts(*w_, g, layer, up, lat + (size_t) r * g.n_latent, ids + (size_t) r * g.n_used,
                            std::min(kRows, rows - r), out + (size_t) r * g.n_used * g.n_latent, st);
    }
    if (staging_ && !hold_) {   // only the last chunk releases the layer's staging
        cudaEventRecord(done_[l & 1], st);
        if (l + 2 < g.n_moe) issue(l + 2);
    }
}

}  // namespace xolotl::models::mistral5
