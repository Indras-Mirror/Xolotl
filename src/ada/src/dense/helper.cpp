// src/dense/helper.cpp - see helper.hpp.
#include "internal.hpp"

#include "xolotl/core/on_device.hpp"
#include "xolotl/kernels/elementwise.hpp"
#include "xolotl/kernels/expert_plan.hpp"
#include "xolotl/kernels/moe_ffn.hpp"
#include "xolotl/kernels/pdl.hpp"

#include <algorithm>
#include <atomic>
#include <utility>

namespace xolotl::dense {
namespace {

constexpr size_t up(size_t n) { return (n + 255) & ~(size_t) 255; }

// one layer's rows, choices, weights and sums, for R rows
size_t share_bytes(const Geometry& g, int R) {
    return 2 * up((size_t) R * g.n_embd * 4) + 2 * up((size_t) R * g.moe_used * 4);
}
size_t lane_bytes(const Geometry& g, int R) {
    const size_t P = (size_t) R * g.moe_used, H = (size_t) g.n_embd;
    return up(R * H * 4) + up(P * H * 4) + 4 * up(P * 4) + up((P + 2) * 4) + up(4) + up(P * 8) +
           up(kernels::exl3_expert_scratch_bytes((int64_t) P, g.n_embd, g.moe_ff));
}

}  // namespace

uint64_t helper_device_bytes(const Geometry& g) { return ExpertHelper::device_bytes(g, window_rows(1), moe_tile_rows(g)); }

uint64_t ExpertHelper::device_bytes(const Geometry& g, int rows, int tile) {
    const uint64_t tables = (uint64_t) g.n_layers * (up((size_t) g.moe_experts * 8) + up((size_t) g.moe_experts * sizeof(kernels::Exl3ExpertDesc)));
    return lane_bytes(g, rows) + lane_bytes(g, tile) + tables + ((uint64_t) 64 << 20);   // (the graphs)
}

bool ExpertHelper::lane(Lane& l, int rows, int layers, std::string& err) {
    l.rows = rows;
    l.stride = share_bytes(g_, rows);
    if (cudaStreamCreateWithFlags(&l.s, cudaStreamNonBlocking) != cudaSuccess || cudaMalloc(&l.dev, lane_bytes(g_, rows)) != cudaSuccess ||
        cudaHostAlloc((void**) &l.host, l.stride * (size_t) layers, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "out of memory for the helper card's workspace";
        return false;
    }
    uint8_t* p = (uint8_t*) l.dev;
    const auto take = [&](size_t n) { return std::exchange(p, p + up(n)); };
    const size_t P = (size_t) rows * g_.moe_used, H = (size_t) g_.n_embd;
    l.x = (float*) take(rows * H * 4);
    l.y = (float*) take(P * H * 4);
    l.idx = (int32_t*) take(P * 4);
    l.wgt = (float*) take(P * 4);
    l.dst = (int32_t*) take(P * 4);
    l.tok = (int32_t*) take(P * 4);
    l.start = (int32_t*) take((P + 2) * 4);
    l.n_groups = (int32_t*) take(4);
    l.ptr = (unsigned long long*) take(P * 8);
    l.x3 = p;
    return true;
}

std::unique_ptr<ExpertHelper> ExpertHelper::make(const Geometry& g, const std::vector<Layer>& layers, int device, int rows, int tile, std::string& err) {
    std::unique_ptr<ExpertHelper> h(new ExpertHelper);
    h->g_ = g;
    h->dev_ = device;
    cudaGetDevice(&h->main_);
    h->blobs_.resize(layers.size());
    h->d_blobs_.assign(layers.size(), nullptr);
    h->d_descs_.assign(layers.size(), nullptr);
    h->graphs_.assign((size_t) rows + 1, nullptr);
    const auto fail = [&](const char* what) {
        (void) cudaGetLastError();
        if (err.empty()) err = what;
        return nullptr;
    };
    if (cudaEventCreateWithFlags(&h->sent_, cudaEventDisableTiming) != cudaSuccess ||
        cudaHostAlloc((void**) &h->flags_, layers.size() * 8, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)
        return fail("out of page-locked memory for the helper card's flags");
    const core::OnDevice on(device);
    if (cudaEventCreateWithFlags(&h->done_, cudaEventDisableTiming) != cudaSuccess) return fail("the helper card's event");
    if (!h->lane(h->win_, rows, (int) layers.size(), err) || !h->lane(h->tile_, tile, 1, err)) return fail("");
    for (size_t l = 0; l < layers.size(); ++l) {
        const Layer& L = layers[l];
        if (L.helper_at.empty()) continue;
        h->blobs_[l].assign(L.helper_at.begin(), L.helper_at.end());
        const size_t nb = L.helper_at.size() * 8, nd = L.expert_desc.size() * sizeof(kernels::Exl3ExpertDesc);
        if (cudaMalloc((void**) &h->d_blobs_[l], nb) != cudaSuccess || cudaMalloc((void**) &h->d_descs_[l], nd) != cudaSuccess ||
            cudaMemcpy(h->d_blobs_[l], h->blobs_[l].data(), nb, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(h->d_descs_[l], L.expert_desc.data(), nd, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("out of memory for the helper card's expert tables");
    }
    return h;
}

ExpertHelper::~ExpertHelper() {
    if (dev_ < 0) return;
    release();
    if (sent_) cudaEventDestroy(sent_);
    const core::OnDevice on(dev_);
    for (Lane* l : {&win_, &tile_}) {
        if (l->s) cudaStreamSynchronize(l->s);
        if (l->s) cudaStreamDestroy(l->s);
        if (l->dev) cudaFree(l->dev);
        if (l->host) cudaFreeHost(l->host);
    }
    for (cudaGraphExec_t e : graphs_)
        if (e) cudaGraphExecDestroy(e);
    for (void* p : d_blobs_)
        if (p) cudaFree(p);
    for (void* p : d_descs_)
        if (p) cudaFree(p);
    if (done_) cudaEventDestroy(done_);
    if (flags_) cudaFreeHost(flags_);
}

ExpertHelper::Share ExpertHelper::at(const Lane& l, int i) const {
    uint8_t* p = l.host + (size_t) i * l.stride;
    const size_t rows = up((size_t) l.rows * g_.n_embd * 4), used = up((size_t) l.rows * g_.moe_used * 4);
    Share h;
    h.x = (float*) p;
    h.sum = (float*) (p + rows);
    h.idx = (int32_t*) (p + 2 * rows);
    h.wgt = (float*) (p + 2 * rows + used);
    return h;
}

ExpertHelper::Share ExpertHelper::share(int il, bool chunk) const {
    Share h = at(chunk ? tile_ : win_, chunk ? 0 : il);
    if (!chunk) h.flag = flags_ + 2 * (size_t) il;
    return h;
}

void ExpertHelper::body(Lane& l, int il, const Share& h, int T) {
    const int H = g_.n_embd, F = g_.moe_ff, E = g_.moe_experts, K = g_.moe_used;
    const unsigned long long* blobs = d_blobs_[(size_t) il];
    kernels::moe::share_rows(h.x, h.idx, h.wgt, blobs, true, T, K, H, l.x, l.idx, l.wgt, l.s);
    kernels::moe_plan(l.idx, T, K, E, blobs, l.ptr, l.start, l.n_groups, l.dst, l.tok, l.s);
    kernels::exl3_expert_grouped_v8_dev(H, F, d_descs_[(size_t) il], l.idx, l.ptr, l.start, l.n_groups, l.dst, l.tok, T * K, T * K, l.x, l.x3, l.y,
                                        l.s, std::min(E, T * K), 0.f, true);
    kernels::moe::share_sum(h.sum, l.y, l.wgt, l.idx, blobs, T, K, H, l.s);
}

bool ExpertHelper::window(int T, std::string& err) {
    const core::OnDevice on(dev_);
    const auto fail = [&](const char* what, cudaError_t e) {
        err = std::string("helper card: ") + what + ": " + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    };
    if (T < 1 || T > win_.rows) return fail("rows", cudaErrorInvalidValue);
    // the last window's graph has read every flag before they are lowered
    if (const cudaError_t e = cudaStreamSynchronize(win_.s); e != cudaSuccess) return fail("the last window", e);
    for (size_t i = 0; i < 2 * blobs_.size(); ++i) ((volatile uint32_t*) flags_)[i] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    cudaGraphExec_t& ge = graphs_[(size_t) T];
    if (!ge) {   // captured, never run as launched: a kernel that loads while a wait holds the card would wait for it
        kernels::PdlScope plain(false);
        cudaGraph_t graph = nullptr;
        if (const cudaError_t e = cudaStreamBeginCapture(win_.s, cudaStreamCaptureModeRelaxed); e != cudaSuccess) return fail("capture", e);
        for (int il = 0; il < (int) blobs_.size(); ++il) {
            if (!has(il)) continue;
            const Share h = share(il, false);
            kernels::wait_flag_ge(h.flag, 1, win_.s);
            body(win_, il, h, T);
            kernels::signal_flag(h.flag + 1, 1, win_.s);
        }
        cudaError_t e = cudaStreamEndCapture(win_.s, &graph);
        if (e == cudaSuccess) e = cudaGraphInstantiate(&ge, graph, 0);
        if (graph) cudaGraphDestroy(graph);
        if (e != cudaSuccess) {
            ge = nullptr;
            return fail("capture", e);
        }
    }
    if (const cudaError_t e = cudaGraphLaunch(ge, win_.s); e != cudaSuccess) return fail("window", e);
    return true;
}

void ExpertHelper::release() {
    if (!flags_) return;
    for (size_t i = 0; i < 2 * blobs_.size(); ++i) ((volatile uint32_t*) flags_)[i] = 1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void ExpertHelper::chunk(int il, int n, cudaStream_t s) {
    cudaEventRecord(sent_, s);
    const core::OnDevice on(dev_);
    kernels::PdlScope plain(false);
    cudaStreamWaitEvent(tile_.s, sent_, 0);
    body(tile_, il, at(tile_, 0), n);
    cudaEventRecord(done_, tile_.s);
}

void ExpertHelper::chunk_wait(cudaStream_t s) { cudaStreamWaitEvent(s, done_, 0); }

}  // namespace xolotl::dense
