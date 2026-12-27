// src/models/deepseek41/prompt_host.cpp - see prompt_host.hpp.
#include "models/deepseek41/prompt_host.hpp"

#include "xolotl/ggml/ggml.h"
#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/cpu/native_expert.hpp"
#include "xolotl/models/deepseek41/kernels.hpp"
#include "xolotl/models/deepseek41/vision.hpp"
#include "xolotl/platform/memory.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/prefill_plan.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <numeric>
#include <type_traits>

namespace xolotl::models::deepseek41 {

uint64_t staged_stride(const ExpertLayer& e) {
    uint64_t unit = 1;
    auto take = [&](int t) {
        // EXL3 / STQ-Trellis types are outside ggml's type table (ggml_type_size == 0): align to 256 bytes.
        const uint64_t bs = (kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t))
                                ? 256ull
                                : (uint64_t) ggml_type_size((ggml_type) t);
        if (bs > 1) unit = unit / std::gcd(unit, bs) * bs;
    };
    take(e.gu_type);
    take(e.d_type);
    return (e.blob_bytes + unit - 1) / unit * unit;
}

bool PromptHost::read_cpu_inputs(const float* x, size_t n, const std::vector<int32_t>& tokens, void* stream) const {
    const size_t count = tokens.size();
    if (count == 0) return true;
    if (count > (size_t) share_rows) return false;
    std::vector<void*> dst(count);
    std::vector<const void*> src(count);
    std::vector<size_t> bytes(count, n * sizeof(float));
    for (size_t i = 0; i < count; ++i) {
        dst[i] = hrows + i * n;
        src[i] = x + (size_t) tokens[i] * n;
    }
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t first = 0;
    const auto st = (cudaStream_t) stream;
#if CUDART_VERSION < 13000
    // CUDA 12.9 takes mutable source pointers and an extra failure index.
    size_t failed = 0;
    const cudaError_t submitted = cudaMemcpyBatchAsync(dst.data(), const_cast<void**>(src.data()), bytes.data(),
                                                       count, &attr, &first, 1, &failed, st);
#else
    const cudaError_t submitted = cudaMemcpyBatchAsync(dst.data(), src.data(), bytes.data(), count, &attr, &first, 1, st);
#endif
    // Drain even on a failed submission before the caller can reuse the shared pinned rows.
    const cudaError_t completed = cudaStreamSynchronize(st);
    return submitted == cudaSuccess && completed == cudaSuccess;
}

PromptHost::~PromptHost() {
    for (void* p : {(void*) ring, (void*) peer_ahead, (void*) stage[0], (void*) stage[1], (void*) hrows, (void*) engram_rows})
        if (p) cudaFreeHost(p);
    platform::free_aligned(act);
}

bool PromptHost::open(const DsModel& m, int pieces, int slots, bool vision, std::string& err) {
    const Geometry& g = m.geo();
    const size_t n = (size_t) g.n_embd;
    bool all_stq = !m.pack().experts.empty();
    for (const ExpertLayer& e : m.pack().experts) {
        slot = std::max<size_t>(slot, (size_t) staged_stride(e));
        const bool is_stq = kernels::cpu::exl3_supported(e.gu_type) || kernels::cpu::stq_pair_supported(e.gu_type);
        all_stq = all_stq && is_stq;
    }
    const size_t stage_cap = all_stq ? 1 : (size_t) prefillp::kStageExperts;
    // The CPU takes at most as many rows as there are pinned experts. Each distinct input serves at least one row.
    // The EXL3 path measures the CPU's part against the link instead (routed_stq); its activations stay floats.
    share_rows = all_stq ? prefillp::kStqShareRows : std::min(g.n_expert, prefillp::kShareRows);
    act_stride = std::max(kernels::cpu::kNativeActBytes, all_stq ? n * sizeof(float) : 0);
    auto pin = [&](auto*& p, size_t bytes, unsigned flags) {
        if (bytes == 0) return true;
        void* v = nullptr;
        if (cudaHostAlloc(&v, bytes, flags) != cudaSuccess) return false;
        p = (std::remove_reference_t<decltype(p)>) v;
        pinned_ += bytes;
        return true;
    };
    constexpr unsigned kPortable = cudaHostAllocPortable, kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
    ring_pieces = pieces;
    bool ok = pin(ring, (size_t) pieces * slot, kPortable) &&
              pin(stage[0], stage_cap * slot, kPortable) &&
              pin(stage[1], stage_cap * slot, kPortable) &&
              pin(hrows, (size_t) share_rows * n * sizeof(float), kMapped);
    act = ok ? (uint8_t*) platform::alloc_aligned(act_stride * (size_t) share_rows, 64) : nullptr;
    if (ok && act && all_stq && !pin(peer_ahead, (size_t) peer_ahead_bytes, kPortable)) {   // a chunk does without
        cudaGetLastError();
        peer_ahead = nullptr;
    }
    if (!peer_ahead) peer_ahead_bytes = 0;
    if (!ok || !act) {
        cudaGetLastError();
        err = "deepseek41: out of host memory for the prompt path's buffers";
        return false;
    }
    bytes_ = pinned_ + act_stride * (size_t) share_rows;
    // pages written once now, so the free memory the tier reads already lacks them
    auto take = [&](auto& v, size_t count) {
        v.assign(count, 0);
        bytes_ += count * sizeof(v[0]);
    };
    take(embed, (size_t) prefillp::kEmbedRows * kHcMult * n);
    const EngramInfo& en = m.pack().engram;
    if (!en.layers.empty()) {
        const size_t cols = (size_t) en.hash.n_cols();
        // pinned: the staging pieces' H2D copies must be able to run under the layers beside them
        const size_t rows_bytes = (size_t) prefillp::kEngramRows * cols * en.row_values * sizeof(float);
        if (!pin(engram_rows, rows_bytes, kPortable)) {
            err = "deepseek41: out of host memory for the Engram staging pieces";
            return false;
        }
        bytes_ += rows_bytes;
        engram_layer = (size_t) m.prompt_dims().max_chunk * cols * en.row_bytes;
        for (std::vector<uint8_t>& r : engram_raw) take(r, engram_layer * en.layers.size());
    }
    // a picture's decode and patch rows grow in its slot's vectors while it is read and are freed with images_done: standing
    // buffers sized for the largest picture would take RAM from the experts' homes at rest
    if (vision) images_.resize((size_t) slots);
    return true;
}

bool PromptHost::set_ring(int pieces, std::string& err) {
    if (pieces == ring_pieces) return true;
    if (ring) cudaFreeHost(ring);
    pinned_ -= (uint64_t) ring_pieces * slot;
    bytes_ -= (uint64_t) ring_pieces * slot;
    ring = nullptr;
    ring_pieces = 0;
    if (pieces > 0 && cudaHostAlloc((void**) &ring, (size_t) pieces * slot, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        ring = nullptr;
        err = "deepseek41: out of host memory for the prompt path's ring";
        return false;
    }
    ring_pieces = pieces;
    pinned_ += (uint64_t) pieces * slot;
    bytes_ += (uint64_t) pieces * slot;
    return true;
}

PromptHost::Image* PromptHost::take_image() {
    return images_taken_ < (int) images_.size() ? &images_[(size_t) images_taken_++] : nullptr;
}

}  // namespace xolotl::models::deepseek41
