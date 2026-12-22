// src/models/mistral5/prompt_iq.cpp - group a chunk's IQ routes and stream only their weights.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "models/mistral5/prompt_iq.hpp"
#include "models/mistral5/session_internal.hpp"

namespace basalt::models::mistral5 {
namespace {

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("prompt experts: ") + cudaGetErrorString(e));
}

}  // namespace

void PromptPath::iq_experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    using namespace iq;
    const Geometry& g = m_.geo();
    const ExpertLayer& layer = m_.pack().experts[(size_t) l];
    const int pairs = rows * g.n_used;
    const uint64_t slot = m_.stage_slot();
    auto& tier = *m_.tier();
    Work& w = *w_;
    std::vector<int32_t> choices(pairs);
    check(cudaMemcpyAsync(choices.data(), ids, pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    check(cudaStreamSynchronize(st));
    const size_t stride = kernels::native_q8_1_bytes(g.n_latent);
    for (int r = 0; r < rows; r += 256)
        kernels::native_quantize_q8_1(lat + (size_t) r * g.n_latent, (uint8_t*) w.exq + r * stride, g.n_latent,
                                     std::min(256, rows - r), st);

    auto plan = group_routes(choices, g.n_expert, g.n_used, stage_n_, [&](int e) {
        const auto src = tier.locate(l, e);
        return src.dev ? Card : src.pinned ? Ram : File;
    });
    used_ += plan.used;
    auto& groups = plan.groups;
    check(cudaMemcpyAsync(w.ex_dst, plan.dst.data(), pairs * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(w.ex_tok, plan.tok.data(), pairs * sizeof(int32_t), cudaMemcpyHostToDevice, st));

    // Start the first disk batch before the resident work. The copy event protects the host
    // buffer, the done event protects its device counterpart. A failed read never reaches compute.
    core::FileReads* reader = file_buf_ ? tier.prompt_reader() : nullptr;
    // An exception after prefetch must not leave a write into a buffer reused by the next prompt.
    struct Drain {
        core::FileReads* reader;
        ~Drain() {
            std::string ignored;
            if (reader && reader->busy()) reader->wait(ignored);
        }
    } drain{reader};
    const auto read = [&](size_t i) {
        if (!reader || i >= groups.size()) return;
        const Group& h = groups[i];
        const size_t b = i & 1;
        check(cudaEventSynchronize(copied_[b]));
        std::vector<core::FileReads::Blob> blobs;
        for (int j = 0; j < h.n; ++j)
            blobs.push_back({m_.pack().experts_range.offset + layer.offset + h.id[j] * layer.blob_bytes,
                             layer.blob_bytes, file_buf_ + (b * stage_n_ + j) * slot});
        reader->start(blobs);
    };
    size_t first_file = 0;
    while (first_file < groups.size() && groups[first_file].home != File) ++first_file;
    read(first_file);
    std::vector<void*> to;
    std::vector<const void*> from;
    std::vector<size_t> bytes;
    for (size_t i = 0; i < groups.size(); ++i) {
        Group& h = groups[i];
        const size_t b = i & 1;
        const int entries = h.start[h.n];
        if (h.home == Card) {
            for (int j = 0; j < h.n; ++j) h.ptr[j] = (unsigned long long) tier.locate(l, h.id[j]).dev;
        } else {
            if (h.home == File) {
                std::string err;
                if (reader && !reader->wait(err)) throw std::runtime_error(err);
                file_count_ += h.n;
            }
            transfers_ += h.n;
            check(cudaStreamWaitEvent(copy_, done_[b], 0));
            to.clear();
            from.clear();
            bytes.clear();
            for (int j = 0; j < h.n; ++j) {
                const size_t offset = (b * stage_n_ + j) * slot;
                h.ptr[j] = (unsigned long long) (staging_ + offset);
                const uint8_t* src = h.home == File && reader ? file_buf_ + offset : tier.host_blob(l, h.id[j]);
                if (!src) throw std::runtime_error("missing host expert");
                to.push_back(staging_ + offset);
                from.push_back(src);
                bytes.push_back(layer.blob_bytes);
            }
            const bool registered = h.home == File ? reader != nullptr : tier.registered_layer(l);
            if (registered && batch_ok_[1]) batch_ok_[1] = core::memcpy_batch_async(to, from, bytes, copy_);
            if (!registered || !batch_ok_[1])
                for (int j = 0; j < h.n; ++j)
                    check(cudaMemcpyAsync(to[j], from[j], bytes[j], cudaMemcpyHostToDevice, copy_));
            check(cudaEventRecord(copied_[b], copy_));
            check(cudaStreamWaitEvent(st, copied_[b], 0));
            if (h.home == File) read(i + 1);
        }
        check(cudaMemcpyAsync(w.ex_ptr, h.ptr, h.n * sizeof(h.ptr[0]), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(w.ex_start, h.start, (h.n + 2) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(w.ex_ng, &h.n, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        kernels::native_expert_grouped(layer.layout, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst + h.first, w.ex_tok + h.first,
                                       h.n, entries, w.exq, w.ex_scr, out, st);
        if (h.home != Card) check(cudaEventRecord(done_[b], st));
    }
}

}  // namespace basalt::models::mistral5
