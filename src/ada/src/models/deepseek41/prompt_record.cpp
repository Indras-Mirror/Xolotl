// src/models/deepseek41/prompt_record.cpp - see prompt_record.hpp.
#include "models/deepseek41/prompt_record.hpp"

#include "xolotl/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace xolotl::models::deepseek41 {

std::unique_ptr<PromptRecord> PromptRecord::from_env(int n_embd, int n_layers, int k) {
    const char* const dir = std::getenv("XOLOTL_PROMPT_RECORD");
    if (dir == nullptr || *dir == 0) return nullptr;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        log::warn("xolotl deepseek41", "prompt record: off, cannot make %s (%s)", dir, ec.message().c_str());
        return nullptr;
    }
    std::unique_ptr<PromptRecord> r(new PromptRecord);
    r->dir_ = dir;
    r->h_.n_embd = n_embd;
    r->h_.n_layers = n_layers;
    r->h_.k = k;
    for (const auto& f : std::filesystem::directory_iterator(dir, ec))   // goes on behind what is there
        if (f.path().extension() == ".rec") r->next_ = std::max<int64_t>(r->next_, std::atoll(f.path().stem().string().c_str()) + 1);
    log::info("xolotl deepseek41", "prompt record: on, every prompt chunk goes to %s", dir);
    return r;
}

int PromptRecord::slot(int layer) {
    for (int i = 0; i < 3; ++i)
        if (kTarget[i] == layer) return i;
    return -1;
}

void PromptRecord::begin(const int32_t* tokens, int T, int64_t pos0) {
    h_.T = T;
    h_.pos0 = pos0;
    tokens_.assign(tokens, tokens + T);
    bf16_.assign((size_t) 4 * (size_t) T * (size_t) h_.n_embd, 0);
    experts_.assign((size_t) h_.n_layers * (size_t) T * (size_t) h_.k, -1);
}

void PromptRecord::rows(int slot, const float* rows, void* stream) {
    const size_t n = (size_t) h_.T * (size_t) h_.n_embd;
    f32_.resize(n);
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess ||
        cudaMemcpy(f32_.data(), rows, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        h_.T = 0;   // end() writes nothing
        return;
    }
    uint16_t* const out = bf16_.data() + (size_t) slot * n;
    for (size_t i = 0; i < n; ++i) {   // round to nearest, ties to even
        uint32_t u;
        std::memcpy(&u, &f32_[i], 4);
        out[i] = (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
    }
}

void PromptRecord::experts(int layer, const int32_t* ids, void* stream) {
    const size_t n = (size_t) h_.T * (size_t) h_.k;
    ids_.resize(n);
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess ||
        cudaMemcpy(ids_.data(), ids, n * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        h_.T = 0;
        return;
    }
    int16_t* const out = experts_.data() + (size_t) layer * n;
    for (size_t i = 0; i < n; ++i) out[i] = (int16_t) ids_[i];
}

void PromptRecord::end() {
    if (h_.T == 0) {
        log::warn("xolotl deepseek41", "prompt record: a chunk could not be read from the card, not written");
        return;
    }
    char name[32];
    std::snprintf(name, sizeof name, "%06lld.rec", (long long) next_);
    const std::filesystem::path p = std::filesystem::path(dir_) / name, part = std::filesystem::path(dir_) / (std::string(name) + ".part");
    std::FILE* const f = std::fopen(part.string().c_str(), "wb");
    const auto put = [&](const auto& v) { return std::fwrite(v.data(), sizeof(v[0]), v.size(), f) == v.size(); };
    const bool ok = f && std::fwrite(&h_, sizeof h_, 1, f) == 1 && put(tokens_) && put(bf16_) && put(experts_);
    std::error_code ec;
    if (f && std::fclose(f) == 0 && ok) std::filesystem::rename(part, p, ec);
    if (!ok || ec) {
        std::filesystem::remove(part, ec);
        log::warn("xolotl deepseek41", "prompt record: cannot write %s (is the drive full?)", p.string().c_str());
        return;
    }
    ++next_;
}

}  // namespace xolotl::models::deepseek41
