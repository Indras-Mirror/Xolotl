// src/models/deepseek41/prompt_record.cpp - see prompt_record.hpp.
#include "models/deepseek41/prompt_record.hpp"

#include "xolotl/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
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

StateMeans* StateMeans::from_env(int n_embd, int n_layers) {
    static std::unique_ptr<StateMeans> one;
    if (one) return one.get();
    const char* const e = std::getenv("XOLOTL_STATE_MEANS");
    if (e == nullptr || *e == 0) return nullptr;
    const std::string s = e;
    const size_t c = s.rfind(':');
    std::unique_ptr<StateMeans> m(new StateMeans);
    if (c == std::string::npos || std::sscanf(s.c_str() + c + 1, "%d,%d,%d", &m->open_, &m->close_, &m->tail_) < 2 || m->tail_ < 1) {
        log::warn("xolotl deepseek41", "XOLOTL_STATE_MEANS=%s: not FILE:OPEN,CLOSE[,TAIL], off", e);
        return nullptr;
    }
    m->file_ = s.substr(0, c);
    m->n_embd_ = n_embd;
    m->n_layers_ = n_layers;
    m->sums_.assign((size_t) 2 * (size_t) n_layers * (size_t) n_embd, 0.0);
    m->norms_.assign((size_t) 2 * (size_t) n_layers, 0.0);
    log::info("xolotl deepseek41", "state means: on, %s", m->file_.c_str());
    one = std::move(m);
    return one.get();
}

bool StateMeans::begin(const int32_t* tokens, int T) {
    T_ = 0;
    const int32_t* const last = tokens + T;
    const int32_t* const o = std::find(tokens, last, open_);
    const int32_t* const c = o == last ? last : std::find(o, last, close_);
    if (c == last || c - o - 1 <= 2 * tail_) return false;
    a_ = (int) (o - tokens) + 1;
    b_ = (int) (c - tokens);
    T_ = T;
    return true;
}

void StateMeans::rows(int layer, const float* rows, void* stream) {
    const size_t n = (size_t) n_embd_, k = (size_t) (b_ - a_);
    if (T_ == 0) return;
    f32_.resize(k * n);
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess ||
        cudaMemcpy(f32_.data(), rows + (size_t) a_ * n, k * n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        log::warn("xolotl deepseek41", "state means: the card's rows could not be read, off for this prompt");
        T_ = 0;
        return;
    }
    for (size_t t = 0; t < k; ++t) {
        const int tail = (int) (k - t) <= tail_;
        const float* const r = f32_.data() + t * n;
        double* const s = sums_.data() + ((size_t) tail * (size_t) n_layers_ + (size_t) layer) * n;
        double q = 0;
        for (size_t i = 0; i < n; ++i) s[i] += r[i], q += (double) r[i] * r[i];
        norms_[(size_t) tail * (size_t) n_layers_ + (size_t) layer] += std::sqrt(q);
    }
}

void StateMeans::end() {
    if (T_ == 0) return;
    tokens_[0] += b_ - a_ - tail_;
    tokens_[1] += tail_;
    std::FILE* const f = std::fopen((file_ + ".part").c_str(), "wb");
    const int32_t h[2] = {n_embd_, n_layers_};
    const bool ok = f && std::fwrite("STM1", 4, 1, f) == 1 && std::fwrite(h, sizeof h, 1, f) == 1 && std::fwrite(tokens_, sizeof tokens_, 1, f) == 1 &&
                    std::fwrite(sums_.data(), 8, sums_.size(), f) == sums_.size() && std::fwrite(norms_.data(), 8, norms_.size(), f) == norms_.size();
    std::error_code ec;
    if (f && std::fclose(f) == 0 && ok) std::filesystem::rename(file_ + ".part", file_, ec);
    if (!ok || ec) log::warn("xolotl deepseek41", "state means: cannot write %s", file_.c_str());
}

}  // namespace xolotl::models::deepseek41
