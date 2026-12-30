// src/models/minicpmo/parts.cpp - parts.hpp.
#include "models/minicpmo/parts.hpp"

#include <cuda_runtime.h>

#include <cstring>

namespace xolotl::models::minicpmo {

bool Parts::open(const core::FileRange& range, std::string& err) {
    uint64_t n = 0;
    std::string text;
    if (!core::read_range_at(range, 0, &n, 8, err)) return false;
    if (n > (64ull << 20)) {
        err = "not a safetensors file";
        return false;
    }
    text.resize(n);
    core::Json head;
    if (!core::read_range_at(range, 8, text.data(), n, err) || !core::parse_json(text.data(), n, head, err)) return false;
    for (const auto& [name, v] : head.members) {
        if (name == "__metadata__") continue;
        const core::Json *dtype = v.get("dtype"), *shape = v.get("shape"), *at = v.get("data_offsets");
        if (!dtype || !shape || !at || at->items.size() != 2) {
            err = name + ": a bad safetensors entry";
            return false;
        }
        Tensor t;
        t.dtype = dtype->s;
        for (const core::Json& d : shape->items) t.shape.push_back(d.i64());
        t.offset = 8 + n + at->items[0].u64();
        t.bytes = at->items[1].u64() - at->items[0].u64();
        t_[name] = std::move(t);
    }
    range_ = range;
    return true;
}

const Parts::Tensor* Parts::find(const std::string& name) const {
    const auto it = t_.find(name);
    return it == t_.end() ? nullptr : &it->second;
}

bool Parts::read(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape, std::vector<uint8_t>& out, std::string& err) const {
    const Tensor* t = find(name);
    uint64_t want = dtype == "BF16" || dtype == "F16" ? 2 : 4;
    for (const int64_t d : shape) want *= (uint64_t) d;
    if (t == nullptr || t->dtype != dtype || t->shape != shape || t->bytes != want) {
        err = name + (t == nullptr ? ": not in the file" : ": not the type or shape this model has");
        return false;
    }
    out.resize(t->bytes);
    return core::read_range_at(range_, t->offset, out.data(), t->bytes, err);
}

Weights::~Weights() {
    if (base_ != nullptr) cudaFree(base_);
}

bool Weights::load(const Parts& parts, std::string& err) {
    std::vector<uint64_t> at;
    for (const Want& w : want_) {
        uint64_t n = w.dtype == "F32" ? 4 : 2;
        for (const int64_t d : w.shape) n *= (uint64_t) d;
        at.push_back(bytes_);
        bytes_ += (n + 255) & ~255ull;
    }
    if (cudaMalloc((void**) &base_, bytes_) != cudaSuccess) {
        (void) cudaGetLastError();
        base_ = nullptr;
        err = "out of device memory (" + std::to_string(bytes_ >> 20) + " MiB)";
        return false;
    }
    std::vector<uint8_t> data;
    for (size_t i = 0; i < want_.size(); ++i) {
        if (!parts.read(want_[i].name, want_[i].dtype, want_[i].shape, data, err)) return false;
        if (cudaMemcpy(base_ + at[i], data.data(), data.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = want_[i].name + ": the copy to the card failed";
            return false;
        }
        *want_[i].dst = base_ + at[i];
    }
    want_.clear();
    return true;
}

}  // namespace xolotl::models::minicpmo
