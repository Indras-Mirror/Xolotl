// src/models/minicpmo/parts.hpp - the small models' tensors: a safetensors file, or a pack's section that holds one.
#pragma once

#include "models/minicpmo/ops.hpp"
#include "xolotl/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace xolotl::models::minicpmo {

class Parts {
public:
    struct Tensor {
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t offset = 0, bytes = 0;   ///< inside the range
    };
    bool open(const core::FileRange& range, std::string& err);
    const Tensor* find(const std::string& name) const;
    /// The tensor's bytes; false with `err` when it is not there or not `dtype` of `shape`.
    bool read(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape, std::vector<uint8_t>& out, std::string& err) const;

private:
    core::FileRange range_;
    std::map<std::string, Tensor> t_;
};

/// Tensors of a part on the current card, one allocation.
class Weights {
public:
    ~Weights();
    Weights() = default;
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;
    /// Asks for a tensor: `*dst` is its place on the card once load() has run.
    void want(const std::string& name, const std::vector<int64_t>& shape, const uint16_t** dst) { want_.push_back({name, "BF16", shape, (const void**) dst}); }
    void want(const std::string& name, const std::vector<int64_t>& shape, const ops::Half** dst) { want_.push_back({name, "F16", shape, (const void**) dst}); }
    void want(const std::string& name, const std::vector<int64_t>& shape, const float** dst) { want_.push_back({name, "F32", shape, (const void**) dst}); }
    bool load(const Parts& parts, std::string& err);
    uint64_t bytes() const { return bytes_; }

private:
    struct Want {
        std::string name, dtype;
        std::vector<int64_t> shape;
        const void** dst;
    };
    std::vector<Want> want_;
    uint8_t* base_ = nullptr;
    uint64_t bytes_ = 0;
};

}  // namespace xolotl::models::minicpmo
