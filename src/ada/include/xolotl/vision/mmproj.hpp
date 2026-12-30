// xolotl/vision/mmproj.hpp - the vision projector file (GGUF, architecture "clip"): hyper-parameters and tensors.
//
// Opened read-only and mapped; tensor data stays in the mapping.  Only the layout the Qwen3-VL style encoder uses
// is checked, and a file that does not match is refused with the reason.
#pragma once

#include "xolotl/core/model_file.hpp"
#include "xolotl/platform/mapped_file.hpp"

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace xolotl::vision {

struct TensorRef {
    std::string name;
    uint32_t type = 0;               ///< ggml type id: 0 F32, 1 F16, 30 BF16
    std::vector<int64_t> ne;         ///< ggml order: ne[0] is the contiguous axis
    const void* data = nullptr;
    size_t bytes = 0;
    int64_t elems() const { int64_t n = 1; for (int64_t d : ne) n *= d; return n; }
};

struct Hparams {
    int image_size = 0, patch = 0, embd = 0, ffn = 0, layers = 0, heads = 0, merge = 0, proj = 0;
    int min_pixels = 0;   ///< smallest input area in pixels, when the file states one
    float eps = 0.f;
    float rope_theta = 0.f;   ///< the rotary base, when the file states one (clip.vision.rope.freq_base)
    float mean[3] = {0, 0, 0}, std[3] = {1, 1, 1};
};

class Mmproj {
public:
    Mmproj() = default;
    ~Mmproj();
    Mmproj(const Mmproj&) = delete;
    Mmproj& operator=(const Mmproj&) = delete;

    /// Reads the projector GGUF at `range` in place (a whole file, or the `vision/mmproj` section of a .xolotl; mapped
    /// when the file system refuses unbuffered reads), parses the header and checks it is the `projector` type.  False
    /// with `err` otherwise.
    /// With map_only, read directly from the file view without allocating a second copy beside a running model.
    bool open(const core::FileRange& range, std::string& err, const char* projector = "qwen3vl_merger", bool map_only = false);

    /// Drops the file's bytes: tensor pointers are invalid afterwards, hp() stays.  For callers that copied the weights.
    void release();

    const Hparams& hp() const { return hp_; }
    /// The bytes of all tensors: what an encoder that uploads them takes of a card.
    size_t tensor_bytes() const {
        size_t n = 0;
        for (const auto& t : tensors_) n += t.second.bytes;
        return n;
    }
    /// The `projector` the file was opened as (the name its model asked for).
    const std::string& projector() const { return projector_; }
    /// A tensor by name; null when absent.
    const TensorRef* find(const std::string& name) const;
    /// A required tensor of the given type and element count (ne product); null with `err` set otherwise.  A BF16 or F32
    /// request for an F16 tensor (an F16 projector file) is served from a converted copy, made once on first use.
    const TensorRef* need(const std::string& name, uint32_t type, int64_t elems, std::string& err) const;

private:
    void* map_ = nullptr;
    platform::MappedFile mapping_;   ///< the file's view, when `map_` is one
    bool mapped_ = false;   ///< `map_` is a file mapping (else allocated memory the file was read into)
    size_t size_ = 0;
    Hparams hp_;
    std::string projector_;
    std::map<std::string, TensorRef> tensors_;
    struct Converted {
        TensorRef ref;
        std::vector<uint16_t> bf16;
        std::vector<float> f32;
    };
    mutable std::mutex conversion_mu_;
    mutable std::map<std::pair<std::string, uint32_t>, Converted> converted_;
};

}  // namespace xolotl::vision
