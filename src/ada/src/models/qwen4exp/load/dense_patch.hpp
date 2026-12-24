// src/models/qwen4exp/load/dense_patch.hpp - fine-tunes of the dense projections, mixed in while the model loads.
//
// Two files, each optional, both named by the environment:
//   XOLOTL_TENSOR_OVERRIDE  a GGUF of whole projections (Q8_0) that stand in for the pack's
//   XOLOTL_LORA_STACK       an "LST1" file of low-rank deltas: y += B (A x) per layer and projection
// They change the pack's int8 projections (meta.dense_i8) only.  A changed tensor W is the override's rows, else the
// pack's codes times their scales; W += B A; then each row is rounded to int8 again (scale amax / 127, codes to nearest,
// ties to even: the converter's rule).  The engine then runs as with any pack: no extra work per token, no extra VRAM.
//
// The start's one pass reads what a card's changed tensors need into host memory, a step of the plan mixes them, and
// the pass copies the result to the card.  Host only: no CUDA here.
#pragma once

#include "dense_i8.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace xolotl::models::qwen4exp {

/// One row of a mix, `in` values wide: x += the r deltas, then x -> codes and its scale.  False: a non-finite value.
bool dense_patch_row(float* x, uint64_t in, const float* b_row, const float* a, uint64_t r, int8_t* codes, float* scale);
/// `rows` rows of Q8_0 blocks (34 bytes per 32 values: an fp16 scale, 32 codes) as floats.
void dense_patch_q8_0(const uint8_t* blocks, uint64_t values, float* out);

class DensePatch {
public:
    /// What changes a tensor.  The ranges are absolute in their files.
    struct Source {
        uint64_t q8_off = 0, q8_bytes = 0;   ///< its rows in the override (0 bytes: the pack's own)
        uint64_t a_off = 0;                  ///< float A[r][in]
        uint64_t b_off = 0;                  ///< float B[out][r]
        uint64_t r = 0;                      ///< the rank (0: no delta)
    };

    /// Reads the heads of the two files ("" for none) against the pack's int8 projections.  False with `err` on a file
    /// that does not read, or that holds a tensor this pack has no int8 projection for.
    bool open(const std::string& lora_stack, const std::string& tensor_override, const std::vector<DenseI8::Tensor>& tensors,
              std::string& err);
    /// open() with the files the environment names.
    bool open_env(const std::vector<DenseI8::Tensor>& tensors, std::string& err);

    bool empty() const { return by_name_.empty(); }
    const Source* find(const std::string& name) const {
        const auto it = by_name_.find(name);
        return it == by_name_.end() ? nullptr : &it->second;
    }
    size_t changed() const { return by_name_.size(); }
    /// "130 tensors: 100 of FILE, 250 deltas of FILE" for the start's log.
    std::string describe() const;

    /// The changed tensors of one plan: their reads, their mixing, and the memory both use.
    class Batch {
    public:
        Batch(const DensePatch& patch, std::string pack_path, uint64_t section_offset)
            : patch_(&patch), pack_(std::move(pack_path)), section_(section_offset) {}
        /// Queues what `t` (changed by `s`) needs on `reads`.  Its codes, then its scales, are at the returned address
        /// once the plan's step has run.
        const uint8_t* add(const DenseI8::Tensor& t, const Source& s, xolotl::core::LoadPlan& reads);
        /// Mixes every tensor on all of the machine's cores.
        bool run(std::string& err);
        size_t size() const { return jobs_.size(); }

    private:
        struct Job {
            const DenseI8::Tensor* t = nullptr;
            Source s;
            std::unique_ptr<uint8_t[]> base;    ///< the override's blocks, or the pack's codes and scales
            std::unique_ptr<float[]> a, b;
            std::unique_ptr<uint8_t[]> out;     ///< codes, then scales, as the card holds them
        };
        const DensePatch* patch_;
        std::string pack_;
        uint64_t section_;
        std::vector<Job> jobs_;
    };

    /// A batch that lives until release(): its step runs inside the start's pass, and so do the copies after it.
    Batch* batch(const std::string& pack_path, uint64_t section_offset) const;
    /// Frees the batches' host memory (the start's pass is over).
    void release() const;
    /// Names the mixed weights: a hash over every changed tensor's codes and scales, 0 when nothing is changed.  What
    /// the disk conversation cache keys its state with.  Valid once the start's pass is over.
    uint64_t identity() const;

private:
    std::map<std::string, Source> by_name_;
    std::string stack_, override_;
    size_t deltas_ = 0, whole_ = 0;
    mutable std::vector<std::unique_ptr<Batch>> batches_;
    mutable std::mutex mu_;
    mutable std::map<std::string, uint64_t> hashes_;
};

}  // namespace xolotl::models::qwen4exp
