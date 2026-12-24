// src/models/qwen4exp/load/dense_i8.hpp - the pack's int8 projections (meta.dense_i8) by layer: which card holds a
// tensor and where it lies in that card's block. A layer's rows go to the card that runs the layer (with a layer split,
// each stage holds only its own layers' rows, as it holds only their other dense weights); a tensor outside every layer
// goes with CUDA0. The plan is host only; place() queues the reads and points the weight table at the block.
#pragma once

#include "xolotl/core/model_file.hpp"

#include <cstdint>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

namespace xolotl::core {
class LoadPlan;
class WeightTable;
}  // namespace xolotl::core

namespace xolotl::models::qwen4exp {

class DensePatch;

class DenseI8 {
public:
    struct Tensor {
        std::string name;
        int64_t layer = -1;                 ///< its blk.N; -1: outside every layer
        uint64_t offset = 0, scales_offset = 0;   ///< in the section
        uint64_t in = 0, out = 0;
        uint64_t codes_bytes() const { return (in * out + kAlign - 1) / kAlign * kAlign; }
        uint64_t scales_bytes() const { return (out * 4 + kAlign - 1) / kAlign * kAlign; }
        uint64_t bytes() const { return codes_bytes() + scales_bytes(); }
    };
    /// A tensor placed in a card's block: its codes at `at`, its scales right after them.
    struct Placed {
        const Tensor* t = nullptr;
        uint64_t at = 0;
    };
    static constexpr uint64_t kAlign = 256;

    static int64_t layer_of(const std::string& name) {
        if (name.rfind("blk.", 0) != 0) return -1;
        char* end = nullptr;
        const long l = std::strtol(name.c_str() + 4, &end, 10);
        return end != name.c_str() + 4 && *end == '.' ? l : -1;
    }

    /// The tensors of meta.dense_i8 that `index_names` holds (the draft layer's are bound with it). No meta.dense_i8:
    /// an empty plan. False with `err` on a record without its fields.
    bool open(const xolotl::core::Json* di, const std::set<std::string>& index_names, std::string& err) {
        t_.clear();
        section_.clear();
        if (di == nullptr) return true;
        const xolotl::core::Json* sec = di->get("section");
        const xolotl::core::Json* tensors = di->get("tensors");
        if (sec == nullptr || !sec->is_string() || tensors == nullptr || !tensors->is_object()) {
            err = "dense_i8: the index names no section or tensors";
            return false;
        }
        section_ = sec->s;
        for (const auto& [name, e] : tensors->members) {
            if (!index_names.count(name)) continue;
            const xolotl::core::Json *off = e.get("offset"), *so = e.get("scales_offset"), *in = e.get("in"), *out = e.get("out");
            if (off == nullptr || so == nullptr || in == nullptr || out == nullptr) {
                err = "dense_i8: " + name + " lacks its offset, scales_offset, in or out";
                return false;
            }
            Tensor t;
            t.name = name;
            t.layer = layer_of(name);
            t.offset = off->u64();
            t.scales_offset = so->u64();
            t.in = in->u64();
            t.out = out->u64();
            t_.push_back(std::move(t));
        }
        return true;
    }

    /// Fine-tunes mixed into the tensors place() queues (dense_patch.hpp; null: none).
    void set_patch(const DensePatch* patch) { patch_ = patch; }

    bool empty() const { return t_.empty(); }
    const std::string& section() const { return section_; }
    const std::vector<Tensor>& tensors() const { return t_; }

    /// Whether the card that runs layers [lb, le) holds `t` (`outside`: it is CUDA0, which holds the rest).
    static bool holds(const Tensor& t, int64_t lb, int64_t le, bool outside) {
        return t.layer < 0 ? outside : t.layer >= lb && t.layer < le;
    }
    /// The block of the card that runs layers [lb, le): its tensors in order, each at its offset in the block.
    std::vector<Placed> place_plan(int64_t lb, int64_t le, bool outside) const {
        std::vector<Placed> p;
        uint64_t at = 0;
        for (const Tensor& t : t_)
            if (holds(t, lb, le, outside)) {
                p.push_back({&t, at});
                at += t.bytes();
            }
        return p;
    }
    uint64_t bytes(int64_t lb, int64_t le, bool outside) const {
        uint64_t n = 0;
        for (const Tensor& t : t_)
            if (holds(t, lb, le, outside)) n += t.bytes();
        return n;
    }
    /// Per layer (n_layers entries) and outside every layer.
    void bytes_by_layer(int64_t n_layers, std::vector<uint64_t>& per, uint64_t& outside) const {
        per.assign((size_t) n_layers, 0);
        outside = 0;
        for (const Tensor& t : t_) {
            if (t.layer >= 0 && t.layer < n_layers) per[(size_t) t.layer] += t.bytes();
            else outside += t.bytes();
        }
    }

    /// Places the block of layers [lb, le) at `block` (bytes(lb, le, outside) of memory of device `dev`): every read
    /// queued on `reads`, each tensor's row in `wt` pointing at its codes and scales and, with `q8_1` (a decode's
    /// activation scratch on that device), the projections decode reads also as native int8-row matrices.
    bool place(const xolotl::core::ModelFile& mf, xolotl::core::WeightTable& wt, uint8_t* block, int64_t lb, int64_t le,
               bool outside, int dev, void* q8_1, xolotl::core::LoadPlan& reads, std::string& err) const;

private:
    std::vector<Tensor> t_;
    std::string section_;
    const DensePatch* patch_ = nullptr;
};

}  // namespace xolotl::models::qwen4exp
