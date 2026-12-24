// src/models/qwen4exp/load/split.hpp - Flash-Next's gpu-mode split (model::SplitHooks, docs/architecture/multi-gpu.md): each card
// after the main one runs a block of later layers as a stage with its own dense weights, session and expert cache. The
// shared driver cuts the layers by the shares over the bytes stated here (or at --diag-gpu-cut) and writes each card's
// part of the start line; this states the bytes and takes the cut and the stages' devices.
#pragma once

#include "xolotl/core/weights.hpp"
#include "xolotl/model/split_hooks.hpp"
#include "xolotl/models/qwen4exp/decode/layout.hpp"
#include "dense_i8.hpp"

#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <vector>

namespace xolotl::models::qwen4exp::engine_local {

/// What the cut counts a stage holding past its layers before the sessions exist (layer_plan, and the dry run): verify
/// windows on a later card, the drafter (MTP or DFlash 2) and its copy of the head on the first, the head on the last,
/// and a later card's share of chain B's pair.
inline constexpr int64_t kSplitWindowMib = 96, kSplitDrafterMib = 1000, kSplitHeadMib = 600, kSplitPairLaterMib = 160;

class LayerSplit final : public xolotl::model::SplitHooks {
public:
    /// What the bytes are counted over, once the geometry is known.
    struct Open {
        const xolotl::core::PackFiles* pack = nullptr;
        const std::vector<std::string>* native_shards = nullptr;
        const std::set<std::string>* skip = nullptr;    ///< tensors no card loads
        const xolotl::core::ModelGeometry* g = nullptr;
        const DenseI8* dense_i8 = nullptr;              ///< the int8 projections by layer
        int64_t k = 0, max_context = 0;
        std::function<uint64_t(size_t card)> room;      ///< per card: its free memory past its reserves
        std::vector<int64_t>* split_at = nullptr;       ///< out: each later stage's first layer
        std::vector<int>* split_devs = nullptr;         ///< out: each later stage's device
    };
    /// Set before split_open.
    void set_open(const Open& in) { in_ = in; }
    /// Each card's part beside its layers, once its expert cache is filled.
    std::function<std::string(size_t card)> part;
    /// The bytes the cut divides (split_spec), for the dry run.
    xolotl::model::SplitSpec bytes(const xolotl::model::GpuCards& c) const { return split_spec(c); }

protected:
    xolotl::model::SplitSpec split_spec(const xolotl::model::GpuCards& c) const override;
    bool split_place(const xolotl::model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override { return part ? part(card) : std::string(); }

private:
    Open in_;
};

}  // namespace xolotl::models::qwen4exp::engine_local
