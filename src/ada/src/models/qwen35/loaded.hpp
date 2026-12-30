// src/models/qwen35/loaded.hpp - the Qwen3.5 pack loader: reads the pack into the shared dense stack, plans the cards and makes the sessions.
#pragma once

#include "xolotl/models/vram_reserve.hpp"
#include "xolotl/program/flag_rules.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "models/qwen35/adapter.hpp"

#include "xolotl/core/cuda_cc.hpp"
#include "xolotl/core/diag.hpp"
#include "xolotl/core/kv_floor.hpp"
#include "xolotl/kernels/moe_ffn.hpp"
#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/cpu/expert_layout.hpp"
#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/core/loader.hpp"
#include "xolotl/core/mapped_table.hpp"
#include "xolotl/core/prompt_stage.hpp"
#include "xolotl/core/model_file.hpp"
#include "xolotl/model/flags.hpp"
#include "xolotl/model/memory_plan.hpp"
#include "xolotl/model/peer_hooks.hpp"
#include "xolotl/model/split_hooks.hpp"
#include "xolotl/model/rope_flags.hpp"
#include "xolotl/program/options.hpp"
#include "xolotl/log.hpp"
#include "xolotl/platform/file.hpp"
#include "xolotl/program/qwen_forms.hpp"
#include "models/qwen35/meta.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>

namespace xolotl::models::qwen35 {

/// The pack's `experts.layout` section (empty: none).
inline std::string layout_text(const core::ModelFile& file) {
    std::vector<uint8_t> text;
    std::string ignored;
    if (!file.find("experts.layout") || !file.read("experts.layout", text, ignored)) return {};
    return {text.begin(), text.end()};
}
/// Whether the pack's routed experts are EXL3 blobs: the type of the layout's first layer line.
inline bool exl3_experts(const core::ModelFile& file) {
    const std::string text = layout_text(file);
    for (size_t at = 0; at < text.size();) {
        const size_t end = std::min(text.find('\n', at), text.size());
        int layer = 0, type = 0;
        if (text[at] != '#' && std::sscanf(text.c_str() + at, "%d %d", &layer, &type) == 2) return kernels::cpu::exl3_supported(type);
        at = end + 1;
    }
    return false;
}

/// The dry run of a start (memory_plan.hpp), from the pack's tensor table.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);

class Loaded final : public model::LoadedModel, private model::PeerHooks, private model::SplitHooks {
public:
    // loaded.cpp
    ~Loaded() override;

    const model::ModelDesc& desc() const override { return desc_; }
    std::string gpu_report(int card) const override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>&) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
private:
    bool plan_load(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err);
    bool plan_cards(const GgufFile& gg, const dense::Geometry& g, const dense::Options& o, const dense::BlockDrafter& bd,
                    const model::LoadRequest& req, std::string& err);
    model::SplitSpec split_spec(const model::GpuCards& c) const override;
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override {
        return std::string(card == 0 ? "head, drafter, " : "") + "their cells and state (" + model::gib(split_need_[card]) + ")";
    }

    // ---- gpu-mode peer (PeerHooks): the second card reads the last layers of a long prompt (the prompt split's one stage)
    bool peer_card(size_t, int, std::string&) override { return true; }   // its stage's buffers are made with its weights (plan_stage)
    uint64_t peer_room(size_t card) const override;
    model::PeerSpec peer_spec() const override;
    bool peer_place(const model::PeerPlacement& p, std::string&) override;
    std::string peer_main() const override { return "every layer and its cells"; }
    bool plan_stage(const GgufFile& gg, const dense::Geometry& g, const model::GpuCards& gpus, std::string& err);
    bool plan_stage_memory(const dense::Weights& sw, std::string& err);
    bool layer(const GgufFile& gg, const dense::Geometry& g, int il, dense::Layer& L, std::string& err);
    bool moe_ffn(const GgufFile& gg, const dense::Geometry& g, const std::string& p, int il, dense::Layer& L, std::string& err);
    bool plan_experts(const std::string& path, dense::Geometry& g, bool mtp, std::string& err);
    bool plan_exl3(const core::ModelSources& srcs, const std::string& layout, dense::Geometry& g, bool mtp, std::string& err);
    /// gpu-mode peer with EXL3 experts: which of them the second card holds, and both cards' blocks (dense/helper.hpp).
    bool share_experts(const core::FileRange& all, const dense::Geometry& g, std::string& err);
    bool place_experts(const core::FileRange& main, const core::FileRange* mtp, std::string& err);
    bool block_drafter(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err);
    const uint16_t* bf16_concat(const GgufFile& gg, const std::string& a, int64_t ea, const std::string& b, int64_t eb,
                                std::string& err);
    const uint16_t* bf16(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err);
    const TensorInfo* need(const GgufFile& gg, const std::string& name, int type, int64_t elems, std::string& err);
    bool reserve_block(const GgufFile& gg, const dense::Options& o, int lo, int hi, std::string& err);
    void* take(uint64_t bytes, const std::string& name, std::string& err);
    void* upload(const GgufFile& gg, const TensorInfo& t, std::string& err);
    void queue(const GgufFile& gg, const TensorInfo& t, void* dst);
    const float* floats(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err);
    const uint16_t* bf16_pair(const GgufFile& gg, const std::string& a, const std::string& b, int64_t elems, std::string& err);
    bool linear(const GgufFile& gg, const std::string& base, int64_t rows, int64_t cols, dense::Linear& l, std::string& err);

    model::ModelDesc desc_;
    dense::ModelPtr model_;
    std::map<std::string, TensorInfo> tensors_;
    struct Block {
        uint8_t* base = nullptr;
        uint64_t size = 0, used = 0;
    };
    std::map<int, Block> blocks_;        // per CUDA device: its weights, one allocation
    size_t n_tensors_ = 0;
    uint64_t dev_bytes_ = 0;
    void* embd_ = nullptr;
    void* embd_dev_ = nullptr;
    int embd_dev_id_ = -1;
    bool moe_ = false;                   // the pack is qwen35moe: routed-expert layers
    uint8_t* experts_dev_ = nullptr;     // every layer's routed experts (the drafter layer's after them)
    uint64_t layer_bytes_ = 0;           // one layer's
    uint8_t* helper_dev_ = nullptr;      // the experts on the helper card, their bytes and number
    uint64_t helper_bytes_ = 0;
    int helper_n_ = 0;
    std::vector<uint64_t> expert_at_;    // [layer][expert]: the offset in the block of the card that holds it
    std::vector<uint8_t> on_helper_;     // [layer][expert]
    core::LoadPlan plan_;                // the model's reads, for the start's one pass
    core::LoadPlan stage_plan_;          // the prompt split's, joined once its stage's memory is held
    core::LoadPlan* queue_to_ = &plan_;
    int plan_file_ = 0, stage_file_ = 0;
    int split_at_ = 0;                   // the first layer on the second card (0: no split)
    std::vector<uint64_t> split_need_;   // the split's bytes on each card, as the cut counted them
    std::vector<int> bounds_;            // 0 .. n_layers when three or more cards run layers (empty: one card, or two)
    uint64_t peer_bytes_ = 0;            // the weights there
    core::PromptStage stage_;         // the prompt split's stage (device -1: none)
    int stage_lo_ = 0;                // its first layer, as the share cut it
    // what the hooks read while a start plans its cards
    const GgufFile* gg_ = nullptr;
    const dense::Geometry* geo_ = nullptr;
    const dense::Options* opt_ = nullptr;
    const dense::BlockDrafter* bd_ = nullptr;
    const model::LoadRequest* req_ = nullptr;
};

}  // namespace xolotl::models::qwen35
