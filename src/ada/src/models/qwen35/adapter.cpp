// src/models/qwen35/adapter.cpp - the Qwen3.5-family dense hybrid (Qwen3.8-27B): registers the architecture and hands out its loader.
#include "models/minicpmo/live.hpp"
#include "models/qwen35/loaded.hpp"
#include "xolotl/model/flag_table.hpp"

namespace xolotl::models::qwen35 {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    explicit Adapter(bool moe) : moe_(moe) {}
    const char* arch() const override { return moe_ ? "qwen35moe" : "qwen35"; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Loaded>(); }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { qwen35::plan_memory(ask, out); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }
    PreTokenizer pretokenizer() const override { return {"qwen35", program::tokenizer::pretok_qwen35}; }
    model::TokenNames token_names() const override { return program::qwen_token_names(); }
    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }
    // with the KV pool the slots are state slots, as many as kMaxRunning, their windows packed into batch windows of
    // kBatch rows
    int max_slots() const override { return kMaxRunning; }
    int quality_window() const override { return 0; }
    // the slots cost their recurrent state alone while every cell backs from the KV pool (not with --kv-resident, nor on a
    // layer split, whose later layers' cells sit on the cards that hold them)
    bool pooled_slots(const program::CommonOptions& o) const override {
        const size_t b = o.gpu_mode.find_first_not_of(" \t"), e = o.gpu_mode.find_last_not_of(" \t");
        const bool split = b != std::string::npos && o.gpu_mode.compare(b, e - b + 1, "split") == 0;   // (--gpu-mode, as given)
        return o.kv_resident == 0 && !split;
    }
    // with a second card (a peer's prompt split or a layer split) a prompt reads alone (dense prefill_window_rows)
    bool reads_beside(const program::CommonOptions& o) const override { return o.gpu_mode.find_first_not_of(" \t") == std::string::npos; }
    program::GpuModes gpu_modes() const override { return {2, 8, 0, true}; }   // peer: one prompt stage, or experts; split: up to 8 cards


    // the pack's drafter runs in windows of up to 16 unless --spec says otherwise (0 or 1: plain decode)
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        return has_drafter(o.model) ? default_spec() : 0;
    }

    model::KvFormats kv_formats() const override { return {{"fp16"}, {"int8"}, {"nvfp4"}, {"k8v5", true}}; }
    // --ablate: the ablation sidecar (kernels/ablation.hpp), projected out of every mixer's and feed-forward's write
    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs&, program::CommonOptions& o, int&) const override {
        switch (row.id) {
            case model::Flag::ablate: o.ablate_file = value.text; return true;
            case model::Flag::live: o.live_senses = value.text; return true;
            case model::Flag::live_voice: o.live_voice = value.text; return true;
            case model::Flag::live_gpu: o.live_gpu = (int) value.number; return true;
            case model::Flag::live_context: o.live_context = value.number; return true;
            default: return false;
        }
    }
    std::unique_ptr<model::Live> make_live(const model::LiveRequest& ask, std::string& err) const override {
        return moe_ ? minicpmo::make_live(ask, err) : model::ModelAdapter::make_live(ask, err);
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "xolotl qwen35")) return code;
        if ((o.kv == "nvfp4" || o.kv == "k8v5") && o.kv_resident > 0) {
            xolotl::log::error("xolotl qwen35", "--kv %s keeps every cell on the card: leave --kv-resident off", o.kv.c_str());
            return 2;
        }
        if (const auto code = model::check_rope_flags(o.rope, "xolotl qwen35")) return code;
        if (o.kv_resident < 0) {
            xolotl::log::error("xolotl qwen35", "--kv-resident %lld: cells per attention layer kept in VRAM, or 0 (all)",
                               (long long) o.kv_resident);
            return 2;
        }
        int spec_limit = 16;
        if (o.spec_given && o.spec > 16 && !moe_) {
            core::ModelFile file;
            std::string err;
            if (file.open(o.model, err) && file.load_meta(err)) {
                const core::Json* tensors = file.meta().get("tensors");
                if (tensors && tensors->get("dflash.selector.unary_scale")) spec_limit = 32;
            }
        }
        if (o.spec_given && (o.spec < 0 || o.spec > spec_limit)) {
            xolotl::log::error("xolotl qwen35", "--spec %d: 0 (off) to %d", o.spec, spec_limit);
            return 2;
        }
        if (!o.live_senses.empty() && o.serve && o.batch < 1) o.batch = 1;   // a live conversation runs between the slots' windows
        if (!o.spec_given) o.spec = has_drafter(o.model) ? default_spec() : 0;
        if (o.spec >= 2 && !has_drafter(o.model)) {
            xolotl::log::warn("xolotl qwen35", "--spec %d off: the pack has no drafter layer", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }

private:
    static constexpr int kMaxRunning = 64;
    // a routed-expert layer reads a different expert set for each row of a window, so its best window is shorter
    int default_spec() const { return moe_ ? 8 : 16; }
    static bool has_drafter(const std::string& path) {
        core::ModelFile file;
        std::string err;
        if (path.empty() || !file.open(path, err) || !file.load_meta(err)) return false;
        const core::Json* t = file.meta().get("tensors");
        return t != nullptr && (t->get("mtp.fc.weight") != nullptr || t->get("dflash.fc.0.weight") != nullptr);
    }
    bool moe_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(false); }
std::unique_ptr<model::ModelAdapter> make_moe_adapter() { return std::make_unique<Adapter>(true); }

}  // namespace xolotl::models::qwen35

// The routed-expert variant is the same adapter and layers with a routed-expert FFN, so it is registered from this library
// as its own architecture id; the composition root finds it as xolotl::models::qwen35moe::make_adapter().
namespace xolotl::models::qwen35moe {
std::unique_ptr<model::ModelAdapter> make_adapter() { return qwen35::make_moe_adapter(); }
}  // namespace xolotl::models::qwen35moe
