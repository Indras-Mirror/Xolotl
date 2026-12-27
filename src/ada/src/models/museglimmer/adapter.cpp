// Muse Glimmer adapter: registers the architecture, validates and describes the file from its `museglimmer.*` metadata, and
// loads the pack into a MuseGlimmerModel.
#include "xolotl/artifact/gguf_reader.hpp"
#include "xolotl/core/model_file.hpp"
#include "xolotl/log.hpp"
#include "xolotl/model/flags.hpp"
#include "xolotl/model/flag_table.hpp"
#include "xolotl/models/museglimmer/kernels.hpp"
#include "xolotl/program/options.hpp"
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/meta.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split.hpp"
#include "pretok_cased.hpp"

namespace xolotl::models::museglimmer {
namespace {

// The release's tokenizer.json splits with OpenAI's o200k expression (llama.cpp's GPT4O pre-type): the shared cased split
// with its contractions and digits in groups of three from the left (program/tokenizer/pretok_cased.hpp); it sets
// ignore_merges (a piece that is a vocabulary entry is that one token).
void pretok_museglimmer(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {true, false});
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<MuseGlimmerModel>(); }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { museglimmer::plan_memory(ask, out); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "museglimmer"}; }
    // A call is a message to the tool: <|start|>assistant to=NAME<|message|>, then
    // <atem:function_calls>\n<atem:invoke name="NAME">\n<atem:parameter name="KEY">VALUE</atem:parameter>\n...
    // </atem:invoke>\n</atem:function_calls>, a string value as its text, any other as JSON. A later call opens a message
    // of its own after <|eom|>.
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<atem:function_calls>\n";
        f.call_close = "</atem:function_calls>";
        f.fn_open = "<atem:invoke name=\"";
        f.fn_mid = "\">\n";
        f.fn_close = "</atem:invoke>\n";
        f.param_open = "<atem:parameter name=\"";
        f.param_mid_text = "\">";
        f.param_mid_value = "\">";
        f.param_close = "</atem:parameter>\n";
        f.text_end = "</atem:parameter>";
        f.trigger = "<atem:function_calls>";
        // several calls are messages of one reply: <|eom|>, then the next to the tool (the last ends on <|eot|>)
        f.call_join = "<|eom|><|start|>assistant to=";
        f.call_join_end = "<|message|>";
        return f;
    }
    PreTokenizer pretokenizer() const override { return {"museglimmer", pretok_museglimmer, true}; }
    // gpu-mode split over up to 8 cards (split.hpp); no peer: a dense model has no experts to lend
    // the split fills the main card first: a later card is often the slower one
    program::GpuModes gpu_modes() const override { return {0, kSplitCards, 0, false, true}; }
    // the slots back their caches from the KV pool and pack into batch windows of kBatchRows rows
    int max_slots() const override { return kMaxSlots; }
    bool pooled_slots(const program::CommonOptions&) const override { return true; }
    // --ablate: the ablation sidecar with its per-prompt switch (model.cpp load_switch)
    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs&, program::CommonOptions& o, int&) const override {
        if (row.id != model::Flag::ablate) return false;
        o.ablate_file = value.text;
        return true;
    }
    // --kv: the attention caches
    model::KvFormats kv_formats() const override { return {{"fp16"}, {"fp8"}, {"int8"}, {"nvfp4"}, {"zha", true}}; }
    // the pack's DFlash 2 drafter runs in windows of its block (16) unless --spec says otherwise (0 or 1: plain decode)
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.kv == "zha") return 0;
        if (o.spec_given) return o.spec >= 2 && draft_block(o.model) ? o.spec : 0;
        return draft_block(o.model, true);
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "xolotl museglimmer")) return code;
        if (!o.ablate_file.empty() && (o.max_running > 1 || o.kv == "zha")) {
            xolotl::log::error("xolotl museglimmer", "--ablate needs --max-running 1 and no --kv zha");
            return 2;
        }
        if (o.kv == "zha") {
            if ((o.spec_given && o.spec != 0) || o.max_running > 1) {
                xolotl::log::error("xolotl museglimmer", "--kv zha requires --spec 0 and --max-running 1");
                return 2;
            }
            o.lossy.push_back({"--kv=zha", "--kv zha approximates distant attention using chunk summaries"});
            o.suffix_draft = 0;
            o.spec = 0;
            return std::nullopt;
        }
        const int block = draft_block(o.model, !o.spec_given);
        if (o.spec_given && (o.spec < 0 || o.spec > kRows)) {
            xolotl::log::error("xolotl museglimmer", "--spec %d: 0 (off) to %d", o.spec, kRows);
            return 2;
        }
        if (!o.spec_given) o.spec = block;
        if (o.spec >= 2 && block == 0) {
            xolotl::log::warn("xolotl museglimmer", "--spec %d off: the pack has no drafter", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }
    // <|eot|> ends a reply and <|end_of_text|> the text; <|eom|> only ends one message of a reply (its reasoning to
    // "self", an update to "commentary"), which goes on with the next <|start|>assistant. <|start|> opens a message, the
    // role word after it; <|patch|> holds a picture's rows.
    model::TokenNames token_names() const override {
        return {{"<|eot|>", "<|end_of_text|>"}, "<|start|>", "<|patch|>", "<|video|>", "assistant", "system"};
    }

private:
    static constexpr int kMaxSlots = 64;
    // the drafter's block (its widest window) when the pack holds one, else 0
    static int draft_block(const std::string& path, bool automatic = false) {
        core::ModelFile file;
        std::string err;
        const core::Json* kv = !path.empty() && file.open(path, err) && file.load_meta(err) ? file.meta().get("gguf_kv") : nullptr;
        const auto on = [&](const char* k) { const core::Json* j = kv ? kv->get(k) : nullptr; return j && j->b; };
        if (automatic && on("museglimmer.native_gguf") && !on("museglimmer.exl3")) return 0;   // (an EXL3 pack leaves the drafter's room)
        const core::Json* n = kv ? kv->get("museglimmer.dflash.block_size") : nullptr;
        return n ? std::min(kRows, (int) n->num()) : 0;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace xolotl::models::museglimmer
