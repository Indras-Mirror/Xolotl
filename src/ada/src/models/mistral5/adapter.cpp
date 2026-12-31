// Mistral 5 adapter: registers the architecture, validates and describes the file from its `mistral5.*` metadata, and
// loads the pack into a Mistral5Model.
#include "xolotl/artifact/gguf_reader.hpp"
#include "xolotl/kernels/window_segs.hpp"
#include "xolotl/model/flag_table.hpp"
#include "xolotl/model/flags.hpp"
#include "xolotl/model/route_flags.hpp"
#include "xolotl/program/options.hpp"
#include "models/mistral5/meta.hpp"
#include "models/mistral5/model.hpp"

#include "pretok_cased.hpp"

#include <algorithm>

namespace xolotl::models::mistral5 {
namespace {

// The release's Tekken expression: the cased letter runs without contractions, the digits in groups of three from the
// run's end (program/tokenizer/pretok_cased.hpp).
void pretok_mistral5(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {false, true});
}

constexpr float kRoutePriorBare = 0.05f;   // --route-prior alone: on the sigmoid score plus its bias

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Mistral5Model>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "mistral5"}; }

    // the routing of 28 held-out chat, code and prose prompts, 512 greedy tokens each (the 28 MoE layers and the MTP
    // block's, 512 experts): the hottest experts copied to the card first, the next homed on a second card
    std::vector<std::string> shipped_profiles(const std::string& key) const override {
        if (key != "mistral5-72x512") return {};
        return {key + ".prof"};
    }
    // A call: [TOOL_CALLS]NAME[ARGS]{json arguments}, each call with its own [TOOL_CALLS].
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "[TOOL_CALLS]";
        f.fn_mid = "[ARGS]";
        f.json_args = true;
        f.trigger = "[TOOL_CALLS]";
        return f;
    }
    // A reply's thinking: [THINK] ... [/THINK], then the answer (the model writes [THINK] itself).
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "[THINK]";
        f.think_close = "[/THINK]";
        f.reply_opens_think = true;
        return f;
    }
    PreTokenizer pretokenizer() const override {
        PreTokenizer p;
        p.name = "mistral5";
        p.split = pretok_mistral5;
        p.ignore_merges = true;
        return p;
    }
    // GGUF-converted packs may name the Tekken v15 pre-tokenizer `tekken` instead of `mistral5`.
    std::vector<PreTokenizer> pretokenizers() const override {
        PreTokenizer t = pretokenizer();
        t.name = "tekken";
        return {pretokenizer(), t};
    }
    // one card, or the experts' blocks of layers on up to kMaxSecondCards peer cards
    program::GpuModes gpu_modes() const override { return {kMaxSecondCards + 1, 0, 0, true}; }   // peer_ada: an older peer in a -DPEER_ADA / -DPEER_AMPERE build
    int max_slots() const override { return xolotl::kernels::kWindowSegsMax; }   // segments of one batch window; a round of more rows runs several windows
    // every slot's cells and state come from the model's KV pool (session_state.cpp)
    bool pooled_slots(const program::CommonOptions&) const override { return true; }
    // a prompt reads alone or between the slots' windows: its path lends the expert tier the windows read
    bool reads_beside(const program::CommonOptions&) const override { return false; }
    // --kv: the sparse attention's caches, the release's FP8 rows or int8 rows of the same size
    model::KvFormats kv_formats() const override { return {{"fp8"}, {"int8"}}; }
    // --draft-vocab: the MTP head's tokens; --ablate: the ablation sidecar (kernels/ablation.hpp)
    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs&, program::CommonOptions& o, int&) const override {
        if (row.id == model::Flag::draft_vocab) draft_vocab_file() = value.text;
        else if (row.id == model::Flag::ablate) o.ablate_file = value.text;
        else return false;
        return true;
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "xolotl mistral5")) return code;
        // the MTP block drafts its depth of tokens after the anchor unless --spec caps it
        if (!o.spec_given) o.spec = 4;
        return model::finish_route_flags(o, 10, kRoutePriorBare, "xolotl mistral5");
    }
    // </s> ends a reply, [INST] opens a user turn, runs of [IMG] hold a picture's rows.
    model::TokenNames token_names() const override { return {{"</s>"}, "[INST]", "[IMG]", "", "", ""}; }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace xolotl::models::mistral5
