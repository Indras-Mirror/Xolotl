// Flash-Next adapter. Decode, prefill and the drafter stay on the engine's own paths (core/verify, prefill,
// mtp); this adapter owns the architecture guard, the geometry and the side-table/tokenizer descriptions.
#include "xolotl/model/memory_plan.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "models/qwen4exp/cli/options.hpp"
#include "models/qwen4exp/load/engine_local.hpp"
#include "models/qwen4exp/meta.hpp"

#include "xolotl/artifact/gguf_reader.hpp"
#include "xolotl/core/model_file.hpp"
#include "xolotl/models/qwen4exp/decode/layout.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include "xolotl/models/qwen4exp/kernels/dec_moe.hpp"
#include "unicode_flags.hpp"
#include "xolotl/models/qwen4exp/options.hpp"
#include "xolotl/program/qwen_forms.hpp"
#include "xolotl/core/elastic_kv.hpp"

#ifdef XOLOTL_QWEN4EXP_HAS_KERNEL_STACK
#include "qwen4exp_kernel_stack.hpp"
#endif

namespace xolotl::models::qwen4exp {
namespace {

constexpr const char* kPrefix = "qwen4exp.";

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "qwen4exp"; }

    std::string validate(const GgufFile& g) const override { return validate_meta(g); }

    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::optional<int> run(program::CommonOptions& o, std::vector<program::GpuCard>& cards) const override {
        return run_engine(static_cast<Options&>(o), cards);
    }

    model::KvFormats kv_formats() const override { return qwen4exp::kv_formats(); }

    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { qwen4exp::plan_memory(ask, out); }

    int max_slots() const override { return kernels::kMaxBatchSlots; }   // a round of more slots runs several batch windows
    // The slots are state slots while the K/V backs from the elastic KV (the expert cache's tail gives way to cells as a
    // conversation grows): every slot costs its recurrent state and its first cells, and the cache is sized for one
    // conversation of the whole context.  A start whose K/V is not elastic (a layer split, --kv-resident, --vram-elastic,
    // or a context the elastic base covers) holds every slot's cells whole.
    bool pooled_slots(const program::CommonOptions& o) const override {
        const size_t gb = o.gpu_mode.find_first_not_of(" \t"), ge = o.gpu_mode.find_last_not_of(" \t");
        const bool split = gb != std::string::npos && o.gpu_mode.compare(gb, ge - gb + 1, "split") == 0;   // (--gpu-mode, as given)
        const bool elastic = !split && o.kv_resident == 0 && !static_cast<const Options&>(o).vram_elastic &&
                             o.max_context > core::kElasticKvBaseBatch;
        return elastic;
    }
    // the prompt path lends the expert cache's tail and the CPU pool, which the windows use: a read owns the card
    bool reads_beside(const program::CommonOptions&) const override { return false; }
    // the prompt path's Gemm handles (prefill/gemm.cu) and the image encoder's set their workspace after their stream
    bool blas_own_workspaces() const override { return true; }
#ifdef XOLOTL_QWEN4EXP_HAS_KERNEL_STACK
    size_t kernel_stack_limit_bytes() const override { return kKernelStackLimitBytes; }
#endif

    // peer: the main card, kDmMaxX peers with their own rings and one more; split: one stage per card (SplitDrive)
    program::GpuModes gpu_modes() const override { return {kernels::kDmMaxX + 2, engine_local::SplitDrive::kMax, 0, true}; }

    // pinned tiers; without --resident-experts a pack larger than free RAM is refused
    const char* quality_flags() const override { return "--spec 5 --adapt-swaps 0 --peer-adapt-swaps 0 --resident-experts"; }
    int quality_window() const override { return 0; }

    // Qwen4-35B-A3B is the 2048-wide shape with routed experts
    std::vector<model::SideTableSpec> side_tables(const model::ModelDesc&) const override {
        return {{model::SideTableSpec::Kind::Ple, "per_layer_token_embd.weight", 0, 0}};
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }

    PreTokenizer pretokenizer() const override { return {"qwen35", program::tokenizer::pretok_qwen35}; }
    // Qwen4 packs name `qwen4`: Qwen3.5's split, tiktoken-encoded (a piece that is a vocabulary entry is that token)
    std::vector<PreTokenizer> pretokenizers() const override {
        return {pretokenizer(), {"qwen4", program::tokenizer::pretok_qwen35, true}};
    }

    model::TokenNames token_names() const override { return program::qwen_token_names(); }

    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }

    std::unique_ptr<program::CommonOptions> make_options() const override { return std::make_unique<Options>(); }
    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs& args, program::CommonOptions& o,
                    int& code) const override {
        return qwen4exp::apply_flag(row, value, args, static_cast<Options&>(o), code);
    }
    // The verifier includes the extra rows for prompt lookup. A pack's drafter defaults to 8.
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? cli::lookup_window(o).value_or(o.spec) : 0;
        core::ModelFile file;
        std::string err;
        if (o.model.empty() || !file.open(o.model, err)) return 0;
        (void) file.load_meta(err);
        core::ModelSources srcs;
        core::model_sources(file, srcs);
        return !srcs.dflash2.empty() || (!srcs.mtp_dense.empty() && !srcs.mtp_dense_index.empty() && !srcs.mtp_experts.empty()) ? 8 : 0;
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        return qwen4exp::finish_flags(static_cast<Options&>(o));
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace xolotl::models::qwen4exp
