#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "options.hpp"
#include "../../../program/cli/help.hpp"

#include "xolotl/core/model_file.hpp"
#include "xolotl/model/rope_flags.hpp"
#include "xolotl/kernels/sampler.hpp"
#include "xolotl/log.hpp"
#include "xolotl/models/qwen4exp/options.hpp"

#include <algorithm>
#include <cmath>

namespace xolotl::models::qwen4exp::cli {

std::string profile_key(const xolotl::core::Json& meta) {
    using T = xolotl::core::Json::Type;
    const xolotl::core::Json* kv = meta.get("gguf_kv");
    const xolotl::core::Json* arch = kv ? kv->get("general.architecture") : nullptr;
    if (arch == nullptr || !arch->is_string() || arch->s.empty()) return {};
    const xolotl::core::Json* nl = kv->get(arch->s + ".block_count");
    const xolotl::core::Json* ne = kv->get(arch->s + ".expert_count");
    if (nl == nullptr || ne == nullptr || nl->type != T::Int || ne->type != T::Int || nl->neg || ne->neg) return {};
    uint64_t n_layers = nl->u64();
    const xolotl::core::Json* nn = kv->get(arch->s + ".nextn_predict_layers");
    if (nn != nullptr && nn->type == T::Int && !nn->neg) {
        const uint64_t nextn = nn->u64();
        const xolotl::core::Json* iv = kv->get(arch->s + ".full_attention_interval");
        uint64_t interval = arch->s == "qwen4exp" ? 4 : 0;
        if (iv != nullptr && iv->type == T::Int && !iv->neg) interval = iv->u64();
        if (nextn > 0 && n_layers > nextn && (interval == 0 || (n_layers - nextn) % interval == 0))
            n_layers -= nextn;
    }
    return arch->s + "-" + std::to_string(n_layers) + "x" + std::to_string(ne->u64());
}

std::vector<std::string> shipped_profiles(const std::string& key) {
    if (key != "qwen4exp-48x512") return {};
    return {key + ".prof"};
}

std::optional<int> resolve_model_options(Options& o, bool multi_gpu) {
    // Built-in defaults for what is given nowhere: the fastest settings that need no knowledge of the machine.
    // Speculation needs the pack's drafter; prompt chunks are sized from what the expert cache can lend; the experts
    // the GPU does not hold go to page-locked RAM when they fit (a plain file mapping when not); the adaptive tier
    // of a server on one card runs a round every window.  An explicit flag always wins.
    if (!o.spec_given && (!o.mtp.empty() || !o.dflash2.empty())) o.spec = 8;
    if (!o.prefill_given) {
        o.prefill_auto = o.prefill_auto_fit = true;
        o.prefill_auto_max = 65536;
        o.prefill_chunk = o.prefill_auto_max;
    }
    if (!o.mmap_experts && !o.resident_cpu_experts && o.shared_expert_arena.empty() && !o.expert_profile.empty()) {
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
        o.resident_headroom = 0;
    }
    if (!o.adapt_every_given && o.serve && !multi_gpu) o.adapt_every = 1;
    if (o.mmap_experts && !o.shared_expert_arena.empty()) {
        xolotl::log::error("xolotl generate", "--shared-expert-arena backs the resident arena and cannot be used with --mmap-experts");
        return 2;
    }
    if (o.resident_cpu_experts && !o.mmap_experts) {
        xolotl::log::error("xolotl generate", "--resident-cpu-experts requires --mmap-experts");
        return 2;
    }
    return std::nullopt;
}

std::optional<int> prepare_input_options(Options& o) {
    bool have_tokens = !o.tokens.empty();
    if (o.prefill_auto && o.expert_profile.empty()) {
        o.prefill_auto = false;       // nothing to lend from: the buffers are reserved for the session, so keep them small
        o.prefill_chunk = 2048;
    }
    if (!have_tokens && o.serve) {   // requests bring their own tokens
        o.tokens = {o.turn_token};
        o.max_new = 1;
        have_tokens = true;
        o.stop_eos = true;
    }
    if (!have_tokens) {
        xolotl::log::error("xolotl generate", "--tokens is required (this build has no tokenizer; see the "
                             "header of src/program/generate.cpp)");
        usage();
        return 2;
    }

    if ((o.ple_io != "direct" && o.ple_io != "ram") || o.ple_row_cache < 0 || o.ple_inflight < 1 ||
        o.ple_inflight > 1024 || !(o.ple_delay_us >= 0)) {
        xolotl::log::error("xolotl generate", "invalid --ple-io/--ple-row-cache/--ple-inflight/--ple-delay-us");
        return 2;
    }
    return std::nullopt;
}

std::optional<int> validate_generation_options(const Options& o, bool multi_gpu) {
    // positions, cells and pooled-block indices are cast to int32 on the device path.
    if (o.max_context > 2147483647LL - 8) {
        xolotl::log::error("xolotl generate", "--max-context must be below 2^31");
        return 2;
    }
    if (o.max_new <= 0 || o.max_context <= 0 || o.max_new > o.max_context ||
        o.tokens.size() > (size_t) (o.max_context - o.max_new)) {
        xolotl::log::error("xolotl generate", "positive --max-new and --max-context must fit the prompt and generation");
        return 2;
    }
    if (const auto code = xolotl::model::check_rope_flags(o.rope, "xolotl generate")) return code;
    if (!std::isfinite(o.temperature) || o.temperature < 0 || !std::isfinite(o.top_p) ||
        o.top_p <= 0 || o.top_p > 1 || o.top_k < 0 || o.expert_cache < -1 ||
        o.pool_workers < 0) {
        xolotl::log::error("xolotl generate", "invalid sampling or resource parameter");
        return 2;
    }
    if (!(o.prefill_cpu_share >= 0.0 && o.prefill_cpu_share <= 1.0)) {
        xolotl::log::error("xolotl generate", "--prefill-cpu-share must be a number from 0 to 1");
        return 2;
    }
    if (o.peer_exclusive && (o.peer_device < 1 || !o.resident_cpu_experts || !o.serve)) {
        xolotl::log::error("xolotl generate", "--peer-exclusive needs a second GPU (--gpu 0,1 --gpu-mode peer), --resident-experts and --serve");
        return 2;
    }
    if (o.peer_exclusive && o.peer_devices.size() > 1) {
        xolotl::log::error("xolotl generate", "--peer-exclusive runs with one peer card (--gpu 0,1 --gpu-mode peer)");
        return 2;
    }

    // The whole-model graph measurements replay every layer through CUDA0's session, which a layer split carves to
    // CUDA0's own range - the answer would read another stage's state.  Refused here rather than at the call, so
    // the reason is visible before the model is loaded.
    if (multi_gpu && (o.gpu_only_full || o.gpu_stages)) {
        xolotl::log::error("xolotl generate", "--gpu-only-full and --gpu-stages replay the whole model through one "
                             "session, which a layer split does not have; run them on one GPU (--gpu 0)");
        return 2;
    }

    return std::nullopt;
}

const char* kv_streaming_error(const std::string&, int64_t resident) {
    if (resident < 0) return "--kv-resident must be >= 0";
    return nullptr;
}

std::optional<int> validate_kv_streaming(const Options& o) {
    if (const char* reason = kv_streaming_error(o.kv, o.kv_resident)) {
        xolotl::log::error("xolotl generate", "%s", reason);
        return 2;
    }
    return std::nullopt;
}

std::optional<int> lookup_window(const CommonOptions& o) {
    if (o.suffix_draft <= 0 || o.spec < 2 || o.mtp_max_t != 0) return std::nullopt;
    return std::min(o.spec, xolotl::kernels::kVerifySegMaxT - 2) + 2;
}

bool normalize_speculation_options(Options& o) {
    // --serve with --spec 0 or 1: no speculation.  The drafter is not loaded, prompt lookup is off, and every step
    // is a one-token window through the verify path.
    const bool no_spec = o.serve && o.spec < 2;
    if (no_spec) {
        o.spec = 1;   // one-token windows; the verifier is still sized for 2 or more tokens
        o.suffix_draft = 0;
        o.mtp.clear();
        o.dflash2.clear();
    }
    // Prompt lookup (the suffix drafter, on by default): the MTP keeps its --spec windows and a lookup window may be
    // up to 2 tokens longer (at most the verifier width); the draft policy (xolotl/spec/draft_policy.hpp) takes one only where it pays.
    // --suffix-draft 0 turns it off.
    if (const auto width = lookup_window(o)) {
        o.mtp_max_t = o.spec;
        o.spec = *width;
    }
    return no_spec;
}

xolotl::kernels::SamplerParams sampling_options(const Options& o) {
    xolotl::kernels::SamplerParams sp;
    sp.greedy = o.greedy;
    sp.seed = o.seed;
    sp.top_k = o.top_k;
    sp.top_p = o.top_p;
    sp.temperature = o.temperature;
    // what this run actually samples with (the speculative loop below gets the same parameters); serve samples
    // per request instead
    if (!o.serve) {
        if (sp.greedy || sp.temperature <= 0.0f)
            xolotl::log::info("xolotl generate", "sampling greedy");
        else
            xolotl::log::info("xolotl generate", "sampling temperature=%g top_k=%d top_p=%g seed=%llu",
                         (double) sp.temperature, sp.top_k > 0 && sp.top_k < 64 ? sp.top_k : 64, (double) sp.top_p,
                         (unsigned long long) sp.seed);
    }


    return sp;
}

}  // namespace xolotl::models::qwen4exp::cli
