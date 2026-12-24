// The flags Flash-Next takes on top of the common ones.
#include "models/qwen4exp/adapter.hpp"

#include "xolotl/core/diag.hpp"
#include "xolotl/log.hpp"
#include "xolotl/model/flag_table.hpp"
#include "xolotl/model/flags.hpp"
#include "xolotl/model/route_flags.hpp"
#include "xolotl/models/qwen4exp/options.hpp"
#include "xolotl/platform/file.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>

namespace xolotl::models::qwen4exp {
namespace {
constexpr float kRelaxedDraftingDefault = 0.5f;
constexpr int kTopK = 10;                // the routed experts per token
constexpr float kRoutePriorBare = 0.5f;  // --route-prior alone: on the log probability
}  // namespace

bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs& args, Options& o, int& code) {
    using model::Flag;
    xolotl::core::Diag& diag = xolotl::core::diagnostics();
    const std::string text = value.text != nullptr ? value.text : "";
    switch (row.id) {
    case Flag::prompt_cache_every: o.prompt_cache_every = value.number; break;
    case Flag::dump_residual: o.dump_residual = text; break;
    case Flag::dump_mixed: o.dump_mixed = text; break;
    case Flag::dump_routing: o.dump_routing = text; break;
    case Flag::ple_row_cache: o.ple_row_cache = value.number; break;
    case Flag::ple_inflight: o.ple_inflight = (int) value.number; break;
    case Flag::ple_delay_us: o.ple_delay_us = value.real; break;
    case Flag::no_capture: o.no_capture = true; break;
    case Flag::no_pool: o.no_pool = true; break;
    case Flag::diag_main_card_bits: diag.main_card_bits = true; break;
    case Flag::diag_fixed_experts: o.diag_fixed_experts = true; break;
    case Flag::stage_timing: o.stage_timing = true; break;
    case Flag::graph_only: o.graph_only = true; o.generates = false; break;
    case Flag::gpu_only_full: o.gpu_only_full = true; break;
    case Flag::prefill: {
        const std::string v = args.next(row.name);
        o.prefill_given = true;
        o.prefill_auto = v == "auto" || v.rfind("auto:", 0) == 0;
        model::FlagValue n;   // auto:N or N: an integer
        if (v != "auto" && !model::read_number(row.name, v.c_str() + (o.prefill_auto ? 5 : 0), model::FlagKind::I64, n, code)) return true;
        // auto:N (N = 16384, 32768, or 65536) lets auto take chunks above 8192
        const long long want_max = v.rfind("auto:", 0) == 0 ? n.number : 8192;
        o.prefill_auto_fit = v == "auto";
        o.prefill_auto_max = o.prefill_auto_fit || want_max >= 65536 ? 65536
                             : want_max >= 32768                     ? 32768
                             : want_max >= 16384                     ? 16384
                                                                     : 8192;
        o.prefill_chunk = o.prefill_auto ? o.prefill_auto_max : n.number;
        break;
    }
    case Flag::vram_elastic: o.vram_elastic = true; break;
    case Flag::release_vram_commit: o.release_vram_commit = true; break;
    case Flag::vram_segment_mib: o.vram_segment_mib = value.number; break;
    case Flag::prefill_until: o.prefill_until = value.number; break;
    case Flag::dump_final_r: o.dump_final_r = text; break;
    case Flag::spec_corrupt: o.spec_corrupt = (int) value.number; break;
    case Flag::mtp_window: o.mtp_window = value.number; break;
    case Flag::adapt_every: o.adapt_every = (int) value.number; o.adapt_every_given = true; break;
    case Flag::adapt_decay: o.adapt_decay = (float) value.real; o.adapt_decay_set = true; break;
    case Flag::prefill_cpu_share: o.prefill_cpu_share = value.real; break;
    case Flag::relaxed_drafting:   // the value is optional: a number in (0, 1] when one follows
        o.relaxed_drafting = kRelaxedDraftingDefault;
        if (args.peek() != nullptr) {
            char* e = nullptr;
            const float v = std::strtof(args.peek(), &e);
            if (e != args.peek() && *e == '\0') {
                args.take();
                if (!(v > 0.0f && v <= 1.0f)) { xolotl::log::error("xolotl", "--relaxed-drafting: P must be in (0, 1]"); { code = 2; return true; } }
                o.relaxed_drafting = v;
            }
        }
        break;
    case Flag::short_read: o.short_read = value.number; break;
    case Flag::drafter: o.drafter = text; break;
    case Flag::dmtp_weights: o.dmtp_weights = text; break;
    case Flag::draft_vocab: o.draft_vocab = text; break;
    case Flag::mtp_max_t: o.mtp_max_t = (int) value.number; break;
    case Flag::control_vector: o.cvec_files.push_back({text, 1.0f}); break;
    case Flag::control_vector_scaled: {
        // FILE:SCALE, comma-separated; the LAST colon splits
        std::stringstream list(args.next(row.name));
        std::string item;
        while (std::getline(list, item, ',')) {
            const size_t colon = item.rfind(':');
            char* end = nullptr;
            const float sc = colon == std::string::npos ? 0.0f : std::strtof(item.c_str() + colon + 1, &end);
            if (colon == std::string::npos || colon == 0 || end == item.c_str() + colon + 1 || *end != '\0') {
                xolotl::log::error("xolotl", "--control-vector-scaled: expected FILE:SCALE, got '%s'", item.c_str());
                { code = 2; return true; }
            }
            o.cvec_files.push_back({item.substr(0, colon), sc});
        }
        break;
    }
    case Flag::control_vector_layer_range: {
        model::FlagValue first, last;
        if (!model::read_number(row.name, args.next(row.name), model::FlagKind::Int, first, code)) return true;
        if (!model::read_number(row.name, args.next(row.name), model::FlagKind::Int, last, code)) return true;
        o.cvec_first = (int) first.number;
        o.cvec_last = (int) last.number;
        break;
    }
    case Flag::cvec_mode: o.cvec_mode = text == "project" ? 0 : 1; break;   // add
    case Flag::cvec_dir: {
        const std::string d = args.next(row.name);
        if (d == "per-layer") o.cvec_single = -1;
        else if (d.rfind("single:", 0) == 0) {
            model::FlagValue layer;
            if (!model::read_number(row.name, d.c_str() + 7, model::FlagKind::Int, layer, code)) return true;
            o.cvec_single = (int) layer.number;
        }
        else { xolotl::log::error("xolotl", "--cvec-dir: per-layer or single:L, got '%s'", d.c_str()); { code = 2; return true; } }
        break;
    }
    case Flag::ablate: o.ablate_file = text; break;
    case Flag::adapt_swaps: o.adapt_swaps = (int) value.number; o.adapt_swaps_given = true; break;
    case Flag::peer_exclusive: o.peer_exclusive = true; o.peer_exclusive_given = true; break;
    case Flag::no_prompt_split: o.no_prompt_split = true; break;
    case Flag::peer_adapt_swaps: o.peer_adapt_swaps = (int) value.number; break;
    case Flag::expert_profile_save: o.expert_profile_save = text; break;
    case Flag::expert_profile_save_every: o.expert_profile_save_min = value.real; break;
    case Flag::gpu_stages: o.gpu_stages = true; break;
    case Flag::mmap_experts: o.mmap_experts = true; break;
    case Flag::shared_expert_arena: o.shared_expert_arena = text; break;
    case Flag::resident_cpu_experts: o.resident_cpu_experts = o.resident_cpu_explicit = true; break;
    case Flag::resident_experts:
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
        o.resident_headroom = 0;
        break;
    case Flag::stats: o.stats = true; break;
    case Flag::profile: diag.profile = true; break;
    case Flag::wait_stats: diag.wait_stats = true; break;
    case Flag::force_zero_doorbell: diag.zero_doorbell = true; break;
    case Flag::decode_timing: diag.decode_timing = true; break;
    case Flag::exp: {
        const std::string list = args.next(row.name);   // NAME=VALUE[,NAME=VALUE...]
        for (size_t at = 0; at < list.size();) {
            size_t end = list.find(',', at);
            if (end == std::string::npos) end = list.size();
            const std::string kv = list.substr(at, end - at);
            at = end + 1;
            const size_t eq = kv.find('=');
            if (eq == std::string::npos || eq == 0) { xolotl::log::error("xolotl generate", "--exp needs NAME=VALUE"); { code = 2; return true; } }
            if (kv.substr(0, eq) == "dmtp_case") diag.exp_case = kv.substr(eq + 1);   // a path, not a number
            else diag.exp[kv.substr(0, eq)] = std::atof(kv.c_str() + eq + 1);
        }
        break;
    }
    default: return false;
    }
    return true;
}

const model::KvFormats& kv_formats() {
    static const model::KvFormats formats = {{"fp16"}, {"int8"}, {"nvfp4"}, {"k8v4"}, {"k8v5", true}};
    return formats;
}

std::optional<int> finish_flags(Options& o) {
    if (const auto code = model::check_kv(kv_formats(), o.kv, "xolotl generate")) return code;
    if (o.kv.empty()) o.kv = model::kv_default(kv_formats());
    if (!o.ablate_file.empty()) {
        uint64_t bytes = 0;
        if (!xolotl::platform::file_size(o.ablate_file, bytes) || bytes == 0) {
            xolotl::log::error("xolotl generate", "--ablate %s: cannot read the bank file", o.ablate_file.c_str());
            return 2;
        }
        // the bank rides the control vector's tables (kernels/cvec.hpp), and a second load replaces the first:
        // one set of direction tables serves the residual stream, so the two never load together
        if (!o.cvec_files.empty()) {
            xolotl::log::error("xolotl generate", "--ablate and --control-vector cannot be given together: the bank and the vector share one set of direction tables; pick one");
            return 2;
        }
    }
    if (o.diag_gpu_check) {
        xolotl::log::error("xolotl generate", "--diag-gpu-check does not run in Qwen3.8-Flash-Next's serving engine; tools/gpu_identity.py compares its greedy tokens");
        return 2;
    }
    if (o.diag_batch_check) o.serve = true;   // the batch slots exist in the serving engine, which runs the check
    // every request is served in a slot; a K/V whose attention has no batch kernels (rotated 4-bit and K8Vx formats) runs
    // each slot's window on the verifier's solo path, the slots taking turns
    if (o.serve) o.batch = std::max(o.batch, 1);
    if (o.resident_budget_given) {   // the resident mode with a RAM budget
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = true;
        o.resident_headroom = 0;
    }
    char effect[128];
    if (o.relaxed_drafting > 0.0f) {
        std::snprintf(effect, sizeof effect, "--relaxed-drafting %g accepts draft tokens the model would not pick", (double) o.relaxed_drafting);
        o.lossy.push_back({"--relaxed-drafting", effect});
    }
    return model::finish_route_flags(o, kTopK, kRoutePriorBare, "xolotl");
}

}  // namespace xolotl::models::qwen4exp
