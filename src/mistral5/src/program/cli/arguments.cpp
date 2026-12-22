#include "arguments.hpp"
#include "help.hpp"
#include "tokens.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/program/options.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace basalt::program::cli {
namespace {

using model::Flag;

/// Stores one flag whose value the flag table has read (`v`; a Custom flag reads its own from `args`). The flags every
/// model takes and the ones several models keep in the common options are stored here; a model's own by its adapter.
/// An exit code ends the start: 0 after the help, 2 after an error line.
std::optional<int> store_flag(const model::FlagRow& row, const model::FlagValue& v, const std::string& word, model::FlagArgs& args,
                              CommonOptions& o, const model::ModelAdapter* adapter, bool& have_tokens) {
    basalt::core::Diag& diag = basalt::core::diagnostics();
    const std::string text = v.text != nullptr ? v.text : "";
    switch (row.id) {
    case Flag::help: usage(); return 0;
    case Flag::model: o.model = text; break;
    case Flag::tokens: {
        if (have_tokens) { basalt::log::error("basalt", "supply one token input only"); return 2; }
        std::string e;
        if (!parse_i64_list(args.next(row.name), o.tokens, e)) { basalt::log::error("basalt", "%s", e.c_str()); return 2; }
        have_tokens = true;
        break;
    }
    case Flag::tokens_file:
        if (have_tokens) { basalt::log::error("basalt", "supply one token input only"); return 2; }
        if (const auto code = load_tokens_file(args.next(row.name), o.tokens)) return *code;
        have_tokens = true;
        break;
    case Flag::max_new: o.max_new = v.number; break;
    case Flag::max_context: o.max_context = v.number; break;
    case Flag::diag_dump: o.diag_dump = text; break;
    case Flag::diag_tier_ram: o.diag_tier_ram = (int) v.number; break;
    case Flag::diag_tier_vram: o.diag_tier_vram = (int) v.number; break;
    case Flag::diag_tier_frozen: o.diag_tier_frozen = true; break;
    case Flag::diag_sleep_refuse: o.diag_sleep_refuse = true; break;
    case Flag::diag_serial_prompt: o.diag_serial_prompt = true; break;
    case Flag::diag_logits: o.diag_logits = text; break;
    case Flag::diag_batch_check: o.diag_batch_check = true; break;
    case Flag::diag_gpu_check: o.diag_gpu_check = true; break;
    case Flag::diag_gpu_same: o.diag_gpu_same = true; break;
    case Flag::diag_gpu_trace: o.diag_gpu_trace = text; break;
    case Flag::diag_gpu_ref: o.diag_gpu_ref = text; break;
    case Flag::image: o.images.push_back(text); break;
    case Flag::image_at: o.image_at.push_back(v.number); break;
    case Flag::image_pad_id: o.image_pad_id = v.number; o.image_pad_given = true; break;
    case Flag::greedy: o.greedy = true; break;
    case Flag::seed: {
        const std::string value = args.next(row.name);
        uint64_t s = 0;
        const auto res = std::from_chars(value.data(), value.data() + value.size(), s);
        if (res.ec != std::errc{} || res.ptr != value.data() + value.size()) {
            basalt::log::error("basalt", "--seed needs an unsigned 64-bit integer");
            return 2;
        }
        o.seed = s;
        o.greedy = false;
        break;
    }
    case Flag::top_k: o.top_k = (int) v.number; break;
    case Flag::top_p: {
        const char* raw = args.next(row.name);
        char* end = nullptr;
        const float p = std::strtof(raw, &end);
        if (end == raw || *end != '\0' || !std::isfinite(p) || !(p > 0.0f && p <= 1.0f)) {
            basalt::log::error("basalt", "--top-p needs a finite number in (0, 1]");
            return 2;
        }
        o.top_p = p;
        break;
    }
    case Flag::temperature: {
        const char* raw = args.next(row.name);
        char* end = nullptr;
        const float t = std::strtof(raw, &end);
        if (end == raw || *end != '\0' || !std::isfinite(t) || t < 0.0f) {
            basalt::log::error("basalt", "--temperature needs a finite number >= 0");
            return 2;
        }
        o.temperature = t;
        break;
    }
    case Flag::pool_workers: o.pool_workers = (int) v.number; o.pool_workers_given = true; break;
    case Flag::pool_affinity:
        o.pool_affinity_given = true;
        o.pool_affinity = text == "auto" ? basalt::kernels::cpu::PoolAffinity::Auto
                          : text == "all" ? basalt::kernels::cpu::PoolAffinity::All
                                          : basalt::kernels::cpu::PoolAffinity::PCores;   // p-cores
        break;
    case Flag::expert_cache: {
        const char* value = args.next(row.name);
        if (std::strcmp(value, "auto") == 0) { o.expert_cache = -1; break; }
        model::FlagValue n;
        int code = 0;
        if (!model::read_number(row.name, value, model::FlagKind::Int, n, code)) return code;
        o.expert_cache = (int) n.number;
        break;
    }
    case Flag::gpu: o.gpu = text; break;
    case Flag::gpu_mode: o.gpu_mode = text; break;
    case Flag::gpu_share: o.gpu_share = text; break;
    case Flag::gpu_plan: o.gpu_plan = true; break;
    case Flag::plan_reclaim_mib: {
        std::string e;
        if (!parse_plan_reclaim(args.next(row.name), o.plan_reclaim, e)) { basalt::log::error("basalt", "--%s", e.c_str()); return 2; }
        break;
    }
    case Flag::diag_gpu_cut: o.diag_gpu_cut = (int) v.number; break;
    case Flag::ppl_base: o.ppl_base = text; break;
    case Flag::ppl_out: o.ppl_out = text; break;
    case Flag::vram_reserve_mib: o.vram_reserve_mib = (int) v.number; o.vram_reserve_given = true; break;
    case Flag::max_running: o.max_running = (int) v.number; break;   // a model of one slot has no slot flags: the table leaves it out
    case Flag::grammar: o.grammar = text == "on"; break;
    case Flag::script_filter:
        o.script_filter = text == "auto"        ? CommonOptions::ScriptFilter::auto_mode
                          : text == "ban-cjk"   ? CommonOptions::ScriptFilter::ban_cjk
                          : text == "ban-latin" ? CommonOptions::ScriptFilter::ban_latin
                                                : CommonOptions::ScriptFilter::off;
        break;
    case Flag::more_samplers: o.more_samplers = text == "on"; break;
    case Flag::kv_pool: {
        const std::string value = args.next(row.name);
        std::string why;
        if (!basalt::core::parse_kv_floor(value, o.kv_floor, why)) { basalt::log::error("basalt", "--kv-pool: %s", why.c_str()); return 2; }
        break;
    }
    case Flag::gap_warnings: {
        diag.gap_warnings = true;
        const bool eq = word.size() > 14 && word[14] == '=';   // the value after the =
        std::string value = eq ? word.substr(15) : std::string();
        if (!eq && args.peek() != nullptr) {   // the server splits --flag=VALUE into two words: consume the next only when it is a value
            const std::string nx = args.peek();
            char* e = nullptr;
            std::strtod(nx.c_str(), &e);   // whatever its value: a number is this flag's word, judged below
            if (nx == "all" || (e != nx.c_str() && *e == '\0')) { value = nx; args.take(); }
        }
        if (eq && value.empty()) { basalt::log::error("basalt", "--gap-warnings: N > 0 or all"); return 2; }
        if (!value.empty()) {   // all: no per-slot limit; N: the bar in ms, a finite number > 0
            if (value == "all") diag.gap_warnings_all = true;
            else {
                char* end = nullptr;
                const double bar = std::strtod(value.c_str(), &end);
                if (!(end != value.c_str() && *end == '\0' && std::isfinite(bar) && bar > 0.0)) {
                    basalt::log::error("basalt", "--gap-warnings: N > 0 or all");
                    return 2;
                }
                diag.gap_warnings_bar_ms = bar;
            }
        }
        break;
    }
    case Flag::trace_ring: {
        const bool eq = word.size() > 12 && word[12] == '=';   // the value after the =
        std::string value = eq ? word.substr(13) : std::string("10");   // bare --trace-ring: 10 s of history
        if (!eq && args.peek() != nullptr) {   // the server splits --flag=VALUE into two words: consume the next only when it is a number
            const std::string nx = args.peek();
            char* e = nullptr;
            std::strtod(nx.c_str(), &e);   // a number is this flag's word, judged below
            if (e != nx.c_str() && *e == '\0') { value = nx; args.take(); }
        }
        char* end = nullptr;
        const double s = std::strtod(value.c_str(), &end);   // --trace-ring= with nothing after the = fails here
        if (!(end != value.c_str() && *end == '\0' && std::isfinite(s) && s > 0.0 && s <= 60.0)) {
            basalt::log::error("basalt", "--trace-ring: SECONDS in (0, 60]");
            return 2;
        }
        diag.trace_ring_s = s;
        break;
    }
    case Flag::trace_gap_ms: {
        const bool eq = word.size() > 14 && word[14] == '=';   // the value after the =
        std::string value;   // a value is required: --trace-gap-ms=MS or --trace-gap-ms MS
        if (eq) value = word.substr(15);
        else if (args.peek() != nullptr) { value = args.peek(); args.take(); }
        char* end = nullptr;
        const double ms = std::strtod(value.c_str(), &end);   // --trace-gap-ms with no value fails here
        if (!(end != value.c_str() && *end == '\0' && std::isfinite(ms) && ms > 0.0)) {
            basalt::log::error("basalt", "--trace-gap-ms: MS is a finite number > 0");
            return 2;
        }
        diag.trace_gap_ms = ms;
        break;
    }
    case Flag::trace_dir: diag.trace_dir = text; break;
    case Flag::stop_eos: o.stop_eos = true; break;
    case Flag::serve: o.serve = true; break;
    case Flag::reproducible: o.reproducible = true; break;
    case Flag::vision: o.vision = true; o.vision_in_engine = true; break;
    case Flag::vision_external: o.vision = true; break;
    case Flag::prompt_cache: o.prompt_cache = (int) v.number; break;
    case Flag::conversation_cache_dir: o.conversation_cache_dir = text; break;
    case Flag::conversation_cache_prefault_mib: o.conversation_cache_prefault_mib = v.number; break;
    case Flag::conversation_cache_mib: o.conversation_cache_mib = v.number; break;
    case Flag::conversation_cache_min_free_mib: o.conversation_cache_min_free_mib = v.number; break;
    case Flag::conversation_cache_disk_mib: o.conversation_cache_disk_mib = v.number; break;
    case Flag::conversation_cache_disk_queue_mib: o.conversation_cache_disk_queue_mib = v.number; break;
    case Flag::conversation_cache_min_tokens: o.conversation_cache_min_tokens = (int) v.number; break;
    case Flag::conversation_idle_seconds: o.conversation_idle_seconds = (int) v.number; break;
    case Flag::conversation_cache_disk_min_tokens: o.conversation_cache_disk_min_tokens = (int) v.number; break;
    case Flag::ram_reserve_mib: o.ram_reserve_mib = v.number; break;
    case Flag::checkpoint_pool_mib: o.checkpoint_pool_mib = v.number; break;
    case Flag::conversation_cache_slots: o.conversation_cache_slots = (int) v.number; break;
    case Flag::conversation_cache_eviction:
        o.conversation_cache_eviction = text == "lru" ? CommonOptions::ConversationEviction::Lru : CommonOptions::ConversationEviction::Value;
        break;
    case Flag::prompt_cache_root: o.prompt_cache_root = v.number; break;
    case Flag::stall_seconds: o.stall_seconds = (int) v.number; break;
    case Flag::turn_token: o.turn_token = v.number; o.turn_token_given = true; break;
    case Flag::tail_role_token: o.tail_role_token = v.number; break;
    case Flag::eos_ids: {
        std::string e;
        if (!parse_i64_list(args.next(row.name), o.eos_ids, e)) { basalt::log::error("basalt", "--eos-ids: %s", e.c_str()); return 2; }
        o.stop_eos = true;
        break;
    }
    case Flag::peer_reserve_mib: {
        // one value for every peer, or a comma-separated list with one per peer in --gpu order
        const std::string raw = args.next(row.name);
        std::vector<int> vals;
        bool ok = !raw.empty();
        for (size_t pos = 0; ok;) {
            const size_t comma = raw.find(',', pos);
            const size_t end = comma == std::string::npos ? raw.size() : comma;
            int64_t number = 0;
            const auto r = std::from_chars(raw.data() + pos, raw.data() + end, number);
            if (end == pos || r.ec != std::errc{} || r.ptr != raw.data() + end || number < 0 || number > INT32_MAX) {
                ok = false;
                break;
            }
            vals.push_back((int) number);
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        if (!ok) {
            basalt::log::error("basalt", "--peer-reserve-mib needs a nonnegative integer or comma-separated list (like 450,2600)");
            return 2;
        }
        o.peer_reserve_mib = vals[0];
        o.peer_reserve_given = true;
        o.peer_reserves_mib.clear();
        if (vals.size() > 1) o.peer_reserves_mib = std::move(vals);
        break;
    }
    case Flag::expert_profile: o.expert_profile = text; break;
    case Flag::resident_budget_gib: {
        const char* raw = args.next(row.name);
        char* end = nullptr;
        const double gib = std::strtod(raw, &end);
        if (end == raw || *end != '\0' || !std::isfinite(gib) || !(gib > 0.0) || gib > (double) (UINT64_MAX >> 30)) {
            basalt::log::error("basalt generate", "--resident-budget-gib needs a finite number > 0");
            return 2;
        }
        o.resident_budget = (uint64_t) (gib * 1073741824.0);
        o.resident_budget_given = true;
        break;
    }
    // the flags of several models that the common options hold: the table names the models that take each
    case Flag::kv: o.kv = text; break;
    case Flag::kv_resident: o.kv_resident = v.number; break;
    case Flag::ple_io: o.ple_io = text; break;
    case Flag::spec: o.spec = (int) v.number; o.spec_given = true; break;
    case Flag::spec_oracle: o.spec_oracle = text; break;
    case Flag::suffix_draft: o.suffix_draft = (int) v.number; break;
    case Flag::draft_log: diag.draft_log = text; break;
    case Flag::diag_teacher: o.diag_teacher = true; break;
    case Flag::diag_rows: o.diag_rows = (int) v.number; break;
    case Flag::diag_drafter_gpu: o.drafter_device = (int) v.number; break;
    case Flag::diag_tree_verify: diag.exp["dense-tree-check"] = 1.0; break;
    case Flag::no_prompt_skip: o.no_prompt_skip = true; break;
    case Flag::rope_scaling: o.rope.type = text; break;
    case Flag::rope_scale: o.rope.scale = v.real; break;
    case Flag::rope_freq_base: o.rope.freq_base = v.real; break;
    case Flag::rope_freq_scale: o.rope.freq_scale = v.real; break;
    case Flag::yarn_orig_ctx: o.rope.orig_ctx = v.real; break;
    case Flag::yarn_ext_factor: o.rope.ext_factor = v.real; break;
    case Flag::yarn_attn_factor: o.rope.attn_factor = v.real; break;
    case Flag::yarn_beta_fast: o.rope.beta_fast = v.real; break;
    case Flag::yarn_beta_slow: o.rope.beta_slow = v.real; break;
    case Flag::route_tail_skip:
    case Flag::route_prior: {
        int code = 0;
        model::read_route_flag(row.id, args, o.route, code);
        if (code != 0) return code;
        break;
    }
    default: {   // a model's own
        int code = 0;
        if (adapter == nullptr || !adapter->apply_flag(row, v, args, o, code)) {
            basalt::log::error("basalt", "unknown argument: %s", word.c_str());
            usage();
            return 2;
        }
        if (code != 0) return code;
    }
    }
    return std::nullopt;
}

}  // namespace

std::optional<int> parse_options(int argc, char** argv, CommonOptions& o, const model::ModelAdapter* adapter) {
    bool have_tokens = false;
    const char* arch = adapter != nullptr ? adapter->arch() : nullptr;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        model::FlagArgs args(argc, argv, i);
        // An unknown flag is an ERROR and not a warning: a typo'd `--max-neww` that silently generated 16
        // tokens would look like a working run.  A flag another model takes is unknown to this one.
        const model::FlagRow* row = model::find_flag(a, arch);
        if (row == nullptr) {
            basalt::log::error("basalt", "unknown argument: %s", a.c_str());
            usage();
            return 2;
        }
        model::FlagValue value;
        int code = 0;
        if (!model::read_flag(*row, arch, args, value, code)) return code;
        if (const std::optional<int> done = store_flag(*row, value, a, args, o, adapter, have_tokens)) return done;
    }
    if (!o.plan_reclaim.empty() && !o.gpu_plan) {
        basalt::log::error("basalt", "--plan-reclaim-mib: only with --gpu-plan");
        return 2;
    }
    basalt::platform::set_ram_reserve((uint64_t) o.ram_reserve_mib << 20);
    if (o.serve && o.ram_reserve_mib == 0 && !o.gpu_plan)
        basalt::log::warn("basalt", "RAM guard off (--ram-reserve-mib 0): low RAM can stop the engine or the machine");
    // a served start runs --max-running slots; 1 given is the same as unset (flag_rules.hpp): a pooled start runs one slot
    // over the KV pool, any other its solo session; a model of one slot has no slot flags
    if (adapter != nullptr && adapter->max_slots() > 1)
        o.batch = resolve_batch_slots(o.max_running, o.serve, adapter->pooled_slots(o));
    if (adapter != nullptr)
        if (const std::optional<int> code = adapter->finish_flags(o)) return code;
    if (adapter != nullptr && o.batch > adapter->max_slots()) {
        basalt::log::error("basalt", "%s", basalt::core::refuse_settings("--max-running " + std::to_string(o.batch) + ": " + adapter->arch() +
                                                                       " batches at most " + std::to_string(adapter->max_slots()) + " slots").c_str());
        return 2;
    }
    if (o.stall_seconds < 0) {
        basalt::log::error("basalt", "--stall-seconds %d: a count of seconds, 0 = never", o.stall_seconds);
        return 2;
    }
    if (!o.lossy.empty()) {
        basalt::log::warn("basalt", "lossy flags enabled, these flags will affect the accuracy of the served model");
        for (const auto& f : o.lossy) basalt::log::warn("basalt", "%s", f.effect.c_str());
    }
    return std::nullopt;
}

}  // namespace basalt::program::cli
