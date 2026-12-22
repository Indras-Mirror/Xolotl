// xolotl-bench: the standard benchmark. It starts the engine as a child process and drives it over its
// stdin/stdout protocol (GEN requests, T / DONE lines) with pre-tokenized fixtures, so the tokenizer and the
// chat template cannot move the numbers. Decode fixtures run in a fixed order (draft state carries across
// requests), prefill runs on scaled, cache-busted prompts, and an optional quality session reports PPL / KLD.
#include "bench_nvml.hpp"
#include "bench_options.hpp"
#include "bench_phases.hpp"

namespace {

// The device the hardware measurements run through follows the same rule.
std::string device_default() { return default_beside(xolotl::platform::module_path(), "xolotl-mistral-device", XOLOTL_BENCH_DEVICE); }

Hardware measure_hardware() {
    Hardware h;
    const xolotl::platform::CpuInfo c = xolotl::platform::cpu_info();
    h.cpu = xolotl::program::cpu_label(c.name, c.physical_cores);
    h.ram_gbps = xolotl::program::measure_ram_read_gbps();
    const std::string dev = device_default();
    if (!dev.empty() && fs::exists(dev))
        if (const auto out = xolotl::platform::capture_output({dev, "--link-rates"}, false)) {
            h.h2d = xolotl::program::parse_link_rates(*out);
            h.integrated = xolotl::program::parse_integrated_devices(*out);
        }
    return h;
}

// What the engine said about a plan that did not come off.  The plan's JSON answer is empty then, so the log the
// probe left behind is the only thing naming the cause; without it the caller has the pack's metadata to blame.
std::string plan_complaint(const std::string& log_path) {
    std::ifstream lg(log_path);
    std::string line, last, err;
    while (std::getline(lg, line)) {
        if (line.empty()) continue;
        last = line;
        if (line.find("error:") != std::string::npos) err = line;
    }
    return err.empty() ? last : err;
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    std::string err;
    if (!parse_args(argc, argv, o, err)) {
        xolotl::log::error("xolotl-bench", "%s", err.c_str());
        return 2;
    }
    xolotl::platform::ignore_broken_pipe();   // a closed pipe surfaces as a failed write
    xolotl::platform::install_child_stop_signals();

    if (o.hardware) {
        Nvml nvml;
        if (!nvml.open()) xolotl::log::warn("xolotl-bench", "NVML is unavailable: PCIe links are NOT recorded");
        const Hardware hw = measure_hardware();
        std::vector<std::pair<std::string, Nvml::Snap>> cards;
        for (const auto& x : hw.h2d) {
            Nvml::Snap sn;
            nvml.snap_bus(x.first, sn);
            cards.emplace_back(x.first, sn);
        }
        std::fputs(hardware_text(hw, cards).c_str(), stdout);
        return 0;
    }

    if (o.community) o.no_windows = true;   // the draft log is analysis, not part of the preset

    // what to run
    const bool aux_only = (o.quality || o.kld) && !o.sel_decode && !o.sel_prefill;
    if (!o.sel_decode && !o.sel_prefill && !aux_only) {   // one of -t / -p runs only what it names
        o.decode = {"conv", "struct", "prose"};
        o.depths = {kPrefillBase};
    }
    if (o.community) o.depths = {kCommunityPrefillShort, kCommunityPrefillLong};
    auto wants = [&](const std::string& s) { return std::find(o.decode.begin(), o.decode.end(), s) != o.decode.end(); };
    const bool do_quality = o.quality;
    const bool do_kld = o.kld;
    const bool do_decode = !o.decode.empty();
    const bool do_prefill = !o.depths.empty();
    const bool do_perf = do_decode || do_prefill;
    if (do_kld && o.kld_base.empty()) {
        xolotl::log::error("xolotl-bench", "--kld needs --kld-base FILE");
        return 2;
    }

    // engine command from the model and the overrides
    const std::string engine_bin = o.engine.empty() ? engine_default() : o.engine;
    std::vector<std::string> args;
    if (!o.model.empty()) {
        args = {"--model", fs::absolute(o.model).string()};
    }
    if (engine_bin.empty() || !fs::exists(engine_bin)) {
        xolotl::log::error("xolotl-bench", "the engine binary %s does not exist (--engine BIN)", engine_bin.c_str());
        return 2;
    }
    for (const auto& kv : o.sets) set_arg(args, kv.first, kv.second);
    if (!o.spec.empty()) set_arg(args, "--spec", o.spec);
    if (o.model.empty() && o.config.empty()) for (const auto& a : o.passthrough) args.push_back(a);
    else merge_args(args, o.passthrough);
    if (!o.config.empty() && !config_defaults(o, engine_bin, args, err)) {
        xolotl::log::error("xolotl-bench", "--config %s: %s", o.config.c_str(), err.c_str());
        return 2;
    }
    const std::string model_path = o.model.empty() ? arg_value(args, "--model") : o.model;
    // the GPUs, chosen here once as the server chooses them: the engine sees only those cards and says nothing again
    std::string gpu_value;
    if (!model_path.empty()) {
        std::string gerr;
        std::vector<xolotl::program::GpuCard> used;
        // a community run takes the user's cards and mode like any other, and its row records them in engine_args
        const auto given = [&](const char* flag, const std::string& own) { return has_arg(args, flag) ? arg_value(args, flag) : own; };
        const std::string want = given("--gpu", o.gpu), mode = given("--gpu-mode", o.gpu_mode), share = given("--gpu-share", o.gpu_share);
        if (!xolotl::program::select_gpus(want, mode, share, "xolotl-bench", gpu_value, used, gerr)) {
            xolotl::log::error("xolotl-bench", "%s", gerr.c_str());
            return 2;
        }
        set_arg(args, "--gpu", gpu_value);
        if (!mode.empty()) set_arg(args, "--gpu-mode", mode);
        if (!share.empty()) set_arg(args, "--gpu-share", share);
    }
    // the plan probes ask about these cards and not about GPU 0: on a box whose first visible card is not the main
    // card's architecture - a Blackwell card with an older expert-tier peer, where enumeration may name the older
    // one first - a probe at --gpu 0 plans an engine that could never start, and an answer with no plan in it has
    // no model name in it either.  A probe is not a measurement, so a row made this way is the same row.
    const std::string probe_gpu = gpu_value.empty() ? std::string("0") : gpu_value;
    // the model, then the cards as the run has them (cards, mode, shares), then `tail`: what a plan probe passes the engine
    const auto probe_args = [&](const std::string& model, const std::vector<std::string>& tail) {
        std::vector<std::string> v = {"--model", model, "--gpu", probe_gpu};
        for (const char* flag : {"--gpu-mode", "--gpu-share"})
            if (has_arg(args, flag)) v.insert(v.end(), {flag, arg_value(args, flag)});
        v.insert(v.end(), tail.begin(), tail.end());
        return v;
    };
    if (o.community && (!o.passthrough.empty() || !o.sets.empty())) {
        // any engine flag is refused; the engine's plan for them says which are lossy, so the refusal can name those
        std::vector<std::string> extra = o.passthrough;
        for (const auto& kv : o.sets) {
            extra.push_back(kv.first);
            extra.push_back(kv.second);
        }
        std::vector<std::string> plan_args = probe_args(fs::absolute(model_path).string(), {});
        merge_args(plan_args, extra);
        std::string answer;
        const std::string plan_log = xolotl::platform::temp_dir() + "/xolotl-bench-plan-" + std::to_string((long long) xolotl::platform::process_id());
        (void) engine_plan(engine_bin, plan_args, plan_log, answer);
        std::error_code rm_ec;
        fs::remove(plan_log, rm_ec);
        xolotl::log::error("xolotl-bench", "%s", xolotl::program::community_refusal(extra, answer).c_str());
        return 2;
    }
    if (o.community) {
        std::string serr;
        if (!community_submitter_error(o, serr).empty()) {
            xolotl::log::error("xolotl-bench", "%s", serr.c_str());
            return 2;
        }
    }
    std::string community_model, community_arch, community_plan_err;
    std::string community_kv;   // the cache format a community run passes; empty when the model takes neither
    if ((do_perf && o.fixtures.empty()) || o.community) {   // the model's own fixtures, when it has them; the community row's model name
        std::string answer;
        const std::string plan_log = xolotl::platform::temp_dir() + "/xolotl-bench-plan-" + std::to_string((long long) xolotl::platform::process_id());
        const std::string abs_model = model_path.empty() ? std::string() : fs::absolute(model_path).string();
        const int asked = abs_model.empty() ? 0 : engine_plan(engine_bin, probe_args(abs_model, {}), plan_log, answer);
        if (o.community) {
            community_model = asked == 0 ? xolotl::program::plan_field(answer, "model") : std::string();
            community_arch = xolotl::program::plan_field(answer, "arch");
            const std::string adapter_kv = xolotl::program::plan_field(answer, "community_kv");
            if (asked != 0) community_plan_err = plan_complaint(plan_log);   // read it before the log is removed
            // the cache format users run: int8 when the model's list has it
            if (xolotl::program::plan_takes_kv(answer, "int8")) community_kv = "int8";
            // else the format the model's registry entry names for community rows; a model that names none runs its default
            else if (!adapter_kv.empty() && xolotl::program::plan_takes_kv(answer, adapter_kv)) community_kv = adapter_kv;
        }
        std::error_code rm_ec;
        fs::remove(plan_log, rm_ec);
        if (o.fixtures.empty()) o.fixtures = fixtures_for(fixtures_default(), answer);
    }
    std::vector<std::string> kld_flags;
    if (do_kld && !model_path.empty()) {   // what the wikitext KLD gate starts this model with, and the window it scores
        std::string answer;
        const std::string plan_log = xolotl::platform::temp_dir() + "/xolotl-bench-plan-" + std::to_string((long long) xolotl::platform::process_id()) + ".log";
        const int asked = engine_plan(engine_bin, probe_args(fs::absolute(model_path).string(), {"--ppl-base", o.kld_base}), plan_log, answer);
        std::error_code rm_ec;
        fs::remove(plan_log, rm_ec);
        if (asked != 0) {
            xolotl::log::error("xolotl-bench", "--kld: the engine cannot plan this model");
            return 1;
        }
        kld_flags = split(xolotl::program::plan_field(answer, "quality_flags"), ' ');
        const int window = std::atoi(xolotl::program::plan_field(answer, "quality_window").c_str());
        if (window > 0) o.kld_t = std::min(o.kld_t, window);
    }
    // fixtures, read before anything is started
    std::vector<std::vector<int64_t>> decode_ids(kDecodeCount);
    std::vector<std::vector<int64_t>> prefill_parts;
    if (do_decode)
        for (size_t i = 0; i < kDecodeCount; ++i) {
            if (!wants(kDecode[i].name)) continue;
            std::vector<std::vector<int64_t>> lines;
            if (!read_id_lines((fs::path(o.fixtures) / kDecode[i].file).string(), lines, err) || lines.empty()) {
                xolotl::log::error("xolotl-bench", "%s", err.empty() ? (std::string(kDecode[i].file) + " is empty").c_str() : err.c_str());
                return 2;
            }
            for (auto& l : lines) decode_ids[i].insert(decode_ids[i].end(), l.begin(), l.end());
        }
    if (do_prefill) {
        if (!read_id_lines((fs::path(o.fixtures) / "prefill.ids").string(), prefill_parts, err) || prefill_parts.size() != 3) {
            xolotl::log::error("xolotl-bench", "%s", err.empty() ? "prefill.ids needs three lines (before, body, after)" : err.c_str());
            return 2;
        }
    }

    const bool user_max_context = has_arg(args, "--max-context");
    const std::vector<std::string> base_args = args;
    // the context the fixtures need, unless the command line gives one
    if (!user_max_context) {
        if (do_perf) {
            long long need = xolotl::program::kDefaultContext;
            for (size_t i = 0; i < kDecodeCount; ++i)
                if (!decode_ids[i].empty()) need = std::max(need, (long long) decode_ids[i].size() + kDecode[i].max_new + 16);
            if (do_prefill)
                for (long long depth : o.depths) {
                    const double scale = (double) depth / (double) kPrefillBase;
                    need = std::max(need, (long long) ((double) prefill_parts[1].size() * scale) + (long long) prefill_parts[0].size() +
                                              (long long) prefill_parts[2].size() + kPrefillBaseDecode + 16);
                }
            set_arg(args, "--max-context", std::to_string(need));
        } else if (do_quality) {
            set_arg(args, "--max-context", std::to_string(o.quality_max_context));
        } else {
            set_arg(args, "--max-context", std::to_string(xolotl::program::kDefaultContext));
        }
    }
    if (!do_perf && do_quality && !has_arg(args, "--prompt-cache"))
        set_arg(args, "--prompt-cache", "0");
    if (wants("grammar") && !has_arg(args, "--grammar"))
        set_arg(args, "--grammar", "on");
    if (!community_kv.empty()) set_arg(args, "--kv", community_kv);
    if (o.print_command) {
        std::printf("%s --serve", engine_bin.c_str());
        for (const auto& a : args) std::printf(" %s", a.c_str());
        std::printf("\n");
        return 0;
    }
    if (o.community && community_model.empty()) {
        const std::string why = fmt("--community: the engine reports no community model name for %s (architecture '%s'); "
                                    "no row was written", o.model.c_str(), community_arch.c_str()) +
                                (community_plan_err.empty() ? std::string() : "\n  the engine's plan said: " + community_plan_err);
        xolotl::log::error("xolotl-bench", "%s", why.c_str());
        return 1;
    }

    // scratch files
    std::string work = o.logs;
    bool temp_work = false;
    if (work.empty()) {
        work = xolotl::platform::temp_dir() + "/xolotl-bench-" + std::to_string((long long) xolotl::platform::process_id());
        temp_work = true;
    }
    std::error_code ec;
    fs::create_directories(work, ec);
    if (ec) { xolotl::log::error("xolotl-bench", "cannot create %s", work.c_str()); return 2; }
    Cleanup cleanup{work, temp_work};

    Nvml nvml;
    const bool have_nvml = nvml.open();
    if (!have_nvml) xolotl::log::warn("xolotl-bench", "NVML is unavailable: power limits and clocks are NOT recorded");
    if (o.community && (!have_nvml || nvml.count() == 0)) {
        xolotl::log::error("xolotl-bench", "--community needs NVML (the NVIDIA driver's management library) to read the GPU names, "
                             "VRAM and enforced power limits for the row; it could not be loaded");
        return 1;
    }
    if (o.community && std::string(XOLOTL_BENCH_GIT).find_first_not_of("0123456789abcdef") != std::string::npos) {
        xolotl::log::error("xolotl-bench", "--community needs a build from a git checkout: the row records the commit");
        return 1;
    }
    if (o.community && XOLOTL_BENCH_DIRTY)
        xolotl::log::warn("xolotl-bench", "tracked files differ from commit %s; the row names that commit", XOLOTL_BENCH_GIT);
    Hardware hw;
    if (o.community) {
        hw = measure_hardware();
        if (hw.cpu.empty()) xolotl::log::warn("xolotl-bench", "the CPU could not be read; the row has no cpu");
        if (hw.ram_gbps <= 0) xolotl::log::warn("xolotl-bench", "the RAM read speed could not be measured (needs 3 GiB free); the row has no ram_gbps");
        if (hw.h2d.empty()) xolotl::log::warn("xolotl-bench", "the host-to-device copy speed could not be measured; the rows' gpus have no h2d_gbps");
    }
    std::vector<Nvml::Snap> gpus_start;
    for (size_t i = 0; i < nvml.count(); ++i) gpus_start.push_back(nvml.snap(i));

    std::vector<Result> results;
    std::map<std::string, std::string> info;
    std::string peer_line;
    std::string engine_args_text;
    std::string lossy;   // the engine's flags that change the model's output (its INFO lossy=), comma separated
    xolotl::program::quality::Summary quality;
    KldGate kld;

    // ---- performance session
    std::vector<std::string> perf_args = args;
    if (const auto rc = bench_performance(o, work, engine_bin, perf_args, decode_ids, prefill_parts, cleanup, err, lossy, info,
                                          peer_line, results, engine_args_text, nvml, gpus_start, do_perf)) return *rc;

    // ---- quality suite session (--quality FILE)
    bench_quality(o, work, engine_bin, base_args, user_max_context, lossy, info, quality, do_quality);

    // ---- wikitext KLD gate session (--kld)
    bench_kld(o, work, engine_bin, args, kld_flags, lossy, info, kld, do_kld);

    return bench_report(o, args, info, nvml, gpus_start, results, peer_line, engine_args_text, lossy, perf_args,
                        community_model, hw, quality, kld, do_perf, do_quality, do_kld);
}
