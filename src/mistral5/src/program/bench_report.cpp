// src/program/bench_report.cpp - the xolotl-bench report: the table, the community row and the JSON.

#include "bench_nvml.hpp"
#include "bench_options.hpp"
#include "bench_phases.hpp"

namespace {

using xolotl::program::json_quote;

// Streaming JSON writer: commas and key/value pairing are tracked here.
class JW {
public:
    void begin_obj() { pre(); s_ += '{'; first_.push_back(true); }
    void end_obj() { s_ += '}'; first_.pop_back(); }
    void begin_arr() { pre(); s_ += '['; first_.push_back(true); }
    void end_arr() { s_ += ']'; first_.pop_back(); }
    void key(const std::string& k) { pre(); s_ += json_quote(k); s_ += ':'; key_ = true; }
    void str(const std::string& v) { pre(); s_ += json_quote(v); }
    void num(double v) {
        pre();
        s_ += std::isfinite(v) ? fmt("%.6g", v) : std::string("null");
    }
    void integer(long long v) { pre(); s_ += std::to_string(v); }
    void boolean(bool v) { pre(); s_ += v ? "true" : "false"; }
    const std::string& text() const { return s_; }

private:
    void pre() {
        if (key_) { key_ = false; return; }
        if (!first_.empty()) {
            if (!first_.back()) s_ += ',';
            first_.back() = false;
        }
    }
    std::string s_;
    std::vector<bool> first_;
    bool key_ = false;
};

}  // namespace

namespace bench_detail {

int bench_report(const Options& o, const std::vector<std::string>& args, std::map<std::string, std::string>& info,
                 const Nvml& nvml, const std::vector<Nvml::Snap>& gpus_start, const std::vector<Result>& results,
                 const std::string& peer_line, const std::string& engine_args_text, const std::string& lossy,
                 const std::vector<std::string>& perf_args, const std::string& community_model, const Hardware& hw,
                 const xolotl::program::quality::Summary& quality, const KldGate& kld, bool do_perf, bool do_quality,
                 bool do_kld) {
    // ---- report
    const std::string model = arg_value(args, "--model");

    // First finite positive value on the first line of an nvidia-smi CSV reply (e.g. "[N/A], 250.00" -> 250.0).
    auto first_positive_csv = [](const std::string& csv) -> double {
        const size_t nl = csv.find_first_of("\r\n");
        const std::string line = nl == std::string::npos ? csv : csv.substr(0, nl);
        for (const std::string& field : split(line, ',')) {
            char* end = nullptr;
            const double v = std::strtod(field.c_str(), &end);
            if (end == field.c_str()) continue;
            while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) ++end;
            if (*end == '\0' && std::isfinite(v) && v > 0) return v;
        }
        return -1;
    };

    // the power limit of the primary GPU (the first card the engine reports, by PCI bus id): as set now, or the label the caller gave
    std::string primary_bus;
    if (info.count("gpus")) primary_bus = info["gpus"].substr(0, info["gpus"].find(','));
    Nvml::Snap primary;
    const bool have_primary = !primary_bus.empty() && nvml.snap_bus(primary_bus, primary);
    std::string power = "unknown";
    if (!o.power_label.empty()) {
        power = o.power_label;
        if (all_digits(power)) power += " W";
    } else if (have_primary && primary.effective_power_limit_w() > 0) {
        power = fmt("%.0f W", primary.effective_power_limit_w());
    } else if (primary_bus.empty() && !gpus_start.empty() && gpus_start[0].effective_power_limit_w() > 0) {
        power = fmt("%.0f W", gpus_start[0].effective_power_limit_w());
    } else if (const auto smi = xolotl::platform::capture_output(
                   {"nvidia-smi", "-i", primary_bus.empty() ? "0" : primary_bus,
                    "--query-gpu=power.limit,enforced.power.limit", "--format=csv,noheader,nounits"}, false);
               smi) {
        if (const double w = first_positive_csv(*smi); w > 0) power = fmt("%.0f W", w);
    }
    // an integrated GPU has no power limit NVML reads (the system's is not the GPU's): no warning, the table says unknown.
    // Under --community a discrete GPU cannot use --power-label; the community-row check below reports any unread limit.
    bool primary_integrated = have_primary && (primary.vram_gib <= 0 || hw.is_integrated(primary_bus));
    if (power == "unknown" && !primary_integrated && !o.community && have_primary) {
        const std::string dev = default_beside(xolotl::platform::module_path(), "xolotl-mistral-device", XOLOTL_BENCH_DEVICE);
        if (!dev.empty() && fs::exists(dev)) {
            if (const auto out = xolotl::platform::capture_output({dev, "--integrated"}, false)) {
                Hardware devices;
                devices.integrated = xolotl::program::parse_integrated_devices(*out);
                primary_integrated = devices.is_integrated(primary_bus);
            }
        }
    }
    if (power == "unknown" && !primary_integrated && !o.community)
        xolotl::log::warn("xolotl-bench", "the power limit could not be read; pass --power-label W");

    // one table row per test: values over the repetitions
    struct Row {
        std::string test;
        bool decode = false;
        std::vector<double> ts, acc, dlen;
        bool spec = false;   // some request drafted
    };
    std::vector<Row> rows;
    for (long long depth : o.depths) {
        Row r;
        r.test = fmt("pp%lld", depth);
        for (const Result& x : results)
            if (x.name == "prefill" && x.depth == depth) r.ts.push_back(prefill_engine_ts(x.d));
        if (!r.ts.empty()) rows.push_back(std::move(r));
    }
    for (size_t i = 0; i < kDecodeCount; ++i) {
        Row r;
        r.test = std::string("tg ") + kDecode[i].name;
        r.decode = true;
        for (const Result& x : results)
            if (x.name == kDecode[i].name) {
                r.ts.push_back(tok_s(x.d));
                r.acc.push_back(x.d.offered > 0 ? 100.0 * (double) x.d.accepted / (double) x.d.offered : 0.0);
                r.dlen.push_back(x.d.offered > 0 ? (double) x.d.offered / window_count(x) : 0.0);
                r.spec = r.spec || x.d.offered > 0;
            }
        if (!r.ts.empty()) rows.push_back(std::move(r));
    }
    auto mean = [](const std::vector<double>& v) {
        double s = 0;
        for (double x : v) s += x;
        return v.empty() ? 0.0 : s / (double) v.size();
    };
    auto sd = [&](const std::vector<double>& v) {
        if (v.size() < 2) return 0.0;
        const double m = mean(v);
        double s = 0;
        for (double x : v) s += (x - m) * (x - m);
        return std::sqrt(s / (double) (v.size() - 1));
    };
    auto ulen = [](const std::string& s) {
        size_t n = 0;
        for (unsigned char c : s)
            if ((c & 0xC0) != 0x80) ++n;
        return n;
    };

    std::string rep;
    if (o.format == "md" && do_perf) {
        rep += fmt("xolotl-bench  build %s  power limit %s%s\n\n", XOLOTL_BENCH_GIT, power.c_str(), lossy.empty() ? "" : "  LOSSY");
        std::vector<std::array<std::string, 4>> cells;
        cells.push_back({"test", "t/s", "accept %", "draft len"});
        for (const Row& r : rows) {
            std::string ts = o.reps > 1 ? fmt("%.0f \xC2\xB1 %.0f", mean(r.ts), sd(r.ts)) : fmt("%.0f", mean(r.ts));
            cells.push_back({r.test, ts, r.decode && r.spec ? fmt("%.1f", mean(r.acc)) : "-",
                             r.decode && r.spec ? fmt("%.2f", mean(r.dlen)) : "-"});
        }
        size_t w[4] = {0, 0, 0, 0};
        for (const auto& c : cells)
            for (size_t k = 0; k < 4; ++k) w[k] = std::max(w[k], ulen(c[k]));
        auto cell = [&](const std::string& s, size_t k) {
            const std::string pad(w[k] - ulen(s), ' ');
            return k == 0 ? s + pad : pad + s;
        };
        for (size_t ri = 0; ri < cells.size(); ++ri) {
            std::string l = "|";
            for (size_t k = 0; k < 4; ++k) l += " " + cell(cells[ri][k], k) + " |";
            rep += l + "\n";
            if (ri == 0) {
                std::string s = "|";
                for (size_t k = 0; k < 4; ++k) s += " " + std::string(w[k] - (k == 0 ? 0 : 1), '-') + (k == 0 ? "" : ":") + " |";
                rep += s + "\n";
            }
        }
    }
    std::string community_row;
    xolotl::program::CommunityRow crow;
    if (o.community) {
        // one aggregate per direction over the single cold pass: tokens over time summed across requests
        double pre_tps[2] = {0, 0}, pre_s[2] = {0, 0}, dec_tok = 0, dec_ms = 0;
        double t_tok[3] = {}, t_ms[3] = {}, t_acc[3] = {}, t_off[3] = {}, t_win[3] = {};   // per decode fixture
        for (const Result& x : results) {
            if (x.name == "prefill") {
                const int k = x.depth == kCommunityPrefillLong ? 1 : 0;
                pre_tps[k] = prefill_engine_ts(x.d);
                pre_s[k] = x.d.prompt_ms / 1000.0;
            } else {
                dec_tok += (double) x.d.generated;
                dec_ms += x.d.decode_ms;
                for (int k = 0; k < 3; ++k)
                    if (x.name == xolotl::program::kCommunityTestNames[k]) {
                        t_tok[k] += (double) x.d.generated;
                        t_ms[k] += x.d.decode_ms;
                        t_acc[k] += (double) x.d.accepted;
                        t_off[k] += (double) x.d.offered;
                        t_win[k] += window_count(x);   // the table's draft length counts windows the same way
                    }
            }
        }
        std::string gpu_err;
        std::vector<std::pair<std::string, Nvml::Snap>> cards;
        const uint64_t ram_b = xolotl::platform::total_physical_memory();
        const double host_ram_gib = (double) ram_b / (double) (1ull << 30);
        double carveout_total_gib = 0;
        std::vector<std::string> seen_carveouts;
        for (const std::string& id : xolotl::program::split_gpu_ids(info.count("gpus") ? info["gpus"] : "")) {
            Nvml::Snap g;
            if (!nvml.snap_bus(id, g) || g.name.empty()) {
                gpu_err = "NVML could not read the GPU at " + id;
                break;
            }
            // an integrated GPU shares the machine's memory and has no power limit NVML reads: its memory is the
            // host RAM plus any dedicated carve-out NVML reports (which the OS excludes from total physical memory),
            // and its power is the submitter's to state, since the SoC's limit is not the GPU's
            const bool integrated = g.vram_gib <= 0 || hw.is_integrated(id);
            if (integrated) {
                const double carveout_gib = g.vram_gib > 0 ? g.vram_gib : 0.0;
                g.vram_gib = host_ram_gib + carveout_gib;
                const std::string norm_id = xolotl::program::normalize_bus_id(id);
                if (carveout_gib > 0 && !norm_id.empty() &&
                    std::find(seen_carveouts.begin(), seen_carveouts.end(), norm_id) == seen_carveouts.end()) {
                    seen_carveouts.push_back(norm_id);
                    carveout_total_gib += carveout_gib;
                }
                g.power_enforced_w = o.power_label.empty() ? -1 : std::atof(o.power_label.c_str());
                g.pcie_gen = g.pcie_width = -1;   // no PCIe link: NVML's answer for one is not a link
                if (g.power_enforced_w <= 0) {
                    gpu_err = "the GPU at " + id + " is integrated and NVML reads no power limit for it: pass --power-label W "
                              "with the system's power limit";
                    break;
                }
            }
            if (!integrated && !o.power_label.empty()) {   // a discrete card's row takes the limit NVML reads, never a label
                gpu_err = "--power-label is for an integrated GPU; NVML reads the limit of the GPU at " + id;
                break;
            }
            if (g.vram_gib <= 0 || g.power_enforced_w <= 0) {
                gpu_err = "NVML could not read the GPU at " + id;
                break;
            }
            g.name = short_card(g.name);
            const std::string norm_id = xolotl::program::normalize_bus_id(id);
            int peak_sm = 0, peak_mem = 0;
            for (const Result& r : results) {
                for (const GpuClock& gc : r.gpu_clocks) {
                    if (gc.bus == norm_id) {
                        peak_sm = std::max(peak_sm, gc.sm_mhz);
                        peak_mem = std::max(peak_mem, gc.mem_mhz);
                    }
                }
            }
            crow.gpus.push_back({g.name, g.vram_gib, g.power_enforced_w, pcie_text(g), h2d_of(hw, id), peak_sm, peak_mem});
            cards.emplace_back(id, g);
        }
        if (gpu_err.empty() && crow.gpus.empty()) gpu_err = "the engine did not report which GPUs it used";
        if (gpu_err.empty() && (pre_tps[0] <= 0 || pre_tps[1] <= 0 || dec_ms <= 0)) gpu_err = "a request reported no time";
        if (gpu_err.empty() && ram_b == 0) gpu_err = "the system RAM size could not be read";
        if (!gpu_err.empty()) {
            xolotl::log::error("xolotl-bench", "cannot write the community row: %s", gpu_err.c_str());
            std::fputs(rep.c_str(), stdout);
            return 1;
        }
        std::time_t now = std::time(nullptr);
        char day[16] = {};
        std::strftime(day, sizeof day, "%Y-%m-%d", std::localtime(&now));
        crow.submitter = o.submitter;
        crow.date = day;
        crow.commit = XOLOTL_BENCH_GIT;
        crow.engine_version = XOLOTL_VERSION;
        crow.preset = "community-1";
        crow.model = community_model;
        if (!info.count("kv") || info["kv"].empty()) {
            xolotl::log::error("xolotl-bench", "cannot write the community row: the engine did not report its KV cache format");
            return 1;
        }
        crow.kv = info["kv"];
        crow.ram_gib = host_ram_gib + carveout_total_gib;
        crow.cpu = hw.cpu;
        crow.ram_gbps = hw.ram_gbps;
        crow.os = xolotl::platform::host_os_name();
        crow.quant = info.count("quant") ? info["quant"] : xolotl::program::kUnknownLabel;
        crow.prefill_16k_tps = pre_tps[0];
        crow.prefill_64k_tps = pre_tps[1];
        crow.decode_tps = dec_tok / (dec_ms / 1000.0);
        for (int k = 0; k < 3; ++k) {
            crow.tests[k].decode_tps = t_ms[k] > 0 ? t_tok[k] / (t_ms[k] / 1000.0) : 0.0;
            if (t_off[k] > 0) {
                crow.tests[k].accept_pct = 100.0 * t_acc[k] / t_off[k];
                crow.tests[k].draft_len = t_off[k] / t_win[k];
            }
        }
        // the arguments the preset passed, without the model's path (the row names the model and quant)
        for (size_t k = 0; k < perf_args.size(); ++k) {
            if (perf_args[k] == "--model") { ++k; continue; }
            crow.engine_args += (crow.engine_args.empty() ? "" : " ") + perf_args[k];
        }
        community_row = xolotl::program::community_row_text(crow);
        rep += "\n" + hardware_text(hw, cards);
        rep += fmt("\ncommunity-1: prefill 16K %.1f t/s (%.1f s), prefill 64K %.1f t/s (%.1f s), decode %.1f t/s (%.0f tokens in %.1f s), "
                   "each measured cold\n",
                   pre_tps[0], pre_s[0], pre_tps[1], pre_s[1], dec_tok / (dec_ms / 1000.0), dec_tok, dec_ms / 1000.0);
    }
    if (o.format == "md" && do_quality) {
        rep += fmt("\nquality suite: %s (role=%s, top=%d, max_context=%d, boot=%d%s)\n",
                   quality.ref_path.c_str(), xolotl::program::quality::role_filter_name(quality.role),
                   quality.top_k, quality.max_context, quality.boot, quality.smoke ? ", smoke" : "");
        if (!quality.ran) {
            rep += "quality suite failed: " + quality.err + "\n";
        } else {
            rep += fmt("rows %lld  conversations %lld", (long long) quality.n_rows, (long long) quality.n_convs);
            if (quality.n_convs_skipped > 0) rep += fmt(" (%lld skipped > max_context)", (long long) quality.n_convs_skipped);
            rep += "\n";
            rep += fmt("KLD mean %.6f +/- %.6f  (naive +/- %.6f)\n", quality.kld_mean, quality.kld_se, quality.kld_naive_se);
            rep += fmt("  median %.6f  p90 %.6f  p95 %.6f  p99 %.6f  p99.9 %.6f  max %.6f\n",
                       quality.kld_median, quality.kld_p90, quality.kld_p95, quality.kld_p99, quality.kld_p99_9, quality.kld_max);
            rep += fmt("same top-1 %.2f +/- %.2f%%   mean dp %.2f +/- %.2f%%   RMS dp %.2f +/- %.2f%%\n",
                       quality.top1 * 100.0, quality.top1_se * 100.0,
                       quality.dp_mean * 100.0, quality.dp_mean_se * 100.0,
                       quality.dp_rms * 100.0, quality.dp_rms_se * 100.0);
            rep += fmt("PPL %.4f +/- %.4f   base PPL %.4f +/- %.4f   ln(PPL/base) %.6f +/- %.6f   ratio %.6f +/- %.6f\n",
                       quality.ppl_q, quality.ppl_q_se, quality.ppl_base, quality.ppl_base_se,
                       quality.ln_ppl_ratio, quality.ln_ppl_ratio_se, quality.ppl_ratio, quality.ppl_ratio_se);
            if (quality.rows_target_outside_topk > 0)
                rep += fmt("rows with next token outside top-K (excluded from PPL): %lld\n", (long long) quality.rows_target_outside_topk);
            if (quality.missing_ref_ids > 0)
                rep += fmt("warning: %lld reference ids missing from top-K rows (non-target ids bounded by row minimum)\n", (long long) quality.missing_ref_ids);
        }
    }
    if (o.format == "md" && do_kld) {
        rep += fmt("\nkld gate: %d chunks asked, T=%d\n", kld.n_chunks_asked, kld.t);
        if (!kld.ran) {
            rep += "kld gate failed: " + kld.err + "\n";
        } else {
            rep += fmt("chunks %lld  rows %lld\n", kld.chunks, kld.rows);
            rep += fmt("PPL %.4f +/- %.4f   base PPL %.4f   ln(PPL/base) %.5f\n", kld.ppl, kld.ppl_err, kld.base_ppl, kld.ln_ratio);
            rep += fmt("KLD mean %.5f  median %.5f  p99 %.4f  max %.4f\n", kld.kld_mean, kld.kld_median, kld.kld_p99, kld.kld_max);
            rep += fmt("same top-1 %.2f%%   mean |dlogp| of the base top-1 %.5f\n", kld.top1_pct, kld.dlogp);
        }
    }
    if (o.format == "md" && !lossy.empty()) rep += "\nLOSSY: lossy flags were on, so these numbers don't compare with a run without them\n";

    if (o.format == "json") {
        JW j;
        j.begin_obj();
        j.key("engine_version"); j.str(XOLOTL_VERSION);
        j.key("commit"); j.str(XOLOTL_BENCH_GIT);
        j.key("build_type"); j.str(XOLOTL_BENCH_BUILD_TYPE);
        j.key("cuda_toolkit"); j.str(XOLOTL_BENCH_CUDA);
        j.key("power_limit"); j.str(power);
        j.key("repetitions"); j.integer(o.reps);
        j.key("driver"); j.str(nvml.driver());
        j.key("cuda_driver"); j.str(nvml.cuda_driver());
        j.key("gpus");
        j.begin_arr();
        for (const auto& g : gpus_start) {
            j.begin_obj();
            j.key("name"); j.str(g.name);
            j.key("power_limit_w"); j.num(g.effective_power_limit_w());
            j.key("power_max_w"); j.num(g.power_max_w);
            j.key("sm_mhz"); j.integer(g.sm_mhz);
            j.key("mem_mhz"); j.integer(g.mem_mhz);
            j.end_obj();
        }
        j.end_arr();
        j.key("model"); j.str(model);
        j.key("engine_info");
        j.begin_obj();
        for (const auto& kv : info) { j.key(kv.first); j.str(kv.second); }
        j.end_obj();
        j.key("peer_tier"); j.str(peer_line);
        j.key("engine_args"); j.str(engine_args_text);
        j.key("lossy");   // the flags that change the model's output; empty for a run of the model as it is
        j.begin_arr();
        for (const auto& f : split(lossy, ',')) j.str(f);
        j.end_arr();
        j.key("summary");
        j.begin_arr();
        for (const Row& r : rows) {
            j.begin_obj();
            j.key("test"); j.str(r.test);
            j.key("tok_s_mean"); j.num(mean(r.ts));
            j.key("tok_s_stddev"); j.num(sd(r.ts));
            if (r.decode) {
                j.key("accept_pct_mean"); j.num(mean(r.acc));
                j.key("draft_len_mean"); j.num(mean(r.dlen));
            }
            j.end_obj();
        }
        j.end_arr();
        j.key("results");
        j.begin_arr();
        for (const Result& r : results) {
            j.begin_obj();
            j.key("repetition"); j.integer(r.run);
            j.key("test"); j.str(r.name == "prefill" ? fmt("pp%lld", r.depth) : "tg " + r.name);
            if (r.name == "prefill") {
                j.key("depth_tokens"); j.integer(r.depth);
                j.key("prompt_tokens"); j.integer(r.d.prompt);
                j.key("reused_tokens"); j.integer(r.d.reused);
                j.key("prompt_ms"); j.num(r.d.prompt_ms);
                j.key("wall_s"); j.num(r.d.wall_s);
                j.key("first_token_s"); j.num(r.d.first_token_s);
                j.key("wall_tok_s"); j.num(prefill_wall_ts(r.d));
                j.key("engine_tok_s"); j.num(prefill_engine_ts(r.d));
            } else {
                j.key("tok_s"); j.num(tok_s(r.d));
                j.key("tokens"); j.integer(r.d.generated);
                j.key("decode_ms"); j.num(r.d.decode_ms);
                j.key("drafted"); j.integer(r.d.offered);
                j.key("accepted"); j.integer(r.d.accepted);
                j.key("acceptance_pct"); j.num(r.d.offered > 0 ? 100.0 * (double) r.d.accepted / (double) r.d.offered : 0.0);
                j.key("tokens_per_pass"); j.num(r.d.generated > r.d.accepted ? (double) r.d.generated / (double) (r.d.generated - r.d.accepted) : 0.0);
                j.key("mean_draft_len"); j.num(r.d.offered > 0 ? (double) r.d.offered / window_count(r) : 0.0);
                j.key("finish"); j.str(r.d.finish);
                j.key("hit_pct"); j.num(r.d.lookups > 0 ? 100.0 * (double) r.d.hits / (double) r.d.lookups : 0.0);
                j.key("hits"); j.integer(r.d.hits);
                j.key("lookups"); j.integer(r.d.lookups);
                if (r.win.present) {
                    j.key("windows"); j.integer(r.win.windows);
                    j.key("mean_t"); j.num(r.win.mean_t);
                    j.key("tokens_per_window"); j.num(r.win.tokens_per_window);
                    j.key("ms_per_window"); j.num(r.d.decode_ms / (double) r.win.windows);
                    j.key("passes_per_s"); j.num(1000.0 * (double) r.win.windows / r.d.decode_ms);
                    j.key("mix_verify_ms"); j.num(r.win.mix);
                    j.key("verify_ms_by_t");
                    j.begin_obj();
                    for (size_t t = 1; t < r.win.verify_ms.size(); ++t)
                        if (r.win.verify_ms[t] > 0) { j.key(std::to_string(t)); j.num(r.win.verify_ms[t]); }
                    j.end_obj();
                    j.key("window_share_by_t");
                    j.begin_obj();
                    for (size_t t = 1; t < r.win.share.size(); ++t)
                        if (r.win.share[t] > 0) { j.key(std::to_string(t)); j.num(r.win.share[t]); }
                    j.end_obj();
                }
            }
            j.key("sm_mhz_after"); j.integer(r.sm_mhz);
            j.key("mem_mhz_after"); j.integer(r.mem_mhz);
            j.end_obj();
        }
        j.end_arr();
        if (do_quality) {
            j.key("quality");
            j.begin_obj();
            j.key("ran"); j.boolean(quality.ran);
            j.key("error"); j.str(quality.err);
            j.key("ref"); j.str(quality.ref_path);
            j.key("ref_model"); j.str(quality.ref_model);
            j.key("role"); j.str(xolotl::program::quality::role_filter_name(quality.role));
            j.key("smoke"); j.boolean(quality.smoke);
            j.key("top_k"); j.integer(quality.top_k);
            j.key("max_context"); j.integer(quality.max_context);
            j.key("boot"); j.integer(quality.boot);
            j.key("rows"); j.integer(quality.n_rows);
            j.key("conversations"); j.integer(quality.n_convs);
            j.key("conversations_skipped"); j.integer(quality.n_convs_skipped);
            j.key("missing_ref_ids"); j.integer(quality.missing_ref_ids);
            j.key("rows_target_outside_topk"); j.integer(quality.rows_target_outside_topk);
            j.key("kld_mean"); j.num(quality.kld_mean);
            j.key("kld_se"); j.num(quality.kld_se);
            j.key("kld_naive_se"); j.num(quality.kld_naive_se);
            j.key("kld_median"); j.num(quality.kld_median);
            j.key("kld_p90"); j.num(quality.kld_p90);
            j.key("kld_p95"); j.num(quality.kld_p95);
            j.key("kld_p99"); j.num(quality.kld_p99);
            j.key("kld_p99_9"); j.num(quality.kld_p99_9);
            j.key("kld_max"); j.num(quality.kld_max);
            j.key("top1_pct"); j.num(quality.top1 * 100.0);
            j.key("top1_pct_se"); j.num(quality.top1_se * 100.0);
            j.key("dp_mean_pct"); j.num(quality.dp_mean * 100.0);
            j.key("dp_mean_pct_se"); j.num(quality.dp_mean_se * 100.0);
            j.key("dp_rms_pct"); j.num(quality.dp_rms * 100.0);
            j.key("dp_rms_pct_se"); j.num(quality.dp_rms_se * 100.0);
            j.key("ppl_q"); j.num(quality.ppl_q);
            j.key("ppl_q_se"); j.num(quality.ppl_q_se);
            j.key("ppl_base"); j.num(quality.ppl_base);
            j.key("ppl_base_se"); j.num(quality.ppl_base_se);
            j.key("ln_ppl_ratio"); j.num(quality.ln_ppl_ratio);
            j.key("ln_ppl_ratio_se"); j.num(quality.ln_ppl_ratio_se);
            j.key("ppl_ratio"); j.num(quality.ppl_ratio);
            j.key("ppl_ratio_se"); j.num(quality.ppl_ratio_se);
            j.key("load_s"); j.num(quality.load_s);
            j.key("run_s"); j.num(quality.run_s);
            j.key("engine_args"); j.str(quality.engine_args);
            j.end_obj();
        }
        if (do_kld) {
            j.key("kld");
            j.begin_obj();
            j.key("ran"); j.boolean(kld.ran);
            j.key("error"); j.str(kld.err);
            j.key("chunks"); j.integer(kld.chunks);
            j.key("rows"); j.integer(kld.rows);
            j.key("t"); j.integer(kld.t);
            j.key("ppl"); j.num(kld.ppl);
            j.key("ppl_err"); j.num(kld.ppl_err);
            j.key("base_ppl"); j.num(kld.base_ppl);
            j.key("kld_mean"); j.num(kld.kld_mean);
            j.key("kld_median"); j.num(kld.kld_median);
            j.key("kld_p99"); j.num(kld.kld_p99);
            j.key("kld_max"); j.num(kld.kld_max);
            j.key("top1_pct"); j.num(kld.top1_pct);
            j.key("prompt_ms_per_chunk"); j.num(kld.prompt_ms_chunk);
            j.key("decode_ms_per_chunk"); j.num(kld.decode_ms_chunk);
            j.key("engine_args"); j.str(kld.args);
            j.end_obj();
        }
        j.end_obj();
        rep = j.text() + "\n";
    }
    std::fputs(rep.c_str(), stdout);
    if (!community_row.empty()) {
        const std::string dir = o.community_dir.empty() ? std::string(XOLOTL_BENCH_SOURCE_DIR) + "/docs/community" : o.community_dir;
        std::string why;
        xolotl::program::CommunityEdit edit;
        bool added = false;
        std::error_code dir_ec;
        // a release build names the checkout of the machine that built it: never create that path here
        if (o.community_dir.empty() && !fs::is_directory(dir, dir_ec))
            why = "the checkout this build came from is not on this machine; give --community-dir DIR";
        else
            added = xolotl::program::community_write_run(dir, crow, why, &edit);
        std::printf("\nCOMMUNITY ROW:\n%s\n", (added ? edit.row_text : community_row).c_str());
        std::fflush(stdout);
        if (added && edit.replaced) {
            xolotl::log::info("xolotl-bench", "%s already held a run of this setup (submitter, model, quant, GPUs, CPU, RAM, system): it was overwritten",
                              edit.path.c_str());
            if (!edit.notes.empty())
                xolotl::log::info("xolotl-bench", "its notes were kept: \"%s\". Check they still apply to this run", edit.notes.c_str());
            xolotl::log::info("xolotl-bench", "review the file, commit it and open a pull request (docs/community.md)");
        } else if (added) {
            xolotl::log::info("xolotl-bench", "the run was written to %s; review it, commit it and open a pull request (docs/community.md)",
                              edit.path.c_str());
        } else {
            xolotl::log::warn("xolotl-bench", "the run was not written under %s (%s); save the row above as docs/community/runs/MODEL/ID.json "
                              "(MODEL: the model name in lower case, ID: see docs/community.md), run python3 tools/check_benchmarks.py --fix on "
                              "docs/community and open a pull request (docs/community.md)", dir.c_str(), why.c_str());
        }
    }
    return (do_kld && !kld.ran) || (do_quality && !quality.ran) ? 1 : 0;
}

}  // namespace bench_detail
