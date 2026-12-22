// src/program/bench_sessions.cpp - the performance, quality-suite and wikitext KLD sessions of xolotl-bench.

#include "bench_nvml.hpp"
#include "bench_options.hpp"
#include "bench_phases.hpp"

namespace {

double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

std::string sampling_keys(double temperature, unsigned long long seed) {
    std::string k;
    if (temperature > 0.0) k += fmt(" temperature=%.17g", temperature);
    k += " top_p=0.95 top_k=20";
    if (seed) k += " seed=" + std::to_string(seed);
    return k;
}

using LogBlock = std::vector<std::array<double, 6>>;   // T, accepted, from-suffix, pre ms, verify ms, post ms

std::vector<LogBlock> read_draft_log(const std::string& path) {
    std::vector<LogBlock> blocks;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("R ", 0) == 0) {
            blocks.emplace_back();
        } else if (line.rfind("W ", 0) == 0 && !blocks.empty()) {
            int t = 0, a = 0, s = 0;
            double x = 0, y = 0, z = 0;
            if (std::sscanf(line.c_str(), "W %d %d %d %lf %lf %lf", &t, &a, &s, &x, &y, &z) == 6)
                blocks.back().push_back({(double) t, (double) a, (double) s, x, y, z});
        }
    }
    return blocks;
}

WinStats window_stats(const LogBlock& b) {
    WinStats s;
    if (b.empty()) return s;
    s.present = true;
    s.windows = (long long) b.size();
    std::array<std::vector<double>, 17> by;
    double sum_t = 0, toks = 0;
    for (const auto& w : b) {
        sum_t += w[0];
        toks += w[1] + 1;
        const int t = std::clamp((int) w[0], 0, 16);
        if (w[2] == 0) by[(size_t) t].push_back(w[4]);
    }
    s.mean_t = sum_t / (double) b.size();
    s.tokens_per_window = toks / (double) b.size();
    size_t n_all = 0;
    for (const auto& v : by) n_all += v.size();
    for (size_t t = 0; t < by.size(); ++t) {
        if (by[t].empty()) continue;
        std::sort(by[t].begin(), by[t].end());
        s.verify_ms[t] = by[t][by[t].size() / 2];
        s.share[t] = (double) by[t].size() / (double) std::max<size_t>(n_all, 1);
        s.mix += s.share[t] * s.verify_ms[t];
    }
    return s;
}

void summarize_rows(const std::string& path, KldGate& q) {
    std::ifstream f(path);
    std::string line;
    std::vector<double> nll, nllb, kld, dlp;
    long long same = 0;
    std::vector<long long> chunk_ids;
    bool kld_finite = true;
    bool kld_nan = false;
    while (std::getline(f, line)) {
        std::vector<std::string> c = split(line, '\t');
        if (c.size() < 10) continue;
        chunk_ids.push_back(std::atoll(c[0].c_str()));
        nll.push_back(std::atof(c[3].c_str()));
        nllb.push_back(std::atof(c[4].c_str()));
        const double kv = std::atof(c[5].c_str());
        if (!std::isfinite(kv)) {
            kld_finite = false;
            if (std::isnan(kv)) kld_nan = true;
        }
        kld.push_back(kv);
        same += std::atoll(c[6].c_str());
        dlp.push_back(std::atof(c[9].c_str()));
    }
    const size_t n = nll.size();
    if (n == 0) { q.err = "no rows in " + path; return; }
    std::sort(chunk_ids.begin(), chunk_ids.end());
    q.chunks = (long long) (std::unique(chunk_ids.begin(), chunk_ids.end()) - chunk_ids.begin());
    q.rows = (long long) n;
    double mn = 0, mb = 0, sq = 0, mk = 0, md = 0;
    for (size_t i = 0; i < n; ++i) { mn += nll[i]; mb += nllb[i]; sq += nll[i] * nll[i]; mk += kld[i]; md += dlp[i]; }
    mn /= (double) n; mb /= (double) n; mk /= (double) n; md /= (double) n;
    const double var = sq / (double) n - mn * mn;
    const double se = std::isnan(var) ? var : std::sqrt(std::max(0.0, var) / (double) std::max<size_t>(1, n - 1));
    q.ppl = std::exp(mn);
    q.ppl_err = q.ppl * se;
    q.base_ppl = std::exp(mb);
    q.ln_ratio = mn - mb;
    q.kld_mean = mk;
    if (kld_finite || !kld_nan) {
        std::sort(kld.begin(), kld.end());
        auto pct = [&](double p) { return kld[std::min(n - 1, (size_t) std::llround(p * (double) (n - 1)))]; };
        q.kld_median = pct(0.5);
        q.kld_p99 = pct(0.99);
        q.kld_max = kld.back();
    } else {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        q.kld_median = nan;
        q.kld_p99 = nan;
        q.kld_max = nan;
    }
    q.top1_pct = 100.0 * (double) same / (double) n;
    q.dlogp = md;
    q.ran = true;
}

bool read_kld_base(const std::string& path, uint32_t& n_ctx, int32_t& n_vocab, int32_t& n_chunk,
                   std::vector<std::vector<int64_t>>& chunks, long long want, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    char magic[8];
    if (!f.read(magic, 8) || std::memcmp(magic, "_logits_", 8) != 0) { err = path + ": not a KL-divergence base"; return false; }
    if (!f.read((char*) &n_ctx, 4) || !f.read((char*) &n_vocab, 4) || !f.read((char*) &n_chunk, 4) || n_ctx < 4 || n_chunk < 1) {
        err = path + ": truncated header";
        return false;
    }
    const long long take = std::min<long long>(want, n_chunk);
    for (long long k = 0; k < take; ++k) {
        std::vector<int32_t> t(n_ctx);
        if (!f.read((char*) t.data(), (std::streamsize) (4ull * n_ctx))) { err = path + ": truncated tokens"; return false; }
        chunks.emplace_back(t.begin(), t.end());
    }
    return true;
}

}  // namespace

namespace bench_detail {

std::optional<int> bench_performance(const Options& o, const std::string& work, const std::string& engine_bin,
                                     std::vector<std::string>& perf_args, const std::vector<std::vector<int64_t>>& decode_ids,
                                     const std::vector<std::vector<int64_t>>& prefill_parts, Cleanup& cleanup, std::string& err,
                                     std::string& lossy, std::map<std::string, std::string>& info, std::string& peer_line,
                                     std::vector<Result>& results, std::string& engine_args_text, const Nvml& nvml,
                                     const std::vector<Nvml::Snap>& gpus_start, bool do_perf) {
    const std::string draft_log = (fs::path(work) / "draft.log").string();
    const bool windows_on = !o.no_windows;
    if (do_perf) {
        if (windows_on) {
            std::remove(draft_log.c_str());
            set_arg(perf_args, "--draft-log", draft_log);
        }
        for (const auto& a : perf_args) engine_args_text += (engine_args_text.empty() ? "" : " ") + a;
        // Normally one engine process runs everything. The community preset runs the decode fixtures in one
        // fresh process and each prefill depth in its own, so every measurement is the first of its kind.
        struct Session {
            std::vector<std::string> decode;
            std::vector<long long> depths;
        };
        std::vector<Session> sessions;
        if (o.community) {
            sessions.push_back({o.decode, {}});
            for (long long d : o.depths) sessions.push_back({{}, {d}});
        } else {
            sessions.push_back({o.decode, o.depths});
        }
        // --seed also seeds the prompts' random part, so two runs of a depth send the same tokens (the nonce below is the
        // only random part of a prefill prompt); without it the prompts differ between invocations as before
        std::mt19937_64 rng(o.seed > 0 ? (uint64_t) o.seed * 0x9E3779B97F4A7C15ull
                                       : (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() ^
                                             ((uint64_t) xolotl::platform::process_id() << 32));
        int n_requests = 0, n_decode_requests = 0;
        bool failed = false;
        for (size_t si = 0; si < sessions.size() && !failed; ++si) {
        const Session& sess = sessions[si];
        const std::string log_path = (fs::path(work) / (si == 0 ? "engine.log" : fmt("engine-%zu.log", si))).string();
        Engine eng;
        xolotl::log::info("xolotl-bench", "starting %s (log: %s)", engine_bin.c_str(), log_path.c_str());
        if (!eng.start(engine_bin, perf_args, log_path, err)) {
            cleanup.on = false;   // the line above names this log: keep the directory it sits in
            xolotl::log::error("xolotl-bench", "%s (engine log: %s)", err.c_str(), log_path.c_str());
            return 1;
        }
        {   // fixtures of another tokenizer would fail at the first request with ids past the vocabulary
            int64_t max_id = -1;
            for (const auto& v : decode_ids)
                for (int64_t t : v) max_id = std::max(max_id, t);
            for (const auto& v : prefill_parts)
                for (int64_t t : v) max_id = std::max(max_id, t);
            const int64_t n_vocab = eng.info.count("logit_bias") ? std::atoll(eng.info["logit_bias"].c_str()) : 0;
            if (const std::string why = xolotl::program::fixture_vocab_refusal(max_id, n_vocab, o.fixtures); !why.empty()) {
                eng.stop();
                xolotl::log::error("xolotl-bench", "%s", why.c_str());
                return 2;
            }
        }
        if (eng.info.count("lossy")) {
            lossy = eng.info["lossy"];
            if (o.community) {
                eng.stop();
                xolotl::log::error("xolotl-bench", "the engine runs with flags that change the model's output (%s). No row was written.",
                                   lossy.c_str());
                return 1;
            }
        }
        if (o.community) {
            // every expert must sit in VRAM, the peer GPU or RAM: reads from the file would make the row incomparable
            const char* k = "spill_bytes";
            const double spill = eng.info.count(k) ? std::atof(eng.info[k].c_str()) / 1073741824.0 : -1.0;
            if (spill != 0.0) {
                eng.stop();
                if (spill < 0)
                    xolotl::log::warn("xolotl-bench", "the engine did not report where the experts live; cannot check for SSD spill");
                else
                    xolotl::log::error("xolotl-bench", "this run would read %.1f GiB of experts from the SSD. Community runs need every "
                                 "expert in VRAM, the peer GPU or RAM: free roughly %.0f GiB more RAM (close other programs) "
                                 "and run again. No row was written.", spill, std::ceil(spill));
                return 1;
            }
        }
        if (o.community && eng.info.count("host_weight_bytes")) {
            // a dense model keeps every weight on the card and the whole KV in VRAM; weights the engine holds in host
            // RAM would make the row incomparable. The token embedding (host_embedding_bytes) is a row lookup per
            // token and the --vision dynamic encoder (host_vision_bytes) loads per request: both are reported, not refused.
            const double host = std::atof(eng.info["host_weight_bytes"].c_str()) / 1073741824.0;
            if (host > 0.0) {
                eng.stop();
                xolotl::log::error("xolotl-bench", "this run keeps %.2f GiB of weights in host RAM. Community runs need every weight "
                                   "on the card. No row was written.", host);
                return 1;
            }
            if (eng.info.count("host_embedding_bytes") && std::atof(eng.info["host_embedding_bytes"].c_str()) > 0.0)
                xolotl::log::info("xolotl-bench", "note: the token embedding (%.2f GiB) stays in page-locked host RAM by design; not counted as spill",
                                  std::atof(eng.info["host_embedding_bytes"].c_str()) / 1073741824.0);
            if (eng.info.count("host_vision_bytes") && std::atof(eng.info["host_vision_bytes"].c_str()) > 0.0)
                xolotl::log::info("xolotl-bench", "note: the vision encoder (%.2f GiB) waits in host RAM and loads per request; not counted as spill",
                                  std::atof(eng.info["host_vision_bytes"].c_str()) / 1073741824.0);
        }
        if (si == 0) {
            info = eng.info;
            std::ifstream lg(log_path);
            std::string l;
            while (std::getline(lg, l))
                if (l.find("peer GPU") != std::string::npos && l.find("experts") != std::string::npos) peer_line = l;
        }
        const std::vector<std::string> eng_buses = xolotl::program::split_gpu_ids(eng.info.count("gpus") ? eng.info["gpus"] : "");
        const std::string eng_primary_bus = eng_buses.empty() ? std::string() : eng_buses[0];
        auto snap_clocks = [&](Result& r) {
            bool primary_sampled = false;
            for (const std::string& id : eng_buses) {
                Nvml::Snap g;
                if (!nvml.snap_bus(id, g)) continue;
                r.gpu_clocks.push_back({xolotl::program::normalize_bus_id(id), g.sm_mhz, g.mem_mhz});
                if (id == eng_primary_bus) {
                    r.sm_mhz = g.sm_mhz;
                    r.mem_mhz = g.mem_mhz;
                    primary_sampled = true;
                }
            }
            if (!primary_sampled) {
                const Nvml::Snap d = nvml.snap(0);
                r.sm_mhz = d.sm_mhz;
                r.mem_mhz = d.mem_mhz;
            }
        };
        for (int run = 1; run <= o.reps && !failed; ++run) {
            for (size_t i = 0; i < kDecodeCount && !failed; ++i) {
                if (std::find(sess.decode.begin(), sess.decode.end(), kDecode[i].name) == sess.decode.end()) continue;
                Result r;
                r.name = kDecode[i].name;
                r.run = run;
                std::string keys = sampling_keys(kDecode[i].temperature, o.seed);
                if (kDecode[i].grammar != nullptr) {
                    keys += " grammar=";
                    keys += kDecode[i].grammar;
                }
                if (!eng.request(keys, kDecode[i].max_new, decode_ids[i], r.d)) {
                    xolotl::log::error("xolotl-bench", "%s (run %d): %s", r.name.c_str(), run, r.d.err.c_str());
                    failed = true;
                    break;
                }
                snap_clocks(r);
                ++n_requests;
                ++n_decode_requests;
                xolotl::log::raw("  run %d %-7s %.1f tok/s, %lld tokens\n", run, r.name.c_str(), tok_s(r.d), r.d.generated);
                results.push_back(std::move(r));
            }
            for (size_t pi = 0; pi < sess.depths.size() && !failed; ++pi) {
                const long long depth = sess.depths[pi];
                const auto& pre = prefill_parts[0];
                const auto& body = prefill_parts[1];
                const auto& post = prefill_parts[2];
                const size_t n_body = std::max<size_t>(1, (size_t) std::llround((double) body.size() * (double) depth / (double) kPrefillBase));
                std::vector<int64_t> ids(pre);
                // a nonce below the vocabulary (the engine reports its size as logit_bias), so no prompt prefix repeats
                const int64_t n_vocab = eng.info.count("logit_bias") ? std::atoll(eng.info["logit_bias"].c_str()) : 0;
                std::uniform_int_distribution<int64_t> nonce(1000, n_vocab > 1000 ? std::min<int64_t>(150000, n_vocab - 1) : 150000);
                for (int k = 0; k < 4; ++k) ids.push_back(nonce(rng));
                ids.reserve(ids.size() + n_body + post.size());
                for (size_t k = 0; k < n_body; ++k) ids.push_back(body[k % body.size()]);
                ids.insert(ids.end(), post.begin(), post.end());
                Result r;
                r.name = "prefill";
                r.run = run;
                r.depth = depth;
                if (!eng.request(" top_p=0.95 top_k=20", depth == kPrefillBase ? kPrefillBaseDecode : 1, ids, r.d)) {
                    xolotl::log::error("xolotl-bench", "pp%lld (run %d): %s", depth, run, r.d.err.c_str());
                    failed = true;
                    break;
                }
                snap_clocks(r);
                ++n_requests;
                xolotl::log::raw("  run %d pp%lld %lld tokens, %.0f t/s engine, %.0f t/s wall\n", run, depth, r.d.prompt,
                             prefill_engine_ts(r.d), prefill_wall_ts(r.d));
                results.push_back(std::move(r));
            }
        }
        std::vector<Nvml::Snap> gpus_end;
        for (size_t i = 0; i < nvml.count(); ++i) gpus_end.push_back(nvml.snap(i));
        eng.stop();
        for (size_t i = 0; i < gpus_end.size() && i < gpus_start.size(); ++i)
            if (gpus_end[i].power_limit_w != gpus_start[i].power_limit_w)
                xolotl::log::warn("xolotl-bench", "the power limit of GPU %zu changed during the run (%.0f W -> %.0f W)", i,
                             gpus_start[i].power_limit_w, gpus_end[i].power_limit_w);
        }
        if (failed) return 1;

        // the draft log: one block per request, in order
        if (windows_on) {
            const std::vector<LogBlock> blocks = read_draft_log(draft_log);
            std::vector<size_t> order;   // indexes into results that own a block
            if ((int) blocks.size() == n_requests) {
                for (size_t i = 0; i < results.size(); ++i) order.push_back(i);
            } else if ((int) blocks.size() == n_decode_requests) {
                for (size_t i = 0; i < results.size(); ++i)
                    if (results[i].name != "prefill") order.push_back(i);
            } else {
                xolotl::log::warn("xolotl-bench", "the draft log has %zu request blocks for %d requests: window statistics skipped",
                             blocks.size(), n_requests);
            }
            for (size_t k = 0; k < order.size(); ++k) results[order[k]].win = window_stats(blocks[k]);
        }
    }
    return std::nullopt;
}

    // ---- quality suite session (--quality FILE)
void bench_quality(const Options& o, const std::string& work, const std::string& engine_bin,
                   const std::vector<std::string>& base_args, bool user_max_context, std::string& lossy,
                   std::map<std::string, std::string>& info, xolotl::program::quality::Summary& quality, bool do_quality) {
    if (do_quality) {
        quality.ref_path = o.quality_ref;
        quality.role = o.quality_role;
        quality.smoke = o.smoke;
        quality.top_k = o.quality_top;
        quality.boot = o.quality_boot;
        int eff_max_context = o.quality_max_context;
        if (!o.quality_max_context_set && user_max_context) {
            const int parsed = std::atoi(arg_value(base_args, "--max-context").c_str());
            if (parsed >= 2) eff_max_context = parsed;
        }
        quality.max_context = eff_max_context;

        xolotl::program::quality::Reference ref;
        if (!xolotl::program::quality::load_reference(o.quality_ref, ref, quality.err)) {
            xolotl::log::error("xolotl-bench", "%s", quality.err.c_str());
        } else {
            quality.ref_model = ref.model_name;
            const std::vector<int64_t> convs =
                xolotl::program::quality::select_conversations(ref, o.smoke, eff_max_context, quality.n_convs_skipped);
            if (convs.empty()) {
                quality.err = "no conversations selected from reference (check --quality-max-context / --smoke)";
                xolotl::log::error("xolotl-bench", "%s", quality.err.c_str());
            } else {
                std::vector<std::string> qa = base_args;
                if (!user_max_context) set_arg(qa, "--max-context", std::to_string(o.quality_max_context));
                if (!has_arg(qa, "--prompt-cache")) set_arg(qa, "--prompt-cache", "0");
                const std::string rows_path = (fs::path(work) / "quality_rows.txt").string();
                xolotl::platform::remove_file(rows_path);
                set_arg(qa, "--ppl-out", rows_path);
                for (const auto& a : qa) quality.engine_args += (quality.engine_args.empty() ? "" : " ") + a;

                Engine eng;
                const auto t0 = Clock::now();
                xolotl::log::info("xolotl-bench", "starting the engine for the quality suite (%zu conversations)", convs.size());
                if (!eng.start(engine_bin, qa, (fs::path(work) / "engine-quality.log").string(), quality.err)) {
                    xolotl::log::error("xolotl-bench", "%s", quality.err.c_str());
                } else {
                    if (info.empty()) info = eng.info;
                    if (eng.info.count("lossy")) lossy = eng.info["lossy"];
                    quality.load_s = secs(t0, Clock::now());
                    const auto t1 = Clock::now();
                    xolotl::program::quality::Scorer scorer(ref, o.quality_role);
                    uint64_t prev_off = 0;
                    bool ok = true;
                    std::vector<xolotl::program::quality::ParsedRow> parsed;
                    for (size_t idx = 0; idx < convs.size(); ++idx) {
                        const int64_t c = convs[idx];
                        const int64_t first_pos = xolotl::program::quality::first_scored_pos(ref, c, o.quality_role);
                        if (first_pos < 0) continue;
                        const int64_t a = ref.conv_off[static_cast<size_t>(c)];
                        const int64_t b = ref.conv_off[static_cast<size_t>(c + 1)];
                        std::vector<int64_t> ids;
                        ids.reserve(static_cast<size_t>(b - a));
                        for (int64_t k = a; k < b; ++k) ids.push_back(static_cast<int64_t>(ref.tokens[static_cast<size_t>(k)]));
                        const std::string keys = fmt(" score=%lld score_top=%d ppl_t=16", (long long) first_pos, o.quality_top);
                        Done d;
                        if (!eng.request(keys, 1, ids, d)) {
                            quality.err = fmt("conv %lld: %s", (long long) c, d.err.c_str());
                            ok = false;
                            break;
                        }
                        uint64_t cur_size = 0;
                        if (!xolotl::platform::file_size(rows_path, cur_size) || cur_size < prev_off) {
                            quality.err = fmt("conv %lld: cannot read %s", (long long) c, rows_path.c_str());
                            ok = false;
                            break;
                        }
                        const uint64_t delta = cur_size - prev_off;
                        std::string chunk(static_cast<size_t>(delta), '\0');
                        if (delta > 0) {
                            const int fd = xolotl::platform::open_fd_utf8(rows_path);
                            const bool r_ok = fd >= 0 && xolotl::platform::pread_all(fd, chunk.data(), delta, prev_off);
                            if (fd >= 0) xolotl::platform::close_fd(fd);
                            if (!r_ok) {
                                quality.err = fmt("conv %lld: failed reading %s", (long long) c, rows_path.c_str());
                                ok = false;
                                break;
                            }
                        }
                        prev_off = cur_size;
                        if (!xolotl::program::quality::parse_xolotl_rows(chunk.data(), chunk.size(), parsed, quality.err)) {
                            quality.err = fmt("conv %lld: %s", (long long) c, quality.err.c_str());
                            ok = false;
                            break;
                        }
                        if (!scorer.add_conversation(c, parsed, quality.err)) {
                            ok = false;
                            break;
                        }
                        if ((idx + 1) % 10 == 0 || idx + 1 == convs.size())
                            xolotl::log::raw("  quality %zu/%zu convs (conv %lld, %zu rows) %.0f s\n",
                                             idx + 1, convs.size(), (long long) c, parsed.size(), secs(t1, Clock::now()));
                    }
                    quality.run_s = secs(t1, Clock::now());
                    eng.stop();
                    if (ok) {
                        quality.missing_ref_ids = scorer.missing_ref_ids();
                        if (quality.missing_ref_ids > 0) {
                            xolotl::log::warn("xolotl-bench", "%lld reference ids were not in the engine top-K rows (non-target ids bounded by row minimum)",
                                              (long long) quality.missing_ref_ids);
                        }
                        if (!xolotl::program::quality::summarize(scorer.scored_rows(), o.quality_role, o.quality_boot, 0, quality, quality.err)) {
                            xolotl::log::error("xolotl-bench", "%s", quality.err.c_str());
                        }
                    } else {
                        xolotl::log::error("xolotl-bench", "%s", quality.err.c_str());
                    }
                }
            }
        }
    }
}

    // ---- wikitext KLD gate session (--kld)
void bench_kld(const Options& o, const std::string& work, const std::string& engine_bin, const std::vector<std::string>& args,
               const std::vector<std::string>& kld_flags, std::string& lossy, std::map<std::string, std::string>& info,
               KldGate& kld, bool do_kld) {
    if (do_kld) {
        uint32_t n_ctx = 0;
        int32_t n_vocab = 0, n_chunk = 0;
        std::vector<std::vector<int64_t>> chunks;
        kld.t = o.kld_t;
        kld.n_chunks_asked = o.kld_chunks;
        if (!read_kld_base(o.kld_base, n_ctx, n_vocab, n_chunk, chunks, o.kld_chunks, kld.err)) {
            xolotl::log::error("xolotl-bench", "%s", kld.err.c_str());
        } else {
            std::vector<std::string> qa = args;
            for (size_t f = 0; f < kld_flags.size(); ++f) {
                const std::string& a = kld_flags[f];
                if (a.empty()) continue;
                if (f + 1 < kld_flags.size() && kld_flags[f + 1].rfind("--", 0) != 0) {
                    set_arg(qa, a, kld_flags[++f]);
                } else if (!has_arg(qa, a) && !(a == "--resident-experts" && has_arg(qa, "--mmap-experts"))) {
                    qa.push_back(a);
                }
            }
            const std::string rows = (fs::path(work) / "rows.tsv").string();
            xolotl::platform::remove_file(rows);
            set_arg(qa, "--ppl-base", o.kld_base);
            set_arg(qa, "--ppl-out", rows);
            for (const auto& a : qa) kld.args += (kld.args.empty() ? "" : " ") + a;
            Engine eng;
            const auto t0 = Clock::now();
            xolotl::log::info("xolotl-bench", "starting the engine for the wikitext KLD gate");
            if (!eng.start(engine_bin, qa, (fs::path(work) / "engine-kld.log").string(), kld.err)) {
                xolotl::log::error("xolotl-bench", "%s", kld.err.c_str());
            } else {
                if (info.empty()) info = eng.info;
                if (eng.info.count("lossy")) lossy = eng.info["lossy"];
                kld.load_s = secs(t0, Clock::now());
                const auto t1 = Clock::now();
                const int64_t first = (int64_t) (n_ctx / 2);
                double pp_ms = 0, dec_ms = 0;
                bool ok = true;
                for (size_t k = 0; k < chunks.size(); ++k) {
                    std::vector<int64_t> ids(chunks[k].begin(), chunks[k].begin() + first + 1);
                    Done d;
                    const std::string keys = fmt(" ppl=%zu ppl_t=%d", k, o.kld_t);
                    if (!eng.request(keys, (long long) n_ctx - 1 - first, ids, d)) {
                        kld.err = fmt("chunk %zu: %s", k, d.err.c_str());
                        ok = false;
                        break;
                    }
                    pp_ms += d.prompt_ms;
                    dec_ms += d.decode_ms;
                    if ((k + 1) % 10 == 0) xolotl::log::raw("  kld %zu/%zu chunks, %.0f s\n", k + 1, chunks.size(), secs(t1, Clock::now()));
                }
                kld.run_s = secs(t1, Clock::now());
                eng.stop();
                if (ok) {
                    summarize_rows(rows, kld);
                    kld.prompt_ms_chunk = pp_ms / (double) chunks.size();
                    kld.decode_ms_chunk = dec_ms / (double) chunks.size();
                }
            }
        }
    }
}

}  // namespace bench_detail
