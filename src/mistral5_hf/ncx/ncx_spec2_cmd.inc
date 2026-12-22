// ncx_spec2_cmd.inc - nc-fastmtp lane: greedy generation with the Spec2 policy and the `spec2` benchmark command.
//   ncx spec2 --model PACK [--dmtp5 DMTP5] --prompts P.json --first-prompt A --max-prompts N --gen G
//             [--predict none|self|noisy|<file of comma separated ids>] [--no-mtp] [--no-look] [--no-pred]
// Per prompt: plain greedy, then the speculative run; prints whether the two outputs are identical and where the tokens came from.

static void spec2_prefill(Engine& e, const std::vector<int>& prompt, bool with_mtp) {
    Engine::Mtp& m = e.mtp;
    e.reset();
    m.mpos = 0;
    const int Pn = (int)prompt.size();
    bool have_prev = false;
    for (int o = 0; o < Pn; o += e.Tmax) {
        const int T = std::min(e.Tmax, Pn - o);
        e.forward(prompt.data() + o, T);
        if (with_mtp) {
            if (have_prev) { int t0 = prompt[(size_t)o]; mtp_kv_only(e, &t0, m.h_prev, 1); }
            if (T > 1) mtp_kv_only(e, prompt.data() + o + 1, e.d_final_h, T - 1);
            CK(cudaMemcpyAsync(m.h_prev, e.d_final_h + (size_t)(T - 1) * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
            have_prev = true;
        }
        if (o + T == Pn) e.logits(T - 1, 1);
    }
}

static double g_last_prefill_s = 0;  // seconds of the last prefill (spec2_generate / plain_generate)
static int spec2_generate(Engine& e, Spec2& S, const std::vector<int>& prompt, int max_new, std::vector<int>& out) {
    const int EOS = 2;
    out.clear();
    { const double tp0 = now_s(); spec2_prefill(e, prompt, e.mtp.loaded); CK(cudaStreamSynchronize(e.st)); g_last_prefill_s = now_s() - tp0; }
    int y = e.argmax_row0();
    out.push_back(y);
    S.begin(prompt, y);
    std::vector<int> emitted;
    while ((int)out.size() < max_new && y != EOS) {
        bool stop = false;
        const int n = spec2_cycle(S, y, max_new - (int)out.size(), emitted, stop);
        for (int t : emitted) out.push_back(t);
        if (n <= 0 || stop) break;
        y = emitted.back();
    }
    return (int)out.size();
}

static int plain_generate(Engine& e, const std::vector<int>& prompt, int max_new, std::vector<int>& out) {
    const int EOS = 2;
    out.clear();
    { const double tp0 = now_s(); spec2_prefill(e, prompt, false); CK(cudaStreamSynchronize(e.st)); g_last_prefill_s = now_s() - tp0; }
    int y = e.argmax_row0();
    out.push_back(y);
    while ((int)out.size() < max_new && y != EOS) {
        e.forward(&y, 1);
        e.logits(0, 1);
        y = e.argmax_row0();
        out.push_back(y);
    }
    return (int)out.size();
}

static int cmd_spec2(Engine& e, const std::string& prompts, int first, int max_prompts, int gen, const std::string& predict, bool no_mtp, bool no_look, bool no_pred) {
    std::ifstream f(prompts, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string txt = ss.str();
    ncx::Json j;
    std::string err;
    if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
    std::vector<int> file_pred;
    if (!predict.empty() && predict != "none" && predict != "self" && predict != "noisy") {
        std::ifstream pf(predict);
        std::stringstream ps;
        ps << pf.rdbuf();
        std::string s = ps.str();
        const char* p = s.c_str();
        char* endp = nullptr;
        while (*p) {
            long v = std::strtol(p, &endp, 10);
            if (endp == p) { ++p; continue; }
            file_pred.push_back((int)v);
            p = endp;
        }
    }
    e.cpu_experts_on = false;  // identical expert arithmetic in windows and plain steps
    gdp_hist_setup(e);
    Spec2 S(e);
    S.cfg.use_mtp = !no_mtp && e.mtp.loaded;
    S.cfg.use_look = !no_look;
    S.cfg.use_pred = !no_pred;
    double tp = 0, ts = 0;
    uint64_t ntp = 0, nts = 0, same = 0, cmp = 0, full_same = 0;
    double sum_td = 0, sum_tv = 0; uint64_t sum_cyc = 0, sum_em = 0, sum_pl = 0;
    int done = 0;
    for (size_t pi = (size_t)first; pi < j.arr.size() && done < max_prompts; ++pi, ++done) {
        std::vector<int> ids;
        for (auto& v : j.arr[pi].get("ids")->arr) ids.push_back((int)v.i64());
        const std::string id = j.arr[pi].get("id") ? j.arr[pi].get("id")->str : std::to_string(pi);
        std::vector<int> o1, o2;
        CK(cudaDeviceSynchronize());
        double t0 = now_s();
        plain_generate(e, ids, gen, o1);
        double t1 = now_s();
        const double pf_plain = g_last_prefill_s;
        if (predict == "self") S.set_prediction(o1);
        else if (predict == "noisy") {  // the plain output with ~5% of the tokens replaced and a few dropped: an edited file
            std::vector<int> pn;
            uint64_t r = 88172645463325252ull;
            for (size_t i = 0; i < o1.size(); ++i) {
                r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                const int k = (int)(r % 100);
                if (k < 4) pn.push_back((int)(r >> 20) % 50000 + 1000);
                else if (k < 6) continue;
                else pn.push_back(o1[i]);
            }
            S.set_prediction(pn);
        } else if (!file_pred.empty()) S.set_prediction(file_pred);
        else S.set_prediction({});
        spec2_generate(e, S, ids, gen, o2);
        double t2 = now_s();
        const double pf_spec = g_last_prefill_s;
        const double dp = (t1 - t0) - pf_plain, ds = (t2 - t1) - pf_spec;  // decode only: the prefill (same for both) is left out
        size_t k = 0;
        while (k < o1.size() && k < o2.size() && o1[k] == o2[k]) ++k;
        tp += dp; ts += ds; ntp += o1.size(); nts += o2.size(); same += k; cmp += std::max(o1.size(), o2.size());
        if (o1 == o2) ++full_same;
        const auto& st = S.st;
        sum_td += st.t_draft; sum_tv += st.t_verify; sum_cyc += st.cycles; sum_em += st.emitted; sum_pl += st.plain;
        std::printf("SPEC2 %-18s plain %3zu tok %.3fs (%.1f t/s) | spec %3zu tok %.3fs (%.1f t/s) x%.2f | identical %s (prefix %zu/%zu) | cycles %llu tau %.2f plain-cycles %llu | "
                    "pred used %llu %llu/%llu | look used %llu %llu/%llu (tries %llu found %llu long-enough %llu meanL %.1f) | mtp used %llu %llu/%llu\n",
                    id.c_str(), o1.size(), dp, o1.size() / (dp), o2.size(), ds, o2.size() / (ds), (o2.size() / (ds)) / (o1.size() / (dp)),
                    o1 == o2 ? "YES" : "NO", k, std::max(o1.size(), o2.size()), (unsigned long long)st.cycles, st.cycles ? (double)st.emitted / (double)st.cycles : 0.0,
                    (unsigned long long)st.plain, (unsigned long long)st.used[0], (unsigned long long)st.accepted[0], (unsigned long long)st.drafted[0],
                    (unsigned long long)st.used[1], (unsigned long long)st.accepted[1], (unsigned long long)st.drafted[1], (unsigned long long)st.look_try, (unsigned long long)st.look_found, (unsigned long long)st.look_minlen, st.look_minlen ? (double)st.look_Lsum / (double)st.look_minlen : 0.0,
                    (unsigned long long)st.used[2], (unsigned long long)st.accepted[2], (unsigned long long)st.drafted[2]);
        std::fflush(stdout);
    }
    std::printf("SPEC2 TOTAL plain %.1f tok/s, spec %.1f tok/s (x%.2f); outputs identical for %llu of %d prompts; window cost ms: ", ntp / tp, nts / ts, (nts / ts) / (ntp / tp),
                (unsigned long long)full_same, done);
    for (int t = 1; t <= 8; ++t) if (S.cn[t]) std::printf("T%d=%.2f(%d) ", t, S.cw[t], S.cn[t]);
    std::printf("\n");
    std::printf("SPEC2 CYCLES %llu (plain %llu), tau %.2f, draft %.2f ms/cycle, verify %.2f ms/cycle\n", (unsigned long long)sum_cyc, (unsigned long long)sum_pl,
                sum_cyc ? (double)sum_em / (double)sum_cyc : 0.0, sum_cyc ? 1e3 * sum_td / (double)sum_cyc : 0.0, sum_cyc ? 1e3 * sum_tv / (double)sum_cyc : 0.0);
    return full_same == (uint64_t)done ? 0 : 3;
}
