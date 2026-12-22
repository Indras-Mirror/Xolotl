// ncx_spec2.inc - nc-fastmtp lane: lossless speculative decoding with several draft sources and a cost-based policy.
// Included by ncx_main.cu after ncx_dmtp.inc (inside the anonymous namespace).
//
// A verify window is [y_cur, d_1 .. d_k] run through the trunk as ONE forward of k+1 rows. Because every decode kernel is row-invariant
// (a row's bits do not depend on the other rows, see `ncx ident`), the target's greedy token after each row is exactly what a plain
// step would have produced, so accepting the longest matching prefix plus the first mismatching target token (the "bonus") gives the
// plain greedy output, whatever the drafts were. The drafts only decide how many tokens one window commits.
//
// Draft sources (the first that pays for its cost wins, see Spec2::choose):
//   PRED   the client's expected output (Mistral "predicted outputs"): a cursor into the predicted tokens that follows the generated
//          text and re-aligns itself by n-gram match after an edit, so unchanged regions after a change still match
//   LOOK   prompt/history lookup: the continuation of the most recent earlier occurrence of the last tokens (code, JSON, quotes, tool calls)
//   MTP    the DMTP-5 block (needs --dmtp5): chain of up to 5 drafts, costs ~1 ms, accepted ~25% of the time on free text
// The window size follows measured times: expected tokens / (window cost + draft cost) against a plain step.


// GDP state history + rollback descriptors for verify windows (the same buffers load_dmtp makes), for runs without the DMTP-5 pack
static int g_serve_spec = 0;  // `ncx serve`: speculative decode of greedy requests (--spec 0|1, default auto)
static void gdp_hist_setup(Engine& e) {
    Engine::Mtp& m = e.mtp;
    if (m.d_rb) return;
    std::vector<NcRollbackDesc> desc;
    for (auto& L2 : e.L) {
        if (L2.mixer != 1) continue;
        Gdp& g = L2.gdp;
        if (!g.ssm_hist) {
            g.q_hist = e.dalloc<bf16>((size_t)HIST_SLOTS * DQ * 3, &e.bytes_state);
            g.k_hist = e.dalloc<bf16>((size_t)HIST_SLOTS * DK * 3, &e.bytes_state);
            g.v_hist = e.dalloc<bf16>((size_t)HIST_SLOTS * DV * 3, &e.bytes_state);
            g.ssm_hist = e.dalloc<float>((size_t)HIST_SLOTS * GDP_HEADS * GDP_V * GDP_QK, &e.bytes_state);
        }
        desc.push_back({g.q_conv, g.q_hist, (unsigned long long)DQ * 3 * 2});
        desc.push_back({g.k_conv, g.k_hist, (unsigned long long)DK * 3 * 2});
        desc.push_back({g.v_conv, g.v_hist, (unsigned long long)DV * 3 * 2});
        desc.push_back({g.ssm, g.ssm_hist, (unsigned long long)GDP_HEADS * GDP_V * GDP_QK * 4});
    }
    m.n_rb = (int)desc.size();
    m.rb_max = (size_t)GDP_HEADS * GDP_V * GDP_QK * 4;
    m.d_rb = e.dalloc<NcRollbackDesc>(desc.size());
    CK(cudaMemcpy(m.d_rb, desc.data(), desc.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice));
    if (!e.d_amax_id) { e.d_amax_id = e.dalloc<int32_t>(8); e.d_amax_val = e.dalloc<float>(8); }
}
struct NgramLast {  // most recent end position of each n-gram of a growing token history
    int n = 3;
    std::unordered_map<uint64_t, int> last;
    size_t done = 0;  // n-grams ending before this position are indexed
    static uint64_t mix(uint64_t x) {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33;
        return x;
    }
    uint64_t key(const int* p) const {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < n; ++i) h = mix(h ^ (uint32_t)p[i]) + (uint64_t)i;
        return h;
    }
    // index every n-gram that ends at or before `upto` (inclusive); the newest suffix is looked up before it is indexed
    void sync(const std::vector<int>& h, size_t upto) {
        for (; done <= upto && done < h.size(); ++done) {
            if ((int)done + 1 >= n) last[key(h.data() + done + 1 - n)] = (int)done;
        }
    }
    int find(const std::vector<int>& h) const {  // end position of the previous occurrence of the suffix, or -1
        if ((int)h.size() < n) return -1;
        auto it = last.find(key(h.data() + h.size() - n));
        return it == last.end() ? -1 : it->second;
    }
};

struct Spec2Cfg {
    bool use_pred = true, use_look = true, use_mtp = true;
    int max_t = 8;               // largest verify window (rows)
    int look_min = 3;            // shortest history match worth a draft
    double margin = 0.03;        // a draft must beat a plain step by this much
    double rho0 = 0.29;          // prior: one more window row costs this fraction of a plain step (measured: Compact on a 5090)
    int mtp_probe_every = 24;    // while MTP loses, try it again this often
    double mtp_gate = 1.0;       // an MTP cycle is tried every cycle while its measured rate ratio vs plain is >= this (0 = always); NCX_SPEC_MTPGATE
    double mtp_margin = 0.015;   // MTP draft must beat a plain step by this much; NCX_SPEC_MTPMARGIN
};

struct Spec2 {
    Engine& e;
    Spec2Cfg cfg;
    // history (prompt + committed tokens, the newest one is y_cur = not yet fed)
    std::vector<int> H;
    size_t gen_start = 0;
    // prediction
    std::vector<int> P;
    std::unordered_map<uint64_t, std::vector<int>> pidx;
    int pcur = -1, plast = 0, prun = 0;  // cursor, last valid cursor, tokens matched since the cursor was set
    NgramLast look;
    // measured costs (ms): verify window of t rows (forward + argmax + rollback), by t
    double cw[9] = {0};
    int cn[9] = {0};
    char seen[9] = {0};
    int64_t last[9] = {0}, tick = 0;
    double mtp_draft_ms = 1.5;
    // acceptance estimates: per source and bin = (accepted + prior*n0) / (drafted + n0)
    struct Bin { double acc = 0, dr = 0; };
    Bin pb[3], lb[4], mb[6], m1[5];  // m1: acceptance of the FIRST MTP draft by the drafter's own top-1 probability bin
    int last_b1 = 0;
    double mtp_rate_ratio = 1.0;  // EMA of (MTP cycle tokens per ms) / (plain tokens per ms)
    int since_mtp = 0;
    struct Stats {
        uint64_t cycles = 0, emitted = 0;
        uint64_t used[3] = {0, 0, 0}, drafted[3] = {0, 0, 0}, accepted[3] = {0, 0, 0};
        uint64_t plain = 0, look_try = 0, look_found = 0, look_minlen = 0, look_Lsum = 0;
        double t_draft = 0, t_verify = 0;
    } st;

    explicit Spec2(Engine& eng) : e(eng) {
        cfg.mtp_gate = e.acfg.spec_gate;  // per-class policy (ncx_arch.hpp); the env overrides below win
        cfg.rho0 = e.acfg.spec_rho0;
        cfg.max_t = e.acfg.spec_max_t;
        if (const char* v = std::getenv("NCX_SPEC_MTPGATE")) cfg.mtp_gate = std::atof(v);
        if (const char* v = std::getenv("NCX_SPEC_MTPMARGIN")) cfg.mtp_margin = std::atof(v);
        if (const char* v = std::getenv("NCX_SPEC_PROBE")) cfg.mtp_probe_every = std::max(1, std::atoi(v));
        if (const char* v = std::getenv("NCX_SPEC_MARGIN")) cfg.margin = std::atof(v);
    }

    static uint64_t pkey(const int* p) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < 3; ++i) h = NgramLast::mix(h ^ (uint32_t)p[i]) + (uint64_t)i;
        return h;
    }
    void set_prediction(const std::vector<int>& pred) {
        P = pred;
        pidx.clear();
        for (size_t i = 2; i < P.size(); ++i) pidx[pkey(P.data() + i - 2)].push_back((int)i);
    }
    // a request: the prompt tokens (for the history lookup) and the first committed token y0 (the argmax after the prompt)
    void begin(const std::vector<int>& prompt, int y0) {
        H = prompt;
        H.push_back(y0);
        gen_start = prompt.size();
        look = NgramLast();
        look.n = cfg.look_min;
        pcur = P.empty() ? -1 : 0;
        plast = 0;
        prun = 0;
        if (pcur == 0) note_token(y0, true);
        st = Stats();
    }
    // the cursor follows the committed tokens; first==true is the request's first token
    void note_token(int t, bool first) {
        (void)first;
        if (P.empty()) return;
        if (pcur >= 0 && pcur < (int)P.size() && P[(size_t)pcur] == t) { ++pcur; ++prun; plast = pcur; return; }
        pcur = -1;
        prun = 0;
    }
    void realign() {  // after a mismatch: find the last three generated tokens in the prediction, nearest to the old position
        if (P.empty() || pcur >= 0) return;
        const size_t g = H.size() - gen_start;
        if (g < 3) return;
        auto it = pidx.find(pkey(H.data() + H.size() - 3));
        if (it == pidx.end()) return;
        int best = -1, best_len = 0;
        long long best_d = 1LL << 40;  // 64-bit on every OS (a 32-bit long, as on Windows, made the 1L << 40 shift undefined)
        for (int end : it->second) {
            int len = 0;
            while (len < 48 && end - len >= 0 && (int)H.size() - 1 - len >= (int)gen_start && P[(size_t)(end - len)] == H[H.size() - 1 - (size_t)len]) ++len;
            if (len < 3) continue;
            const long long d = std::llabs((long long)(end + 1) - (long long)plast);
            if (len > best_len || (len == best_len && d < best_d)) { best = end; best_len = len; best_d = d; }
        }
        if (best >= 0) { pcur = best + 1; plast = pcur; prun = best_len; }
    }

    static double bin_q(const Bin& b, double prior, double n0 = 6.0) { return (b.acc + prior * n0) / (b.dr + n0); }
    int pred_bin() const { return prun < 3 ? 0 : (prun < 10 ? 1 : 2); }
    static double m1_prior(int b) { static const double pr[5] = {0.15, 0.32, 0.5, 0.7, 0.88}; return pr[b]; }
    static int look_bin(int L) { return L < 4 ? 0 : (L < 6 ? 1 : (L < 12 ? 2 : 3)); }

    // cost of a verify window of t rows (ms)
    double cost(int t) const {
        t = std::max(1, std::min(8, t));
        if (cn[t] >= 2 && tick - last[t] < 96) return cw[t];  // a size not measured for a while is priced from the model again, so it gets tried
        double c1 = cn[1] >= 1 ? cw[1] : 7.5, rho = cfg.rho0;
        int hi = 0;
        for (int u = 8; u >= 2; --u) if (cn[u] >= 2) { hi = u; break; }
        if (hi) rho = std::max(0.05, (cw[hi] / c1 - 1.0) / (hi - 1));
        return c1 * (1.0 + rho * (t - 1));
    }
    void measured(int t, double ms) {
        t = std::max(1, std::min(8, t));
        if (seen[t] < (t == 1 ? 2 : 1)) { ++seen[t]; return; }  // the first window of a size (two for plain steps) runs cold: not a measurement
        cw[t] = cn[t] == 0 ? ms : 0.8 * cw[t] + 0.2 * ms;
        ++cn[t];
        last[t] = tick;
    }
    // best k for a chain with per-token acceptance q: expected tokens per ms
    static double best_k(const Spec2& s, double q, int avail, double extra_ms, int kmax, int& k_out) {
        double best = 0, E = 1.0, run = 1.0;
        k_out = 0;
        for (int k = 1; k <= std::min(avail, kmax); ++k) {
            run *= q;
            E += run;
            const double r = E / (s.cost(k + 1) + extra_ms);
            if (r > best) { best = r; k_out = k; }
        }
        return best;
    }

    struct Cand { int src = -1; std::vector<int> toks; int bin = 0; double rate = 0; };

    Cand cand_pred(double plain_rate) {
        Cand c;
        if (!cfg.use_pred || P.empty()) return c;
        if (pcur < 0) realign();
        if (pcur < 0 || pcur >= (int)P.size()) return c;
        const int avail = std::min(cfg.max_t - 1, (int)P.size() - pcur);
        const int b = pred_bin();
        const double q = bin_q(pb[b], b == 0 ? 0.6 : (b == 1 ? 0.85 : 0.95));
        int k = 0;
        const double r = best_k(*this, q, avail, 0.0, cfg.max_t - 1, k);
        if (k > 0 && r > plain_rate * (1.0 + cfg.margin)) {
            c.src = 0; c.bin = b; c.rate = r;
            c.toks.assign(P.begin() + pcur, P.begin() + pcur + k);
        }
        return c;
    }
    Cand cand_look(double plain_rate) {
        Cand c;
        if (!cfg.use_look) return c;
        look.sync(H, H.size() >= 2 ? H.size() - 2 : 0);
        ++st.look_try;
        const int end = look.find(H);
        if (end < 0 || end + 1 >= (int)H.size()) return c;
        ++st.look_found;
        int L = 0;
        while (L < 64 && end - L >= 0 && H[(size_t)(end - L)] == H[H.size() - 1 - (size_t)L]) ++L;
        if (L < cfg.look_min) return c;
        ++st.look_minlen;
        st.look_Lsum += (uint64_t)L;
        const int avail = std::min(cfg.max_t - 1, (int)H.size() - 1 - end);
        const int b = look_bin(L);
        const double q = bin_q(lb[b], b == 0 ? 0.3 : (b == 1 ? 0.45 : (b == 2 ? 0.6 : 0.75)));
        int k = 0;
        const double r = best_k(*this, q, avail, 0.0, cfg.max_t - 1, k);
        if (k > 0 && r > plain_rate * (1.0 + cfg.margin)) {
            c.src = 1; c.bin = b; c.rate = r;
            c.toks.assign(H.begin() + end + 1, H.begin() + end + 1 + k);
        }
        return c;
    }
};

// ---- the MTP chain (the DMTP-5 passes of spec_generate, factored out) and its K/V-only catch-up ----
// K/V-only MTP cells for N (token, trunk hidden) pairs: u0 -> attn_norm -> wk, wv, indexer key -> caches; no q, no attention, no MoE, no head
static void mtp_kv_only(Engine& e, const int* tok, const bf16* hidden, int N) {
    Engine::Mtp& m = e.mtp;
    Layer& l = m.l;
    e.embed_rows(tok, N);
    nc_rmsnorm_bf16(e.d_emb, m.norm_e, m.pe, N, H, EPS, e.st);
    nc_rmsnorm_bf16(hidden, m.norm_h, m.ph, N, H, EPS, e.st);
    nc_concat_bf16(m.pe, m.ph, m.pair, N, H, e.st);
    e.qlin(m.linear, m.pair, N, m.u0);
    nc_rmsnorm_bf16(m.u0, l.attn_norm, e.d_normed, N, H, EPS, e.st);
    Dsa& d = l.dsa;
    nc_bf16_linear(e.cb, e.d_normed, d.wk, e.d_dsa_k, N, ATT_HD, H, e.st);
    nc_bf16_linear(e.cb, e.d_normed, d.wv, e.d_dsa_v, N, ATT_HD, H, e.st);
    nc_bf16_linear(e.cb, e.d_normed, d.idx_wk, e.d_idx_k, N, IDX_HD, H, e.st);
    nc_kv_cache_append(e.d_dsa_k, e.d_dsa_v, d.kc, d.vc, m.mpos, N, ATT_HD, e.st, NcKvType::BF16);
    nc_layernorm_bf16(e.d_idx_k, d.kn_w, d.kn_b, e.d_idx_kn, N, IDX_HD, DSA_EPS, e.st);
    nc_idx_k_cache_append(e.d_idx_kn, d.ikc, m.mpos, N, IDX_HD, e.st);
    m.mpos += N;
}

// Pass 1 (+ Pass 2 when confident) of the DMTP-5 draft: chain of drafts after y_cur; commits the MTP cell of (h_prev, y_cur).
// Returns the chain; p1 = probability of the first draft.
static void mtp_chain(Engine& e, int y_cur, int rem, std::vector<int>& chain, float& p1_out) {
    Engine::Mtp& m = e.mtp;
    const int EOS = 2;
    e.mtp_forward(&y_cur, m.h_prev, 1, nullptr, true);
    nc_bf16_linear_f32(e.cb, m.out, m.head, m.d_lg, 1, 32768, H, e.st);
    ncx::launch_top8_softmax(m.d_lg, 1, 32768, m.d_tp, m.d_tv, m.d_pm, e.st);
    CK(cudaMemcpyAsync(m.h_tp, m.d_tp, 8 * 4, cudaMemcpyDeviceToHost, e.st));
    CK(cudaMemcpyAsync(m.h_pm, m.d_pm, 4, cudaMemcpyDeviceToHost, e.st));
    CK(cudaStreamSynchronize(e.st));
    const int a1 = m.h_tp[0];
    const float p1_max = m.h_pm[0];
    p1_out = p1_max;
    const int d0 = m.ids32k[(size_t)a1];
    chain.assign(1, d0);
    if (!(p1_max >= m.dcut && d0 != EOS && rem > 1)) return;
    int d0x4[4] = {d0, d0, d0, d0};
    e.embed_rows(&d0, 1);
    nc_rmsnorm_bf16(e.d_emb, m.norm_e, m.pe, 1, H, EPS, e.st);
    nc_rmsnorm_bf16(m.h_prev, m.norm_h, m.ph, 1, H, EPS, e.st);
    nc_concat_bf16(m.pe, m.ph, m.pair1, 1, H, e.st);
    nc_bf16_linear(e.cb, m.pair1, m.lora_A, m.hlow, 1, 4 * 64, 2 * H, e.st);
    for (int s = 0; s < 4; ++s) nc_bf16_linear(e.cb, m.hlow + s * 64, m.lora_B + (size_t)s * H * 64, m.delta + (size_t)s * H, 1, H, 64, e.st);
    nc_add_bf16(m.delta, m.slot_pos, m.slot_off, 4 * H, e.st);
    for (int s = 0; s < 4; ++s) CK(cudaMemcpyAsync(m.hid4 + (size_t)s * H, m.h_prev, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
    e.mtp_forward(d0x4, m.hid4, 4, m.slot_off, false);
    nc_bf16_linear_f32(e.cb, m.out, m.head, m.d_lg, 4, 32768, H, e.st);
    ncx::launch_top8_softmax(m.d_lg, 4, 32768, m.d_tp, m.d_tv, m.d_pm, e.st);
    std::vector<uint16_t> hs_host(4 * H);
    CK(cudaMemcpyAsync(m.h_tp, m.d_tp, 32 * 4, cudaMemcpyDeviceToHost, e.st));
    CK(cudaMemcpyAsync(m.h_tv, m.d_tv, 32 * 4, cudaMemcpyDeviceToHost, e.st));
    CK(cudaMemcpyAsync(m.h_pm, m.d_pm, 4 * 4, cudaMemcpyDeviceToHost, e.st));
    CK(cudaMemcpyAsync(hs_host.data(), m.out, (size_t)4 * H * 2, cudaMemcpyDeviceToHost, e.st));
    CK(cudaStreamSynchronize(e.st));
    const int max_extra = std::min(4, rem - 1);
    int cand[4][8];
    float cval[4][8], p_top[4];
    for (int s = 0; s < 4; ++s) {
        p_top[s] = m.h_pm[s];
        for (int k = 0; k < 8; ++k) { cval[s][k] = m.h_tv[s * 8 + k]; cand[s][k] = m.ids32k[(size_t)m.h_tp[s * 8 + k]]; }
    }
    int ids33[33];
    ids33[0] = d0;
    for (int s = 0; s < 4; ++s) for (int k = 0; k < 8; ++k) ids33[1 + 8 * s + k] = (s < max_extra) ? cand[s][k] : d0;
    e.embed_rows(ids33, 33);
    nc_bf16_linear(e.cb, e.d_emb, m.w_tree, m.cproj, 33, 64, H, e.st);
    for (int s = 0; s < 4; ++s) {
        nc_bf16_linear(e.cb, m.out + (size_t)s * H, m.w_tree + (size_t)s * 64 * H, m.qbuf + s * 64, 1, 64, H, e.st);
        nc_bf16_linear(e.cb, e.d_emb, m.w_tree + (size_t)((s + 1) % 4) * 64 * H, m.pall + (size_t)s * 33 * 64, 33, 64, H, e.st);
    }
    std::vector<uint16_t> cp(33 * 64), qb(4 * 64), pa((size_t)4 * 33 * 64);
    CK(cudaMemcpyAsync(cp.data(), m.cproj, cp.size() * 2, cudaMemcpyDeviceToHost, e.st));
    CK(cudaMemcpyAsync(qb.data(), m.qbuf, qb.size() * 2, cudaMemcpyDeviceToHost, e.st));
    CK(cudaMemcpyAsync(pa.data(), m.pall, pa.size() * 2, cudaMemcpyDeviceToHost, e.st));
    CK(cudaStreamSynchronize(e.st));
    const float rs = 1.0f / std::sqrt(64.0f);
    float cum_conf = std::max(p1_max, 0.5f);
    int prev_row = 0;
    for (int s = 0; s < max_extra; ++s) {
        float cl = m.conf_b;
        for (int i = 0; i < H; ++i) cl += m.conf_w[(size_t)i] * bf2f(hs_host[(size_t)s * H + i]);
        const float conf_s = h_sigmoid(cl);
        int best_k = 0;
        float best_v = -1e30f;
        for (int k = 0; k < 8; ++k) {
            float sc = 0;
            for (int r = 0; r < 64; ++r) {
                const float q = bf2f(qb[(size_t)s * 64 + r]);
                const float pp = bf2f(pa[((size_t)s * 33 + prev_row) * 64 + r]);
                sc += h_silu(q) * (pp * rs) * bf2f(cp[(size_t)(1 + 8 * s + k) * 64 + r]);
            }
            sc *= rs;
            const float tot = cval[s][k] + sc;
            if (tot > best_v) { best_v = tot; best_k = k; }
        }
        const int best_c = cand[s][best_k];
        const float step_conf = 0.5f * conf_s + 0.5f * p_top[s];
        cum_conf *= std::max(step_conf, 0.35f);
        if (cum_conf < m.dcut && s > 0) break;
        chain.push_back(best_c);
        prev_row = 1 + 8 * s + best_k;
        if (best_c == EOS) break;
    }
}

// One cycle: y_cur (committed, not yet fed) -> emitted tokens (>= 1; the last one is the new y_cur). Returns false when nothing could be done.
// `budget` = how many tokens may still be emitted. stop = an EOS was emitted.
static int spec2_cycle(Spec2& S, int y_cur, int budget, std::vector<int>& emitted, bool& stop) {
    Engine& e = S.e;
    Engine::Mtp& m = e.mtp;
    const int EOS = 2;
    emitted.clear();
    stop = false;
    const bool have_mtp = m.loaded && S.cfg.use_mtp;
    const double c1 = S.cn[1] ? S.cw[1] : 7.5;
    const double plain_rate = 1.0 / c1;
    ++S.st.cycles;
    ++S.tick;
    const double td0 = now_s();
    Spec2::Cand c;
    const bool calibrating = S.cn[1] < 4 && S.st.cycles <= 8;  // the first cycles run plain: they measure the cost of a step
    if (!calibrating && budget > 1) c = S.cand_pred(plain_rate);
    if (!calibrating && budget > 1 && c.src < 0) c = S.cand_look(plain_rate);
    std::vector<int> chain;
    int src = -1, bin = 0;
    bool mtp_cell_done = false;
    if (c.src >= 0) {
        chain = c.toks;
        src = c.src;
        bin = c.bin;
    } else if (have_mtp && !calibrating && budget > 1) {
        ++S.since_mtp;
        if (S.mtp_rate_ratio >= S.cfg.mtp_gate || S.since_mtp >= S.cfg.mtp_probe_every) {
            S.since_mtp = 0;
            std::vector<int> ch;
            float p1 = 0;
            const double t0 = now_s();
            mtp_chain(e, y_cur, budget, ch, p1);
            S.last_b1 = p1 < 0.25f ? 0 : (p1 < 0.45f ? 1 : (p1 < 0.65f ? 2 : (p1 < 0.85f ? 3 : 4)));
            const double dt = 1e3 * (now_s() - t0);
            S.mtp_draft_ms = 0.8 * S.mtp_draft_ms + 0.2 * dt;
            mtp_cell_done = true;
            // keep the drafts whose expected tokens per ms still beat a plain step (positions have their own acceptance rates)
            double E = 1.0, run = 1.0, best = 0;
            int k_best = 0;
            for (int k = 1; k <= (int)ch.size() && k <= S.cfg.max_t - 1; ++k) {
                run *= (k == 1) ? Spec2::bin_q(S.m1[S.last_b1], Spec2::m1_prior(S.last_b1)) : Spec2::bin_q(S.mb[std::min(k - 1, 5)], 0.35);
                E += run;
                const double r = E / S.cost(k + 1);
                if (r > best) { best = r; k_best = k; }
            }
            if (k_best > 0 && best > plain_rate * (1.0 + S.cfg.mtp_margin)) { chain.assign(ch.begin(), ch.begin() + k_best); src = 2; }
        }
    }
    if (have_mtp && !mtp_cell_done) {  // keep the MTP cache in step even when no MTP draft is made this cycle (K/V only)
        mtp_kv_only(e, &y_cur, m.h_prev, 1);
    }
    S.st.t_draft += now_s() - td0;
    if ((int)chain.size() > budget - 1) chain.resize((size_t)std::max(0, budget - 1));  // no draft past the last token we may emit
    const int K = (int)chain.size();
    // verify window [y_cur, chain...]
    const double tv0 = now_s();
    const int pos0 = e.pos;
    std::vector<int> vt((size_t)K + 1);
    vt[0] = y_cur;
    for (int i = 0; i < K; ++i) vt[(size_t)i + 1] = chain[(size_t)i];
    int am[8];
    if (K == 0) {
        e.forward(vt.data(), 1);
        e.logits(0, 1);
        am[0] = e.argmax_row0();
    } else {
        e.record_hist = true;
        e.forward(vt.data(), K + 1);
        e.record_hist = false;
        e.logits(0, K + 1);
        e.argmax_rows(K + 1, am);
    }
    int n_acc = 0;
    while (n_acc < K && am[n_acc] == chain[(size_t)n_acc]) ++n_acc;
    // an accepted draft that is an EOS ends the answer there; and no more than the budget may be committed: roll the state back to that row, so the engine state
    // (position, recurrent state) is exactly what a plain run has at the end (the EOS is never fed). The bonus is am[n_acc] == that draft.
    for (int j = 0; j < n_acc; ++j) if (chain[(size_t)j] == EOS) { n_acc = j; break; }
    if (n_acc > budget - 1) n_acc = std::max(0, budget - 1);
    if (K > 0) nc_rollback_copy(m.d_rb, m.n_rb, n_acc, m.rb_max, e.st);
    e.pos = pos0 + n_acc + 1;  // the window advanced pos by K + 1: back to "after y_cur + the accepted drafts"
    const double ms = 1e3 * (now_s() - tv0);
    S.st.t_verify += now_s() - tv0;
    S.measured(K + 1, ms);
    // emit: accepted drafts, then the bonus
    for (int j = 0; j < n_acc && !stop; ++j) {
        if ((int)emitted.size() >= budget) { stop = true; break; }
        emitted.push_back(chain[(size_t)j]);
        if (chain[(size_t)j] == EOS) stop = true;
    }
    if (!stop && (int)emitted.size() < budget) {
        emitted.push_back(am[n_acc]);
        if (am[n_acc] == EOS) stop = true;
    }
    // accounting + estimates
    S.st.emitted += emitted.size();
    if (K == 0) ++S.st.plain;
    else {
        ++S.st.used[src];
        S.st.drafted[src] += (uint64_t)K;
        S.st.accepted[src] += (uint64_t)n_acc;
        // per-token acceptance bins (decay old counts a little so the estimates follow the text)
        auto upd = [&](Spec2::Bin& b) { b.acc = 0.98 * b.acc + n_acc; b.dr = 0.98 * b.dr + std::min(K, n_acc + 1); };
        if (src == 0) upd(S.pb[bin]);
        else if (src == 1) upd(S.lb[bin]);
        else {
            for (int k = 0; k < K; ++k) {
                if (k > n_acc) break;
                Spec2::Bin& b = (k == 0) ? S.m1[S.last_b1] : S.mb[std::min(k, 5)];
                b.acc = 0.98 * b.acc + (k < n_acc ? 1 : 0);
                b.dr = 0.98 * b.dr + 1;
            }
            // MTP cycle rate against plain (draft time included)
            const double cyc_ms = ms + S.mtp_draft_ms;
            const double ratio = ((double)emitted.size() / cyc_ms) / plain_rate;
            S.mtp_rate_ratio = 0.9 * S.mtp_rate_ratio + 0.1 * ratio;
        }
    }
    // the next position: history, cursors, MTP catch-up
    for (int t : emitted) { S.H.push_back(t); S.note_token(t, false); }
    if (S.pcur < 0) S.realign();
    // feed back: the trunk consumed y_cur + n_acc drafts; the hidden of the last consumed row is the next h_prev
    if (have_mtp) {
        if (n_acc > 0) mtp_kv_only(e, chain.data(), e.d_final_h, n_acc);
        CK(cudaMemcpyAsync(m.h_prev, e.d_final_h + (size_t)n_acc * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
    }
    return (int)emitted.size();
}
