// ncx_fastmtp_ident2.inc - nc-fastmtp lane: `ident2` checks the state ROLLBACK of a verify window.
// Plain greedy decode records the hidden row of every step. Then the same tokens are replayed in windows of varying sizes, some of them
// with a wrong token planted so that only a prefix is accepted; after each window the engine rolls back to "after the accepted tokens"
// and the next window continues from there. Every hidden row of every window must equal the plain run's row bit for bit.
//   ncx ident2 --model PACK --dmtp5 DMTP5 --prompts P.json --first-prompt N --gen N_TOKENS

static int cmd_ident2(Engine& e, const std::string& prompts, int first, int ntok) {
    std::ifstream f(prompts, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string txt = ss.str();
    ncx::Json j;
    std::string err;
    if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
    std::vector<int> ids;
    for (auto& v : j.arr[(size_t)first].get("ids")->arr) ids.push_back((int)v.i64());
    e.use_graph = false;
    e.cpu_experts_on = false;
    Engine::Mtp& m = e.mtp;
    if (!m.loaded) { std::fprintf(stderr, "ident2 needs --dmtp5 (it owns the rollback buffers)\n"); return 1; }
    auto prefill = [&]() {
        e.reset();
        const int Pn = (int)ids.size();
        for (int o = 0; o < Pn; o += e.Tmax) {
            const int T = std::min(e.Tmax, Pn - o);
            e.forward(ids.data() + o, T);
            if (o + T == Pn) e.logits(T - 1, 1);
        }
    };
    // plain run
    prefill();
    std::vector<int> y;  // y[i] = token after the prompt + i fed tokens
    std::vector<std::vector<uint16_t>> hrow;
    y.push_back(e.argmax_row0());
    for (int i = 0; i < ntok; ++i) {
        e.forward(&y[(size_t)i], 1);
        std::vector<uint16_t> h(H);
        CK(cudaMemcpy(h.data(), e.d_final_h, (size_t)H * 2, cudaMemcpyDeviceToHost));
        hrow.push_back(h);  // hidden after feeding y[i]
        e.logits(0, 1);
        y.push_back(e.argmax_row0());
    }
    // replay in windows
    prefill();
    const int pattern[] = {5, 3, 8, 2, 6, 4, 7, 1, 5, 8};
    const int corrupt[] = {0, 1, 0, 1, 1, 0, 1, 0, 1, 0};  // 1 = plant a wrong token at a middle row
    int i = 0, w = 0, bad_rows = 0, rows_checked = 0, windows = 0;
    uint64_t r = 88172645463325252ull;
    while (i + 9 < ntok) {
        int T = pattern[w % 10];
        std::vector<int> vt((size_t)T);
        for (int k = 0; k < T; ++k) vt[(size_t)k] = y[(size_t)(i + k)];
        int plant = -1;
        if (corrupt[w % 10] && T >= 3) {
            plant = 1 + (int)(w % (T - 1));  // row index 1..T-1 gets a wrong token
            r ^= r << 13; r ^= r >> 7; r ^= r << 17;
            vt[(size_t)plant] = (int)(r % 200000) + 1000;
        }
        if (T == 1) {
            e.forward(vt.data(), 1);
        } else {
            e.record_hist = true;
            e.forward(vt.data(), T);
            e.record_hist = false;
        }
        std::vector<uint16_t> h((size_t)T * H);
        CK(cudaMemcpy(h.data(), e.d_final_h, h.size() * 2, cudaMemcpyDeviceToHost));
        e.logits(0, T);
        int am[8];
        e.argmax_rows(T, am);
        // rows up to the plant are on the true path
        const int valid = plant < 0 ? T : plant;  // rows 0..valid-1 fed true tokens
        for (int k = 0; k < valid; ++k) {
            ++rows_checked;
            const bool same = std::memcmp(h.data() + (size_t)k * H, hrow[(size_t)(i + k)].data(), (size_t)H * 2) == 0;
            if (!same) {
                ++bad_rows;
                if (bad_rows <= 6) std::printf("IDENT2 window %d (T=%d plant=%d) starts at token %d: row %d differs from the plain run\n", w, T, plant, i, k);
            }
        }
        int n_acc = 0;
        // accepted drafts = rows whose NEXT fed token equals the target's argmax
        while (n_acc < T - 1 && am[n_acc] == vt[(size_t)n_acc + 1]) ++n_acc;
        if (T > 1) nc_rollback_copy(m.d_rb, m.n_rb, n_acc, m.rb_max, e.st);
        e.pos = e.pos;  // forward() advanced pos by T: put it back to "after y_cur + n_acc drafts"
        e.pos -= (T - 1 - n_acc);
        i += n_acc + 1;
        ++w;
        ++windows;
    }
    std::printf("IDENT2 %d windows, %d rows checked against the plain run, %d rows differ (bit for bit)\n", windows, rows_checked, bad_rows);
    return bad_rows == 0 ? 0 : 3;
}
