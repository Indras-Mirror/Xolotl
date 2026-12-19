// ncx_fastmtp.inc - nc-fastmtp lane: tools and drafting code that sit on top of ncx_dmtp.inc (included by ncx_main.cu, inside the
// anonymous namespace). Kept out of ncx_main.cu so the ncx core (lane nc-cuda) and this lane do not edit the same lines.
//
// `ident`: finds where a T-row window (the speculative verify) stops being bit-identical to the same rows run one at a time.
//   ncx ident --model PACK --prompts prompts.json --first-prompt N --gen K   (K = rows of the window minus one, default 4)

struct IdentTap {
    std::vector<std::vector<float>> layer;  // per layer, [T * R * H] floats of the residual streams after the layer
};

static int cmd_ident(Engine& e, const std::string& prompts, int first, int K) {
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
    const int Pn = (int)ids.size();
    auto prefill = [&]() {
        e.reset();
        for (int o = 0; o < Pn; o += e.Tmax) {
            const int T = std::min(e.Tmax, Pn - o);
            e.forward(ids.data() + o, T);
            if (o + T == Pn) e.logits(T - 1, 1);
        }
    };
    // the K+1 window: plain greedy continuation (so the tokens are real)
    prefill();
    std::vector<int> win;
    int y = e.argmax_row0();
    win.push_back(y);
    for (int i = 0; i < K; ++i) {
        e.forward(&y, 1);
        e.logits(0, 1);
        y = e.argmax_row0();
        win.push_back(y);
    }
    const int T = K + 1;
    const size_t RH = (size_t)R * H;
    // taps
    std::vector<std::vector<float>> taps;
    // named intermediates of one layer (IDENT_LAYER, default the first layer with a DSA mixer and a MoE)
    int ident_layer = 5;
    if (const char* s = std::getenv("IDENT_LAYER")) ident_layer = std::atoi(s);
    int cur_li = 0, cur_rows = 1;
    bool rec_on = false;
    std::map<std::string, std::vector<uint8_t>> subA, subB;
    std::map<std::string, size_t> rowb;
    std::vector<std::string> sub_order;
    std::map<std::string, std::vector<uint8_t>>* sub_target = &subA;
    e.sub_cb = [&](const char* name, const void* dev, size_t bytes) {
        if (!rec_on || cur_li != ident_layer) return;
        CK(cudaStreamSynchronize(e.st));
        auto& v = (*sub_target)[name];
        const size_t old = v.size();
        v.resize(old + bytes);
        CK(cudaMemcpy(v.data() + old, dev, bytes, cudaMemcpyDeviceToHost));
        rowb[name] = bytes / (size_t)cur_rows;
        if (std::find(sub_order.begin(), sub_order.end(), name) == sub_order.end()) sub_order.emplace_back(name);
    };
    e.tap_cb = [&](int li, int t) {
        cur_li = (li + 1 >= (int)e.L.size()) ? 0 : li + 1;
        CK(cudaStreamSynchronize(e.st));
        if ((int)taps.size() <= li) taps.resize((size_t)li + 1);
        auto& v = taps[(size_t)li];
        const size_t old = v.size();
        v.resize(old + (size_t)t * RH);
        CK(cudaMemcpy(v.data() + old, e.d_streams, (size_t)t * RH * 4, cudaMemcpyDeviceToHost));
    };
    auto run_seq = [&](std::vector<std::vector<float>>& tp, std::vector<std::vector<uint16_t>>& fh, std::vector<std::vector<float>>& lg) {
        prefill();
        taps.clear(); subA.clear(); sub_target = &subA; cur_li = 0; cur_rows = 1; rec_on = true;
        for (int t = 0; t < T; ++t) {
            e.forward(&win[(size_t)t], 1);
            std::vector<uint16_t> h(H);
            CK(cudaMemcpy(h.data(), e.d_final_h, (size_t)H * 2, cudaMemcpyDeviceToHost));
            fh.push_back(h);
            e.logits(0, 1);
            std::vector<float> l(VOCAB);
            CK(cudaMemcpy(l.data(), e.d_logits, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
            lg.push_back(l);
        }
        rec_on = false;
        tp = taps;  // taps[layer] = T blocks of [1, R, H], in row order
    };
    auto run_win = [&](std::vector<std::vector<float>>& tp, std::vector<std::vector<uint16_t>>& fh, std::vector<std::vector<float>>& lg) {
        prefill();
        taps.clear(); subB.clear(); sub_target = &subB; cur_li = 0; cur_rows = T; rec_on = true;
        e.record_hist = true;
        e.forward(win.data(), T);
        e.record_hist = false;
        std::vector<uint16_t> h((size_t)T * H);
        CK(cudaMemcpy(h.data(), e.d_final_h, h.size() * 2, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) fh.emplace_back(h.begin() + (size_t)t * H, h.begin() + (size_t)(t + 1) * H);
        e.logits(0, T);
        std::vector<float> l((size_t)T * VOCAB);
        CK(cudaMemcpy(l.data(), e.d_logits, l.size() * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) lg.emplace_back(l.begin() + (size_t)t * VOCAB, l.begin() + (size_t)(t + 1) * VOCAB);
        rec_on = false;
        tp = taps;  // taps[layer] = [T, R, H]
    };
    std::vector<std::vector<float>> tpA, tpA2, tpB, lgA, lgA2, lgB;
    std::vector<std::vector<uint16_t>> fhA, fhA2, fhB;
    run_seq(tpA, fhA, lgA);
    const auto subA1 = subA;
    run_seq(tpA2, fhA2, lgA2);
    run_win(tpB, fhB, lgB);
    // determinism of the sequential run against itself
    {
        size_t d = 0;
        for (size_t t = 0; t < fhA.size(); ++t) for (int i = 0; i < H; ++i) d += fhA[t][(size_t)i] != fhA2[t][(size_t)i];
        std::printf("IDENT determinism: sequential run twice, final-hidden words that differ: %zu\n", d);
    }
    // per layer, per row: floats of the residual streams that differ (window vs sequential)
    const size_t nl = tpB.size();
    std::printf("IDENT window of %d rows vs %d single rows, %zu layers; floats of the streams that differ per row (of %zu)\n", T, T, nl, RH);
    int first_bad_layer = -1;
    for (size_t li = 0; li < nl; ++li) {
        std::string line;
        char b[64];
        bool any = false;
        for (int t = 0; t < T; ++t) {
            size_t d = 0;
            const float* a = tpA[li].data() + (size_t)t * RH;   // sequential: block t is row t's [1,R,H]
            const float* w = tpB[li].data() + (size_t)t * RH;   // window: row t of [T,R,H]
            for (size_t i = 0; i < RH; ++i) d += std::memcmp(a + i, w + i, 4) != 0;
            std::snprintf(b, sizeof b, " %7zu", d);
            line += b;
            any |= d != 0;
        }
        const Layer& l = e.L[li];
        std::printf("  layer %2zu (lid %d mixer %d ffn %d):%s\n", li, l.lid, l.mixer, l.ffn, line.c_str());
        if (any && first_bad_layer < 0) first_bad_layer = (int)li;
    }
    size_t dh = 0, dl = 0;
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < H; ++i) dh += fhA[(size_t)t][(size_t)i] != fhB[(size_t)t][(size_t)i];
        for (int i = 0; i < VOCAB; ++i) dl += std::memcmp(&lgA[(size_t)t][(size_t)i], &lgB[(size_t)t][(size_t)i], 4) != 0;
    }
    std::printf("IDENT first layer that differs: %d; final-hidden words that differ %zu of %d; logits that differ %zu of %d\n", first_bad_layer, dh, T * H, dl, T * VOCAB);
    std::printf("IDENT layer %d: single rows run twice, bytes that differ (determinism of the intermediates)\n", ident_layer);
    for (const std::string& nm : sub_order) {
        size_t d = 0;
        const auto& a = subA1.at(nm);
        const auto& b = subA[nm];
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) d += a[i] != b[i];
        std::printf("  %-12s %zu\n", nm.c_str(), d);
    }
    std::printf("IDENT layer %d intermediates (window vs single rows): bytes that differ per row\n", ident_layer);
    for (const std::string& nm : sub_order) {
        const size_t rb = rowb[nm];
        const auto& a = subA[nm];
        const auto& b = subB[nm];
        std::string line;
        char bb[64];
        for (int t = 0; t < T; ++t) {
            size_t d = 0;
            if (a.size() >= (size_t)(t + 1) * rb && b.size() >= (size_t)(t + 1) * rb)
                for (size_t i = 0; i < rb; ++i) d += a[(size_t)t * rb + i] != b[(size_t)t * rb + i];
            std::snprintf(bb, sizeof bb, " %7zu", d);
            line += bb;
        }
        std::printf("  %-12s (%zu bytes/row):%s\n", nm.c_str(), rb, line.c_str());
    }
    e.tap_cb = nullptr;
    e.sub_cb = nullptr;
    return 0;
}
