// ncx_fastmtp_prof.inc - nc-fastmtp lane: `tprof`, GPU time per phase of a T-row forward (eager, NCX_PROF=1) after the first prompt,
// 24 windows. Run it for T=1 and T=5 to see what a verify window costs on top of a plain step.
//   NCX_PROF=1 ncx tprof --model PACK --prompts P --gen T

static int cmd_tprof(Engine& e, const std::string& prompts, int T) {
    std::ifstream f(prompts, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string txt = ss.str();
    ncx::Json j;
    std::string err;
    if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
    std::vector<int> ids;
    for (auto& v : j.arr[0].get("ids")->arr) ids.push_back((int)v.i64());
    e.use_graph = false;
    e.reset();
    for (int o = 0; o < (int)ids.size(); o += e.Tmax) e.forward(ids.data() + o, std::min(e.Tmax, (int)ids.size() - o));
    CK(cudaStreamSynchronize(e.st));
    std::vector<int> win((size_t)T);
    for (int i = 0; i < T; ++i) win[(size_t)i] = ids[(size_t)(i * 7) % ids.size()];
    for (int w = 0; w < 4; ++w) e.forward(win.data(), T);  // warm up
    CK(cudaStreamSynchronize(e.st));
    e.pacc.clear();
    const int N = 24;
    double t0 = now_s();
    for (int w = 0; w < N; ++w) e.forward(win.data(), T);
    CK(cudaStreamSynchronize(e.st));
    const double dt = now_s() - t0;
    std::fprintf(stderr, "[tprof] T=%d: %d windows, %.3f ms per window wall (eager)\n", T, N, 1e3 * dt / N);
    e.pprint(N);
    return 0;
}
