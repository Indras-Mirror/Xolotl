// ncx_pptest.inc - `ncx pptest`: unit test + microbench of the INT8 tensor-core trunk prefill GEMM (sp-pp-trunk lane), no model.
// Random S8_K-like weights (int8 q[N][K], float scale per 64 columns) and random bf16 activations; compares, for the shapes of the trunk matrices,
//   old = k_dequant_q8 -> BF16 cuBLAS (what qlin did for M >= 9)   and   new = launch_pp_gemm_bf16 (x16 and x8 planes)
// against a double-precision host reference on a few rows, and times old and new.
// Included by ncx_main.cu before main().
#if !defined(STRATA_USE_HIP)
static void pp_fwht128_host(double* v) {
    for (int len = 1; len < 128; len <<= 1)
        for (int i = 0; i < 128; ++i)
            if (!(i & len)) { const double a = v[i], b = v[i + len]; v[i] = a + b; v[i + len] = a - b; }
    for (int i = 0; i < 128; ++i) v[i] *= 0.08838834764831845;
}
static int cmd_pptest() {
    cublasHandle_t cb;
    cublasCreate(&cb);
    cudaStream_t st = nullptr;
    cublasSetStream(cb, st);
    struct Shape { int M, N, K; bool act; const char* name; };
    const Shape shapes[] = {
        {96, 3072, 3072, false, "wo-ish M96"}, {512, 18528, 3072, false, "gdp w_in M512"}, {512, 4096, 3072, false, "shared w1 M512"},
        {512, 3072, 4096, true, "shared w2 act M512"}, {300, 3072, 1536, false, "gdp wo M300"}, {512, 12288, 3072, false, "dense w1 M512"},
        {512, 3072, 12288, true, "dense w2 act M512"}, {2048, 18528, 3072, false, "gdp w_in M2048"}, {2048, 3072, 4096, true, "shared w2 act M2048"},
        {2048, 12288, 3072, false, "dense w1 M2048"},
    };
    const int MAXM = 2048, MAXK = 12288;
    if (!ncx::pp_trunk_init(MAXM, MAXK, 1)) { std::printf("pp_trunk_init failed (needs sm_80+)\n"); return 2; }
    uint32_t rng = 12345;
    auto rnd = [&]() { rng = rng * 1664525u + 1013904223u; return (float)((rng >> 8) & 0xffff) / 65536.f; };
    int bad = 0;
    for (const Shape& s : shapes) {
        const int M = s.M, N = s.N, K = s.K;
        std::vector<int8_t> hq((size_t)N * K);
        std::vector<float> hsc((size_t)N * (K / 64));
        std::vector<uint16_t> hx((size_t)M * K);
        for (auto& v : hq) v = (int8_t)((int)(rnd() * 255.f) - 127);
        for (auto& v : hsc) v = (0.002f + 0.004f * rnd()) * (rnd() < 0.5f ? 1.f : -1.f);
        for (size_t i = 0; i < hx.size(); ++i) {  // mixed scale, a few outliers
            float v = (rnd() - 0.5f) * 6.f;
            if ((i % 977) == 0) v *= 12.f;
            hx[i] = f2bf(v);
        }
        int8_t* dq; float* dsc; bf16 *dx, *dy_old, *dy_new, *dscr;
        CK(cudaMalloc(&dq, hq.size()));
        CK(cudaMalloc(&dsc, hsc.size() * 4));
        CK(cudaMalloc(&dx, hx.size() * 2));
        CK(cudaMalloc(&dy_old, (size_t)M * N * 2));
        CK(cudaMalloc(&dy_new, (size_t)M * N * 2));
        CK(cudaMalloc(&dscr, (size_t)N * K * 2));
        CK(cudaMemcpy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsc, hsc.data(), hsc.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        const float CL = 16.f;
        auto run_old = [&]() {
            if (s.act) nc_clamped_relu2_inplace(dx, (int64_t)M * K, CL, st);
            ncx::launch_dequant_q8(dq, dsc, N, K, true, dscr, st);
            nc_bf16_linear(cb, dx, dscr, dy_old, M, N, K, st);
        };
        // host reference for rows 0, M/3, M-1 (double), from the original activations (the act is applied in double)
        std::vector<uint16_t> hx_orig = hx;
        run_old();
        CK(cudaDeviceSynchronize());
        if (s.act) CK(cudaMemcpy(dx, hx_orig.data(), hx_orig.size() * 2, cudaMemcpyHostToDevice));  // the in-place relu2 destroyed x
        std::vector<uint16_t> hold((size_t)M * N), hnew((size_t)M * N);
        CK(cudaMemcpy(hold.data(), dy_old, hold.size() * 2, cudaMemcpyDeviceToHost));
        const int rows[3] = {0, M / 3, M - 1};
        std::vector<std::vector<double>> ref(3, std::vector<double>(N));
        for (int ri = 0; ri < 3; ++ri) {
            std::vector<double> xr(K);
            for (int k = 0; k < K; ++k) {
                double f = bf2f_host(hx_orig[(size_t)rows[ri] * K + k]);
                if (s.act) { const double c = CL * std::tanh(f / CL); f = c > 0 ? c * c : 0.0; }
                xr[k] = f;
            }
            for (int cbk = 0; cbk < K; cbk += 128) pp_fwht128_host(&xr[cbk]);
            for (int n = 0; n < N; ++n) {
                double a = 0;
                for (int k = 0; k < K; ++k) a += (double)hq[(size_t)n * K + k] * hsc[(size_t)n * (K / 64) + (k >> 6)] * xr[k];
                ref[ri][n] = a;
            }
        }
        auto err = [&](const std::vector<uint16_t>& h, double& rms_rel) {
            double se = 0, sr = 0;
            for (int ri = 0; ri < 3; ++ri)
                for (int n = 0; n < N; ++n) {
                    const double d = bf2f_host(h[(size_t)rows[ri] * N + n]) - ref[ri][n];
                    se += d * d;
                    sr += ref[ri][n] * ref[ri][n];
                }
            rms_rel = std::sqrt(se / (sr + 1e-30));
        };
        double e_old = 0;
        err(hold, e_old);
        std::printf("%-22s M=%d N=%d K=%d  old(bf16 dequant+cublas) rel-rms vs double ref %.3e\n", s.name, M, N, K, e_old);
        for (int x16 = 1; x16 >= 0; --x16) {
            ncx::pp_trunk_init(MAXM, MAXK, x16);
            ncx::launch_pp_gemm_bf16(dq, dsc, dx, M, N, K, true, s.act, CL, dy_new, st);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(hnew.data(), dy_new, hnew.size() * 2, cudaMemcpyDeviceToHost));
            double e_new = 0;
            err(hnew, e_new);
            // timing: 20 reps each, old without the in-place relu (it would change x every rep)
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            for (int w = 0; w < 3; ++w) ncx::launch_pp_gemm_bf16(dq, dsc, dx, M, N, K, true, s.act, CL, dy_new, st);
            cudaEventRecord(e0, st);
            for (int r = 0; r < 20; ++r) ncx::launch_pp_gemm_bf16(dq, dsc, dx, M, N, K, true, s.act, CL, dy_new, st);
            cudaEventRecord(e1, st);
            CK(cudaEventSynchronize(e1));
            float ms_new = 0;
            cudaEventElapsedTime(&ms_new, e0, e1);
            ms_new /= 20;
            for (int w = 0; w < 3; ++w) { ncx::launch_dequant_q8(dq, dsc, N, K, true, dscr, st); nc_bf16_linear(cb, dx, dscr, dy_old, M, N, K, st); }
            cudaEventRecord(e0, st);
            for (int r = 0; r < 20; ++r) { ncx::launch_dequant_q8(dq, dsc, N, K, true, dscr, st); nc_bf16_linear(cb, dx, dscr, dy_old, M, N, K, st); }
            cudaEventRecord(e1, st);
            CK(cudaEventSynchronize(e1));
            float ms_old = 0;
            cudaEventElapsedTime(&ms_old, e0, e1);
            ms_old /= 20;
            const double tf = 2.0 * M * N * K / 1e12;
            std::printf("    %s planes: rel-rms vs double ref %.3e   new %.3f ms (%.1f TOPS)   old %.3f ms   speedup %.2fx %s\n", x16 ? "x16" : "x8 ", e_new, ms_new,
                        tf / (ms_new * 1e-3), ms_old, ms_old / ms_new, e_new > 3 * e_old + 2e-3 ? "  <-- ERROR HIGH" : "");
            if (e_new > 3 * e_old + 2e-3 && x16) ++bad;
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        cudaFree(dq); cudaFree(dsc); cudaFree(dx); cudaFree(dy_old); cudaFree(dy_new); cudaFree(dscr);
    }
    std::printf("pptest %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
#else
static int cmd_pptest() { std::printf("pptest: CUDA only\n"); return 2; }
#endif
