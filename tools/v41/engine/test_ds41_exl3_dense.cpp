// test_ds41_exl3_dense - gate for ds41_exl3_dense (STRATA_DENSE_EXL3): the EXL3 dense op on the CUDA backend vs the host
// oracle (strata/core/exl3_ref, the same op's CPU path) on random records (any trellis bits are a valid encoding).
// Covers the grouped GEMV (T <= 32, 8 rows a launch, partial last block), the prompt path (T > 32: W_hat + cuBLAS GEMM,
// 512-row blocks) and groups (attn_output_a's 8 x 4096 -> 1024 layout, smaller here).  Exit 0 = PASS, 77 = no GPU.
//   test_ds41_exl3_dense [--big]   (--big adds the real DS4.1 shapes: q_b 1280 -> 32768, wo_a 8 x 4096 -> 1024)
#include "ds41_exl3_dense.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "strata/kernels/exl3.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static uint16_t f2h(float f) {   // float -> IEEE half (round to nearest), normal range only (test values)
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u; int e = (int) ((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffffu;
    if (e <= 0) return (uint16_t) s;
    m += 0x1000u; if (m & 0x800000u) { m = 0; ++e; }
    return (uint16_t) (s | ((uint32_t) e << 10) | (m >> 13));
}

struct Case { int k, n, k2, cb, groups; };

static std::vector<uint8_t> make_records(const Case & c, std::mt19937 & rng) {
    const size_t rb = strata::kernels::exl3::record_bytes(c.k, c.n, c.k2);
    std::vector<uint8_t> out(rb * c.groups, 0);
    std::uniform_real_distribution<float> u(0.5f, 1.5f);
    for (int g = 0; g < c.groups; ++g) {
        uint8_t * r = out.data() + rb * g;
        std::memcpy(r, "EXL3", 4);
        const uint16_t k2 = (uint16_t) c.k2, cb = (uint16_t) c.cb; const uint32_t k = c.k, n = c.n;
        std::memcpy(r + 4, &k2, 2); std::memcpy(r + 6, &cb, 2); std::memcpy(r + 8, &k, 4); std::memcpy(r + 12, &n, 4);
        uint16_t * suh = (uint16_t *) (r + 16), * svh = suh + c.k, * tr = svh + c.n;
        for (int i = 0; i < c.k; ++i) suh[i] = f2h((rng() & 1 ? 1.f : -1.f) * u(rng) * 0.05f);
        for (int i = 0; i < c.n; ++i) svh[i] = f2h((rng() & 1 ? 1.f : -1.f) * u(rng));
        const size_t tw = (size_t) (c.k / 16) * (c.n / 16) * 8 * c.k2;
        for (size_t i = 0; i < tw; ++i) tr[i] = (uint16_t) rng();
    }
    return out;
}

// y = op(x) on backend `be` (x [k, T, G] random); returns y [n, T, G]
static std::vector<float> run(ggml_backend_t be, const Case & c, const std::string & dir, const std::vector<float> & x, int T) {
    Ds41Exl3Dense x3;
    std::string err;
    if (!x3.parse(dir, err)) { std::fprintf(stderr, "parse: %s\n", err.c_str()); std::exit(1); }
    Ds41Exl3Mat & m = x3.mats.begin()->second;
    ggml_init_params wp = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * wc = ggml_init(wp);
    m.blob = ggml_new_tensor_1d(wc, GGML_TYPE_I8, (int64_t) m.bytes);
    ggml_tensor * xt = ggml_new_tensor_3d(wc, GGML_TYPE_F32, c.k, T, c.groups);
    ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors_from_buft(wc, ggml_backend_get_default_buffer_type(be));
    if (!x3.upload(err)) { std::fprintf(stderr, "upload: %s\n", err.c_str()); std::exit(1); }
    ggml_backend_tensor_set(xt, x.data(), 0, x.size() * 4);
    if (!ggml_backend_is_cpu(be) && !ds41_exl3_dense_init(x3, 0, err)) { std::fprintf(stderr, "init: %s\n", err.c_str()); std::exit(1); }
    ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * gc = ggml_init(gp);
    ggml_tensor * y = ds41_exl3_mm(gc, m, xt);
    ggml_cgraph * gf = ggml_new_graph(gc);
    ggml_build_forward_expand(gf, y);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    ggml_gallocr_alloc_graph(ga, gf);
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { std::fprintf(stderr, "compute failed\n"); std::exit(1); }
    std::vector<float> out((size_t) c.n * T * c.groups);
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * 4);
    ggml_gallocr_free(ga); ggml_free(gc); ggml_backend_buffer_free(wb); ggml_free(wc);
    return out;
}

int main(int argc, char ** argv) {
    const bool big = argc > 1 && std::strcmp(argv[1], "--big") == 0;
    ggml_backend_t gpu = ggml_backend_cuda_init(0);
    if (!gpu) { std::fprintf(stderr, "no CUDA device\n"); return 77; }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 8);
    std::vector<Case> cases = { {256, 384, 10, 2, 1}, {512, 256, 3, 2, 2}, {384, 512, 12, 2, 1}, {256, 256, 16, 2, 3} };
    if (big) { cases.push_back({1280, 32768, 10, 2, 1}); cases.push_back({4096, 1024, 10, 2, 8}); }
    std::vector<int> Ts = { 1, 5, 8, 13, 32, 40, 600 };
    std::mt19937 rng(1234);
    const std::string dir = "/tmp/test_ds41_exl3_dense";
    std::system(("mkdir -p " + dir).c_str());
    int bad = 0;
    for (const Case & c : cases) {
        const std::vector<uint8_t> rec = make_records(c, rng);
        { std::ofstream f(dir + "/dense.exl3", std::ios::binary); f.write((const char *) rec.data(), (std::streamsize) rec.size()); }
        { std::ofstream f(dir + "/dense_exl3.txt"); f << "blk.0.test.weight 0 " << rec.size() << " " << c.groups << "\n"; }
        for (int T : Ts) {
            if (big && c.n > 8192 && T > 40) continue;   // the oracle is slow at that size
            std::vector<float> x((size_t) c.k * T * c.groups);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (float & v : x) v = nd(rng);
            const std::vector<float> yg = run(gpu, c, dir, x, T), yc = run(cpu, c, dir, x, T);
            double num = 0, den = 0, mx = 0;
            for (size_t i = 0; i < yg.size(); ++i) {
                const double d = (double) yg[i] - yc[i];
                num += d * d; den += (double) yc[i] * yc[i]; mx = std::max(mx, std::fabs(d));
            }
            const double rel = std::sqrt(num / std::max(den, 1e-30));
            // the oracle rounds x, W_hat and y to fp16; the GPU keeps fp32 outside the fp16 GEMM / MMA: ~1e-3 rel
            const bool ok = std::isfinite(rel) && rel < 5e-3;
            bad += !ok;
            std::printf("k %5d n %5d K %4.1f G %d T %4d: rel %.2e max %.3e %s\n", c.k, c.n, c.k2 / 2.0, c.groups, T, rel, mx,
                        ok ? "ok" : "FAIL");
        }
    }
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
