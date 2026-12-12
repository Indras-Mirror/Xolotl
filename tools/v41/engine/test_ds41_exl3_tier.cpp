// test_ds41_exl3_tier <model.gguf> <sidecar dir> [n_experts] - S4a dispatch check on the REAL tier (decode + verify).
//
// Opens the deepseek41 model through Ds41FileBlobs with STRATA_EXL3 (so the overlay's classes, spans and slots are
// the ones the engine uses), builds Ds41MoeTier with no VRAM cache and no RAM arena - every miss is a file-tier blob
// DMA'd to the card and run by the EXL3 kernel (the FILEG / launch_group site 2 path) - and calls the tier's two
// dispatch entry points for one layer:
//   run()              - the decode T=1 path (gpu_run, launch_group1)
//   run_multi_to_dev() - the verify window T=2 (gpu_run_n_ex, launch_group)
// Each output is compared with the weighted sum of the same experts through the host oracle (exl3_ref, the decoded
// records), the G2/G4 arithmetic gate: relative L1 <= 2e-3.
#include "ds41_moe.hpp"
#include "ds41_sys.hpp"
#include "strata/core/exl3_ref.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace ref = strata::core::exl3;
using namespace strata::v41;

namespace {

struct RecView { const uint16_t *suh = nullptr, *svh = nullptr, *tr = nullptr; int k = 0, n = 0, k2 = 0; };

RecView rec_view(const uint8_t* p, size_t at, int k, int n) {
    RecView r;
    r.k = k; r.n = n;
    const uint16_t* u = (const uint16_t*) (p + at + 16);
    r.suh = u; r.svh = u + k; r.tr = r.svh + n;
    uint16_t k2 = 0;
    std::memcpy(&k2, p + at + 4, 2);
    r.k2 = k2;
    return r;
}

void oracle_expert(const RecView& g, const RecView& u, const RecView& d, const std::vector<float>& x, int rows,
                   int D, int FF, float lim, std::vector<float>& y) {
    const size_t n = (size_t) rows * D;
    std::vector<uint16_t> xh(n);
    for (size_t i = 0; i < xh.size(); ++i) xh[i] = ref::double_to_f16((double) x[i]);
    std::vector<uint16_t> gh((size_t) rows * FF), uh((size_t) rows * FF), hh((size_t) rows * FF), yh(n);
    ref::linear_forward(g.tr, g.suh, g.svh, D, FF, g.k2 / 2.0, ref::Codebook::Mul1, xh.data(), rows, gh.data());
    ref::linear_forward(u.tr, u.suh, u.svh, D, FF, u.k2 / 2.0, ref::Codebook::Mul1, xh.data(), rows, uh.data());
    for (size_t i = 0; i < hh.size(); ++i) {
        float gv = (float) ref::f16_to_double(gh[i]), uv = (float) ref::f16_to_double(uh[i]);
        gv = std::min(gv, lim);
        uv = std::max(-lim, std::min(uv, lim));
        hh[i] = ref::double_to_f16((double) (gv / (1.0f + std::exp(-gv)) * uv));
    }
    ref::linear_forward(d.tr, d.suh, d.svh, FF, D, d.k2 / 2.0, ref::Codebook::Mul1, hh.data(), rows, yh.data());
    y.resize(n);
    for (size_t i = 0; i < y.size(); ++i) y[i] = (float) ref::f16_to_double(yh[i]);
}

double rel_l1(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { num += std::fabs((double) a[i] - b[i]); den += std::fabs((double) b[i]); }
    return den > 0 ? num / den : (num > 0 ? 1.0 : 0.0);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::fprintf(stderr, "usage: %s <model.gguf> <sidecar dir> [n_experts (default 6)]\n", argv[0]);
        return 2;
    }
    const std::string model = argv[1], side = argv[2];
    const int want = argc == 4 ? std::max(1, std::atoi(argv[3])) : 6;
    ds41_sys::setenv("STRATA_EXL3", side.c_str(), 1);
    std::string err;
    Ds41FileBlobs src(model);
    if (!src.open(err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    const Ds41MoeGeom& g = src.geom();
    if (!g.has_exl3()) { std::fprintf(stderr, "FAIL: the overlay produced no EXL3 class\n"); return 1; }
    const int64_t D = g.n_embd, FF = g.n_ff;
    // the first `want` EXL3 experts of layer 0, in class order mixed on purpose (one launch_group per class)
    std::vector<int32_t> ids;
    for (int64_t e = 0; e < g.n_experts && (int) ids.size() < want; ++e)
        if (g.exl3_class(g.cls(0, e))) ids.push_back((int32_t) e);
    if ((int) ids.size() < want) { std::fprintf(stderr, "FAIL: only %zu EXL3 experts in layer 0\n", ids.size()); return 1; }
    std::vector<float> w((size_t) want);
    for (int i = 0; i < want; ++i) w[(size_t) i] = 1.0f / (float) (i + 1);
    double ws = 0;
    for (float v : w) ws += v;
    for (float& v : w) v = (float) (v / ws);
    Ds41MoeConfig cfg;
    cfg.no_cache = true;
    cfg.arena_gib = 0;
    cfg.max_arena_gib = 0;
    cfg.pcie_frac = 0.0;
    cfg.tier_batch_pcie = 0.0;
    cfg.vram_lru = false;
    cfg.pf_b = 0.0;
    Ds41MoeTier tier;
    if (!tier.init(g, &src, cfg, err)) { std::fprintf(stderr, "tier init: %s\n", err.c_str()); return 1; }
    std::printf("tier up: %lld layers, %lld experts, %lld classes; decode/verify on L0 experts",
                (long long) g.n_layers, (long long) g.n_experts, (long long) g.n_classes());
    for (int32_t e : ids) std::printf(" %d(k2 %d/%d)", e, g.cls_k2_gu[(size_t) g.cls(0, e)], g.cls_k2_dn[(size_t) g.cls(0, e)]);
    std::printf("\n");

    // the oracle: every expert's decoded output for the same rows, weighted exactly as the tier's sum
    auto oracle_sum = [&](const std::vector<std::vector<float>>& xrows, std::vector<float>& out) {
        const int rows = (int) xrows.size();
        out.assign((size_t) rows * D, 0.0f);
        std::vector<uint8_t> blob;
        for (int j = 0; j < want; ++j) {
            blob.resize(src.expert_bytes(0, ids[(size_t) j]));
            src.read(0, ids[(size_t) j], blob.data());
            const int c = g.cls(0, ids[(size_t) j]);
            const size_t rg = ds41_exl3_record_bytes(D, FF, g.cls_k2_gu[(size_t) c]);
            const RecView vg = rec_view(blob.data(), 0, (int) D, (int) FF);
            const RecView vu = rec_view(blob.data(), rg, (int) D, (int) FF);
            const RecView vd = rec_view(blob.data(), 2 * rg, (int) FF, (int) D);
            std::vector<float> flat((size_t) rows * D), y;
            for (int r = 0; r < rows; ++r) std::memcpy(flat.data() + (size_t) r * D, xrows[(size_t) r].data(), (size_t) D * 4);
            oracle_expert(vg, vu, vd, flat, rows, (int) D, (int) FF, g.swiglu_limit, y);
            for (size_t i = 0; i < y.size(); ++i) out[i] += w[(size_t) j] * y[i];
        }
    };
    std::vector<float> x((size_t) D), x2((size_t) 2 * D);
    for (int64_t i = 0; i < D; ++i) x[(size_t) i] = (float) std::sin(0.01 * (double) (i + 1) * 7.0);
    for (int64_t i = 0; i < 2 * D; ++i) x2[(size_t) i] = (float) std::cos(0.013 * (double) (i + 3) * 5.0);
    std::vector<float> out((size_t) D, 0.0f), out_ref;
    if (!tier.run(0, ids.data(), w.data(), x.data(), out.data())) {
        std::fprintf(stderr, "FAIL: tier.run (decode T=1) refused/failed\n");
        return 1;
    }
    oracle_sum({x}, out_ref);
    const double r1 = rel_l1(out, out_ref);
    std::printf("decode T=1 (gpu_run -> launch_group1): rel L1 %.3e  %s\n", r1, r1 <= 2e-3 ? "PASS" : "FAIL");

    std::vector<float> vout((size_t) 2 * D, 0.0f), vref;
    void* d_out = nullptr;
    if (cudaMalloc(&d_out, (size_t) 2 * D * 4) != cudaSuccess) { std::fprintf(stderr, "cudaMalloc\n"); return 1; }
    // ids/w are per (token, k): both tokens route the same 6 experts (the tier reads ids[t*top_k + k])
    std::vector<int32_t> ids2((size_t) 2 * want);
    std::vector<float> w2((size_t) 2 * want);
    for (int t = 0; t < 2; ++t)
        for (int j = 0; j < want; ++j) { ids2[(size_t) (t * want + j)] = ids[(size_t) j]; w2[(size_t) (t * want + j)] = w[(size_t) j]; }
    if (!tier.run_multi_to_dev(0, 2, ids2.data(), w2.data(), x2.data(), d_out)) {
        std::fprintf(stderr, "FAIL: run_multi_to_dev (verify T=2) refused/failed\n");
        return 1;
    }
    if (cudaMemcpy(vout.data(), d_out, (size_t) 2 * D * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy d2h\n");
        return 1;
    }
    std::vector<float> xr0(x2.begin(), x2.begin() + D), xr1(x2.begin() + D, x2.end());
    oracle_sum({xr0, xr1}, vref);
    const double r2 = rel_l1(vout, vref);
    std::printf("verify T=2 (gpu_run_n_ex -> launch_group): rel L1 %.3e  %s\n", r2, r2 <= 2e-3 ? "PASS" : "FAIL");
    cudaFree(d_out);
    const bool ok = r1 <= 2e-3 && r2 <= 2e-3;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
