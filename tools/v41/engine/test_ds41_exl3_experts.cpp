// test_ds41_exl3_experts <sidecar dir> <ref dir> <n_embd> <n_ff> [swiglu_limit] - G2 of the STRATA_EXL3 overlay
// (slice ds41-exl3-s4a): the engine's routed-expert trellis kernel (kernels/exl3.hpp expert_grouped) on each fixture
// expert's blob vs the fixture's reference output.
//
// The fixture (slice ds41-exl3-fixture) writes, per converted expert E: ref/expert_0EE_x.f32.npy  [rows, n_embd]
// (the expert's inputs), expert_0EE_y_unit.f32.npy [rows, n_embd] (the unweighted expert output, DS4 SwiGLU clamp)
// and expert_0EE_g.f32.npy [rows, 1] (the router weight; y = y_unit * g).  This tool runs every row of x through
// expert_grouped exactly as the tier's decode/verify launch does (one group = the expert, one entry per row) and
// compares to y_unit: relative L1, gate <= 2e-3 (S4a G2).  Exit 0 = every expert passed.
#include "ds41_moe.hpp"
#include "strata/core/exl3_ref.hpp"
#include "strata/kernels/exl3.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace gk = strata::kernels::exl3;
using namespace strata::v41;

namespace {

struct Npy {
    std::vector<int64_t> shape;
    std::vector<float> f32;
};

bool load_npy(const std::string& path, Npy& n, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    char magic[8] = {};
    f.read(magic, 6);
    if (std::memcmp(magic, "\x93NUMPY", 6) != 0) { err = path + ": not a .npy"; return false; }
    uint8_t ver[2];
    f.read((char*) ver, 2);
    uint32_t hlen = 0;
    if (ver[0] == 1) { uint16_t h = 0; f.read((char*) &h, 2); hlen = h; }
    else { f.read((char*) &hlen, 4); }
    std::string hdr(hlen, '\0');
    f.read(&hdr[0], hlen);
    if (hdr.find("'<f4'") == std::string::npos || hdr.find("'fortran_order': False") == std::string::npos) {
        err = path + ": expected little-endian f32, C order";
        return false;
    }
    const size_t a = hdr.find('('), b = hdr.find(')');
    if (a == std::string::npos || b == std::string::npos) { err = path + ": no shape"; return false; }
    int64_t total = 1;
    for (size_t i = a + 1; i < b;) {
        while (i < b && (hdr[i] == ' ' || hdr[i] == ',')) ++i;
        if (i >= b) break;
        const int64_t v = std::atoll(hdr.c_str() + i);
        n.shape.push_back(v);
        total *= v;
        while (i < b && (hdr[i] == '-' || (hdr[i] >= '0' && hdr[i] <= '9'))) ++i;
    }
    n.f32.resize((size_t) total);
    f.read((char*) n.f32.data(), (std::streamsize) (total * 4));
    if ((size_t) f.gcount() != (size_t) (total * 4)) { err = path + ": short data"; return false; }
    return true;
}

#define CKD(x, what) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s: %s\n", what, cudaGetErrorString(e_)); return 1; } } while (0)

namespace ref = strata::core::exl3;

/// The three pointers of one record in a converter blob (header 16 B, suh f16[k], svh f16[n], trellis).
struct RecView { const uint16_t *suh = nullptr, *svh = nullptr, *tr = nullptr; int k = 0, n = 0, k2 = 0; };

RecView rec_view(const std::vector<uint8_t>& blob, size_t at, int k, int n) {
    RecView r;
    r.k = k;
    r.n = n;
    const uint8_t* p = blob.data() + at;
    const uint16_t* u = (const uint16_t*) (p + 16);
    r.suh = u;
    r.svh = u + k;
    r.tr = r.svh + n;
    std::memcpy(&r.k2, p + 4, 2);
    return r;
}

/// The DECODED expert (what the engine's expert_grouped computes) from the records, via the host oracle: gate/up on
/// fp16 x, clamped SwiGLU, down.  y_unit in the fixture is the ORIGINAL (unquantized) expert, so it is only a
/// cross-check of the quantization error, not of the kernel.
void oracle_expert(const RecView& g, const RecView& u, const RecView& d, const std::vector<float>& x, int64_t rows,
                   int64_t D, int64_t FF, float lim, std::vector<float>& y) {
    std::vector<uint16_t> xh((size_t) rows * D);
    for (size_t i = 0; i < xh.size(); ++i) xh[i] = ref::double_to_f16((double) x[i]);
    std::vector<uint16_t> gh((size_t) rows * FF), uh((size_t) rows * FF);
    ref::linear_forward(g.tr, g.suh, g.svh, (int) D, (int) FF, g.k2 / 2.0, ref::Codebook::Mul1, xh.data(), (int) rows, gh.data());
    ref::linear_forward(u.tr, u.suh, u.svh, (int) D, (int) FF, u.k2 / 2.0, ref::Codebook::Mul1, xh.data(), (int) rows, uh.data());
    std::vector<uint16_t> hh((size_t) rows * FF);
    for (size_t i = 0; i < hh.size(); ++i) {
        float gv = (float) ref::f16_to_double(gh[i]), uv = (float) ref::f16_to_double(uh[i]);
        gv = std::min(gv, lim);
        uv = std::max(-lim, std::min(uv, lim));
        const float hv = gv / (1.0f + std::exp(-gv)) * uv;
        hh[i] = ref::double_to_f16((double) hv);
    }
    std::vector<uint16_t> yh((size_t) rows * D);
    ref::linear_forward(d.tr, d.suh, d.svh, (int) FF, (int) D, d.k2 / 2.0, ref::Codebook::Mul1, hh.data(), (int) rows, yh.data());
    y.resize((size_t) rows * D);
    for (size_t i = 0; i < y.size(); ++i) y[i] = (float) ref::f16_to_double(yh[i]);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5 || argc > 6) {
        std::fprintf(stderr, "usage: %s <sidecar dir> <ref dir> <n_embd> <n_ff> [swiglu_limit]\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1], ref = argv[2];
    const int64_t D = std::atoll(argv[3]), FF = std::atoll(argv[4]);
    const float limit = argc == 6 ? (float) std::atof(argv[5]) : 10.0f;
    std::vector<Ds41Exl3Ent> ents;
    std::string err;
    // one layer's worth of shapes is all the parser needs (a sidecar may cover just one layer)
    int64_t max_layer = 0;
    {
        std::ifstream tf(dir + "/exl3_experts.txt");
        std::string line;
        while (std::getline(tf, line)) {
            if (line.empty() || line[0] == '#') continue;
            max_layer = std::max<int64_t>(max_layer, std::atoll(line.c_str()));
        }
    }
    if (!ds41_exl3_parse(dir, max_layer + 1, 1 << 20, D, FF, ents, err)) {
        std::fprintf(stderr, "FAIL: %s\n", err.c_str());
        return 1;
    }
    std::ifstream blobf(dir + "/experts.exl3", std::ios::binary);
    if (!blobf) { std::fprintf(stderr, "cannot open %s/experts.exl3\n", dir.c_str()); return 2; }
    int tested = 0, failed = 0;
    for (const Ds41Exl3Ent& e : ents) {
        char base[64], path[1024];
        std::snprintf(base, sizeof base, "expert_%03lld", (long long) e.expert);
        Npy x, yu;
        std::snprintf(path, sizeof path, "%s/%s_x.f32.npy", ref.c_str(), base);
        if (!load_npy(path, x, err)) { std::printf("  %s: no ref (%s) - skipped\n", base, err.c_str()); continue; }
        std::snprintf(path, sizeof path, "%s/%s_y_unit.f32.npy", ref.c_str(), base);
        if (!load_npy(path, yu, err)) { std::fprintf(stderr, "FAIL: %s\n", err.c_str()); return 1; }
        const int64_t rows = (int64_t) x.shape[0];
        if ((int64_t) x.shape.size() < 2 || x.shape[1] != D || rows <= 0 || (int64_t) yu.f32.size() != rows * D) {
            std::fprintf(stderr, "FAIL: %s: x shape / y_unit size disagrees with D=%lld\n", base, (long long) D);
            return 1;
        }
        std::vector<uint8_t> blob((size_t) e.bytes);
        blobf.clear();
        blobf.seekg((std::streamoff) e.off);
        blobf.read((char*) blob.data(), (std::streamsize) blob.size());
        if ((size_t) blobf.gcount() != blob.size()) { std::fprintf(stderr, "FAIL: short blob read for %s\n", base); return 1; }
        uint8_t* d_blob = nullptr;
        float *d_x = nullptr, *d_y = nullptr, *d_s = nullptr;
        int32_t *d_start = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_ng = nullptr;
        unsigned long long* d_ptr = nullptr;
        const size_t sf = gk::expert_scratch_floats(rows, (int) D, (int) FF);
        CKD(cudaMalloc(&d_blob, blob.size()), "blob");
        CKD(cudaMalloc(&d_x, (size_t) rows * D * 4), "x");
        CKD(cudaMalloc(&d_y, (size_t) rows * D * 4), "y");
        CKD(cudaMalloc(&d_s, sf * 4), "scratch");
        CKD(cudaMalloc(&d_ptr, sizeof(unsigned long long)), "ptr");
        CKD(cudaMalloc(&d_start, 2 * sizeof(int32_t)), "start");
        CKD(cudaMalloc(&d_ng, sizeof(int32_t)), "ng");
        CKD(cudaMalloc(&d_dst, (size_t) rows * sizeof(int32_t)), "dst");
        CKD(cudaMalloc(&d_tok, (size_t) rows * sizeof(int32_t)), "tok");
        std::vector<int32_t> start = {0, (int32_t) rows}, dst((size_t) rows), tok((size_t) rows);
        for (int64_t i = 0; i < rows; ++i) { dst[(size_t) i] = (int32_t) i; tok[(size_t) i] = (int32_t) i; }
        const int32_t one = 1;
        CKD(cudaMemcpy(d_blob, blob.data(), blob.size(), cudaMemcpyHostToDevice), "blob h2d");
        CKD(cudaMemcpy(d_x, x.f32.data(), (size_t) rows * D * 4, cudaMemcpyHostToDevice), "x h2d");
        CKD(cudaMemcpy(d_ptr, &d_blob, sizeof d_blob, cudaMemcpyHostToDevice), "ptr h2d");
        CKD(cudaMemcpy(d_start, start.data(), sizeof(int32_t) * 2, cudaMemcpyHostToDevice), "start h2d");
        CKD(cudaMemcpy(d_ng, &one, sizeof one, cudaMemcpyHostToDevice), "ng h2d");
        CKD(cudaMemcpy(d_dst, dst.data(), (size_t) rows * sizeof(int32_t), cudaMemcpyHostToDevice), "dst h2d");
        CKD(cudaMemcpy(d_tok, tok.data(), (size_t) rows * sizeof(int32_t), cudaMemcpyHostToDevice), "tok h2d");
        CKD(gk::expert_grouped(d_ptr, d_start, d_ng, d_dst, d_tok, 1, rows, d_x, (long long) D, (int) D, (int) FF,
                               d_s, d_y, 0, limit), "expert_grouped");
        CKD(cudaDeviceSynchronize(), "sync");
        std::vector<float> got((size_t) rows * D);
        CKD(cudaMemcpy(got.data(), d_y, (size_t) rows * D * 4, cudaMemcpyDeviceToHost), "y d2h");
        // the reconstruct reference (the decoded records through the host oracle), then the info-only distance to the
        // fixture's y_unit (the ORIGINAL expert: that difference is the quantization error, ~the probe's numbers)
        const RecView rg = rec_view(blob, 0, D, FF);
        const RecView ru = rec_view(blob, e.rec_g, D, FF);
        const RecView rd = rec_view(blob, 2 * e.rec_g, FF, D);
        std::vector<float> y_or;
        oracle_expert(rg, ru, rd, x.f32, rows, D, FF, limit, y_or);
        double num = 0, den = 0, mx = 0, inum = 0, iden = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double d = std::fabs((double) got[i] - (double) y_or[i]);
            num += d;
            den += std::fabs((double) y_or[i]);
            mx = std::max(mx, d);
            inum += std::fabs((double) got[i] - (double) yu.f32[i]);
            iden += std::fabs((double) yu.f32[i]);
        }
        const double rel = den > 0 ? num / den : (num > 0 ? 1.0 : 0.0);
        const double rel_orig = iden > 0 ? inum / iden : 0.0;
        // S4c: the CPU lane (ds41_exl3_cpu_experts, one item per row) vs the same reconstruct reference
        static strata::kernels::cpu::ExpertPool pool;
        std::vector<float> cpu_y((size_t) rows * D);
        std::vector<const uint8_t*> cb((size_t) rows, blob.data());
        std::vector<const float*> cx((size_t) rows);
        std::vector<float*> co((size_t) rows);
        for (int64_t i = 0; i < rows; ++i) { cx[(size_t) i] = x.f32.data() + i * D; co[(size_t) i] = cpu_y.data() + i * D; }
        const bool cpu_ran = strata::v41::ds41_exl3_cpu_experts(pool, (int) rows, cb.data(), cx.data(), co.data(), (int) D,
                                                                (int) FF, limit);
        if (std::getenv("STRATA_EXL3_CPU_BENCH")) {   // one decode item (one token) on the whole pool, ms per expert
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 20; ++it)
                strata::v41::ds41_exl3_cpu_experts(pool, 1, cb.data(), cx.data(), co.data(), (int) D, (int) FF, limit);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20;
            std::printf("  expert %lld CPU lane bench: %.3f ms per expert-token (%d pool workers)\n", (long long) e.expert, ms,
                        pool.workers());
        }
        double cn = 0;
        for (size_t i = 0; i < cpu_y.size(); ++i) cn += std::fabs((double) cpu_y[i] - (double) y_or[i]);
        const double crel = den > 0 ? cn / den : 1.0;
        const bool ok = rel <= 2e-3 && cpu_ran && crel <= 2e-3;
        std::printf("  expert %lld CPU lane: rel L1 vs reconstruct %.3e%s\n", (long long) e.expert, crel,
                    cpu_ran ? "" : " (REFUSED the blob)");
        if (const char* gd = std::getenv("STRATA_EXL3_G2_DUMP")) {   // the engine's rows, for an external diff
            std::snprintf(path, sizeof path, "%s/expert_%03lld_engine.f32", gd, (long long) e.expert);
            std::FILE* gf = std::fopen(path, "wb");
            if (gf) { std::fwrite(got.data(), 4, got.size(), gf); std::fclose(gf); }
        }
        ++tested;
        if (!ok) ++failed;
        std::printf("  expert %lld (k2 %d/%d, %lld rows): rel L1 vs reconstruct %.3e max |d| %.3e  %s | vs original %.3e\n",
                    (long long) e.expert, e.k2_gu, e.k2_dn, (long long) rows, rel, mx, ok ? "PASS" : "FAIL", rel_orig);
        cudaFree(d_blob); cudaFree(d_x); cudaFree(d_y); cudaFree(d_s); cudaFree(d_ptr); cudaFree(d_start);
        cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    }
    if (tested == 0) { std::fprintf(stderr, "FAIL: no fixture expert had a reference\n"); return 1; }
    std::printf("%s: %d expert(s) tested, %d failed (swiglu_limit %.1f, gate rel L1 <= 2e-3)\n",
                failed == 0 ? "PASS" : "FAIL", tested, failed, limit);
    return failed == 0 ? 0 : 1;
}
