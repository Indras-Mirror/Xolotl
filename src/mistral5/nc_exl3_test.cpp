// nc_exl3_test.cpp - the EXL3 routed-expert lanes on real sidecar blobs: GPU lane (nc_exl3_experts_gpu) and CPU lane
// (CpuMxfp4Pool::run_groups with ExpertFmt::EXL3 groups), each writing out[T][latent].  The python side
// (~/v41-work/m5nano/exl3test/mk_test.py) made the sidecar, x and the reference from the decoded weights.
//   xolotl-mistral-exl3-test DIR [latent hidden clamp n_blocks n_experts]   (DIR: experts.exl3, exl3_experts.txt, x.f32,
//   groups.txt "block expert tok:wt ..."; writes gpu.f32, cpu.f32)
#include "nc_exl3.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_abl.hpp"
#include <cmath>
#include <random>

#include <cstdio>
#include <cstring>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::nemochonk;

static uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s DIR [latent hidden clamp n_blocks n_experts]\n", argv[0]); return 2; }
    const std::string dir = argv[1];
    const int L = argc > 2 ? std::atoi(argv[2]) : 768, I = argc > 3 ? std::atoi(argv[3]) : 4096;
    const float clamp = argc > 4 ? (float) std::atof(argv[4]) : 16.0f;
    const int NB = argc > 5 ? std::atoi(argv[5]) : 29, NE = argc > 6 ? std::atoi(argv[6]) : 512;
    NcExl3Sidecar sc;
    std::string err;
    if (!sc.load(dir, NB, NE, L, I, err)) { std::fprintf(stderr, "FAIL load: %s\n", err.c_str()); return 1; }
    std::vector<float> x;
    {
        std::ifstream f(dir + "/x.f32", std::ios::binary | std::ios::ate);
        const size_t n = (size_t) f.tellg() / 4;
        x.resize(n);
        f.seekg(0);
        f.read((char*) x.data(), (std::streamsize) (n * 4));
    }
    const int T = (int) (x.size() / L);
    struct G { int b, e; std::vector<std::pair<int, float>> tw; };
    std::vector<G> gs;
    {
        std::ifstream f(dir + "/groups.txt");
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            std::istringstream is(line);
            G g;
            is >> g.b >> g.e;
            std::string tok;
            while (is >> tok) {
                const size_t c = tok.find(':');
                g.tw.push_back({std::atoi(tok.substr(0, c).c_str()), (float) std::atof(tok.substr(c + 1).c_str())});
            }
            gs.push_back(g);
        }
    }
    // host blobs + device blobs
    std::map<std::pair<int, int>, std::vector<uint8_t>> host;
    std::map<std::pair<int, int>, uint8_t*> devb;
    for (const auto& g : gs) {
        const NcExl3Expert* m = sc.find(g.b, g.e);
        if (!m) { std::fprintf(stderr, "FAIL: block %d expert %d not in the sidecar\n", g.b, g.e); return 1; }
        auto& h = host[{g.b, g.e}];
        if (!h.empty()) continue;
        h.resize(m->bytes);
        if (!sc.read_blob(*m, h.data(), err)) { std::fprintf(stderr, "FAIL read: %s\n", err.c_str()); return 1; }
        uint8_t* d = nullptr;
        cudaMalloc(&d, m->bytes);
        cudaMemcpy(d, h.data(), m->bytes, cudaMemcpyHostToDevice);
        devb[{g.b, g.e}] = d;
    }
    // GPU lane
    std::vector<uint16_t> xb(x.size());
    for (size_t i = 0; i < x.size(); ++i) xb[i] = f2bf(x[i]);
    __nv_bfloat16* d_x = nullptr;
    float* d_out = nullptr;
    cudaMalloc(&d_x, xb.size() * 2);
    cudaMalloc(&d_out, (size_t) T * L * 4);
    cudaMemcpy(d_x, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, (size_t) T * L * 4);
    std::vector<NcExl3GpuGroup> gg;
    for (const auto& g : gs) {
        for (size_t i = 0; i < g.tw.size(); i += 8) {
            NcExl3GpuGroup G;
            G.blob = devb[{g.b, g.e}];
            G.meta = sc.find(g.b, g.e);
            G.count = (int) std::min<size_t>(8, g.tw.size() - i);
            for (int j = 0; j < G.count; ++j) { G.tok[j] = g.tw[i + j].first; G.wt[j] = g.tw[i + j].second; }
            gg.push_back(G);
        }
    }
    NcExl3GpuScratch s;
    cudaStream_t st;
    cudaStreamCreate(&st);
    if (!nc_exl3_experts_gpu(gg.data(), (int) gg.size(), d_x, d_out, L, I, clamp, s, st, err)) {
        std::fprintf(stderr, "FAIL gpu: %s\n", err.c_str());
        return 1;
    }
    cudaStreamSynchronize(st);
    std::vector<float> og((size_t) T * L);
    cudaMemcpy(og.data(), d_out, og.size() * 4, cudaMemcpyDeviceToHost);
    if (cudaGetLastError() != cudaSuccess) { std::fprintf(stderr, "FAIL cuda\n"); return 1; }
    std::ofstream(dir + "/gpu.f32", std::ios::binary).write((const char*) og.data(), (std::streamsize) (og.size() * 4));
    // the prompt path: every group as one rows job (decode once + cuBLAS)
    {
        cublasHandle_t cb;
        cublasCreate(&cb);
        std::vector<NcExl3RowsJob> rj;
        std::vector<int32_t> rt;
        std::vector<float> rw;
        for (const auto& g : gs) {
            NcExl3RowsJob J;
            J.blob = devb[{g.b, g.e}];
            J.meta = sc.find(g.b, g.e);
            J.row0 = (int) rt.size();
            J.rows = (int) g.tw.size();
            for (const auto& tw : g.tw) { rt.push_back(tw.first); rw.push_back(tw.second); }
            rj.push_back(J);
        }
        cudaMemset(d_out, 0, (size_t) T * L * 4);
        if (!nc_exl3_experts_rows(rj.data(), (int) rj.size(), rt.data(), rw.data(), (int) rt.size(), d_x, d_out, L, I, clamp, cb,
                                  s, st, err)) {
            std::fprintf(stderr, "FAIL rows: %s\n", err.c_str());
            return 1;
        }
        cudaStreamSynchronize(st);
        std::vector<float> orr((size_t) T * L);
        cudaMemcpy(orr.data(), d_out, orr.size() * 4, cudaMemcpyDeviceToHost);
        std::ofstream(dir + "/rows.f32", std::ios::binary).write((const char*) orr.data(), (std::streamsize) (orr.size() * 4));
    }
    // CPU lane through the real pool (bf16-rounded latents, as the engine hands them over)
    std::vector<float> xr(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        uint32_t u = (uint32_t) f2bf(x[i]) << 16;
        std::memcpy(&xr[i], &u, 4);
    }
    std::vector<CpuExpertGroup> cg;
    for (const auto& g : gs) {
        for (size_t i = 0; i < g.tw.size(); i += 8) {
            CpuExpertGroup c;
            c.fmt = ExpertFmt::EXL3;
            c.w1_packed = host[{g.b, g.e}].data();
            c.exl3 = sc.find(g.b, g.e);
            c.count = (int) std::min<size_t>(8, g.tw.size() - i);
            for (int j = 0; j < c.count; ++j) { c.token_idx[j] = g.tw[i + j].first; c.weight[j] = g.tw[i + j].second; }
            cg.push_back(c);
        }
    }
    std::vector<float> oc((size_t) T * L, 0.0f);
    {
        CpuMxfp4Pool pool(4);
        pool.run_groups(cg.data(), (int) cg.size(), xr.data(), oc.data(), T, L, I, clamp);
    }
    std::ofstream(dir + "/cpu.f32", std::ios::binary).write((const char*) oc.data(), (std::streamsize) (oc.size() * 4));
    // abl projection: Q (H x 2, orthonormal columns), s = 1 -> Q^T y' ~ 0 and y' - y in span(Q)
    {
        const int H = 4096, K = 2, TT = 3;
        std::mt19937 rng(5);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> q((size_t) H * K), y((size_t) TT * H);
        for (auto& v : q) v = nd(rng);
        for (auto& v : y) v = nd(rng);
        for (int j = 0; j < K; ++j) {   // Gram-Schmidt on the columns
            for (int i = 0; i < j; ++i) {
                double d = 0;
                for (int h = 0; h < H; ++h) d += q[(size_t) h * K + j] * q[(size_t) h * K + i];
                for (int h = 0; h < H; ++h) q[(size_t) h * K + j] -= (float) d * q[(size_t) h * K + i];
            }
            double n = 0;
            for (int h = 0; h < H; ++h) n += (double) q[(size_t) h * K + j] * q[(size_t) h * K + j];
            for (int h = 0; h < H; ++h) q[(size_t) h * K + j] /= (float) std::sqrt(n);
        }
        std::vector<uint16_t> yb(y.size());
        for (size_t i = 0; i < y.size(); ++i) { yb[i] = f2bf(y[i]); uint32_t u = (uint32_t) yb[i] << 16; std::memcpy(&y[i], &u, 4); }
        float* dq; __nv_bfloat16* dy;
        cudaMalloc(&dq, q.size() * 4); cudaMalloc(&dy, yb.size() * 2);
        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dy, yb.data(), yb.size() * 2, cudaMemcpyHostToDevice);
        nc_abl_proj_bf16(dy, TT, H, dq, K, 1.0f, st);
        cudaStreamSynchronize(st);
        std::vector<uint16_t> ob(yb.size());
        cudaMemcpy(ob.data(), dy, ob.size() * 2, cudaMemcpyDeviceToHost);
        double worst = 0, ynorm = 0;
        for (int t = 0; t < TT; ++t)
            for (int j = 0; j < K; ++j) {
                double c = 0, c0 = 0;
                for (int h = 0; h < H; ++h) {
                    uint32_t u = (uint32_t) ob[(size_t) t * H + h] << 16; float v; std::memcpy(&v, &u, 4);
                    c += v * q[(size_t) h * K + j];
                    c0 += y[(size_t) t * H + h] * q[(size_t) h * K + j];
                }
                worst = std::max(worst, std::fabs(c));
                ynorm = std::max(ynorm, std::fabs(c0));
            }
        std::printf("ABL proj: max |Q^T y| before %.3f after %.4f %s\n", ynorm, worst, worst < 0.05 * ynorm + 0.05 ? "PASS" : "FAIL");
    }
    std::printf("OK T %d groups %zu (gpu %zu): wrote gpu.f32 cpu.f32\n", T, gs.size(), gg.size());
    // NC_EXL3_BENCH=1: CPU lane speed, EXL3 vs MXFP4 (mx_e0.bin = block 0 expert 0's MXFP4 bytes, w1 p|s w2 p|s), weights
    // cycled over 96 copies (~300 MB, out of L3) as decode reads them from DRAM; 10 experts x cnt tokens per call
    if (std::getenv("NC_EXL3_BENCH")) {
        const int NCOPY = 96, thr = nc_auto_cpu_threads();
        CpuMxfp4Pool pool(thr);
        std::vector<float> acc((size_t) T * L);
        auto bench = [&](const char* name, ExpertFmt fmt, const std::vector<std::vector<uint8_t>>& copies, const NcExl3Expert* meta,
                         size_t w1p, size_t w1s, size_t w2p, int cnt) {
            std::vector<CpuExpertGroup> gs2(10);
            int ci = 0;
            auto t0 = std::chrono::steady_clock::now();
            const int iters = 60;
            for (int it = 0; it < iters; ++it) {
                for (auto& c : gs2) {
                    const uint8_t* b = copies[(size_t) (ci++ % NCOPY)].data();
                    c = CpuExpertGroup{};
                    c.fmt = fmt;
                    c.exl3 = meta;
                    c.w1_packed = b;
                    if (fmt == ExpertFmt::MXFP4) { c.w1_scale = b + w1p; c.w2_packed = b + w1p + w1s; c.w2_scale = b + w1p + w1s + w2p; }
                    c.count = cnt;
                    for (int j = 0; j < cnt; ++j) { c.token_idx[j] = j % T; c.weight[j] = 0.1f; }
                }
                pool.run_groups(gs2.data(), 10, xr.data(), acc.data(), T, L, I, clamp);
            }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
            std::printf("BENCH %-10s cnt %d: %8.1f us / 10 experts (%6.1f us each), %d threads\n", name, cnt, us, us / 10, thr);
        };
        std::vector<uint8_t> mx;
        {
            std::ifstream f(dir + "/mx_e0.bin", std::ios::binary | std::ios::ate);
            mx.resize((size_t) f.tellg());
            f.seekg(0);
            f.read((char*) mx.data(), (std::streamsize) mx.size());
        }
        std::vector<std::vector<uint8_t>> mxc(NCOPY, mx);
        for (int cnt : {1, 4}) bench("mxfp4", ExpertFmt::MXFP4, mxc, nullptr, (size_t) I * L / 2, (size_t) I * L / 32, (size_t) I * L / 2, cnt);
        for (const auto& g : gs) {
            const NcExl3Expert* m = sc.find(g.b, g.e);
            std::vector<std::vector<uint8_t>> xc(NCOPY, host[{g.b, g.e}]);
            char nm[32];
            std::snprintf(nm, sizeof nm, "x3 k2 %d/%d", m->w1.k2, m->w2.k2);
            for (int cnt : {1, 4}) bench(nm, ExpertFmt::EXL3, xc, m, 0, 0, 0, cnt);
        }
    }
    return 0;
}
