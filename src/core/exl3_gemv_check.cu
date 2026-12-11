// exl3_gemv_check <dump dir> - GPU EXL3 kernels vs the host oracle (strata/core/exl3_ref) on the M1 dumps:
//   decode_matrix bit-exact vs exllamav3's W_hat; grouped_linear (rows 1..8) rel L1 < 1e-3 vs exl3::linear_forward;
//   plus a timing of a grouped call shaped like one Qwen4 token's experts (8 x gate+up 2048->512).
#include "strata/core/exl3_ref.hpp"
#include "strata/kernels/exl3.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <dirent.h>
#include <fstream>
#include <string>
#include <vector>

namespace ref = strata::core::exl3;
namespace gk = strata::kernels::exl3;

static bool read_u16(const std::string& p, size_t n, std::vector<uint16_t>& v) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f || (size_t) f.tellg() != n * 2) { std::fprintf(stderr, "  bad file %s\n", p.c_str()); return false; }
    f.seekg(0); v.resize(n); return (bool) f.read((char*) v.data(), (std::streamsize) n * 2);
}
static std::string text(const std::string& p) { std::ifstream f(p); return std::string((std::istreambuf_iterator<char>(f)), {}); }
static double num(const std::string& t, const char* k) {
    size_t p = t.find(std::string("\"") + k + "\""); if (p == std::string::npos) return 0;
    p = t.find(':', p); return std::strtod(t.c_str() + p + 1, nullptr);
}
static std::string str(const std::string& t, const char* k) {
    size_t p = t.find(std::string("\"") + k + "\""); if (p == std::string::npos) return {};
    p = t.find('"', t.find(':', p)); return t.substr(p + 1, t.find('"', p + 1) - p - 1);
}
static double rel_l1(const uint16_t* a, const uint16_t* b, size_t n) {
    double x = 0, y = 0;
    for (size_t i = 0; i < n; ++i) { x += std::fabs(ref::f16_to_double(a[i]) - ref::f16_to_double(b[i])); y += std::fabs(ref::f16_to_double(b[i])); }
    return y > 0 ? x / y : 0;
}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); return false; } } while (0)

static bool one(const std::string& dir) {
    const std::string m = text(dir + "/manifest.json");
    if (m.empty()) return true;   // not a tensor dir
    const int k = (int) num(m, "k"), n = (int) num(m, "n"), tw = (int) num(m, "tile_u16");
    const double K = num(m, "K");
    const int k2 = (int) std::lround(2 * K);
    const std::string cbs = str(m, "codebook");
    const int cb = cbs == "mul1" ? 2 : cbs == "mcg" ? 1 : 0;
    std::vector<uint16_t> suh, svh, tr, wrot;
    if (!read_u16(dir + "/suh.f16.bin", k, suh) || !read_u16(dir + "/svh.f16.bin", n, svh) ||
        !read_u16(dir + "/trellis.u16.bin", (size_t) (k / 16) * (n / 16) * tw, tr) || !read_u16(dir + "/w_rot.f16.bin", (size_t) k * n, wrot))
        return false;
    std::printf("%-24s k=%d n=%d K=%.1f cb=%s\n", str(m, "name").c_str(), k, n, K, cbs.c_str());
    uint16_t *d_tr, *d_suh, *d_svh; __half *d_w, *d_x, *d_y; float* d_s; gk::Job* d_j;
    CK(cudaMalloc(&d_tr, tr.size() * 2)); CK(cudaMalloc(&d_suh, k * 2)); CK(cudaMalloc(&d_svh, n * 2));
    CK(cudaMalloc(&d_w, (size_t) k * n * 2));
    CK(cudaMemcpy(d_tr, tr.data(), tr.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_suh, suh.data(), k * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_svh, svh.data(), n * 2, cudaMemcpyHostToDevice));
    CK(gk::decode_matrix(d_tr, k, n, k2, cb, d_w, 0));
    std::vector<uint16_t> w((size_t) k * n);
    CK(cudaMemcpy(w.data(), d_w, w.size() * 2, cudaMemcpyDeviceToHost));
    size_t diff = 0; for (size_t i = 0; i < w.size(); ++i) diff += w[i] != wrot[i];
    std::printf("  decode : %s (%zu/%zu differ)\n", diff ? "FAIL" : "PASS", diff, w.size());
    bool ok = diff == 0;
    for (int rows : {1, 3, 8}) {
        std::vector<uint16_t> x((size_t) rows * k), y((size_t) rows * n), yr((size_t) rows * n);
        unsigned s = 12345u + rows;
        for (auto& v : x) { s = s * 1664525u + 1013904223u; v = ref::double_to_f16(((s >> 8) / 16777216.0 - 0.5) * 2.0); }
        ref::linear_forward(tr.data(), suh.data(), svh.data(), k, n, K, (ref::Codebook) cb, x.data(), rows, yr.data());
        CK(cudaMalloc(&d_x, x.size() * 2)); CK(cudaMalloc(&d_y, y.size() * 2));
        CK(cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
        gk::Job j; j.trellis = d_tr; j.suh = (const __half*) d_suh; j.svh = (const __half*) d_svh; j.x = d_x; j.y = d_y;
        j.k = k; j.n = n; j.k2 = k2; j.cb = cb; j.x_stride = k; j.y_stride = n;
        const size_t sf = gk::assign_scratch(&j, 1, rows);
        CK(cudaMalloc(&d_s, sf * 4)); CK(cudaMalloc(&d_j, sizeof j)); CK(cudaMemcpy(d_j, &j, sizeof j, cudaMemcpyHostToDevice));
        CK(gk::grouped_linear(&j, d_j, 1, rows, d_s, 0)); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(y.data(), d_y, y.size() * 2, cudaMemcpyDeviceToHost));
        const double e = rel_l1(y.data(), yr.data(), y.size());
        std::printf("  linear rows=%d: rel L1 %.3e %s\n", rows, e, e < 1e-3 ? "PASS" : "FAIL");
        ok = ok && e < 1e-3;
        cudaFree(d_x); cudaFree(d_y); cudaFree(d_s); cudaFree(d_j);
    }
    // timing: 16 jobs (8 experts x gate+up) of this matrix, rows 1 and 8
    if (k == 2048 && n == 512) {
        for (int rows : {1, 8}) {
            std::vector<gk::Job> js(16);
            CK(cudaMalloc(&d_x, (size_t) rows * k * 2)); CK(cudaMalloc(&d_y, (size_t) 16 * rows * n * 2)); cudaMemset(d_x, 0, (size_t) rows * k * 2);
            for (int i = 0; i < 16; ++i) { auto& j = js[i]; j.trellis = d_tr; j.suh = (const __half*) d_suh; j.svh = (const __half*) d_svh; j.x = d_x;
                j.y = d_y + (size_t) i * rows * n; j.k = k; j.n = n; j.k2 = k2; j.cb = cb; j.x_stride = k; j.y_stride = n; }
            const size_t sf = gk::assign_scratch(js.data(), 16, rows);
            CK(cudaMalloc(&d_s, sf * 4)); CK(cudaMalloc(&d_j, 16 * sizeof(gk::Job)));
            CK(cudaMemcpy(d_j, js.data(), 16 * sizeof(gk::Job), cudaMemcpyHostToDevice));
            for (int w = 0; w < 5; ++w) gk::grouped_linear(js.data(), d_j, 16, rows, d_s, 0);
            CK(cudaDeviceSynchronize());
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 200; ++it) gk::grouped_linear(js.data(), d_j, 16, rows, d_s, 0);
            CK(cudaDeviceSynchronize());
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200;
            std::printf("  timing 16 jobs rows=%d: %.1f us/call (%.1f GB/s trellis)\n", rows, us, 16.0 * tr.size() * 2 / us / 1e3);
            cudaFree(d_x); cudaFree(d_y); cudaFree(d_s); cudaFree(d_j);
        }
    }
    cudaFree(d_tr); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_w);
    return ok;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: exl3_gemv_check <dump dir>\n"); return 2; }
    DIR* d = opendir(argv[1]); if (!d) return 2;
    std::vector<std::string> subs; while (dirent* e = readdir(d)) if (e->d_name[0] != '.') subs.push_back(std::string(argv[1]) + "/" + e->d_name);
    closedir(d); std::sort(subs.begin(), subs.end());
    int pass = 0, total = 0;
    for (auto& s : subs) { if (text(s + "/manifest.json").empty()) continue; ++total; pass += one(s); }
    std::printf("%s: %d/%d tensors\n", pass == total ? "PASS" : "FAIL", pass, total);
    return pass == total ? 0 : 1;
}
