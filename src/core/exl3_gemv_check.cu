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
#include <tuple>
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
    if (gk::i8_ok(k, n, k2, cb)) {   // the int8 form: every value within 2.2 codebook steps of W_hat, next to no bias (Glimmer's prompt path)
        int8_t* d_w8; CK(cudaMalloc(&d_w8, (size_t) k * n));
        CK(gk::decode_matrix_i8(d_tr, k, n, k2, d_w8, 0, false)); CK(gk::decode_matrix(d_tr, k, n, k2, cb, d_w, 0, true));
        std::vector<int8_t> w8((size_t) k * n); std::vector<uint16_t> wt((size_t) k * n);
        CK(cudaMemcpy(w8.data(), d_w8, w8.size(), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(wt.data(), d_w, wt.size() * 2, cudaMemcpyDeviceToHost));
        cudaFree(d_w8);
        double worst = 0, sum = 0;
        for (size_t i = 0; i < w8.size(); ++i) { const double d = w8[i] * (double) gk::kI8Weight - ref::f16_to_double(wt[i]); worst = std::max(worst, std::fabs(d)); sum += d; }
        const double step = gk::kI8Weight / 4;
        const bool ok8 = worst < 2.2 * step && std::fabs(sum / w8.size()) < 0.35 * step;
        std::printf("  int8 weights: worst %.2f steps, mean %.3f steps%s\n", worst / step, sum / w8.size() / step, ok8 ? "" : "  FAIL");
        if (!ok8) return false;
    }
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
        {   // by-value jobs (graph-capture path): must equal the device-array path bit for bit
            std::vector<uint16_t> yv(y.size());
            CK(cudaMemset(d_y, 0, y.size() * 2));
            CK(gk::grouped_linear_v(&j, 1, rows, d_s, 0)); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(yv.data(), d_y, yv.size() * 2, cudaMemcpyDeviceToHost));
            size_t dv = 0; for (size_t i = 0; i < yv.size(); ++i) dv += yv[i] != y[i];
            std::printf("  linear_v rows=%d: %s (%zu differ)\n", rows, dv ? "FAIL" : "PASS", dv);
            ok = ok && dv == 0;
        }
        cudaFree(d_x); cudaFree(d_y); cudaFree(d_s); cudaFree(d_j);
    }
    if (k % 128 == 0 && n % 128 == 0) {   // effective_rows_q8_0 (DFlash2 head shim): y = W_eff x vs the linear
        std::vector<float> xf(k), yl(n);
        unsigned s = 777u;
        for (auto& v : xf) { s = s * 1664525u + 1013904223u; v = (float) (((s >> 8) / 16777216.0 - 0.5) * 2.0); }
        float *d_xf, *d_yl, *d_sc; uint8_t* d_q; __half* d_h;
        const int chunk = std::min(n, 4096);
        CK(cudaMalloc(&d_xf, k * 4)); CK(cudaMalloc(&d_yl, n * 4)); CK(cudaMalloc(&d_q, (size_t) n * (k / 32) * 34));
        CK(cudaMalloc(&d_h, (size_t) chunk * k * 2)); CK(cudaMalloc(&d_sc, (size_t) (k + n) * 4));
        CK(cudaMemcpy(d_xf, xf.data(), k * 4, cudaMemcpyHostToDevice));
        gk::Job j; j.trellis = d_tr; j.suh = (const __half*) d_suh; j.svh = (const __half*) d_svh; j.xf = d_xf; j.yf = d_yl;
        j.k = k; j.n = n; j.k2 = k2; j.cb = cb; j.x_stride = k; j.y_stride = n;
        gk::assign_scratch(&j, 1, 1);
        CK(gk::grouped_linear_v(&j, 1, 1, d_sc, 0));
        for (int n0 = 0; n0 < n; n0 += chunk)
            CK(gk::effective_rows_q8_0(d_tr, (const __half*) d_suh, (const __half*) d_svh, k, n, k2, cb, n0, std::min(n, n0 + chunk), d_h, d_q, 0));
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> q((size_t) n * (k / 32) * 34);
        CK(cudaMemcpy(yl.data(), d_yl, n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(q.data(), d_q, q.size(), cudaMemcpyDeviceToHost));
        double num = 0, den = 0;
        for (int o = 0; o < n; ++o) {
            double acc = 0;
            for (int b = 0; b < k / 32; ++b) {
                const uint8_t* blk = q.data() + ((size_t) o * (k / 32) + b) * 34;
                uint16_t dh; std::memcpy(&dh, blk, 2);
                const double d = ref::f16_to_double(dh);
                for (int i = 0; i < 32; ++i) acc += d * (int8_t) blk[2 + i] * xf[b * 32 + i];
            }
            num += std::fabs(acc - yl[o]); den += std::fabs(yl[o]);
        }
        const double e = den > 0 ? num / den : 0;
        std::printf("  effective Q8_0 rows vs linear: rel L1 %.3e %s\n", e, e < 1e-2 ? "PASS" : "FAIL");
        ok = ok && e < 1e-2;
        cudaFree(d_xf); cudaFree(d_yl); cudaFree(d_q); cudaFree(d_h); cudaFree(d_sc);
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

// expert_grouped vs the host oracle on real converted Ember blobs: 2 experts of layer L, 3 entries (expert A twice)
static bool expert_test(const std::string& dir, int L) {
    std::ifstream tf(dir + "/exl3_experts.txt");
    std::string line; long long off[256] = {0}, bytes[256] = {0}; int found = 0;
    while (std::getline(tf, line)) {
        if (line.empty() || line[0] == '#') continue;
        int l, e; long long o, b; if (std::sscanf(line.c_str(), "%d %d %lld %lld", &l, &e, &o, &b) != 4) continue;
        if (l == L && e < 256) { off[e] = o; bytes[e] = b; ++found; }
    }
    if (found < 2) { std::fprintf(stderr, "expert table: layer %d not found\n", L); return false; }
    const int EA = 3, EB = 200;
    std::vector<std::vector<uint8_t>> blobs(2);
    std::ifstream bf(dir + "/experts.exl3", std::ios::binary);
    for (int i = 0; i < 2; ++i) { const int e = i ? EB : EA; blobs[i].resize(bytes[e]); bf.seekg(off[e]); bf.read((char*) blobs[i].data(), bytes[e]); }
    const int n_embd = 2048, n_ff = 512;
    // host oracle per expert: parse records
    auto rec = [](const std::vector<uint8_t>& b, int role, size_t* o) {
        size_t p = 0;
        for (int r = 0;; ++r) {
            const int k2 = *(const uint16_t*) &b[p + 4], k = *(const uint32_t*) &b[p + 8], n = *(const uint32_t*) &b[p + 12];
            if (r == role) { *o = p; return std::make_tuple(k, n, k2); }
            p += gk::record_bytes(k, n, k2);
        }
    };
    const int T = 2;   // token rows
    std::vector<float> x((size_t) T * n_embd);
    unsigned sd = 777u; for (auto& v : x) { sd = sd * 1664525u + 1013904223u; v = (float) (((sd >> 8) / 16777216.0 - 0.5) * 2.0); }
    // entries: e0 = (tok0, A), e1 = (tok1, A), e2 = (tok0, B); groups A:[0,2) B:[2,3)
    const int ent_tok_h[3] = {0, 1, 0}, ent_dst_h[3] = {0, 1, 2}, grp_start_h[3] = {0, 2, 3}, ng_h = 2;
    std::vector<double> ref_out((size_t) 3 * n_embd);
    for (int ent = 0; ent < 3; ++ent) {
        const auto& b = blobs[ent < 2 ? 0 : 1];
        std::vector<uint16_t> xh(n_embd); for (int i = 0; i < n_embd; ++i) xh[i] = ref::double_to_f16(x[(size_t) ent_tok_h[ent] * n_embd + i]);
        std::vector<uint16_t> yg(n_ff), yu(n_ff), hd(n_ff), yd(n_embd);
        for (int role = 0; role < 2; ++role) {
            size_t o; auto [k, n, k2] = rec(b, role, &o);
            const uint16_t* suh = (const uint16_t*) &b[o + 16]; const uint16_t* svh = suh + k; const uint16_t* tr = svh + n;
            ref::linear_forward(tr, suh, svh, k, n, k2 / 2.0, ref::Codebook::Mul1, xh.data(), 1, role ? yu.data() : yg.data());
        }
        for (int i = 0; i < n_ff; ++i) { const double gv = ref::f16_to_double(yg[i]), uv = ref::f16_to_double(yu[i]); hd[i] = ref::double_to_f16(gv / (1 + std::exp(-gv)) * uv); }
        size_t o; auto [k, n, k2] = rec(b, 2, &o);
        const uint16_t* suh = (const uint16_t*) &b[o + 16]; const uint16_t* svh = suh + k; const uint16_t* tr = svh + n;
        ref::linear_forward(tr, suh, svh, k, n, k2 / 2.0, ref::Codebook::Mul1, hd.data(), 1, yd.data());
        for (int i = 0; i < n_embd; ++i) ref_out[(size_t) ent * n_embd + i] = ref::f16_to_double(yd[i]);
    }
    uint8_t* d_b[2]; unsigned long long ptr_h[2];
    for (int i = 0; i < 2; ++i) { CK(cudaMalloc(&d_b[i], blobs[i].size())); CK(cudaMemcpy(d_b[i], blobs[i].data(), blobs[i].size(), cudaMemcpyHostToDevice)); ptr_h[i] = (unsigned long long) d_b[i]; }
    unsigned long long* d_ptr; int32_t *d_gs, *d_ng, *d_dst, *d_tok; float *d_x, *d_s, *d_out;
    CK(cudaMalloc(&d_ptr, sizeof ptr_h)); CK(cudaMemcpy(d_ptr, ptr_h, sizeof ptr_h, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_gs, sizeof grp_start_h)); CK(cudaMemcpy(d_gs, grp_start_h, sizeof grp_start_h, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_ng, 4)); CK(cudaMemcpy(d_ng, &ng_h, 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_dst, 12)); CK(cudaMemcpy(d_dst, ent_dst_h, 12, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_tok, 12)); CK(cudaMemcpy(d_tok, ent_tok_h, 12, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_x, x.size() * 4)); CK(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    const long long cap = 8;   // more than the 3 live entries: the extra blocks must exit on the device count
    CK(cudaMalloc(&d_s, gk::expert_scratch_floats(cap, n_embd, n_ff) * 4)); CK(cudaMalloc(&d_out, (size_t) cap * n_embd * 4));
    CK(cudaMemset(d_out, 0, (size_t) cap * n_embd * 4));
    CK(gk::expert_grouped(d_ptr, d_gs, d_ng, d_dst, d_tok, 4, cap, d_x, n_embd, n_embd, n_ff, d_s, d_out, 0));
    CK(cudaDeviceSynchronize());
    std::vector<float> out((size_t) cap * n_embd);
    CK(cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost));
    double num = 0, den = 0, extra = 0;
    for (size_t i = 0; i < (size_t) 3 * n_embd; ++i) { num += std::fabs(out[i] - ref_out[i]); den += std::fabs(ref_out[i]); }
    for (size_t i = (size_t) 3 * n_embd; i < out.size(); ++i) extra += std::fabs(out[i]);
    const double e = num / den;
    std::printf("expert_grouped layer %d (experts %d,%d, 3 entries, cap %lld): rel L1 %.3e vs oracle, untouched rows %s -> %s\n",
                L, EA, EB, cap, e, extra == 0 ? "clean" : "WRITTEN", e < 1e-2 && extra == 0 ? "PASS" : "FAIL");
    bool ok = e < 1e-2 && extra == 0;
    {   // expert_rows (prompt path): expert A over rows [0, 37), expert B over [37, 42); fp16 x rows, vs the host oracle
        const int RA = 37, RB = 5, R = RA + RB;
        std::vector<uint16_t> xh((size_t) R * n_embd);
        unsigned s2 = 4242u;
        for (auto& v : xh) { s2 = s2 * 1664525u + 1013904223u; v = ref::double_to_f16(((s2 >> 8) / 16777216.0 - 0.5) * 2.0); }
        std::vector<double> want((size_t) R * n_embd);
        for (int row = 0; row < R; ++row) {
            const auto& b = blobs[row < RA ? 0 : 1];
            const uint16_t* xr = xh.data() + (size_t) row * n_embd;
            std::vector<uint16_t> yg(n_ff), yu(n_ff), hd(n_ff), yd(n_embd);
            for (int role = 0; role < 2; ++role) {
                size_t o; auto [k, n, k2] = rec(b, role, &o);
                const uint16_t* suh = (const uint16_t*) &b[o + 16]; const uint16_t* svh = suh + k; const uint16_t* tr = svh + n;
                ref::linear_forward(tr, suh, svh, k, n, k2 / 2.0, ref::Codebook::Mul1, xr, 1, role ? yu.data() : yg.data());
            }
            for (int i = 0; i < n_ff; ++i) { const double gv = ref::f16_to_double(yg[i]), uv = ref::f16_to_double(yu[i]); hd[i] = ref::double_to_f16(gv / (1 + std::exp(-gv)) * uv); }
            size_t o; auto [k, n, k2] = rec(b, 2, &o);
            const uint16_t* suh = (const uint16_t*) &b[o + 16]; const uint16_t* svh = suh + k; const uint16_t* tr = svh + n;
            ref::linear_forward(tr, suh, svh, k, n, k2 / 2.0, ref::Codebook::Mul1, hd.data(), 1, yd.data());
            for (int i = 0; i < n_embd; ++i) want[(size_t) row * n_embd + i] = ref::f16_to_double(yd[i]);
        }
        __half* d_xh; float *d_rs, *d_ro;
        CK(cudaMalloc(&d_xh, xh.size() * 2)); CK(cudaMemcpy(d_xh, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_rs, gk::expert_scratch_floats(R, n_embd, n_ff) * 4)); CK(cudaMalloc(&d_ro, (size_t) R * n_embd * 4));
        gk::RowGroups rg; rg.n = 2; rg.blob[0] = d_b[0]; rg.blob[1] = d_b[1]; rg.start[0] = 0; rg.start[1] = RA; rg.start[2] = R;
        CK(gk::expert_rows(rg, d_xh, n_embd, n_embd, n_ff, d_rs, d_ro, 0)); CK(cudaDeviceSynchronize());
        std::vector<float> got((size_t) R * n_embd);
        CK(cudaMemcpy(got.data(), d_ro, got.size() * 4, cudaMemcpyDeviceToHost));
        double worst = 0;
        for (int row = 0; row < R; ++row) {
            double nm = 0, dn = 0;
            for (int i = 0; i < n_embd; ++i) { nm += std::fabs(got[(size_t) row * n_embd + i] - want[(size_t) row * n_embd + i]); dn += std::fabs(want[(size_t) row * n_embd + i]); }
            worst = std::max(worst, dn > 0 ? nm / dn : 0);
        }
        std::printf("expert_rows layer %d (A x %d rows, B x %d rows): worst row rel L1 %.3e -> %s\n", L, RA, RB, worst, worst < 1e-2 ? "PASS" : "FAIL");
        ok = ok && worst < 1e-2;
        cudaFree(d_xh); cudaFree(d_rs); cudaFree(d_ro);
    }
    return ok;
}

// --bench: the Ember dense shapes as the engine groups them (6 bpw mul1), random trellis, rows 1/4/8 -> us/call + GB/s
static bool bench_dense() {
    struct Sh { const char* name; int k, n, nj, per_layer; };
    const Sh shs[] = {{"attn_qkv 2048->8192", 2048, 8192, 1, 1}, {"attn_gate 2048->4096", 2048, 4096, 1, 1},
                      {"ssm_out 4096->2048", 4096, 2048, 1, 1}, {"shexp g+u 2048->512 x2", 2048, 512, 2, 1},
                      {"shexp down 512->2048", 512, 2048, 1, 1}, {"attn_k/v 2048->512", 2048, 512, 1, 1},
                      {"indexer k 2048->128", 2048, 128, 1, 1}};
    const int k2 = 12, cb = 2;
    for (const auto& sh : shs) {
        const size_t trw = (size_t) (sh.k / 16) * (sh.n / 16) * 8 * k2;
        std::vector<uint16_t> tr(trw * sh.nj), sv((size_t) sh.k + sh.n);
        unsigned s = 99u;
        for (auto& v : tr) { s = s * 1664525u + 1013904223u; v = (uint16_t) (s >> 16); }
        for (auto& v : sv) v = ref::double_to_f16(0.01);
        uint16_t *d_tr, *d_sv; float *d_x, *d_y, *d_s;
        CK(cudaMalloc(&d_tr, tr.size() * 2)); CK(cudaMalloc(&d_sv, sv.size() * 2));
        CK(cudaMemcpy(d_tr, tr.data(), tr.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_sv, sv.data(), sv.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_x, (size_t) 8 * sh.k * 4)); CK(cudaMemset(d_x, 0, (size_t) 8 * sh.k * 4));
        CK(cudaMalloc(&d_y, (size_t) 8 * sh.n * sh.nj * 4));
        CK(cudaMalloc(&d_s, (size_t) 8 * sh.nj * (sh.k + 32 * (size_t) sh.n) * 4));
        std::printf("%-26s", sh.name);
        for (int rows : {1, 4, 8}) {
            gk::Job js[8];
            for (int i = 0; i < sh.nj; ++i) {
                auto& j = js[i]; j = gk::Job{};
                j.trellis = d_tr + (size_t) i * trw; j.suh = (const __half*) d_sv; j.svh = (const __half*) d_sv + sh.k;
                j.xf = d_x; j.yf = d_y + (size_t) i * 8 * sh.n; j.k = sh.k; j.n = sh.n; j.k2 = k2; j.cb = cb; j.x_stride = sh.k; j.y_stride = sh.n;
            }
            gk::assign_scratch(js, sh.nj, rows);
            // timed as the engine runs it: inside a CUDA graph (100 calls per graph, 10 launches)
            cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            cudaGraph_t gr; cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            for (int it = 0; it < 100; ++it) gk::grouped_linear_v(js, sh.nj, rows, d_s, st);
            CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ge, gr, 0));
            CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st));
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            cudaEventRecord(a, st);
            for (int it = 0; it < 10; ++it) cudaGraphLaunch(ge, st);
            cudaEventRecord(b, st); CK(cudaEventSynchronize(b));
            float ms = 0; cudaEventElapsedTime(&ms, a, b);
            const double us = ms * 1000.0 / 1000;
            cudaGraphExecDestroy(ge); cudaGraphDestroy(gr); cudaStreamDestroy(st);
            std::printf(" | r%d %6.1f us %4.0f GB/s S=%d", rows, us, tr.size() * 2 / us / 1e3, gk::split_k(js, sh.nj));
        }
        std::printf("\n");
        cudaFree(d_tr); cudaFree(d_sv); cudaFree(d_x); cudaFree(d_y); cudaFree(d_s);
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--bench") return bench_dense() ? 0 : 1;
    if (argc >= 3) { bool ok = true; for (int L : {0, 20, 39}) ok = expert_test(argv[2], L) && ok; if (argc == 3 && std::string(argv[1]) == "-") return ok ? 0 : 1; }
    if (argc < 2) { std::fprintf(stderr, "usage: exl3_gemv_check <dump dir>\n"); return 2; }
    DIR* d = opendir(argv[1]); if (!d) return 2;
    std::vector<std::string> subs; while (dirent* e = readdir(d)) if (e->d_name[0] != '.') subs.push_back(std::string(argv[1]) + "/" + e->d_name);
    closedir(d); std::sort(subs.begin(), subs.end());
    int pass = 0, total = 0;
    for (auto& s : subs) { if (text(s + "/manifest.json").empty()) continue; ++total; pass += one(s); }
    std::printf("%s: %d/%d tensors\n", pass == total ? "PASS" : "FAIL", pass, total);
    return pass == total ? 0 : 1;
}
