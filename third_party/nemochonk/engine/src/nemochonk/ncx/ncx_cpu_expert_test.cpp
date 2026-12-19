// ncx_cpu_expert_test.cpp - accuracy + speed test of the CPU routed-expert path (ncx_cpu_expert.*) on real slabs of a
// .strata pack. Reference: plain double-precision scalar decode + math in this file. Optional --gpu: the same experts
// through launch_expert_pairs (ncx_kernels.cu).
//   ncx_cpu_expert_test <pack.strata> [--n-acc 60] [--n-bench 480] [--threads 1,8,16] [--iters 3] [--gpu] [--seed 1]
#include "ncx_cpu_expert.hpp"
#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int L = 768, I4 = 4096;

double half_d(const uint8_t* p) {
    const uint16_t h = (uint16_t)(p[0] | (p[1] << 8));
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    double v;
    if (e == 0) v = std::ldexp((double)m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(1.0 + m / 1024.0, e - 15);
    return s ? -v : v;
}

int sbb(int code) {
    switch (code) { case 7: return 70; case 3: return 102; case 4: return 134; case 6: return 198; case 8: return 262; default: return 0; }
}

// element t of a superblock, double (independent port of sb_dec)
double sb_ref(int code, const uint8_t* sb, int t, const uint8_t* e8p) {
    const double eff = half_d(sb) * ((double)sb[2 + (t >> 6)] / 255.0);
    switch (code) {
        case 8: return eff * (double)(int8_t)sb[6 + t];
        case 6: {
            const int q = ((sb[6 + (t >> 1)] >> (4 * (t & 1))) & 0xF) | (((sb[134 + (t >> 2)] >> (2 * (t & 3))) & 3) << 4);
            return eff * (q - 31.5);
        }
        case 4: return eff * (((sb[6 + (t >> 1)] >> (4 * (t & 1))) & 0xF) - 7.5);
        case 3: {
            const int q = ((sb[6 + (t >> 2)] >> (2 * (t & 3))) & 3) | (((sb[70 + (t >> 3)] >> (t & 7)) & 1) << 2);
            return eff * (q - 3.5);
        }
        case 7: {
            const int b = t >> 3, k = t & 7;
            const double mag = e8p[sb[6 + 2 * b] * 8 + k];
            return eff * (((sb[7 + 2 * b] >> k) & 1) ? -mag : mag);
        }
    }
    return 0;
}
const double kE2M1d[16] = {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6};

double mat_ref(int code, const uint8_t* base, int rows, int cols, int r, int c, const uint8_t* e8p) {
    if (code == 9) {
        const uint8_t byte = base[(size_t)r * (cols / 2) + c / 2];
        const int nib = (c & 1) ? (byte >> 4) : (byte & 15);
        const int e = base[(size_t)rows * (cols / 2) + (size_t)r * (cols / 32) + c / 32];
        return kE2M1d[nib] * std::ldexp(1.0, e - 127);
    }
    const size_t el = (size_t)r * cols + c;
    return sb_ref(code, base + (el >> 8) * sbb(code), (int)(el & 255), e8p);
}

void fwht_d(double* s) {
    for (int len = 1; len < 128; len <<= 1)
        for (int i = 0; i < 128; i += 2 * len)
            for (int j = i; j < i + len; ++j) { const double a = s[j], b = s[j + len]; s[j] = a + b; s[j + len] = a - b; }
    for (int i = 0; i < 128; ++i) s[i] /= std::sqrt(128.0);
}

void ref_expert(const uint8_t* slab, uint32_t w2off, int c1, int c2, int flags, const float* z, const uint8_t* e8p, double* y) {
    std::vector<double> x(L), h(I4);
    for (int i = 0; i < L; ++i) x[i] = z[i];
    if (flags & 1) for (int b = 0; b < L; b += 128) fwht_d(x.data() + b);
    for (int r = 0; r < I4; ++r) {
        double acc = 0;
        if (c1 == 9) for (int c = 0; c < L; ++c) acc += mat_ref(9, slab, I4, L, r, c, e8p) * x[c];
        else {
            const uint8_t* rowp = slab + (size_t)r * (L / 256) * sbb(c1);
            for (int s = 0; s < L / 256; ++s)
                for (int t = 0; t < 256; ++t) acc += sb_ref(c1, rowp + (size_t)s * sbb(c1), t, e8p) * x[s * 256 + t];
        }
        const double cl = 16.0 * std::tanh(acc / 16.0);
        h[r] = cl > 0 ? cl * cl : 0.0;
    }
    if (flags & 2) for (int b = 0; b < I4; b += 128) fwht_d(h.data() + b);
    const uint8_t* w2 = slab + w2off;
    for (int r = 0; r < L; ++r) {
        double acc = 0;
        if (c2 == 9) for (int c = 0; c < I4; ++c) acc += mat_ref(9, w2, L, I4, r, c, e8p) * h[c];
        else {
            const uint8_t* rowp = w2 + (size_t)r * (I4 / 256) * sbb(c2);
            for (int s = 0; s < I4 / 256; ++s)
                for (int t = 0; t < 256; ++t) acc += sb_ref(c2, rowp + (size_t)s * sbb(c2), t, e8p) * h[s * 256 + t];
        }
        y[r] = acc;
    }
}

float bf16_round(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Err { double maxabs = 0, num = 0, den = 0; double maxrel_l2 = 0; };
void acc_err(Err& e, const float* y, const double* r) {
    double n = 0, d = 0;
    for (int i = 0; i < L; ++i) {
        const double df = (double)y[i] - r[i];
        e.maxabs = std::max(e.maxabs, std::fabs(df));
        n += df * df; d += r[i] * r[i];
    }
    e.num += n; e.den += d;
    e.maxrel_l2 = std::max(e.maxrel_l2, d > 0 ? std::sqrt(n / d) : 0.0);
}

// "avx512q" = avx512 + int8 activations
bool select_isa(ncx::NcxCpuExpertPool& pool, const char* isa) {
    if (!std::strcmp(isa, "avx512q")) return pool.force_isa("avx512") && pool.set_int8(true);
    if (!std::strcmp(isa, "avx2q")) return pool.force_isa("avx2") && pool.set_int8(true);
    pool.set_int8(false);
    return pool.force_isa(isa);
}

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::string pair_name(int c1, int c2) {
    auto n = [](int c) { return c == 7 ? std::string("E8P") : c == 3 ? std::string("S3K") : c == 9 ? std::string("MX4") : std::to_string(c); };
    return n(c1) + "/" + n(c2);
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <pack.strata> [--n-acc N] [--n-bench N] [--threads 1,8,16] [--iters N] [--gpu]\n", argv[0]); return 1; }
    std::string path = argv[1];
    int n_acc = 60, n_bench = 480, iters = 3, seed = 1;
    bool gpu = false, indep = false;
    int stress = 0;
    bool lat_only = false, use_mmap = false;
    std::vector<int> thr = {1, 8, 16};
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return i + 1 < argc ? argv[++i] : (char*)"0"; };
        if (a == "--n-acc") n_acc = std::atoi(nx());
        else if (a == "--n-bench") n_bench = std::atoi(nx());
        else if (a == "--iters") iters = std::atoi(nx());
        else if (a == "--seed") seed = std::atoi(nx());
        else if (a == "--gpu") gpu = true;
        else if (a == "--indep") indep = true;
        else if (a == "--stress") stress = std::atoi(nx());
        else if (a == "--lat-only") lat_only = true;
        else if (a == "--mmap") use_mmap = true;
        else if (a == "--threads") {
            thr.clear();
            std::string s = nx();
            size_t p = 0;
            while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); thr.push_back(std::atoi(s.substr(p, q - p).c_str())); p = q + 1; }
        }
    }
    ncx::Pack pk;
    std::string err;
    if (!pk.open(path, err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    if (!pk.have_e8p) { std::fprintf(stderr, "no e8p table\n"); return 1; }
    int e8max = 0;
    for (int i = 0; i < 2048; ++i) e8max = std::max(e8max, (int)pk.e8p[i]);
    std::printf("pack %s: %zu experts, e8p max magnitude %d\n", path.c_str(), pk.experts.size(), e8max);

    // ---- codec pair census, then pick experts round-robin over the pairs, spread over the layers ----
    std::map<std::pair<int, int>, std::vector<size_t>> by_pair;
    for (size_t i = 0; i < pk.experts.size(); ++i) by_pair[{pk.experts[i].c1, pk.experts[i].c2}].push_back(i);
    for (auto& kv : by_pair) std::printf("  pair %-8s c1=%d c2=%d: %zu experts\n", pair_name(kv.first.first, kv.first.second).c_str(), kv.first.first, kv.first.second, kv.second.size());
    std::mt19937_64 rng((uint64_t)seed * 7919u + 17u);
    auto pick = [&](int n) {
        std::vector<size_t> out;
        std::vector<std::vector<size_t>> pools;
        for (auto& kv : by_pair) { auto v = kv.second; std::shuffle(v.begin(), v.end(), rng); pools.push_back(v); }
        std::vector<size_t> pos(pools.size(), 0);
        while ((int)out.size() < n) {
            bool any = false;
            for (size_t p = 0; p < pools.size() && (int)out.size() < n; ++p)
                if (pos[p] < pools[p].size()) { out.push_back(pools[p][pos[p]++]); any = true; }
            if (!any) break;
        }
        return out;
    };
    const std::vector<size_t> acc_ids = pick(n_acc);
    const std::vector<size_t> bench_ids = pick(n_bench);

    auto eff_flags = [](const ncx::Expert& x) {
        uint16_t fl = x.flags;
        if (x.c1 == ncx::C_MXFP4) fl &= (uint16_t)~1u;
        if (x.c2 == ncx::C_MXFP4) fl &= (uint16_t)~2u;
        return fl;
    };
    // slabs copied into plain host RAM (as in the engine's RAM tier)
    auto load = [&](const std::vector<size_t>& ids, std::vector<uint8_t*>& ptrs, uint64_t& total) {
        total = 0;
        for (size_t id : ids) total += (pk.experts[id].bytes + 63) & ~63ull;
        uint8_t* buf = (uint8_t*)std::aligned_alloc(64, (size_t)total);
        uint64_t o = 0;
        ptrs.clear();
        for (size_t id : ids) {
            const ncx::Expert& x = pk.experts[id];
            if (!pk.pread_all(buf + o, x.off, x.bytes)) { std::fprintf(stderr, "pread failed\n"); std::exit(1); }
            ptrs.push_back(buf + o);
            o += (x.bytes + 63) & ~63ull;
        }
        return buf;
    };
    std::vector<uint8_t*> acc_ptr, bench_ptr;  // (--mmap: the bench set points into the pack mapping instead)
    uint64_t acc_bytes = 0, bench_bytes = 0;
    double t0 = now_s();
    uint8_t* acc_buf = load(acc_ids, acc_ptr, acc_bytes);
    uint8_t* bench_buf = load(bench_ids, bench_ptr, bench_bytes);
    if (use_mmap) {  // compute straight from the page-cache mapping of the pack (first pass faults the pages in)
        for (size_t j = 0; j < bench_ids.size(); ++j) bench_ptr[j] = const_cast<uint8_t*>(pk.map) + pk.experts[bench_ids[j]].off;
        std::printf("bench set: slabs read from the pack mmap\n");
    }
    std::printf("loaded %zu acc experts (%.3f GiB) + %zu bench experts (%.3f GiB) in %.1f s\n", acc_ids.size(), acc_bytes / 1073741824.0,
                bench_ids.size(), bench_bytes / 1073741824.0, now_s() - t0);

    // ---- inputs: z ~ N(0,1), rounded to bf16 (what the engine's latent holds), one per expert ----
    std::normal_distribution<float> nd(0.f, 1.f);
    const int NA = (int)acc_ids.size();
    std::vector<float> zs((size_t)NA * L);
    for (auto& v : zs) v = bf16_round(nd(rng));

    // ---- double reference (threaded) ----
    t0 = now_s();
    std::vector<double> yref((size_t)NA * L);
    {
        std::vector<std::thread> th;
        const int nt = std::min(16, NA);
        for (int t = 0; t < nt; ++t)
            th.emplace_back([&, t] {
                for (int j = t; j < NA; j += nt) {
                    const ncx::Expert& x = pk.experts[acc_ids[(size_t)j]];
                    ref_expert(acc_ptr[(size_t)j], x.w2off, x.c1, x.c2, eff_flags(x), zs.data() + (size_t)j * L, pk.e8p, yref.data() + (size_t)j * L);
                }
            });
        for (auto& t : th) t.join();
    }
    std::printf("double reference: %.1f s\n", now_s() - t0);

    auto make_jobs = [&](const std::vector<size_t>& ids, const std::vector<uint8_t*>& ptrs, const float* z, int zstride, float* y) {
        std::vector<ncx::NcxCpuExpertJob> jobs(ids.size());
        for (size_t j = 0; j < ids.size(); ++j) {
            const ncx::Expert& x = pk.experts[ids[j]];
            jobs[j] = {ptrs[j], x.w2off, x.c1, x.c2, eff_flags(x), z + (size_t)j * zstride, nullptr, y + j * L};
        }
        return jobs;
    };

    // ---- accuracy per ISA ----
    int fails = 0;
    const char* isas[] = {"scalar", "avx2", "avx512", "avx2q", "avx512q"};
    std::vector<float> ycpu((size_t)NA * L);
    std::vector<float> ybest;
    std::string best_isa;
    {
        ncx::NcxCpuExpertPool pool(std::min(16, std::max(1, (int)std::thread::hardware_concurrency())), pk.e8p);
        std::printf("default ISA: %s\n", pool.isa());
        std::printf("\n== accuracy vs double reference (rel L2 = ||y-ref||/||ref|| pooled; max per expert) ==\n");
        std::printf("%-7s %-8s %4s %12s %12s %12s\n", "isa", "pair", "n", "max_abs", "relL2_pool", "relL2_max");
        for (const char* isa : isas) {
            if (!select_isa(pool, isa)) { std::printf("%-7s (not supported)\n", isa); continue; }
            const bool qmode = isa[std::strlen(isa) - 1] == 'q';
            std::fill(ycpu.begin(), ycpu.end(), NAN);
            auto jobs = make_jobs(acc_ids, acc_ptr, zs.data(), L, ycpu.data());
            pool.run(jobs.data(), (int)jobs.size());
            std::map<std::pair<int, int>, Err> pe;
            Err all;
            for (int j = 0; j < NA; ++j) {
                const ncx::Expert& x = pk.experts[acc_ids[(size_t)j]];
                acc_err(pe[{x.c1, x.c2}], ycpu.data() + (size_t)j * L, yref.data() + (size_t)j * L);
                acc_err(all, ycpu.data() + (size_t)j * L, yref.data() + (size_t)j * L);
            }
            for (auto& kv : pe)
                std::printf("%-7s %-8s %4d %12.4e %12.4e %12.4e\n", isa, pair_name(kv.first.first, kv.first.second).c_str(),
                            (int)std::count_if(acc_ids.begin(), acc_ids.end(), [&](size_t id) { return pk.experts[id].c1 == kv.first.first && pk.experts[id].c2 == kv.first.second; }),
                            kv.second.maxabs, std::sqrt(kv.second.num / kv.second.den), kv.second.maxrel_l2);
            const double rl = std::sqrt(all.num / all.den);
            const bool ok = std::isfinite(rl) && all.maxrel_l2 < (qmode ? 2e-2 : 1e-4);
            std::printf("%-7s %-8s %4d %12.4e %12.4e %12.4e  %s\n", isa, "ALL", NA, all.maxabs, rl, all.maxrel_l2, ok ? "PASS" : "FAIL");
            if (!ok) ++fails;
            // the row-split layouts (few jobs per run) must give bit-identical results to the whole-expert layout
            {
                std::vector<float> y2((size_t)NA * L, NAN);
                auto j2 = make_jobs(acc_ids, acc_ptr, zs.data(), L, y2.data());
                int o = 0, g = 1;
                while (o < NA) { const int c = std::min(g, NA - o); if (g & 1) pool.run(j2.data() + o, c); else { pool.submit(j2.data() + o, c); volatile double spin = 0; for (int q = 0; q < 20000; ++q) spin = spin + q; pool.wait(); } o += c; g = g % 7 + 1; }
                size_t mism = 0;
                for (size_t i = 0; i < y2.size(); ++i) if (std::memcmp(&y2[i], &ycpu[i], 4) != 0) ++mism;
                std::printf("%-7s split-layout runs (n=1..7 per call, run + submit/wait) vs one batch: %zu / %zu floats differ  %s\n", isa, mism, y2.size(),
                            mism ? "FAIL" : "PASS");
                if (mism) ++fails;
            }
            if (!qmode) ybest = ycpu;
            if (!qmode) best_isa = isa;
        }
        // stress: many small runs with random job subsets (pool hand-over races would show as wrong or missing y)
        if (stress > 0 && select_isa(pool, best_isa.c_str())) {
            std::mt19937 r2(12345);
            size_t bad = 0;
            std::vector<float> y3((size_t)8 * L);
            for (int it = 0; it < stress; ++it) {
                const int c = 1 + (int)(r2() % 6);
                std::vector<ncx::NcxCpuExpertJob> js;
                std::vector<int> src;
                for (int k = 0; k < c; ++k) {
                    const int j = (int)(r2() % (unsigned)NA);
                    if (std::find(src.begin(), src.end(), j) != src.end()) continue;  // distinct experts: no grouping
                    const ncx::Expert& x = pk.experts[acc_ids[(size_t)j]];
                    js.push_back({acc_ptr[(size_t)j], x.w2off, x.c1, x.c2, eff_flags(x), zs.data() + (size_t)j * L, nullptr, y3.data() + src.size() * L});
                    src.push_back(j);
                }
                std::fill(y3.begin(), y3.end(), NAN);
                const int cn = (int)js.size();
                if (it & 1) pool.run(js.data(), cn); else { pool.submit(js.data(), cn); pool.wait(); }
                for (int k = 0; k < cn; ++k)
                    if (std::memcmp(y3.data() + (size_t)k * L, ybest.data() + (size_t)src[(size_t)k] * L, sizeof(float) * L) != 0) ++bad;
            }
            std::printf("stress   %d runs of 1..6 random jobs (%s, %d threads): %zu wrong outputs  %s\n", stress, best_isa.c_str(), pool.threads(), bad,
                        bad ? "FAIL" : "PASS");
            if (bad) ++fails;
        }
    }

    // ---- GPU comparison ----
    if (gpu) {
        std::printf("\n== GPU (launch_expert_pairs) vs double reference and vs CPU %s ==\n", best_isa.c_str());
        uint8_t* d_slabs = nullptr;
        CK(cudaMalloc(&d_slabs, (size_t)acc_bytes));
        CK(cudaMemcpy(d_slabs, acc_buf, (size_t)acc_bytes, cudaMemcpyHostToDevice));
        std::vector<ncx::ExpDesc> tab((size_t)NA);
        std::vector<int> ids((size_t)NA);
        for (int j = 0; j < NA; ++j) {
            const ncx::Expert& x = pk.experts[acc_ids[(size_t)j]];
            tab[(size_t)j] = {d_slabs + (acc_ptr[(size_t)j] - acc_buf), x.w2off, x.c1, x.c2, eff_flags(x)};
            ids[(size_t)j] = j;
        }
        std::vector<__nv_bfloat16> zb((size_t)NA * L);
        for (size_t i = 0; i < zb.size(); ++i) zb[i] = __float2bfloat16(zs[i]);
        ncx::ExpDesc* d_tab; int* d_ids; __nv_bfloat16* d_z; uint8_t* d_e8p;
        ncx::ExpertScratch sc;
        CK(cudaMalloc(&d_tab, tab.size() * sizeof(ncx::ExpDesc)));
        CK(cudaMalloc(&d_ids, ids.size() * 4));
        CK(cudaMalloc(&d_z, zb.size() * 2));
        CK(cudaMalloc(&d_e8p, 2048));
        CK(cudaMalloc(&sc.zp, (size_t)NA * L * 4));
        CK(cudaMalloc(&sc.zh, (size_t)NA * L * 4));
        CK(cudaMalloc(&sc.h, (size_t)NA * I4 * 4));
        CK(cudaMalloc(&sc.a, (size_t)NA * I4 * 4));
        CK(cudaMalloc(&sc.y, (size_t)NA * L * 4));
        CK(cudaMemcpy(d_tab, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_z, zb.data(), zb.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_e8p, pk.e8p, 2048, cudaMemcpyHostToDevice));
        ncx::launch_expert_prep(d_z, NA, sc, 0);
        ncx::launch_expert_pairs(d_tab, d_ids, nullptr, NA, 1, 16.0f, d_e8p, sc, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> yg((size_t)NA * L);
        CK(cudaMemcpy(yg.data(), sc.y, yg.size() * 4, cudaMemcpyDeviceToHost));
        std::map<std::pair<int, int>, Err> pg, pc;
        Err ag, ac;
        std::vector<double> ygd(yg.size());
        for (size_t i = 0; i < yg.size(); ++i) ygd[i] = yg[i];
        for (int j = 0; j < NA; ++j) {
            const ncx::Expert& x = pk.experts[acc_ids[(size_t)j]];
            acc_err(pg[{x.c1, x.c2}], yg.data() + (size_t)j * L, yref.data() + (size_t)j * L);
            acc_err(ag, yg.data() + (size_t)j * L, yref.data() + (size_t)j * L);
            acc_err(pc[{x.c1, x.c2}], ybest.data() + (size_t)j * L, ygd.data() + (size_t)j * L);
            acc_err(ac, ybest.data() + (size_t)j * L, ygd.data() + (size_t)j * L);
        }
        std::printf("%-8s %12s %12s | %12s %12s %12s\n", "pair", "gpu_maxabs", "gpu_relL2", "cpu-gpu_abs", "cpu-gpu_relL2", "relL2_max");
        for (auto& kv : pg) {
            const Err& c = pc[kv.first];
            std::printf("%-8s %12.4e %12.4e | %12.4e %12.4e %12.4e\n", pair_name(kv.first.first, kv.first.second).c_str(), kv.second.maxabs,
                        std::sqrt(kv.second.num / kv.second.den), c.maxabs, std::sqrt(c.num / c.den), c.maxrel_l2);
        }
        const double rlc = std::sqrt(ac.num / ac.den);
        const bool ok = std::isfinite(rlc) && ac.maxrel_l2 < 1e-4;
        std::printf("%-8s %12.4e %12.4e | %12.4e %12.4e %12.4e  %s\n", "ALL", ag.maxabs, std::sqrt(ag.num / ag.den), ac.maxabs, rlc, ac.maxrel_l2, ok ? "PASS" : "FAIL");
        if (!ok) ++fails;
        cudaFree(d_slabs); cudaFree(d_tab); cudaFree(d_ids); cudaFree(d_z); cudaFree(d_e8p);
        cudaFree(sc.zp); cudaFree(sc.zh); cudaFree(sc.h); cudaFree(sc.a); cudaFree(sc.y);
    }

    // ---- multi-token: 8 tokens through each of 6 experts (one per codec pair), jobs in token-major order ----
    {
        const int MT = 8;
        std::vector<int> pick6;  // indices into acc_ids
        std::map<std::pair<int, int>, int> seen;
        for (int j = 0; j < NA; ++j) {
            const ncx::Expert& x = pk.experts[acc_ids[(size_t)j]];
            if (!seen.count({x.c1, x.c2})) { seen[{x.c1, x.c2}] = j; pick6.push_back(j); }
        }
        const int NE = (int)pick6.size(), NJ = NE * MT;
        std::vector<float> zt((size_t)MT * L);
        for (auto& v : zt) v = bf16_round(nd(rng));
        std::vector<double> yr((size_t)NJ * L);
        std::vector<std::thread> th;
        for (int t = 0; t < std::min(16, NJ); ++t)
            th.emplace_back([&, t] {
                for (int q = t; q < NJ; q += std::min(16, NJ)) {
                    const int tok = q / NE, e = q % NE;
                    const ncx::Expert& x = pk.experts[acc_ids[(size_t)pick6[(size_t)e]]];
                    ref_expert(acc_ptr[(size_t)pick6[(size_t)e]], x.w2off, x.c1, x.c2, eff_flags(x), zt.data() + (size_t)tok * L, pk.e8p, yr.data() + (size_t)q * L);
                }
            });
        for (auto& t : th) t.join();
        std::printf("\n== multi-token grouping: %d experts x %d tokens (jobs token-major) ==\n", NE, MT);
        ncx::NcxCpuExpertPool pool(8, pk.e8p);
        for (const char* isa : {"avx512", "avx2", "scalar"}) {
            for (int grp = 1; grp >= 0; --grp) {
                if (!select_isa(pool, isa)) continue;
                pool.set_grouping(grp != 0);
                std::vector<float> yt((size_t)NJ * L, NAN);
                std::vector<ncx::NcxCpuExpertJob> jobs((size_t)NJ);
                for (int q = 0; q < NJ; ++q) {
                    const int tok = q / NE, e = q % NE;
                    const ncx::Expert& x = pk.experts[acc_ids[(size_t)pick6[(size_t)e]]];
                    jobs[(size_t)q] = {acc_ptr[(size_t)pick6[(size_t)e]], x.w2off, x.c1, x.c2, eff_flags(x), zt.data() + (size_t)tok * L, nullptr, yt.data() + (size_t)q * L};
                }
                pool.run(jobs.data(), NJ);
                Err e;
                for (int q = 0; q < NJ; ++q) acc_err(e, yt.data() + (size_t)q * L, yr.data() + (size_t)q * L);
                const bool ok = std::isfinite(e.maxrel_l2) && e.maxrel_l2 < 1e-4;
                std::printf("%-7s grouping=%d  max_abs %.4e  relL2_pool %.4e  relL2_max %.4e  %s\n", isa, grp, e.maxabs, std::sqrt(e.num / e.den),
                            e.maxrel_l2, ok ? "PASS" : "FAIL");
                if (!ok) ++fails;
            }
        }
        pool.set_grouping(true);
    }

    // ---- speed: batch throughput over the bench set (working set > L3), per thread count, ISA and codec pair ----
    const int NB = (int)bench_ids.size();
    std::vector<float> zb((size_t)NB * L), yb((size_t)NB * L);
    for (auto& v : zb) v = bf16_round(nd(rng));
    std::printf("\n== speed (bench set %d experts, %.3f GiB; GiB/s = slab bytes read / s) ==\n", NB, bench_bytes / 1073741824.0);
    std::printf("%-7s %3s %-10s %5s %10s %10s %10s\n", "isa", "thr", "mode", "n", "ms/run", "experts/s", "GiB/s");
    for (int T : thr) {
        ncx::NcxCpuExpertPool pool(T, pk.e8p);
        for (const char* isa : {"avx512q", "avx512", "avx2q", "avx2"}) {
            if (!select_isa(pool, isa)) continue;
            // whole bench set in one run()
            auto jobs = make_jobs(bench_ids, bench_ptr, zb.data(), L, yb.data());
            {  // first pass over the set (with --mmap: page faults from the page cache / disk)
                const double a0 = now_s();
                pool.run(jobs.data(), NB);
                const double d0 = now_s() - a0;
                std::printf("%-7s %3d %-10s %5d %10.2f %10.0f %10.2f\n", isa, T, "first-run", NB, d0 * 1e3, NB / d0, bench_bytes / d0 / 1073741824.0);
            }
            double best = 1e30;
            for (int it = 0; it < (lat_only ? 0 : iters); ++it) { const double a = now_s(); pool.run(jobs.data(), NB); best = std::min(best, now_s() - a); }
            if (!lat_only) std::printf("%-7s %3d %-10s %5d %10.2f %10.0f %10.2f\n", isa, T, "batch-all", NB, best * 1e3, NB / best, bench_bytes / best / 1073741824.0);
            if (T > 1 && indep) {
                // scaling check without the shared pool: T plain threads, each with a 1-thread pool on its own slice
                std::vector<std::unique_ptr<ncx::NcxCpuExpertPool>> pp;
                for (int t = 0; t < T; ++t) {
                    pp.emplace_back(new ncx::NcxCpuExpertPool(1, pk.e8p));
                    select_isa(*pp.back(), isa);
                }
                double bi = 1e30;
                for (int it = 0; it < iters; ++it) {
                    const double a = now_s();
                    std::vector<std::thread> th;
                    for (int t = 0; t < T; ++t)
                        th.emplace_back([&, t] {
                            const int lo = NB * t / T, hi = NB * (t + 1) / T;
                            pp[(size_t)t]->run(jobs.data() + lo, hi - lo);
                        });
                    for (auto& x : th) x.join();
                    bi = std::min(bi, now_s() - a);
                }
                std::printf("%-7s %3d %-10s %5d %10.2f %10.0f %10.2f\n", isa, T, "indep-thr", NB, bi * 1e3, NB / bi, bench_bytes / bi / 1073741824.0);
            }
            // per codec pair
            std::map<std::pair<int, int>, std::vector<int>> pj;
            for (int j = 0; j < NB; ++j) pj[{jobs[(size_t)j].c1, jobs[(size_t)j].c2}].push_back(j);
            for (auto& kv : pj) {
                if (lat_only) break;
                std::vector<ncx::NcxCpuExpertJob> sub;
                uint64_t by = 0;
                for (int j : kv.second) { sub.push_back(jobs[(size_t)j]); by += pk.experts[bench_ids[(size_t)j]].bytes; }
                double b2 = 1e30;
                for (int it = 0; it < iters; ++it) { const double a = now_s(); pool.run(sub.data(), (int)sub.size()); b2 = std::min(b2, now_s() - a); }
                std::printf("%-7s %3d %-10s %5zu %10.2f %10.0f %10.2f\n", isa, T, pair_name(kv.first.first, kv.first.second).c_str(), sub.size(), b2 * 1e3,
                            sub.size() / b2, by / b2 / 1073741824.0);
            }
            // decode-like latency: runs of 1 and 4 experts, cycling over the bench set (cold in cache)
            for (int nper : {1, 2, 4, 10}) {
                const int runs = std::min(NB / nper, 96);
                uint64_t by = 0;
                const double a = now_s();
                for (int r = 0; r < runs; ++r) {
                    pool.run(jobs.data() + (size_t)r * nper, nper);
                    for (int k = 0; k < nper; ++k) by += pk.experts[bench_ids[(size_t)(r * nper + k)]].bytes;
                }
                const double dt = now_s() - a;
                char m[16];
                std::snprintf(m, sizeof m, "lat-n%d", nper);
                std::printf("%-7s %3d %-10s %5d %10.3f %10.0f %10.2f\n", isa, T, m, nper, dt / runs * 1e3, runs * nper / dt, by / dt / 1073741824.0);
            }
            // multi-token: E experts x M tokens per run (prefill / speculative batch); experts/s counts token-expert evals
            if (!lat_only && isa[std::strlen(isa) - 1] != 'q') {
                const int E = std::max(1, std::min(60, NB / 8));
                uint64_t by = 0;
                for (int e = 0; e < E; ++e) by += pk.experts[bench_ids[(size_t)e]].bytes;
                for (int M : {2, 4, 8}) {
                    if (M > NB / E) break;
                    std::vector<ncx::NcxCpuExpertJob> mj((size_t)E * M);
                    for (int t = 0; t < M; ++t)
                        for (int e = 0; e < E; ++e) {
                            ncx::NcxCpuExpertJob jb = jobs[(size_t)e];
                            jb.z = zb.data() + (size_t)t * L;
                            jb.y = yb.data() + ((size_t)t * E + e) * L;
                            mj[(size_t)t * E + e] = jb;
                        }
                    for (int grp = 1; grp >= 0; --grp) {
                        pool.set_grouping(grp != 0);
                        double b3 = 1e30;
                        for (int it = 0; it < iters; ++it) { const double a = now_s(); pool.run(mj.data(), (int)mj.size()); b3 = std::min(b3, now_s() - a); }
                        char m[16];
                        std::snprintf(m, sizeof m, "%s-m%d", grp ? "grp" : "nogrp", M);
                        std::printf("%-7s %3d %-10s %5zu %10.2f %10.0f %10.2f\n", isa, T, m, mj.size(), b3 * 1e3, mj.size() / b3,
                                    (grp ? by : by * M) / b3 / 1073741824.0);
                    }
                    pool.set_grouping(true);
                }
            }
        }
    }
    std::free(acc_buf);
    std::free(bench_buf);
    std::printf("\nRESULT: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
