// src/models/qwen4exp/exl3_mixed_parity.cpp - gated EXL3 experts (silu(gate) * up) whose mul1 bitrates differ inside one
// layer, against the format's definition in double: the grouped GPU call and the CPU rows. Random trellises (any bits decode).
#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/cpu/native_expert.hpp"
#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/kernels/expert_plan.hpp"
#include "xolotl/kernels/f16_bits.hpp"
#include "xolotl/kernels/iq_kernels.hpp"
#include "xolotl/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace bk = xolotl::kernels;
namespace cpu = xolotl::kernels::cpu;

namespace {
constexpr int kE = 2048, kF = 512, kK = 10;
int fails = 0;

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
float half(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    const float v = e ? std::ldexp((float) (1024 + m), e - 25) : std::ldexp((float) m, -24);
    return s ? -v : v;
}
void had(double* v) {
    for (int len = 1; len < 128; len <<= 1)
        for (int i = 0; i < 128; ++i)
            if (!(i & len)) {
                const double a = v[i], b = v[i | len];
                v[i] = a + b, v[i | len] = a - b;
            }
    for (int i = 0; i < 128; ++i) v[i] /= std::sqrt(128.0);
}
// W [n_out][n_in] of a matrix: diag(svh) H inner H diag(suh)
std::vector<double> weights(int type, const uint8_t* w, const uint8_t* vec, int ni, int no) {
    std::vector<float> in((size_t) ni * no);
    cpu::exl3_dequant_inner(type, w, ni, no, in.data());
    const uint16_t* v = (const uint16_t*) vec;
    std::vector<double> W(in.begin(), in.end());
    for (int r = 0; r < no; ++r)
        for (int b = 0; b < ni; b += 128) had(&W[(size_t) r * ni + b]);
    double t[128];
    for (int c = 0; c < ni; ++c)
        for (int b = 0; b < no; b += 128) {
            for (int i = 0; i < 128; ++i) t[i] = W[(size_t) (b + i) * ni + c];
            had(t);
            for (int i = 0; i < 128; ++i) W[(size_t) (b + i) * ni + c] = t[i] * half(v[c]) * half(v[ni + b + i]);
        }
    return W;
}
void report(const char* what, double err, double bound) {
    std::printf("%-46s rel %.3g (bound %.3g)%s\n", what, err, bound, err <= bound ? "" : "  FAIL");
    fails += !(err <= bound);
}
template <class A>
double rel(const A* a, const double* b, size_t n) {
    double d = 0, s = 0;
    for (size_t i = 0; i < n; ++i) d += ((double) a[i] - b[i]) * ((double) a[i] - b[i]), s += b[i] * b[i];
    return std::sqrt(d / s);
}
}  // namespace

int main() {
    const int rates[][2] = {{5, 5}, {6, 6}, {7, 7}, {8, 8}, {10, 10}, {12, 12}, {5, 8}, {12, 6}, {8, 8}, {8, 8}};
    const int n = (int) std::size(rates);
    std::mt19937_64 rng(7);
    std::normal_distribution<float> gauss;
    std::vector<bk::NativeExpertLayout> L;
    std::vector<std::vector<uint8_t>> blobs;
    std::vector<uint8_t*> dev;
    std::vector<bk::Exl3ExpertDesc> desc;
    std::vector<std::vector<double>> Wg, Wu, Wd;
    for (const auto& r : rates) {
        const auto l = bk::native_expert_layout(160 + r[0], 160 + r[1], kE, kF);
        std::vector<uint8_t> b(l.bytes);
        for (auto& x : b) x = (uint8_t) rng();
        const auto d = bk::exl3_expert_desc_mul1(160 + r[0], 160 + r[1], kE, kF);
        uint16_t* v = (uint16_t*) (b.data() + d.vec_off);
        for (int i = 0; i < 3 * (kE + kF); ++i) v[i] = (uint16_t) (((rng() & 1) << 15) | (0x2c00 + (rng() & 0x7ff)));   // +-1/16 .. 1/4
        Wg.push_back(weights(l.gu_type, b.data(), (uint8_t*) v, kE, kF));
        Wu.push_back(weights(l.gu_type, b.data() + d.up_off, (uint8_t*) (v + kE + kF), kE, kF));
        Wd.push_back(weights(l.d_type, b.data() + d.down_off, (uint8_t*) (v + 2 * (kE + kF)), kF, kE));
        uint8_t* p = nullptr;
        ck(cudaMalloc(&p, b.size() + 4096));
        ck(cudaMemcpy(p, b.data(), b.size(), cudaMemcpyHostToDevice));
        L.push_back(l), blobs.push_back(std::move(b)), dev.push_back(p), desc.push_back(d);
    }
    // the reference outputs of every expert on every row
    const int R = 13;
    std::vector<float> x((size_t) R * kE);
    for (auto& v : x) v = 0.3f * gauss(rng);
    std::vector<std::vector<double>> want((size_t) n, std::vector<double>((size_t) R * kE));
    for (int e = 0; e < n; ++e)
        for (int r = 0; r < R; ++r) {
            std::vector<double> h((size_t) kF);
            for (int i = 0; i < kF; ++i) {
                double g = 0, u = 0;
                for (int j = 0; j < kE; ++j) {
                    g += Wg[(size_t) e][(size_t) i * kE + j] * x[(size_t) r * kE + j];
                    u += Wu[(size_t) e][(size_t) i * kE + j] * x[(size_t) r * kE + j];
                }
                h[(size_t) i] = g / (1 + std::exp(-g)) * u;
            }
            for (int i = 0; i < kE; ++i) {
                double y = 0;
                for (int j = 0; j < kF; ++j) y += Wd[(size_t) e][(size_t) i * kF + j] * h[(size_t) j];
                want[(size_t) e][(size_t) r * kE + i] = y;
            }
        }
    for (int e = 0; e < n; ++e) {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(L[(size_t) e].gu_type, L[(size_t) e].d_type, kE, kF, f, err)) {
            std::printf("native_fmt: %s\n", err.c_str());
            return 1;
        }
        if (f.bytes != L[(size_t) e].bytes) report("the CPU's blob size", 1, 0);
        std::vector<float> h((size_t) 5 * kF), y((size_t) 5 * kE);
        const void *xp[5], *hp[5];
        float *hq[5], *yp[5];
        for (int t = 0; t < 5; ++t) xp[t] = &x[(size_t) t * kE], hq[t] = &h[(size_t) t * kF], hp[t] = hq[t], yp[t] = &y[(size_t) t * kE];
        cpu::native_gu_rows(f, blobs[(size_t) e].data(), xp, 5, hq, 0, kF);
        cpu::native_down_rows(f, blobs[(size_t) e].data(), hp, 5, yp, 0, kE);
        char what[64];
        std::snprintf(what, sizeof what, "CPU rows, %g / %g bits", rates[e][0] / 2.0, rates[e][1] / 2.0);
        report(what, rel(y.data(), want[(size_t) e].data(), y.size()), 2e-3);
    }
    // the grouped call on a window's plan; `uniform`: the last two and {8, 8} only, against the one-rate call
    for (const bool uniform : {false, true}) {
        const int pairs = R * kK, NE = 40;
        std::vector<int32_t> ids((size_t) pairs);
        std::vector<unsigned long long> tab((size_t) NE, 0);
        std::vector<bk::Exl3ExpertDesc> dd((size_t) NE);
        for (int e = 0; e < n; ++e)
            if (!uniform || (rates[e][0] == 8 && rates[e][1] == 8))
                tab[(size_t) (3 * e + 1)] = (unsigned long long) dev[(size_t) e], dd[(size_t) (3 * e + 1)] = desc[(size_t) e];
        for (int r = 0; r < R; ++r)
            for (int j = 0; j < kK; ++j) ids[(size_t) r * kK + j] = (r * 7 + j * 3 + 1) % NE;
        int32_t *d_ids, *start, *ng, *dst, *tok;
        unsigned long long *d_tab, *ptr;
        bk::Exl3ExpertDesc* d_desc;
        float *d_x, *out;
        void* scr;
        const size_t scr_b = bk::exl3_expert_scratch_bytes(pairs, kE, kF);
        ck(cudaMalloc(&d_ids, pairs * 4)), ck(cudaMalloc(&start, (pairs + 2) * 4)), ck(cudaMalloc(&ng, 4)), ck(cudaMalloc(&dst, pairs * 4));
        ck(cudaMalloc(&tok, pairs * 4)), ck(cudaMalloc(&d_tab, NE * 8)), ck(cudaMalloc(&ptr, pairs * 8));
        ck(cudaMalloc(&d_desc, NE * sizeof(dd[0]))), ck(cudaMalloc(&d_x, x.size() * 4)), ck(cudaMalloc(&out, (size_t) pairs * kE * 4)), ck(cudaMalloc(&scr, scr_b));
        ck(cudaMemcpy(d_ids, ids.data(), pairs * 4, cudaMemcpyHostToDevice)), ck(cudaMemcpy(d_tab, tab.data(), NE * 8, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_desc, dd.data(), NE * sizeof(dd[0]), cudaMemcpyHostToDevice)), ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        cudaStream_t st;
        ck(cudaStreamCreate(&st));
        for (const bool mixed : {true, false}) {
            if (!mixed && !uniform) continue;
            const auto run = [&] {
                bk::moe_plan(d_ids, R, kK, NE, d_tab, ptr, start, ng, dst, tok, st);
                if (mixed) {
                    bk::PdlScope ps(true);
                    bk::exl3_expert_grouped_v8_dev(kE, kF, d_desc, d_ids, ptr, start, ng, dst, tok, std::min(pairs, NE), pairs, d_x,
                                                   scr, out, st, 0, 0.f, true);
                } else
                    bk::native_expert_grouped(L[3], ptr, start, ng, dst, tok, std::min(pairs, NE), pairs, d_x, scr, out, st);
            };
            ck(cudaMemset(out, 0, (size_t) pairs * kE * 4));
            run();
            ck(cudaStreamSynchronize(st));
            std::vector<float> got((size_t) pairs * kE);
            ck(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost));
            double worst = 0;
            int seen = 0, stray = 0;
            for (int p = 0; p < pairs; ++p) {
                const int e = ids[(size_t) p];
                if (tab[(size_t) e]) {
                    worst = std::max(worst, rel(&got[(size_t) p * kE], &want[(size_t) ((e - 1) / 3)][(size_t) (p / kK) * kE], kE));
                    ++seen;
                } else
                    for (int i = 0; i < kE; ++i) stray += got[(size_t) p * kE + i] != 0.0f;
            }
            std::printf("%d entries of %d, %d values written outside them\n", seen, pairs, stray);
            report(!mixed ? "GPU grouped, the one-rate call" : uniform ? "GPU grouped, the mixed call at one rate" : "GPU grouped, eight rate pairs in one call", worst, 1e-4);
            if (stray) report("rows of another table's experts", 1, 0);
            cudaEvent_t a, b;
            ck(cudaEventCreate(&a)), ck(cudaEventCreate(&b));
            ck(cudaEventRecord(a, st));
            for (int i = 0; i < 500; ++i) run();
            ck(cudaEventRecord(b, st)), ck(cudaEventSynchronize(b));
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, a, b));
            std::printf("  a window of %d entries: %.1f us\n", seen, ms * 1000 / 500);
        }
    }
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
