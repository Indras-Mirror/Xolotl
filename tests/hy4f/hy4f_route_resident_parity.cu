// hy4f_route_resident_parity - kd_router16 (src/hy4f/hy4f_dkern.cuh) with HY4F_ROUTE_RESIDENT's residency bias
// against a host reference of the same rule.  Synthetic logits/bias/residency, no model.  The sigmoid probabilities
// come from a device kernel using the router's exact expression, so the reference only re-does the selection, the
// swaps and the normalisation; ids must match exactly and weights bit for bit.  Also checks that the bias off
// (n_res = -1) and the bias on with nothing to swap give the exact top-16.
// Build (standalone): nvcc -std=c++17 -O2 -arch=sm_86 -I src/hy4f -I include -I third_party/ggml \
//   tests/hy4f/hy4f_route_resident_parity.cu -o hy4f_route_resident_parity
// the same include prefix as src/hy4f/hy4f.cu (the .cuh files are not self-contained)
#include <cstdio>
#include "hy4f.hpp"
#include "hy4f_kern.cuh"
#include "hy4f_select.cuh"
#include "hy4f_bkern.cuh"
#include "hy4f_mqa.cuh"
#include "hy4f_index_packed.cuh"
#include "hy4f_score_select.cuh"
#include "hy4f_swa_prefill.cuh"
#include "hy4f_dsa_prefill.cuh"
#include "hy4f_dkern.cuh"
using namespace strata::hy4f::kern;

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

__global__ void probs_k(const float* logits, float* prob, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) prob[i] = 1.0f / (1.0f + expf(-logits[i]));   // == kd_router16's expression
}

struct Ref { int id[16]; float w[16]; int tail, swaps, before; };

static Ref reference(const float* prob, const float* bias, float scale, const unsigned char* res, bool biased, float margin,
                     int rank_lo) {
    float sc[512];
    for (int i = 0; i < 512; ++i) sc[i] = bias ? prob[i] + bias[i] : prob[i];
    int order[512];
    for (int i = 0; i < 512; ++i) order[i] = i;
    std::sort(order, order + 512, [&](int a, int b) { return sc[a] != sc[b] ? sc[a] > sc[b] : a < b; });
    Ref r{};
    for (int k = 0; k < 16; ++k) r.id[k] = order[k];
    if (biased) {
        bool used[512] = {};
        for (int k = 0; k < 16; ++k) used[r.id[k]] = true, r.before += !res[r.id[k]];
        for (int k = rank_lo; k < 16; ++k) {
            const int e = r.id[k];
            if (res[e]) continue;
            ++r.tail;
            int bi = -1;
            for (int f = 0; f < 512; ++f)
                if (res[f] && !used[f] && (bi < 0 || sc[f] > sc[bi])) bi = f;
            if (bi >= 0 && sc[e] - sc[bi] <= margin) r.id[k] = bi, used[bi] = true, ++r.swaps;
        }
    }
    double sum = 0.0;
    for (int k = 0; k < 16; ++k) sum += (double) prob[r.id[k]];
    const float norm = (float) (1.0 / std::fmax(sum, 6.103515625e-5));
    for (int k = 0; k < 16; ++k) r.w[k] = (float) ((double) prob[r.id[k]] * norm * scale);
    return r;
}

// --bench: one token (decode), the kernel's time with the bias off / on (nres 256, margin inf, ranks 8..15)
static int bench(const float* d_l, const float* d_b, int* d_loc, float* d_w, const int* d_sidx) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int on = 0; on < 2; ++on) {
        for (int it = 0; it < 2000; ++it)
            kd_router16<<<1, 512>>>(d_l, d_b, 1.0f, 0, 512, d_loc, d_w, nullptr, nullptr, nullptr, nullptr,
                                    on ? 256 : -1, d_sidx, 1e30f, 8, false);
        CK(cudaEventRecord(a));
        const int n = 20000;
        for (int it = 0; it < n; ++it)
            kd_router16<<<1, 512>>>(d_l, d_b, 1.0f, 0, 512, d_loc, d_w, nullptr, nullptr, nullptr, nullptr,
                                    on ? 256 : -1, d_sidx, 1e30f, 8, false);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        std::printf("kd_router16 T=1 bias %s: %.2f us/launch (back to back)\n", on ? "on " : "off", ms * 1000.0f / n);
    }
    return 0;
}

// HY4F_ROUTE_TAIL_SKIP in k_split_lane (no mail: every kept group lands in list A).  Random groups over T tokens x 16
// ranks; checks list A = the kept groups in order with their slots, local = -1 exactly on the dropped groups' slots,
// and the counters.  Returns the number of failing cases.
static int tail_skip_cases(std::mt19937& rng, long long* dropped_total) {
    const int K = 16;
    int *d_ng, *d_exp, *d_off, *d_slot, *d_an, *d_aexp, *d_aoff, *d_aslot, *d_bn, *d_boff, *d_bslot, *d_info, *d_loc, *d_sidx;
    unsigned long long* d_bptr;
    unsigned* d_seq;
    CK(cudaMalloc(&d_ng, 4)); CK(cudaMalloc(&d_exp, 512 * 4)); CK(cudaMalloc(&d_off, 513 * 4)); CK(cudaMalloc(&d_slot, 512 * 4));
    CK(cudaMalloc(&d_an, 4)); CK(cudaMalloc(&d_aexp, 512 * 4)); CK(cudaMalloc(&d_aoff, 513 * 4)); CK(cudaMalloc(&d_aslot, 512 * 4));
    CK(cudaMalloc(&d_bn, 4)); CK(cudaMalloc(&d_boff, 513 * 4)); CK(cudaMalloc(&d_bslot, 512 * 4)); CK(cudaMalloc(&d_info, 600 * 4));
    CK(cudaMalloc(&d_loc, 512 * 4)); CK(cudaMalloc(&d_sidx, 512 * 4)); CK(cudaMalloc(&d_bptr, 512 * 8)); CK(cudaMalloc(&d_seq, 4));
    int bad = 0;
    for (int c = 0; c < 400; ++c) {
        const int T = 1 + (int) (rng() % 6), skip = c % 5 == 4 ? 1 << 30 : (int) (rng() % 17), n_res = (int) (rng() % 512);
        // routing: each token picks 16 distinct experts in rank order; groups = distinct experts in first-seen order
        std::vector<int> loc(T * K), gexp, goff{0}, gslot;
        std::vector<std::vector<int>> members;
        for (int t = 0; t < T; ++t) {
            const int m = 64 + (int) (rng() % 448);   // the token picks 16 distinct experts among the first m: skewed
            std::vector<int> pool(m);
            for (int i = 0; i < m; ++i) pool[i] = i;
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int k = 0; k < K; ++k) loc[t * K + k] = pool[k];
        }
        for (int sl = 0; sl < T * K; ++sl) {
            int g = (int) (std::find(gexp.begin(), gexp.end(), loc[sl]) - gexp.begin());
            if (g == (int) gexp.size()) gexp.push_back(loc[sl]), members.emplace_back();
            members[g].push_back(sl);
        }
        for (auto& m : members) { for (int sl : m) gslot.push_back(sl); goff.push_back((int) gslot.size()); }
        std::vector<int> sidx(512, -1);
        for (int i = 0; i < 512; ++i) if (rng() % 9 == 0) sidx[i] = 1;
        const int ng = (int) gexp.size();
        CK(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_exp, gexp.data(), ng * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_off, goff.data(), (ng + 1) * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_slot, gslot.data(), gslot.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_loc, loc.data(), loc.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sidx, sidx.data(), 512 * 4, cudaMemcpyHostToDevice));
        const unsigned long long zero[2] = {};
        CK(cudaMemcpyToSymbol(g_hy4_tail_skip, zero, sizeof zero));
        k_split_lane<<<1, 256>>>(d_ng, d_exp, d_off, d_slot, n_res, n_res, nullptr, nullptr, d_an, d_aexp, d_aoff, d_aslot,
                                 d_bn, d_bptr, d_boff, d_bslot, nullptr, d_seq, d_info, nullptr, 0, T, 0, 0, d_sidx, 0, 0,
                                 skip, K, d_loc);
        CK(cudaGetLastError());
        int an;
        std::vector<int> aexp(512), aoff(513), aslot(512), gloc(T * K);
        CK(cudaMemcpy(&an, d_an, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(aexp.data(), d_aexp, 512 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(aoff.data(), d_aoff, 513 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(aslot.data(), d_aslot, 512 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gloc.data(), d_loc, gloc.size() * 4, cudaMemcpyDeviceToHost));
        unsigned long long st[2];
        CK(cudaMemcpyFromSymbol(st, g_hy4_tail_skip, sizeof st));
        // reference
        std::vector<int> rexp, roff{0}, rslot, rloc = loc;
        unsigned long long rg = 0, rs = 0;
        for (int g = 0; g < ng; ++g) {
            const int e = gexp[g];
            const bool host = e >= n_res && sidx[e] < 0;
            int best = K;
            for (int sl : members[g]) best = std::min(best, sl % K);
            if (skip < K && host && best >= skip) {
                for (int sl : members[g]) rloc[sl] = -1;
                ++rg, rs += members[g].size();
                continue;
            }
            rexp.push_back(sidx[e] >= 0 ? sidx[e] : e);
            for (int sl : members[g]) rslot.push_back(sl);
            roff.push_back((int) rslot.size());
        }
        bool ok = an == (int) rexp.size() && gloc == rloc && st[0] == rg && st[1] == rs;
        for (int g = 0; ok && g < an; ++g) ok = aexp[g] == rexp[g] && aoff[g] == roff[g];
        for (int i = 0; ok && i < (int) rslot.size(); ++i) ok = aslot[i] == rslot[i];
        if (!ok && bad < 3) std::printf("TAIL-SKIP MISMATCH case %d T %d skip %d n_res %d: groups %d vs %zu, skipped %llu vs %llu\n",
                                        c, T, skip, n_res, an, rexp.size(), st[0], rg);
        bad += !ok;
        *dropped_total += (long long) rg;
    }
    return bad;
}

int main(int argc, char** argv) {
    const bool want_bench = argc > 1 && !std::strcmp(argv[1], "--bench");
    const int T = 256;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::uniform_real_distribution<float> ub(-0.05f, 0.05f);
    std::vector<float> logits((size_t) T * 512), bias(512);
    float *d_l, *d_p, *d_b, *d_w;
    int *d_loc, *d_sidx;
    CK(cudaMalloc(&d_l, logits.size() * 4));
    CK(cudaMalloc(&d_p, logits.size() * 4));
    CK(cudaMalloc(&d_b, 512 * 4));
    CK(cudaMalloc(&d_w, (size_t) T * 16 * 4));
    CK(cudaMalloc(&d_loc, (size_t) T * 16 * 4));
    CK(cudaMalloc(&d_sidx, 512 * 4));
    std::vector<float> prob(logits.size()), w((size_t) T * 16);
    std::vector<int> loc((size_t) T * 16);
    int cases = 0, bad = 0;
    unsigned long long total_swaps = 0;
    const float margins[] = {0.0f, 0.01f, 0.05f, 0.2f, 1e30f};
    const int los[] = {0, 8, 12, 16};
    const int nres_list[] = {-1, 0, 64, 256, 511, 512};
    if (want_bench) {
        for (auto& x : logits) x = nd(rng);
        for (auto& x : bias) x = ub(rng);
        std::vector<int> sidx(512, -1);
        CK(cudaMemcpy(d_l, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_b, bias.data(), 512 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sidx, sidx.data(), 512 * 4, cudaMemcpyHostToDevice));
        return bench(d_l, d_b, d_loc, d_w, d_sidx);
    }
    for (int trial = 0; trial < 6; ++trial) {
        for (auto& x : logits) x = nd(rng);
        if (trial == 5) for (size_t i = 0; i < logits.size(); ++i) logits[i] = (float) ((i * 7919) % 13) * 0.25f;   // many ties
        for (auto& x : bias) x = trial % 2 ? ub(rng) : 0.0f;
        const bool use_bias = trial != 4;
        CK(cudaMemcpy(d_l, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_b, bias.data(), 512 * 4, cudaMemcpyHostToDevice));
        probs_k<<<(unsigned) (logits.size() + 255) / 256, 256>>>(d_l, d_p, (int) logits.size());
        CK(cudaMemcpy(prob.data(), d_p, logits.size() * 4, cudaMemcpyDeviceToHost));
        for (int nres : nres_list)
            for (int use_scratch = 0; use_scratch < 2; ++use_scratch)
                for (float margin : margins)
                    for (int lo : los) {
                        std::vector<int> sidx(512, -1);
                        if (use_scratch) for (int i = 0; i < 512; ++i) if (rng() % 5 == 0) sidx[i] = (int) (rng() % 100);
                        unsigned char res[512];
                        for (int i = 0; i < 512; ++i) res[i] = i < nres || sidx[i] >= 0;
                        CK(cudaMemcpy(d_sidx, sidx.data(), 512 * 4, cudaMemcpyHostToDevice));
                        const unsigned long long zero[4] = {};
                        CK(cudaMemcpyToSymbol(g_hy4_route_stats, zero, sizeof zero));
                        const float scale = 2.5f;
                        kd_router16<<<T, 512>>>(d_l, use_bias ? d_b : nullptr, scale, 0, 512, d_loc, d_w, nullptr, nullptr,
                                                nullptr, nullptr, nres, use_scratch ? d_sidx : nullptr, margin, lo, true);
                        CK(cudaGetLastError());
                        CK(cudaMemcpy(loc.data(), d_loc, loc.size() * 4, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(w.data(), d_w, w.size() * 4, cudaMemcpyDeviceToHost));
                        unsigned long long st[4];
                        CK(cudaMemcpyFromSymbol(st, g_hy4_route_stats, sizeof st));
                        unsigned long long et[4] = {};
                        int bad_case = 0;
                        for (int t = 0; t < T; ++t) {
                            const Ref r = reference(&prob[(size_t) t * 512], use_bias ? bias.data() : nullptr, scale, res,
                                                    nres >= 0, margin, lo);
                            et[0] += r.tail, et[1] += r.swaps, et[2] += r.before, et[3] += r.before - r.swaps;
                            for (int k = 0; k < 16; ++k) {
                                const float a = w[(size_t) t * 16 + k], b = r.w[k];
                                if (loc[(size_t) t * 16 + k] != r.id[k] || std::memcmp(&a, &b, 4)) {
                                    if (bad_case < 3)
                                        std::printf("MISMATCH trial %d nres %d scratch %d margin %g lo %d t %d k %d: id %d vs "
                                                    "%d, w %.9g vs %.9g\n", trial, nres, use_scratch, margin, lo, t, k,
                                                    loc[(size_t) t * 16 + k], r.id[k], a, b);
                                    ++bad_case;
                                }
                            }
                        }
                        if (nres >= 0 && std::memcmp(st, et, sizeof st)) {
                            std::printf("STATS MISMATCH trial %d nres %d margin %g lo %d: %llu %llu %llu %llu vs %llu %llu "
                                        "%llu %llu\n", trial, nres, margin, lo, st[0], st[1], st[2], st[3], et[0], et[1],
                                        et[2], et[3]);
                            ++bad_case;
                        }
                        total_swaps += et[1];
                        bad += bad_case != 0;
                        ++cases;
                    }
    }
    std::printf("hy4f_route_resident_parity: %d cases, %llu swaps, %d failing\n", cases, total_swaps, bad);
    long long dropped = 0;
    const int tbad = tail_skip_cases(rng, &dropped);
    std::printf("hy4f tail-skip: 400 cases, %lld groups skipped, %d failing\n", dropped, tbad);
    if (!dropped) { std::printf("no tail skips - that half proved nothing\n"); return 1; }
    bad += tbad;
    if (!total_swaps) { std::printf("no swaps - the test proved nothing\n"); return 1; }
    std::printf(bad ? "hy4f_route_resident_parity: FAIL\n" : "hy4f_route_resident_parity OK\n");
    return bad ? 1 : 0;
}
