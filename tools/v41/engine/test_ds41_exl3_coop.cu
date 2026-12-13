// test_ds41_exl3_coop: exl3::expert_coop (exllamav3's fused MoE kernels) against exl3::expert_grouped on real XQ-EXL3 expert
// blobs (an xql3 cache dir of eEEE_<k2gu>_<k2dn>.bin files: gate | up | down records).  Per class and shape: max |diff| /
// max |ref| over every output row, plus us per launch for both kernels.  13 Dec 2026.
//
//   test_ds41_exl3_coop --cache DIR [--device N] [--iters 200] [--limit 10]
//
// PASS: every case rel err <= 2e-2 (fp16 activations / weight rounding differ between the kernels; not bit-equal) and finite.
#include "strata/kernels/exl3.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace x3 = strata::kernels::exl3;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

int main(int argc, char** argv) {
    std::string cache;
    int device = 0, iters = 200;
    float limit = 10.0f;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&] { return std::string(argv[++i]); };
        if (a == "--cache") cache = nx();
        else if (a == "--device") device = std::atoi(nx().c_str());
        else if (a == "--iters") iters = std::atoi(nx().c_str());
        else if (a == "--limit") limit = (float) std::atof(nx().c_str());
    }
    if (cache.empty()) { std::fprintf(stderr, "--cache DIR required\n"); return 2; }
    CK(cudaSetDevice(device));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, device));
    // class "k2gu_k2dn" -> files
    std::map<std::string, std::vector<std::string>> cls;
    DIR* d = opendir(cache.c_str());
    if (!d) { std::perror("cache"); return 2; }
    while (dirent* de = readdir(d)) {
        std::string n = de->d_name;
        if (n.size() < 6 || n[0] != 'e' || n.substr(n.size() - 4) != ".bin") continue;
        const size_t u = n.find('_');
        cls[n.substr(u + 1, n.size() - 4 - u - 1)].push_back(cache + "/" + n);
    }
    closedir(d);
    const int H = 5120, F = 2304;
    std::printf("device %d %s, cache %s, limit %.1f\n", device, prop.name, cache.c_str(), limit);
    cudaStream_t s; CK(cudaStreamCreate(&s));
    const int cap = 64;
    void* d_coop; CK(cudaMalloc(&d_coop, x3::expert_coop_scratch_bytes(cap, H, F)));
    CK(x3::expert_coop_init_scratch(d_coop, cap, H, F, s));
    float* d_scr; CK(cudaMalloc(&d_scr, x3::expert_scratch_floats(cap, H, F) * 4));
    int* d_bad; CK(cudaMalloc(&d_bad, 4)); CK(cudaMemset(d_bad, 0, 4));
    bool all_ok = true;
    for (auto& kv : cls) {
        std::vector<std::string> fs = kv.second;
        std::sort(fs.begin(), fs.end());
        if (fs.size() < 8) continue;
        fs.resize(8);
        int k2g = 0, k2d = 0;
        std::sscanf(kv.first.c_str(), "%d_%d", &k2g, &k2d);
        std::vector<void*> blobs;
        for (auto& f : fs) {
            FILE* fp = std::fopen(f.c_str(), "rb");
            std::fseek(fp, 0, SEEK_END); const long sz = std::ftell(fp); std::fseek(fp, 0, SEEK_SET);
            std::vector<uint8_t> h((size_t) sz);
            if (std::fread(h.data(), 1, (size_t) sz, fp) != (size_t) sz) return 2;
            std::fclose(fp);
            void* dp; CK(cudaMalloc(&dp, (size_t) sz)); CK(cudaMemcpy(dp, h.data(), (size_t) sz, cudaMemcpyHostToDevice));
            blobs.push_back(dp);
        }
        // shapes: (tokens, experts per token): decode 1x6, verify 3x6, 5x8-like (5 tokens, 8 experts each), 1 entry
        struct Case { const char* name; int nt, ng; bool all; };
        const Case cases[] = {{"one", 1, 1, true}, {"decode6", 1, 6, true}, {"decode8", 1, 8, true}, {"verify3x6", 3, 6, false},
                              {"verify5x8", 5, 8, true}};
        for (const Case& c : cases) {
            std::mt19937 rng(1234 + c.nt * 10 + c.ng);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> hx((size_t) c.nt * H);
            for (float& v : hx) v = nd(rng);
            // groups: ng experts; entries: for each group the tokens routing to it (all, or a random half >= 1)
            std::vector<unsigned long long> ptr;
            std::vector<int32_t> start, dst, tok;
            for (int g = 0; g < c.ng; ++g) {
                ptr.push_back((unsigned long long) (uintptr_t) blobs[(size_t) g]);
                start.push_back((int32_t) dst.size());
                for (int t = 0; t < c.nt; ++t) {
                    if (!c.all && t != g % c.nt && (rng() & 1)) continue;
                    tok.push_back(t);
                    dst.push_back((int32_t) dst.size());
                }
            }
            start.push_back((int32_t) dst.size());
            const int ne = (int) dst.size(), ng = c.ng;
            float *d_x, *d_o1, *d_o2; unsigned long long* d_ptr; int32_t *d_st, *d_ng, *d_dst, *d_tok;
            CK(cudaMalloc(&d_x, hx.size() * 4)); CK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_o1, (size_t) ne * H * 4)); CK(cudaMalloc(&d_o2, (size_t) ne * H * 4));
            CK(cudaMalloc(&d_ptr, 8 * ptr.size())); CK(cudaMemcpy(d_ptr, ptr.data(), 8 * ptr.size(), cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_st, 4 * start.size())); CK(cudaMemcpy(d_st, start.data(), 4 * start.size(), cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_ng, 4)); CK(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_dst, 4 * ne)); CK(cudaMemcpy(d_dst, dst.data(), 4 * ne, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_tok, 4 * ne)); CK(cudaMemcpy(d_tok, tok.data(), 4 * ne, cudaMemcpyHostToDevice));
            auto run_ref = [&] {
                CK(x3::expert_grouped(d_ptr, d_st, d_ng, d_dst, d_tok, ng, ne, d_x, H, H, F, d_scr, d_o1, s, limit));
            };
            auto run_coop = [&] {
                CK(x3::expert_coop(d_ptr, d_st, ng, d_dst, d_tok, ne, cap, d_x, H, H, F, k2g, k2d, d_coop, d_o2, s, limit, d_bad));
            };
            run_ref(); run_coop(); run_coop();
            CK(cudaStreamSynchronize(s));
            std::vector<float> o1((size_t) ne * H), o2((size_t) ne * H);
            CK(cudaMemcpy(o1.data(), d_o1, o1.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(o2.data(), d_o2, o2.size() * 4, cudaMemcpyDeviceToHost));
            double mx = 0, md = 0, se = 0, sr = 0;
            bool fin = true;
            for (size_t i = 0; i < o1.size(); ++i) {
                if (!std::isfinite(o2[i])) fin = false;
                mx = std::max(mx, (double) std::fabs(o1[i]));
                md = std::max(md, (double) std::fabs(o1[i] - o2[i]));
                se += (double) (o1[i] - o2[i]) * (o1[i] - o2[i]);
                sr += (double) o1[i] * o1[i];
            }
            const double rel = md / std::max(mx, 1e-12), rrms = std::sqrt(se / std::max(sr, 1e-30));
            cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
            float t_ref = 0, t_coop = 0;
            CK(cudaEventRecord(a, s)); for (int i = 0; i < iters; ++i) run_ref(); CK(cudaEventRecord(b, s));
            CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&t_ref, a, b));
            CK(cudaEventRecord(a, s)); for (int i = 0; i < iters; ++i) run_coop(); CK(cudaEventRecord(b, s));
            CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&t_coop, a, b));
            const bool ok = fin && rel <= 2e-2;
            all_ok = all_ok && ok;
            std::printf("class %-4s %-10s groups %d entries %2d: rel max %.2e rms %.2e %s | grouped %7.1f us  coop %7.1f us  (x%.2f)\n",
                        kv.first.c_str(), c.name, ng, ne, rel, rrms, ok ? "OK" : "FAIL", 1000.0 * t_ref / iters,
                        1000.0 * t_coop / iters, t_ref / std::max(t_coop, 1e-9f));
            for (void* p : {(void*) d_x, (void*) d_o1, (void*) d_o2, (void*) d_ptr, (void*) d_st, (void*) d_ng, (void*) d_dst,
                            (void*) d_tok}) cudaFree(p);
        }
        for (void* p : blobs) cudaFree(p);
    }
    int bad = 0; CK(cudaMemcpy(&bad, d_bad, 4, cudaMemcpyDeviceToHost));
    std::printf("non-mul1 records seen: %d\n%s\n", bad, all_ok && !bad ? "PASS" : "FAIL");
    return all_ok && !bad ? 0 : 1;
}
