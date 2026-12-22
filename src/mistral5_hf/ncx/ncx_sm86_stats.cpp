// ncx_sm86_stats.cpp - lists the routed-expert codec classes of a .strata pack (count, bytes, share of the p_hit weighted bytes).
// Tool of the nc-sm86 lane; build: g++ -O2 -I. ncx_sm86_stats.cpp ncx_pack.cpp libncx_zstd.a
#include "ncx_pack.hpp"

#include <cstdio>
#include <algorithm>
#include <map>

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    ncx::Pack pk;
    std::string err;
    if (!pk.open(argv[1], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    struct Acc { double n = 0, bytes = 0, hot = 0; };
    std::map<std::pair<int, int>, Acc> m;
    unsigned maxmag = 0;
    for (int i = 0; i < 2048; ++i) maxmag = pk.e8p[i] > maxmag ? pk.e8p[i] : maxmag;
    double tot = 0;
    for (auto& x : pk.experts) {
        auto& a = m[{x.c1, x.c2}];
        a.n += 1;
        a.bytes += x.bytes;
        a.hot += (double)x.bytes * x.p_hit;
        tot += (double)x.bytes * x.p_hit;
    }
    {
        double mn = 1e9, mx = 0, sm = 0;
        for (auto& x : pk.experts) { mn = std::min<double>(mn, x.p_hit); mx = std::max<double>(mx, x.p_hit); sm += x.p_hit; }
        std::printf("p_hit min %.5f mean %.5f max %.5f, sum per MoE layer %.3f\n", mn, sm / (double)pk.experts.size(), mx, sm / (double)pk.moe_ids.size());
    }
    for (auto& t : pk.tensors)
        if (t.name.rfind("sq.", 0) == 0) std::printf("tensor %s fmt %s code %d bytes %llu\n", t.name.c_str(), t.fmt.c_str(), t.code, (unsigned long long)t.bytes);
    if (const ncx::Tensor* t = pk.find("sq.expert_profile_strp")) {
        const uint8_t* p = pk.map + t->off;
        std::printf("STRP magic %.4s n %u\n", (const char*)p, *(const uint32_t*)(p + 4));
        double sum = 0, mx = 0;
        const uint32_t n = *(const uint32_t*)(p + 4);
        for (uint32_t i = 0; i < n; ++i) {
            const uint8_t* r = p + 8 + (size_t)i * 16;
            const float ph = *(const float*)(r + 4);
            sum += ph;
            mx = std::max<double>(mx, ph);
            if (i < 3) std::printf("  rec %u: layer_slot %u expert %u p_hit %.5f gate_mass %.5f slab %u\n", i, *(const uint16_t*)r, *(const uint16_t*)(r + 2), ph, *(const float*)(r + 8), *(const uint32_t*)(r + 12));
        }
        std::printf("STRP p_hit sum %.3f (per layer %.3f) max %.5f\n", sum, sum / 28.0, mx);
    }
    if (pk.sec_len[2] >= 57344) {  // Section 2 blob 0: strp_prior_f32 [28, 512]
        const float* f = (const float*)(pk.map + pk.sec_off[2]);
        std::printf("Section 2 (len %llu): first floats %.5f %.5f %.5f %.5f\n", (unsigned long long)pk.sec_len[2], f[0], f[1], f[2], f[3]);
        for (int l = 0; l < 3; ++l) { double s = 0, mx = 0; for (int e = 0; e < 512; ++e) { s += f[l * 512 + e]; mx = std::max<double>(mx, f[l * 512 + e]); } std::printf("  layer %d: sum %.4f max %.4f\n", l, s, mx); }
    }
    std::printf("experts %zu, e8p table max byte %u\n", pk.experts.size(), maxmag);
    for (auto& kv : m)
        std::printf("w1 code %d / w2 code %d : %6.0f experts, %7.3f GiB, %5.1f%% of the routing-weighted bytes\n", kv.first.first, kv.first.second, kv.second.n,
                    kv.second.bytes / 1073741824.0, 100.0 * kv.second.hot / tot);
    return 0;
}
