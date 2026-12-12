// test_ds41_exl3 <dir> <n_layers> <n_experts> <n_embd> <n_ff> - G1 of the STRATA_EXL3 overlay (slice ds41-exl3-s4a):
// parse + validate <dir>/experts.exl3 + <dir>/exl3_experts.txt with the engine's own parser (ds41_exl3_parse), which
// checks every index row (bounds, no duplicate, cb == 2, k2 3..16, gate/up share k2), the three 16-B record headers
// of every blob (magic / k / n / k2 / cb), the record sizes against record_bytes(), and the blob inside the file.
// Prints the class mix and PASS / FAIL; exit 0 = the sidecar the engine would accept.
#include "ds41_moe.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

using namespace strata::v41;

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: %s <dir> <n_layers> <n_experts> <n_embd> <n_ff>\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    const int64_t NL = std::atoll(argv[2]), NE = std::atoll(argv[3]), D = std::atoll(argv[4]), FF = std::atoll(argv[5]);
    std::vector<Ds41Exl3Ent> ent;
    std::string err;
    if (!ds41_exl3_parse(dir, NL, NE, D, FF, ent, err)) {
        std::fprintf(stderr, "FAIL: %s\n", err.c_str());
        return 1;
    }
    std::map<std::pair<int, int>, int64_t> mix;
    uint64_t bytes = 0;
    int64_t ulayers[64] = {}, uly = 0;
    for (const Ds41Exl3Ent& x : ent) {
        ++mix[{x.k2_gu, x.k2_dn}];
        bytes += x.bytes;
        if (uly == 0 || ulayers[uly - 1] != x.layer) {
            if (uly < 64) ulayers[uly++] = x.layer;
        }
    }
    std::printf("EXL3 sidecar %s: %zu experts, %.3f GiB of records, %zu layer(s)", dir.c_str(), ent.size(),
                (double) bytes / 1073741824.0, (size_t) uly);
    if (uly > 0) {
        std::printf(" (%lld", (long long) ulayers[0]);
        for (int64_t i = 1; i < uly && i < 16; ++i) std::printf(", %lld", (long long) ulayers[i]);
        std::printf("%s)", uly > 16 ? ", ..." : "");
    }
    std::printf("\n");
    for (const auto& m : mix)
        std::printf("  class k2 %d/%d (%d gate+up, %d down): %lld experts\n", m.first.first, m.first.second,
                    m.first.first, m.first.second, (long long) m.second);
    const Ds41Exl3Ent& a = ent.front();
    std::printf("  first: layer %lld expert %lld off %llu bytes %llu rec_g %zu rec_d %zu (gate k2=%d down k2=%d)\n",
                (long long) a.layer, (long long) a.expert, (unsigned long long) a.off, (unsigned long long) a.bytes,
                a.rec_g, a.rec_d, a.k2_gu, a.k2_dn);
    std::printf("  blob sizes: record(gate)=%zu record(down)=%zu at D=%lld FF=%lld\n",
                ds41_exl3_record_bytes(D, FF, a.k2_gu), ds41_exl3_record_bytes(FF, D, a.k2_dn), (long long) D, (long long) FF);
    std::printf("PASS\n");
    return 0;
}
