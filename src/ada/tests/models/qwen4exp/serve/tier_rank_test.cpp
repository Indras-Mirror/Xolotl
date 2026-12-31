// SwapRanker::sized: experts of several sizes, slots of several sizes, any layer.
#include "models/qwen4exp/serve/tier_rank.hpp"

#include <cstdio>
#include <random>
#include <set>

using namespace xolotl::models::qwen4exp::serve;

static int failed = 0;
static void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    failed += !ok;
}

int main() {
    // 2 layers of 4 experts; slots 0..3 hold layer 0's experts 0, 1 and layer 1's experts 0, 1
    std::vector<float> use{0, 9, 0, 8, 1, 0, 0, 0};
    std::vector<int32_t> res{0, 1, -1, -1, 2, 3, -1, -1}, prof{0, 1, 2, 3, 4, 5, 6, 7}, peer;
    std::vector<int64_t> bytes{100, 100, 100, 200, 200, 300, 100, 100}, room{100, 100, 200, 300};
    std::vector<uint8_t> held;
    SwapRanker r;
    std::vector<Swap> s;
    const auto in = [&] { return SwapRankInput{2, 4, use, res, prof, peer, held, bytes, room}; };
    r.sized(in(), 8, 16, s);
    check(s.size() == 1 && s[0].layer == 0 && s[0].in == 3 && s[0].lout == 1 && s[0].out == 1,
          "a hot expert takes the coldest slot it fits, in another layer (its own layer has only smaller ones)");
    held.assign(8, 0);
    held[5] = 1;
    r.sized(in(), 8, 16, s);
    check(s.size() == 1 && s[0].lout == 1 && s[0].out == 0, "a reserved expert keeps its slot, the next one that fits goes");
    held.clear();
    bytes[3] = 400;
    r.sized(in(), 8, 16, s);
    check(s.empty(), "no slot has the room: no swap");
    bytes[3] = 200;
    use[3] = 2;
    r.sized(in(), 8, 16, s);
    check(s.empty(), "a lukewarm expert stays where it is");

    // random tables: every swap fits, nobody is named twice, the usage always rises, the cap holds
    std::mt19937 g(7);
    bool fits = true, once = true, gains = true, capped = true, sat = true;
    for (int round = 0; round < 200; ++round) {
        const int n = 40 * 256;
        use.assign(n, 0); res.assign(n, -1); prof.resize(n); bytes.resize(n); room.clear();
        for (int i = 0; i < n; ++i) {
            prof[i] = i;
            bytes[i] = 1000 + 100 * (int64_t) (g() % 14);
            use[i] = g() % 3 ? 0.0f : (float) (g() % 1000) / 50.0f;
            if (g() % 2) { res[i] = (int32_t) room.size(); room.push_back(bytes[i] + 256 * (int64_t) (g() % 2)); }
        }
        const size_t cap = 1 + g() % 32;
        std::set<int> a, b;
        SwapRankInput big{40, 256, use, res, prof, peer, held, bytes, room};
        const bool many = r.sized(big, cap, 16, s);
        for (const Swap& x : s) {
            const int i = x.layer * 256 + x.in, o = x.lout * 256 + x.out;
            fits &= res[i] < 0 && res[o] >= 0 && bytes[i] <= room[res[o]];
            gains &= use[i] >= use[o] + 2.5f && use[i] * bytes[i] > use[o] * bytes[o];
            once &= a.insert(i).second && b.insert(o).second;
        }
        capped &= s.size() <= cap;
        sat &= many;   // thousands of hot misses: always a full round
    }
    check(fits, "random: every expert fits its slot");
    check(once, "random: nobody is swapped twice in a round");
    check(gains, "random: every swap saves CPU work");
    check(capped, "random: the cap holds");
    check(sat, "random: a full round says so");
    return failed != 0;
}
