// Routed IQ entries grouped by source, in router order within each expert.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5::iq {

constexpr int kGroup = 32, kEntries = 1024;

enum Home { Card, Ram, File };

struct Group {
    Home home;
    int first, n = 0;
    int32_t id[kGroup]{};
    int32_t start[kGroup + 2]{};
    unsigned long long ptr[kGroup]{};
};

struct Plan {
    std::vector<Group> groups;
    std::vector<int32_t> dst, tok;
    int used = 0;
};

template <class Locate>
Plan group_routes(const std::vector<int32_t>& choices, int experts, int k, int slots, Locate home_of) {
    if (k <= 0 || experts < 1 || slots < 0 || slots > kGroup) throw std::invalid_argument("invalid prompt geometry");
    Plan plan;
    auto& [groups, dst, tok, used] = plan;
    const int pairs = (int) choices.size();
    // The entry order within each expert is stable. The down projection scatters each result
    // straight to its original (row, route) position for the unchanged weighted reduction.
    std::vector<std::vector<int>> routes(experts);
    for (int i = 0; i < pairs; ++i) {
        const int e = choices[i];
        if (e < 0 || e >= experts) throw std::runtime_error("prompt router returned an invalid expert");
        routes[e].push_back(i);
    }
    std::array<std::vector<int>, 3> order;
    for (int e = 0; e < experts; ++e) {
        if (routes[e].empty()) continue;
        order[home_of(e)].push_back(e);
        ++used;
    }
    dst.reserve(pairs);
    tok.reserve(pairs);
    for (Home home : {Card, Ram, File}) {
        const int cap = home == Card ? kGroup : slots;
        if (cap == 0 && !order[home].empty()) throw std::runtime_error("missing prompt staging slots");
        for (int e : order[home]) {
            for (int i = 0; i < (int) routes[e].size();) {
                const int take = std::min(kEntries, (int) routes[e].size() - i);
                if (groups.empty() || groups.back().home != home || groups.back().n == cap ||
                    (int) dst.size() - groups.back().first + take > kEntries)
                    groups.push_back({home, (int) dst.size()});
                Group& h = groups.back();
                h.id[h.n++] = e;
                for (int end = i + take; i < end; ++i) {
                    const int pos = routes[e][i];
                    dst.push_back(pos);
                    tok.push_back(pos / k);
                }
                h.start[h.n] = h.start[h.n + 1] = (int) dst.size() - h.first;
            }
        }
    }
    return plan;
}

}  // namespace basalt::models::mistral5::iq
