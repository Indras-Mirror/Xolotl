// src/models/mistral5/prompt_split.hpp - which of a prompt layer's experts off the card the CPU computes and which cross the
// bus: both run at once, so the split aims for the two to end together.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace xolotl::models::mistral5::split {

/// The CPU pool's time for an expert of `rows` rows with 8 threads, measured on a Zen 3 (2.4 MB EXL3 and 3.3 MB MXFP4
/// blobs, a job of 1 to 8 rows): one read of its weights a job, then the rows' products.
constexpr double kJobUs = 62.0, kRowUs = 25.0;
constexpr int kJobRows = 8;

inline double cpu_us(int rows, int threads) {
    return ((rows + kJobRows - 1) / kJobRows * kJobUs + rows * kRowUs) * 8.0 / std::max(threads, 1);
}

struct Expert {
    int32_t id, rows;
    double bus_us;   ///< its copy to the card
};

/// Reorders `off` (the chosen experts off the card) so that its first n (returned) are the CPU's: those with the fewest rows
/// for their bytes, while the CPU's time stays within what is left to the bus and its rows within `cap`.
inline size_t cpu_part(std::vector<Expert>& off, int threads, int64_t cap) {
    std::sort(off.begin(), off.end(), [](const Expert& a, const Expert& b) {
        const double x = a.rows * b.bus_us, y = b.rows * a.bus_us;
        return x != y ? x < y : a.id < b.id;
    });
    double bus = 0, cpu = 0;
    for (const Expert& e : off) bus += e.bus_us;
    size_t n = 0;
    int64_t rows = 0;
    for (; n < off.size(); ++n) {
        cpu += cpu_us(off[n].rows, threads);
        bus -= off[n].bus_us;
        rows += off[n].rows;
        if (cpu > std::max(bus, off[n].bus_us) || rows > cap) break;
    }
    return n;
}

}  // namespace xolotl::models::mistral5::split
