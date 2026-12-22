// include/basalt/core/expert_map.hpp - a model's routed experts as the server's expert map draws them: where each one
// lives and how often decode looks it up.
//
// Every (layer, expert) pair counts, numbered layer-major (layer * n_expert + expert) over T = n_layers * n_expert
// pairs (a split model's tiers in model layer order). The map has kExpertMapCells cells (fewer pairs: one cell each),
// and cell c holds the pairs [floor(c * T / cells), floor((c + 1) * T / cells)): a cell may span the end of one layer
// and the start of the next. A cell's lookups are the sum of its pairs'. Its home is where its work costs: the slowest
// tier that serves more than a quarter of the cell's lookups since the last map (Vram < Peer < Ram < File); a cell
// nothing looked up takes the slowest tier that holds more than a quarter of its experts. (No tier above a quarter:
// an even four-way split: the slowest tier that holds any.)
// Counting is an increment per looked-up pair, on the thread that looks them up, and only once the server has asked
// for the map.
//
// A dense model has no experts: its weights go on the same map (weight_map_build), the cells equal slices of the
// layers' weight bytes laid end to end, each one's home where most of its bytes live.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::core {

/// Where an expert lives, as the map draws it.
enum class ExpertHome : uint8_t { Vram = 0, Peer = 1, Ram = 2, File = 3 };

/// The cells every map has (the page draws a block of 36 x 16).
constexpr int kExpertMapCells = 576;

/// The cells of a map over `total` pairs (or bytes): kExpertMapCells, or one per pair when there are fewer.
inline int expert_map_cells(int64_t total) { return total <= 0 ? 0 : total < kExpertMapCells ? (int) total : kExpertMapCells; }

/// The first pair of cell c (cell c holds [begin(c), begin(c + 1))); begin(cells) is `total`.
inline int64_t expert_map_begin(int64_t total, int c) {
    const int cells = expert_map_cells(total);
    return cells <= 0 ? 0 : (int64_t) c * total / cells;   // c <= 576: fits 64 bits for any model
}

/// The cell's home from its lookups and its experts per tier: the slowest tier above a quarter of the lookups, with
/// none, above a quarter of the experts.
inline uint8_t expert_map_home(const uint64_t look[4], const uint64_t held[4]) {
    uint64_t sl = 0, sh = 0;
    for (int h = 0; h < 4; ++h) sl += look[h], sh += held[h];
    const uint64_t* by = sl > 0 ? look : held;
    const uint64_t sum = sl > 0 ? sl : sh;
    for (int h = 3; h >= 0; --h)
        if (by[h] * 4 > sum) return (uint8_t) h;
    for (int h = 3; h >= 0; --h)
        if (by[h] > 0) return (uint8_t) h;
    return 0;
}

/// The map's cells over every pair: `pair_home[p]` (core::ExpertHome) and `lookups[p]` (the lookups since the last
/// map; empty: none) give each cell's home and its summed lookups.
inline void expert_map_build(const std::vector<uint8_t>& pair_home, const std::vector<uint32_t>& lookups,
                             std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    const int64_t total = (int64_t) pair_home.size();
    const int cells = expert_map_cells(total);
    homes.assign((size_t) cells, 0);
    routed.assign((size_t) cells, 0u);
    for (int c = 0; c < cells; ++c) {
        uint64_t look[4] = {0, 0, 0, 0}, held[4] = {0, 0, 0, 0}, sum = 0;
        for (int64_t p = expert_map_begin(total, c); p < expert_map_begin(total, c + 1); ++p) {
            const int h = std::min<int>(pair_home[(size_t) p], 3);
            const uint64_t n = (size_t) p < lookups.size() ? lookups[(size_t) p] : 0;
            ++held[h];
            look[h] += n;
            sum += n;
        }
        homes[(size_t) c] = expert_map_home(look, held);
        routed[(size_t) c] = (uint32_t) std::min<uint64_t>(sum, 0xffffffffu);
    }
}

/// A dense model's weights as the map: `bytes[i]` and `home[i]` are the weights of part i (a layer) in order, laid
/// end to end; cell c covers the bytes [c * B / cells, (c + 1) * B / cells) of B (cells as for pairs) and its home is where most of them live
/// (a tie goes to the slower tier). Every count is 0.
inline void weight_map_build(const std::vector<uint64_t>& bytes, const std::vector<uint8_t>& home,
                             std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    uint64_t B = 0;
    for (const uint64_t b : bytes) B += b;
    const int cells = expert_map_cells((int64_t) B);
    homes.assign((size_t) cells, 0);
    routed.assign((size_t) cells, 0u);
    size_t part = 0;
    uint64_t part_end = bytes.empty() ? 0 : bytes[0];   // the end offset of `part`
    for (int c = 0; c < cells; ++c) {
        const uint64_t lo = (uint64_t) c * B / cells, hi = (uint64_t) (c + 1) * B / cells;   // 576 x the bytes fits 64 bits
        uint64_t n[4] = {0, 0, 0, 0}, at = lo;
        while (at < hi) {
            while (part_end <= at && part + 1 < bytes.size()) part_end += bytes[++part];
            const uint64_t take = std::min(hi, part_end) - at;
            n[std::min<int>(part < home.size() ? home[part] : 0, 3)] += take;
            at += take;
        }
        int best = 0;
        for (int h = 1; h < 4; ++h)
            if (n[h] >= n[best]) best = h;
        homes[(size_t) c] = (uint8_t) best;
    }
}

/// The lookups of every pair since the last take().
class ExpertMapTally {
public:
    /// Starts counting the pairs of n_layers * n_expert (again from zero).
    void open(int n_layers, int n_expert) {
        n_expert_ = n_expert;
        total_ = n_layers > 0 && n_expert > 0 ? (int64_t) n_layers * n_expert : 0;
        n_.assign((size_t) total_, 0);
    }
    bool is_open() const { return !n_.empty(); }
    int64_t total() const { return total_; }
    /// One lookup of (layer, e); nothing before open().
    void note(int layer, int e) {
        if (n_.empty()) return;
        ++n_[(size_t) layer * (size_t) n_expert_ + (size_t) e];
    }
    /// The counts since the last take, per pair; they start again from zero.
    void take(std::vector<uint32_t>& lookups) {
        lookups.assign(n_.begin(), n_.end());
        std::fill(n_.begin(), n_.end(), 0u);
    }

private:
    int n_expert_ = 0;
    int64_t total_ = 0;
    std::vector<uint32_t> n_;
};

}  // namespace basalt::core
