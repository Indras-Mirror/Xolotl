// xolotl/model/image_sheet.hpp - a picture read as an overview and, when it is large, cols x rows parts of it in detail: its rows and where they lie.
#pragma once

#include "xolotl/model/adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace xolotl::model {

/// One block of embedding rows: start mark, the overview's rows, end mark; then for each part its start mark, rows and end mark, a line
/// break mark between two lines of parts. The marks are tokens (LoadRequest::sheet_marks); in the encoder's rows they are zeros.
struct ImageSheet {
    int across = 0, down = 0;             ///< the overview's rows
    int cols = 0, lines = 0;              ///< the parts, 0 x 0 without
    int part_across = 0, part_down = 0;   ///< each part's rows

    enum Mark { Start, End, PartStart, PartEnd, Break, kMarks };

    /// As the two numbers an embeddings file carries: `nx` below zero, eight bits for each figure.
    ImageGrid grid() const { return {-(across | cols << 8 | part_across << 16), down | lines << 8 | part_down << 16}; }
    static bool is(const ImageGrid& g) { return g.nx < 0 && g.ny > 0; }
    static ImageSheet of(const ImageGrid& g) {
        const int x = -g.nx, y = g.ny;
        return {x & 255, y & 255, x >> 8 & 255, y >> 8 & 255, x >> 16 & 255, y >> 16 & 255};
    }
    bool fits() const { return std::max({across, down, cols, lines, part_across, part_down}) < 256 && across > 0 && down > 0; }
    int rows() const { return 2 + across * down + cols * lines * (part_across * part_down + 2) + std::max(lines - 1, 0); }

    /// The tokens (-1: a row of the encoder's) and rope positions [rows][3] (time, down, across) of the block that begins at rope position
    /// `at`. The whole picture stands at one moment. The parts lie side by side on a sheet and the overview's rows are spread over it; the
    /// marks stand at its corners and edges. Returns the rope position after it.
    int64_t lay(int64_t at, const std::vector<int32_t>& marks, std::vector<int32_t>& tokens, std::vector<int32_t>& places) const {
        const int high = lines > 0 ? lines * part_down : down, wide = cols > 0 ? cols * part_across : across;
        const int64_t before = std::max<int64_t>(at - 1, 0) - at;
        const auto put = [&](int32_t t, int64_t y, int64_t x) {
            tokens.push_back(t);
            for (const int64_t p : {at, at + y, at + x}) places.push_back((int32_t) p);
        };
        // n points from 0 to `last`, both ends among them, as torch.linspace has them in FP32
        const auto spread = [](int i, int n, int last) {
            if (n < 2) return 0;
            const float step = (float) last / (float) (n - 1);
            return (int) std::nearbyint(i < n / 2 ? step * (float) i : (float) last - step * (float) (n - i - 1));
        };
        tokens.clear();
        places.clear();
        put(marks[Start], before, before);
        for (int y = 0; y < down; ++y)
            for (int x = 0; x < across; ++x) put(-1, lines > 0 ? spread(y, down, high - 1) : y, cols > 0 ? spread(x, across, wide - 1) : x);
        put(marks[End], high, wide);
        for (int l = 0; l < lines; ++l) {
            const int top = l * part_down;
            if (l > 0) put(marks[Break], top - 1, wide);
            for (int c = 0; c < cols; ++c) {
                const int left = c * part_across;
                put(marks[PartStart], top, left);
                for (int y = 0; y < part_down; ++y)
                    for (int x = 0; x < part_across; ++x) put(-1, top + y, left + x);
                put(marks[PartEnd], top + part_down - 1, left + part_across - 1);
            }
        }
        return at + std::max(high, wide) + 1;
    }
};

}  // namespace xolotl::model
