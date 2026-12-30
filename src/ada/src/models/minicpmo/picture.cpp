// src/models/minicpmo/picture.cpp - picture.hpp.
#include "models/minicpmo/picture.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace xolotl::models::minicpmo {

Cut cut(int w, int h, int most) {
    constexpr double kWhole = (double) Sight::kPixels * Sight::kPixels;
    const double shape = std::log((double) w / h);
    const int many = (int) std::min(std::ceil((double) w * h / kWhole), (double) most);
    Cut best;
    if (many <= 1) return best;
    best = {1, 1, {}};
    double off = std::numeric_limits<double>::infinity();
    for (const int n : {many - 1, many, many + 1}) {
        if (n == 1 || n > most) continue;
        for (int c = 1; c <= n; ++c) {
            if (n % c != 0) continue;
            const double d = std::fabs(shape - std::log((double) c / (n / c)));
            if (d < off) off = d, best.cols = c, best.lines = n / c;
        }
    }
    const auto share = [](int side, int n) { return std::max((int) std::nearbyint((double) side / n), 1); };
    best.part = Sight::fit(share(w, best.cols), share(h, best.lines));
    return best;
}

std::vector<uint8_t> sheet_of(const std::vector<const uint8_t*>& frames, Sight::Size& size) {
    constexpr int kLine = 6;
    const int n = (int) frames.size(), w = size.w, h = size.h;
    const auto wide = [&](int c) { return c * w + (c - 1) * kLine; };
    const auto high = [&](int r) { return r * h + (r - 1) * kLine; };
    int cols = n == 4 ? 2 : n;
    if (n == 2 || n == 3) {
        const double row = std::fabs((double) wide(n) / high(1) - 1.0), column = std::fabs((double) wide(1) / high(n) - 1.0);
        if (column < row || (column == row && w < h)) cols = 1;
    }
    const Sight::Size all{wide(cols), high((n + cols - 1) / cols)};
    std::vector<uint8_t> out((size_t) all.w * (size_t) all.h * 3, 0);
    for (int i = 0; i < n; ++i)
        for (int y = 0; y < h; ++y)
            std::memcpy(&out[((size_t) (i / cols * (h + kLine) + y) * (size_t) all.w + (size_t) (i % cols * (w + kLine))) * 3], frames[(size_t) i] + (size_t) y * (size_t) w * 3,
                        (size_t) w * 3);
    size = all;
    return out;
}

bool read_picture(Sight& eyes, const uint8_t* rgb, Sight::Size size, int width, std::vector<float>& rows, model::ImageSheet& sheet, std::string& err,
                  int most, const std::function<void()>& between) {
    if (size.w < 1 || size.h < 1) return err = "an empty picture", false;
    std::vector<float> part;
    sheet = {};
    if (!eyes.look(rgb, size, part, sheet.across, sheet.down, err)) return false;
    const Cut c = cut(size.w, size.h, most);
    if (c.cols > 0) {
        sheet.cols = c.cols, sheet.lines = c.lines;
        sheet.part_across = c.part.w / (4 * Sight::kPatch), sheet.part_down = c.part.h / (4 * Sight::kPatch);
    }
    if (!sheet.fits()) return err = "a picture of " + std::to_string(size.w) + " x " + std::to_string(size.h) + " is too long and thin", false;
    rows.assign((size_t) sheet.rows() * (size_t) width, 0.0f);
    size_t at = 1;   // the rows' place, the marks left out
    const auto put = [&] {
        std::copy(part.begin(), part.end(), rows.begin() + (long) (at * (size_t) width));
        at += part.size() / (size_t) width + 1;
    };
    put();
    if (c.cols == 0) return true;
    // all parts are cut from one resized picture
    const Sight::Size whole{c.part.w * c.cols, c.part.h * c.lines};
    const std::vector<uint8_t> px = Sight::resize(rgb, size, whole);
    std::vector<uint8_t> one((size_t) c.part.w * (size_t) c.part.h * 3);
    const size_t line = (size_t) c.part.w * 3;
    for (int l = 0; l < c.lines; ++l) {
        at += l > 0;
        for (int k = 0; k < c.cols; ++k) {
            for (int y = 0; y < c.part.h; ++y)
                std::memcpy(&one[(size_t) y * line], &px[((size_t) (l * c.part.h + y) * (size_t) whole.w + (size_t) (k * c.part.w)) * 3], line);
            ++at;
            if (between) between();
            int across = 0, down = 0;
            if (!eyes.look_at(one, c.part, part, across, down, err)) return false;
            put();
        }
    }
    return true;
}

}  // namespace xolotl::models::minicpmo
