// src/models/minicpmo/sight.hpp - MiniCPM-o's eyes: a picture resized to about 448 x 448 (its shape kept, sides of 56 n) through a transformer of 27
// layers of 1152 that joins 2 x 2 patches after its seventh, and 2 x 2 of those behind it: a row for the core every 56 x 56 pixels.
#pragma once

#include "models/minicpmo/parts.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xolotl::models::minicpmo {

class Sight {
public:
    static constexpr int kWidth = 1152, kLayers = 27, kHeads = 16, kFf = 4304, kPatch = 14, kSide = 70, kJoin = 7, kJoinFf = 17216, kPixels = 448;
    static constexpr int kMaxPatches = 4096;   // one picture

    struct Size {
        int w = 0, h = 0;
    };
    /// The size a w x h picture is read at.
    static Size fit(int w, int h);
    /// 8-bit RGB rows to that size as Pillow's bicubic filter does it.
    static std::vector<uint8_t> resize(const uint8_t* rgb, Size from, Size to);

    Sight();
    ~Sight();
    bool load(const Parts& parts, int core_width, std::string& err);
    uint64_t device_bytes() const;

    /// An 8-bit RGB picture of any size: `rows` [down * across][core_width], from left to right, from top to bottom.
    bool look(const uint8_t* rgb, Size size, std::vector<float>& rows, int& across, int& down, std::string& err);
    /// The same for one that has its size already: both sides whole multiples of 56.
    bool look_at(const std::vector<uint8_t>& px, Size to, std::vector<float>& rows, int& across, int& down, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace xolotl::models::minicpmo
