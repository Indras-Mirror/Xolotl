// src/models/minicpmo/sight_check.cpp - the eyes on raw RGB pictures, to compare with the release's own rows.
//   sight_check PARTS.safetensors CUDA-device NAME...     NAME.src (8-bit RGB), NAME.size (width, height as i32), NAME.rgb and NAME.rows (the release's)
#include "models/minicpmo/sight.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

using namespace xolotl::models::minicpmo;

template <typename T>
static std::vector<T> file(const std::string& path) {
    std::vector<T> v((size_t) std::filesystem::file_size(path) / sizeof(T));
    std::ifstream(path, std::ios::binary).read((char*) v.data(), (std::streamsize) (v.size() * sizeof(T)));
    return v;
}

int main(int argc, char** argv) {
    if (argc < 4) return std::fprintf(stderr, "sight_check PARTS.safetensors device NAME...\n"), 2;
    cudaSetDevice(std::atoi(argv[2]));
    std::string err;
    Parts parts;
    Sight eyes;
    if (!parts.open(xolotl::core::FileRange(argv[1]), err) || !eyes.load(parts, 2048, err)) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
    std::printf("on the card: %.0f MiB\n", (double) eyes.device_bytes() / 1048576.0);
    for (int i = 3; i < argc; ++i) {
        const std::string name = argv[i];
        const auto size = file<int32_t>(name + ".size");
        const auto src = file<uint8_t>(name + ".src"), rgb = file<uint8_t>(name + ".rgb");
        const auto ref = file<float>(name + ".rows");
        const Sight::Size from{size[0], size[1]};
        const auto mine = Sight::resize(src.data(), from, Sight::fit(from.w, from.h));
        size_t off = 0;
        for (size_t k = 0; k < std::min(mine.size(), rgb.size()); ++k) off += mine[k] != rgb[k];
        std::vector<float> rows;
        int across = 0, down = 0;
        double ms = 0;
        for (int round = 0; round < 2; ++round) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!eyes.look(src.data(), from, rows, across, down, err)) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
            ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        if (rows.size() != ref.size() || mine.size() != rgb.size()) return std::fprintf(stderr, "%s: another size\n", name.c_str()), 1;
        double d = 0, r = 0;
        for (size_t k = 0; k < rows.size(); ++k) d += std::pow((double) rows[k] - ref[k], 2), r += std::pow((double) ref[k], 2);
        std::printf("%s: %d x %d rows, %zu of %zu resized values differ, the rows are %.3f %% off, %.0f ms\n", name.c_str(), across, down, off, rgb.size(),
                    100.0 * std::sqrt(d / r), ms);
    }
}
