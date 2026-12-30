// src/models/minicpmo/picture_check.cpp - a text request's pictures, to compare with the release's processor, positions and rows.
//   picture_check PARTS.safetensors CUDA-device NAME...     NAME.src (8-bit RGB), NAME.size (width, height as i32); writes NAME.tokens, NAME.places
//   (i32, the block begins at rope position 100) and NAME.block (FP32 rows)
#include "models/minicpmo/duplex.hpp"
#include "models/minicpmo/picture.hpp"

#include <cuda_runtime.h>

#include <chrono>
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
template <typename T>
static void save(const std::string& path, const std::vector<T>& v) {
    std::ofstream(path, std::ios::binary).write((const char*) v.data(), (std::streamsize) (v.size() * sizeof(T)));
}

int main(int argc, char** argv) {
    if (argc < 4) return std::fprintf(stderr, "picture_check PARTS.safetensors device NAME...\n"), 2;
    cudaSetDevice(std::atoi(argv[2]));
    std::string err;
    Parts parts;
    Sight eyes;
    if (!parts.open(xolotl::core::FileRange(argv[1]), err) || !eyes.load(parts, 2048, err)) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
    for (int i = 3; i < argc; ++i) {
        const std::string name = argv[i];
        const auto size = file<int32_t>(name + ".size");
        const auto src = file<uint8_t>(name + ".src");
        std::vector<float> rows;
        xolotl::model::ImageSheet sheet;
        const auto t0 = std::chrono::steady_clock::now();
        if (!read_picture(eyes, src.data(), {size[0], size[1]}, 2048, rows, sheet, err)) return std::fprintf(stderr, "%s: %s\n", name.c_str(), err.c_str()), 1;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::vector<int32_t> tokens, places;
        const int64_t next = xolotl::model::ImageSheet::of(sheet.grid()).lay(100, kSheetMarks, tokens, places);
        save(name + ".tokens", tokens), save(name + ".places", places), save(name + ".block", rows);
        std::printf("%s: %d x %d, %d x %d parts of %d x %d, %zu rows, next %lld, %.0f ms\n", name.c_str(), sheet.across, sheet.down, sheet.cols, sheet.lines,
                    sheet.part_across, sheet.part_down, tokens.size(), (long long) next, ms);
    }
}
