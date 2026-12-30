// src/models/minicpmo/voice_check.cpp - the voice on given tokens and hidden rows, always the likeliest code, to compare with the release's own.
//   voice_check PARTS.safetensors TOKENS.i32 HIDDEN.f32 PER_UNIT OUT [CUDA device]      OUT.codes (i32), OUT.logits (f32, each step's)
#include "models/minicpmo/voice.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

using namespace xolotl::models::minicpmo;

template <typename T>
static std::vector<T> file(const char* path) {
    std::vector<T> v((size_t) std::filesystem::file_size(path) / sizeof(T));
    std::ifstream(path, std::ios::binary).read((char*) v.data(), (std::streamsize) (v.size() * sizeof(T)));
    return v;
}

int main(int argc, char** argv) {
    if (argc < 6) return std::fprintf(stderr, "voice_check PARTS.safetensors TOKENS.i32 HIDDEN.f32 PER_UNIT OUT [device]\n"), 2;
    if (argc > 6) cudaSetDevice(std::atoi(argv[6]));
    const std::vector<int32_t> tokens = file<int32_t>(argv[2]);
    const std::vector<float> hidden = file<float>(argv[3]);
    const size_t per = (size_t) std::atoi(argv[4]), core = hidden.size() / tokens.size();
    std::string err;
    Parts parts;
    Voice v;
    if (!parts.open(xolotl::core::FileRange(argv[1]), err) || !v.load(parts, (int) core, err)) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
    auto turn = v.turn(err);
    if (!turn) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
    std::printf("on the card: %.0f MiB\n", (double) v.device_bytes() / 1048576.0);
    std::ofstream c(std::string(argv[5]) + ".codes", std::ios::binary), l(std::string(argv[5]) + ".logits", std::ios::binary);
    for (size_t at = 0; at < tokens.size(); at += per) {
        const std::vector<int32_t> unit(tokens.begin() + (long) at, tokens.begin() + (long) std::min(tokens.size(), at + per));
        std::vector<int32_t> codes;
        const auto t0 = std::chrono::steady_clock::now();
        if (!v.speak(*turn, unit, &hidden[at * core], at + per >= tokens.size(), {}, codes, err,
                     [&](const float* x) { l.write((const char*) x, Voice::kCodes * 4); }))
            return std::fprintf(stderr, "%s\n", err.c_str()), 1;
        std::printf("%zu tokens, %zu codes, %.0f ms\n", unit.size(), codes.size(),
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        c.write((const char*) codes.data(), (std::streamsize) (codes.size() * 4));
    }
}
