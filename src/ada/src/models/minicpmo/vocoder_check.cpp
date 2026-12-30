// src/models/minicpmo/vocoder_check.cpp - given speech codes to sound in units of a second, to compare with the release's own.
//   vocoder_check VOCODER.safetensors VOICE.safetensors CODES.i32 OUT [CUDA device]      OUT.mel (f32, the flow's rows), OUT.f32 (24 kHz)
#include "models/minicpmo/vocoder.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

using namespace xolotl::models::minicpmo;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc < 5) return std::fprintf(stderr, "vocoder_check VOCODER.safetensors VOICE.safetensors CODES.i32 OUT [device]\n"), 2;
    if (argc > 5) cudaSetDevice(std::atoi(argv[5]));
    std::vector<int32_t> codes((size_t) std::filesystem::file_size(argv[3]) / 4);
    std::ifstream(argv[3], std::ios::binary).read((char*) codes.data(), (std::streamsize) (codes.size() * 4));
    std::string err;
    Parts parts, voice;
    Vocoder v;
    const auto ms = [](Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };
    if (!parts.open(xolotl::core::FileRange(argv[1]), err) || !voice.open(xolotl::core::FileRange(argv[2]), err) || !v.load(parts, err))
        return std::fprintf(stderr, "%s\n", err.c_str()), 1;
    auto t0 = Clock::now();
    const auto who = v.speaker(voice, err);
    if (!who) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
    std::printf("speaker %.0f ms\n", ms(t0));
    const auto turn = v.turn(*who, err);
    if (!turn) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
    std::printf("on the card: %.0f MiB, the speaker %.0f, a turn %.0f\n", (double) v.device_bytes() / 1048576.0, (double) who->memory.bytes / 1048576.0,
                (double) turn->memory.bytes / 1048576.0);
    std::vector<float> first;
    for (int round = 0; round < 2; ++round) {   // the second turn has to be the first one's equal
        std::vector<float> all, mel, sound;
        for (size_t at = 0; at < codes.size(); at += Vocoder::kSecond) {
            const std::vector<int32_t> unit(codes.begin() + (long) at, codes.begin() + (long) std::min(codes.size(), at + Vocoder::kSecond));
            t0 = Clock::now();
            if (!v.say(*turn, unit, at + Vocoder::kSecond >= codes.size(), sound, err, &mel)) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
            std::printf("%zu codes, %zu samples, %.0f ms\n", unit.size(), sound.size(), ms(t0));
            all.insert(all.end(), sound.begin(), sound.end());
        }
        if (round == 0) {
            std::ofstream(std::string(argv[4]) + ".mel", std::ios::binary).write((const char*) mel.data(), (std::streamsize) (mel.size() * 4));
            std::ofstream(std::string(argv[4]) + ".f32", std::ios::binary).write((const char*) all.data(), (std::streamsize) (all.size() * 4));
            first = all;
        } else {
            std::printf("second turn %s\n", all == first ? "the same" : "DIFFERENT");
        }
    }
}
