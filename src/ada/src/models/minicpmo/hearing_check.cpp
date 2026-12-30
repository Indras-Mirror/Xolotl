// src/models/minicpmo/hearing_check.cpp - the hearing on a file of raw FP32 samples (16 kHz, mono): the log-mel frames and the rows for the core,
// to compare with the release's own.   hearing_check PARTS.safetensors SOUND.f32 OUT stream|clip [cards's CUDA device]
#include "models/minicpmo/hearing.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>

using namespace xolotl::models::minicpmo;

int main(int argc, char** argv) {
    if (argc < 5) return std::fprintf(stderr, "hearing_check PARTS.safetensors SOUND.f32 OUT stream|clip [device]\n"), 2;
    if (argc > 5) cudaSetDevice(std::atoi(argv[5]));
    std::ifstream f(argv[2], std::ios::binary);
    std::vector<float> pcm((size_t) std::filesystem::file_size(argv[2]) / 4);
    f.read((char*) pcm.data(), (std::streamsize) (pcm.size() * 4));
    const bool stream = std::strcmp(argv[4], "stream") == 0;
    std::string err;
    Parts parts;
    Hearing h;
    if (!parts.open(xolotl::core::FileRange(argv[1]), err) || !h.load(parts, 2048, err)) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
    std::printf("on the card: %.0f MiB\n", (double) h.device_bytes() / 1048576.0);
    std::ofstream mels(std::string(argv[3]) + ".mel", std::ios::binary), out(std::string(argv[3]) + ".rows", std::ios::binary);
    std::vector<float> rows;
    if (!stream) {
        const std::vector<float> m = mel_clip(pcm.data(), (int64_t) pcm.size());
        mels.write((const char*) m.data(), (std::streamsize) (m.size() * 4));
        if (!h.read(pcm.data(), (int64_t) pcm.size(), rows, err)) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
        out.write((const char*) rows.data(), (std::streamsize) (rows.size() * 4));
        std::printf("%zu rows\n", rows.size() / 2048);
        return 0;
    }
    MelStream ms;
    auto ear = h.ear(err);
    if (!ear) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
    size_t total = 0, seconds = 0;
    double worst = 0, sum = 0;
    for (size_t at = 0; at + 16000 <= pcm.size(); at += 16000, ++seconds) {
        std::vector<float> m;
        int before = 0;
        ms.push(&pcm[at], 16000, m, before);
        mels.write((const char*) m.data(), (std::streamsize) (m.size() * 4));
        const auto t0 = std::chrono::steady_clock::now();
        if (!h.listen(*ear, &pcm[at], 16000, rows, err)) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
        const double ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (seconds > 0) worst = std::max(worst, ms_), sum += ms_;
        out.write((const char*) rows.data(), (std::streamsize) (rows.size() * 4));
        total += rows.size() / 2048;
    }
    std::printf("%zu seconds, %zu rows; a second takes %.1f ms, at most %.1f\n", seconds, total, seconds > 1 ? sum / (double) (seconds - 1) : 0.0, worst);
}
