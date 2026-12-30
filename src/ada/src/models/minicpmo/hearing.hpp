// src/models/minicpmo/hearing.hpp - MiniCPM-o's hearing: a Whisper-medium encoder (24 layers of 1024) that keeps its keys and values from second
// to second, a two-layer projection to the text core's width and a mean over 5 rows: 10 rows for the core a second of sound.
#pragma once

#include "models/minicpmo/mel.hpp"
#include "models/minicpmo/parts.hpp"

#include <memory>
#include <string>
#include <vector>

namespace xolotl::models::minicpmo {

class Hearing {
public:
    static constexpr int kWidth = 1024, kLayers = 24, kHeads = 16, kFf = 4096, kPositions = 1500, kPool = 5;
    static constexpr int kMaxFrames = 3000;     // 30 s, the most one call reads

    Hearing();
    ~Hearing();
    /// The weights and buffers on the current card, for a core of `core_width`.
    bool load(const Parts& parts, int core_width, std::string& err);
    uint64_t device_bytes() const;

    /// What one listener keeps: the front end's window and the encoder's keys and values.
    struct Ear {
        Ear() = default;
        ~Ear();
        Ear(const Ear&) = delete;
        Ear& operator=(const Ear&) = delete;
        MelStream mel;
        uint16_t* cache = nullptr;     ///< on the card, FP16 [layer][keys, values][positions][width]
        int past = 0;                  ///< the positions in use
        uint16_t* keys(int l) const { return cache + (size_t) l * 2 * kPositions * kWidth; }
        uint16_t* values(int l) const { return keys(l) + (size_t) kPositions * kWidth; }
    };
    std::unique_ptr<Ear> ear(std::string& err) const;
    /// The next second of a live stream (16 kHz, mono). `rows` [n][core_width], empty while there is not enough sound.
    bool listen(Ear& ear, const float* pcm, int64_t n, std::vector<float>& rows, std::string& err);
    /// A whole recording (a voice sample, a spoken message): 30 seconds at a time, each second sees those before it.
    bool read(const float* pcm, int64_t n, std::vector<float>& rows, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace xolotl::models::minicpmo
