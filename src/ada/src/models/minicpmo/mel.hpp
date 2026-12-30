// src/models/minicpmo/mel.hpp - the hearing's front end: 16 kHz sound to 80 log-mel values every 10 ms, as MiniCPM-o's processor makes them
// (Whisper's filters; processing_minicpmo.py StreamingMelProcessorExact and process_audio_batch).
#pragma once

#include <cstdint>
#include <vector>

namespace xolotl::models::minicpmo {

constexpr int kMels = 80, kHop = 160, kFft = 400, kRate = 16000;

/// Log-mel frames of `n` samples padded with silence to `padded` ones: [ceil(n / 160)][80], floored 8 decades below the loudest value.
std::vector<float> mel_clip(const float* pcm, int64_t n, int64_t padded = 30 * kRate);

/// A live stream, a second at a time. A frame is given out when its samples are all in, two frames of it again with the next second (the
/// encoder's convolutions look at them). The scale moves with the last 20 to 30 seconds.
class MelStream {
public:
    static constexpr int kExtra = 2;                                     // frames given on each side of a second's own 100
    static constexpr int kSecond = 100;
    /// The next second. `out` [frames][80]; `before`: how many of them belong to the last second. False: not enough sound yet.
    bool push(const float* pcm, int64_t n, std::vector<float>& out, int& before);
    void reset() { *this = MelStream(); }

private:
    bool take(std::vector<float>& out, int& before);
    std::vector<float> wait_;     // sound that came in and has not been read
    std::vector<float> sound_;    // the window the scale is taken from
    std::vector<float> frames_;   // its log10 mel values before scaling, [frames][80]
    int64_t fixed_ = 0;           // the first frames that no later sample changes
    int64_t given_ = 0;           // the next second's first frame, counted over the whole stream
    int64_t base_ = 0;            // the window's first frame in that count
    int seconds_ = 0;
};

}  // namespace xolotl::models::minicpmo
