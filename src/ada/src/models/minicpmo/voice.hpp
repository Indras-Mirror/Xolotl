// src/models/minicpmo/voice.hpp - MiniCPM-o's voice: the text core's spoken tokens and hidden rows to speech codes (25 a second), a Llama of 20 layers
// of 768. The codes become sound in the vocoder.
#pragma once

#include "models/minicpmo/parts.hpp"

#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace xolotl::models::minicpmo {

class Voice {
public:
    static constexpr int kWidth = 768, kLayers = 20, kHeads = 12, kFf = 3072, kTexts = 248144, kCodes = 6562, kCells = 4096;
    static constexpr int kStop = kCodes - 1;                  // the code that ends a turn
    static constexpr int kSecond = 25;                        // codes in a second
    static constexpr int kMaxTokens = 64;                     // spoken tokens one call takes
    static constexpr int kTextEnd = 248101, kSoundStart = 248100;   // <|tts_eos|>, <|tts_bos|>

    Voice();
    ~Voice();
    bool load(const Parts& parts, int core_width, std::string& err);
    uint64_t device_bytes() const;

    /// One turn of the speaker: its keys and values, empty at the turn's start.
    struct Turn {
        Turn() = default;
        ~Turn();
        Turn(const Turn&) = delete;
        Turn& operator=(const Turn&) = delete;
        uint16_t* cache = nullptr;     ///< on the card, FP16 [layer][keys, values][cells][width]
        int past = 0;
        void restart() { past = 0; }
    };
    std::unique_ptr<Turn> turn(std::string& err) const;

    struct Sampling {
        float temperature = 0.8f, repetition = 1.05f;         // the penalty counts a code's uses in the last 16 of this call
        std::mt19937_64* rng = nullptr;                       // null: the likeliest code
    };
    /// A second of speech for the tokens of a unit and the core's normed hidden rows [n][core_width] that came with them. `last`: the turn
    /// ends here. 25 codes; fewer when the voice stops by itself, which it may in a turn's first second and its last. `seen` (tests): each step's logits.
    bool speak(Turn& turn, const std::vector<int32_t>& tokens, const float* hidden, bool last, const Sampling& how, std::vector<int32_t>& codes,
               std::string& err, const std::function<void(const float*)>& seen = {});

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace xolotl::models::minicpmo
