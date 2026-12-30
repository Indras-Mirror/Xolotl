// src/models/minicpmo/vocoder.hpp - MiniCPM-o's speech codes (25 a second) to sound at 24 kHz, in the voice of a recording: a flow of 16 blocks makes
// the mel frames (50 a second) from codes, a HiFi-GAN with a harmonic source makes the samples. The files: tools/convert/minicpmo_sound.py.
#pragma once

#include "models/minicpmo/parts.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xolotl::models::minicpmo {

class Vocoder {
public:
    static constexpr int kRate = 24000, kHop = 480, kBins = 80, kCodes = 6561;
    static constexpr int kSilence = 4218;     // the code of silence
    static constexpr int kSecond = 25;        // codes in a second
    static constexpr int kAhead = 3;          // codes the flow looks ahead
    static constexpr int kSampleFrames = 750; // a speaker's recording, 15 s at most

    Vocoder();
    ~Vocoder();
    bool load(const Parts& parts, std::string& err);
    uint64_t device_bytes() const;

    /// What the flow remembers: keys and values (FP16) of its blocks and the last rows its convolutions saw.
    struct Memory {
        Memory() = default;
        ~Memory();
        Memory(const Memory&) = delete;
        Memory& operator=(const Memory&) = delete;
        bool allocate(int flow_cells, int code_cells, int frame_cells);
        int flow_cells = 0, code_cells = 0, frame_cells = 0;
        uint16_t *flow = nullptr, *code = nullptr, *frame = nullptr;
        float* tails = nullptr;
        uint64_t bytes = 0;
        uint8_t* base = nullptr;
    };
    /// A voice: the recording as the flow's memory. Any number of turns may use it at once.
    struct Speaker {
        Memory memory;
        std::vector<float> colour;            // the speaker's print, one value a mel bin
        int frames = 0;
    };
    std::unique_ptr<Speaker> speaker(const Parts& voice, std::string& err);

    /// One speaker's running turn. It keeps the newest of its own frames (as many as the recording has) beside the recording's last two seconds.
    struct Turn {
        const Speaker* speaker = nullptr;
        Memory memory;
        struct Cells {                        // the keys in their order: a live cell, or ~ the recording's
            std::vector<int32_t> at, free;
        };
        Cells flow, code, frame;
        std::vector<int32_t> codes;           // not yet spoken
        bool spoke = false;                   // some sound of this turn is out
        int flat = 0;                         // leading mel frames still to be made silent
        // the sample stage: mel rows from frame `mel_first` on, sines and voicing from frame `source_first` on
        std::vector<float> mel, sines, voiced;
        int64_t mel_first = 0, source_first = 0, source_end = 0, out = 0;
        double phase[9] = {};
        int64_t samples = 0;                  // of this turn so far
        bool opened = false;
    };
    std::unique_ptr<Turn> turn(const Speaker& speaker, std::string& err) const;
    void restart(Turn& turn) const;

    /// The codes of a unit to sound. A turn's first second starts early (after 10 codes with the 3 of silence in front); a unit that is not the
    /// turn's last gives a full second or nothing. `last` ends the turn and makes it ready for the next one. `seen` (tests): the flow's mel rows.
    bool say(Turn& turn, const std::vector<int32_t>& codes, bool last, std::vector<float>& sound, std::string& err, std::vector<float>* seen = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace xolotl::models::minicpmo
