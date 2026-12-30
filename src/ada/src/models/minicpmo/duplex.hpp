// src/models/minicpmo/duplex.hpp - MiniCPM-o's full-duplex conversation over one session of its text core: every second the listener's new sound
// goes in, the core decides whether to listen or speak, and what it says comes out as text and sound. The rules are the release's (cap_duplex.py,
// its slot protocol and its default settings).
#pragma once

#include "models/minicpmo/hearing.hpp"
#include "models/minicpmo/picture.hpp"
#include "models/minicpmo/sight.hpp"
#include "models/minicpmo/vocoder.hpp"
#include "models/minicpmo/voice.hpp"
#include "xolotl/model/adapter.hpp"

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace xolotl::models::minicpmo {

/// The protocol's tokens.
namespace token {
constexpr int32_t kImStart = 248045, kImEnd = 248046, kAudioStart = 248070, kAudioEnd = 248071, kImage = 248078, kImageEnd = 248079, kSlice = 248088, kSliceEnd = 248089, kNewline = 198, kUnit = 248094, kUnitEnd = 248095, kSpkBos = 248097,
                  kTtsBos = 248100, kTtsEos = 248101, kListen = 248102, kSpeak = 248103, kInterrupt = 248104, kChunkEos = 248114, kChunkTtsEos = 248116,
                  kTtsPad = 248117, kTurnEos = 248143, kVideoSlot = 248144, kVideoSlotEnd = 248145, kAudioSlot = 248146, kAudioSlotEnd = 248147,
                  kSpokenSlot = 248159, kSpokenSlotEnd = 248160;
// an agent's: what it does beside speaking, and what it is told of it
constexpr int32_t kOrdinary = 248044,   // every word is below
                  kCall = 248058, kCallEnd = 248059, kResult = 248066, kResultEnd = 248067, kThink = 248068, kThinkEnd = 248069, kEventSlot = 248148,
                  kEventSlotEnd = 248149, kToolEvent = 248150, kToolEventEnd = 248151, kCallId = 248152, kCallIdEnd = 248153, kToolStarted = 248154,
                  kNote = 248157, kNoteEnd = 248158, kActSlot = 248161, kActSlotEnd = 248162, kNoAction = 248163, kActEos = 248164, kActBudget = 248165;
}  // namespace token
inline const std::vector<int32_t> kSheetMarks = {token::kImage, token::kImageEnd, token::kSlice, token::kSliceEnd, token::kNewline};   // model::ImageSheet::Mark

/// The words of a reply: the release's sampling on the core's logits.
class Words {
public:
    struct Settings {
        float temperature = 0.7f, top_p = 0.8f, repetition = 1.05f;   // temperature 0: always the likeliest
        int top_k = 100, window = 512;                                // the penalty looks at the last `window` spoken tokens
        uint64_t seed = 0;
    };
    explicit Words(const Settings& s) : s_(s), rng_(s.seed) {}
    /// The next token inside a second; `logits` is changed. The second's end is drawn first, from the logits as they are.
    int32_t next(std::vector<float>& logits);
    /// An agent's next word: `first` in a second it may not end it without a word, but when the turn goes on (`open`) it may say nothing (tts_pad).
    int32_t next(std::vector<float>& logits, bool first, bool open);
    /// P(speak) of the two answers to "listen or speak".
    static float chance(const std::vector<float>& logits);
    void forget() { said_.clear(); }

private:
    Settings s_;
    std::mt19937_64 rng_;
    std::vector<int32_t> said_;
    std::vector<std::pair<float, int32_t>> best_;
};

class Duplex {
public:
    struct Settings {
        Words::Settings words;
        Voice::Sampling voice;          // (its rng is this conversation's)
        float speak_above = 0.3f;       // speaks when P(speak) is above this
        int tokens = 20;                // a second's steps at most, the decision and the end among them
        int listen_first = 0;           // seconds it only listens to at the start
        bool wait = true;               // says nothing before a voice was heard for the first time: the model by itself talks into the silence
        bool sound = true;
        // The release's duplex with tools (cap_fc_duplex.py): after its words every second has a slot for what it does without speaking, tool
        // calls or thoughts that go on over several seconds, so many tokens of them while it listens and while it speaks.
        bool agent = false, think = false;
        int act_listening = 45, act_speaking = 25;
    };
    struct Second {
        bool heard = false;             // enough sound was there and the core read it
        bool speaks = false, ends_turn = false;
        float chance = 0;               // P(speak)
        std::vector<int32_t> said;      // the tokens spoken in this second (turn_eos among them)
        std::vector<int32_t> acts;      // an agent's tokens beside its words: kCall .. kCallEnd is a call, kThink .. kThinkEnd a thought
        std::vector<int32_t> codes;
        std::vector<float> sound;       // 24 kHz; may come a second after its words
        double ms_hear = 0, ms_see = 0, ms_read = 0, ms_words = 0, ms_acts = 0, ms_voice = 0, ms_sound = 0;
        double ms() const { return ms_hear + ms_see + ms_read + ms_words + ms_acts + ms_voice + ms_sound; }
    };

    /// What the core is given at once: words, and rows of sound and pictures, each with its place.
    struct Picture {
        const uint8_t* rgb = nullptr;   // 8-bit RGB rows
        Sight::Size size;
        int most = 1;                   // parts it is looked at in detail (picture.hpp), 1: only whole
    };

    /// `core`: a session loaded with keep_hidden, on card `core_card`; the small models on `side_card`. `voice` and `vocoder` may be null for text
    /// alone, `sight` for a conversation without pictures.
    Duplex(model::ModelSession& core, int64_t vocabulary, int width, int64_t context, int core_card, Hearing& hearing, Sight* sight, Voice* voice,
           Vocoder* vocoder, int side_card);
    /// A new conversation: `system` is the tokenized system prompt without its frame, `sample` a recording (16 kHz) of the voice it shall speak
    /// with (may be empty), `speaker` the same voice for the vocoder, `after` what the prompt says behind the recording (an agent's task and tools).
    bool open(const std::vector<int32_t>& system, const std::vector<float>& sample, const Vocoder::Speaker* speaker, const Settings& how, std::string& err,
              const std::vector<int32_t>& after = {});
    /// The next second of the listener's sound (16 kHz) and what is seen in it: one frame, or none, and `moves`, a sheet of the frames behind it in
    /// the same second (sheet_of).
    bool second(const float* pcm, int64_t n, const Picture* seen, Second& out, std::string& err, const Picture* moves = nullptr);
    /// An agent learns with its next second: that the call `id` runs, what it gave, or something of its own accord. Tokens of plain text.
    void tool_started(const std::vector<int32_t>& id);
    void tool_result(const std::vector<int32_t>& id, const std::vector<int32_t>& text);
    void note(const std::vector<int32_t>& text);
    /// Stops the running turn: the rest of it is not said, and the next second may listen again.
    void interrupt();
    /// Everything the core has read, in order: tokens (-1: a row), rope positions [n][3] and the rows, one behind the other. Kept when set.
    struct Trace {
        std::vector<int32_t> tokens, places;
        std::vector<float> rows;
    };
    Trace* trace = nullptr;
    int64_t position() const { return pos_ + (int64_t) wait_.size(); }

private:
    bool feed(bool logits, bool hidden, std::string& err);   // the waiting tokens
    struct Input {                         // tokens, -1 where a row stands, with their rope positions
        std::vector<int32_t> tokens, places;
        std::vector<float> rows;
        int64_t next = 0;                  // the rope position after them
        int width = 0;
        void word(int32_t t);
        void word_at(int32_t t, int64_t time, int64_t down, int64_t across);
        void sound(const std::vector<float>& r);
        void picture(const std::vector<float>& r, const model::ImageSheet& sheet);
    };
    bool read(const Input& in, std::string& err);
    bool words(Second& out, std::string& err);
    bool act(Second& out, std::string& err);
    bool room(int64_t more, std::string& err) const;

    model::ModelSession& core_;
    int64_t vocabulary_, context_, pos_ = 0;
    int64_t place_ = 0;                    // the next token's rope position: a picture takes fewer of them than it has rows
    int width_, core_card_, side_card_;
    Hearing& hearing_;
    Sight* sight_;
    Voice* voice_;
    Vocoder* vocoder_;
    Settings how_;
    std::unique_ptr<Words> words_;
    std::mt19937_64 rng_;
    std::unique_ptr<Hearing::Ear> ear_;
    std::unique_ptr<Voice::Turn> turn_;
    std::unique_ptr<Vocoder::Turn> sound_;
    std::vector<int32_t> wait_;            // tokens decided but not read by the core yet: they go with the next ones
    std::vector<float> logits_, hidden_;   // after the last window; one row
    std::vector<float> spoken_rows_;       // the hidden rows of a second's words
    std::vector<int32_t> events_;          // for the next second
    int32_t act_end_ = 0;                  // the token that ends the call or the thought that is open, 0: none
    int act_words_ = 0;
    bool act_eos_owed_ = false;            // the last second's budget ended right behind a call
    bool in_turn_ = false, heard_voice_ = false;
    int64_t seconds_ = 0;
};

}  // namespace xolotl::models::minicpmo
