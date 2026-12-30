// src/models/minicpmo/duplex.cpp - one second of a full-duplex conversation: hear, decide, speak (duplex.hpp).
#include "models/minicpmo/duplex.hpp"

#include "xolotl/core/on_device.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace xolotl::models::minicpmo {
namespace {

constexpr float kNever = -std::numeric_limits<float>::infinity();

struct Clock {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    double lap() {
        const auto t = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t - t0).count();
        t0 = t;
        return ms;
    }
};

// what the core may say but nobody hears: left out of the repetition penalty
bool control(int32_t t) {
    using namespace token;
    switch (t) {
        case kListen: case kSpeak: case kTtsBos: case kTtsEos: case kTtsPad: case kChunkEos: case kChunkTtsEos: case kTurnEos: case kInterrupt:
        case kSpkBos: case kUnit: case kUnitEnd: return true;
        default: return t >= kVideoSlot;
    }
}

// Whether somebody speaks in this second (16 kHz), or may: the loud ones of its 20 ms pieces stand well above the quiet ones, or it is loud all
// through, too noisy to tell. Steady noise and hum are neither.
bool voice_in(const float* pcm, int64_t n) {
    constexpr int64_t kPiece = 320;
    std::vector<double> e;
    double all = 0;
    for (int64_t at = 0; at + kPiece <= n; at += kPiece) {
        double s = 0;
        for (int64_t i = at; i < at + kPiece; ++i) {
            const double d = i > 0 ? (double) pcm[i] - pcm[i - 1] : 0.0;   // (the rumble below the voice left out)
            s += d * d;
            all += (double) pcm[i] * pcm[i];
        }
        e.push_back(s / kPiece);
    }
    if (e.size() < 10) return false;
    if (all / n > 4e-4) return true;
    std::sort(e.begin(), e.end());
    const double low = e[e.size() / 5], high = e[e.size() * 4 / 5 + e.size() / 12];
    return high > 1e-6 && high > 8 * low + 1e-7;
}

}  // namespace

float Words::chance(const std::vector<float>& logits) {
    return 1.0f / (1.0f + std::exp(logits[(size_t) token::kListen] - logits[(size_t) token::kSpeak]));
}

int32_t Words::next(std::vector<float>& logits, bool first, bool open) {
    if (first) {
        if (open && logits[(size_t) token::kTtsPad] >= *std::max_element(logits.begin(), logits.begin() + Voice::kTexts)) return token::kTtsPad;
        logits[(size_t) token::kChunkEos] = kNever;
    }
    // of the control tokens only the end of the turn and of the second are left to it
    for (int32_t t = token::kOrdinary; t < Voice::kTexts; ++t)
        if (t != token::kTurnEos && t != token::kChunkEos) logits[(size_t) t] = kNever;
    return next(logits);
}

int32_t Words::next(std::vector<float>& logits) {
    // listen and speak are answers to one question at a second's start, and the slots are the protocol's own: never words. (Voice::kTexts on:
    // the slots and the tokens behind them, which the voice does not know.)
    logits[(size_t) token::kListen] = logits[(size_t) token::kSpeak] = kNever;
    std::fill(logits.begin() + Voice::kTexts, logits.end(), kNever);
    const float top = *std::max_element(logits.begin(), logits.end());
    std::uniform_real_distribution<double> draw(0.0, 1.0);
    if (s_.temperature <= 0.0f) {
        if (logits[(size_t) token::kChunkEos] >= top) return token::kChunkEos;
    } else {
        double all = 0;
        for (const float l : logits) all += std::exp(l - top);
        if (draw(rng_) * all < std::exp(logits[(size_t) token::kChunkEos] - top)) return token::kChunkEos;
    }
    logits[(size_t) token::kChunkEos] = logits[(size_t) token::kTtsPad] = kNever;
    std::vector<int32_t> recent(said_.end() - (long) std::min(said_.size(), (size_t) std::max(s_.window, 0)), said_.end());
    std::sort(recent.begin(), recent.end());
    recent.erase(std::unique(recent.begin(), recent.end()), recent.end());
    for (const int32_t t : recent) {
        float& l = logits[(size_t) t];
        l = l > 0.0f ? l / s_.repetition : l * s_.repetition;
    }
    int32_t pick = 0;
    if (s_.temperature <= 0.0f) {
        pick = (int32_t) (std::max_element(logits.begin(), logits.end()) - logits.begin());
    } else {
        best_.resize(logits.size());
        for (size_t i = 0; i < logits.size(); ++i) best_[i] = {logits[i], (int32_t) i};
        const size_t k = s_.top_k > 0 ? std::min((size_t) s_.top_k, best_.size()) : best_.size();
        const auto more = [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; };
        std::partial_sort(best_.begin(), best_.begin() + (long) k, best_.end(), more);
        std::vector<double> p(k);
        double sum = 0;
        for (size_t i = 0; i < k; ++i) sum += p[i] = std::exp((double) (best_[i].first - best_[0].first) / s_.temperature);
        double kept = 0;
        size_t n = 0;
        while (n < k) {   // the first token past top_p stays
            kept += p[n++];
            if (s_.top_p > 0.0f && kept > s_.top_p * sum) break;
        }
        double at = draw(rng_) * kept;
        size_t i = 0;
        while (i + 1 < n && at >= p[i]) at -= p[i++];
        pick = best_[i].second;
    }
    if (!control(pick)) said_.push_back(pick);
    return pick;
}

Duplex::Duplex(model::ModelSession& core, int64_t vocabulary, int width, int64_t context, int core_card, Hearing& hearing, Sight* sight, Voice* voice,
               Vocoder* vocoder, int side_card)
    : core_(core), vocabulary_(vocabulary), context_(context), width_(width), core_card_(core_card), side_card_(side_card), hearing_(hearing),
      sight_(sight), voice_(voice), vocoder_(vocoder) {}

bool Duplex::room(int64_t more, std::string& err) const {
    if (position() + more <= context_) return true;
    err = "the conversation is full: " + std::to_string(position()) + " of " + std::to_string(context_) + " positions";
    return false;
}

// The waiting tokens as one window of the core, its last row's logits and hidden row taken when asked for.
bool Duplex::feed(bool logits, bool hidden, std::string& err) {
    if (wait_.empty()) return true;
    model::DecodeRequest r;
    r.tokens = wait_.data();
    r.n_tokens = (int) wait_.size();
    r.pos = pos_;
    std::vector<float> all;
    if (logits) {
        logits_.resize((size_t) vocabulary_);
        r.logits = logits_.data();
    }
    if (hidden) {
        all.resize(wait_.size() * (size_t) width_);
        r.hidden = all.data();
    }
    if (const model::Result x = core_.decode_window(r); !x.ok()) {
        err = x.message;
        return false;
    }
    if (hidden) hidden_.assign(all.end() - width_, all.end());
    if (trace) {
        trace->tokens.insert(trace->tokens.end(), wait_.begin(), wait_.end());
        for (size_t i = 0; i < wait_.size() * 3; ++i) trace->places.push_back((int32_t) (place_ + (int64_t) (i / 3)));
    }
    pos_ += (int64_t) wait_.size();
    place_ += (int64_t) wait_.size();
    wait_.clear();
    return true;
}

void Duplex::Input::word_at(int32_t t, int64_t time, int64_t down, int64_t across) {
    tokens.push_back(t);
    for (const int64_t p : {time, down, across}) places.push_back((int32_t) p);
    rows.resize(tokens.size() * (size_t) width, 0.0f);
}
void Duplex::Input::word(int32_t t) {
    word_at(t, next, next, next);
    ++next;
}
void Duplex::Input::sound(const std::vector<float>& r) {
    const size_t at = rows.size();
    for (size_t i = 0; i < r.size() / (size_t) width; ++i, ++next) word_at(-1, next, next, next);
    std::copy(r.begin(), r.end(), rows.begin() + (long) at);
}
// A picture stands at one moment; its rows lie on a sheet whose corner is that moment's position, the brackets just outside of two corners.
void Duplex::Input::picture(const std::vector<float>& r, int across, int down) {
    const int64_t at = next, before = std::max<int64_t>(at - 1, 0);
    word_at(token::kImage, at, before, before);
    const size_t first = rows.size();
    for (int y = 0; y < down; ++y)
        for (int x = 0; x < across; ++x) word_at(-1, at, at + y, at + x);
    std::copy(r.begin(), r.end(), rows.begin() + (long) first);
    word_at(token::kImageEnd, at, at + down, at + across);
    next = at + std::max(across, down) + 1;
}

bool Duplex::read(const Input& in, std::string& err) {
    const int n = (int) in.tokens.size();
    if (const model::Result x = core_.prefill_placed(in.tokens.data(), in.rows.data(), n, pos_, in.places.data(), in.next); !x.ok()) {
        err = x.message;
        return false;
    }
    if (trace) {
        trace->tokens.insert(trace->tokens.end(), in.tokens.begin(), in.tokens.end());
        trace->places.insert(trace->places.end(), in.places.begin(), in.places.end());
        for (int i = 0; i < n; ++i)
            if (in.tokens[(size_t) i] < 0) trace->rows.insert(trace->rows.end(), in.rows.begin() + (long) i * width_, in.rows.begin() + (long) (i + 1) * width_);
    }
    pos_ += n;
    place_ = in.next;
    return true;
}

bool Duplex::open(const std::vector<int32_t>& system, const std::vector<float>& sample, const Vocoder::Speaker* speaker, const Settings& how,
                  std::string& err, const std::vector<int32_t>& after) {
    how_ = how;
    rng_.seed(how.words.seed + 1);
    how_.voice.rng = how.words.temperature > 0.0f ? &rng_ : nullptr;
    words_ = std::make_unique<Words>(how.words);
    pos_ = place_ = seconds_ = 0;
    in_turn_ = heard_voice_ = act_eos_owed_ = false;
    act_end_ = 0;
    events_.clear();
    wait_.clear();
    std::vector<float> heard;
    {
        const core::OnDevice on(side_card_);
        ear_ = hearing_.ear(err);
        if (!ear_) return false;
        if (!sample.empty() && !hearing_.read(sample.data(), (int64_t) sample.size(), heard, err)) return false;
        turn_.reset();
        sound_.reset();
        if (how_.sound && voice_ && !(turn_ = voice_->turn(err))) return false;
        if (how_.sound && voice_ && vocoder_ && speaker && !(sound_ = vocoder_->turn(*speaker, err))) return false;
    }
    const core::OnDevice on(core_card_);
    if (!room((int64_t) (system.size() + after.size() + heard.size() / (size_t) width_) + 3, err)) return false;
    Input in;
    in.width = width_;
    for (const int32_t t : system) in.word(t);
    if (!heard.empty()) {
        in.word(token::kAudioStart);
        in.sound(heard);
        in.word(token::kAudioEnd);
    }
    for (const int32_t t : after) in.word(t);
    in.word(token::kImEnd);
    if (!read(in, err)) return false;
    core_.end_prompt();
    return true;
}

bool Duplex::second(const float* pcm, int64_t n, const Picture* seen, Second& out, std::string& err) {
    out = Second();
    if (!ear_) {
        err = "no conversation is open";
        return false;
    }
    Clock c;
    heard_voice_ = heard_voice_ || !how_.wait || voice_in(pcm, n);
    std::vector<float> heard, sheet;
    int across = 0, down = 0;
    {
        const core::OnDevice on(side_card_);
        if (!hearing_.listen(*ear_, pcm, n, heard, err)) return false;
        out.ms_hear = c.lap();
        if (heard.empty()) return true;   // not a full second yet
        if (seen != nullptr && sight_ != nullptr && !sight_->look(seen->rgb, seen->size, sheet, across, down, err)) return false;
        out.ms_see = c.lap();
    }
    out.heard = true;
    const int acts = how_.agent ? std::max(how_.act_listening, how_.act_speaking) + 4 : 0;
    if (!room((int64_t) ((heard.size() + sheet.size()) / (size_t) width_ + events_.size()) + how_.tokens + 12 + acts, err)) return false;
    {
        const core::OnDevice on(core_card_);
        Input in;
        in.width = width_;
        in.next = place_;
        for (const int32_t t : wait_) in.word(t);   // the end of the second before
        wait_.clear();
        in.word(token::kUnit);
        if (!sheet.empty()) {
            in.word(token::kVideoSlot);
            in.picture(sheet, across, down);
            in.word(token::kVideoSlotEnd);
        }
        in.word(token::kAudioSlot);
        in.sound(heard);
        in.word(token::kAudioSlotEnd);
        if (!events_.empty()) {
            in.word(token::kEventSlot);
            for (const int32_t t : events_) in.word(t);
            in.word(token::kEventSlotEnd);
            events_.clear();
        }
        if (!read(in, err)) return false;
        wait_ = {token::kSpokenSlot};   // (a window of its own: its logits decide)
        if (!feed(true, false, err)) return false;
        out.ms_read = c.lap();
        if (!words(out, err)) return false;
        wait_.push_back(token::kSpokenSlotEnd);
        out.ms_words = c.lap();
        if (how_.agent && !act(out, err)) return false;
        wait_.push_back(token::kUnitEnd);
    }
    ++seconds_;
    out.ms_acts = c.lap();
    if (!out.speaks || !turn_) return true;
    const core::OnDevice on(side_card_);
    if (!voice_->speak(*turn_, out.said, spoken_rows_.data(), out.ends_turn, how_.voice, out.codes, err)) return false;
    out.ms_voice = c.lap();
    if (sound_ && !vocoder_->say(*sound_, out.codes, out.ends_turn, out.sound, err)) return false;
    out.ms_sound = c.lap();
    if (out.ends_turn) turn_->restart();
    return true;
}

// The decision at the spoken slot, then the second's words.
bool Duplex::words(Second& out, std::string& err) {
    spoken_rows_.clear();
    out.chance = Words::chance(logits_);
    // a turn that has begun goes on until the core ends it
    out.speaks = seconds_ >= how_.listen_first && heard_voice_ && (in_turn_ || out.chance > how_.speak_above);
    wait_.push_back(out.speaks ? token::kSpeak : token::kListen);
    if (!out.speaks) return true;
    const bool open = in_turn_;
    in_turn_ = true;
    for (int step = 1;; ++step) {
        // the last word is read for its hidden row, then the second ends; so it does for an agent behind a turn's end or a silent second
        const bool full = step >= how_.tokens - 1 || (how_.agent && !out.said.empty() && (out.ends_turn || out.said.back() == token::kTtsPad));
        if (!feed(!full, step > 1, err)) return false;
        if (step > 1) spoken_rows_.insert(spoken_rows_.end(), hidden_.begin(), hidden_.end());
        if (full) {
            wait_.push_back(token::kChunkEos);
            break;
        }
        const int32_t t = how_.agent ? words_->next(logits_, step == 1, open) : words_->next(logits_);
        wait_.push_back(t);
        if (t == token::kChunkEos || t == token::kChunkTtsEos) break;
        out.said.push_back(t);
        out.ends_turn = t == token::kTurnEos;
        in_turn_ = !out.ends_turn;
    }
    return true;
}

// What an agent does beside its words: one slot a second, in which only the protocol's next tokens count, the likeliest of them. A call or a thought
// longer than the second's budget goes on in the next one.
bool Duplex::act(Second& out, std::string& err) {
    using namespace token;
    wait_.push_back(kActSlot);
    const int budget = out.speaks ? how_.act_speaking : how_.act_listening;
    bool first = true;
    for (int step = 0; step < budget; ++step, first = false) {
        if (!feed(true, false, err)) return false;
        const auto better = [&](int32_t a, int32_t b) { return logits_[(size_t) a] > logits_[(size_t) b] ? a : b; };
        int32_t t = 0;
        if (act_end_ != 0) {
            t = (int32_t) (std::max_element(logits_.begin(), logits_.begin() + kOrdinary) - logits_.begin());
            if (act_words_ > 0 || act_end_ != kCallEnd) t = better(t, act_end_);
        } else {
            t = better(first && !act_eos_owed_ ? kNoAction : kActEos, kCall);
            if (how_.think) t = better(t, kThink);
        }
        out.acts.push_back(t);
        wait_.push_back(t);
        if (t == kNoAction || t == kActEos) {
            act_eos_owed_ = false;
            wait_.push_back(kActSlotEnd);
            return true;
        }
        if (t == act_end_) act_end_ = 0;
        else if (t == kCall || t == kThink) act_end_ = t == kCall ? kCallEnd : kThinkEnd, act_words_ = 0;
        else ++act_words_;
    }
    act_eos_owed_ = act_end_ == 0;
    wait_.insert(wait_.end(), {kActBudget, kActSlotEnd});
    return true;
}

void Duplex::tool_started(const std::vector<int32_t>& id) {
    using namespace token;
    events_.insert(events_.end(), {kToolEvent, kCallId});
    events_.insert(events_.end(), id.begin(), id.end());
    events_.insert(events_.end(), {kCallIdEnd, kToolStarted, kToolEventEnd});
}
void Duplex::tool_result(const std::vector<int32_t>& id, const std::vector<int32_t>& text) {
    using namespace token;
    events_.insert(events_.end(), {kToolEvent, kCallId});
    events_.insert(events_.end(), id.begin(), id.end());
    events_.insert(events_.end(), {kCallIdEnd, kResult});
    events_.insert(events_.end(), text.begin(), text.end());
    events_.insert(events_.end(), {kResultEnd, kToolEventEnd});
}
void Duplex::note(const std::vector<int32_t>& text) {
    events_.push_back(token::kNote);
    events_.insert(events_.end(), text.begin(), text.end());
    events_.push_back(token::kNoteEnd);
}

void Duplex::interrupt() {
    in_turn_ = false;
    if (turn_) turn_->restart();
    if (sound_) vocoder_->restart(*sound_);
}

}  // namespace xolotl::models::minicpmo
