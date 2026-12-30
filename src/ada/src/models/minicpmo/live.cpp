// src/models/minicpmo/live.cpp - messages in, one second of the conversation at a time (live.hpp).
#include "models/minicpmo/live.hpp"

#include "models/minicpmo/duplex.hpp"
#include "xolotl/core/model_file.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/program/qwen_forms.hpp"
#include "xolotl/program/tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <sstream>

namespace xolotl::models::minicpmo {
namespace {

std::string json_text(const std::string& s) {
    std::string out = "\"";
    char b[8];
    for (const char c : s) {
        if (c == '"' || c == '\\') out += '\\', out += c;
        else if ((unsigned char) c < 32) std::snprintf(b, sizeof b, "\\u%04x", c), out += b;
        else out += c;
    }
    return out + "\"";
}

// The bytes of `s` up to its last whole UTF-8 character; the rest stays in it for the next words.
std::string whole_characters(std::string& s) {
    size_t cut = s.size();
    for (size_t back = 1; back <= 4 && back <= s.size(); ++back) {
        const unsigned char c = (unsigned char) s[s.size() - back];
        if ((c & 0xC0) == 0x80) continue;
        const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        if (need > back) cut = s.size() - back;
        break;
    }
    std::string out = s.substr(0, cut);
    s.erase(0, cut);
    return out;
}

class LiveTalk final : public model::Live {
public:
    explicit LiveTalk(const model::LiveRequest& ask) : ask_(ask) { opt_["voice"] = ask.voice; }

    bool load(std::string& err) {
        const core::OnDevice on(ask_.device);
        Parts parts;
        return parts.open(core::FileRange(ask_.senses), err) && hearing_.load(parts, kCoreWidth, err) && voice_.load(parts, kCoreWidth, err) &&
               vocoder_.load(parts, err) && (!ask_.see || sight_.load(parts, kCoreWidth, err)) && speaker(ask_.voice, err) != nullptr;
    }

    model::Result attach(model::ModelSession& session, const model::ModelDesc& desc, int device, int64_t context, const std::string& pack, Say say) override {
        std::string err;
        if (desc.n_embd != kCoreWidth) return {model::Status::Refused, "the pack's core has " + std::to_string(desc.n_embd) + " wide rows, the small models want 2048"};
        if (!load_words(pack, err)) return {model::Status::Error, err};
        say_ = std::move(say);
        talk_ = std::make_unique<Duplex>(session, desc.n_vocab, kCoreWidth, context, device, hearing_, ask_.see ? &sight_ : nullptr, &voice_, &vocoder_, ask_.device);
        // two seconds of nothing in a conversation of its own, so that every kernel is loaded before the first real one starts
        if (!open("", err)) return {model::Status::Error, err};
        const std::vector<float> nothing((size_t) kRate, 0.0f);
        Duplex::Second s;
        for (int i = 0; i < 2; ++i)
            if (!talk_->second(nothing.data(), kRate, nullptr, s, err)) return {model::Status::Error, err};
        return {};
    }

    void put(char kind, std::vector<uint8_t>&& bytes) override {
        const std::lock_guard<std::mutex> l(m_);
        if (kind == 'o' || kind == 'c') q_.clear(), waiting_ = 0;   // what is left of the conversation before is of no use
        if (kind == 'a') {   // whole seconds: pieces join the last sound that waits
            waiting_ += bytes.size();
            if (!q_.empty() && q_.back().kind == 'a' && q_.back().bytes.size() < kSecondBytes) {
                q_.back().bytes.insert(q_.back().bytes.end(), bytes.begin(), bytes.end());
                return;
            }
        }
        q_.push_back({kind, std::move(bytes)});
    }

    bool due() override {
        const std::lock_guard<std::mutex> l(m_);
        return !q_.empty() && (q_.size() > 1 || q_.front().kind != 'a' || heard_.size() * 4 + q_.front().bytes.size() >= kSecondBytes);
    }

    bool on() const override { return live_; }

    void step() override {
        Message m;
        size_t behind = 0;
        {
            const std::lock_guard<std::mutex> l(m_);
            if (q_.empty()) return;
            m = std::move(q_.front());
            q_.pop_front();
            if (m.kind == 'a') {
                const size_t want = kSecondBytes - std::min(heard_.size() * 4, kSecondBytes);
                if (m.bytes.size() > want) {   // the rest is a later second's
                    q_.push_front({'a', std::vector<uint8_t>(m.bytes.begin() + (long) want, m.bytes.end())});
                    m.bytes.resize(want);
                }
                waiting_ -= m.bytes.size();
            }
            behind = waiting_ / 4;
        }
        std::string err;
        if (m.kind == 'o') return start(m.bytes);
        if (m.kind == 'c') return end("closed", "");
        if (!live_) return;
        if (m.kind == 'i') talk_->interrupt();
        else if (m.kind == 't') tell(std::string((const char*) m.bytes.data(), m.bytes.size()));
        else if (m.kind == 'p') look(std::move(m.bytes));
        else if (m.kind == 'a') {
            const size_t at = heard_.size(), n = m.bytes.size() / 4;
            heard_.resize(at + n);
            std::memcpy(heard_.data() + at, m.bytes.data(), n * 4);
            if (heard_.size() >= (size_t) kRate) second(behind);
        }
    }

    int sample_rate() const override { return Vocoder::kRate; }
    bool sees() const override { return ask_.see; }

private:
    static constexpr int kCoreWidth = 2048;
    static constexpr size_t kSecondBytes = (size_t) kRate * 4;
    struct Message {
        char kind = 0;
        std::vector<uint8_t> bytes;
    };
    struct Who {
        std::unique_ptr<Vocoder::Speaker> speaker;
        std::vector<float> sample;
    };

    void say(const std::string& json) { say_('j', json.data(), json.size()); }

    bool load_words(const std::string& path, std::string& err) {
        core::ModelFile pack;
        std::vector<uint8_t> t[3];
        const char* names[3] = {"tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json"};
        if (!pack.open(path, err)) return false;
        for (int i = 0; i < 3; ++i)
            if (!core::read_range(pack.range(names[i]), t[i], err)) return false;
        const auto text = [&](int i) { return std::string_view((const char*) t[i].data(), t[i].size()); };
        words_.set_pretokenize(program::tokenizer::pretok_qwen35);
        return words_.load(text(0), text(1), text(2), err);
    }

    const Who* speaker(const std::string& path, std::string& err) {
        if (const auto it = who_.find(path); it != who_.end()) return &it->second;
        const core::OnDevice on(ask_.device);
        Parts p;
        if (!p.open(core::FileRange(path), err)) return nullptr;
        Who w;
        w.speaker = vocoder_.speaker(p, err);
        const Parts::Tensor* t = p.find("wave16");
        std::vector<uint8_t> wave;
        if (!w.speaker || t == nullptr || !p.read("wave16", "F32", t->shape, wave, err)) {
            if (err.empty()) err = path + ": no recording (wave16) in it";
            return nullptr;
        }
        w.sample.resize(wave.size() / 4);
        std::memcpy(w.sample.data(), wave.data(), wave.size());
        return &(who_[path] = std::move(w));
    }

    // plain text, the parts between 0x1E apart
    bool encode(const std::string& text, std::vector<int32_t>& ids, std::string& err) {
        for (size_t at = 0; at <= text.size();) {
            const size_t end = std::min(text.find('\x1e', at), text.size());
            std::vector<int32_t> part;
            if (end > at && !words_.encode(std::string_view(text).substr(at, end - at), false, {}, {}, part, err)) return false;
            ids.insert(ids.end(), part.begin(), part.end());
            at = end + 1;
        }
        return true;
    }

    double num(const char* n) const { return std::atof(opt_.at(n).c_str()); }

    bool open(const std::string& given, std::string& err) {
        const Who* who = speaker(opt_["voice"], err);
        if (who == nullptr) return false;
        const std::string prompt = given.empty() ? "Streaming Omni Conversation." : given;
        Duplex::Settings how;
        how.agent = num("agent") != 0;
        how.think = num("think") != 0;
        how.words.seed = (uint64_t) num("seed");
        how.words.temperature = (float) num("temperature");
        how.speak_above = (float) num("above");
        how.listen_first = (int) num("listen");
        how.wait = num("wait") != 0;
        if (how.agent) how.tokens = 24;
        const size_t cut = how.agent ? std::min(prompt.find('\f'), prompt.size()) : prompt.size();
        std::vector<int32_t> system{token::kImStart}, after;
        if (!encode(how.agent ? "system\n\x1e" + prompt.substr(0, cut) : "system\n" + prompt + "\n", system, err)) return false;
        if (cut < prompt.size() && !encode(prompt.substr(cut + 1), after, err)) return false;
        return talk_->open(system, who->sample, who->speaker.get(), how, err, after);
    }

    void start(const std::vector<uint8_t>& bytes) {
        std::istringstream lines(std::string((const char*) bytes.data(), bytes.size()));
        std::string first, prompt, word, err;
        std::getline(lines, first);
        std::getline(lines, prompt, '\0');
        if (live_) end("closed", "");
        opt_ = usual_;
        opt_["voice"] = ask_.voice;
        std::istringstream each(first);
        while (std::getline(each, word, '\t')) {
            const size_t eq = word.find('=');
            if (word.empty()) continue;
            if (eq == std::string::npos || !opt_.count(word.substr(0, eq))) return end("error", "unknown option " + word);
            opt_[word.substr(0, eq)] = word.substr(eq + 1);
        }
        text_.clear();
        act_.clear();
        second_ = calls_ = 0;
        if (!open(prompt, err)) return end("error", err);
        live_ = true;
        say("{\"event\":\"open\",\"position\":" + std::to_string(talk_->position()) + "}");
    }

    void end(const char* event, const std::string& why) {
        live_ = false;
        heard_.clear();
        picture_.clear();
        seen_ = {};
        say("{\"event\":\"" + std::string(event) + "\",\"text\":" + json_text(why) + "}");
    }

    void tell(const std::string& all) {
        const size_t stop = std::min(all.find('\n'), all.size()), gap = std::min(all.find(' '), stop);
        const std::string what = all.substr(0, gap);
        std::vector<int32_t> id, said;
        std::string err;
        if (!encode(gap < stop ? all.substr(gap + 1, stop - gap - 1) : "", id, err) || !encode(stop < all.size() ? all.substr(stop + 1) : "", said, err))
            return say("{\"event\":\"refused\",\"text\":" + json_text(err) + "}");
        if (what == "started") talk_->tool_started(id);
        else if (what == "result") talk_->tool_result(id, said);
        else if (what == "note") talk_->note(said);
    }

    void look(std::vector<uint8_t>&& bytes) {
        int32_t size[2] = {0, 0};
        if (bytes.size() >= 8) std::memcpy(size, bytes.data(), 8);
        seen_ = {};
        if (size[0] <= 0 || size[1] <= 0 || size[0] > 8192 || size[1] > 8192 || bytes.size() != 8 + (size_t) size[0] * (size_t) size[1] * 3) return;
        picture_ = std::move(bytes);
        seen_ = {picture_.data() + 8, {size[0], size[1]}};
    }

    void second(size_t behind) {
        Duplex::Second s;
        std::string err;
        if (!talk_->second(heard_.data(), kRate, seen_.rgb ? &seen_ : nullptr, s, err)) return end("error", err);
        heard_.erase(heard_.begin(), heard_.begin() + kRate);
        for (const int32_t t : s.said)
            if (t < token::kOrdinary && (size_t) t < words_.vocab_size()) text_ += words_.token_bytes(t);
        const std::string now = whole_characters(text_);
        char b[256];
        std::snprintf(b, sizeof b, "{\"event\":\"second\",\"n\":%ld,\"speaks\":%s,\"ends\":%s,\"chance\":%.3f,\"ms\":%.0f,\"behind\":%.1f,\"position\":%lld,\"text\":",
                      second_++, s.speaks ? "true" : "false", s.ends_turn ? "true" : "false", s.chance, s.ms(), (double) behind / kRate,
                      (long long) talk_->position());
        say(b + json_text(now) + "}");
        if (!s.sound.empty()) say_('s', s.sound.data(), s.sound.size() * 4);
        for (const int32_t t : s.acts) {
            if (t == token::kCall || t == token::kThink) act_.clear();
            else if (t == token::kCallEnd) say("{\"event\":\"call\",\"id\":\"call_" + std::to_string(++calls_) + "\",\"text\":" + json_text(act_) + "}");
            else if (t == token::kThinkEnd) say("{\"event\":\"thought\",\"text\":" + json_text(act_) + "}");
            else if (t < token::kOrdinary) act_ += words_.token_bytes(t);
        }
    }

    const std::map<std::string, std::string> usual_{{"voice", ""}, {"seed", "0"}, {"temperature", "0.7"}, {"above", "0.3"}, {"listen", "1"}, {"wait", "1"},
                                                    {"agent", "0"}, {"think", "0"}};
    model::LiveRequest ask_;
    Hearing hearing_;
    Voice voice_;
    Vocoder vocoder_;
    Sight sight_;
    std::map<std::string, Who> who_;                      // by file
    std::map<std::string, std::string> opt_ = usual_;     // this conversation's
    program::Tokenizer words_;
    std::unique_ptr<Duplex> talk_;
    Say say_;
    // the thread that runs the model
    std::atomic<bool> live_{false};                       // (others only look at it)
    std::vector<float> heard_;                            // of the second that is coming in
    std::vector<uint8_t> picture_;
    Duplex::Picture seen_;
    std::string text_, act_;                              // bytes of a character that is not whole yet; the call or thought that is being written
    long second_ = 0, calls_ = 0;
    // any thread
    std::mutex m_;
    std::deque<Message> q_;
    size_t waiting_ = 0;                                  // bytes of sound in it
};

}  // namespace

std::unique_ptr<model::Live> make_live(const model::LiveRequest& ask, std::string& err) {
    auto live = std::make_unique<LiveTalk>(ask);
    if (!live->load(err)) return nullptr;
    return live;
}

}  // namespace xolotl::models::minicpmo
