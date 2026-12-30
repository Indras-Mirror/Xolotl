// src/models/minicpmo/live.cpp - messages in, one second of the conversation at a time (live.hpp).
#include "models/minicpmo/live.hpp"

#include "models/minicpmo/duplex.hpp"
#include "models/minicpmo/picture.hpp"
#include "xolotl/core/model_file.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/platform/file.hpp"
#include "xolotl/program/qwen_forms.hpp"
#include "xolotl/program/tokenizer.hpp"
#include "xolotl/vision/preprocess.hpp"
#include "xolotl/vision/video.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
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

    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid,
                               const std::function<void()>& between) override {
        vision::Image img;
        model::ImageSheet sheet;
        std::string err;
        if (!vision::decode_image(data, bytes, img, err)) return {model::Status::Error, err};
        const core::OnDevice on(ask_.device);
        if (!read_picture(sight_, img.rgb.data(), {img.w, img.h}, kCoreWidth, rows, sheet, err, 9, between)) return {model::Status::Error, err};
        n_rows = sheet.rows();
        grid = sheet.grid();
        return {};
    }
    std::vector<int32_t> sheet_marks() const override { return kSheetMarks; }

    bool reads_video() const override { return ask_.see; }
    bool hears_audio() const override { return true; }

    // A text request's sound file through the same ears as a video's sound: the whole recording, its rows ten a second.
    model::Result encode_audio(const std::string& sound, std::vector<float>& rows, int& n_rows, const std::function<void()>& between) override {
        constexpr size_t kMost = 600 * (size_t) kRate;   // ten minutes, as the server's decoder cuts a clip
        n_rows = 0;
        std::vector<float> pcm;
        if (!read_floats(sound, kMost, pcm)) return {model::Status::Error, "cannot read the sound"};
        if (pcm.empty()) return {model::Status::Error, "the sound is empty"};
        if (between) between();
        const core::OnDevice on(ask_.device);
        std::string err;
        if (!hearing_.read(pcm.data(), (int64_t) pcm.size(), rows, err)) return {model::Status::Error, err};
        n_rows = (int) (rows.size() / kCoreWidth);
        return {};
    }

    // As the release's get_video_frame_audio_segments: a picture a second, and past `most` seconds as many spread evenly over tenths of a second. The whole
    // sound is heard at once and its rows, ten a second, are dealt to the pictures.
    model::Result encode_video(const std::string& path, const std::string& sound, double fps, int most,
                               const std::function<bool(const std::vector<float>& rows, int n, model::ImageGrid grid)>& put, Film& film,
                               const std::function<void()>& between) override {
        constexpr int kRowsASecond = 10;
        film = {};
        vision::VideoOptions vo;
        vo.source_size = true;            // the eyes resize a picture themselves
        vo.max_held_pixels = 1ll << 30;   // 3 GiB of RGB at most
        double length = 0;
        vo.sample = [&](int64_t total, double src_fps) {
            const double src = src_fps > 0 ? src_fps : 24.0, rate = fps > 0 ? fps : 1.0;
            length = (double) total / src;
            const auto shown_at = [&](double t, double step) {   // the last frame that begins before the middle of the step from `t`
                return std::clamp<int64_t>((int64_t) std::ceil((t + step / 2) * src - 1e-6) - 1, 0, total - 1);
            };
            std::vector<int64_t> at;
            const int64_t n = std::max<int64_t>(std::llround(length * rate), 1);
            const int64_t tenths = std::max<int64_t>(std::llround(length * 10), 1);
            for (int64_t i = 0; i < std::min<int64_t>(n, most); ++i) {
                const double t = n <= most ? (double) i / rate : (double) (i * (tenths - 1) / std::max(most - 1, 1)) / 10;
                film.times.push_back(t);
                at.push_back(shown_at(t, n <= most ? 1 / rate : 0.1));
            }
            return at;
        };
        vision::Video v;
        std::string err;
        if (!vision::read_video(path, vo, v, err)) return {model::Status::Error, err};
        const size_t n = v.indices.size(), frame = (size_t) v.canvas.w * (size_t) v.canvas.h * 3;
        if (n == 0 || n != film.times.size()) return {model::Status::Error, "the video has no pictures"};
        const core::OnDevice on(ask_.device);
        std::vector<float> heard;
        if (!sound.empty()) {
            std::vector<float> pcm;
            if (!read_floats(sound, (size_t) std::llround(length * kRate), pcm)) return {model::Status::Error, "cannot read the video's sound"};
            if (between) between();
            if (!hearing_.read(pcm.data(), (int64_t) pcm.size(), heard, err)) return {model::Status::Error, err};
        }
        const int64_t all = (int64_t) (heard.size() / kCoreWidth);
        std::vector<float> rows;
        for (size_t i = 0; i < n; ++i) {
            if (between) between();
            model::ImageSheet sheet;
            if (!read_picture(sight_, v.frames.data() + i * frame, {v.canvas.w, v.canvas.h}, kCoreWidth, rows, sheet, err, 1)) return {model::Status::Error, err};
            film.picture_rows = sheet.rows();
            if (!put(rows, sheet.rows(), sheet.grid())) return {model::Status::Error, "the pictures could not be written"};
            if (sound.empty()) continue;
            const auto row_at = [&](size_t k) { return k < n ? std::min<int64_t>(std::llround(film.times[k] * kRowsASecond), all) : all; };
            const int64_t from = row_at(i), to = row_at(i + 1);
            film.sound_rows.push_back((int) (to - from));
            if (to == from) continue;
            rows.assign(heard.begin() + (long) (from * kCoreWidth), heard.begin() + (long) (to * kCoreWidth));
            if (!put(rows, (int) (to - from), {})) return {model::Status::Error, "the sound could not be written"};
        }
        return {};
    }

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

    static bool read_floats(const std::string& path, size_t most, std::vector<float>& out) {
        std::FILE* f = platform::open_file_utf8(path, "rb");
        if (!f) return false;
        out.resize(most);
        out.resize(std::fread(out.data(), sizeof(float), most, f));
        std::fclose(f);
        return true;
    }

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
        detailed_.clear();
        later_.clear();
        arrived_ = 0;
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
        if (num("motion") == 0 || size[0] <= 0) {   // (0 x 0: there is nothing to see any more)
            seen_ = {};
            picture_.clear();
            later_.clear();
            arrived_ = 0;
        }
        if (size[0] <= 0 || size[1] <= 0 || size[0] > 8192 || size[1] > 8192 || bytes.size() != 8 + (size_t) size[0] * (size_t) size[1] * 3) return;
        const Sight::Size is{size[0], size[1]};
        // the first picture of a second is the one it is about, those behind it show what moves; without `motion` the last one counts
        if (num("motion") != 0 && arrived_ > 0 && !picture_.empty() && is.w == size_.w && is.h == size_.h) {
            later_.push_back(std::move(bytes));
        } else {
            picture_ = std::move(bytes);
            size_ = is;
            later_.clear();
        }
        ++arrived_;
        seen_ = {picture_.data() + 8, size_};
    }

    // Whether the picture is another one than the last that was looked at in detail: some of 64 x 36 places have changed. (Every detailed look costs
    // the conversation up to 700 positions, a plain one about 70.)
    bool fresh() {
        constexpr int kX = 64, kY = 36, kApart = 5;   // seconds between two of them at least
        if (num("detail") <= 1 || (!detailed_.empty() && second_ < detailed_at_ + kApart)) return false;
        std::vector<int> now;
        for (int y = 0; y < kY; ++y)
            for (int x = 0; x < kX; ++x) {   // the mean of a place's pixels
                const int x0 = seen_.size.w * x / kX, x1 = std::max(seen_.size.w * (x + 1) / kX, x0 + 1), y0 = seen_.size.h * y / kY, y1 = std::max(seen_.size.h * (y + 1) / kY, y0 + 1);
                int64_t sum = 0;
                for (int v = y0; v < y1; ++v)
                    for (int i = x0 * 3; i < x1 * 3; ++i) sum += seen_.rgb[(size_t) v * seen_.size.w * 3 + i];
                now.push_back((int) (sum / ((int64_t) (x1 - x0) * (y1 - y0) * 3)));
            }
        int moved = 0;
        for (size_t i = 0; i < now.size() && detailed_.size() == now.size(); ++i) moved += std::abs(now[i] - detailed_[i]) > 6;
        if (detailed_.size() == now.size() && moved < 6) return false;
        detailed_ = std::move(now);
        detailed_at_ = second_;
        return true;
    }

    void second(size_t behind) {
        Duplex::Second s;
        std::string err;
        if (seen_.rgb) seen_.most = fresh() ? (int) num("detail") : 1;
        std::vector<uint8_t> moving;
        Duplex::Picture moves{nullptr, size_};
        if (seen_.rgb && !later_.empty()) {   // four of them at most, evenly over the second
            std::vector<const uint8_t*> frames;
            const size_t n = later_.size(), take = std::min<size_t>(n, 4);
            for (size_t i = 0; i < take; ++i) frames.push_back(later_[(i + 1) * n / take - 1].data() + 8);
            moving = sheet_of(frames, moves.size);
            moves.rgb = moving.data();
        }
        if (!talk_->second(heard_.data(), kRate, seen_.rgb ? &seen_ : nullptr, s, err, moves.rgb ? &moves : nullptr)) return end("error", err);
        if (!later_.empty()) {   // what is seen from now on, until the next one comes
            picture_ = std::move(later_.back());
            seen_ = {picture_.data() + 8, size_};
            later_.clear();
        }
        arrived_ = 0;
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
                                                    {"agent", "0"}, {"think", "0"}, {"detail", "1"}, {"motion", "0"}};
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
    Sight::Size size_;
    std::vector<std::vector<uint8_t>> later_;             // the pictures behind it in the same second (motion=1)
    int arrived_ = 0;                                     // pictures in this second
    Duplex::Picture seen_;
    std::vector<int> detailed_;                           // the last picture looked at in detail, small, and its second
    long detailed_at_ = 0;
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
