// src/models/minicpmo/duplex_check.cpp - a whole full-duplex conversation from files: the microphone's sound in, a second at a time, the replies out.
//   duplex_check PACK PARTS VOCODER SPEAKER|- SYSTEM.i32 SAMPLE.f32|- MICROPHONE.f32 OUT [name=value ...]
// SPEAKER: the vocoder's voice file (-: text alone); SYSTEM: the system prompt's tokens; the sounds are raw FP32, mono, 16 kHz.
// OUT.jsonl: a line a second (decision, tokens, times); OUT.f32: the replies at 24 kHz, each second's sound where it is heard.
// pictures=NAME: a frame a second, NAME.rgb (8-bit RGB frames one behind the other) and NAME.size (width, height as i32); also=MICROPHONE,OUT[,NAME]: another conversation after the first (any number); the other names: kv (fp16,
// int8), context, resident (cells of keys and values on the card, 0 all), side (the card of the small models), helper (core_cards: experts on that card too), seed, temperature, above, listen, trace (1: OUT.tokens, OUT.places as i32, OUT.rows as FP32: all the core read)
#include "models/minicpmo/cards.hpp"
#include "models/minicpmo/duplex.hpp"
#include "models/qwen35/adapter.hpp"
#include "xolotl/core/model_file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>

using namespace xolotl;
using namespace xolotl::models::minicpmo;

template <typename T>
static std::vector<T> file(const std::string& path) {
    std::vector<T> v;
    if (path == "-") return v;
    v.resize((size_t) std::filesystem::file_size(path) / sizeof(T));
    std::ifstream(path, std::ios::binary).read((char*) v.data(), (std::streamsize) (v.size() * sizeof(T)));
    return v;
}
static int fail(const std::string& what) { return std::fprintf(stderr, "duplex_check: %s\n", what.c_str()), 1; }
static std::string list(const std::vector<int32_t>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
}

int main(int argc, char** argv) try {
    if (argc < 9) return fail("PACK PARTS VOCODER SPEAKER|- SYSTEM.i32 SAMPLE.f32|- MICROPHONE.f32 OUT [name=value ...]");
    struct Talk {
        std::string mic, out, pictures;
    };
    std::vector<Talk> talks{{argv[7], argv[8], ""}};
    std::string kv = "fp16";
    std::map<std::string, double> opt{{"context", 8192}, {"resident", 0}, {"side", 0}, {"seed", 0}, {"temperature", 0.7}, {"above", 0.3}, {"listen", 0}, {"trace", 0}, {"helper", 0}, {"wait", 1}};
    for (int i = 9; i < argc; ++i) {
        const std::string a = argv[i];
        const size_t eq = a.find('=');
        if (a.rfind("also=", 0) == 0) {
            const std::string v = a.substr(5);
            const size_t c1 = v.find(','), c2 = v.find(',', c1 + 1);
            if (c1 == std::string::npos) return fail("also=MICROPHONE,OUT[,PICTURES]");
            talks.push_back({v.substr(0, c1), v.substr(c1 + 1, c2 - c1 - 1), c2 == std::string::npos ? "" : v.substr(c2 + 1)});
            continue;
        }
        if (a.rfind("pictures=", 0) == 0 || a.rfind("kv=", 0) == 0) {
            (a[0] == 'k' ? kv : talks[0].pictures) = a.substr(eq + 1);
            continue;
        }
        if (eq == std::string::npos || !opt.count(a.substr(0, eq))) return fail("unknown option " + a);
        opt[a.substr(0, eq)] = std::atof(a.c_str() + eq + 1);
    }
    const int side = (int) opt["side"];
    const std::string pack = argv[1], speaker_file = argv[4];
    const bool sees = std::any_of(talks.begin(), talks.end(), [](const Talk& t) { return !t.pictures.empty(); });
    std::string err;

    // the small models first: the core sizes itself from what is left on its card
    Parts parts, vparts, sparts;
    Hearing hearing;
    Sight sight;
    Voice voice;
    Vocoder vocoder;
    std::unique_ptr<Vocoder::Speaker> speaker;
    cudaSetDevice(side);
    if (!parts.open(core::FileRange(argv[2]), err) || !hearing.load(parts, 2048, err)) return fail(err);
    if (sees && !sight.load(parts, 2048, err)) return fail(err);
    if (speaker_file != "-") {
        if (!voice.load(parts, 2048, err) || !vparts.open(core::FileRange(argv[3]), err) || !vocoder.load(vparts, err) ||
            !sparts.open(core::FileRange(speaker_file), err) || !(speaker = vocoder.speaker(sparts, err)))
            return fail(err);
    }
    std::printf("the small models: %.0f MiB on card %d\n",
                (double) (hearing.device_bytes() + (sees ? sight.device_bytes() : 0) + (speaker ? voice.device_bytes() + vocoder.device_bytes() : 0)) / 1048576.0, side);

    cudaSetDevice(0);
    core::ModelFile file_;
    if (!file_.open(pack, err, true) || !file_.load_meta(err) || !file_.register_gguf_view(err)) return fail(err);
    const auto adapter = models::qwen35::make_moe_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.gpus = core_cards(opt["helper"], side);
    req.max_context = (int64_t) opt["context"];
    req.kv = kv;
    req.kv_resident = (int64_t) opt["resident"];
    req.keep_hidden = true;
    model::Started core;
    if (const model::Result r = adapter->start(req, core); !r.ok() || core.sessions.empty()) return fail(r.message);
    const model::ModelDesc& d = core.model->desc();

    Duplex talk(*core.sessions[0], d.n_vocab, (int) d.n_embd, req.max_context, 0, hearing, sees ? &sight : nullptr, speaker ? &voice : nullptr, speaker ? &vocoder : nullptr, side);
    Duplex::Settings how;
    how.words.seed = (uint64_t) opt["seed"];
    how.words.temperature = (float) opt["temperature"];
    how.speak_above = (float) opt["above"];
    how.listen_first = (int) opt["listen"];
    how.sound = speaker != nullptr;
    how.wait = opt["wait"] > 0;
    for (const Talk& t : talks) {
        Duplex::Trace trace;
        talk.trace = opt["trace"] > 0 ? &trace : nullptr;
        if (!talk.open(file<int32_t>(argv[5]), file<float>(argv[6]), speaker.get(), how, err)) return fail(err);
        std::printf("the prompt: %lld positions\n", (long long) talk.position());

        const std::vector<float> mic = file<float>(t.mic);
        const std::vector<uint8_t> frames = t.pictures.empty() ? std::vector<uint8_t>() : file<uint8_t>(t.pictures + ".rgb");
        const std::vector<int32_t> size = t.pictures.empty() ? std::vector<int32_t>{0, 0} : file<int32_t>(t.pictures + ".size");
        const size_t frame = (size_t) size[0] * size[1] * 3;
        std::ofstream log(t.out + ".jsonl");
        std::vector<float> sound;   // the replies on the microphone's clock: a second's reply starts when that second is over
        double worst = 0, sum = 0;
        int n = 0;
        for (size_t at = 0; at + kRate <= mic.size(); at += kRate) {
            Duplex::Second s;
            const size_t f = at / kRate * frame;
            const Duplex::Picture seen{frames.data() + f, {size[0], size[1]}};
            if (!talk.second(&mic[at], kRate, frame > 0 && f + frame <= frames.size() ? &seen : nullptr, s, err)) return fail(err);
            const size_t start = std::max(sound.size(), (at / kRate + 1) * (size_t) Vocoder::kRate);
            if (!s.sound.empty()) {
                sound.resize(start, 0.0f);
                sound.insert(sound.end(), s.sound.begin(), s.sound.end());
            }
            char line[256];
            std::snprintf(line, sizeof line, "{\"second\":%zu,\"heard\":%s,\"speaks\":%s,\"chance\":%.5f,\"ends\":%s,\"ms\":[%.1f,%.1f,%.1f,%.1f,%.1f,%.1f],\"samples\":%zu,",
                          at / kRate, s.heard ? "true" : "false", s.speaks ? "true" : "false", (double) s.chance, s.ends_turn ? "true" : "false", s.ms_hear, s.ms_see,
                          s.ms_read, s.ms_words, s.ms_voice, s.ms_sound, s.sound.size());
            log << line << "\"said\":" << list(s.said) << ",\"codes\":" << list(s.codes) << "}\n" << std::flush;
            if (at > 0) worst = std::max(worst, s.ms()), sum += s.ms(), ++n;
        }
        if (talk.trace) {
            const auto put = [&](const char* name, const void* p, size_t bytes) {
                std::ofstream(t.out + name, std::ios::binary).write((const char*) p, (std::streamsize) bytes);
            };
            put(".tokens", trace.tokens.data(), trace.tokens.size() * 4);
            put(".places", trace.places.data(), trace.places.size() * 4);
            put(".rows", trace.rows.data(), trace.rows.size() * 4);
        }
        std::ofstream(t.out + ".f32", std::ios::binary).write((const char*) sound.data(), (std::streamsize) (sound.size() * 4));
        std::printf("%s: %zu seconds; one takes %.0f ms, at most %.0f; %lld positions\n", t.out.c_str(), mic.size() / kRate, n ? sum / n : 0.0, worst, (long long) talk.position());
    }
    return 0;
} catch (const std::exception& e) {
    return fail(e.what());
}
