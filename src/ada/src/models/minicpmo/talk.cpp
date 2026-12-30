// src/models/minicpmo/talk.cpp - xolotl-ada-omni: a live conversation with MiniCPM-o and nothing else (live.hpp).
//   xolotl-ada-omni PACK SENSES VOICE [name=value ...]
// SENSES: the small models (tools/convert/minicpmo_sound.py senses), VOICE: a speaker (the same tool's `voice`).
// By itself it is a pipe: raw FP32 mono sound at 16 kHz on stdin, the replies as raw FP32 mono at 24 kHz on stdout, the words on stderr.
// With frames=1 both ways carry live.hpp's messages, [u8 kind][u32 length][bytes], and it says {"event":"ready"} first.
#include "models/minicpmo/cards.hpp"
#include "models/minicpmo/live.hpp"
#include "models/qwen35/adapter.hpp"
#include "xolotl/core/model_file.hpp"
#include "xolotl/platform/process.hpp"
#include "xolotl/platform/system.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <thread>

using namespace xolotl;
using namespace xolotl::models::minicpmo;

namespace {

volatile std::sig_atomic_t g_stop = 0;

int fail(const std::string& what) { return std::fprintf(stderr, "omni: %s\n", what.c_str()), 1; }

bool read_all(void* dst, size_t n) {
    for (size_t got = 0; got < n;) {
        const int64_t r = platform::pipe_read(0, (char*) dst + got, n - got);
        if (r <= 0) return false;
        got += (size_t) r;
    }
    return true;
}

// a word of the JSON lines the pipe mode shows: "text" and whether "ends" is set
std::string text_of(const std::string& json) {
    std::string out;
    size_t at = json.find("\"text\":\"");
    if (at == std::string::npos) return out;
    for (at += 8; at < json.size() && json[at] != '"'; ++at) {
        if (json[at] == '\\' && json[at + 1] == 'u') out += ' ', at += 5;
        else out += json[at] == '\\' ? json[++at] : json[at];
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 4) return fail("PACK SENSES VOICE [name=value ...]");
    const int out_fd = platform::take_stdout();   // the engine's own lines go to stderr from here on
    if (out_fd < 0) return fail("stdout cannot be opened");
    std::signal(SIGINT, [](int) { g_stop = 1; });
    platform::ignore_broken_pipe();
    std::map<std::string, std::string> opt{{"context", "8192"}, {"resident", ""}, {"kv", "int8"}, {"side", "0"}, {"helper", "0"}, {"see", "1"}, {"frames", "0"},
                                           {"record", ""}, {"ablate", ""}};
    std::string talk;   // the rest is the conversation's (live.hpp), for the pipe's one
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i], name = a.substr(0, a.find('='));
        if (a.size() == name.size()) return fail("unknown option " + a);
        if (opt.count(name)) opt[name] = a.substr(name.size() + 1);
        else talk += a + "\t";
    }
    const auto num = [&](const char* n) { return std::atof(opt[n].c_str()); };
    const bool frames = num("frames") != 0;
    std::string err;
    model::LiveRequest ask;
    ask.senses = argv[2];
    ask.voice = argv[3];
    ask.device = (int) num("side");
    ask.see = num("see") != 0;
    const std::unique_ptr<model::Live> live = make_live(ask, err);
    if (!live) return fail(err);
    cudaSetDevice(0);
    core::ModelFile pack;   // (opening it makes its metadata known to the adapter)
    if (!pack.open(argv[1], err)) return fail(err);
    const auto adapter = models::qwen35::make_moe_adapter();
    model::LoadRequest req;
    req.paths = {argv[1]};
    req.gpus = core_cards(num("helper"), ask.device);
    req.max_context = (int64_t) num("context");
    req.kv = opt["kv"];
    req.kv_resident = opt["resident"].empty() ? req.max_context : (int64_t) num("resident");
    req.keep_hidden = true;
    req.ablate_file = opt["ablate"];
    model::Started core;
    if (const model::Result r = adapter->start(req, core); !r.ok() || core.sessions.empty()) return fail(r.message);

    std::ofstream mic, reply;
    if (!opt["record"].empty()) mic.open(opt["record"] + ".mic.f32", std::ios::binary), reply.open(opt["record"] + ".reply.f32", std::ios::binary);
    const auto send = [&](char kind, const void* p, size_t n) {
        uint8_t head[5] = {(uint8_t) kind};
        const uint32_t size = (uint32_t) n;
        std::memcpy(head + 1, &size, 4);
        if ((frames && !platform::pipe_write_all(out_fd, head, 5)) || !platform::pipe_write_all(out_fd, p, n)) g_stop = 1;
    };
    bool line = false;
    const auto say = [&](char kind, const void* p, size_t n) {
        if (kind == 's' && reply) reply.write((const char*) p, (std::streamsize) n);
        if (frames || kind == 's') return send(kind, p, n);
        const std::string json((const char*) p, n), text = text_of(json);
        if (json.find("\"event\":\"error\"") != std::string::npos) std::fprintf(stderr, "\nomni: %s\n", text.c_str()), g_stop = 1;
        if (json.find("\"event\":\"second\"") == std::string::npos) return;
        if (!text.empty()) std::fprintf(stderr, "%s%s", line ? "" : "  ", text.c_str()), line = true;
        if (line && (json.find("\"ends\":true") != std::string::npos || json.find("\"speaks\":false") != std::string::npos)) std::fprintf(stderr, "\n"), line = false;
        std::fflush(stderr);
    };
    if (const model::Result r = live->attach(*core.sessions[0], core.model->desc(), 0, req.max_context, argv[1], say); !r.ok()) return fail(r.message);
    if (frames) {
        const std::string ready = "{\"event\":\"ready\",\"context\":" + std::to_string(req.max_context) + ",\"see\":" + (ask.see ? "true" : "false") + "}";
        send('j', ready.data(), ready.size());
    } else {
        std::fprintf(stderr, "\n  Talk to it. Ctrl+C ends the conversation.\n\n");
        live->put('o', {talk.begin(), talk.end()});
    }

    std::atomic<bool> over{false};
    std::thread([&] {
        constexpr uint32_t kMost = 64u << 20;
        for (;;) {
            uint8_t head[5] = {'a'};
            uint32_t n = 1600 * 4;
            if (frames) {
                if (!read_all(head, 5)) break;
                std::memcpy(&n, head + 1, 4);
                if (n > kMost) break;
            }
            std::vector<uint8_t> bytes(n);
            if (n > 0 && !read_all(bytes.data(), n)) break;
            if (mic && head[0] == 'a') mic.write((const char*) bytes.data(), (std::streamsize) n);
            live->put((char) head[0], std::move(bytes));
        }
        over = true;
    }).detach();
    while (!g_stop) {
        if (live->due()) live->step();
        else if (over) break;
        else std::this_thread::sleep_for(std::chrono::milliseconds(3));
    }
    std::fflush(nullptr);
    std::_Exit(0);   // (the reading thread may still wait on stdin)
} catch (const std::exception& e) {
    return fail(e.what());
}
