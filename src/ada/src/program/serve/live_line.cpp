// src/program/serve/live_line.cpp - a live conversation beside the requests: its messages on the serve protocol (state.hpp, model/live.hpp).
#include "state.hpp"
#include "xolotl/protocol.hpp"

namespace xolotl::program::serve {
namespace {

constexpr char kDigits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string base64(const uint8_t* p, size_t n) {
    std::string out;
    out.reserve((n + 2) / 3 * 4);
    for (size_t i = 0; i < n; i += 3) {
        const uint32_t v = (uint32_t) p[i] << 16 | (uint32_t) (i + 1 < n ? p[i + 1] : 0) << 8 | (i + 2 < n ? p[i + 2] : 0);
        out += kDigits[v >> 18];
        out += kDigits[v >> 12 & 63];
        out += i + 1 < n ? kDigits[v >> 6 & 63] : '=';
        out += i + 2 < n ? kDigits[v & 63] : '=';
    }
    return out;
}

bool from_base64(std::string_view s, std::vector<uint8_t>& out) {
    static const std::vector<int8_t> value = [] {
        std::vector<int8_t> v(256, -1);
        for (int i = 0; i < 64; ++i) v[(uint8_t) kDigits[i]] = (int8_t) i;
        return v;
    }();
    while (!s.empty() && s.back() == '=') s.remove_suffix(1);
    out.clear();
    out.reserve(s.size() * 3 / 4);
    uint32_t bits = 0;
    int have = 0;
    for (const char c : s) {
        const int v = value[(uint8_t) c];
        if (v < 0) return false;
        bits = bits << 6 | (uint32_t) v;
        if ((have += 6) >= 8) out.push_back((uint8_t) (bits >> (have -= 8)));
    }
    return true;
}

}  // namespace

void Runtime::live_take(const std::string& l) {
    std::vector<uint8_t> bytes;
    if (live_ == nullptr || l.size() < 6 || (l.size() > 6 && (l[6] != ' ' || !from_base64(std::string_view(l).substr(7), bytes)))) {
        xolotl::log::warn("xolotl serve", "a LIVE line that is none, or no --live: left out");
        return;
    }
    live_->put(l[5], std::move(bytes));
    live_ask();
}

void Runtime::live_ask() {
    if (!live_->due() || live_asked_.exchange(true)) return;
    const std::lock_guard<std::mutex> lk(in_mu);
    in_lines.push_back("LIVE");
    in_cv.notify_one();
}

void Runtime::live_step() {
    live_asked_.store(false);
    if (live_ == nullptr || asleep) return;
    if (live_->due()) live_->step();
    live_ask();
}

void Runtime::live_between() {
    // (the LIVE line that waits in the input stays there and finds nothing to do)
    for (int i = 0; i < 8 && live_->due() && !halted(); ++i) live_->step();
}

void Runtime::live_line(char kind, const void* data, size_t bytes) {
    std::string line = std::string("LIVE ") + kind + " ";
    line += kind == 'j' ? std::string((const char*) data, bytes) : base64((const uint8_t*) data, bytes);
    xolotl::protocol::emit_text(line + "\n");
}

}  // namespace xolotl::program::serve
