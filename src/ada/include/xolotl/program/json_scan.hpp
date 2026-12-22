// include/xolotl/program/json_scan.hpp - a small forward scanner over JSON text, and UTF-8 helpers.
// Reads the flat shapes the pack's tokenizer files use (an object of string -> integer, an array of integers).
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace xolotl::program::json {

inline void put_utf8(std::string& s, uint32_t c) {
    if (c < 0x80) s += (char) c;
    else if (c < 0x800) { s += (char) (0xC0 | (c >> 6)); s += (char) (0x80 | (c & 0x3F)); }
    else if (c < 0x10000) { s += (char) (0xE0 | (c >> 12)); s += (char) (0x80 | ((c >> 6) & 0x3F)); s += (char) (0x80 | (c & 0x3F)); }
    else { s += (char) (0xF0 | (c >> 18)); s += (char) (0x80 | ((c >> 12) & 0x3F)); s += (char) (0x80 | ((c >> 6) & 0x3F)); s += (char) (0x80 | (c & 0x3F)); }
}

// the next code point of valid UTF-8 at s[i] (a stray byte is its own value)
inline uint32_t next_cp(std::string_view s, size_t& i) {
    const uint8_t c = (uint8_t) s[i++];
    int extra = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
    uint32_t v = extra == 3 ? c & 0x07 : extra == 2 ? c & 0x0F : extra == 1 ? c & 0x1F : c;
    while (extra-- > 0 && i < s.size()) v = (v << 6) | ((uint8_t) s[i++] & 0x3F);
    return v;
}

struct Scan {
    std::string_view s;
    size_t i = 0;

    static size_t scan_str_run(const char* data, size_t pos, size_t n) {
        if constexpr (std::endian::native == std::endian::little) {
            while (n - pos >= 8) {
                uint64_t w = 0;
                std::memcpy(&w, data + pos, 8);
                const uint64_t q = w ^ 0x2222222222222222ull;
                const uint64_t b = w ^ 0x5C5C5C5C5C5C5C5Cull;
                const uint64_t m =
                    (((q - 0x0101010101010101ull) & ~q) | ((b - 0x0101010101010101ull) & ~b)) & 0x8080808080808080ull;
                if (m != 0) return pos + (size_t) (std::countr_zero(m) >> 3);
                pos += 8;
            }
        }
        while (pos < n && data[pos] != '"' && data[pos] != '\\') ++pos;
        return pos;
    }

    bool finish_escaped_str(std::string& out) {
        const char* const data = s.data();
        const size_t n = s.size();
        for (;;) {
            if (++i >= n) return false;
            const char e = data[i++];
            switch (e) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'u': {
                    auto hex4 = [&](uint32_t& hex_val) {
                        if (n - i < 4) return false;
                        hex_val = 0;
                        for (int k = 0; k < 4; ++k) {
                            const char h = data[i + (size_t) k];
                            const int d = h >= '0' && h <= '9' ? h - '0' : h >= 'a' && h <= 'f' ? h - 'a' + 10 : h >= 'A' && h <= 'F' ? h - 'A' + 10 : -1;
                            if (d < 0) return false;
                            hex_val = hex_val * 16 + (uint32_t) d;
                        }
                        i += 4;
                        return true;
                    };
                    uint32_t v = 0;
                    if (!hex4(v)) return false;
                    if (v >= 0xD800 && v < 0xDC00 && n - i >= 2 && data[i] == '\\' && data[i + 1] == 'u') {
                        i += 2;
                        uint32_t lo = 0;
                        if (!hex4(lo)) return false;
                        v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    put_utf8(out, v);
                    break;
                }
                default: out += e; break;   // " \ /
            }
            const size_t run_start = i;
            i = scan_str_run(data, i, n);
            if (i >= n) return false;
            if (i > run_start) out.append(data + run_start, i - run_start);
            if (data[i] == '"') {
                ++i;
                return true;
            }
        }
    }

    void ws() {
        const char* const data = s.data();
        const size_t n = s.size();
        while (i < n) {
            const unsigned char c = (unsigned char) data[i];
            if (c > ' ' || (c != ' ' && c != '\n' && c != '\t' && c != '\r')) break;
            ++i;
        }
    }
    bool eat(char c) {
        if (i < s.size() && s[i] == c) { ++i; return true; }
        ws();
        if (i < s.size() && s[i] == c) { ++i; return true; }
        return false;
    }
    bool str(std::string& out) {
        const char* const data = s.data();
        const size_t n = s.size();
        if (i < n && data[i] != '"') ws();
        if (i >= n || data[i] != '"') return false;
        ++i;
        const size_t start = i;
        i = scan_str_run(data, i, n);
        if (i >= n) { out.clear(); return false; }
        out.assign(data + start, i - start);
        if (data[i] == '"') { ++i; return true; }
        return finish_escaped_str(out);
    }
    bool str_view(std::string_view& out, std::string& scratch) {
        const char* const data = s.data();
        const size_t n = s.size();
        if (i < n && data[i] != '"') ws();
        if (i >= n || data[i] != '"') return false;
        ++i;
        const size_t start = i;
        i = scan_str_run(data, i, n);
        if (i >= n) return false;
        if (data[i] == '"') {
            out = std::string_view(data + start, i - start);
            ++i;
            return true;
        }
        scratch.assign(data + start, i - start);
        if (!finish_escaped_str(scratch)) return false;
        out = scratch;
        return true;
    }
    bool integer(int64_t& v) {
        const char* const data = s.data();
        const size_t n = s.size();
        if (i < n && (unsigned) (unsigned char) data[i] - (unsigned) '0' > 9u) ws();
        const size_t b = i;
        uint64_t acc = 0;
        while (i < n) {
            const unsigned d = (unsigned) (unsigned char) data[i] - (unsigned) '0';
            if (d > 9u) break;
            acc = acc * 10u + d;
            ++i;
        }
        v = (int64_t) acc;
        return i > b;
    }
};

}  // namespace xolotl::program::json
