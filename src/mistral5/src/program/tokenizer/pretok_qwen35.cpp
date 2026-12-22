// src/program/tokenizer/pretok_qwen35.cpp - the qwen35 pre-tokenizer: the text split into the pieces BPE merges.
//
// The splitting rules are those of llama.cpp's unicode_regex_split_custom_qwen35 (src/unicode.cpp at commit f5027fb21,
// MIT licence, written by Kabir Potdar for llama.cpp pull request 22110; see THIRD_PARTY_LICENSES). They implement
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// by hand, without backtracking. Here the code points are decoded once, with their flags, and the pieces come back as
// byte offsets into the UTF-8 text.
#include "basalt/program/qwen_forms.hpp"
#include "unicode_flags.hpp"

namespace basalt::program::tokenizer {

void pretok_qwen35(const char* text, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    if (size == 0) return;
    if (ends.capacity() < size / 4 + 16) ends.reserve(size / 4 + 16);
    const uint8_t* s = (const uint8_t*) text;
    const uint16_t* table = cpt_flag_table();
    constexpr uint16_t kLetterOrMark = kLetter | kMark;
    constexpr uint16_t kNotPunct = kWhitespace | kLetter | kMark | kNumber;

    size_t prev_end = 0;
    auto add = [&](size_t end) {
        if (end > prev_end) ends.push_back(end);
        prev_end = end;
    };

    for (size_t pos = 0; pos < size;) {
        const DecodedCp cur = peek_cp(s, size, table, pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (cur.cp == '\'' && cur.next < size) {
            const uint32_t c1 = ascii_lower(s[cur.next]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pos = cur.next + 1;
                add(pos);
                continue;
            }
            if (cur.next + 1 < size) {
                const uint32_t c2 = ascii_lower(s[cur.next + 1]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    pos = cur.next + 2;
                    add(pos);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!(cur.cp == '\r' || cur.cp == '\n' || (cur.fl & kNumber))) {
            size_t run = 0;
            if (cur.fl & kLetterOrMark) {
                run = cur.next;
            } else {
                size_t nxt_end = 0;
                if (peek_flags(s, size, table, cur.next, nxt_end) & kLetterOrMark) run = nxt_end;
            }
            if (run != 0) {
                pos = run;
                while (pos < size) {
                    size_t next = 0;
                    if (!(peek_flags(s, size, table, pos, next) & kLetterOrMark)) break;
                    pos = next;
                }
                add(pos);
                continue;
            }
        }

        // \p{N}
        if (cur.fl & kNumber) {
            pos = cur.next;
            add(pos);
            continue;
        }

        // ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        size_t probe_next = cur.next;
        const uint16_t probe_fl = (cur.cp == ' ') ? peek_flags(s, size, table, cur.next, probe_next) : cur.fl;
        if (!(probe_fl & kNotPunct)) {
            pos = probe_next;
            if (probe_fl) {
                while (pos < size) {
                    size_t next = 0;
                    if (peek_flags(s, size, table, pos, next) & kNotPunct) break;
                    pos = next;
                }
                while (pos < size && (s[pos] == '\r' || s[pos] == '\n')) ++pos;
            }
            add(pos);
            continue;
        }

        size_t ws_pos = pos;
        size_t prev_ws_pos = pos;
        size_t last_end_rn = 0;
        size_t num_ws = 0;
        while (ws_pos < size) {
            const DecodedCp w = (ws_pos == pos) ? cur : peek_cp(s, size, table, ws_pos);
            if (!(w.fl & kWhitespace)) break;
            prev_ws_pos = ws_pos;
            ws_pos = w.next;
            if (w.cp == '\r' || w.cp == '\n') last_end_rn = ws_pos;
            ++num_ws;
        }

        // \s*[\r\n]+
        if (last_end_rn > 0) {
            pos = last_end_rn;
            add(pos);
            continue;
        }

        // \s+(?!\S)
        if (num_ws > 1 && ws_pos < size) {
            pos = prev_ws_pos;
            add(pos);
            continue;
        }

        // \s+
        if (num_ws > 0) {
            pos = ws_pos;
            add(pos);
            continue;
        }

        pos = cur.next;
        add(pos);
    }
}

}  // namespace basalt::program::tokenizer
