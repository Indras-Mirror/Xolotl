// src/program/tokenizer/unicode_flags.hpp - Unicode category flags and UTF-8 scanning for pre-tokenizers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::program::tokenizer {

enum CptFlag : uint16_t {
    kNumber = 0x0002,       // \p{N}
    kLetter = 0x0004,       // \p{L}
    kMark = 0x0010,         // \p{M}
    kPunctuation = 0x0020,  // \p{P}
    kSymbol = 0x0040,       // \p{S}
    kWhitespace = 0x0100,   // \s
};

inline constexpr uint32_t kOutOfRange = 0xFFFFFFFFu;

// ASCII (0x00..0x7F) subset of cpt_flag_table().
inline constexpr uint16_t kAsciiFlags[128] = {
    0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080,   // 0x00..0x07
    0x0080, 0x0180, 0x0180, 0x0180, 0x0180, 0x0180, 0x0080, 0x0080,   // 0x08..0x0F (\t..\r)
    0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080,   // 0x10..0x17
    0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080,   // 0x18..0x1F
    0x0108, 0x0020, 0x0020, 0x0020, 0x0040, 0x0020, 0x0020, 0x0020,   // 0x20..0x27 (' ', !, ", #, $, %, &, ')
    0x0020, 0x0020, 0x0020, 0x0040, 0x0020, 0x0020, 0x0020, 0x0020,   // 0x28..0x2F ((, ), *, +, ,, -, ., /)
    0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002,   // 0x30..0x37 (0..7)
    0x0002, 0x0002, 0x0020, 0x0020, 0x0040, 0x0040, 0x0040, 0x0020,   // 0x38..0x3F (8, 9, :, ;, <, =, >, ?)
    0x0020, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,   // 0x40..0x47 (@, A..G)
    0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,   // 0x48..0x4F (H..O)
    0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,   // 0x50..0x57 (P..W)
    0x0004, 0x0004, 0x0004, 0x0020, 0x0020, 0x0020, 0x0040, 0x0020,   // 0x58..0x5F (X..Z, [, \, ], ^, _)
    0x0040, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,   // 0x60..0x67 (`, a..g)
    0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,   // 0x68..0x6F (h..o)
    0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,   // 0x70..0x77 (p..w)
    0x0004, 0x0004, 0x0004, 0x0020, 0x0040, 0x0020, 0x0040, 0x0080,   // 0x78..0x7F (x..z, {, |, }, ~, DEL)
};

// ASCII punctuation and symbol mask (0x21..0x2F, 0x3A..0x40, 0x5B..0x60, 0x7B..0x7E).
inline constexpr bool is_ascii_punct(uint32_t c) {
    return c < 0x80u && (kAsciiFlags[c] & (kPunctuation | kSymbol)) != 0;
}

inline constexpr bool is_ascii_letter(uint32_t c) { return ((c | 0x20u) - 'a') <= 25u; }
inline constexpr bool is_ascii_digit(uint32_t c) { return (c - '0') <= 9u; }
inline constexpr bool is_cjk_kana(uint32_t c) {
    return (c - 0x4E00u) <= (0x9FA5u - 0x4E00u) || (c - 0x3040u) <= (0x30FFu - 0x3040u);
}

// A stray or truncated byte stands for U+FFFD and consumes one byte.
inline uint32_t decode_cp(const uint8_t* s, size_t n, size_t i, size_t& len) {
    const uint8_t c = s[i];
    len = 1;
    if (c < 0x80) return c;
    if ((c & 0xE0) == 0xC0) {
        if (i + 1 < n && (s[i + 1] & 0xC0) == 0x80) {
            const uint32_t v = ((uint32_t) (c & 0x1F) << 6) | (uint32_t) (s[i + 1] & 0x3F);
            if (v >= 0x80u) {
                len = 2;
                return v;
            }
        }
        return 0xFFFDu;
    }
    if ((c & 0xF0) == 0xE0) {
        if (i + 2 < n && (((uint32_t) (s[i + 1] ^ 0x80) | (uint32_t) (s[i + 2] ^ 0x80)) < 0x40u)) {
            const uint32_t v = ((uint32_t) (c & 0x0F) << 12) | ((uint32_t) (s[i + 1] & 0x3F) << 6) |
                               (uint32_t) (s[i + 2] & 0x3F);
            if (v >= 0x800u) {
                len = 3;
                return v;
            }
        }
        return 0xFFFDu;
    }
    if ((c & 0xF8) == 0xF0) {
        if (i + 3 < n &&
            (((uint32_t) (s[i + 1] ^ 0x80) | (uint32_t) (s[i + 2] ^ 0x80) | (uint32_t) (s[i + 3] ^ 0x80)) < 0x40u)) {
            const uint32_t v = ((uint32_t) (c & 0x07) << 18) | ((uint32_t) (s[i + 1] & 0x3F) << 12) |
                               ((uint32_t) (s[i + 2] & 0x3F) << 6) | (uint32_t) (s[i + 3] & 0x3F);
            if (v >= 0x10000u && v <= 0x10FFFFu) {
                len = 4;
                return v;
            }
        }
        return 0xFFFDu;
    }
    return 0xFFFDu;
}

struct DecodedCp {
    uint32_t cp;
    uint16_t fl;
    size_t next;
};

inline DecodedCp peek_cp(const uint8_t* s, size_t size, const uint16_t* table, size_t i) {
    if (i >= size) return {kOutOfRange, 0, size};
    const uint8_t b = s[i];
    if (b < 0x80) return {b, kAsciiFlags[b], i + 1};
    size_t len = 0;
    const uint32_t c = decode_cp(s, size, i, len);
    return {c, table[c], i + len};
}

inline uint16_t peek_flags(const uint8_t* s, size_t size, const uint16_t* table, size_t i, size_t& next) {
    if (i >= size) {
        next = size;
        return 0;
    }
    const uint8_t b = s[i];
    if (b < 0x80) {
        next = i + 1;
        return kAsciiFlags[b];
    }
    size_t len = 0;
    const uint32_t c = decode_cp(s, size, i, len);
    next = i + len;
    return table[c];
}

inline uint32_t ascii_lower(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

/// The flags of every code point, 0x110000 entries; a code point that belongs to no category has a non-zero entry too
/// (undefined = 1), so "flags == 0" means out of range.
const uint16_t* cpt_flag_table();

/// Single-pass UTF-8 pre-tokenizer modes for the three-stage number / CJK-kana / word-punct-space rule family:
/// - `Left3Resplit`: left-aligned \p{N}{1,3}, re-split CJK/kana runs containing non-word kana, coalesce unmatched runs.
/// - `Right3Direct`: right-aligned \p{N} in groups of 3, emit CJK/kana runs whole, emit unmatched code points singly.
enum class CjkWordMode {
    Left3Resplit,
    Right3Direct,
};

void pretok_cjk_words(const char* text, size_t size, std::vector<size_t>& ends, CjkWordMode mode);

}  // namespace basalt::program::tokenizer
