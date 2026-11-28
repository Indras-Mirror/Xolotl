// nomic_tok.hpp - BERT uncased WordPiece tokenizer, bit-exact with HF tokenizers' BertNormalizer(clean_text,
// handle_chinese_chars, strip_accents=lowercase, lowercase) + BertPreTokenizer + WordPiece(##, 100) + [CLS] x [SEP].
// Tables: nomic_unicode.inc (gen_unicode.py probes HF tokenizers per codepoint). Header-only, no dependencies.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <algorithm>

namespace nomic_tok {
#include "nomic_unicode.inc"

template <size_t N>
inline int range_class(const NomicURange (&t)[N], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < t[mid].lo) hi = mid;
        else if (cp > t[mid].hi) lo = mid + 1;
        else return t[mid].cls;
    }
    return 0;
}
// BertNormalizer class of an original codepoint: 1 removed, 2 -> space, 4 CJK (padded); BertPreTokenizer class
// of a normalised codepoint: 2 whitespace, 3 punctuation.
inline int norm_class(uint32_t cp) { return range_class(kNorm, cp); }
inline int pre_class(uint32_t cp) { return range_class(kPre, cp); }

inline void emit_utf8(std::string& s, uint32_t cp) {
    if (cp < 0x80) s += char(cp);
    else if (cp < 0x800) { s += char(0xC0 | (cp >> 6)); s += char(0x80 | (cp & 63)); }
    else if (cp < 0x10000) { s += char(0xE0 | (cp >> 12)); s += char(0x80 | ((cp >> 6) & 63)); s += char(0x80 | (cp & 63)); }
    else { s += char(0xF0 | (cp >> 18)); s += char(0x80 | ((cp >> 12) & 63)); s += char(0x80 | ((cp >> 6) & 63)); s += char(0x80 | (cp & 63)); }
}

// Decode UTF-8; malformed bytes become U+FFFD (which clean_text then drops).
inline std::vector<uint32_t> decode_utf8(std::string_view s) {
    std::vector<uint32_t> out; out.reserve(s.size());
    size_t i = 0, n = s.size();
    while (i < n) {
        uint8_t c = uint8_t(s[i]);
        uint32_t cp; int len;
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c >> 5) == 6) { cp = c & 31; len = 2; }
        else if ((c >> 4) == 14) { cp = c & 15; len = 3; }
        else if ((c >> 3) == 30) { cp = c & 7; len = 4; }
        else { out.push_back(0xFFFD); i++; continue; }
        if (i + len > n) { out.push_back(0xFFFD); i++; continue; }
        bool ok = true;
        for (int k = 1; k < len; k++) {
            uint8_t cc = uint8_t(s[i + k]);
            if ((cc >> 6) != 2) { ok = false; break; }
            cp = (cp << 6) | (cc & 63);
        }
        if (!ok) { out.push_back(0xFFFD); i++; continue; }
        out.push_back(cp); i += len;
    }
    return out;
}

class Tokenizer {
public:
    int cls_id = 101, sep_id = 102, unk_id = 100, pad_id = 0;
    size_t max_word_chars = 100;

    void set_vocab(const std::vector<std::string>& toks) {
        vocab_.clear(); vocab_.reserve(toks.size() * 2);
        max_tok_bytes_ = 0;
        for (size_t i = 0; i < toks.size(); i++) {
            vocab_.emplace(toks[i], int(i));
            max_tok_bytes_ = std::max(max_tok_bytes_, toks[i].size());
        }
        auto f = [&](const char* t, int& id) { auto it = vocab_.find(t); if (it != vocab_.end()) id = it->second; };
        f("[CLS]", cls_id); f("[SEP]", sep_id); f("[UNK]", unk_id); f("[PAD]", pad_id);
    }
    size_t vocab_size() const { return vocab_.size(); }

    // Normalise + pre-tokenise into words (each a UTF-8 string, codepoint count in .second).
    std::vector<std::pair<std::string, size_t>> words(std::string_view text) const {
        std::vector<uint32_t> norm; norm.reserve(text.size() + 8);
        for (uint32_t cp : decode_utf8(text)) {
            int k = norm_class(cp);
            if (k == 1) continue;                       // control / NUL / U+FFFD removed
            if (k == 2) { norm.push_back(' '); continue; }
            if (k == 4) { norm.push_back(' '); push_mapped(norm, cp); norm.push_back(' '); continue; }
            push_mapped(norm, cp);
        }
        std::vector<std::pair<std::string, size_t>> out;
        std::string cur; size_t cur_n = 0;
        auto flush = [&] { if (cur_n) { out.emplace_back(std::move(cur), cur_n); cur.clear(); cur_n = 0; } };
        for (uint32_t cp : norm) {
            int k = pre_class(cp);
            if (k == 2) { flush(); continue; }
            if (k == 3) { flush(); std::string p; emit_utf8(p, cp); out.emplace_back(std::move(p), 1); continue; }
            emit_utf8(cur, cp); cur_n++;
        }
        flush();
        return out;
    }

    void wordpiece(const std::string& w, size_t nchars, std::vector<int>& ids) const {
        if (nchars > max_word_chars) { ids.push_back(unk_id); return; }
        // codepoint start offsets
        std::vector<size_t> bnd; bnd.reserve(nchars + 1);
        for (size_t i = 0; i < w.size(); i++) if ((uint8_t(w[i]) >> 6) != 2) bnd.push_back(i);
        bnd.push_back(w.size());
        size_t start = 0, before = ids.size();
        std::string key;
        while (start < nchars) {
            size_t end = nchars; int found = -1;
            while (end > start) {
                size_t nb = bnd[end] - bnd[start];
                if (nb + (start ? 2 : 0) <= max_tok_bytes_) {
                    key.assign(start ? "##" : "");
                    key.append(w, bnd[start], nb);
                    auto it = vocab_.find(key);
                    if (it != vocab_.end()) { found = it->second; break; }
                }
                end--;
            }
            if (found < 0) { ids.resize(before); ids.push_back(unk_id); return; }
            ids.push_back(found);
            start = end;
        }
    }

    // [CLS] tokens [SEP], truncated to max_len total (HF truncation keeps the special tokens).
    std::vector<int> encode(std::string_view text, size_t max_len = 2048) const {
        std::vector<int> ids; ids.push_back(cls_id);
        for (auto& [w, n] : words(text)) {
            wordpiece(w, n, ids);
            if (ids.size() >= max_len - 1) break;
        }
        if (ids.size() > max_len - 1) ids.resize(max_len - 1);
        ids.push_back(sep_id);
        return ids;
    }

private:
    std::unordered_map<std::string, int> vocab_;
    size_t max_tok_bytes_ = 0;

    static void push_mapped(std::vector<uint32_t>& out, uint32_t cp) {
        if (cp >= 0xAC00 && cp <= 0xD7A3) {             // Hangul syllable -> L V (T) jamo (NFD; none are Mn)
            uint32_t s = cp - 0xAC00;
            out.push_back(0x1100 + s / 588);
            out.push_back(0x1161 + (s % 588) / 28);
            if (s % 28) out.push_back(0x11A7 + s % 28);
            return;
        }
        size_t lo = 0, hi = sizeof(kMap) / sizeof(kMap[0]);
        while (lo < hi) {
            size_t mid = (lo + hi) / 2;
            if (kMap[mid].cp < cp) lo = mid + 1; else hi = mid;
        }
        if (lo < sizeof(kMap) / sizeof(kMap[0]) && kMap[lo].cp == cp) {
            for (uint8_t i = 0; i < kMap[lo].n; i++) out.push_back(kPool[kMap[lo].off + i]);
            return;
        }
        out.push_back(cp);
    }
};
}  // namespace nomic_tok
