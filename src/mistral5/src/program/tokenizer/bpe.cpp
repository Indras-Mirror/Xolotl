// src/program/tokenizer/bpe.cpp - the byte-level BPE: table load, special-token split, piece memo, merge loop.
//
// A token is known by its raw bytes (the GPT-2 byte alphabet undone at load). A merge is an id pair with a rank and the
// id of the token it makes; a piece is merged by lowest rank first, the leftmost pair on a tie.
#include "basalt/program/tokenizer.hpp"

#include <algorithm>
#include <cstring>

#include "basalt/program/json_scan.hpp"
#include "unicode_flags.hpp"

namespace basalt::program {

namespace {

constexpr size_t kMemoMaxEntries = 200000;   // pieces remembered
constexpr size_t kMemoMaxPiece = 64;         // longer pieces are merged each time
constexpr size_t kScanMaxSymbols = 48;       // up to here the merge loop rescans; beyond, a heap picks the pair
static_assert(kMemoMaxPiece <= 255);

// the byte-level spelling: a printable byte stands for itself, the others for U+0100 upward in byte order
struct ByteAlphabet {
    int16_t from_cp[324];
    ByteAlphabet() {
        for (auto& v : from_cp) v = -1;
        uint32_t next = 256;
        for (int b = 0; b < 256; ++b) {
            const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            from_cp[plain ? (uint32_t) b : next++] = (int16_t) b;
        }
    }
};

const ByteAlphabet& byte_alphabet() {
    static const ByteAlphabet alpha;
    return alpha;
}

bool is_pure_byte_alphabet(std::string_view key, const ByteAlphabet& alpha) {
    for (size_t i = 0; i < key.size();) {
        const uint32_t cp = json::next_cp(key, i);
        if (cp >= 324 || alpha.from_cp[cp] < 0) return false;
    }
    return true;
}

// Decodes the pure byte-alphabet prefix of `s[0..n)` into `dst`, advancing `out_n` and returning the input index stopped at.
inline size_t unspell_pure_prefix(const char* s, size_t n, char* dst, size_t& out_n, const ByteAlphabet& alpha) {
    size_t i = 0;
    while (i < n) {
        const uint8_t b = (uint8_t) s[i];
        if ((unsigned) (b - 33u) <= 93u) {
            dst[out_n++] = (char) b;
            ++i;
        } else if ((unsigned) (b - 0xC2u) <= 3u && i + 1 < n) {
            const uint32_t cp = ((uint32_t) (b & 0x1F) << 6) | ((uint8_t) s[i + 1] & 0x3F);
            if (cp < 324 && alpha.from_cp[cp] >= 0) {
                dst[out_n++] = (char) alpha.from_cp[cp];
                i += 2;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    return i;
}

// `key` spelled in the byte alphabet back to bytes; false if a character is outside the alphabet (the key then stands
// for its own UTF-8 bytes)
bool unspell(std::string_view key, std::string& out, const ByteAlphabet& alpha) {
    const size_t n = key.size();
    size_t i = 0;
    if (n <= 32) {
        char buf[32] = {};
        size_t out_n = 0;
        i = unspell_pure_prefix(key.data(), n, buf, out_n, alpha);
        out.assign(buf, out_n);
        if (i == n) return true;
    } else if (n <= 256) {
        char buf[256] = {};
        size_t out_n = 0;
        i = unspell_pure_prefix(key.data(), n, buf, out_n, alpha);
        out.assign(buf, out_n);
        if (i == n) return true;
    } else {
        out.clear();
        out.reserve(n);
    }
    bool pure = true;
    while (i < n) {
        const uint32_t cp = json::next_cp(key, i);
        if (cp < 324 && alpha.from_cp[cp] >= 0) out += (char) alpha.from_cp[cp];
        else { pure = false; json::put_utf8(out, cp); }
    }
    return pure;
}

// Unspells `key` directly into `dst` (caller guarantees at least `2 * key.size()` bytes). Returns bytes written.
size_t unspell_raw(std::string_view key, char* dst, const ByteAlphabet& alpha) {
    const size_t n = key.size();
    size_t out_n = 0;
    size_t i = unspell_pure_prefix(key.data(), n, dst, out_n, alpha);
    while (i < n) {
        const uint32_t cp = json::next_cp(key, i);
        if (cp < 324 && alpha.from_cp[cp] >= 0) {
            dst[out_n++] = (char) alpha.from_cp[cp];
        } else if (cp < 0x80) {
            dst[out_n++] = (char) cp;
        } else if (cp < 0x800) {
            dst[out_n++] = (char) (0xC0 | (cp >> 6));
            dst[out_n++] = (char) (0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            dst[out_n++] = (char) (0xE0 | (cp >> 12));
            dst[out_n++] = (char) (0x80 | ((cp >> 6) & 0x3F));
            dst[out_n++] = (char) (0x80 | (cp & 0x3F));
        } else {
            dst[out_n++] = (char) (0xF0 | (cp >> 18));
            dst[out_n++] = (char) (0x80 | ((cp >> 12) & 0x3F));
            dst[out_n++] = (char) (0x80 | ((cp >> 6) & 0x3F));
            dst[out_n++] = (char) (0x80 | (cp & 0x3F));
        }
    }
    return out_n;
}

inline uint64_t hash_mix(uint64_t h) {
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDull;
    return h ^ (h >> 33);
}

// Lossless bijection packing 1..8 bytes into one word for inline hashing and equality.
inline uint64_t pack_key8(const char* p, size_t n) {
    if (n == 8) {
        uint64_t w = 0;
        std::memcpy(&w, p, 8);
        return w;
    }
    if (n >= 4) {
        uint32_t lo = 0, hi = 0;
        std::memcpy(&lo, p, 4);
        std::memcpy(&hi, p + n - 4, 4);
        return (uint64_t) lo | ((uint64_t) hi << 32);
    }
    return (uint64_t) (uint8_t) p[0]
         | ((uint64_t) (uint8_t) p[n >> 1] << 8)
         | ((uint64_t) (uint8_t) p[n - 1] << 16);
}

inline uint64_t hash_inline(uint64_t key_word, size_t n) {
    const uint64_t h = (0x9E3779B97F4A7C15ull ^ (n * 0xFF51AFD7ED558CCDull) ^ key_word) * 0xC4CEB9FE1A85EC53ull;
    return hash_mix(h);
}

inline uint64_t hash_bytes(const char* p, size_t n) {
    if (n == 0) return hash_mix(0x9E3779B97F4A7C15ull);
    if (n <= 8) return hash_inline(pack_key8(p, n), n);
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (n * 0xFF51AFD7ED558CCDull);
    while (n >= 8) {
        uint64_t w = 0;
        std::memcpy(&w, p, 8);
        h = (h ^ w) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 32;
        p += 8;
        n -= 8;
    }
    if (n > 0) h = (h ^ pack_key8(p, n)) * 0xC4CEB9FE1A85EC53ull;
    return hash_mix(h);
}

inline uint64_t pair_key(int32_t left, int32_t right) { return ((uint64_t) (uint32_t) left << 32) | (uint32_t) right; }

inline size_t pair_slot(uint64_t key, uint64_t mask) { return (size_t) (((key * 0x9E3779B97F4A7C15ull) >> 24) & mask); }

}  // namespace

void Tokenizer::StringIdMap::reserve(size_t count, const std::vector<std::string>& raw) {
    if (count == 0) return;
    size_t cap = 64;
    while (cap * 2 < count * 3) cap <<= 1;
    if (cap <= slots.size()) return;
    std::vector<Slot> next(cap);
    const size_t next_mask = cap - 1;
    for (const Slot& old : slots) {
        if (old.id < 0) continue;
        const std::string& val = raw[(size_t) old.id];
        const uint64_t h = hash_bytes(val.data(), val.size());
        size_t s = (size_t) h & next_mask;
        while (next[s].id >= 0) s = (s + 1) & next_mask;
        next[s] = {old.tag, old.id};
    }
    slots.swap(next);
    mask = next_mask;
}

int32_t Tokenizer::StringIdMap::find(std::string_view key, const std::vector<std::string>& raw) const {
    if (slots.empty()) return -1;
    const uint64_t h = hash_bytes(key.data(), key.size());
    const uint32_t tag = (uint32_t) (h >> 32);
    size_t s = (size_t) h & mask;
    for (;;) {
        const Slot& slot = slots[s];
        if (slot.id < 0) return -1;
        if (slot.tag == tag) {
            const std::string& val = raw[(size_t) slot.id];
            if (val.size() == key.size() && (key.empty() || std::memcmp(val.data(), key.data(), key.size()) == 0))
                return slot.id;
        }
        s = (s + 1) & mask;
    }
}

int32_t* Tokenizer::StringIdMap::try_emplace(int32_t id, const std::vector<std::string>& raw, bool& inserted) {
    if ((used + 1) * 3 > slots.size() * 2) reserve(std::max<size_t>(used + 1, 32), raw);
    const std::string& key = raw[(size_t) id];
    const uint64_t h = hash_bytes(key.data(), key.size());
    const uint32_t tag = (uint32_t) (h >> 32);
    size_t s = (size_t) h & mask;
    for (;;) {
        Slot& slot = slots[s];
        if (slot.id < 0) {
            slot = {tag, id};
            ++used;
            inserted = true;
            return &slot.id;
        }
        if (slot.tag == tag) {
            const std::string& val = raw[(size_t) slot.id];
            if (val.size() == key.size() && (key.empty() || std::memcmp(val.data(), key.data(), key.size()) == 0)) {
                inserted = false;
                return &slot.id;
            }
        }
        s = (s + 1) & mask;
    }
}

void Tokenizer::StringIdMap::emplace_unique(int32_t id, const std::vector<std::string>& raw) {
    if ((used + 1) * 3 > slots.size() * 2) reserve(std::max<size_t>(used + 1, 32), raw);
    const std::string& key = raw[(size_t) id];
    const uint64_t h = hash_bytes(key.data(), key.size());
    const uint32_t tag = (uint32_t) (h >> 32);
    size_t s = (size_t) h & mask;
    while (slots[s].id >= 0) s = (s + 1) & mask;
    slots[s] = {tag, id};
    ++used;
}

void Tokenizer::StringIdMap::erase_slot(size_t s, const std::vector<std::string>& raw) {
    size_t hole = s;
    size_t cur = (hole + 1) & mask;
    while (slots[cur].id >= 0) {
        const std::string& val = raw[(size_t) slots[cur].id];
        const size_t home = (size_t) hash_bytes(val.data(), val.size()) & mask;
        if (((cur - home) & mask) >= ((cur - hole) & mask)) {
            slots[hole] = slots[cur];
            hole = cur;
        }
        cur = (cur + 1) & mask;
    }
    slots[hole] = Slot{};
    --used;
}

bool Tokenizer::load(std::string_view vocab_json, std::string_view merges_txt, std::string_view types_json,
                     std::string& err) {
    raw_.clear();
    special_.clear();
    whole_.clear();
    chars_.clear();
    merges_.clear();
    memo_.clear();
    memo_used_ = 0;
    memo_keys_.clear();
    memo_ids_.clear();
    std::fill(byte_id_, byte_id_ + 256, -1);
    std::fill(spm_ascii_, spm_ascii_ + 128, -1);
    spm_space_id_ = -1;
    (void) tokenizer::cpt_flag_table();   // built here, not on the first request

    std::vector<int8_t> types;
    types.reserve(types_json.size() / 2);
    {
        json::Scan sc{types_json};
        if (!sc.eat('[')) { err = "token_type.json: not an array"; return false; }
        if (!sc.eat(']')) {
            do {
                int64_t t = 0;
                if (!sc.integer(t)) { err = "token_type.json: bad entry"; return false; }
                types.push_back((int8_t) t);
            } while (sc.eat(','));
        }
    }

    // vocab.json: key text -> id; unspell straight into raw_[id] in one pass
    const ByteAlphabet& alpha = byte_alphabet();
    std::vector<uint8_t> have;   // 1: an entry outside the byte alphabet, 2: a pure one
    if (!types.empty()) {
        raw_.resize(types.size());
        special_.assign(types.size(), 0);
        have.assign(types.size(), 0);
    }
    std::vector<Literal> literals_all;
    size_t have_count = 0;
    int64_t max_id = -1;
    {
        json::Scan sc{vocab_json};
        if (!sc.eat('{')) { raw_.clear(); special_.clear(); err = "vocab.json: not an object"; return false; }
        std::string key_scratch;
        std::string_view key_sv;
        if (!sc.eat('}')) {
            do {
                int64_t id = 0;
                if (!sc.str_view(key_sv, key_scratch) || !sc.eat(':') || !sc.integer(id)) {
                    raw_.clear();
                    special_.clear();
                    err = "vocab.json: bad entry";
                    return false;
                }
                max_id = std::max(max_id, id);
                const size_t uid = (size_t) id;
                if (uid >= raw_.size()) {
                    const size_t need = uid + 1;
                    if (need > raw_.capacity()) {
                        const size_t cap = std::max(need, raw_.capacity() * 2);
                        raw_.reserve(cap);
                        special_.reserve(cap);
                        have.reserve(cap);
                    }
                    raw_.resize(need);
                    special_.resize(need, 0);
                    have.resize(need, 0);
                }
                const int ty = uid < types.size() ? types[uid] : -1;
                bool pure = false;
                if (ty == 3 || ty == 4) {
                    pure = is_pure_byte_alphabet(key_sv, alpha);
                    raw_[uid].assign(key_sv.data(), key_sv.size());   // an added token keeps its literal text
                    literals_all.push_back({raw_[uid], (int32_t) id, ty == 3});
                    special_[uid] = 1;
                } else {
                    pure = unspell(key_sv, raw_[uid], alpha);
                }
                if (!have[uid]) ++have_count;
                have[uid] = pure ? 2 : 1;
            } while (sc.eat(','));
            if (!sc.eat('}')) {
                raw_.clear();
                special_.clear();
                err = "vocab.json: unterminated";
                return false;
            }
        }
    }
    if (max_id < 0) { raw_.clear(); special_.clear(); err = "vocab.json: empty"; return false; }
    if ((size_t) max_id + 1 < raw_.size()) {
        raw_.resize((size_t) max_id + 1);
        special_.resize((size_t) max_id + 1);
        have.resize((size_t) max_id + 1);
    }
    StringIdMap by_bytes;   // raw bytes -> id, load only
    by_bytes.reserve(have_count, raw_);
    // a pure token wins a bytes collision with an impure one; sentencepiece's byte-fallback tokens stand apart (a byte's
    // token in the tables is the character's)
    auto type_of = [&](size_t id) { return id < types.size() ? (int) types[id] : -1; };
    for (size_t id = 0; id < raw_.size(); ++id) {
        if (!have[id]) continue;
        if (spm_ && type_of(id) == 6) {   // <0xNN>: that byte
            const std::string& t = raw_[id];
            const auto hex = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; };
            if (t.size() != 6 || t.compare(0, 3, "<0x") != 0 || t[5] != '>' || hex(t[3]) < 0 || hex(t[4]) < 0) {
                err = "token_type.json: a byte-fallback token that is not <0xNN>";
                return false;
            }
            raw_[id] = std::string(1, (char) (hex(t[3]) * 16 + hex(t[4])));
            byte_id_[(uint8_t) raw_[id][0]] = (int32_t) id;
            continue;
        }
        bool fresh = false;
        int32_t* slot_id = by_bytes.try_emplace((int32_t) id, raw_, fresh);
        if (!fresh && have[id] == 2 && have[(size_t) *slot_id] != 2) *slot_id = (int32_t) id;
    }
    if (spm_) {
        for (int b = 0; b < 256; ++b)
            if (byte_id_[b] < 0) { err = "sentencepiece vocabulary without a byte-fallback token for every byte"; return false; }
        std::vector<int32_t> char_ids;
        for (const StringIdMap::Slot& slot : by_bytes.slots) {   // the one-character entries a piece starts from
            if (slot.id < 0) continue;
            const int32_t id = slot.id;
            const int ty = type_of((size_t) id);
            const std::string_view bytes_of(raw_[(size_t) id]);
            size_t i = 0;
            if (ty == 3 || ty == 4 || bytes_of.empty()) continue;
            (void) json::next_cp(bytes_of, i);
            if (i == bytes_of.size()) {
                char_ids.push_back(id);
                if (bytes_of.size() == 1 && (uint8_t) bytes_of[0] < 0x80) spm_ascii_[(uint8_t) bytes_of[0]] = id;
            }
        }
        chars_.reserve(char_ids.size(), raw_);
        for (int32_t id : char_ids) chars_.emplace_unique(id, raw_);
        spm_space_id_ = spm_ascii_[' '];
        for (int b = 0; b < 128; ++b)
            if (spm_ascii_[b] < 0) spm_ascii_[b] = byte_id_[b];
    } else {
        for (int b = 0; b < 256; ++b) {
            const char c = (char) b;
            const int32_t id = by_bytes.find(std::string_view(&c, 1), raw_);
            if (id >= 0) byte_id_[b] = id;
        }
    }

    // merges.txt -> open-addressed table; a repeated pair keeps its last rank
    size_t n_merges = 0;
    for (char c : merges_txt) n_merges += c == '\n';
    n_merges += merges_txt.empty() ? 0 : 1;
    size_t cap = 1024;
    while (cap < n_merges * 2) cap <<= 1;
    merges_.assign(cap, Merge());
    merge_mask_ = cap - 1;
    std::string l, r;
    uint32_t rank = 0;
    const char* mp = merges_txt.data();
    const char* const mend = mp + merges_txt.size();
    for (; mp < mend; ++rank) {
        const char* const line_start = mp;
        const char* sp_ptr = nullptr;
        bool bad_pair = false;
        while (mp < mend && *mp != '\n') {
            if (*mp == ' ') {
                if (sp_ptr == nullptr) sp_ptr = mp;
                else bad_pair = true;
            }
            ++mp;
        }
        const char* line_end = mp;
        if (mp < mend) ++mp;
        if (line_end > line_start && line_end[-1] == '\r') --line_end;   // a merges.txt saved with CRLF line ends
        if (sp_ptr == nullptr || sp_ptr >= line_end || bad_pair) {
            err = "merges.txt: line " + std::to_string(rank) + " is not a pair";
            return false;
        }
        const std::string_view lhs(line_start, (size_t) (sp_ptr - line_start));
        const std::string_view rhs(sp_ptr + 1, (size_t) (line_end - (sp_ptr + 1)));
        char buf[512];
        std::string_view lv, rv, mv;
        if ((size_t) (line_end - line_start) <= 256) {
            const size_t ln = unspell_raw(lhs, buf, alpha);
            const size_t rn = unspell_raw(rhs, buf + ln, alpha);
            lv = std::string_view(buf, ln);
            rv = std::string_view(buf + ln, rn);
            mv = std::string_view(buf, ln + rn);
        } else {
            unspell(lhs, l, alpha);
            unspell(rhs, r, alpha);
            const size_t ln = l.size();
            l += r;
            lv = std::string_view(l.data(), ln);
            rv = std::string_view(l.data() + ln, r.size());
            mv = l;
        }
        const int32_t li = by_bytes.find(lv, raw_);
        const int32_t ri = by_bytes.find(rv, raw_);
        if (li < 0 || ri < 0) {
            err = "merges.txt: merge " + std::to_string(rank) + " names a token outside the vocabulary";
            return false;
        }
        const int32_t mi = by_bytes.find(mv, raw_);
        if (mi < 0) {
            err = "merges.txt: merge " + std::to_string(rank) + " makes a token outside the vocabulary";
            return false;
        }
        const uint64_t key = pair_key(li, ri);
        size_t s = pair_slot(key, merge_mask_);
        while (merges_[s].key != ~0ull && merges_[s].key != key) s = (s + 1) & merge_mask_;
        merges_[s] = {key, rank, mi};
    }

    // ignore_merges: reuse by_bytes directly and drop non-plain / special entries
    if (ignore_merges_) {
        whole_ = std::move(by_bytes);
        for (size_t s = 0; s < whole_.slots.size();) {
            const int32_t id = whole_.slots[s].id;
            if (id >= 0) {
                const int ty = type_of((size_t) id);
                if (have[(size_t) id] != 2 || ty == 3 || ty == 4) {
                    whole_.erase_slot(s, raw_);
                    continue;
                }
            }
            ++s;
        }
        if (whole_.empty()) whole_.clear();
    }

    // special-token literals: type 4 always, type 3 with parse_special
    std::vector<Literal> four, three_four;
    for (auto& lit : literals_all) {
        three_four.push_back(lit);
        if (!lit.control) four.push_back(lit);
    }
    build_literals(always_, four);
    build_literals(all_, three_four);
    return true;
}

void Tokenizer::build_literals(LiteralSet& set, const std::vector<Literal>& all) {
    set = LiteralSet();
    set.lits = all;
    std::stable_sort(set.lits.begin(), set.lits.end(),
                     [](const Literal& a, const Literal& b) { return a.text.size() > b.text.size(); });
    for (uint32_t i = 0; i < set.lits.size(); ++i) {
        if (set.lits[i].text.empty()) continue;
        const uint8_t f = (uint8_t) set.lits[i].text[0];
        if (!set.first[f]) { set.first[f] = true; ++set.distinct_first; set.single_first = f; }
        set.by_first[f].push_back(i);
    }
    if (set.distinct_first != 1) set.single_first = -1;
}

int32_t Tokenizer::find_merge(int32_t left, int32_t right, uint32_t& rank) const {
    const uint64_t key = pair_key(left, right);
    size_t s = pair_slot(key, merge_mask_);
    for (;;) {
        const Merge& m = merges_[s];
        if (m.key == key) { rank = m.rank; return m.result; }
        if (m.key == ~0ull) return -1;
        s = (s + 1) & merge_mask_;
    }
}

void Tokenizer::merge_scan(int32_t* sym, size_t count, std::vector<int32_t>& out) const {
    uint32_t rank[kScanMaxSymbols];
    int32_t merged[kScanMaxSymbols];
    constexpr uint32_t kNone = 0xFFFFFFFFu;
    for (size_t i = 0; i + 1 < count; ++i) {
        uint32_t r;
        merged[i] = find_merge(sym[i], sym[i + 1], r);
        rank[i] = merged[i] >= 0 ? r : kNone;
    }
    for (;;) {
        size_t best = 0;
        uint32_t best_rank = kNone;
        for (size_t i = 0; i + 1 < count; ++i)
            if (rank[i] < best_rank) { best_rank = rank[i]; best = i; }
        if (best_rank == kNone) break;
        sym[best] = merged[best];
        if (best + 2 < count) std::memmove(sym + best + 1, sym + best + 2, (count - best - 2) * sizeof(int32_t));
        if (best + 3 < count) {
            std::memmove(rank + best + 1, rank + best + 2, (count - best - 3) * sizeof(uint32_t));
            std::memmove(merged + best + 1, merged + best + 2, (count - best - 3) * sizeof(int32_t));
        }
        --count;
        uint32_t r;
        if (best + 1 < count) {
            merged[best] = find_merge(sym[best], sym[best + 1], r);
            rank[best] = merged[best] >= 0 ? r : kNone;
        }
        if (best > 0) {
            merged[best - 1] = find_merge(sym[best - 1], sym[best], r);
            rank[best - 1] = merged[best - 1] >= 0 ? r : kNone;
        }
    }
    out.insert(out.end(), sym, sym + count);
}

bool Tokenizer::merge_piece(const uint8_t* p, size_t n, std::vector<int32_t>& out, std::string& err) {
    if (!whole_.empty()) {   // ignore_merges: a piece that is an entry is that token
        const int32_t id = whole_.find(std::string_view((const char*) p, n), raw_);
        if (id >= 0) { out.push_back(id); return true; }
    }
    if (spm_) {   // each character's entry, or its bytes' fallback tokens; U+2581 is a space
        auto decode_spm = [&](auto&& emit) {
            for (size_t i = 0; i < n;) {
                const uint8_t b = p[i];
                if (b < 0x80) {
                    emit(spm_ascii_[b]);
                    ++i;
                } else if (b == 0xE2 && i + 2 < n && p[i + 1] == 0x96 && p[i + 2] == 0x81) {
                    if (spm_space_id_ >= 0) {
                        emit(spm_space_id_);
                    } else {
                        emit(byte_id_[0xE2]);
                        emit(byte_id_[0x96]);
                        emit(byte_id_[0x81]);
                    }
                    i += 3;
                } else {
                    size_t len = (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 1;
                    if (i + len > n) len = 1;
                    const int32_t id = chars_.find(std::string_view((const char*) p + i, len), raw_);
                    if (id >= 0) emit(id);
                    else
                        for (size_t j = 0; j < len; ++j) emit(byte_id_[p[i + j]]);
                    i += len;
                }
            }
        };
        if (n == 1 && p[0] < 0x80) {
            out.push_back(spm_ascii_[p[0]]);
            return true;
        }
        if (n <= kScanMaxSymbols) {
            int32_t sym[kScanMaxSymbols];
            size_t count = 0;
            decode_spm([&](int32_t id) { sym[count++] = id; });
            if (count == 0) return true;
            if (count == 1) { out.push_back(sym[0]); return true; }
            merge_scan(sym, count, out);
            return true;
        }
        sym_.resize(n);
        int32_t* dst = sym_.data();
        size_t count = 0;
        decode_spm([&](int32_t id) { dst[count++] = id; });
        sym_.resize(count);
        n = count;
        if (n == 0) return true;
        if (n == 1) { out.push_back(sym_[0]); return true; }
        if (n <= kScanMaxSymbols) {
            merge_scan(sym_.data(), n, out);
            return true;
        }
    } else {
        if (n == 1) {
            const int32_t id = byte_id_[p[0]];
            if (id < 0) { err = "a byte has no token in the vocabulary"; return false; }
            out.push_back(id);
            return true;
        }
        if (n <= kScanMaxSymbols) {
            int32_t sym[kScanMaxSymbols];
            for (size_t i = 0; i < n; ++i) {
                const int32_t id = byte_id_[p[i]];
                if (id < 0) { err = "a byte has no token in the vocabulary"; return false; }
                sym[i] = id;
            }
            merge_scan(sym, n, out);
            return true;
        }

        sym_.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const int32_t id = byte_id_[p[i]];
            if (id < 0) { err = "a byte has no token in the vocabulary"; return false; }
            sym_[i] = id;
        }
    }
    // a long piece: a linked list of symbols and a min-heap of (rank, position); a stale entry is skipped
    auto greater = [](const HeapItem& a, const HeapItem& b) { return a.rank != b.rank ? a.rank > b.rank : a.pos > b.pos; };
    next_.resize(n);
    prev_.resize(n);
    dead_.assign(n, 0);
    heap_.clear();
    if (heap_.capacity() < n * 2) heap_.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        next_[i] = (int32_t) i + 1 < (int32_t) n ? (int32_t) i + 1 : -1;
        prev_[i] = (int32_t) i - 1;
    }
    for (size_t i = 0; i + 1 < n; ++i) {
        uint32_t r;
        const int32_t res = find_merge(sym_[i], sym_[i + 1], r);
        if (res >= 0) heap_.push_back({r, (uint32_t) i, sym_[i], sym_[i + 1], res});
    }
    std::make_heap(heap_.begin(), heap_.end(), greater);
    while (!heap_.empty()) {
        std::pop_heap(heap_.begin(), heap_.end(), greater);
        const HeapItem it = heap_.back();
        heap_.pop_back();
        const int32_t i = (int32_t) it.pos, j = next_[(size_t) i];
        if (dead_[(size_t) i] || sym_[(size_t) i] != it.left || j < 0 || sym_[(size_t) j] != it.right) continue;
        sym_[(size_t) i] = it.result;
        dead_[(size_t) j] = 1;
        const int32_t k = next_[(size_t) j];
        next_[(size_t) i] = k;
        uint32_t r;
        if (k >= 0) {
            prev_[(size_t) k] = i;
            const int32_t res = find_merge(sym_[(size_t) i], sym_[(size_t) k], r);
            if (res >= 0) { heap_.push_back({r, (uint32_t) i, sym_[(size_t) i], sym_[(size_t) k], res}); std::push_heap(heap_.begin(), heap_.end(), greater); }
        }
        const int32_t pv = prev_[(size_t) i];
        if (pv >= 0) {
            const int32_t res = find_merge(sym_[(size_t) pv], sym_[(size_t) i], r);
            if (res >= 0) { heap_.push_back({r, (uint32_t) pv, sym_[(size_t) pv], sym_[(size_t) i], res}); std::push_heap(heap_.begin(), heap_.end(), greater); }
        }
    }
    for (size_t i = 0; i < n; ++i)
        if (!dead_[i]) out.push_back(sym_[i]);
    return true;
}

void Tokenizer::memo_grow() {
    static_assert(sizeof(MemoEntry) == 16);
    const size_t cap = memo_.empty() ? 4096 : memo_.size() * 2;
    std::vector<MemoEntry> bigger(cap);
    const size_t mask = cap - 1;
    for (const MemoEntry& e : memo_) {
        if (e.key_len == 0) continue;
        const uint64_t h = e.key_len <= 8
            ? hash_inline(e.key, e.key_len)
            : hash_bytes(memo_keys_.data() + (uint32_t) e.key, e.key_len);
        size_t s = (size_t) h & mask;
        while (bigger[s].key_len != 0) s = (s + 1) & mask;
        bigger[s] = e;
    }
    memo_.swap(bigger);
}

bool Tokenizer::encode_plain(std::string_view text, std::vector<int32_t>& out, std::string& err) {
    pretokenize_(text.data(), text.size(), ends_);
    if (ends_.empty()) return true;
    const size_t min_need = out.size() + ends_.size();
    if (min_need > out.capacity()) out.reserve(std::max(min_need, out.capacity() * 2));
    if (memo_.empty()) memo_grow();
    size_t memo_mask = memo_.size() - 1;
    const MemoEntry* memo_data = memo_.data();
    size_t begin = 0;
    for (const size_t end : ends_) {
        const char* p = text.data() + begin;
        const size_t n = end - begin;
        begin = end;
        if (n == 0) continue;
        if (n == 1) {
            if (!spm_) {
                const int32_t id = byte_id_[(uint8_t) p[0]];
                if (id < 0) { err = "a byte has no token in the vocabulary"; return false; }
                out.push_back(id);
                continue;
            }
            if ((uint8_t) p[0] < 0x80) {
                out.push_back(spm_ascii_[(uint8_t) p[0]]);
                continue;
            }
        }
        const bool memoable = n <= kMemoMaxPiece;
        uint64_t h = 0;
        uint64_t kw = 0;
        size_t slot = 0;
        if (memoable) {
            bool hit = false;
            if (n <= 8) {
                kw = pack_key8(p, n);
                h = hash_inline(kw, n);
                slot = (size_t) h & memo_mask;
                for (;;) {
                    const MemoEntry& e = memo_data[slot];
                    if (e.key_len == 0) break;
                    if (e.key_len == (uint8_t) n && e.key == kw) {
                        if (e.ids_len == 1) {
                            out.push_back(e.id_or_off);
                        } else if (e.ids_len > 0) {
                            const int32_t* src = memo_ids_.data() + (uint32_t) e.id_or_off;
                            out.insert(out.end(), src, src + e.ids_len);
                        }
                        hit = true;
                        break;
                    }
                    slot = (slot + 1) & memo_mask;
                }
            } else {
                h = hash_bytes(p, n);
                const uint32_t tag = (uint32_t) (h >> 32);
                slot = (size_t) h & memo_mask;
                for (;;) {
                    const MemoEntry& e = memo_data[slot];
                    if (e.key_len == 0) break;
                    if (e.key_len == (uint8_t) n && (uint32_t) (e.key >> 32) == tag &&
                        std::memcmp(memo_keys_.data() + (uint32_t) e.key, p, n) == 0) {
                        if (e.ids_len == 1) {
                            out.push_back(e.id_or_off);
                        } else if (e.ids_len > 0) {
                            const int32_t* src = memo_ids_.data() + (uint32_t) e.id_or_off;
                            out.insert(out.end(), src, src + e.ids_len);
                        }
                        hit = true;
                        break;
                    }
                    slot = (slot + 1) & memo_mask;
                }
            }
            if (hit) continue;
        }
        const size_t before = out.size();
        if (!merge_piece((const uint8_t*) p, n, out, err)) return false;
        if (memoable && memo_used_ < kMemoMaxEntries) {
            if ((memo_used_ + 1) * 2 > memo_.size()) {
                memo_grow();
                memo_mask = memo_.size() - 1;
                memo_data = memo_.data();
                slot = (size_t) h & memo_mask;
                while (memo_data[slot].key_len != 0) slot = (slot + 1) & memo_mask;
            }
            const size_t ids_len = out.size() - before;
            uint64_t stored_key = kw;
            if (n > 8) {
                stored_key = (uint64_t) (uint32_t) memo_keys_.size() | (h & 0xFFFFFFFF00000000ull);
                memo_keys_.append(p, n);
            }
            int32_t id_or_off = 0;
            if (ids_len == 1) {
                id_or_off = out[before];
            } else if (ids_len > 0) {
                id_or_off = (int32_t) memo_ids_.size();
                memo_ids_.insert(memo_ids_.end(), out.begin() + (std::ptrdiff_t) before, out.end());
            }
            memo_[slot] = {stored_key, id_or_off, (uint8_t) n, (uint8_t) ids_len, 0};
            ++memo_used_;
        }
    }
    return true;
}

bool Tokenizer::encode(std::string_view text, bool parse_special, const std::vector<Span>& plain,
                       const std::vector<size_t>& cuts, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    err.clear();
    if (!loaded()) { err = "the tokenizer is not loaded"; return false; }
    out.reserve(text.size() / 3 + 16);
    const LiteralSet& set = parse_special ? all_ : always_;
    size_t pos = 0, scan = 0;
    const size_t n = text.size();
    // text[a, b) between literals, pre-tokenized afresh at each cut inside it; runs come in text order
    size_t next_cut = 0;
    auto encode_run = [&](size_t a, size_t b) -> bool {
        while (next_cut < cuts.size() && cuts[next_cut] <= a) ++next_cut;
        for (; next_cut < cuts.size() && cuts[next_cut] < b; ++next_cut) {
            if (!encode_plain(text.substr(a, cuts[next_cut] - a), out, err)) return false;
            a = cuts[next_cut];
        }
        return encode_plain(text.substr(a, b - a), out, err);
    };
    const Span* plain_spans = nullptr;
    size_t plain_count = 0;
    if (!plain.empty() && !set.lits.empty()) {
        bool ordered = true;
        for (size_t i = 0; i < plain.size(); ++i) {
            if (plain[i].begin >= plain[i].end || (i > 0 && plain[i - 1].end > plain[i].begin)) {
                ordered = false;
                break;
            }
        }
        if (ordered) {
            plain_spans = plain.data();
            plain_count = plain.size();
        } else {
            plain_spans_.clear();
            for (const Span& s : plain)
                if (s.begin < s.end) plain_spans_.push_back(s);
            std::sort(plain_spans_.begin(), plain_spans_.end(),
                      [](const Span& a, const Span& b) { return a.begin != b.begin ? a.begin < b.begin : a.end < b.end; });
            size_t out_i = 0;
            for (size_t i = 0; i < plain_spans_.size(); ++i) {
                if (out_i > 0 && plain_spans_[i].begin <= plain_spans_[out_i - 1].end) {
                    plain_spans_[out_i - 1].end = std::max(plain_spans_[out_i - 1].end, plain_spans_[i].end);
                } else {
                    plain_spans_[out_i++] = plain_spans_[i];
                }
            }
            plain_spans_.resize(out_i);
            plain_spans = plain_spans_.data();
            plain_count = plain_spans_.size();
        }
    }
    size_t plain_idx = 0;
    while (scan < n && !set.lits.empty()) {
        // the next position at which a literal starts
        size_t at = scan;
        const Literal* hit = nullptr;
        while (at < n) {
            if (set.single_first >= 0) {
                const void* f = std::memchr(text.data() + at, set.single_first, n - at);
                if (f == nullptr) { at = n; break; }
                at = (size_t) ((const char*) f - text.data());
            } else {
                while (at < n && !set.first[(uint8_t) text[at]]) ++at;
                if (at >= n) break;
            }
            for (uint32_t idx : set.by_first[(uint8_t) text[at]]) {
                const Literal& lit = set.lits[idx];
                if (lit.text.size() <= n - at && std::memcmp(text.data() + at, lit.text.data(), lit.text.size()) == 0) {
                    hit = &lit;
                    break;
                }
            }
            if (hit != nullptr) break;
            ++at;
        }
        if (hit == nullptr) break;
        const size_t end = at + hit->text.size();
        bool inside = false;
        while (plain_idx < plain_count && plain_spans[plain_idx].end <= at) ++plain_idx;
        if (plain_idx < plain_count && plain_spans[plain_idx].begin <= at) inside = true;
        scan = end;
        if (inside) continue;
        if (at > pos && !encode_run(pos, at)) return false;
        out.push_back(hit->id);
        pos = end;
    }
    if (pos < n && !encode_run(pos, n)) return false;
    return true;
}

}  // namespace basalt::program
