// src/program/grammar/grammar_arena.hpp - the interned pushdown stacks of a grammar state: nodes, closures, memoized character steps.
#pragma once

#include "basalt/program/grammar/grammar.hpp"

#include "grammar_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace basalt::program::grammar {

namespace grammar_arena_detail {

// Valid non-surrogate Unicode intervals reachable by completing a partial UTF-8 sequence `(value, n_remain)`.
// Returns 0 (no valid completion: overlong lead, surrogate block, or > U+10FFFF), 1, or 2 disjoint intervals.
inline int utf8_partial_ranges(uint32_t value, int n_remain, uint32_t out_lo[2], uint32_t out_hi[2]) {
    if (n_remain <= 0 || n_remain > 3 || (n_remain == 1 && value < 2)) return 0;
    uint32_t low = value << (n_remain * 6);
    uint32_t high = low | ((1u << (n_remain * 6)) - 1);
    if (low == 0) {
        if (n_remain == 2) low = 1u << 11;
        else if (n_remain == 3) low = 1u << 16;
    }
    if (high > 0x10FFFFu) high = 0x10FFFFu;
    if (low > high) return 0;
    if (high < 0xD800u || low > 0xDFFFu) {
        out_lo[0] = low;
        out_hi[0] = high;
        return 1;
    }
    if (low >= 0xD800u && high <= 0xDFFFu) return 0;
    int n = 0;
    if (low < 0xD800u) {
        out_lo[n] = low;
        out_hi[n] = 0xD7FFu;
        ++n;
    }
    if (high > 0xDFFFu) {
        out_lo[n] = 0xE000u;
        out_hi[n] = high;
        ++n;
    }
    return n;
}

inline uint64_t hash_u32_vec(const std::vector<uint32_t>& v) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ ((uint64_t) v.size() * 0xFF51AFD7ED558CCDull);
    for (uint32_t x : v) {
        h ^= (uint64_t) x + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        h *= 0xBF58476D1CE4E5B9ull;
    }
    return h ^ (h >> 31);
}

// Valid multi-byte UTF-8 continuation states:
//   0: between code points
//   1: 1 byte left [80..BF] -> 0      2: 2 bytes left [80..BF] -> 1
//   3: E0 2nd byte [A0..BF] -> 1      4: ED 2nd byte [80..9F] -> 1
//   5: F0 2nd byte [90..BF] -> 2      6: F1..F3 2nd  [80..BF] -> 2
//   7: F4 2nd byte [80..8F] -> 2
inline constexpr uint8_t kUtf8Lead[128] = {
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,  // 80..9F
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,  // A0..BF
    0,0,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,  // C0..DF
    3,2,2,2,2,2,2,2, 2,2,2,2,2,4,2,2, 5,6,6,6,7,0,0,0, 0,0,0,0,0,0,0,0,  // E0..FF
};
inline constexpr uint8_t kUtf8Lo[8]   = {0, 0x80, 0x80, 0xA0, 0x80, 0x90, 0x80, 0x80};
inline constexpr uint8_t kUtf8Span[8] = {0, 0x3F, 0x3F, 0x1F, 0x1F, 0x2F, 0x3F, 0x0F};
inline constexpr uint8_t kUtf8Next[8] = {0, 0, 1, 1, 1, 2, 2, 2};

// Disjoint 7-bucket partition of ASCII 0x00..0x7F for register-only subtree bulk-accept filtering:
//   0: LOWER      [a-z]
//   1: UPPER      [A-Z]
//   2: DIGIT      [0-9]
//   3: SP_UNDER   ' ', '_'
//   4: SAFE_PUNCT remaining printable 0x20..0x7E excluding '"', '\\', '<'
//   5: LT         '<'
//   6: JSON_STOP  0x00..0x1F, '"', '\\', 0x7F
inline constexpr uint64_t kCoarseLo[7] = {
    0ull,                                                   // LOWER
    0ull,                                                   // UPPER
    0x03FFull << 48,                                        // DIGIT ('0'..'9')
    1ull << 32,                                             // SP_UNDER (' ')
    ~((0x03FFull << 48) | (1ull << 32) | (1ull << 60) |
      0x00000000FFFFFFFFull | (1ull << 34)),                // SAFE_PUNCT
    1ull << 60,                                             // LT ('<')
    0x00000000FFFFFFFFull | (1ull << 34),                   // JSON_STOP (0x00..0x1F, '"')
};
inline constexpr uint64_t kCoarseHi[7] = {
    0x03FFFFFFull << 33,                                    // LOWER ('a'..'z')
    0x03FFFFFFull << 1,                                     // UPPER ('A'..'Z')
    0ull,                                                   // DIGIT
    1ull << 31,                                             // SP_UNDER ('_')
    ~((0x03FFFFFFull << 33) | (0x03FFFFFFull << 1) |
      (1ull << 31) | (1ull << 28) | (1ull << 63)),          // SAFE_PUNCT
    0ull,                                                   // LT
    (1ull << 28) | (1ull << 63),                            // JSON_STOP ('\\', 0x7F)
};

static_assert((kCoarseLo[0] | kCoarseLo[1] | kCoarseLo[2] | kCoarseLo[3] | kCoarseLo[4] | kCoarseLo[5] | kCoarseLo[6]) == ~0ull);
static_assert((kCoarseHi[0] | kCoarseHi[1] | kCoarseHi[2] | kCoarseHi[3] | kCoarseHi[4] | kCoarseHi[5] | kCoarseHi[6]) == ~0ull);
static_assert((kCoarseLo[0] + kCoarseLo[1] + kCoarseLo[2] + kCoarseLo[3] + kCoarseLo[4] + kCoarseLo[5] + kCoarseLo[6]) == ~0ull);
static_assert((kCoarseHi[0] + kCoarseHi[1] + kCoarseHi[2] + kCoarseHi[3] + kCoarseHi[4] + kCoarseHi[5] + kCoarseHi[6]) == ~0ull);

inline uint8_t coarse_used_mask(uint64_t lo, uint64_t hi) {
    uint8_t m = 0;
    for (int k = 0; k < 7; ++k) {
        if (((lo & kCoarseLo[k]) | (hi & kCoarseHi[k])) != 0) m |= (uint8_t) (1u << k);
    }
    return m;
}

}  // namespace grammar_arena_detail
using namespace grammar_arena_detail;

// A stack is a chain of interned (element, parent) nodes; the element is the next one to match in its rule
// sequence. Node 0 is the empty stack. Closures, single-stack steps, and stack-set DFA transitions are memoized
// by grammar character equivalence class.
struct GrammarState::Arena {
    struct Node {
        uint32_t elem;
        uint32_t parent;
    };
    struct SelfLoopMask {
        uint64_t ascii_lo = 0;  // bit b (0..63) set iff set_step_cls(set_id, ascii_cls[b]) == set_id
        uint64_t ascii_hi = 0;  // bit b-64 (64..127) set iff set_step_cls(set_id, ascii_cls[b]) == set_id
    };
    static constexpr size_t kMaxFlatEntries = 4u * 1024u * 1024u;
    const Grammar* g;
    uint32_t n_cls = 1;
    uint32_t wide_base = 0;
    size_t max_flat_nodes = 0;
    size_t max_flat_sets = 0;
    std::vector<uint64_t> cls_ascii_lo;           // per ASCII class [0, wide_base): bytes 0x00..0x3F
    std::vector<uint64_t> cls_ascii_hi;           // per ASCII class [0, wide_base): bytes 0x40..0x7F
    std::vector<Node> nodes;
    std::unordered_map<uint64_t, uint32_t> interned;
    std::deque<std::vector<uint32_t>> sets;       // stable references; set 0 is always {}
    std::vector<uint8_t> set_flags;               // bit 0: has token element; bit 1: accepts (front == 0); bit 2: only {0}
    // Compact per-set coarse self-loop summary (parallel to sets):
    //   bits  0..7 : coarse_all (bits 0..6 = full ASCII bucket self-loops, bit 7 = wide_cls self-loops)
    //   bits  8..15: coarse_any (bits 0..6 = any ASCII bucket self-loops, bit 7 = wide_cls self-loops)
    //   bit  16    : 1 once computed
    std::vector<uint32_t> self_loop_coarse;
    std::vector<SelfLoopMask> self_loops;         // parallel to sets; exact 128-bit ASCII self-loop mask
    std::unordered_map<uint64_t, std::vector<int32_t>> set_buckets;
    std::vector<int32_t> closure_set;             // per node, -1 = not computed
    std::vector<int32_t> node_step;               // node * n_cls + cls -> set_id, -1 = not computed
    std::unordered_map<uint64_t, int32_t> node_step_overflow;
    std::vector<int32_t> set_trans;               // set_id * n_cls + cls -> next set_id, -1 = not computed
    std::unordered_map<uint64_t, int32_t> set_trans_overflow;
    std::vector<uint32_t> merge_scratch;
    struct MaskEntry {
        uint64_t vocab;
        int32_t set_id;
        std::vector<uint32_t> mask;
        uint64_t used;
    };
    static constexpr size_t kMaskCache = 32;
    std::vector<MaskEntry> masks;
    struct WordCache {
        struct WordInfo {
            int32_t after_set = 0;
            Utf8 after_utf8;
            std::vector<uint32_t> suffix_node;
        };
        struct TokenCheck {
            int32_t id = 0;
            bool ok = false;
        };
        uint64_t vocab = 0;
        uint64_t used = 0;
        std::vector<uint32_t> base_mask;
        std::vector<WordInfo> words;
        std::vector<TokenCheck> token_checks;
        std::vector<int32_t> non_empty_end_ids;
    };
    static constexpr size_t kWordCache = 4;
    std::vector<WordCache> word_caches;
    uint64_t tick = 0;

    explicit Arena(const Grammar* gr)
        : g(gr), n_cls(gr ? (std::max)(1u, gr->class_count()) : 1u), wide_base(gr ? gr->wide_base() : 0u) {
        max_flat_nodes = n_cls <= 256 ? kMaxFlatEntries / n_cls : 0;
        max_flat_sets = n_cls <= 256 ? kMaxFlatEntries / n_cls : 0;
        if (gr && wide_base > 0) {
            cls_ascii_lo.assign(wide_base, 0ull);
            cls_ascii_hi.assign(wide_base, 0ull);
            const uint16_t* acls = gr->ascii_classes();
            for (uint32_t b = 0; b < 64u; ++b) cls_ascii_lo[acls[b]] |= 1ull << b;
            for (uint32_t b = 64u; b < 128u; ++b) cls_ascii_hi[acls[b]] |= 1ull << (b - 64u);
        }
        nodes.push_back({0, 0});
        closure_set.push_back(-1);
        if (max_flat_nodes > 0) node_step.assign(n_cls, -1);
        // set 0 is the empty stack set {}
        sets.emplace_back();
        set_flags.push_back(0);
        self_loop_coarse.push_back(1u << 16);
        self_loops.push_back({0ull, 0ull});
        if (max_flat_sets > 0) set_trans.assign(n_cls, 0);
        masks.reserve(kMaskCache);
        word_caches.reserve(kWordCache);
    }

    const Element& el(uint32_t i) const { return g->elements()[i]; }
    bool is_token(uint32_t e) const { return el(e).type == ElemType::Token || el(e).type == ElemType::TokenNot; }
    bool token_matches(uint32_t e, uint32_t id) const {
        return el(e).type == ElemType::Token ? el(e).value == id : el(e).value != id;
    }
    bool set_has_token(int32_t set_id) const { return (set_flags[(size_t) set_id] & 1u) != 0; }
    bool set_accepts(int32_t set_id) const { return (set_flags[(size_t) set_id] & 2u) != 0; }
    bool set_only_empty(int32_t set_id) const { return (set_flags[(size_t) set_id] & 4u) != 0; }

    uint32_t push(uint32_t parent, uint32_t elem) {
        uint64_t key = ((uint64_t) elem << 32) | parent;
        auto it = interned.find(key);
        if (it != interned.end()) return it->second;
        uint32_t id = (uint32_t) nodes.size();
        nodes.push_back({elem, parent});
        closure_set.push_back(-1);
        if (nodes.size() <= max_flat_nodes) node_step.resize(nodes.size() * n_cls, -1);
        interned.emplace(key, id);
        return id;
    }

    template <typename Vec>
    int32_t intern_set_impl(Vec&& s) {
        if (s.empty()) return 0;
        const uint64_t h = hash_u32_vec(s);
        auto& bucket = set_buckets[h];
        for (int32_t id : bucket) {
            if (sets[(size_t) id] == s) return id;
        }
        const int32_t id = (int32_t) sets.size();
        uint8_t fl = 0;
        if (s.front() == 0) {
            fl |= 2u;
            if (s.size() == 1) fl |= 4u;
        }
        for (uint32_t st : s) {
            if (st != 0 && is_token(nodes[st].elem)) { fl |= 1u; break; }
        }
        sets.push_back(std::forward<Vec>(s));
        set_flags.push_back(fl);
        self_loop_coarse.push_back(0u);
        self_loops.push_back({});
        if (sets.size() <= max_flat_sets) set_trans.resize(sets.size() * n_cls, -1);
        bucket.push_back(id);
        return id;
    }

    int32_t intern_set(const std::vector<uint32_t>& s) { return intern_set_impl(s); }
    int32_t intern_set(std::vector<uint32_t>&& s) { return intern_set_impl(std::move(s)); }

    // The interned stack set (each stack ending at a character/token element, or empty) a stack expands into.
    int32_t closure_id(uint32_t s) {
        if (closure_set[s] >= 0) return closure_set[s];
        std::vector<uint32_t> todo{s}, out;
        std::unordered_set<uint32_t> seen;
        while (!todo.empty()) {
            uint32_t c = todo.back();
            todo.pop_back();
            if (!seen.insert(c).second) continue;
            if (c == 0) {
                out.push_back(0);
                continue;
            }
            uint32_t e = nodes[c].elem;
            if (el(e).type == ElemType::RuleRef) {
                uint32_t sub = g->rule_start(el(e).value);
                for (;;) {
                    uint32_t next = nodes[c].parent;
                    if (!end_of_seq(el(e + 1))) next = push(next, e + 1);
                    if (!end_of_seq(el(sub))) next = push(next, sub);
                    todo.push_back(next);
                    while (!end_of_seq(el(sub))) ++sub;
                    if (el(sub).type == ElemType::Alt) ++sub;
                    else break;
                }
            } else {
                out.push_back(c);
            }
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        const int32_t id = intern_set(std::move(out));
        closure_set[s] = id;
        return id;
    }

    // Whether `cp` matches the class at element `e`, and the element after the class.
    bool match(uint32_t e, uint32_t cp, uint32_t& next) const {
        const Element* p = &g->elements()[e];
        bool positive = p->type == ElemType::Char || p->type == ElemType::CharAny;
        bool found = false;
        do {
            if (p[1].type == ElemType::CharRngUpper) {
                found = found || (p->value <= cp && cp <= p[1].value);
                p += 2;
            } else if (p->type == ElemType::CharAny) {
                found = true;
                p += 1;
            } else {
                found = found || p->value == cp;
                p += 1;
            }
        } while (p->type == ElemType::CharAlt);
        next = (uint32_t) (p - g->elements().data());
        return found == positive;
    }

    // Whether some valid completion in the disjoint intervals [r_lo[r], r_hi[r]] matches the class at element `e`.
    bool match_partial_ranges(uint32_t e, const uint32_t r_lo[2], const uint32_t r_hi[2], int n_ranges) const {
        const Element* p = &g->elements()[e];
        if (p->type == ElemType::CharAny) return true;
        const bool positive = p->type == ElemType::Char;
        if (positive) {
            do {
                uint32_t lo = p->value, hi = lo;
                if (p[1].type == ElemType::CharRngUpper) { hi = p[1].value; p += 2; }
                else { p += 1; }
                if (lo <= hi) {
                    for (int r = 0; r < n_ranges; ++r) {
                        if (lo <= r_hi[r] && r_lo[r] <= hi) return true;
                    }
                }
            } while (p->type == ElemType::CharAlt);
            return false;
        }
        // Negated class: matches some valid completion iff the excluded ranges do not completely cover [r_lo, r_hi].
        const uint32_t span_lo = r_lo[0], span_hi = r_hi[n_ranges - 1];
        std::pair<uint32_t, uint32_t> stack_buf[16];
        size_t n_excl = 0;
        std::vector<std::pair<uint32_t, uint32_t>> heap_buf;
        do {
            uint32_t lo = p->value, hi = lo;
            if (p[1].type == ElemType::CharRngUpper) { hi = p[1].value; p += 2; }
            else { p += 1; }
            if (lo <= hi && lo <= span_hi && span_lo <= hi) {
                if (n_excl < 16) {
                    stack_buf[n_excl++] = {lo, hi};
                } else {
                    if (heap_buf.empty()) heap_buf.assign(stack_buf, stack_buf + 16);
                    heap_buf.emplace_back(lo, hi);
                    ++n_excl;
                }
            }
        } while (p->type == ElemType::CharAlt);
        if (n_excl == 0) return true;
        std::pair<uint32_t, uint32_t>* excl = heap_buf.empty() ? stack_buf : heap_buf.data();
        if (n_excl > 1) {
            std::sort(excl, excl + n_excl,
                      [](const auto& a, const auto& b) { return a.first != b.first ? a.first < b.first : a.second < b.second; });
        }
        for (int r = 0; r < n_ranges; ++r) {
            uint32_t cur = r_lo[r];
            const uint32_t end = r_hi[r];
            for (size_t i = 0; i < n_excl; ++i) {
                if (excl[i].second < cur) continue;
                if (excl[i].first > cur) return true;
                if (excl[i].second >= end) { cur = end + 1; break; }
                cur = excl[i].second + 1;
            }
            if (cur <= end) return true;
        }
        return false;
    }

    // The interned stack set after single stack `s` consumes character class `cls`; 0 when it does not match.
    int32_t step_cls(uint32_t s, uint32_t cls) {
        const bool flat = s < max_flat_nodes;
        if (flat) {
            const int32_t cached = node_step[(size_t) s * n_cls + cls];
            if (cached >= 0) return cached;
        } else {
            const auto it = node_step_overflow.find(((uint64_t) s << 32) | cls);
            if (it != node_step_overflow.end()) return it->second;
        }
        int32_t id = 0;
        uint32_t next;
        const uint32_t cp = g->class_rep(cls);
        if (s != 0 && !is_token(nodes[s].elem) && match(nodes[s].elem, cp, next)) {
            uint32_t ns = nodes[s].parent;
            if (!end_of_seq(el(next))) ns = push(ns, next);
            id = closure_id(ns);
        }
        if (flat) node_step[(size_t) s * n_cls + cls] = id;
        else node_step_overflow[((uint64_t) s << 32) | cls] = id;
        return id;
    }

    // The interned stack set after stack set `set_id` consumes character class `cls`; 0 when no stack survives.
    int32_t set_step_cls(int32_t set_id, uint32_t cls) {
        if (set_id == 0) return 0;
        const bool flat = (size_t) set_id < max_flat_sets;
        if (flat) {
            const int32_t cached = set_trans[(size_t) set_id * n_cls + cls];
            if (cached >= 0) return cached;
        } else {
            const auto it = set_trans_overflow.find(((uint64_t) (uint32_t) set_id << 32) | cls);
            if (it != set_trans_overflow.end()) return it->second;
        }
        int32_t next_id = 0;
        const std::vector<uint32_t>& st = sets[(size_t) set_id];
        if (st.size() == 1) {
            next_id = step_cls(st[0], cls);
        } else {
            int32_t single = 0;
            bool multi = false;
            for (uint32_t s : st) {
                const int32_t sub = step_cls(s, cls);
                if (sub == 0) continue;
                if (!multi) {
                    if (single == 0 || single == sub) {
                        single = sub;
                        continue;
                    }
                    merge_scratch = sets[(size_t) single];
                    multi = true;
                }
                const std::vector<uint32_t>& r = sets[(size_t) sub];
                merge_scratch.insert(merge_scratch.end(), r.begin(), r.end());
            }
            if (!multi) {
                next_id = single;
            } else {
                std::sort(merge_scratch.begin(), merge_scratch.end());
                merge_scratch.erase(std::unique(merge_scratch.begin(), merge_scratch.end()), merge_scratch.end());
                next_id = intern_set(merge_scratch);
            }
        }
        if (flat) set_trans[(size_t) set_id * n_cls + cls] = next_id;
        else set_trans_overflow[((uint64_t) (uint32_t) set_id << 32) | cls] = next_id;
        return next_id;
    }

    // Lazily computes the 128-bit ASCII + wide_cls self-loop mask for `set_id` (bounded by wide_base <= 128 classes).
    // May reallocate `set_trans`, `self_loop_coarse`, and `self_loops` via `set_step_cls`; callers must refresh cached pointers.
    void compute_self_loop(int32_t set_id) {
        if (set_id <= 0 || (self_loop_coarse[(size_t) set_id] & (1u << 16)) != 0) return;
        SelfLoopMask m{};
        for (uint32_t cls = 0; cls < wide_base; ++cls) {
            if (set_step_cls(set_id, cls) == set_id) {
                m.ascii_lo |= cls_ascii_lo[cls];
                m.ascii_hi |= cls_ascii_hi[cls];
            }
        }
        uint32_t c_all = 0, c_any = 0;
        if ((m.ascii_lo | m.ascii_hi) != 0) {
            for (int k = 0; k < 7; ++k) {
                const uint64_t blo = kCoarseLo[k], bhi = kCoarseHi[k];
                if (((blo & ~m.ascii_lo) | (bhi & ~m.ascii_hi)) == 0) c_all |= 1u << k;
                if (((blo & m.ascii_lo) | (bhi & m.ascii_hi)) != 0) c_any |= 1u << k;
            }
        }
        if (g->wide_uniform() && set_step_cls(set_id, wide_base) == set_id) {
            c_all |= 1u << 7;
            c_any |= 1u << 7;
        }
        self_loops[(size_t) set_id] = m;
        self_loop_coarse[(size_t) set_id] = (1u << 16) | (c_any << 8) | c_all;
    }

    bool partial_ok_set(int32_t set_id, uint32_t value, int n_remain) {
        if (set_id == 0) return false;
        uint32_t r_lo[2], r_hi[2];
        const int n_ranges = utf8_partial_ranges(value, n_remain, r_lo, r_hi);
        if (n_ranges == 0) return false;
        if (g->wide_uniform()) return set_step_cls(set_id, g->wide_base()) != 0;
        for (uint32_t s : sets[(size_t) set_id]) {
            if (s != 0 && !is_token(nodes[s].elem) && match_partial_ranges(nodes[s].elem, r_lo, r_hi, n_ranges))
                return true;
        }
        return false;
    }
};

}  // namespace basalt::program::grammar
