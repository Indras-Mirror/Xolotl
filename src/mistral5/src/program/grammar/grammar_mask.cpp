// src/program/grammar/grammar_mask.cpp - the vocabulary trie walk: which tokens a grammar state allows, as a bitmask.
#include "basalt/program/grammar/grammar.hpp"

#include "grammar_arena.hpp"
#include "grammar_pattern_set.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::program::grammar {

uint32_t GrammarState::find_trie_node(const Vocab& v, std::string_view prefix) {
    if (v.nodes_.size() <= 2 || prefix.empty()) return 0;
    const Vocab::Node* nodes = v.nodes_.data();
    uint32_t cur = 0;
    for (unsigned char target : prefix) {
        const uint32_t end = nodes[cur].skip;
        uint32_t child = 0;
        for (uint32_t c = cur + 1; c < end; c = nodes[c].skip) {
            const unsigned char b = (unsigned char) (nodes[c].depth_byte & 0xFFu);
            if (b == target) {
                child = c;
                break;
            }
            if (b > target) break;
        }
        if (child == 0) return 0;
        cur = child;
    }
    return cur;
}

template <bool ClearOnPrune>
void GrammarState::walk_range(const Vocab& v, uint32_t start_node, int32_t root_set_id, const Utf8& u,
                              std::vector<uint32_t>& out) const {
    const size_t n_nodes = v.nodes_.size() > 1 ? v.nodes_.size() - 1 : 0;
    if (start_node >= n_nodes) return;
    const Vocab::Node* nodes = v.nodes_.data();
    const uint32_t* trie_tokens = v.trie_tokens_.data();
    const Vocab::SubtreeMask* sub_masks = v.sub_masks_.data();
    const uint32_t end_node = nodes[start_node].skip;
    uint32_t* out_data = out.data();

    auto set_token_range = [&](uint32_t p, uint32_t p_end) {
        for (; p + 4u <= p_end; p += 4u) {
            const uint32_t t0 = trie_tokens[p];
            const uint32_t t1 = trie_tokens[p + 1u];
            const uint32_t t2 = trie_tokens[p + 2u];
            const uint32_t t3 = trie_tokens[p + 3u];
            out_data[t0 >> 5] |= 1u << (t0 & 31u);
            out_data[t1 >> 5] |= 1u << (t1 & 31u);
            out_data[t2 >> 5] |= 1u << (t2 & 31u);
            out_data[t3 >> 5] |= 1u << (t3 & 31u);
        }
        for (; p < p_end; ++p) {
            const uint32_t t = trie_tokens[p];
            out_data[t >> 5] |= 1u << (t & 31u);
        }
    };

    auto clear_range = [&](uint32_t from_idx, uint32_t to_idx) {
        if constexpr (ClearOnPrune) {
            const uint32_t p_end = nodes[to_idx].tok_begin;
            for (uint32_t p = nodes[from_idx].tok_begin; p < p_end; ++p) {
                const uint32_t t = trie_tokens[p];
                out_data[t >> 5] &= ~(1u << (t & 31u));
            }
        } else {
            (void) from_idx;
            (void) to_idx;
        }
    };

    if (root_set_id == 0) {
        clear_range(start_node, end_node);
        return;
    }
    if constexpr (ClearOnPrune) {
        set_token_range(nodes[start_node].tok_begin, nodes[start_node + 1].tok_begin);
    }
    if (start_node + 1 >= end_node) return;

    Arena& a = *arena_;
    const Grammar& g = *g_;
    const uint16_t* ascii_cls = g.ascii_classes();
    const size_t depth_cap = (size_t) v.max_depth_ + 1;

    // 16-byte per-depth stack frame: packs UTF-8 state (value << 2 | n_remain; 0 when between code points) alongside
    // the stack-set id and its cached flat transition row pointer so every node reads one cache line.
    struct Frame {
        const int32_t* row;
        int32_t set_id;
        uint32_t u_packed;
    };
    Frame stack_buf[256];
    std::vector<Frame> heap_buf;
    Frame* stk = stack_buf;
    if (depth_cap > 256) {
        heap_buf.resize(depth_cap);
        stk = heap_buf.data();
    }

    // Sentinel row of -1s used when max_flat > 0 and a set_id overflows the flat table, keeping row pointers non-null.
    static const int32_t kMissRow[256] = {
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    };

    const uint32_t d_start = nodes[start_node].depth_byte >> 8;
    const uint32_t n_cls = a.n_cls;
    const size_t max_flat = a.max_flat_sets;
    const bool wide_uniform = g.wide_uniform();
    const uint32_t wide_cls = g.wide_base();
    const int32_t* trans_base = a.set_trans.data();
    const uint32_t* loop_coarse = a.self_loop_coarse.data();

    auto row_of = [&](int32_t s) -> const int32_t* {
        if ((size_t) s < max_flat) return trans_base + (size_t) s * n_cls;
        return max_flat > 0 ? kMissRow : nullptr;
    };
    auto sync_arena = [&](uint32_t max_d) {
        const int32_t* new_base = a.set_trans.data();
        if (new_base != trans_base) {
            trans_base = new_base;
            for (uint32_t k = d_start; k <= max_d; ++k) stk[k].row = row_of(stk[k].set_id);
        }
        loop_coarse = a.self_loop_coarse.data();
    };
    auto step_cls_slow = [&](int32_t s, uint32_t cls, uint32_t max_d) -> int32_t {
        const int32_t res = a.set_step_cls(s, cls);
        sync_arena(max_d);
        return res;
    };
    auto can_bulk_accept = [&](uint32_t sm, int32_t set_id, bool allow_compute, uint32_t max_d) -> bool {
        const uint8_t req = (uint8_t) ((sm >> 20) & 0xFFu);
        uint32_t lc = loop_coarse[(size_t) set_id];
        if ((req & ~(uint8_t) lc) == 0) return true;
        if ((lc & (1u << 16)) == 0) {
            if (!allow_compute) return false;
            a.compute_self_loop(set_id);
            sync_arena(max_d);
            lc = loop_coarse[(size_t) set_id];
            if ((req & ~(uint8_t) lc) == 0) return true;
        }
        if ((req & ~(uint8_t) (lc >> 8)) != 0) return false;
        const uint32_t mask_idx = sm & 0x000FFFFFu;
        if (mask_idx == 0x000FFFFFu) return false;
        const Vocab::SubtreeMask& sub = sub_masks[mask_idx];
        const Arena::SelfLoopMask& lp = a.self_loops[(size_t) set_id];
        return ((sub.ascii_lo & ~lp.ascii_lo) | (sub.ascii_hi & ~lp.ascii_hi)) == 0;
    };

    const uint32_t init_u = u.n_remain > 0 ? ((u.value << 2) | (uint32_t) u.n_remain) : 0u;
    stk[d_start] = {row_of(root_set_id), root_set_id, init_u};

    // Fast path: flat transition table (n_cls <= 256) and uniform non-ASCII equivalence class.
    if (wide_uniform && max_flat > 0) {
        uint32_t init_st = 0;
        if (u.n_remain == 1) init_st = 1;
        else if (u.n_remain == 2) init_st = (u.value == 0) ? 3u : (u.value == 0x0D ? 4u : 2u);
        else if (u.n_remain == 3) init_st = (u.value == 0) ? 5u : (u.value == 4 ? 7u : 6u);
        stk[d_start].u_packed = init_st;

        if (init_st != 0) {
            int32_t wnext = stk[d_start].row[wide_cls];
            if (wnext < 0) wnext = step_cls_slow(root_set_id, wide_cls, d_start);
            if (wnext == 0) {
                clear_range(start_node + 1, end_node);
                return;
            }
            stk[d_start].set_id = wnext;
            stk[d_start].row = row_of(wnext);
        }
        const uint32_t start_sm = nodes[start_node].sub_meta;
        if ((start_sm >> 28) == stk[d_start].u_packed + 1u &&
            can_bulk_accept(start_sm, stk[d_start].set_id, true, d_start)) {
            set_token_range(nodes[start_node + 1].tok_begin, nodes[end_node].tok_begin);
            return;
        }
        for (uint32_t i = start_node + 1; i < end_node;) {
            const Vocab::Node& nd = nodes[i];
            const uint32_t d = nd.depth_byte >> 8;
            const unsigned char b = (unsigned char) (nd.depth_byte & 0xFFu);
            const Frame pf = stk[d - 1];
            int32_t next_set = pf.set_id;
            uint32_t nu_st = 0;
            if (pf.u_packed == 0 && b < 0x80) {
                const uint32_t cls = ascii_cls[b];
                next_set = pf.row[cls];
                if (next_set <= 0) {
                    if (next_set == 0 || (next_set = step_cls_slow(pf.set_id, cls, d - 1)) == 0) {
                        clear_range(i, nd.skip);
                        i = nd.skip;
                        continue;
                    }
                }
            } else if (pf.u_packed == 0) {
                nu_st = kUtf8Lead[b - 0x80];
                if (nu_st == 0) {
                    clear_range(i, nd.skip);
                    i = nd.skip;
                    continue;
                }
                next_set = pf.row[wide_cls];
                if (next_set <= 0) {
                    if (next_set == 0 || (next_set = step_cls_slow(pf.set_id, wide_cls, d - 1)) == 0) {
                        clear_range(i, nd.skip);
                        i = nd.skip;
                        continue;
                    }
                }
            } else {
                const uint32_t st = pf.u_packed;
                if ((uint32_t) b - (uint32_t) kUtf8Lo[st] > (uint32_t) kUtf8Span[st]) {
                    clear_range(i, nd.skip);
                    i = nd.skip;
                    continue;
                }
                nu_st = kUtf8Next[st];
            }
            const uint32_t sm = nd.sub_meta;
            if ((sm >> 28) == nu_st + 1u) {
                const bool compute_ok = (pf.u_packed == 0 && next_set == pf.set_id);
                if (can_bulk_accept(sm, next_set, compute_ok, d - 1)) {
                    set_token_range(nd.tok_begin, nodes[nd.skip].tok_begin);
                    i = nd.skip;
                    continue;
                }
            }
            const uint32_t t_end = nodes[i + 1].tok_begin;
            for (uint32_t p = nd.tok_begin; p < t_end; ++p) {
                const uint32_t t = trie_tokens[p];
                out_data[t >> 5] |= 1u << (t & 31u);
            }
            if (nd.skip > i + 1) {
                const int32_t* next_row = (next_set == pf.set_id) ? stk[d - 1].row : row_of(next_set);
                stk[d] = {next_row, next_set, nu_st};
            }
            ++i;
        }
        return;
    }

    // General path: non-uniform non-ASCII character classes or overflow class count (> 256).
    if (wide_uniform && u.n_remain > 0) {
        const int32_t* root_row = stk[d_start].row;
        int32_t wnext = root_row ? root_row[wide_cls] : -1;
        if (wnext < 0) wnext = step_cls_slow(root_set_id, wide_cls, d_start);
        if (wnext == 0) {
            clear_range(start_node + 1, end_node);
            return;
        }
        stk[d_start].set_id = wnext;
        stk[d_start].row = row_of(wnext);
    }
    {
        const uint32_t start_sm = nodes[start_node].sub_meta;
        if (stk[d_start].u_packed == 0 && (start_sm >> 28) == 1u && (start_sm & (1u << 27)) == 0 &&
            can_bulk_accept(start_sm, stk[d_start].set_id, true, d_start)) {
            set_token_range(nodes[start_node + 1].tok_begin, nodes[end_node].tok_begin);
            return;
        }
    }

    for (uint32_t i = start_node + 1; i < end_node;) {
        const Vocab::Node& nd = nodes[i];
        const uint32_t d = nd.depth_byte >> 8;
        const unsigned char b = (unsigned char) (nd.depth_byte & 0xFFu);
        const Frame pf = stk[d - 1];
        int32_t next_set = pf.set_id;
        uint32_t nu_packed = 0;
        if (pf.u_packed == 0 && b < 0x80) {
            const uint32_t cls = ascii_cls[b];
            next_set = pf.row ? pf.row[cls] : -1;
            if (next_set <= 0) {
                if (next_set == 0 || (next_set = step_cls_slow(pf.set_id, cls, d - 1)) == 0) {
                    clear_range(i, nd.skip);
                    i = nd.skip;
                    continue;
                }
            }
        } else if (wide_uniform) {
            if (pf.u_packed == 0) {
                if (b < 0xC2 || b > 0xF4) {
                    clear_range(i, nd.skip);
                    i = nd.skip;
                    continue;
                }
                next_set = pf.row ? pf.row[wide_cls] : -1;
                if (next_set <= 0) {
                    if (next_set == 0 || (next_set = step_cls_slow(pf.set_id, wide_cls, d - 1)) == 0) {
                        clear_range(i, nd.skip);
                        i = nd.skip;
                        continue;
                    }
                }
                if (b <= 0xDF) nu_packed = ((uint32_t) (b & 0x1F) << 2) | 1u;
                else if (b <= 0xEF) nu_packed = ((uint32_t) (b & 0x0F) << 2) | 2u;
                else nu_packed = ((uint32_t) (b & 0x07) << 2) | 3u;
            } else {
                if ((b & 0xC0) != 0x80) { clear_range(i, nd.skip); i = nd.skip; continue; }
                uint32_t val = pf.u_packed >> 2;
                uint32_t rem = pf.u_packed & 3u;
                if (rem == 2 && ((val == 0 && b < 0xA0) || (val == 0x0D && b >= 0xA0))) {
                    clear_range(i, nd.skip);
                    i = nd.skip;
                    continue;
                }
                if (rem == 3 && ((val == 0 && b < 0x90) || (val == 4 && b >= 0x90))) {
                    clear_range(i, nd.skip);
                    i = nd.skip;
                    continue;
                }
                val = (val << 6) | (b & 0x3F);
                if (--rem == 0) {
                    if (val > 0x10FFFF || (val >= 0xD800 && val <= 0xDFFF)) {
                        clear_range(i, nd.skip);
                        i = nd.skip;
                        continue;
                    }
                    nu_packed = 0;
                } else {
                    nu_packed = (val << 2) | rem;
                }
            }
        } else {
            uint32_t cp = 0;
            bool complete = false;
            if (pf.u_packed == 0) {
                if (b >= 0xC2 && b <= 0xDF) nu_packed = ((uint32_t) (b & 0x1F) << 2) | 1u;
                else if (b >= 0xE0 && b <= 0xEF) nu_packed = ((uint32_t) (b & 0x0F) << 2) | 2u;
                else if (b >= 0xF0 && b <= 0xF4) nu_packed = ((uint32_t) (b & 0x07) << 2) | 3u;
                else { clear_range(i, nd.skip); i = nd.skip; continue; }
            } else {
                if ((b & 0xC0) != 0x80) { clear_range(i, nd.skip); i = nd.skip; continue; }
                uint32_t val = pf.u_packed >> 2;
                uint32_t rem = pf.u_packed & 3u;
                if (rem == 2 && ((val == 0 && b < 0xA0) || (val == 0x0D && b >= 0xA0))) {
                    clear_range(i, nd.skip);
                    i = nd.skip;
                    continue;
                }
                if (rem == 3 && ((val == 0 && b < 0x90) || (val == 4 && b >= 0x90))) {
                    clear_range(i, nd.skip);
                    i = nd.skip;
                    continue;
                }
                val = (val << 6) | (b & 0x3F);
                if (--rem == 0) {
                    cp = val;
                    if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
                        clear_range(i, nd.skip);
                        i = nd.skip;
                        continue;
                    }
                    complete = true;
                    nu_packed = 0;
                } else {
                    nu_packed = (val << 2) | rem;
                }
            }
            if (complete) {
                const uint32_t cls = g.char_class(cp);
                next_set = pf.row ? pf.row[cls] : -1;
                if (next_set <= 0) {
                    if (next_set == 0 || (next_set = step_cls_slow(pf.set_id, cls, d - 1)) == 0) {
                        clear_range(i, nd.skip);
                        i = nd.skip;
                        continue;
                    }
                }
            } else if (!a.partial_ok_set(pf.set_id, nu_packed >> 2, (int) (nu_packed & 3u))) {
                clear_range(i, nd.skip);
                i = nd.skip;
                continue;
            }
        }
        const uint32_t sm = nd.sub_meta;
        if (nu_packed == 0 && (sm >> 28) == 1u && (sm & (1u << 27)) == 0) {
            const bool compute_ok = (pf.u_packed == 0 && next_set == pf.set_id);
            if (can_bulk_accept(sm, next_set, compute_ok, d - 1)) {
                set_token_range(nd.tok_begin, nodes[nd.skip].tok_begin);
                i = nd.skip;
                continue;
            }
        }
        const uint32_t t_end = nodes[i + 1].tok_begin;
        for (uint32_t p = nd.tok_begin; p < t_end; ++p) {
            const uint32_t t = trie_tokens[p];
            out_data[t >> 5] |= 1u << (t & 31u);
        }
        if (nd.skip > i + 1) {
            const int32_t* next_row = (next_set == pf.set_id) ? stk[d - 1].row : row_of(next_set);
            stk[d] = {next_row, next_set, nu_packed};
        }
        ++i;
    }
}

void GrammarState::walk(const Vocab& v, int32_t root_set_id, const Utf8& u, std::vector<uint32_t>& out) const {
    walk_range<false>(v, 0, root_set_id, u, out);
}

const uint32_t* GrammarState::fill_bitmask_view(const Vocab& vocab, std::vector<uint32_t>& scratch, bool use_cache) const {
    const size_t n = vocab.size();
    const size_t n_words = bitmask_words(n);
    if (!active_ || !g_) {
        if (!g_ || !triggers_.lazy()) {
            scratch.assign(n_words, ~0u);
            if ((n & 31u) != 0u) scratch.back() &= (1u << (unsigned) (n & 31u)) - 1u;
            return scratch.data();
        }
        const bool has_words = std::any_of(triggers_.words.begin(), triggers_.words.end(),
                                           [](const std::string& w) { return !w.empty(); });
        if (has_words && !patterns_) {
            Arena& a = *arena_;
            Arena::WordCache* wc = nullptr;
            for (Arena::WordCache& c : a.word_caches) {
                if (c.vocab == vocab.id()) {
                    c.used = ++a.tick;
                    wc = &c;
                    break;
                }
            }
            if (!wc) {
                if (a.word_caches.size() < Arena::kWordCache) {
                    a.word_caches.emplace_back();
                    wc = &a.word_caches.back();
                } else {
                    auto oldest = std::min_element(
                        a.word_caches.begin(), a.word_caches.end(),
                        [](const Arena::WordCache& x, const Arena::WordCache& y) { return x.used < y.used; });
                    *oldest = Arena::WordCache{};
                    wc = &*oldest;
                }
                wc->vocab = vocab.id();
                wc->used = ++a.tick;
                wc->base_mask.assign(n_words, ~0u);
                if ((n & 31u) != 0u) wc->base_mask.back() &= (1u << (unsigned) (n & 31u)) - 1u;

                const int32_t rset = root_set();
                const int32_t wrset = word_root_set();
                auto is_trigger_tok = [&](int32_t id) {
                    return !triggers_.tokens.empty() &&
                           std::find(triggers_.tokens.begin(), triggers_.tokens.end(), id) != triggers_.tokens.end();
                };

                size_t min_word_len = SIZE_MAX;
                wc->words.resize(triggers_.words.size());
                for (size_t wi = 0; wi < triggers_.words.size(); ++wi) {
                    const std::string& w = triggers_.words[wi];
                    if (w.empty()) continue;
                    if (w.size() < min_word_len) min_word_len = w.size();
                    Arena::WordCache::WordInfo& info = wc->words[wi];
                    int32_t st = wrset;
                    Utf8 u;
                    if (st != 0 && feed(w, st, u)) {
                        info.after_set = st;
                        info.after_utf8 = u;
                    }
                    info.suffix_node.assign(w.size(), 0u);
                    for (size_t k = 1; k < w.size(); ++k)
                        info.suffix_node[k] = find_trie_node(vocab, std::string_view(w).substr(k));
                }

                // Mask out tokens whose own bytes contain a trigger word and fail the grammar immediately.
                for (size_t id = 0; id < n; ++id) {
                    if (is_trigger_tok((int32_t) id)) continue;
                    const std::string& b = vocab.bytes((int32_t) id);
                    if (b.size() < min_word_len) continue;
                    size_t min_q = std::string::npos;
                    for (const std::string& w : triggers_.words) {
                        if (w.empty() || b.size() < w.size()) continue;
                        const size_t q = b.find(w);
                        if (q != std::string::npos && q < min_q) min_q = q;
                    }
                    if (min_q == std::string::npos) continue;
                    int32_t st = wrset;
                    Utf8 u;
                    if (st == 0 || !feed(std::string_view(b).substr(min_q), st, u))
                        wc->base_mask[id >> 5] &= ~(1u << (unsigned) (id & 31u));
                }

                for (int32_t t : triggers_.tokens) {
                    if (t < 0 || (size_t) t >= n) continue;
                    int32_t st = rset;
                    Utf8 u;
                    const bool ok = advance(st, u, vocab.bytes(t), t);
                    wc->token_checks.push_back({t, ok});
                    const uint32_t bit = 1u << (unsigned) ((uint32_t) t & 31u);
                    if (ok) wc->base_mask[(size_t) t >> 5] |= bit;
                    else wc->base_mask[(size_t) t >> 5] &= ~bit;
                }

                // Vocab omits end_ids from its trie, so track any end_id with non-empty text for boundary checks.
                for (int32_t e : vocab.end_ids()) {
                    if (e < 0 || (size_t) e >= n || is_trigger_tok(e)) continue;
                    if (!vocab.bytes(e).empty()) wc->non_empty_end_ids.push_back(e);
                }
            }

            // Collect active boundary overlaps where a suffix of tail_ matches a proper prefix of a trigger word.
            struct Overlap {
                size_t p;
                uint32_t sub_root;
                int32_t after_set;
                Utf8 after_utf8;
            };
            Overlap stack_ov[16];
            size_t n_ov = 0;
            std::vector<Overlap> heap_ov;
            const size_t prev_tail = tail_.size();
            bool has_any_boundary = false;
            if (prev_tail > 0) {
                for (size_t wi = 0; wi < triggers_.words.size(); ++wi) {
                    const std::string& w = triggers_.words[wi];
                    if (w.size() <= 1) continue;
                    const size_t max_k = (std::min)(prev_tail, w.size() - 1);
                    const Arena::WordCache::WordInfo& info = wc->words[wi];
                    for (size_t k = 1; k <= max_k; ++k) {
                        if (tail_.compare(prev_tail - k, k, w, 0, k) != 0) continue;
                        has_any_boundary = true;
                        const uint32_t sub_root = info.suffix_node[k];
                        if (sub_root == 0) continue;
                        const Overlap ov{prev_tail - k, sub_root, info.after_set, info.after_utf8};
                        if (n_ov < 16) {
                            stack_ov[n_ov++] = ov;
                        } else {
                            if (heap_ov.empty()) heap_ov.assign(stack_ov, stack_ov + 16);
                            heap_ov.push_back(ov);
                            ++n_ov;
                        }
                    }
                }
            }

            const bool need_end_check = has_any_boundary && !wc->non_empty_end_ids.empty();
            if (n_ov == 0 && !need_end_check) {
                if (use_cache) return wc->base_mask.data();
                scratch = wc->base_mask;
                return scratch.data();
            }

            scratch = wc->base_mask;
            if (n_ov > 0) {
                Overlap* ovs = heap_ov.empty() ? stack_ov : heap_ov.data();
                if (n_ov > 1) {
                    std::sort(ovs, ovs + n_ov, [](const Overlap& x, const Overlap& y) {
                        return x.p != y.p ? x.p < y.p : x.sub_root < y.sub_root;
                    });
                    const Vocab::Node* nodes = vocab.nodes_.data();
                    size_t kept = 0;
                    for (size_t i = 0; i < n_ov; ++i) {
                        bool dominated = false;
                        for (size_t j = 0; j < kept; ++j) {
                            if (ovs[j].sub_root <= ovs[i].sub_root &&
                                ovs[i].sub_root < nodes[ovs[j].sub_root].skip) {
                                dominated = true;
                                break;
                            }
                        }
                        if (!dominated) ovs[kept++] = ovs[i];
                    }
                    n_ov = kept;
                }
                // Walk from largest to smallest trigger start offset so the earliest match wins on nested prefixes.
                for (size_t i = n_ov; i-- > 0;)
                    walk_range<true>(vocab, ovs[i].sub_root, ovs[i].after_set, ovs[i].after_utf8, scratch);
            }

            if (need_end_check) {
                const int32_t wrset = word_root_set();
                std::string buf = tail_;
                for (int32_t id : wc->non_empty_end_ids) {
                    const std::string& b = vocab.bytes(id);
                    buf.resize(prev_tail);
                    buf.append(b.data(), b.size());
                    size_t from = std::string::npos;
                    for (const std::string& w : triggers_.words) {
                        if (w.empty()) continue;
                        const size_t lo = prev_tail >= w.size() ? prev_tail - w.size() + 1 : 0;
                        const size_t p = buf.find(w, lo);
                        if (p != std::string::npos) from = (std::min)(from, p);
                    }
                    if (from == std::string::npos) continue;
                    int32_t st = wrset;
                    Utf8 u;
                    const bool ok = st != 0 && feed(std::string_view(buf).substr(from), st, u);
                    const uint32_t bit = 1u << (unsigned) ((uint32_t) id & 31u);
                    if (ok) scratch[(size_t) id >> 5] |= bit;
                    else scratch[(size_t) id >> 5] &= ~bit;
                }
            }

            for (const Arena::WordCache::TokenCheck& tc : wc->token_checks) {
                const uint32_t bit = 1u << (unsigned) ((uint32_t) tc.id & 31u);
                if (tc.ok) scratch[(size_t) tc.id >> 5] |= bit;
                else scratch[(size_t) tc.id >> 5] &= ~bit;
            }
            return scratch.data();
        }
        scratch.assign(n_words, ~0u);
        if ((n & 31u) != 0u) scratch.back() &= (1u << (unsigned) (n & 31u)) - 1u;
        const int32_t rset = root_set();
        for (int32_t t : triggers_.tokens) {
            if (t < 0 || (size_t) t >= n) continue;
            int32_t st = rset;
            Utf8 u;
            if (!advance(st, u, vocab.bytes(t), t))
                scratch[(size_t) t >> 5] &= ~(1u << ((uint32_t) t & 31u));
        }
        if (!patterns_) return scratch.data();
        std::string buf = tail_;
        const size_t prev_tail = buf.size();
        for (size_t id = 0; id < n; ++id) {
            if (((scratch[id >> 5] >> (unsigned) (id & 31u)) & 1u) == 0u) continue;
            if (!triggers_.tokens.empty() &&
                std::find(triggers_.tokens.begin(), triggers_.tokens.end(), (int32_t) id) != triggers_.tokens.end())
                continue;
            const std::string& b = vocab.bytes((int32_t) id);
            if (b.empty()) continue;
            buf.resize(prev_tail);
            buf.append(b.data(), b.size());
            size_t from = std::string::npos;
            for (const std::string& w : triggers_.words) {
                if (w.empty()) continue;
                const size_t lo = prev_tail >= w.size() ? prev_tail - w.size() + 1 : 0;
                const size_t p = buf.find(w, lo);
                if (p != std::string::npos) from = (std::min)(from, p);
            }
            for (size_t i = 0; i < patterns_->src.size(); ++i) {
                const size_t mb = patterns_->max_bytes[i];
                const size_t lo = mb > 0 && prev_tail >= mb - 1 ? prev_tail - (mb - 1) : 0;
                const size_t p = patterns_->find(i, buf, lo);
                if (p != std::string::npos) {
                    from = (std::min)(from, p);
                    break;
                }
            }
            if (from == std::string::npos) continue;
            int32_t st = rset;
            Utf8 u;
            bool ok = true;
            for (const Piece& pc : pieces_) {
                if (pc.end <= from) continue;
                const size_t beg = (std::max)(pc.begin, from);
                if (!advance(st, u, std::string_view(buf).substr(beg, pc.end - beg), pc.token)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                const size_t beg = (std::max)(prev_tail, from);
                if (!advance(st, u, std::string_view(buf).substr(beg, buf.size() - beg), (int32_t) id)) ok = false;
            }
            if (!ok) scratch[id >> 5] &= ~(1u << (unsigned) (id & 31u));
        }
        return scratch.data();
    }
    Arena& a = *arena_;
    use_cache = use_cache && utf8_.n_remain == 0;
    if (use_cache) {
        for (Arena::MaskEntry& m : a.masks) {
            if (m.vocab == vocab.id() && m.set_id == set_id_) {
                m.used = ++a.tick;
                return m.mask.data();
            }
        }
    }
    std::vector<uint32_t>* target = &scratch;
    if (use_cache) {
        if (a.masks.size() < Arena::kMaskCache) {
            a.masks.push_back({vocab.id(), set_id_, {}, ++a.tick});
            target = &a.masks.back().mask;
        } else {
            auto oldest = std::min_element(a.masks.begin(), a.masks.end(),
                                           [](const Arena::MaskEntry& x, const Arena::MaskEntry& y) { return x.used < y.used; });
            oldest->vocab = vocab.id();
            oldest->set_id = set_id_;
            oldest->used = ++a.tick;
            target = &oldest->mask;
        }
    }
    std::vector<uint32_t>& dst = *target;
    dst.assign(n_words, 0u);
    if (set_id_ != 0) walk(vocab, set_id_, utf8_, dst);
    const bool has_token = utf8_.n_remain == 0 && set_id_ != 0 && a.set_has_token(set_id_);
    if (has_token) {
        for (uint32_t s : a.sets[(size_t) set_id_]) {
            if (s == 0 || !a.is_token(a.nodes[s].elem)) continue;
            const Element& t = a.el(a.nodes[s].elem);
            if (t.type == ElemType::TokenNot) {
                for (size_t id = 0; id < n; ++id) {
                    if (id != t.value && !vocab.bytes((int32_t) id).empty())
                        dst[id >> 5] |= 1u << (unsigned) (id & 31u);
                }
            }
        }
    }
    const bool end_ok = accepting();
    for (int32_t e : vocab.end_ids()) {
        if (e < 0 || (size_t) e >= n) continue;
        const uint32_t bit = 1u << (unsigned) ((uint32_t) e & 31u);
        if (end_ok) dst[(size_t) e >> 5] |= bit;
        else dst[(size_t) e >> 5] &= ~bit;
    }
    if (has_token) {
        for (uint32_t s : a.sets[(size_t) set_id_]) {
            if (s == 0 || !a.is_token(a.nodes[s].elem)) continue;
            const Element& t = a.el(a.nodes[s].elem);
            if (t.type == ElemType::Token && t.value < n)
                dst[(size_t) t.value >> 5] |= 1u << (unsigned) (t.value & 31u);
        }
    }
    return dst.data();
}

}  // namespace basalt::program::grammar
