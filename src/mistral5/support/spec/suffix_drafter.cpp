// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

namespace strata::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

struct Seg {
    int s, e;
    bool num;
};

// a column of numbers that is a polynomial (degree 0..3) of the row: the backward difference table at the last known sample, advanced one sample at a time
struct ColFit {
    bool ok = false;
    int deg = 0;
    int at = -1;   // number index of the sample the table is at
    long long tab[4] = {0, 0, 0, 0};
    long long advance() {
        for (int k = deg - 1; k >= 0; --k) tab[k] += tab[k + 1];
        return tab[0];
    }
};

bool fit_column(const std::vector<long long>& v, ColFit& f) {
    const int t = static_cast<int>(v.size());
    if (t < 3) return false;
    long long lvl[4][8];
    int len[4];
    for (int i = 0; i < t; ++i) lvl[0][i] = v[i];
    len[0] = t;
    for (int k = 1; k < 4; ++k) {
        len[k] = std::max(0, len[k - 1] - 1);
        for (int i = 0; i < len[k]; ++i) lvl[k][i] = lvl[k - 1][i + 1] - lvl[k - 1][i];
    }
    for (int deg = 0; deg < 4; ++deg) {
        const int need = deg == 0 ? 3 : deg + 2;   // samples needed so that the deg-th difference is confirmed twice
        if (t < need || len[deg] < 2) continue;
        bool constant = true;
        for (int i = 1; i < len[deg]; ++i) constant = constant && lvl[deg][i] == lvl[deg][0];
        if (!constant) continue;
        f.ok = true;
        f.deg = deg;
        for (int k = 0; k <= deg; ++k) f.tab[k] = lvl[k][len[k] - 1];
        return true;
    }
    return false;
}
}  // namespace

int numeric_progression_draft(const std::vector<int32_t>& h, int d0, int max_k, int32_t* out) {
    const int n = static_cast<int>(h.size());
    if (d0 < 0 || n < 8 || max_k <= 0) return 0;
    auto isd = [&](int t) { return t >= d0 && t < d0 + 10; };
    const int W = std::min(n, 400);
    std::vector<Seg> segs;
    segs.reserve(96);
    for (int i = n - W; i < n;) {
        const bool d = isd(h[i]);
        int j = i + 1;
        while (j < n && isd(h[j]) == d) ++j;
        segs.push_back({i, j, d});
        i = j;
    }
    if (segs.size() > 1) segs.erase(segs.begin());   // the first one may be cut by the window
    std::vector<int> ns;                             // segment index of every number
    for (size_t k = 0; k < segs.size(); ++k)
        if (segs[k].num) ns.push_back(static_cast<int>(k));
    const int m = static_cast<int>(ns.size());
    if (m < 4) return 0;
    const bool ends_num = segs.back().num;
    const int kn = ends_num ? m - 1 : m;   // complete numbers: 0 .. kn-1
    std::vector<long long> val(kn, -1);
    for (int i = 0; i < kn; ++i) {
        const Seg& g = segs[ns[i]];
        if (g.e - g.s > 12) continue;
        long long x = 0;
        for (int j = g.s; j < g.e; ++j) x = x * 10 + (h[j] - d0);
        val[i] = x;
    }
    // separator after number i (a full one for i <= m-2): the segment that follows it
    auto sep_len = [&](int i) { const Seg& g = segs[ns[i] + 1]; return g.e - g.s; };
    auto sep_tok = [&](int i, int j) { return h[segs[ns[i] + 1].s + j]; };
    auto sep_eq = [&](int a, int b) {
        if (sep_len(a) != sep_len(b)) return false;
        for (int j = 0; j < sep_len(a); ++j)
            if (sep_tok(a, j) != sep_tok(b, j)) return false;
        return true;
    };
    for (int p = 1; p <= 8; ++p) {
        if (m < 3 * p + 1) break;
        bool same = true;
        for (int i = m - 1 - 2 * p; i <= m - 2 && same; ++i) same = sep_eq(i, i - p);
        if (!same) continue;
        auto tsep = [&](int c) {   // number index whose separator is the template of column c
            int j = m - 2;
            while (j >= 0 && j % p != c) --j;
            return j;
        };
        ColFit fits[8];
        bool fitted[8] = {false, false, false, false, false, false, false, false};
        int pad_width[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int c = 0; c < p; ++c) {
            std::vector<long long> v;
            int last = -1;
            int col_w = -1;
            bool same_w = true;
            bool has_lz = false;
            for (int i = kn - 1; i >= 0 && static_cast<int>(v.size()) < 6; --i)
                if (i % p == c) {
                    if (val[i] < 0) { v.clear(); break; }
                    if (last < 0) last = i;
                    const Seg& g = segs[ns[i]];
                    const int w = g.e - g.s;
                    if (col_w < 0) col_w = w;
                    else if (w != col_w) same_w = false;
                    if (w > 1 && h[g.s] == d0) has_lz = true;
                    v.push_back(val[i]);
                }
            std::reverse(v.begin(), v.end());
            if (last >= 0 && fit_column(v, fits[c])) {
                fits[c].at = last;
                fitted[c] = true;
                if (same_w && has_lz && col_w >= 2) pad_width[c] = col_w;
            }
        }
        auto fmt_num = [&](int c, long long x) -> std::string {
            std::string d = std::to_string(x);
            if (pad_width[c] > static_cast<int>(d.size())) {
                d.insert(d.begin(), static_cast<size_t>(pad_width[c] - static_cast<int>(d.size())), '0');
            }
            return d;
        };
        auto number_at = [&](int idx, long long& x) {   // the predicted value of number idx (idx >= kn), advancing its column's table
            const int c = idx % p;
            if (!fitted[c]) return false;
            ColFit& f = fits[c];
            while (f.at < idx) { x = f.advance(); f.at += p; }
            return x >= 0;
        };
        std::vector<int32_t> toks;
        int idx = m - 1;
        if (ends_num) {
            long long x = 0;
            if (!number_at(idx, x)) continue;
            const std::string d = fmt_num(idx % p, x);
            const Seg& g = segs.back();
            const int lp = g.e - g.s;
            if (static_cast<int>(d.size()) < lp) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) pre = (d[j] - '0') == h[g.s + j] - d0;
            if (!pre) continue;
            for (size_t j = lp; j < d.size(); ++j) toks.push_back(d0 + (d[j] - '0'));
            const int t = tsep(idx % p);
            if (t < 0) continue;
            for (int j = 0; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        } else {
            const int t = tsep(idx % p);
            if (t < 0) continue;
            const Seg& g = segs.back();   // the partial separator after number m-1
            const int lp = g.e - g.s;
            if (lp > sep_len(t)) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) pre = h[g.s + j] == sep_tok(t, j);
            if (!pre) continue;
            for (int j = lp; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        }
        while (static_cast<int>(toks.size()) < max_k) {
            ++idx;
            long long x = 0;
            if (!number_at(idx, x)) break;
            const std::string d = fmt_num(idx % p, x);
            for (char ch : d) toks.push_back(d0 + (ch - '0'));
            const int t = tsep(idx % p);
            if (t < 0) break;
            for (int j = 0; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        }
        const int k = std::min<int>(max_k, static_cast<int>(toks.size()));
        if (k <= 0) continue;
        for (int i = 0; i < k; ++i) out[i] = toks[i];
        return k;
    }
    return 0;
}

namespace {

constexpr int32_t kShadowSentinel = std::numeric_limits<int32_t>::max();
constexpr size_t kShadowMaxPromptTokens = 32768;
constexpr size_t kShadowV3MaxChunks = 4;        // up to 128K prompt tokens lazily reverse-chunked in 32K slices
constexpr size_t kShadowChunkOverlap = 64;      // overlap across chunk seams so boundary matches never break
constexpr size_t kShadowMaxReplyTokens = 16384; // cap <think>/reply shadow slice for bounded RAM

// Parse a line-number prefix at the start of a line: optional <=8 spaces, 1..7 decimal digits (no multi-digit
// leading zero), then one of '\t' (1), UTF-8 '→' \xE2\x86\x92 (2), '|' (3), or ':' (4, not followed by a digit).
bool parse_line_num_prefix(const char* s, size_t len, int64_t& num_out, int& delim_out,
                           size_t& body_off_out, bool& space_after_out) {
    size_t i = 0;
    while (i < len && i < 8 && s[i] == ' ') ++i;
    const size_t d0 = i;
    while (i < len && i - d0 < 7 && s[i] >= '0' && s[i] <= '9') ++i;
    if (i == d0) return false;
    if (i - d0 > 1 && s[d0] == '0') return false;   // reject 01:23 timestamps / zero-padded literals
    int64_t val = 0;
    for (size_t k = d0; k < i; ++k) val = val * 10 + (s[k] - '0');
    if (val < 1 || i >= len) return false;
    space_after_out = false;
    const uint8_t c0 = (uint8_t) s[i];
    if (c0 == '\t') {
        num_out = val; delim_out = 1; body_off_out = i + 1;
        return true;
    }
    if (c0 == 0xE2u && i + 2 < len && (uint8_t) s[i + 1] == 0x86u && (uint8_t) s[i + 2] == 0x92u) {
        num_out = val; delim_out = 2; body_off_out = i + 3;
        return true;
    }
    if (c0 == '|') {
        num_out = val; delim_out = 3; body_off_out = i + 1;
        space_after_out = (body_off_out < len && s[body_off_out] == ' ');
        return true;
    }
    if (c0 == ':') {
        if (i + 1 < len && s[i + 1] >= '0' && s[i + 1] <= '9') return false;   // reject 12:34 timestamps
        num_out = val; delim_out = 4; body_off_out = i + 1;
        space_after_out = (body_off_out < len && s[body_off_out] == ' ');
        return true;
    }
    return false;
}

bool line_has_code_payload(const char* s, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        const unsigned char c = (unsigned char) s[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c >= '0' && c <= '9') continue;
        return true;
    }
    return false;
}

// Inverse of GPT-2 bytes_to_unicode() (matching PackBpeCodec): returns raw byte 0..255 or -1.
inline int gpt2_cp_to_byte(uint32_t cp) {
    if ((cp >= 0xA1u && cp <= 0xACu) || (cp >= 0xAEu && cp <= 0xFFu)) return (int) cp;
    if (cp >= 256u && cp <= 288u) return (int) (cp - 256u);           // 0x00..0x20
    if (cp >= 289u && cp <= 322u) return (int) (0x7Fu + (cp - 289u)); // 0x7F..0xA0
    if (cp == 323u) return 0xAD;
    return -1;
}

// Zero-alloc GPT-2 / UTF-8 streaming line-number detector over prompt token pieces (0 decode/encode calls).
struct LineNumPieceScanner {
    char line_buf[128]{};
    size_t line_len = 0;
    bool line_has_payload = false;
    bool has_prev = false;
    int64_t prev_num = 0;
    int prev_delim = 0;
    int run_len = 0;
    int run_payload_lines = 0;
    bool found = false;

    void flush_line() {
        if (found) return;
        int64_t num = 0;
        int delim = 0;
        size_t boff = 0;
        bool sp = false;
        if (parse_line_num_prefix(line_buf, line_len, num, delim, boff, sp)) {
            const size_t content_off = boff + (sp ? 1u : 0u);
            const bool payload = line_has_payload || (content_off < line_len && line_has_code_payload(line_buf + content_off, line_len - content_off));
            if (has_prev && delim == prev_delim && num == prev_num + 1) {
                ++run_len;
                if (payload) ++run_payload_lines;
            } else {
                run_len = 1;
                run_payload_lines = payload ? 1 : 0;
            }
            has_prev = true;
            prev_num = num;
            prev_delim = delim;
            if (run_len >= 5 && run_payload_lines >= 2) found = true;
        } else {
            has_prev = false;
            run_len = 0;
            run_payload_lines = 0;
        }
        line_len = 0;
        line_has_payload = false;
    }

    void push_byte(char c) {
        if (found) return;
        if (c == '\n') { flush_line(); return; }
        if (c == '\r') return;
        if (line_len < sizeof(line_buf)) {
            line_buf[line_len++] = c;
        } else if (!line_has_payload) {
            const unsigned char uc = (unsigned char) c;
            if (uc != ' ' && uc != '\t' && !(uc >= '0' && uc <= '9')) line_has_payload = true;
        }
    }

    void feed_piece(const char* data, size_t len) {
        if (found || data == nullptr || len == 0) return;
        for (size_t i = 0; i < len && !found; ++i) {
            const uint8_t b0 = (uint8_t) data[i];
            if ((b0 & 0xE0u) == 0xC0u && i + 1 < len) {
                const uint8_t b1 = (uint8_t) data[i + 1];
                if ((b1 & 0xC0u) == 0x80u) {
                    const uint32_t cp = ((uint32_t) (b0 & 0x1Fu) << 6) | (uint32_t) (b1 & 0x3Fu);
                    const int byte = gpt2_cp_to_byte(cp);
                    if (byte >= 0) {
                        push_byte((char) byte);
                        ++i;
                        continue;
                    }
                }
            }
            push_byte((char) b0);
        }
    }
};

struct ThinkCueState {
    bool saw_close = false;
    char tail[8]{};
    int tail_len = 0;

    void reset() { saw_close = false; tail_len = 0; }

    void push_byte(char c) {
        if (tail_len == 8) {
            for (int i = 0; i < 7; ++i) tail[i] = tail[i + 1];
            tail[7] = c;
        } else {
            tail[tail_len++] = c;
        }
        if (tail_len == 8 && std::memcmp(tail, "</think>", 8) == 0) saw_close = true;
    }

    void feed_piece(const char* data, size_t len) {
        if (data == nullptr || len == 0) return;
        for (size_t i = 0; i < len; ++i) {
            const uint8_t b0 = (uint8_t) data[i];
            if (b0 == 0xC4u && i + 1 < len) {
                const uint8_t b1 = (uint8_t) data[i + 1];
                if (b1 == 0xA0u) { push_byte(' '); ++i; continue; }
                if (b1 == 0x8Au) { push_byte('\n'); ++i; continue; }
                if (b1 == 0x89u) { push_byte('\t'); ++i; continue; }
                if (b1 == 0x8Du) { push_byte('\r'); ++i; continue; }
            }
            push_byte((char) b0);
        }
    }
};

std::string prefix_lines(const std::string& raw, char prefix) {
    if (raw.empty()) return {};
    std::string out;
    out.reserve(raw.size() + raw.size() / 16 + 10);
    out.push_back('\n');
    out.push_back(prefix);
    for (size_t i = 0; i < raw.size(); ++i) {
        const char c = raw[i];
        out.push_back(c);
        if (c == '\n' && i + 1 < raw.size()) out.push_back(prefix);
    }
    return out;
}

// Compact linear-time Suffix Automaton over a shadow token sequence.
class ShadowSam {
public:
    struct Match {
        int len = 0;
        size_t cont_pos = 0;
    };

    void clear() {
        tokens_.clear();
        states_.clear();
        edges_.clear();
        edge_mask_ = 0;
    }

    bool empty() const { return tokens_.empty() || states_.empty(); }

    void build(std::vector<int32_t> tokens, bool prefer_long_cont = false) {
        clear();
        if (tokens.size() < 2) return;
        tokens_ = std::move(tokens);
        const size_t N = tokens_.size();

        std::vector<uint8_t> cont_rem;
        if (prefer_long_cont) {
            cont_rem.assign(N, 0u);
            for (size_t i = N - 1; i-- > 0;) {
                cont_rem[i] = (tokens_[i + 1] == kShadowSentinel)
                    ? 0u : (uint8_t) std::min<unsigned>(64u, (unsigned) cont_rem[i + 1] + 1u);
            }
        }

        states_.reserve(N * 2 + 1);
        states_.push_back(State{});
        size_t ecap = 16;
        while (ecap < N * 6 + 16) ecap <<= 1;
        edges_.assign(ecap, Edge{});
        edge_mask_ = ecap - 1;

        int32_t last = 0;
        for (size_t p = 0; p < N; ++p) {
            const int32_t tok = tokens_[p];
            const int32_t cur = (int32_t) states_.size();
            State st;
            st.len = states_[(size_t) last].len + 1;
            if (p + 1 < N && tokens_[p + 1] != kShadowSentinel) {
                st.last_valid_pos = (uint32_t) p;
                st.cont_rem = prefer_long_cont ? cont_rem[p] : 1u;
                st.has_valid = true;
            }
            states_.push_back(st);

            int32_t v = last;
            while (v >= 0 && find_edge(v, tok) < 0) {
                set_edge(v, tok, cur);
                v = states_[(size_t) v].link;
            }
            if (v < 0) {
                states_[(size_t) cur].link = 0;
            } else {
                const int32_t q = find_edge(v, tok);
                if (states_[(size_t) v].len + 1 == states_[(size_t) q].len) {
                    states_[(size_t) cur].link = q;
                } else {
                    const int32_t clone = (int32_t) states_.size();
                    State cst;
                    cst.len = states_[(size_t) v].len + 1;
                    cst.link = states_[(size_t) q].link;
                    states_.push_back(cst);
                    // Copy outgoing edges of q to clone by scanning q's adjacency list.
                    for (int32_t e = states_[(size_t) q].head_edge; e >= 0; e = edges_[(size_t) e].next_from_state) {
                        set_edge(clone, edges_[(size_t) e].tok, edges_[(size_t) e].next);
                    }
                    while (v >= 0 && find_edge(v, tok) == q) {
                        set_edge(v, tok, clone);
                        v = states_[(size_t) v].link;
                    }
                    states_[(size_t) q].link = clone;
                    states_[(size_t) cur].link = clone;
                }
            }
            last = cur;
        }

        // O(N) counting sort by descending len to propagate best valid continuation position up suffix links.
        std::vector<int32_t> cnt(N + 1, 0);
        for (const State& s : states_) ++cnt[(size_t) s.len];
        for (size_t i = 1; i <= N; ++i) cnt[i] += cnt[i - 1];
        std::vector<int32_t> order(states_.size());
        for (int32_t i = (int32_t) states_.size() - 1; i >= 0; --i) {
            order[(size_t) (--cnt[(size_t) states_[(size_t) i].len])] = i;
        }
        for (int32_t idx = (int32_t) order.size() - 1; idx >= 0; --idx) {
            const int32_t u = order[(size_t) idx];
            const State& su = states_[(size_t) u];
            if (su.has_valid && su.link >= 0) {
                State& sp = states_[(size_t) su.link];
                const bool take = !sp.has_valid ||
                    (prefer_long_cont
                         ? (su.cont_rem > sp.cont_rem || (su.cont_rem == sp.cont_rem && su.last_valid_pos > sp.last_valid_pos))
                         : (su.last_valid_pos > sp.last_valid_pos));
                if (take) {
                    sp.last_valid_pos = su.last_valid_pos;
                    sp.cont_rem = su.cont_rem;
                    sp.has_valid = true;
                }
            }
        }
    }

    Match match(const std::vector<int32_t>& hist, int min_match, int max_match) const {
        if (empty() || hist.empty() || max_match <= 0) return {};
        const size_t total = hist.size();
        const size_t L = std::min<size_t>(total, (size_t) max_match);
        int32_t v = 0;
        int cur_len = 0;
        for (size_t i = total - L; i < total; ++i) {
            const int32_t tok = hist[i];
            int32_t nx = find_edge(v, tok);
            while (v >= 0 && nx < 0) {
                v = states_[(size_t) v].link;
                cur_len = (v >= 0) ? states_[(size_t) v].len : 0;
                nx = (v >= 0) ? find_edge(v, tok) : -1;
            }
            if (v < 0) {
                v = 0;
                cur_len = 0;
            } else {
                v = nx;
                ++cur_len;
            }
        }
        while (v > 0 && !states_[(size_t) v].has_valid) {
            v = states_[(size_t) v].link;
            cur_len = (v >= 0) ? states_[(size_t) v].len : 0;
        }
        if (v > 0 && states_[(size_t) v].has_valid && cur_len >= min_match) {
            const size_t cont = (size_t) states_[(size_t) v].last_valid_pos + 1;
            if (cont < tokens_.size() && tokens_[cont] != kShadowSentinel) {
                return {cur_len, cont};
            }
        }
        return {};
    }

    int emit(size_t cont_pos, int max_k, int32_t* out) const {
        int k = 0;
        const size_t N = tokens_.size();
        for (size_t p = cont_pos; p < N && k < max_k; ++p) {
            if (tokens_[p] == kShadowSentinel) break;
            out[k++] = tokens_[p];
        }
        return k;
    }

private:
    struct State {
        int32_t link = -1;
        int32_t len = 0;
        int32_t head_edge = -1;
        uint32_t last_valid_pos = 0;
        bool has_valid = false;
        uint8_t cont_rem = 0;
    };
    struct Edge {
        int32_t state = -1;
        int32_t tok = 0;
        int32_t next = -1;
        int32_t next_from_state = -1;
    };

    static uint64_t edge_key(int32_t st, int32_t tok) {
        return ((uint64_t) (uint32_t) st << 32) | (uint32_t) tok;
    }

    int32_t find_edge(int32_t st, int32_t tok) const {
        const uint64_t k = edge_key(st, tok);
        size_t idx = (size_t) mix(k) & edge_mask_;
        while (edges_[idx].state >= 0) {
            if (edges_[idx].state == st && edges_[idx].tok == tok) return edges_[idx].next;
            idx = (idx + 1) & edge_mask_;
        }
        return -1;
    }

    void set_edge(int32_t st, int32_t tok, int32_t target) {
        const uint64_t k = edge_key(st, tok);
        size_t idx = (size_t) mix(k) & edge_mask_;
        while (edges_[idx].state >= 0) {
            if (edges_[idx].state == st && edges_[idx].tok == tok) {
                edges_[idx].next = target;
                return;
            }
            idx = (idx + 1) & edge_mask_;
        }
        edges_[idx].state = st;
        edges_[idx].tok = tok;
        edges_[idx].next = target;
        edges_[idx].next_from_state = states_[(size_t) st].head_edge;
        states_[(size_t) st].head_edge = (int32_t) idx;
    }

    std::vector<int32_t> tokens_;
    std::vector<State> states_;
    std::vector<Edge> edges_;
    size_t edge_mask_ = 0;
};

struct SilenceTracker {
    static constexpr int kWindow = 8;
    static constexpr int kSilentRounds = 16;
    std::array<uint8_t, kWindow> ring{};
    std::array<uint16_t, kWindow> prop_ring{};
    std::array<uint16_t, kWindow> acc_ring{};
    int count = 0;
    int pos = 0;
    int silent_for = 0;

    void reset() { ring.fill(0); prop_ring.fill(0); acc_ring.fill(0); count = 0; pos = 0; silent_for = 0; }

    bool is_silenced() const { return silent_for > 0; }

    bool check_and_tick() {
        if (silent_for > 0) {
            --silent_for;
            return true;
        }
        return false;
    }

    void observe(int proposed, int accepted, bool yield_mode = false) {
        if (proposed <= 0) return;
        const int acc_clamped = std::clamp(accepted, 0, proposed);
        ring[(size_t) pos] = acc_clamped > 0 ? 1u : 0u;
        prop_ring[(size_t) pos] = (uint16_t) std::min(proposed, 65535);
        acc_ring[(size_t) pos] = (uint16_t) std::min(acc_clamped, 65535);
        pos = (pos + 1) % kWindow;
        if (count < kWindow) ++count;
        if (count == kWindow) {
            bool silence = false;
            if (!yield_mode) {
                int hits = 0;
                for (uint8_t h : ring) hits += (int) h;
                silence = (hits == 0);
            } else {
                int sum_prop = 0, sum_acc = 0;
                for (int i = 0; i < kWindow; ++i) {
                    sum_prop += (int) prop_ring[(size_t) i];
                    sum_acc += (int) acc_ring[(size_t) i];
                }
                // Yield < 0.25 AND mean accepted < 2.0 (closes the 1-token boilerplate loophole)
                silence = (sum_prop > 0 && sum_acc * 4 < sum_prop && sum_acc < 2 * kWindow);
            }
            if (silence) {
                silent_for = kSilentRounds;
                ring.fill(0);
                prop_ring.fill(0);
                acc_ring.fill(0);
                count = 0;
                pos = 0;
            }
        }
    }
};

struct JsonCueState {
    bool triggered = false;
    bool saw_json_struct = false;
    bool prev_backslash = false;
    bool pending_bs_n = false;
    int esc_quote_count = 0;
    char tail[4]{};
    int tail_len = 0;

    void reset() {
        triggered = false;
        saw_json_struct = false;
        prev_backslash = false;
        pending_bs_n = false;
        esc_quote_count = 0;
        tail_len = 0;
    }

    void push_byte(char c, bool struct_only) {
        if (triggered) return;
        if (tail_len == 4) {
            tail[0] = tail[1]; tail[1] = tail[2]; tail[2] = tail[3];
            tail[3] = c;
        } else {
            tail[tail_len++] = c;
        }
        // Detect JSON string-value framing: {" or [" or ":" or ": " (strictly immune to prose ": $..." or LaTeX).
        if (!saw_json_struct) {
            if (tail_len >= 2) {
                const char a = tail[tail_len - 2], b = tail[tail_len - 1];
                if ((a == '{' || a == '[') && b == '"') saw_json_struct = true;
            }
            if (tail_len >= 3) {
                const char a = tail[tail_len - 3], b = tail[tail_len - 2], d = tail[tail_len - 1];
                if (a == '"' && b == ':' && d == '"') saw_json_struct = true;
            }
            if (tail_len == 4) {
                if (tail[0] == '"' && tail[1] == ':' && (tail[2] == ' ' || tail[2] == '\t') && tail[3] == '"') {
                    saw_json_struct = true;
                }
            }
        }
        if (struct_only) return;

        if (pending_bs_n) {
            pending_bs_n = false;
            // Without JSON framing, reject LaTeX macros (\nabla, \neq, \nu, \not, \norm, \newline, \neg, \ni, ...).
            if (!(c >= 'a' && c <= 'z')) {
                triggered = true;
                return;
            }
        }
        if (prev_backslash) {
            // Reset unconditionally so double-backslash (e.g. LaTeX \\ line breaks or JSON \\n) never leaks.
            prev_backslash = false;
            if (c == 'n') {
                if (saw_json_struct) { triggered = true; return; }
                pending_bs_n = true;
                return;
            }
            if (c == '"') {
                if (saw_json_struct || ++esc_quote_count >= 2) { triggered = true; return; }
                return;
            }
        } else if (c == '\\') {
            prev_backslash = true;
        }
    }

    // Feeds raw UTF-8 or GPT-2 byte-level piece (converting GPT-2 Ġ=\xC4\xA0 -> ' ', Ċ=\xC4\x8A -> '\n', ĉ=\xC4\x89 -> '\t', č=\xC4\x8D -> '\r').
    void feed_piece(const char* data, size_t len, bool struct_only = false) {
        if (triggered || data == nullptr || len == 0) return;
        for (size_t i = 0; i < len && !triggered; ++i) {
            const uint8_t b0 = (uint8_t) data[i];
            if (b0 == 0xC4u && i + 1 < len) {
                const uint8_t b1 = (uint8_t) data[i + 1];
                if (b1 == 0xA0u) { push_byte(' ', struct_only); ++i; continue; }
                if (b1 == 0x8Au) { push_byte('\n', struct_only); ++i; continue; }
                if (b1 == 0x89u) { push_byte('\t', struct_only); ++i; continue; }
                if (b1 == 0x8Du) { push_byte('\r', struct_only); ++i; continue; }
            }
            push_byte((char) b0, struct_only);
        }
    }
};

struct DiffCueState {
    static constexpr uint32_t kPairWindowBytes = 256;
    bool triggered = false;
    bool saw_hdr_minus = false;
    bool saw_hdr_plus = false;
    uint32_t bytes_seen = 0;
    uint32_t last_minus_byte = 0;
    uint32_t last_plus_byte = 0;
    bool has_minus = false;
    bool has_plus = false;
    char tail[4]{};
    int tail_len = 0;

    void reset() {
        triggered = false;
        saw_hdr_minus = false;
        saw_hdr_plus = false;
        bytes_seen = 0;
        last_minus_byte = 0;
        last_plus_byte = 0;
        has_minus = false;
        has_plus = false;
        tail_len = 0;
    }

    void push_byte(char c) {
        if (triggered) return;
        ++bytes_seen;
        if (tail_len == 4) {
            tail[0] = tail[1]; tail[1] = tail[2]; tail[2] = tail[3];
            tail[3] = c;
        } else {
            tail[tail_len++] = c;
        }
        if (tail_len >= 3) {
            const char a = tail[tail_len - 3], b = tail[tail_len - 2], d = tail[tail_len - 1];
            // Require a real diff line prefix (\n- / \n+ not part of Markdown --- horizontal rules or +++ headers).
            if (a == '\n' && b == '-' && d != '-') { last_minus_byte = bytes_seen - 1; has_minus = true; }
            if (a == '\n' && b == '+' && d != '+') { last_plus_byte = bytes_seen - 1; has_plus = true; }
        }
        if (tail_len == 4) {
            // Standard unified diff hunk header ("@@ -") or file headers ("--- " + "+++ ").
            if (tail[0] == '@' && tail[1] == '@' && tail[2] == ' ' && tail[3] == '-') { triggered = true; return; }
            if (tail[0] == '-' && tail[1] == '-' && tail[2] == '-' && tail[3] == ' ') saw_hdr_minus = true;
            if (tail[0] == '+' && tail[1] == '+' && tail[2] == '+' && tail[3] == ' ') saw_hdr_plus = true;
        }
        if (saw_hdr_minus && saw_hdr_plus) {
            triggered = true;
            return;
        }
        if (has_minus && has_plus) {
            const uint32_t dist = (last_minus_byte > last_plus_byte)
                ? (last_minus_byte - last_plus_byte) : (last_plus_byte - last_minus_byte);
            if (dist <= kPairWindowBytes) triggered = true;
        }
    }

    // Feeds raw UTF-8 or GPT-2 byte-level piece (converting GPT-2 Ġ=\xC4\xA0 -> ' ', Ċ=\xC4\x8A -> '\n', ĉ=\xC4\x89 -> '\t', č=\xC4\x8D -> '\r').
    void feed_piece(const char* data, size_t len) {
        if (triggered || data == nullptr || len == 0) return;
        for (size_t i = 0; i < len && !triggered; ++i) {
            const uint8_t b0 = (uint8_t) data[i];
            if (b0 == 0xC4u && i + 1 < len) {
                const uint8_t b1 = (uint8_t) data[i + 1];
                if (b1 == 0xA0u) { push_byte(' '); ++i; continue; }
                if (b1 == 0x8Au) { push_byte('\n'); ++i; continue; }
                if (b1 == 0x89u) { push_byte('\t'); ++i; continue; }
                if (b1 == 0x8Du) { push_byte('\r'); ++i; continue; }
            }
            push_byte((char) b0);
        }
    }
};

}  // namespace


std::string shadow_json_escape(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() + raw.size() / 8 + 16);
    static const char kHex[] = "0123456789abcdef";
    for (unsigned char c : raw) {
        switch (c) {
        case '"': out.append("\\\""); break;
        case '\\': out.append("\\\\"); break;
        case '\n': out.append("\\n"); break;
        case '\r': out.append("\\r"); break;
        case '\t': out.append("\\t"); break;
        default:
            if (c < 0x20u) {
                out.append("\\u00");
                out.push_back(kHex[(c >> 4) & 0xFu]);
                out.push_back(kHex[c & 0xFu]);
            } else {
                out.push_back((char) c);
            }
            break;
        }
    }
    return out;
}

bool shadow_strip_line_numbers(const std::string& raw, std::string& out) {
    out.clear();
    if (raw.empty()) return false;
    struct LineInfo {
        size_t s = 0, e = 0;        // [s, e) including trailing \r\n or \n
        size_t body_off = 0;        // offset within line after delimiter
        int64_t num = 0;
        int delim = 0;
        bool valid = false;
        bool space_after = false;
        bool has_payload = false;
    };
    std::vector<LineInfo> lines;
    lines.reserve(64);
    for (size_t i = 0; i < raw.size();) {
        size_t j = i;
        while (j < raw.size() && raw[j] != '\n') ++j;
        const size_t e_no_nl = (j > i && raw[j - 1] == '\r') ? (j - 1) : j;
        const size_t next = (j < raw.size()) ? (j + 1) : j;
        LineInfo li;
        li.s = i;
        li.e = next;
        if (parse_line_num_prefix(raw.data() + i, e_no_nl - i, li.num, li.delim, li.body_off, li.space_after)) {
            li.valid = true;
            const size_t c_off = li.body_off + (li.space_after ? 1u : 0u);
            if (i + c_off < e_no_nl) {
                li.has_payload = line_has_code_payload(raw.data() + i + c_off, e_no_nl - (i + c_off));
            }
        }
        lines.push_back(li);
        i = next;
    }
    bool any = false;
    for (size_t i = 0; i < lines.size();) {
        if (!lines[i].valid) { ++i; continue; }
        size_t j = i + 1;
        while (j < lines.size() && lines[j].valid &&
               lines[j].delim == lines[j - 1].delim && lines[j].num == lines[j - 1].num + 1) {
            ++j;
        }
        const size_t rlen = j - i;
        if (rlen >= 5) {
            int payload_n = 0;
            bool all_space_after = (lines[i].delim == 3 || lines[i].delim == 4);
            for (size_t k = i; k < j; ++k) {
                if (lines[k].has_payload) ++payload_n;
                const size_t line_end_no_nl = (lines[k].e > lines[k].s && raw[lines[k].e - 1] == '\n')
                    ? ((lines[k].e - 1 > lines[k].s && raw[lines[k].e - 2] == '\r') ? lines[k].e - 2 : lines[k].e - 1)
                    : lines[k].e;
                // Only require trailing space on lines that actually have content after the delimiter
                if (lines[k].s + lines[k].body_off < line_end_no_nl && !lines[k].space_after) {
                    all_space_after = false;
                }
            }
            if (payload_n >= 2) {
                if (any) out.push_back('\n');
                for (size_t k = i; k < j; ++k) {
                    const size_t strip_n = lines[k].body_off + (all_space_after && lines[k].space_after ? 1u : 0u);
                    const size_t from = std::min(lines[k].s + strip_n, lines[k].e);
                    out.append(raw.data() + from, lines[k].e - from);
                }
                any = true;
            }
        }
        i = j;
    }
    return any && !out.empty();
}

struct SuffixDrafter::ShadowState {
    ShadowCodec codec{};
    size_t prompt_len = 0;
    size_t cue_scanned = 0;
    bool prompt_tail_checked = false;

    JsonCueState json_cue;
    DiffCueState diff_cue;
    ThinkCueState think_cue;
    size_t json_cue_pos = 0;
    size_t diff_cue_pos = 0;
    size_t think_close_pos = 0;

    SilenceTracker json_silence;
    SilenceTracker diff_silence;
    SilenceTracker line_silence;

    struct ChunkData {
        bool decoded = false;
        bool line_checked = false;
        bool line_found = false;
        bool json_built = false;
        bool diff_built = false;
        bool line_built = false;
        std::string raw;
        std::string stripped;
        ShadowSam json_sam;
        ShadowSam diff_sam;
        ShadowSam line_sam;

        void clear() {
            decoded = false;
            line_checked = false;
            line_found = false;
            json_built = false;
            diff_built = false;
            line_built = false;
            raw.clear();
            stripped.clear();
            json_sam.clear();
            diff_sam.clear();
            line_sam.clear();
        }
    };
    std::array<ChunkData, kShadowV3MaxChunks> chunks{};

    size_t json_reply_indexed_to = 0;
    size_t diff_reply_indexed_to = 0;
    ShadowSam reply_json_sam;
    ShadowSam reply_diff_sam;

    void reset_session() {
        prompt_len = 0;
        cue_scanned = 0;
        prompt_tail_checked = false;
        json_cue.reset();
        diff_cue.reset();
        think_cue.reset();
        json_cue_pos = 0;
        diff_cue_pos = 0;
        think_close_pos = 0;
        json_silence.reset();
        diff_silence.reset();
        line_silence.reset();
        for (auto& ch : chunks) ch.clear();
        json_reply_indexed_to = 0;
        diff_reply_indexed_to = 0;
        reply_json_sam.clear();
        reply_diff_sam.clear();
    }

    size_t num_chunks(size_t n_avail, bool v3) const {
        if (n_avail == 0) return 0;
        if (!v3) return 1;
        const size_t need = (n_avail + kShadowMaxPromptTokens - 1) / kShadowMaxPromptTokens;
        return std::min<size_t>(kShadowV3MaxChunks, std::max<size_t>(1, need));
    }

    bool chunk_bounds(size_t n_avail, size_t c, size_t& lo, size_t& hi) const {
        if (n_avail == 0 || c >= kShadowV3MaxChunks) return false;
        const size_t back = c * kShadowMaxPromptTokens;
        if (back >= n_avail) return false;
        const size_t base_hi = n_avail - back;
        hi = (c == 0) ? n_avail : std::min(n_avail, base_hi + kShadowChunkOverlap);
        lo = (base_hi > kShadowMaxPromptTokens) ? (base_hi - kShadowMaxPromptTokens) : 0;
        return hi > lo;
    }

    bool ensure_chunk_decoded(const std::vector<int32_t>& hist, size_t c, bool v3) {
        ChunkData& ch = chunks[c];
        if (ch.decoded) return !ch.raw.empty();
        ch.decoded = true;
        if (codec.decode == nullptr || prompt_len == 0) return false;
        const size_t n_avail = std::min(prompt_len, hist.size());
        size_t lo = 0, hi = 0;
        if (!chunk_bounds(n_avail, c, lo, hi)) return false;
        if (!codec.decode(codec.ctx, hist.data() + lo, hi - lo, ch.raw)) {
            ch.raw.clear();
            return false;
        }
        if (v3 && !ch.raw.empty()) {
            (void) shadow_strip_line_numbers(ch.raw, ch.stripped);
            ch.line_checked = true;
            ch.line_found = !ch.stripped.empty();
        }
        return !ch.raw.empty();
    }

    bool ensure_chunk_line_checked(const std::vector<int32_t>& hist, size_t c) {
        ChunkData& ch = chunks[c];
        if (ch.line_checked) return ch.line_found;
        ch.line_checked = true;
        if (prompt_len == 0 || codec.piece == nullptr) return false;
        const size_t n_avail = std::min(prompt_len, hist.size());
        size_t lo = 0, hi = 0;
        if (!chunk_bounds(n_avail, c, lo, hi)) return false;
        LineNumPieceScanner sc;
        for (size_t i = lo; i < hi && !sc.found; ++i) {
            const char* data = nullptr;
            size_t len = 0;
            if (codec.piece(codec.ctx, hist[i], &data, &len)) sc.feed_piece(data, len);
        }
        sc.flush_line();
        ch.line_found = sc.found;
        return ch.line_found;
    }

    void ensure_json_chunk_built(const std::vector<int32_t>& hist, size_t c, bool v3) {
        ChunkData& ch = chunks[c];
        if (ch.json_built) return;
        ch.json_built = true;
        if (codec.encode == nullptr || !ensure_chunk_decoded(hist, c, v3)) return;
        std::vector<int32_t> combined;
        const std::string escaped = shadow_json_escape(ch.raw);
        if (escaped.size() != ch.raw.size()) {
            std::vector<int32_t> toks;
            if (codec.encode(codec.ctx, escaped.data(), escaped.size(), toks) && toks.size() >= 2) {
                combined = std::move(toks);
            }
        }
        if (v3 && !ch.stripped.empty()) {
            const std::string esc_s = shadow_json_escape(ch.stripped);
            std::vector<int32_t> stoks;
            if (codec.encode(codec.ctx, esc_s.data(), esc_s.size(), stoks) && stoks.size() >= 2) {
                if (!combined.empty()) combined.push_back(kShadowSentinel);
                combined.insert(combined.end(), stoks.begin(), stoks.end());
            }
        }
        if (combined.size() >= 2) ch.json_sam.build(std::move(combined), v3);
    }

    void ensure_diff_chunk_built(const std::vector<int32_t>& hist, size_t c, bool v3) {
        ChunkData& ch = chunks[c];
        if (ch.diff_built) return;
        ch.diff_built = true;
        if (codec.encode == nullptr || !ensure_chunk_decoded(hist, c, v3)) return;
        std::vector<int32_t> combined;
        std::vector<int32_t> part;
        auto append_prefixed = [&](const std::string& src) {
            for (const char pref : {' ', '-', '+'}) {
                const std::string view = prefix_lines(src, pref);
                if (view.empty()) continue;
                part.clear();
                if (codec.encode(codec.ctx, view.data(), view.size(), part) && !part.empty()) {
                    if (!combined.empty()) combined.push_back(kShadowSentinel);
                    combined.insert(combined.end(), part.begin(), part.end());
                }
            }
        };
        append_prefixed(ch.raw);
        if (v3 && !ch.stripped.empty()) append_prefixed(ch.stripped);
        if (combined.size() >= 2) ch.diff_sam.build(std::move(combined), v3);
    }

    void ensure_line_chunk_built(const std::vector<int32_t>& hist, size_t c) {
        ChunkData& ch = chunks[c];
        if (ch.line_built) return;
        ch.line_built = true;
        if (codec.encode == nullptr || !ensure_chunk_line_checked(hist, c)) return;
        if (!ensure_chunk_decoded(hist, c, true) || ch.stripped.empty()) return;
        std::vector<int32_t> toks;
        if (codec.encode(codec.ctx, ch.stripped.data(), ch.stripped.size(), toks) && toks.size() >= 2) {
            ch.line_sam.build(std::move(toks), true);
        }
    }

    void ensure_reply_json_built(const std::vector<int32_t>& hist) {
        if (codec.decode == nullptr || codec.encode == nullptr) return;
        const bool has_think = think_close_pos > prompt_len + 8;
        const bool has_reply_body = json_cue_pos > prompt_len + 48;
        if (!has_think && !has_reply_body) return;
        const size_t desired_end = std::max(has_think ? think_close_pos : size_t{0},
                                            has_reply_body ? json_cue_pos : size_t{0});
        const size_t target_end = std::min(hist.size(), desired_end);
        if (target_end <= prompt_len + 8 || target_end <= json_reply_indexed_to) return;
        json_reply_indexed_to = target_end;
        const size_t lo = (target_end - prompt_len > kShadowMaxReplyTokens) ? (target_end - kShadowMaxReplyTokens) : prompt_len;
        std::string rraw;
        if (!codec.decode(codec.ctx, hist.data() + lo, target_end - lo, rraw) || rraw.empty()) return;
        const std::string esc = shadow_json_escape(rraw);
        if (esc.size() == rraw.size()) return;
        std::vector<int32_t> toks;
        if (codec.encode(codec.ctx, esc.data(), esc.size(), toks) && toks.size() >= 2) {
            reply_json_sam.build(std::move(toks), true);
        }
    }

    void ensure_reply_diff_built(const std::vector<int32_t>& hist) {
        if (codec.decode == nullptr || codec.encode == nullptr) return;
        const bool has_think = think_close_pos > prompt_len + 8;
        const bool has_reply_body = diff_cue_pos > prompt_len + 48;
        if (!has_think && !has_reply_body) return;
        const size_t desired_end = std::max(has_think ? think_close_pos : size_t{0},
                                            has_reply_body ? diff_cue_pos : size_t{0});
        const size_t target_end = std::min(hist.size(), desired_end);
        if (target_end <= prompt_len + 8 || target_end <= diff_reply_indexed_to) return;
        diff_reply_indexed_to = target_end;
        const size_t lo = (target_end - prompt_len > kShadowMaxReplyTokens) ? (target_end - kShadowMaxReplyTokens) : prompt_len;
        std::string rraw;
        if (!codec.decode(codec.ctx, hist.data() + lo, target_end - lo, rraw) || rraw.empty()) return;
        std::vector<int32_t> combined, part;
        for (const char pref : {'+', ' ', '-'}) {
            const std::string view = prefix_lines(rraw, pref);
            if (view.empty()) continue;
            part.clear();
            if (codec.encode(codec.ctx, view.data(), view.size(), part) && !part.empty()) {
                if (!combined.empty()) combined.push_back(kShadowSentinel);
                combined.insert(combined.end(), part.begin(), part.end());
            }
        }
        if (combined.size() >= 2) reply_diff_sam.build(std::move(combined), true);
    }

    void scan_prompt_tail_token(int32_t tok) {
        if (json_cue.saw_json_struct) return;
        const char* data = nullptr;
        size_t len = 0;
        if (codec.piece != nullptr && codec.piece(codec.ctx, tok, &data, &len)) {
            json_cue.feed_piece(data, len, true);
            return;
        }
        if (codec.decode != nullptr) {
            std::string tmp;
            if (codec.decode(codec.ctx, &tok, 1, tmp)) json_cue.feed_piece(tmp.data(), tmp.size(), true);
        }
    }

    void scan_token(int32_t tok, JsonCueState& jc, DiffCueState& dc, ThinkCueState* tc = nullptr) const {
        if (jc.triggered && dc.triggered && (tc == nullptr || tc->saw_close)) return;
        const char* data = nullptr;
        size_t len = 0;
        if (codec.piece != nullptr && codec.piece(codec.ctx, tok, &data, &len)) {
            if (!jc.triggered) jc.feed_piece(data, len, false);
            if (!dc.triggered) dc.feed_piece(data, len);
            if (tc != nullptr && !tc->saw_close) tc->feed_piece(data, len);
            return;
        }
        if (codec.decode != nullptr) {
            std::string tmp;
            if (codec.decode(codec.ctx, &tok, 1, tmp)) {
                if (!jc.triggered) jc.feed_piece(tmp.data(), tmp.size(), false);
                if (!dc.triggered) dc.feed_piece(tmp.data(), tmp.size());
                if (tc != nullptr && !tc->saw_close) tc->feed_piece(tmp.data(), tmp.size());
            }
        }
    }
};

float sam_calibrate_first_prob(int match_len, uint32_t c_branch, uint32_t c_total,
                               uint32_t hist_len, uint32_t last_pos, bool is_dominant) {
    if (match_len < 2 || c_total == 0) return 0.0f;
    float pi = 0.16f;
    if (match_len == 2) pi = 0.16f;
    else if (match_len == 3) pi = 0.24f;
    else if (match_len == 4) pi = 0.44f;
    else if (match_len == 5) pi = 0.68f;
    else if (match_len == 6) pi = 0.82f;
    else if (match_len == 7) pi = 0.90f;
    else if (match_len == 8) pi = 0.95f;
    else pi = std::min(0.985f, 0.95f + 0.008f * (float) (match_len - 8));

    const float alpha0 = std::max(0.20f, 1.40f / (float) std::max(1, match_len - 1));
    const float prior_share = is_dominant ? 0.65f : 0.15f;
    const float q_dir = ((float) c_branch + alpha0 * prior_share) / ((float) c_total + alpha0);

    float mult_boost = 1.0f;
    if (c_branch >= 2 && c_branch == c_total) {
        mult_boost = (match_len <= 4) ? 1.20f : 1.08f;
    }

    const uint32_t dist = (hist_len > last_pos + 1u) ? (hist_len - 1u - last_pos) : 0u;
    const float rec_exp = std::exp(-(float) dist / 2048.0f);
    const float w_rec = (match_len >= 8)
        ? (0.96f + 0.05f * rec_exp)
        : ((match_len >= 6) ? (0.86f + 0.18f * rec_exp) : (0.80f + 0.26f * rec_exp));

    return std::clamp(pi * q_dir * mult_boost * w_rec, 0.04f, 0.988f);
}

float sam_calibrate_step_prob(int match_len, uint32_t c_step, uint32_t c_step_total) {
    float base = 0.56f;
    if (match_len <= 3) base = 0.56f;
    else if (match_len == 4) base = 0.67f;
    else if (match_len == 5) base = 0.77f;
    else if (match_len == 6) base = 0.84f;
    else if (match_len == 7) base = 0.89f;
    else if (match_len <= 9) base = 0.935f;
    else if (match_len <= 11) base = 0.95f;
    else if (match_len <= 15) base = 0.97f;
    else base = 0.984f;

    if (c_step_total == 0 || c_step >= c_step_total) {
        return base;
    }
    const float alpha = std::max(0.20f, 1.0f / (float) std::max(1, match_len - 2));
    const float q = ((float) c_step + 0.5f * alpha) / ((float) c_step_total + alpha);
    return std::clamp(base * q, 0.10f, 0.984f);
}

// Compact O(1)-amortized 128K Incremental Suffix Automaton (<= 270,336 states, ~14-20 MiB total).
// Stores 1 outgoing edge inline per state (avoiding hash-table probes on ~85% of states) and spills
// multi-branch states into a flat open-addressed hash table with per-state adjacency links.
struct SuffixDrafter::SamEngine {
    static constexpr uint32_t kNoPos = std::numeric_limits<uint32_t>::max();
    static constexpr int kMaxOnlinePropHops = 64;
    static constexpr int kMaxBranchScan = 64;

    struct State {
        int32_t  link       = -1;
        int32_t  len        = 0;
        int32_t  edge0_tok  = -1;
        int32_t  edge0_next = -1;
        int32_t  head_edge  = -1;
        uint32_t last_end   = kNoPos;
        uint32_t prev_end   = kNoPos;
        uint32_t occ_count  = 0;
    };  // 32 bytes

    struct Edge {
        int32_t state           = -1;
        int32_t tok             = 0;
        int32_t next            = -1;
        int32_t next_from_state = -1;
    };  // 16 bytes

    std::vector<State> states_;
    std::vector<Edge> edges_;
    std::vector<uint32_t> used_slots_;
    std::vector<int32_t> pos_to_state_;
    std::vector<int32_t> cnt_;
    std::vector<int32_t> order_;
    std::vector<std::pair<int32_t, int32_t>> clone_tmp_;
    size_t edge_mask_ = 0;
    size_t edge_count_ = 0;
    int32_t last_ = 0;
    bool stats_dirty_ = false;

    SamEngine() {
        init_table(1u << 14);
        reset();
    }

    static inline uint64_t edge_key(int32_t st, int32_t tok) {
        return ((uint64_t) (uint32_t) st << 32) | (uint32_t) tok;
    }

    static inline void merge_pos(State& dst, uint32_t pos) {
        if (pos == kNoPos) return;
        if (dst.last_end == kNoPos) {
            dst.last_end = pos;
        } else if (pos > dst.last_end) {
            dst.prev_end = dst.last_end;
            dst.last_end = pos;
        } else if (pos < dst.last_end && (dst.prev_end == kNoPos || pos > dst.prev_end)) {
            dst.prev_end = pos;
        }
    }

    void init_table(size_t cap) {
        size_t c = 16;
        while (c < cap) c <<= 1;
        edges_.assign(c, Edge{});
        edge_mask_ = c - 1;
        edge_count_ = 0;
        used_slots_.clear();
    }

    void reset() {
        states_.clear();
        states_.push_back(State{});
        pos_to_state_.clear();
        if (!edges_.empty()) {
            if (used_slots_.size() <= edges_.size() / 4) {
                for (uint32_t idx : used_slots_) edges_[idx] = Edge{};
            } else {
                std::fill(edges_.begin(), edges_.end(), Edge{});
            }
        }
        used_slots_.clear();
        edge_count_ = 0;
        last_ = 0;
        stats_dirty_ = false;
    }

    size_t memory_bytes() const {
        return states_.capacity() * sizeof(State) +
               edges_.capacity() * sizeof(Edge) +
               pos_to_state_.capacity() * sizeof(int32_t);
    }

    void rehash(size_t new_cap) {
        size_t c = 16;
        while (c < new_cap) c <<= 1;
        std::vector<Edge> ntab(c, Edge{});
        const size_t nmask = c - 1;
        used_slots_.clear();
        for (State& s : states_) s.head_edge = -1;
        for (const Edge& e : edges_) {
            if (e.state < 0) continue;
            size_t idx = (size_t) mix(edge_key(e.state, e.tok)) & nmask;
            while (ntab[idx].state >= 0) idx = (idx + 1) & nmask;
            ntab[idx].state = e.state;
            ntab[idx].tok = e.tok;
            ntab[idx].next = e.next;
            ntab[idx].next_from_state = states_[(size_t) e.state].head_edge;
            states_[(size_t) e.state].head_edge = (int32_t) idx;
            used_slots_.push_back((uint32_t) idx);
        }
        edges_.swap(ntab);
        edge_mask_ = nmask;
    }

    inline int32_t find_edge(int32_t st, int32_t tok) const {
        const State& s = states_[(size_t) st];
        if (s.edge0_next < 0) return -1;
        if (s.edge0_tok == tok) return s.edge0_next;
        if (s.head_edge < 0) return -1;
        size_t idx = (size_t) mix(edge_key(st, tok)) & edge_mask_;
        while (edges_[idx].state >= 0) {
            if (edges_[idx].state == st && edges_[idx].tok == tok) return edges_[idx].next;
            idx = (idx + 1) & edge_mask_;
        }
        return -1;
    }

    inline void set_edge(int32_t st, int32_t tok, int32_t target) {
        State& s = states_[(size_t) st];
        if (s.edge0_next < 0 || s.edge0_tok == tok) {
            s.edge0_tok = tok;
            s.edge0_next = target;
            return;
        }
        if ((edge_count_ + 1) * 5 >= edges_.size() * 3) {
            rehash(edges_.size() * 2);
        }
        size_t idx = (size_t) mix(edge_key(st, tok)) & edge_mask_;
        while (edges_[idx].state >= 0) {
            if (edges_[idx].state == st && edges_[idx].tok == tok) {
                edges_[idx].next = target;
                return;
            }
            idx = (idx + 1) & edge_mask_;
        }
        edges_[idx].state = st;
        edges_[idx].tok = tok;
        edges_[idx].next = target;
        edges_[idx].next_from_state = states_[(size_t) st].head_edge;
        states_[(size_t) st].head_edge = (int32_t) idx;
        used_slots_.push_back((uint32_t) idx);
        ++edge_count_;
    }

    void extend_one(int32_t tok, uint32_t pos, bool online_stats) {
        const int32_t cur = (int32_t) states_.size();
        State st;
        st.len = states_[(size_t) last_].len + 1;
        st.last_end = pos;
        st.prev_end = kNoPos;
        st.occ_count = 1;
        states_.push_back(st);
        pos_to_state_.push_back(cur);

        int32_t v = last_;
        while (v >= 0 && find_edge(v, tok) < 0) {
            set_edge(v, tok, cur);
            v = states_[(size_t) v].link;
        }
        if (v < 0) {
            states_[(size_t) cur].link = 0;
        } else {
            const int32_t q = find_edge(v, tok);
            if (states_[(size_t) v].len + 1 == states_[(size_t) q].len) {
                states_[(size_t) cur].link = q;
            } else {
                const int32_t clone = (int32_t) states_.size();
                State cst;
                cst.len = states_[(size_t) v].len + 1;
                cst.link = states_[(size_t) q].link;
                if (online_stats) {
                    cst.last_end = states_[(size_t) q].last_end;
                    cst.prev_end = states_[(size_t) q].prev_end;
                    cst.occ_count = states_[(size_t) q].occ_count;
                }
                states_.push_back(cst);
                if (states_[(size_t) q].edge0_next >= 0) {
                    states_[(size_t) clone].edge0_tok = states_[(size_t) q].edge0_tok;
                    states_[(size_t) clone].edge0_next = states_[(size_t) q].edge0_next;
                }
                if (states_[(size_t) q].head_edge >= 0) {
                    clone_tmp_.clear();
                    for (int32_t e = states_[(size_t) q].head_edge; e >= 0; e = edges_[(size_t) e].next_from_state) {
                        clone_tmp_.push_back({edges_[(size_t) e].tok, edges_[(size_t) e].next});
                    }
                    for (const auto& kv : clone_tmp_) {
                        set_edge(clone, kv.first, kv.second);
                    }
                }
                while (v >= 0 && find_edge(v, tok) == q) {
                    set_edge(v, tok, clone);
                    v = states_[(size_t) v].link;
                }
                states_[(size_t) q].link = clone;
                states_[(size_t) cur].link = clone;
            }
        }
        last_ = cur;
        if (online_stats && !stats_dirty_) {
            int hops = 0;
            for (int32_t u = states_[(size_t) cur].link; u >= 0 && hops < kMaxOnlinePropHops; u = states_[(size_t) u].link, ++hops) {
                states_[(size_t) u].occ_count += 1;
                merge_pos(states_[(size_t) u], pos);
            }
        }
    }

    void append_batch(const int32_t* tokens, size_t n, size_t base_pos) {
        if (n == 0 || base_pos >= SuffixDrafter::kSamMaxTokens) return;
        const size_t take = std::min(n, SuffixDrafter::kSamMaxTokens - base_pos);
        const size_t final_n = base_pos + take;
        if (states_.capacity() < final_n * 2 + 16) {
            states_.reserve(std::min<size_t>(SuffixDrafter::kSamMaxTokens * 2 + 16, final_n * 2 + 64));
        }
        if (pos_to_state_.capacity() < final_n) {
            pos_to_state_.reserve(final_n);
        }
        const bool bulk = (take >= 64);
        if (bulk) {
            // Pre-size overflow edge hash table to avoid repeated rehashes during 128K prompt ingest.
            size_t want_edges = 1u << 14;
            while (want_edges < final_n * 2) want_edges <<= 1;
            if (want_edges > (1u << 20)) want_edges = (1u << 20);
            if (edges_.size() < want_edges) rehash(want_edges);
            stats_dirty_ = true;
            for (size_t i = 0; i < take; ++i) {
                extend_one(tokens[i], (uint32_t) (base_pos + i), false);
            }
            finalize_stats();
        } else {
            for (size_t i = 0; i < take; ++i) {
                extend_one(tokens[i], (uint32_t) (base_pos + i), true);
            }
        }
    }

    void finalize_stats() {
        const size_t S = states_.size();
        const size_t N = pos_to_state_.size();
        if (S <= 1 || N == 0) {
            stats_dirty_ = false;
            return;
        }
        for (size_t i = 0; i < S; ++i) {
            states_[i].occ_count = 0;
            states_[i].last_end = kNoPos;
            states_[i].prev_end = kNoPos;
        }
        for (size_t p = 0; p < N; ++p) {
            State& st = states_[(size_t) pos_to_state_[p]];
            st.occ_count += 1;
            merge_pos(st, (uint32_t) p);
        }
        cnt_.assign(N + 1, 0);
        for (const State& st : states_) ++cnt_[(size_t) st.len];
        for (size_t i = 1; i <= N; ++i) cnt_[i] += cnt_[i - 1];
        order_.resize(S);
        for (int32_t i = (int32_t) S - 1; i >= 0; --i) {
            order_[(size_t) (--cnt_[(size_t) states_[(size_t) i].len])] = i;
        }
        for (int32_t idx = (int32_t) S - 1; idx >= 1; --idx) {
            const int32_t u = order_[(size_t) idx];
            const State& su = states_[(size_t) u];
            if (su.link >= 0 && su.occ_count > 0) {
                State& sp = states_[(size_t) su.link];
                sp.occ_count += su.occ_count;
                if (su.last_end != kNoPos) merge_pos(sp, su.last_end);
                if (su.prev_end != kNoPos) merge_pos(sp, su.prev_end);
            }
        }
        stats_dirty_ = false;
    }

    // Sum outgoing transition counts of state `st` (O(1) fast path when state has only 1 outgoing edge).
    uint32_t state_outgoing_total(int32_t st) const {
        const State& s = states_[(size_t) st];
        if (s.edge0_next < 0) return 0;
        uint32_t tot = std::max<uint32_t>(1u, states_[(size_t) s.edge0_next].occ_count);
        if (s.head_edge < 0) return tot;
        int scanned = 1;
        for (int32_t e = s.head_edge; e >= 0 && scanned < kMaxBranchScan; e = edges_[(size_t) e].next_from_state, ++scanned) {
            tot += std::max<uint32_t>(1u, states_[(size_t) edges_[(size_t) e].next].occ_count);
        }
        return tot;
    }

    bool query(const std::vector<int32_t>& hist, const int32_t* extra, int n_extra,
               int min_match, int max_k, SamProposal& out) {
        out = {};
        if (stats_dirty_) finalize_stats();
        const size_t N = pos_to_state_.size();
        if (N < (size_t) std::max(2, min_match) + 1 || max_k <= 0) return false;

        int32_t v = 0;
        int match_len = 0;
        if (n_extra == 0 && N == hist.size()) {
            // Exact O(1) root longest-suffix lookup: last_.link is provably the longest proper suffix
            // of hist[0..N-1] that occurs at least once strictly before N-1!
            v = states_[(size_t) last_].link;
            match_len = (v > 0) ? states_[(size_t) v].len : 0;
        } else {
            v = last_;
            int cur_len = states_[(size_t) last_].len;
            auto step_tok = [&](int32_t tok) {
                int32_t nx = find_edge(v, tok);
                while (v >= 0 && nx < 0) {
                    v = states_[(size_t) v].link;
                    cur_len = (v >= 0) ? states_[(size_t) v].len : 0;
                    nx = (v >= 0) ? find_edge(v, tok) : -1;
                }
                if (v < 0) {
                    v = 0;
                    cur_len = 0;
                } else {
                    v = nx;
                    ++cur_len;
                }
            };
            for (size_t i = N; i < hist.size(); ++i) step_tok(hist[i]);
            for (int i = 0; i < n_extra; ++i) step_tok(extra[i]);
            if (v > 0 && states_[(size_t) v].edge0_next < 0) {
                v = states_[(size_t) v].link;
                cur_len = (v > 0) ? states_[(size_t) v].len : 0;
            }
            match_len = cur_len;
        }

        if (v <= 0 || match_len < min_match) return false;

        struct RawBr {
            int32_t  tok = -1;
            int32_t  target = -1;
            uint32_t count = 0;
            uint32_t eff_count = 0;  // recency-weighted Dirichlet count (4x <=4K, 2x <=16K, 1x >16K)
            uint32_t last_end = 0;   // position of tok in hist (end of suffix+tok)
            uint32_t src_pos = 0;    // emission start position in hist
        };
        RawBr top[SamProposal::kMaxBranches];
        int n_top = 0;
        uint32_t total_occ = 0;
        uint32_t total_eff = 0;
        uint32_t max_end_pos = 0;
        const uint32_t cur_hist_len = (uint32_t) (hist.size() + (size_t) n_extra);

        auto consider_edge = [&](int32_t tok, int32_t target) {
            if (target <= 0) return;
            const State& sw = states_[(size_t) target];
            if (sw.last_end == kNoPos || sw.last_end >= N) return;
            const uint32_t cnt = std::max<uint32_t>(1u, sw.occ_count);
            total_occ += cnt;
            const uint32_t end_before = (sw.last_end > 0) ? (sw.last_end - 1u) : 0u;
            if (end_before > max_end_pos) max_end_pos = end_before;

            // Recency-weighted Dirichlet count: weight <=4K by 4x, <=16K by 2x, >16K by 1x.
            // For shorter L <= 6 code/prose matches, cap stale (>16K) single-branch weight at 3 so
            // recent local <=4K continuations are never out-voted or diluted by stale 64K-128K repeats,
            // while keeping full 128K global reach for L >= 7 exact spans!
            const uint32_t dist = (cur_hist_len > sw.last_end) ? (cur_hist_len - sw.last_end) : 0u;
            const uint32_t rw = (dist <= 4096u) ? 4u : ((dist <= 16384u) ? 2u : 1u);
            const uint32_t base_cnt = (match_len <= 6 && dist > 16384u) ? std::min<uint32_t>(cnt, 3u) : cnt;
            const uint32_t eff_cnt = base_cnt * rw;
            total_eff += eff_cnt;

            uint32_t emit_pos = sw.last_end;
            if (emit_pos + 1u >= N && sw.prev_end != kNoPos && sw.prev_end + 1u < N) {
                emit_pos = sw.prev_end;
            }

            RawBr cand{tok, target, cnt, eff_cnt, sw.last_end, emit_pos};
            // Sort by (eff_count DESC, last_end DESC) so recent local & high-frequency continuations win top-3.
            auto better = [](const RawBr& a, const RawBr& b) {
                if (a.eff_count != b.eff_count) return a.eff_count > b.eff_count;
                return a.last_end > b.last_end;
            };
            if (n_top < SamProposal::kMaxBranches) {
                top[n_top++] = cand;
                for (int i = n_top - 1; i > 0 && better(top[i], top[i - 1]); --i) {
                    std::swap(top[i], top[i - 1]);
                }
            } else if (better(cand, top[SamProposal::kMaxBranches - 1])) {
                top[SamProposal::kMaxBranches - 1] = cand;
                for (int i = SamProposal::kMaxBranches - 1; i > 0 && better(top[i], top[i - 1]); --i) {
                    std::swap(top[i], top[i - 1]);
                }
            }
        };

        const State& sv = states_[(size_t) v];
        if (sv.edge0_next >= 0) consider_edge(sv.edge0_tok, sv.edge0_next);
        int scanned = 1;
        for (int32_t e = sv.head_edge; e >= 0 && scanned < kMaxBranchScan; e = edges_[(size_t) e].next_from_state, ++scanned) {
            consider_edge(edges_[(size_t) e].tok, edges_[(size_t) e].next);
        }
        if (n_top == 0 || total_occ == 0) return false;

        out.match_len = match_len;
        out.occ_count = total_occ;
        out.most_recent_end_pos = max_end_pos;
        out.hist_len = cur_hist_len;
        out.source = 1;
        out.n_branches = n_top;

        const int k_lim = std::min(max_k, SamBranch::kMaxCont);
        for (int b = 0; b < n_top; ++b) {
            SamBranch& dst = out.branches[b];
            const RawBr& rb = top[b];
            dst.next_tok = rb.tok;
            dst.source_pos = rb.src_pos;
            dst.count = rb.count;
            dst.last_pos = (rb.last_end > 0) ? (rb.last_end - 1u) : 0u;

            const uint32_t dir_b = (n_top == 1) ? rb.count : rb.eff_count;
            const uint32_t dir_t = (n_top == 1) ? total_occ : std::max(rb.eff_count, total_eff);
            const float p0 = sam_calibrate_first_prob(match_len, dir_b, dir_t,
                                                      out.hist_len, dst.last_pos, b == 0);
            int k = 0;
            int32_t cur_s = rb.target;

            for (; k < k_lim; ++k) {
                int32_t tok = -1;
                if (k == 0) {
                    tok = rb.tok;
                    dst.cont_toks[0] = tok;
                    dst.step_prob[0] = p0;
                    continue;
                }
                const size_t qpos = (size_t) rb.src_pos + (size_t) k;
                if (qpos < N) {
                    tok = hist[qpos];
                } else {
                    break;
                }

                uint32_t c_step = 1, c_tot = 1;
                if (cur_s > 0) {
                    const int32_t nx = find_edge(cur_s, tok);
                    if (nx > 0) {
                        const State& sc = states_[(size_t) cur_s];
                        if (sc.head_edge < 0) {
                            // Unique outgoing continuation in SAM -> deterministic 100% empirical branch ratio!
                            c_step = std::max<uint32_t>(1u, states_[(size_t) nx].occ_count);
                            c_tot = c_step;
                        } else {
                            c_step = std::max<uint32_t>(1u, states_[(size_t) nx].occ_count);
                            c_tot = std::max(c_step, state_outgoing_total(cur_s));
                        }
                        cur_s = nx;
                    } else {
                        cur_s = 0;
                    }
                }
                dst.cont_toks[k] = tok;
                dst.step_prob[k] = sam_calibrate_step_prob(match_len, c_step, c_tot);
            }
            dst.cont_len = k;
        }
        return true;
    }
};

namespace {
int g_sfx_v2_default = 1;   // set_v2_default (the engines, at start)
int g_sfx_v3_default = 0;   // opt-in Stage 3A default (STRATA_SUFFIX_V3=1 or nv8211 via set_v3_default)
int g_sfx_sam_default = 0;  // set_sam_default (off by default; enabled under STRATA_R9700_Q4=1 on R9700)
}

void SuffixDrafter::set_v2_default(bool on) { g_sfx_v2_default = on ? 1 : 0; }

bool SuffixDrafter::v2_default() {
    if (const char* e = std::getenv("STRATA_SUFFIX_V2"); e != nullptr && e[0] != '\0') return e[0] != '0';
    return g_sfx_v2_default != 0;
}

void SuffixDrafter::set_v3_default(bool on) { g_sfx_v3_default = on ? 1 : 0; }

bool SuffixDrafter::v3_default() {
    if (const char* e = std::getenv("STRATA_SUFFIX_V3"); e != nullptr && e[0] != '\0') return e[0] != '0';
    return g_sfx_v3_default != 0;
}

void SuffixDrafter::set_sam_default(bool on) { g_sfx_sam_default = on ? 1 : 0; }

bool SuffixDrafter::sam_default() {
    if (const char* e = std::getenv("STRATA_R9700_Q4_SAM"); e != nullptr && e[0] != '\0') return e[0] != '0';
    return g_sfx_sam_default != 0;
}

void SuffixDrafter::set_sam_mode(bool on) {
    if (sam_mode_ == on) return;
    sam_mode_ = on;
    if (sam_mode_) {
        if (!sam_) sam_ = std::make_unique<SamEngine>();
        sam_->reset();
        if (!hist_.empty()) sam_->append_batch(hist_.data(), hist_.size(), 0);
    } else {
        if (table_.empty()) {
            size_t cap = 1;
            while (cap < capacity_tokens_ * 2) cap <<= 1;
            table_.assign(cap, Slot{});
            if (v2_) table6_.assign(cap, Slot{});
            mask_ = cap - 1;
            for (size_t end = 0; end < hist_.size(); ++end) {
                if (end >= 2) {
                    if (Slot* s = find_slot(table_, key3_at(end), true)) {
                        for (int w = ways_ - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
                        s->pos[0] = (uint32_t) end;
                        if (s->n < ways_) ++s->n;
                    }
                }
                if (v2_ && end >= 5) {
                    if (Slot* s6 = find_slot(table6_, key6_at(end), true)) {
                        for (int w = WAYS - 1; w > 0; --w) s6->pos[w] = s6->pos[w - 1];
                        s6->pos[0] = (uint32_t) end;
                        if (s6->n < WAYS) ++s6->n;
                    }
                }
            }
        }
    }
}

size_t SuffixDrafter::sam_state_count() const {
    return sam_ ? sam_->states_.size() : 0;
}

size_t SuffixDrafter::sam_memory_bytes() const {
    return sam_ ? sam_->memory_bytes() : 0;
}

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)), capacity_tokens_(capacity_tokens) {
    v2_ = v2_default();
    v3_ = v3_default();
    ways_ = v2_ ? WAYS : 4;
    sam_mode_ = sam_default();
    if (sam_mode_) {
        sam_ = std::make_unique<SamEngine>();
    } else {
        size_t cap = 1;
        while (cap < capacity_tokens * 2) cap <<= 1;          // load factor <= 0.5 at the nominal capacity
        table_.assign(cap, Slot{});
        if (v2_) table6_.assign(cap, Slot{});                 // the released index has no 6-gram table
        mask_ = cap - 1;
    }
    hist_.reserve(std::min<size_t>(capacity_tokens, kSamMaxTokens + 4096));
}

void SuffixDrafter::configure_from_env() {
    if (const char* c = std::getenv("STRATA_SUFFIX_CONS"); c != nullptr && c[0] != '\0') cons_single_ = std::max(0, std::atoi(c));
    if (const char* d = std::getenv("STRATA_SUFFIX_DIGIT0"); d != nullptr && d[0] != '\0') digit0_ = std::atoi(d);
    v3_ = v3_default();
}

SuffixDrafter::~SuffixDrafter() = default;
SuffixDrafter::SuffixDrafter(SuffixDrafter&&) noexcept = default;
SuffixDrafter& SuffixDrafter::operator=(SuffixDrafter&&) noexcept = default;

void SuffixDrafter::set_shadow_codec(ShadowCodec codec) {
    if (!shadow_) shadow_ = std::make_unique<ShadowState>();
    shadow_->codec = codec;
}

void SuffixDrafter::set_prompt_len(size_t prompt_len) {
    if (!shadow_) shadow_ = std::make_unique<ShadowState>();
    shadow_->reset_session();
    shadow_->prompt_len = prompt_len;
    shadow_->cue_scanned = prompt_len;
}

void SuffixDrafter::observe(int proposed, int accepted, int source_override) {
    if (proposed <= 0) return;
    const int src = source_override >= 0 ? source_override : last_source_;
    // Stage 3A partial-accept cursor retention (cooldown = 0): advance confirmed cursor on accept,
    // revert to last confirmed anchor on 0-accept miss so a spurious hit inside an edit hunk never loses lock.
    if (v3_ && src == 1 && has_cursor_) {
        if (accepted > 0) {
            last_hit_end_ += (size_t) accepted;
            last_hit_cur_ += (size_t) accepted;
            confirmed_end_ = last_hit_end_;
            confirmed_cur_ = last_hit_cur_;
            cursor_confirmed_ = true;
        } else if (cursor_confirmed_) {
            last_hit_end_ = confirmed_end_;
            last_hit_cur_ = confirmed_cur_;
        }
    }
    if (!shadow_) return;
    if (src == 3) shadow_->json_silence.observe(proposed, accepted, v3_);
    else if (src == 4) shadow_->diff_silence.observe(proposed, accepted, v3_);
    else if (src == 5) shadow_->line_silence.observe(proposed, accepted, v3_);
}

void SuffixDrafter::reset() {
    hist_.clear();
    if (!table_.empty()) std::fill(table_.begin(), table_.end(), Slot{});
    if (!table6_.empty()) std::fill(table6_.begin(), table6_.end(), Slot{});
    if (sam_) sam_->reset();
    last_match_ = 0;
    last_source_ = 0;
    last_hit_end_ = 0;
    last_hit_cur_ = 0;
    confirmed_end_ = 0;
    confirmed_cur_ = 0;
    has_cursor_ = false;
    cursor_confirmed_ = false;
    if (shadow_) shadow_->reset_session();
}

uint64_t SuffixDrafter::key3_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

uint64_t SuffixDrafter::key6_at(size_t end) const {
    uint64_t h = 0x517cc1b727220a95ull;
    for (int i = 5; i >= 0; --i) {
        h = mix(h ^ ((uint64_t) (uint32_t) hist_[end - (size_t) i] + 0x9E3779B97F4A7C15ull));
    }
    return h | 1ull;
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(std::vector<Slot>& tab, uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = tab[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    if (n == 0 || tokens == nullptr) return;
    if (sam_mode_) {
        const size_t base = hist_.size();
        hist_.insert(hist_.end(), tokens, tokens + n);
        if (!sam_) sam_ = std::make_unique<SamEngine>();
        sam_->append_batch(tokens, n, base);
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end >= 2) {
            if (Slot* s = find_slot(table_, key3_at(end), true)) {
                for (int w = ways_ - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
                s->pos[0] = (uint32_t) end;
                if (s->n < ways_) ++s->n;
            }
        }
        if (v2_ && end >= 5) {
            if (Slot* s6 = find_slot(table6_, key6_at(end), true)) {
                for (int w = WAYS - 1; w > 0; --w) s6->pos[w] = s6->pos[w - 1];
                s6->pos[0] = (uint32_t) end;
                if (s6->n < WAYS) ++s6->n;
            }
        }
    }
}

int SuffixDrafter::propose_plain(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    size_t best_end = 0;
    int best_len = 0;
    int best_eff = 0;
    bool best_in_prox = false;
    const bool prox_active = v3_ && has_cursor_ && cursor_confirmed_ && cur > last_hit_cur_ &&
                             (cur - last_hit_cur_) <= 512 && last_hit_end_ < cur;

    auto eval_cand = [&](size_t p) {
        if (p >= cur) return;
        int len = 0;
        while (len < max_match_ && len <= (int) p && hist_[p - (size_t) len] == hist_[cur - (size_t) len]) ++len;
        if (!v3_) {
            if (len > best_len) { best_len = len; best_end = p; }
            return;
        }
        if (len < min_match_) return;
        const bool in_prox = prox_active && p >= last_hit_end_ && p <= last_hit_end_ + 512;
        const int eff = len + (in_prox ? 16 : 0);
        if (eff > best_eff || (eff == best_eff && in_prox && best_in_prox && p < best_end)) {
            best_eff = eff;
            best_len = len;
            best_end = p;
            best_in_prox = in_prox;
        }
    };

    // 1) O(1) sequential cursor hint: if the previous match continued sequentially, evaluate it first!
    if ((v2_ || v3_) && has_cursor_ && cur > last_hit_cur_) {
        const size_t adv = cur - last_hit_cur_;
        const size_t max_adv = v3_ ? 512 : 256;
        if (adv <= max_adv && last_hit_end_ + adv < cur) {
            eval_cand(last_hit_end_ + adv);
        }
    }

    const auto saturated = [&]() {
        return v3_ ? (best_len >= max_match_ && (!prox_active || best_in_prox)) : (best_len >= max_match_);
    };

    // 2) 6-gram index: immune to common 3-token code trigram collisions (indentation, braces, semicolons)!
    if (v2_ && cur >= 5 && !saturated()) {
        if (const Slot* s6 = find_slot(table6_, key6_at(cur), false)) {
            for (int w = 0; w < s6->n; ++w) eval_cand(s6->pos[w]);
        }
    }

    // 3) 3-gram index fallback (for shorter 3..5-token matches)
    if (!saturated()) {
        if (const Slot* s = find_slot(table_, key3_at(cur), false)) {
            for (int w = 0; w < s->n; ++w) eval_cand(s->pos[w]);
        }
    }

    // 4) Stage 3A forward-cursor proximity re-lock: after an edit hunk, scan [cursor+1, cursor+512] when a common
    //    resuming trigram was evicted from the 8-way hash slot.
    if (prox_active && !(best_in_prox && best_len >= 6)) {
        const size_t scan_lo = std::max<size_t>(2, last_hit_end_ + 1);
        const size_t scan_hi = std::min(cur, last_hit_end_ + 513);
        const int32_t t0 = hist_[cur], t1 = hist_[cur - 1], t2 = hist_[cur - 2];
        for (size_t q = scan_lo; q < scan_hi; ++q) {
            if (hist_[q] == t0 && hist_[q - 1] == t1 && hist_[q - 2] == t2) {
                eval_cand(q);
                if (best_in_prox && best_len >= max_match_) break;
            }
        }
    }

    if (best_len < min_match_) return 0;
    last_match_ = best_len;
    last_hit_end_ = best_end;
    last_hit_cur_ = cur;
    has_cursor_ = true;
    if (best_len >= 6) {
        confirmed_end_ = best_end;
        confirmed_cur_ = cur;
        cursor_confirmed_ = true;
    }
    int k = 0;
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

// the continuation the latest earlier occurrences of the current suffix agree on, or a single long match
int SuffixDrafter::propose_consensus(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    static constexpr int kMaxCands = WAYS * 2 + 1;
    size_t ends[kMaxCands];
    int lens[kMaxCands];
    int m = 0;

    auto add_cand = [&](size_t p) {
        if (p >= cur || m >= kMaxCands) return;
        for (int i = 0; i < m; ++i) if (ends[i] == p) return;
        int len = 0;
        while (len < max_match_ && len <= (int) p && hist_[p - (size_t) len] == hist_[cur - (size_t) len]) ++len;
        if (len >= min_match_) { ends[m] = p; lens[m] = len; ++m; }
    };

    if (v2_ && has_cursor_ && cur > last_hit_cur_) {
        const size_t adv = cur - last_hit_cur_;
        if (adv <= 256 && last_hit_end_ + adv < cur) add_cand(last_hit_end_ + adv);
    }
    if (v2_ && cur >= 5) {
        if (const Slot* s6 = find_slot(table6_, key6_at(cur), false)) {
            for (int w = 0; w < s6->n; ++w) add_cand(s6->pos[w]);
        }
    }
    if (const Slot* s = find_slot(table_, key3_at(cur), false)) {
        for (int w = 0; w < s->n; ++w) add_cand(s->pos[w]);
    }
    if (m == 0) return 0;

    auto try_group = [&](const int* idxs, int ng) -> int {
        if (ng < 2) return 0;
        int k = 0;
        for (; k < max_k; ++k) {
            const size_t a = ends[idxs[0]] + 1 + (size_t) k;
            const size_t b = ends[idxs[1]] + 1 + (size_t) k;
            if (a > cur || b > cur || hist_[a] != hist_[b]) break;
            bool ok = true;
            for (int j = 2; j < ng && ok; ++j) {
                const size_t c2 = ends[idxs[j]] + 1 + (size_t) k;
                ok = c2 <= cur && hist_[c2] == hist_[a];
            }
            if (!ok) break;
            out[k] = hist_[a];
        }
        if (k > 0) {
            last_match_ = std::min(lens[idxs[0]], lens[idxs[1]]);
            last_hit_end_ = ends[idxs[0]];
            last_hit_cur_ = cur;
            has_cursor_ = true;
        }
        return k;
    };

    if (v2_) {
        int idx6[kMaxCands], m6 = 0;
        for (int j = 0; j < m; ++j) if (lens[j] >= 6) idx6[m6++] = j;
        if (m6 >= 2) {
            const int k6 = try_group(idx6, m6);
            if (k6 > 0) return k6;
        }
    }
    if (m >= 2) {
        int all_idx[kMaxCands];
        for (int j = 0; j < m; ++j) all_idx[j] = j;
        const int ka = try_group(all_idx, m);
        if (ka > 0) return ka;
    }
    int best = 0;
    for (int j = 1; j < m; ++j) if (lens[j] > lens[best]) best = j;
    if (lens[best] < cons_single_) return 0;
    int k = 0;
    for (size_t q = ends[best] + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    last_match_ = lens[best];
    last_hit_end_ = ends[best];
    last_hit_cur_ = cur;
    has_cursor_ = true;
    return k;
}

int SuffixDrafter::propose_impl(size_t committed_len, int max_k, int32_t* out, bool tick_silence) {
    last_source_ = 0;
    int nn = 0;
    int32_t nb_stack[64];
    std::vector<int32_t> nb_dyn;
    int32_t* nb = nb_stack;
    if (digit0_ >= 0 && max_k > 0) {
        if (max_k > 64) {
            nb_dyn.resize((size_t) max_k);
            nb = nb_dyn.data();
        }
        nn = numeric_progression_draft(hist_, digit0_, max_k, nb);
    }
    const int nl = cons_single_ > 0 ? propose_consensus(max_k, out) : propose_plain(max_k, out);
    if (nn > 0 && nn >= nl) {
        std::copy(nb, nb + nn, out);
        last_match_ = max_match_;
        last_source_ = 2;
        return nn;
    }
    if (nl > 0) last_source_ = 1;

    // Fast path: confident full-length raw hit or no shadow codec bound / still inside prompt.
    if (max_k <= 0 || (nl >= max_k && last_match_ >= 12)) return nl;
    if (!shadow_ || shadow_->codec.encode == nullptr || shadow_->prompt_len == 0 || hist_.size() <= shadow_->prompt_len) {
        return nl;
    }

    // Peek at most the last 16 prompt tokens once for JSON completion framing (e.g. prompt ending with '"content": "').
    if (!shadow_->prompt_tail_checked && shadow_->prompt_len > 0) {
        shadow_->prompt_tail_checked = true;
        const size_t pend = std::min(shadow_->prompt_len, hist_.size());
        const size_t pstart = pend > 16 ? (pend - 16) : 0;
        for (size_t i = pstart; i < pend; ++i) shadow_->scan_prompt_tail_token(hist_[i]);
    }
    // Incrementally advance committed cue scanners over [max(cue_scanned, prompt_len) .. committed_len).
    if (shadow_->cue_scanned < shadow_->prompt_len) shadow_->cue_scanned = shadow_->prompt_len;
    const size_t scan_lim = std::min(committed_len, hist_.size());
    while (shadow_->cue_scanned < scan_lim) {
        const bool had_j = shadow_->json_cue.triggered;
        const bool had_d = shadow_->diff_cue.triggered;
        const bool had_t = shadow_->think_cue.saw_close;
        shadow_->scan_token(hist_[shadow_->cue_scanned], shadow_->json_cue, shadow_->diff_cue,
                            v3_ ? &shadow_->think_cue : nullptr);
        ++shadow_->cue_scanned;
        if (!had_j && shadow_->json_cue.triggered) shadow_->json_cue_pos = shadow_->cue_scanned;
        if (!had_d && shadow_->diff_cue.triggered) shadow_->diff_cue_pos = shadow_->cue_scanned;
        if (v3_ && !had_t && shadow_->think_cue.saw_close) shadow_->think_close_pos = shadow_->cue_scanned;
    }

    // Speculative tail [committed_len .. hist_.size()) uses local copies so rejected drafts never mutate cue state.
    bool want_json = shadow_->json_cue.triggered;
    bool want_diff = shadow_->diff_cue.triggered;
    if (hist_.size() > committed_len && (!want_json || !want_diff)) {
        JsonCueState j_probe = shadow_->json_cue;
        DiffCueState d_probe = shadow_->diff_cue;
        for (size_t i = std::max(committed_len, shadow_->prompt_len); i < hist_.size(); ++i) {
            shadow_->scan_token(hist_[i], j_probe, d_probe);
            if (j_probe.triggered && d_probe.triggered) break;
        }
        want_json = j_probe.triggered;
        want_diff = d_probe.triggered;
    }
    const bool want_line = v3_;
    if (!want_json && !want_diff && !want_line) return nl;

    const size_t n_avail = std::min(shadow_->prompt_len, hist_.size());
    const size_t n_chunks = shadow_->num_chunks(n_avail, v3_);
    int best_src = 0;
    ShadowSam::Match best_m{};
    const ShadowSam* best_sam = nullptr;

    auto consider = [&](const ShadowSam& sam, int src) {
        if (sam.empty()) return;
        const ShadowSam::Match m = sam.match(hist_, min_match_, max_match_);
        if (m.len > best_m.len) {
            best_m = m;
            best_src = src;
            best_sam = &sam;
        }
    };

    const bool json_silenced = want_json && (tick_silence ? shadow_->json_silence.check_and_tick() : shadow_->json_silence.is_silenced());
    if (want_json && !json_silenced) {
        if (v3_) {
            shadow_->ensure_reply_json_built(hist_);
            consider(shadow_->reply_json_sam, 3);
        }
        // Reverse-chunked lazy lookup: build chunk 0 first, lazily decode/build earlier 32K chunks only on miss.
        for (size_t c = 0; c < n_chunks; ++c) {
            const bool already = shadow_->chunks[c].json_built;
            if (!already) {
                if (c > 0 && best_src == 3 && best_m.len >= min_match_) break;
                shadow_->ensure_json_chunk_built(hist_, c, v3_);
            }
            consider(shadow_->chunks[c].json_sam, 3);
        }
    }
    const bool diff_silenced = want_diff && (tick_silence ? shadow_->diff_silence.check_and_tick() : shadow_->diff_silence.is_silenced());
    if (want_diff && !diff_silenced) {
        if (v3_) {
            shadow_->ensure_reply_diff_built(hist_);
            consider(shadow_->reply_diff_sam, 4);
        }
        for (size_t c = 0; c < n_chunks; ++c) {
            const bool already = shadow_->chunks[c].diff_built;
            if (!already) {
                if (c > 0 && best_src == 4 && best_m.len >= min_match_) break;
                shadow_->ensure_diff_chunk_built(hist_, c, v3_);
            }
            consider(shadow_->chunks[c].diff_sam, 4);
        }
    }
    const bool line_silenced = want_line && (tick_silence ? shadow_->line_silence.check_and_tick() : shadow_->line_silence.is_silenced());
    if (want_line && !line_silenced) {
        for (size_t c = 0; c < n_chunks; ++c) {
            if (!shadow_->ensure_chunk_line_checked(hist_, c)) continue;
            const bool already = shadow_->chunks[c].line_built;
            if (!already) {
                if (c > 0 && best_src == 5 && best_m.len >= min_match_) break;
                shadow_->ensure_line_chunk_built(hist_, c);
            }
            consider(shadow_->chunks[c].line_sam, 5);
        }
    }

    // Shadow beats raw ONLY when raw missed or shadow strictly exceeds raw_match (raw wins ties!).
    if (best_src != 0 && best_sam != nullptr && (nl == 0 || best_m.len > last_match_)) {
        const int sk = best_sam->emit(best_m.cont_pos, max_k, out);
        if (sk > 0) {
            last_match_ = best_m.len;
            last_source_ = best_src;
            return sk;
        }
    }
    return nl;
}

bool SuffixDrafter::propose_sam_impl(const int32_t* extra, int n_extra, int max_k, SamProposal& out) {
    out = {};
    last_match_ = 0;
    last_source_ = 0;
    if (max_k <= 0) return false;
    const int k_cap = std::min(max_k, SamBranch::kMaxCont);

    if (!sam_mode_ || !sam_) {
        // Fallback when sam_mode_ is off: wrap legacy single-chain propose/propose_after into a 1-branch SamProposal.
        int32_t tmp[SamBranch::kMaxCont];
        const int k = (n_extra > 0 && extra != nullptr)
            ? propose_after(extra, n_extra, k_cap, tmp)
            : propose(k_cap, tmp);
        if (k <= 0) return false;
        out.match_len = last_match_;
        out.occ_count = 1;
        out.most_recent_end_pos = (uint32_t) last_hit_end_;
        out.hist_len = (uint32_t) (hist_.size() + (size_t) std::max(0, n_extra));
        out.source = last_source_;
        out.n_branches = 1;
        SamBranch& b0 = out.branches[0];
        b0.next_tok = tmp[0];
        b0.source_pos = (uint32_t) (last_hit_end_ + 1);
        b0.count = 1;
        b0.last_pos = (uint32_t) last_hit_end_;
        b0.cont_len = k;
        b0.cont_toks[0] = tmp[0];
        b0.step_prob[0] = sam_calibrate_first_prob(out.match_len, 1, 1, out.hist_len, b0.last_pos, true);
        for (int i = 1; i < k; ++i) {
            b0.cont_toks[i] = tmp[i];
            b0.step_prob[i] = sam_calibrate_step_prob(out.match_len, 1, 1);
        }
        return true;
    }

    // 1) Query O(1)-amortized 128K Incremental Suffix Automaton (zero history mutation!).
    bool ok = sam_->query(hist_, extra, n_extra, min_match_, k_cap, out);
    if (ok && cons_single_ > 0) {
        // Honor optional consensus mode when configured via STRATA_SUFFIX_CONS.
        if (out.n_branches == 1 && out.match_len < cons_single_) {
            out = {};
            ok = false;
        } else if (out.n_branches >= 2) {
            out = {};
            ok = false;
        }
    }
    if (ok) {
        last_match_ = out.match_len;
        last_source_ = 1;
    }

    // 2) Optional numeric progression drafter (only when digit0_ >= 0 and n_extra == 0).
    if (digit0_ >= 0 && n_extra == 0) {
        int32_t nb[16];
        const int nn = numeric_progression_draft(hist_, digit0_, std::min(k_cap, 16), nb);
        const int cur_k = ok ? out.branches[0].cont_len : 0;
        if (nn > 0 && nn >= cur_k) {
            out = {};
            out.match_len = max_match_;
            out.occ_count = 1;
            out.most_recent_end_pos = hist_.empty() ? 0u : (uint32_t) (hist_.size() - 1);
            out.hist_len = (uint32_t) hist_.size();
            out.source = 2;
            out.n_branches = 1;
            SamBranch& b0 = out.branches[0];
            b0.next_tok = nb[0];
            b0.count = 1;
            b0.cont_len = nn;
            for (int i = 0; i < nn; ++i) {
                b0.cont_toks[i] = nb[i];
                b0.step_prob[i] = (i == 0) ? 0.90f : 0.92f;
            }
            last_match_ = max_match_;
            last_source_ = 2;
            return true;
        }
    }

    // 3) Lazy JSON/diff ShadowSam fallback (when codec bound & raw match < 12).
    const int cur_k = ok ? out.branches[0].cont_len : 0;
    if ((!ok || cur_k < k_cap || out.match_len < 12) &&
        shadow_ && shadow_->codec.encode != nullptr && shadow_->prompt_len > 0 &&
        hist_.size() + (size_t) std::max(0, n_extra) > shadow_->prompt_len) {
        const size_t n0 = hist_.size();
        if (n_extra > 0 && extra != nullptr) hist_.insert(hist_.end(), extra, extra + n_extra);

        if (!shadow_->prompt_tail_checked && shadow_->prompt_len > 0) {
            shadow_->prompt_tail_checked = true;
            const size_t pend = std::min(shadow_->prompt_len, hist_.size());
            const size_t pstart = pend > 16 ? (pend - 16) : 0;
            for (size_t i = pstart; i < pend; ++i) shadow_->scan_prompt_tail_token(hist_[i]);
        }
        if (shadow_->cue_scanned < shadow_->prompt_len) shadow_->cue_scanned = shadow_->prompt_len;
        const size_t scan_lim = std::min(n0, hist_.size());
        while (shadow_->cue_scanned < scan_lim) {
            shadow_->scan_token(hist_[shadow_->cue_scanned], shadow_->json_cue, shadow_->diff_cue);
            ++shadow_->cue_scanned;
        }
        bool want_json = shadow_->json_cue.triggered;
        bool want_diff = shadow_->diff_cue.triggered;
        if (hist_.size() > n0 && (!want_json || !want_diff)) {
            JsonCueState j_probe = shadow_->json_cue;
            DiffCueState d_probe = shadow_->diff_cue;
            for (size_t i = std::max(n0, shadow_->prompt_len); i < hist_.size(); ++i) {
                shadow_->scan_token(hist_[i], j_probe, d_probe);
                if (j_probe.triggered && d_probe.triggered) break;
            }
            want_json = j_probe.triggered;
            want_diff = d_probe.triggered;
        }
        int best_src = 0;
        ShadowSam::Match best_m{};
        const ShadowSam* best_sam = nullptr;
        auto consider = [&](const ShadowSam& sam, int src) {   // HEAD's chunked shadow index (reply + 32K chunks)
            if (sam.empty()) return;
            const ShadowSam::Match m = sam.match(hist_, min_match_, max_match_);
            if (m.len > best_m.len) { best_m = m; best_src = src; best_sam = &sam; }
        };
        const size_t n_avail = std::min(shadow_->prompt_len, hist_.size());
        const size_t n_chunks = shadow_->num_chunks(n_avail, v3_);
        if (want_json && !shadow_->json_silence.check_and_tick()) {
            if (v3_) {
                shadow_->ensure_reply_json_built(hist_);
                consider(shadow_->reply_json_sam, 3);
            }
            for (size_t c = 0; c < n_chunks; ++c) {
                if (!shadow_->chunks[c].json_built) {
                    if (c > 0 && best_src == 3 && best_m.len >= min_match_) break;
                    shadow_->ensure_json_chunk_built(hist_, c, v3_);
                }
                consider(shadow_->chunks[c].json_sam, 3);
            }
        }
        if (want_diff && !shadow_->diff_silence.check_and_tick()) {
            if (v3_) {
                shadow_->ensure_reply_diff_built(hist_);
                consider(shadow_->reply_diff_sam, 4);
            }
            for (size_t c = 0; c < n_chunks; ++c) {
                if (!shadow_->chunks[c].diff_built) {
                    if (c > 0 && best_src == 4 && best_m.len >= min_match_) break;
                    shadow_->ensure_diff_chunk_built(hist_, c, v3_);
                }
                consider(shadow_->chunks[c].diff_sam, 4);
            }
        }
        if (best_sam != nullptr && (!ok || best_m.len > out.match_len)) {
            const ShadowSam& sam = *best_sam;
            int32_t sbuf_sh[SamBranch::kMaxCont];
            const int sk = sam.emit(best_m.cont_pos, k_cap, sbuf_sh);
            if (sk > 0) {
                out = {};
                out.match_len = best_m.len;
                out.occ_count = 1;
                out.hist_len = (uint32_t) hist_.size();
                out.source = best_src;
                out.n_branches = 1;
                SamBranch& b0 = out.branches[0];
                b0.next_tok = sbuf_sh[0];
                b0.source_pos = (uint32_t) best_m.cont_pos;
                b0.count = 1;
                b0.cont_len = sk;
                b0.cont_toks[0] = sbuf_sh[0];
                b0.step_prob[0] = sam_calibrate_first_prob(best_m.len, 1, 1, out.hist_len, 0, true);
                for (int i = 1; i < sk; ++i) {
                    b0.cont_toks[i] = sbuf_sh[i];
                    b0.step_prob[i] = sam_calibrate_step_prob(best_m.len, 1, 1);
                }
                last_match_ = best_m.len;
                last_source_ = best_src;
                ok = true;
            }
        }
        if (n_extra > 0 && extra != nullptr) hist_.resize(n0);
    }

    return ok && out.n_branches > 0;
}

bool SuffixDrafter::propose_sam(int max_k, SamProposal& out) {
    return propose_sam_impl(nullptr, 0, max_k, out);
}

bool SuffixDrafter::propose_after_sam(const int32_t* extra, int n_extra, int max_k, SamProposal& out) {
    if (n_extra <= 0 || extra == nullptr) return propose_sam(max_k, out);
    return propose_sam_impl(extra, n_extra, max_k, out);
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    if (sam_mode_) {
        SamProposal prop;
        if (!propose_sam(max_k, prop) || prop.n_branches <= 0) return 0;
        const int k = std::min(max_k, prop.branches[0].cont_len);
        for (int i = 0; i < k; ++i) out[i] = prop.branches[0].cont_toks[i];
        return k;
    }
    return propose_impl(hist_.size(), max_k, out, /*tick_silence=*/true);
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out,
                                 int* match_out, int* src_out) {
    if (sam_mode_) {   // opt-in 128K Incremental SAM (STRATA_R9700_Q4=1 on R9700); off: the code below, unchanged
        if (match_out != nullptr) *match_out = last_match_;
        if (src_out != nullptr) *src_out = last_source_;
        if (n_extra <= 0) return propose(max_k, out);
        SamProposal prop;
        if (!propose_after_sam(extra, n_extra, max_k, prop) || prop.n_branches <= 0) return 0;
        const int k = std::min(max_k, prop.branches[0].cont_len);
        for (int i = 0; i < k; ++i) out[i] = prop.branches[0].cont_toks[i];
        return k;
    }
    const size_t n0 = hist_.size();
    const bool prev_has = has_cursor_, prev_conf = cursor_confirmed_;
    const size_t prev_end = last_hit_end_, prev_cur = last_hit_cur_;
    const size_t prev_cend = confirmed_end_, prev_ccur = confirmed_cur_;
    const int prev_match = last_match_, prev_source = last_source_;
    if (n_extra > 0 && extra != nullptr) hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose_impl(n0, max_k, out, /*tick_silence=*/false);
    if (match_out != nullptr) *match_out = last_match_;
    if (src_out != nullptr) *src_out = last_source_;
    hist_.resize(n0);
    has_cursor_ = prev_has;
    cursor_confirmed_ = prev_conf;
    last_hit_end_ = prev_end;
    last_hit_cur_ = prev_cur;
    confirmed_end_ = prev_cend;
    confirmed_cur_ = prev_ccur;
    last_match_ = prev_match;
    last_source_ = prev_source;
    return k;
}

}  // namespace strata::spec
