// src/program/grammar/grammar_parse.cpp - the GBNF parser: rule checks (nullable rules, recursion cycles) and Grammar::make, parse and from_rules.
#include "basalt/program/grammar/grammar.hpp"

#include "grammar_internal.hpp"

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::program::grammar {

namespace {

constexpr uint32_t kMaxRepetition = 2000;

bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_word(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '-' || is_digit(c); }

using Rule = std::vector<Element>;

// --------------------------------------------------------------------------------------------- parser

// Computes which rules can derive the empty string (transitively) in O(V + E).
std::vector<bool> compute_nullable(const std::vector<Rule>& rules) {
    const size_t n = rules.size();
    std::vector<bool> nullable(n, false);
    struct AltInfo {
        size_t owner;
        size_t remaining;
    };
    std::vector<AltInfo> alts;
    std::vector<std::vector<size_t>> ref_to_alts(n);
    std::vector<size_t> queue;

    for (size_t r = 0; r < n; ++r) {
        const Rule& rule = rules[r];
        size_t i = 0;
        while (i < rule.size()) {
            bool has_terminal = false;
            std::vector<uint32_t> refs;
            while (i < rule.size() && !end_of_seq(rule[i])) {
                if (rule[i].type == ElemType::RuleRef) {
                    refs.push_back(rule[i].value);
                } else {
                    has_terminal = true;
                }
                ++i;
            }
            if (!has_terminal) {
                std::sort(refs.begin(), refs.end());
                refs.erase(std::unique(refs.begin(), refs.end()), refs.end());
                if (refs.empty()) {
                    if (!nullable[r]) {
                        nullable[r] = true;
                        queue.push_back(r);
                    }
                } else {
                    const size_t alt_id = alts.size();
                    alts.push_back({r, refs.size()});
                    for (uint32_t target : refs) ref_to_alts[target].push_back(alt_id);
                }
            }
            if (i < rule.size() && rule[i].type == ElemType::Alt) ++i;
            else break;
        }
    }

    for (size_t head = 0; head < queue.size(); ++head) {
        const size_t r = queue[head];
        for (size_t alt_id : ref_to_alts[r]) {
            AltInfo& info = alts[alt_id];
            if (info.remaining > 0 && --info.remaining == 0 && !nullable[info.owner]) {
                nullable[info.owner] = true;
                queue.push_back(info.owner);
            }
        }
    }
    return nullable;
}

// Iterative Tarjan strongly connected components in O(V + E).
std::vector<uint32_t> compute_sccs(size_t n, const std::vector<std::vector<uint32_t>>& adj) {
    std::vector<uint32_t> index(n, UINT32_MAX), low(n, 0), scc(n, UINT32_MAX);
    std::vector<uint8_t> on_stack(n, 0);
    std::vector<uint32_t> tarjan_stk;
    struct Frame {
        uint32_t u;
        size_t edge;
    };
    std::vector<Frame> call_stk;
    uint32_t next_idx = 0, next_scc = 0;

    for (uint32_t start = 0; start < (uint32_t) n; ++start) {
        if (index[start] != UINT32_MAX) continue;
        index[start] = low[start] = next_idx++;
        tarjan_stk.push_back(start);
        on_stack[start] = 1;
        call_stk.push_back({start, 0});

        while (!call_stk.empty()) {
            Frame& f = call_stk.back();
            const uint32_t u = f.u;
            if (f.edge < adj[u].size()) {
                const uint32_t v = adj[u][f.edge++];
                if (index[v] == UINT32_MAX) {
                    index[v] = low[v] = next_idx++;
                    tarjan_stk.push_back(v);
                    on_stack[v] = 1;
                    call_stk.push_back({v, 0});
                } else if (on_stack[v]) {
                    if (index[v] < low[u]) low[u] = index[v];
                }
            } else {
                call_stk.pop_back();
                if (!call_stk.empty()) {
                    const uint32_t p = call_stk.back().u;
                    if (low[u] < low[p]) low[p] = low[u];
                }
                if (low[u] == index[u]) {
                    for (;;) {
                        const uint32_t w = tarjan_stk.back();
                        tarjan_stk.pop_back();
                        on_stack[w] = 0;
                        scc[w] = next_scc;
                        if (w == u) break;
                    }
                    ++next_scc;
                }
            }
        }
    }
    return scc;
}

// Throws if a rule refers to a rule that is not defined or if any rule is left-recursive.
// A left-call cycle that pushes a return frame would grow Arena::closure() stacks without bound; direct leftmost
// cycles (every edge at index 0) are rejected as well. Pure tail recursion after a nullable prefix (as in `([x]*)*`)
// does not push a return frame and terminates cleanly via closure deduplication.
void check_rules(const std::vector<Rule>& rules, const std::function<std::string(uint32_t)>& name_of) {
    for (const Rule& r : rules) {
        if (r.empty() || r.back().type != ElemType::End) throw std::runtime_error("undefined rule");
    }
    for (const Rule& r : rules) {
        for (const Element& e : r) {
            if (e.type == ElemType::RuleRef && (e.value >= rules.size() || rules[e.value].empty()))
                throw std::runtime_error("undefined rule identifier '" + name_of(e.value) + "'");
        }
    }
    const std::vector<bool> may_be_empty = compute_nullable(rules);
    std::vector<std::vector<uint32_t>> left_adj(rules.size());
    std::vector<std::vector<uint32_t>> start_adj(rules.size());
    std::vector<std::pair<uint32_t, uint32_t>> push_edges;

    for (size_t r = 0; r < rules.size(); ++r) {
        const Rule& rule = rules[r];
        bool descend = true;
        bool at_start = true;
        for (size_t k = 0; k < rule.size(); ++k) {
            const Element& e = rule[k];
            if (e.type == ElemType::RuleRef && descend) {
                left_adj[r].push_back(e.value);
                if (at_start) start_adj[r].push_back(e.value);
                if (k + 1 < rule.size() && !end_of_seq(rule[k + 1])) {
                    push_edges.emplace_back((uint32_t) r, e.value);
                }
                at_start = false;
                if (!may_be_empty[e.value]) descend = false;
            } else if (end_of_seq(e)) {
                descend = true;
                at_start = true;
            } else {
                descend = false;
                at_start = false;
            }
        }
    }

    const std::vector<uint32_t> left_scc = compute_sccs(rules.size(), left_adj);
    for (const auto& edge : push_edges) {
        if (left_scc[edge.first] == left_scc[edge.second]) {
            throw std::runtime_error("left recursion in rule '" + name_of(edge.first) + "'");
        }
    }
    const std::vector<uint32_t> start_scc = compute_sccs(rules.size(), start_adj);
    for (size_t u = 0; u < rules.size(); ++u) {
        for (uint32_t v : start_adj[u]) {
            if (start_scc[u] == start_scc[v]) {
                throw std::runtime_error("left recursion in rule '" + name_of((uint32_t) u) + "'");
            }
        }
    }
}

}  // namespace

class GrammarParser {
public:
    std::vector<Rule> rules;
    std::map<std::string, uint32_t> ids;
    ParseOptions opt;

    void run(const std::string& text) {
        src_ = text.c_str();
        const char* pos = space(src_, true);
        while (*pos) pos = parse_rule(pos);
        if (!ids.count(opt.root)) throw std::runtime_error("no " + opt.root + " rule");
        check_rules(rules, [this](uint32_t id) { return name_of(id); });
    }

private:
    const char* src_ = nullptr;

    std::string name_of(uint32_t id) const {
        for (const auto& kv : ids) if (kv.second == id) return kv.first;
        return "?";
    }
    static std::runtime_error fail(const std::string& what, const char* at) {
        std::string ctx(at, (std::min<size_t>)(std::char_traits<char>::length(at), 24));
        return std::runtime_error(what + " at '" + ctx + "'");
    }

    uint32_t symbol(const std::string& name) {
        uint32_t next = (uint32_t) ids.size();
        return ids.emplace(name, next).first->second;
    }
    uint32_t fresh(const std::string& base) {
        uint32_t next = (uint32_t) ids.size();
        ids[base + "_" + std::to_string(next)] = next;
        return next;
    }
    void set_rule(uint32_t id, const Rule& r) {
        if (rules.size() <= id) rules.resize(id + 1);
        rules[id] = r;
    }

    static const char* space(const char* p, bool newline_ok) {
        while (*p == ' ' || *p == '\t' || *p == '#' || (newline_ok && (*p == '\r' || *p == '\n'))) {
            if (*p == '#') {
                while (*p && *p != '\r' && *p != '\n') ++p;
            } else {
                ++p;
            }
        }
        return p;
    }
    static const char* name(const char* p) {
        const char* s = p;
        while (is_word(*p)) ++p;
        if (p == s) throw fail("expecting name", s);
        return p;
    }
    static const char* integer(const char* p) {
        const char* s = p;
        while (is_digit(*p)) ++p;
        if (p == s) throw fail("expecting integer", s);
        return p;
    }
    static uint64_t to_u64(const char* b, const char* e) {
        uint64_t v = 0;
        for (; b < e; ++b) {
            v = v * 10 + (uint64_t) (*b - '0');
            if (v > (1ull << 40)) throw fail("integer too large", b);
        }
        return v;
    }
    static std::pair<uint32_t, const char*> hex(const char* p, int n) {
        uint32_t v = 0;
        const char* s = p;
        for (int i = 0; i < n; ++i, ++p) {
            char c = *p;
            v <<= 4;
            if (c >= 'a' && c <= 'f') v += (uint32_t) (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v += (uint32_t) (c - 'A' + 10);
            else if (is_digit(c)) v += (uint32_t) (c - '0');
            else throw fail("expecting hex digits", s);
        }
        return {v, p};
    }
    // One (possibly escaped) character; plain text is read as UTF-8.
    static std::pair<uint32_t, const char*> character(const char* p) {
        if (*p == '\\') {
            switch (p[1]) {
                case 'x': return hex(p + 2, 2);
                case 'u': return hex(p + 2, 4);
                case 'U': return hex(p + 2, 8);
                case 't': return {'\t', p + 2};
                case 'r': return {'\r', p + 2};
                case 'n': return {'\n', p + 2};
                case '\\': case '"': case '[': case ']': case '-': return {(uint32_t) (unsigned char) p[1], p + 2};
                default: throw fail("unknown escape", p);
            }
        }
        if (!*p) throw std::runtime_error("unexpected end of input");
        unsigned char c = (unsigned char) *p;
        int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (len == 0) throw fail("invalid UTF-8", p);
        uint32_t v = len == 1 ? c : c & (0xFFu >> (len + 1));
        for (int i = 1; i < len; ++i) {
            if (((unsigned char) p[i] & 0xC0) != 0x80) throw fail("invalid UTF-8", p);
            v = (v << 6) | ((unsigned char) p[i] & 0x3F);
        }
        static constexpr uint32_t kMinCp[5] = {0, 0, 0x80, 0x800, 0x10000};
        if (v < kMinCp[len] || v > 0x10FFFF || (v >= 0xD800 && v <= 0xDFFF)) throw fail("invalid UTF-8", p);
        return {v, p + len};
    }

    // <[id]> or <name>; a name is looked up through the resolver.
    std::pair<uint32_t, const char*> token(const char* src) {
        const char* p = src;
        if (*p != '<') throw fail("expecting '<'", p);
        ++p;
        if (*p == '[') {
            ++p;
            const char* ie = integer(p);
            uint64_t id = to_u64(p, ie);
            if (id > UINT32_MAX) throw fail("token id is too big", p);
            p = ie;
            if (*p != ']') throw fail("expecting ']'", p);
            ++p;
            if (*p != '>') throw fail("expecting '>'", p);
            return {(uint32_t) id, p + 1};
        }
        if (!opt.token) throw fail("no vocabulary to look up the token", src);
        while (*p && *p != '>') ++p;
        if (*p != '>') throw fail("expecting '>'", p);
        ++p;
        uint32_t id = 0;
        if (!opt.token(std::string_view(src, (size_t) (p - src)), id))
            throw std::runtime_error("invalid token '" + std::string(src, (size_t) (p - src)) + "'");
        return {id, p};
    }

    const char* parse_rule(const char* p) {
        const char* name_end = name(p);
        std::string nm(p, name_end);
        const char* pos = space(name_end, false);
        uint32_t id = symbol(nm);
        if (!(pos[0] == ':' && pos[1] == ':' && pos[2] == '=')) throw fail("expecting ::=", pos);
        pos = space(pos + 3, true);
        pos = alternates(pos, nm, id, false);
        if (*pos == '\r') pos += pos[1] == '\n' ? 2 : 1;
        else if (*pos == '\n') ++pos;
        else if (*pos) throw fail("expecting newline or end", pos);
        return space(pos, true);
    }

    const char* alternates(const char* p, const std::string& rule_name, uint32_t id, bool nested) {
        Rule rule;
        const char* pos = sequence(p, rule_name, rule, nested);
        while (*pos == '|') {
            rule.push_back({ElemType::Alt, 0});
            pos = space(pos + 1, true);
            pos = sequence(pos, rule_name, rule, nested);
        }
        rule.push_back({ElemType::End, 0});
        set_rule(id, rule);
        return pos;
    }

    const char* sequence(const char* p, const std::string& rule_name, Rule& rule, bool nested) {
        size_t last_start = rule.size();
        const char* pos = p;
        uint64_t n_prev = 1;

        // S{m,n} becomes m copies of S followed by a chain of n-m optional S rules; S* and S+ use one recursive rule.
        auto repeat = [&](uint64_t min_t, uint64_t max_t) {
            bool no_max = max_t == UINT64_MAX;
            if (!no_max && max_t < min_t) throw std::runtime_error("repetition minimum exceeds maximum");
            if (last_start == rule.size()) throw fail("expecting an item before a repetition", pos);
            Rule prev(rule.begin() + (std::ptrdiff_t) last_start, rule.end());
            uint64_t total = 1;
            if (!no_max && max_t > 0) total = max_t;
            else if (min_t > 0) total = min_t;
            if (total > 1 && total > kMaxRepetition / (std::max<uint64_t>)(1, n_prev))
                throw std::runtime_error("repetition is too large");
            if (min_t == 0) {
                rule.resize(last_start);
            } else {
                for (uint64_t i = 1; i < min_t; ++i) rule.insert(rule.end(), prev.begin(), prev.end());
            }
            uint32_t last_rec = 0;
            uint64_t n_opt = no_max ? 1 : max_t - min_t;
            Rule rec(prev);
            for (uint64_t i = 0; i < n_opt; ++i) {
                rec.resize(prev.size());
                uint32_t rec_id = fresh(rule_name);
                if (i > 0 || no_max) rec.push_back({ElemType::RuleRef, no_max ? rec_id : last_rec});
                rec.push_back({ElemType::Alt, 0});
                rec.push_back({ElemType::End, 0});
                set_rule(rec_id, rec);
                last_rec = rec_id;
            }
            if (n_opt > 0) rule.push_back({ElemType::RuleRef, last_rec});
            n_prev = (total > 0 && n_prev > kMaxRepetition / total) ? kMaxRepetition : (n_prev * total);
        };

        while (*pos) {
            if (*pos == '"') {
                ++pos;
                last_start = rule.size();
                n_prev = 1;
                while (*pos != '"') {
                    if (!*pos) throw std::runtime_error("unexpected end of input");
                    auto c = character(pos);
                    pos = c.second;
                    rule.push_back({ElemType::Char, c.first});
                }
                pos = space(pos + 1, nested);
            } else if (*pos == '[') {
                ++pos;
                ElemType start = ElemType::Char;
                if (*pos == '^') {
                    ++pos;
                    start = ElemType::CharNot;
                }
                last_start = rule.size();
                n_prev = 1;
                while (*pos != ']') {
                    if (!*pos) throw std::runtime_error("unexpected end of input");
                    auto c = character(pos);
                    pos = c.second;
                    rule.push_back({last_start < rule.size() ? ElemType::CharAlt : start, c.first});
                    if (pos[0] == '-' && pos[1] != ']') {
                        if (!pos[1]) throw std::runtime_error("unexpected end of input");
                        auto hi = character(pos + 1);
                        pos = hi.second;
                        rule.push_back({ElemType::CharRngUpper, hi.first});
                    }
                }
                pos = space(pos + 1, nested);
            } else if (*pos == '<' || *pos == '!') {
                ElemType type = ElemType::Token;
                if (*pos == '!') {
                    type = ElemType::TokenNot;
                    ++pos;
                }
                auto t = token(pos);
                last_start = rule.size();
                n_prev = 1;
                rule.push_back({type, t.first});
                pos = space(t.second, nested);
            } else if (is_word(*pos)) {
                const char* e = name(pos);
                uint32_t ref = symbol(std::string(pos, e));
                pos = space(e, nested);
                last_start = rule.size();
                n_prev = 1;
                rule.push_back({ElemType::RuleRef, ref});
            } else if (*pos == '(') {
                pos = space(pos + 1, true);
                size_t before = ids.size();
                uint32_t sub = fresh(rule_name);
                pos = alternates(pos, rule_name, sub, true);
                n_prev = (std::max<uint64_t>)(1, ids.size() - before);
                last_start = rule.size();
                rule.push_back({ElemType::RuleRef, sub});
                if (*pos != ')') throw fail("expecting ')'", pos);
                pos = space(pos + 1, nested);
            } else if (*pos == '.') {
                last_start = rule.size();
                n_prev = 1;
                rule.push_back({ElemType::CharAny, 0});
                pos = space(pos + 1, nested);
            } else if (*pos == '*') {
                pos = space(pos + 1, nested);
                repeat(0, UINT64_MAX);
            } else if (*pos == '+') {
                pos = space(pos + 1, nested);
                repeat(1, UINT64_MAX);
            } else if (*pos == '?') {
                pos = space(pos + 1, nested);
                repeat(0, 1);
            } else if (*pos == '{') {
                pos = space(pos + 1, nested);
                if (!is_digit(*pos)) throw fail("expecting an integer", pos);
                const char* ie = integer(pos);
                uint64_t min_t = to_u64(pos, ie);
                pos = space(ie, nested);
                uint64_t max_t = UINT64_MAX;
                if (*pos == '}') {
                    max_t = min_t;
                    pos = space(pos + 1, nested);
                } else if (*pos == ',') {
                    pos = space(pos + 1, nested);
                    if (is_digit(*pos)) {
                        const char* je = integer(pos);
                        max_t = to_u64(pos, je);
                        pos = space(je, nested);
                    }
                    if (*pos != '}') throw fail("expecting '}'", pos);
                    pos = space(pos + 1, nested);
                } else {
                    throw fail("expecting ','", pos);
                }
                if (max_t < min_t) throw std::runtime_error("repetition minimum exceeds maximum");
                if (min_t > kMaxRepetition) throw std::runtime_error("repetition is too large");
                if (max_t != UINT64_MAX && max_t > kMaxRepetition) max_t = UINT64_MAX;
                repeat(min_t, max_t);
            } else {
                break;
            }
        }
        return pos;
    }
};

std::shared_ptr<const Grammar> Grammar::make(const std::vector<std::vector<Element>>& rules,
                                             std::map<std::string, uint32_t> ids, uint32_t root) {
    auto g = std::make_shared<Grammar>();
    g->root_ = root;
    g->symbols_ = std::move(ids);
    for (const Rule& r : rules) {
        g->rule_start_.push_back((uint32_t) g->elems_.size());
        g->elems_.insert(g->elems_.end(), r.begin(), r.end());
    }
    // Partition [0, 0x10FFFF] into equivalence classes whose code points match the same grammar elements.
    std::vector<uint32_t> bp = {0u, 0x80u, 0x110000u};
    for (size_t i = 0; i < g->elems_.size(); ++i) {
        const ElemType ty = g->elems_[i].type;
        if (ty == ElemType::Char || ty == ElemType::CharNot || ty == ElemType::CharAlt) {
            const uint32_t lo = g->elems_[i].value;
            uint32_t hi = lo;
            if (i + 1 < g->elems_.size() && g->elems_[i + 1].type == ElemType::CharRngUpper) hi = g->elems_[++i].value;
            if (lo <= hi && lo <= 0x10FFFFu) {
                bp.push_back(lo);
                if (hi < 0x10FFFFu) bp.push_back(hi + 1);
            }
        }
    }
    std::sort(bp.begin(), bp.end());
    bp.erase(std::unique(bp.begin(), bp.end()), bp.end());
    g->class_rep_.reserve(bp.size() - 1);
    for (size_t k = 0; k + 1 < bp.size(); ++k) {
        const uint32_t lo = bp[k], hi = bp[k + 1];
        g->class_rep_.push_back(lo);
        if (lo < 0x80u) {
            const uint32_t end = (std::min)(hi, 0x80u);
            for (uint32_t c = lo; c < end; ++c) g->ascii_cls_[c] = (uint16_t) k;
        } else if (lo == 0x80u) {
            g->wide_base_ = (uint32_t) k;
        } else {
            g->wide_bp_.push_back(lo);
        }
    }
    g->n_classes_ = (uint32_t) g->class_rep_.size();
    return g;
}

std::shared_ptr<const Grammar> Grammar::parse(const std::string& gbnf, std::string& err) {
    return parse(gbnf, err, ParseOptions{});
}

std::shared_ptr<const Grammar> Grammar::parse(const std::string& gbnf, std::string& err, const ParseOptions& opt) {
    // The parser walks the text as a C string; a raw NUL (a generator that forgot to escape, e.g. a decoded \u0000
    // from a JSON pattern) would otherwise surface as a cryptic "unexpected end of input" at the byte.
    if (gbnf.find('\0') != std::string::npos) {
        err = "grammar: the grammar text contains a raw NUL byte";
        return nullptr;
    }
    GrammarParser p;
    p.opt = opt;
    try {
        p.run(gbnf);
    } catch (const std::exception& e) {
        err = std::string("grammar: ") + e.what();
        return nullptr;
    }
    return make(p.rules, p.ids, p.ids.at(opt.root));
}

std::shared_ptr<const Grammar> Grammar::from_rules(const std::vector<std::vector<Element>>& rules, uint32_t root,
                                                   std::string& err) {
    try {
        if (root >= rules.size()) throw std::runtime_error("no root rule");
        check_rules(rules, [](uint32_t id) { return std::to_string(id); });
    } catch (const std::exception& e) {
        err = std::string("grammar: ") + e.what();
        return nullptr;
    }
    return make(rules, {}, root);
}

}  // namespace basalt::program::grammar
