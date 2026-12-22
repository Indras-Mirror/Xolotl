// src/program/grammar/schema_free_text.cpp - free-text rules for raw XML-style tool parameter values.
#include "schema_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace basalt::program::grammar {
namespace {

std::string hex_escape(unsigned char c) {
    static const char* h = "0123456789abcdef";
    return std::string("\\x") + h[c >> 4] + h[c & 15];
}

// The UTF-8 characters of `s`: a grammar's literals and classes read characters, not bytes.
std::vector<std::string> utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        size_t n = 1;
        while (i + n < s.size() && ((unsigned char) s[i + n] & 0xC0) == 0x80) ++n;
        out.push_back(s.substr(i, n));
        i += n;
    }
    return out;
}

std::string join_alts(const std::vector<std::string>& v, const std::string& sep) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) out += sep;
        out += v[i];
    }
    return out;
}

const std::string kWhitespace = " \t\r\n";

void add_leading_step(std::vector<std::string>& lead, std::vector<std::string>& brace, const std::string& prefix,
                      const std::string& ch, size_t next) {
    const std::string lit = gbnf_format_literal(ch);
    const std::string id = std::to_string(next);
    const bool space = ch.size() == 1 && kWhitespace.find(ch[0]) != std::string::npos;
    if (ch == "{") {
        lead.push_back(lit + " " + prefix + "brace-" + id);
    } else {
        lead.push_back(lit + " " + prefix + (space ? "lead-" : "") + id);
    }
    if (ch != "\"" && ch != "}") {
        brace.push_back(lit + " " + prefix + (space ? "brace-" : "") + id);
    }
}

// In a text-or-object union a leading '{' belongs to the JSON branch only when followed by '"' or '}' (ignoring
// ASCII whitespace). Keep the tag automaton active through leading whitespace and any whitespace after '{', then
// continue in the normal text rule after any other non-whitespace character.
void add_leading_rule(SchemaConverter& c, std::vector<std::string>& lead, std::vector<std::string>& brace,
                      const std::string& prefix, const std::set<std::string>& alpha, const std::string& excluded,
                      size_t state, bool can_end) {
    for (char ch : kWhitespace)
        if (!alpha.count(std::string(1, ch))) add_leading_step(lead, brace, prefix, std::string(1, ch), 0);
    if (!alpha.count("{")) lead.push_back("\"{\" " + prefix + "brace-0");
    lead.push_back("[^" + excluded + "\\x7b\\x20\\x09\\x0d\\x0a] " + prefix + "0");
    brace.push_back("[^" + excluded + "\\x22\\x7d\\x20\\x09\\x0d\\x0a] " + prefix + "0");
    if (can_end) {
        lead.push_back("\"\"");
        brace.push_back("\"\"");
    }
    c.add_rule(prefix + "lead-" + std::to_string(state), join_alts(lead, " | "));
    c.add_rule(prefix + "brace-" + std::to_string(state), join_alts(brace, " | "));
}

// Text that never contains the closing tag: a KMP automaton over the tag's characters, one rule per matched length.
// The tag's last character is the one move the automaton refuses.
std::string add_free_text(SchemaConverter& c, const std::string& tag, bool reserve_object) {
    const std::vector<std::string> chars = utf8_chars(tag);
    size_t n = chars.size();
    std::set<std::string> alpha(chars.begin(), chars.end());
    std::string excluded;
    for (const std::string& a : alpha) excluded += a.size() == 1 ? hex_escape((unsigned char) a[0]) : a;
    for (size_t i = 0; i < n; ++i) {
        std::vector<std::string> alts, lead, brace;
        for (const std::string& a : alpha) {
            std::vector<std::string> seen(chars.begin(), chars.begin() + (std::ptrdiff_t) i);
            seen.push_back(a);
            size_t k = (std::min)(seen.size(), n);
            while (k > 0 && !std::equal(chars.begin(), chars.begin() + (std::ptrdiff_t) k, seen.end() - (std::ptrdiff_t) k)) --k;
            if (k == n) continue;
            alts.push_back(gbnf_format_literal(a) + " free-text-" + std::to_string(k));
            if (reserve_object) add_leading_step(lead, brace, "free-text-", a, k);
        }
        alts.push_back("[^" + excluded + "] free-text-0");
        alts.push_back("\"\"");
        c.add_rule("free-text-" + std::to_string(i), join_alts(alts, " | "));
        if (reserve_object) add_leading_rule(c, lead, brace, "free-text-", alpha, excluded, i, true);
    }
    return reserve_object ? "free-text-lead-0" : "free-text-0";
}

// Text that never contains any of `tags`: an Aho-Corasick automaton over the tags' characters, one rule per trie
// node; the move that would complete a tag is the one refused. The text may not end in a state reached by one of
// `no_end`. For the Qwen form the tags are the sequences that really end a value, so a value may hold a literal
// closing tag (an XML file, code that prints the tag), the way the output parser reads it.
std::string add_free_text_any(SchemaConverter& c, const std::vector<std::string>& tags, const std::string& prefix,
                              const std::vector<std::string>& no_end, bool reserve_object, const std::string& close) {
    std::vector<std::map<std::string, int>> go(1);
    std::vector<bool> term(1, false);
    std::set<std::string> alpha;
    for (const std::string& t : tags) {
        int s = 0;
        for (const std::string& ch : utf8_chars(t)) {
            alpha.insert(ch);
            auto it = go[(size_t) s].find(ch);
            if (it == go[(size_t) s].end()) {
                go.emplace_back();
                term.push_back(false);
                const int nxt = (int) go.size() - 1;
                go[(size_t) s][ch] = nxt;
                s = nxt;
            } else {
                s = it->second;
            }
        }
        term[(size_t) s] = true;
    }
    const std::string close_whitespace = " \t\r\n\v\f";
    for (char ch : close_whitespace) alpha.insert(std::string(1, ch));
    const size_t n = go.size();
    std::vector<int> fail(n, 0);
    std::vector<std::map<std::string, int>> delta(n);
    std::vector<int> order;
    for (const std::string& a : alpha) {
        auto it = go[0].find(a);
        delta[0][a] = it == go[0].end() ? 0 : it->second;
        if (it != go[0].end()) order.push_back(it->second);
    }
    for (size_t qi = 0; qi < order.size(); ++qi) {             // breadth first: a node's failure link is shallower
        const int s = order[qi];
        if (term[(size_t) fail[(size_t) s]]) term[(size_t) s] = true;
        for (const std::string& a : alpha) {
            auto it = go[(size_t) s].find(a);
            if (it != go[(size_t) s].end()) {
                fail[(size_t) it->second] = delta[(size_t) fail[(size_t) s]][a];
                delta[(size_t) s][a] = it->second;
                order.push_back(it->second);
            } else {
                delta[(size_t) s][a] = delta[(size_t) fail[(size_t) s]][a];
            }
        }
    }
    // The parser looks past whitespace following a close, even if the tag was inline. Its terminator therefore
    // remains possible across that whitespace. Keep a distinct line-close state for the strict final-state check.
    auto state_of = [&](const std::string& text) {
        int state = 0;
        for (const std::string& ch : utf8_chars(text)) state = go[(size_t) state].at(ch);
        return state;
    };
    for (const std::string& tag : {close, "\n" + close}) {
        const int closed = state_of(tag), padded = state_of(tag + "\n");
        for (char ch : close_whitespace) {
            delta[(size_t) closed][std::string(1, ch)] = padded;
            delta[(size_t) padded][std::string(1, ch)] = padded;
        }
    }
    std::string excluded;
    for (const std::string& a : alpha) excluded += a.size() == 1 ? hex_escape((unsigned char) a[0]) : a;
    // the value is always followed by its close, so a text ending in a `no_end` sequence would read the close twice
    std::vector<bool> nonfinal(n, false);
    for (const std::string& t : no_end) {
        int s = 0;
        for (const std::string& ch : utf8_chars(t)) {
            auto it = delta[(size_t) s].find(ch);
            s = it == delta[(size_t) s].end() ? 0 : it->second;
        }
        nonfinal[(size_t) s] = true;
    }
    for (size_t s = 0; s < n; ++s) {
        if (term[s]) continue;
        std::vector<std::string> alts, lead, brace;
        for (const std::string& a : alpha) {
            const int t = delta[s][a];
            if (term[(size_t) t]) continue;
            alts.push_back(gbnf_format_literal(a) + " " + prefix + std::to_string(t));
            if (reserve_object) add_leading_step(lead, brace, prefix, a, (size_t) t);
        }
        alts.push_back("[^" + excluded + "] " + prefix + "0");
        if (!nonfinal[s]) alts.push_back("\"\"");
        c.add_rule(prefix + std::to_string(s), join_alts(alts, " | "));
        if (reserve_object) add_leading_rule(c, lead, brace, prefix, alpha, excluded, s, !nonfinal[s]);
    }
    return prefix + (reserve_object ? "lead-0" : "0");
}

}  // namespace

std::string free_text_rule(SchemaConverter& c, const std::string& text_end, const std::string& param_close,
                           const std::string& param_open, const std::string& fn_close, bool strict, bool reserve_object) {
    const std::string nl_close = "\n" + text_end + "\n";
    if (text_end.empty() || param_close != nl_close || param_open.empty() || fn_close.empty())
        return strict ? std::string() : add_free_text(c, text_end, reserve_object);
    // A real value close can be inline as well as on its own line. The output parser ignores intervening whitespace.
    // When required parameters remain, also rule out any closing tag after a parameter's close on its own line,
    // and a value ending in a close on its own line, so the model must write the remaining parameters.
    const std::string fn_end = strict ? fn_close.substr(0, 2) : fn_close;
    std::vector<std::string> tags;
    for (const std::string& close : {text_end, text_end + "\n", nl_close}) {
        tags.push_back(close + param_open);
        tags.push_back(close + (close == nl_close ? fn_end : fn_close));
    }
    const std::vector<std::string> no_end = strict ? std::vector<std::string>{nl_close.substr(0, nl_close.size() - 1)} :
                                                    std::vector<std::string>{};
    return add_free_text_any(c, tags, strict ? "free-text-s-" : "free-text-x-", no_end, reserve_object, text_end);
}

}  // namespace basalt::program::grammar
