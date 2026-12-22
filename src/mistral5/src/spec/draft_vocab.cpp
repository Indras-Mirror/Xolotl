// src/spec/draft_vocab.cpp - a drafter's draft vocabulary file (see draft_vocab.hpp).
#include "xolotl/spec/draft_vocab.hpp"

#include "xolotl/platform/file.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>

namespace xolotl::spec {

namespace {

// A whole decimal span: digits only, at most 9 of them.
bool decimal(const std::string& w, long& v) {
    if (w.empty() || w.size() > 9) return false;
    v = 0;
    for (const char ch : w) {
        if (ch < '0' || ch > '9') return false;
        v = v * 10 + (ch - '0');
    }
    return true;
}

}  // namespace

std::string read_draft_vocab(const std::string& path, bool given, int n_vocab, int chunk, int min_ids,
                             std::vector<int32_t>& ids, std::string& note) {
    ids.clear();
    note.clear();
    std::FILE* f = xolotl::platform::open_file_utf8(path, "rb");
    if (!f) return given ? "cannot open" : "";
    std::string text;
    char buf[1 << 16];
    for (size_t got; (got = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, got);
    const bool read_ok = std::ferror(f) == 0;
    std::fclose(f);
    if (!read_ok) return "read error";

    std::vector<std::string> lines;
    for (size_t at = 0; at < text.size();) {
        const size_t eol = std::min(text.find('\n', at), text.size());
        lines.push_back(text.substr(at, eol - at));
        at = eol + 1;
    }
    // the vocabulary the list names, read before any id is judged against this one
    long made_for = -1;
    for (const std::string& line : lines) {
        if (line.empty() || line[0] != '#') continue;
        for (size_t p = line.find("n_vocab="); p != std::string::npos; p = line.find("n_vocab=", p + 8)) {
            size_t q = p + 8;   // every field: digits, then the line's end, a space or a closing parenthesis
            while (q < line.size() && line[q] >= '0' && line[q] <= '9') ++q;
            long v = -1;
            const bool ended = q == line.size() || std::isspace((unsigned char) line[q]) || line[q] == ')';
            if (!ended || !decimal(line.substr(p + 8, q - p - 8), v) || (made_for >= 0 && v != made_for))
                return "its n_vocab header is not one whole number";
            made_for = v;
        }
    }
    if (made_for >= 0 && made_for != n_vocab) {
        if (given)
            return "made for a vocabulary of " + std::to_string(made_for) + " tokens, this pack has " + std::to_string(n_vocab);
        note = "for " + std::to_string(made_for) + " tokens, the pack has " + std::to_string(n_vocab);
        return "";
    }

    std::vector<int32_t> rank;
    std::vector<char> seen((size_t) n_vocab, 0);
    for (const std::string& line : lines) {
        if (!line.empty() && line[0] == '#') continue;
        for (size_t i = 0; i < line.size();) {
            if (std::isspace((unsigned char) line[i])) {
                ++i;
                continue;
            }
            size_t j = i;
            while (j < line.size() && !std::isspace((unsigned char) line[j])) ++j;
            const std::string word = line.substr(i, j - i);
            i = j;
            long id = -1;
            if (!decimal(word, id)) return "'" + word + "' is not a token id";
            if (id >= n_vocab || seen[(size_t) id]) return "token " + word + " is out of range or repeated";
            seen[(size_t) id] = 1;
            rank.push_back((int32_t) id);
        }
    }
    if (rank.size() < (size_t) min_ids) return "fewer than " + std::to_string(min_ids) + " tokens";

    const int K = (int) rank.size(), chunks = (K + chunk - 1) / chunk;
    const auto cap = [&](int k) { return k + 1 < chunks ? chunk : K - chunk * (chunks - 1); };
    std::vector<int> fill((size_t) chunks, 0);
    ids.assign((size_t) K, 0);
    int c = 0;
    for (int i = 0; i < K; ++i) {
        while (fill[(size_t) c] >= cap(c)) c = (c + 1) % chunks;
        ids[(size_t) c * chunk + (size_t) fill[(size_t) c]++] = rank[(size_t) i];
        c = (c + 1) % chunks;
    }
    return "";
}

}  // namespace xolotl::spec
