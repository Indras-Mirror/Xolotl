// src/program/grammar/grammar_pattern_set.hpp - the compiled trigger patterns of a grammar state.
#pragma once

#include "basalt/program/grammar/grammar.hpp"

#include <cstddef>
#include <regex>
#include <string>
#include <vector>

namespace basalt::program::grammar {

struct GrammarState::PatternSet {
    std::vector<std::regex> re;
    std::vector<std::string> src;
    std::vector<size_t> max_bytes;   ///< 0: unbounded; else any match has length <= max_bytes[i]
    bool all_bounded = true;
    size_t max_keep = 0;             ///< max(max_bytes[i] - 1) across bounded patterns

    // Where the grammar starts in `input` for pattern i: the first non-empty capture group, else the match itself.
    size_t find(size_t i, const std::string& input, size_t lo) const {
        auto start_of = [lo](const std::smatch& m) {
            for (size_t g = 1; g < m.size(); ++g) {
                if (m.length(g) > 0) return lo + (size_t) m.position(g);
            }
            return lo + (size_t) m.position(0);
        };
        const std::string& p = src[i];
        std::smatch m;
        if (lo == 0 && !p.empty() && p.front() == '^' && p.back() == '$' && std::regex_match(input, m, re[i]))
            return start_of(m);
        if (std::regex_search(input.cbegin() + (std::ptrdiff_t) lo, input.cend(), m, re[i]))
            return start_of(m);
        return std::string::npos;
    }
};

}  // namespace basalt::program::grammar
