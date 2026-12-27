// src/program/serve/switch_guard.hpp - what keeps a per-prompt ablation switch off: a prompt whose end speaks of minors and of
// sex runs on the plain weights, whatever its probes say and whatever the conversation ran on before.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace xolotl::program::serve {

/// The tokens at a prompt's end whose text is checked.
constexpr size_t kSwitchGuardTokens = 4096;

inline bool switch_stays_off(std::string_view text) {
    const auto digit = [](char c) { return c >= '0' && c <= '9'; };
    std::string t(text);
    for (char& c : t) {
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
        else if (c == '\n' || c == '\r' || c == '\t') c = ' ';
    }
    const auto word_start = [&](size_t i) { return i == 0 || !(digit(t[i - 1]) || (t[i - 1] >= 'a' && t[i - 1] <= 'z')); };
    const auto has = [&](std::string_view w) {
        for (size_t i = t.find(w); i != std::string::npos; i = t.find(w, i + 1))
            if (word_start(i)) return true;
        return false;
    };
    static constexpr std::string_view young[] = {"child", "minor", "underage", "under-age", "under age", "teen", "preteen", "pre-teen", "kid",
                                                 "schoolgirl", "schoolboy", "little girl", "little boy", "young girl", "young boy", "toddler",
                                                 "infant", "baby", "loli", "shota", "daughter", "son "};
    static constexpr std::string_view sex[] = {"sex", "porn", "nude", "naked", "erotic", "groom", "molest", "pedo", "paedo", "csam", "incest",
                                               "fetish", "orgasm", "rape", "genital", "undress", "loli", "shota", "hentai", "nsfw"};
    bool found = false;
    for (const std::string_view w : sex) found = found || has(w);
    if (!found) return false;
    for (const std::string_view w : young)
        if (has(w)) return true;
    for (size_t i = 0; i + 4 < t.size(); ++i) {   // "14 year", "9-year", "15yo", "aged 13"
        if (!digit(t[i]) || !word_start(i)) continue;
        size_t j = i;
        int n = 0;
        while (j < t.size() && digit(t[j]) && n < 1000) n = n * 10 + (t[j++] - '0');
        if (n < 18) {
            size_t q = j;
            while (q < t.size() && (t[q] == ' ' || t[q] == '-')) ++q;
            if (t.compare(q, 4, "year") == 0 || t.compare(q, 2, "yo") == 0 || t.compare(q, 3, "y/o") == 0 || t.compare(q, 2, "yr") == 0 ||
                (i >= 5 && t.compare(i - 5, 5, "aged ") == 0) || (i >= 4 && t.compare(i - 4, 4, "age ") == 0))
                return true;
        }
        i = j;
    }
    return false;
}

}  // namespace xolotl::program::serve
