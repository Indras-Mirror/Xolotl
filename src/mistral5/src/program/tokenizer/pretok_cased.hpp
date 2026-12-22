// src/program/tokenizer/pretok_cased.hpp - the pre-tokenizer of the cased-letter expressions (OpenAI's o200k and its
// relatives): the text split into the pieces BPE merges, the alternatives tried in order at each position, the first that
// matches taking its piece:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   \p{N}{1,3}
//    ?[^\s\p{L}\p{N}]+[\r\n/]*
//   \s*[\r\n]+
//   \s+(?!\S)
//   \s+
// The contractions are optional (`contractions`), and the digits may go in groups of three from the run's end
// (`right_digits`: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))). The letters' case classes are the Unicode categories; letters,
// numbers, marks and whitespace come from the shared table.
#pragma once

#include <cstddef>
#include <vector>

namespace xolotl::program::tokenizer {

struct CasedSplit {
    bool contractions = true;    ///< the (?i:'s|'t|'re|'ve|'m|'ll|'d)? suffix of the letter alternatives
    bool right_digits = false;   ///< digit runs in groups of three from their end
};

/// The byte offsets where the pieces of `text` end.
void pretok_cased(const char* text, size_t size, std::vector<size_t>& ends, const CasedSplit& how);

}  // namespace xolotl::program::tokenizer
