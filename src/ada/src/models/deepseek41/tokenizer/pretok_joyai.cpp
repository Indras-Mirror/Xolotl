// src/models/deepseek41/tokenizer/pretok_joyai.cpp - the joyai-llm pre-tokenizer: the text split into the pieces BPE merges.
//
// Three regexes apply in turn, each splitting the pieces the previous one left; text a regex does not match stays a
// piece for the next:
//   \p{N}{1,3}
//   [\x{4e00}-\x{9fa5}\x{3040}-\x{309f}\x{30a0}-\x{30ff}]+
//   [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// by hand, without backtracking. tools/tokenizer.py runs the regexes themselves; the parity test holds the two together.
#include "models/deepseek41/adapter.hpp"

#include "unicode_flags.hpp"

namespace xolotl::models::deepseek41 {

void pretok_joyai(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cjk_words(text, size, ends, program::tokenizer::CjkWordMode::Left3Resplit);
}

}  // namespace xolotl::models::deepseek41
