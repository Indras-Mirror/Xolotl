// include/basalt/spec/draft_vocab.hpp - a drafter's draft vocabulary file (data/draft-vocab): the tokens its head scores.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::spec {

/// Reads a draft vocabulary: token ids, most used first, whitespace-separated; `#` lines are comments, and any
/// `n_vocab=N` field in them names the vocabulary the list was made for. `given`: the path came from --draft-vocab (an
/// unreadable file or a list for another vocabulary is an error) rather than being the engine's shipped list (then
/// either leaves `ids` empty, with `note` saying why when the list is for another vocabulary). On success `ids` holds
/// the list in column order: dealt over `chunk`-column chunks in turn, so each chunk holds an equal share of the most
/// used tokens. Returns the error, empty on success; at least `min_ids` ids are required.
std::string read_draft_vocab(const std::string& path, bool given, int n_vocab, int chunk, int min_ids,
                             std::vector<int32_t>& ids, std::string& note);

}  // namespace basalt::spec
