// include/xolotl/core/elastic_kv.hpp - the elastic KV's shared figures: the cells a session backs at start (more come out of
// the expert cache when a request needs them and go back when it does not), the start line that states the ceiling, and
// the word that tells the server how far a growing session state goes.
#pragma once

#include "xolotl/log.hpp"

#include <cstdint>
#include <string>

namespace xolotl::core {

constexpr int64_t kElasticKvBase = 32768;       ///< cells a session backs at start, with a context above it
constexpr int64_t kElasticKvBaseBatch = 4096;   ///< the same for each session of a model's slots

inline bool elastic_kv_short(int64_t cells, int sessions, int64_t full) {
    return sessions > 0 && cells >= 0 && cells < full / sessions;
}

/// The start line: `cells` fit in `sessions` sessions (`full` at full context) before the expert cache reaches the
/// `floor_slots`-slot floor (`all_cards`: the sum over a layer split's cards).
inline void log_elastic_kv_ceiling(int64_t cells, int sessions, int64_t full, int64_t floor_slots, bool all_cards = false) {
    if (elastic_kv_short(cells, sessions, full))
        xolotl::log::warn("xolotl serve", "elastic KV room of about %lld tokens is below --max-context %lld even for "
                          "one conversation. Reduce --max-context or free VRAM before sending long prompts",
                          (long long) cells, (long long) (full / sessions));
    xolotl::log::info("xolotl serve", "elastic KV: about %lld cells fit in the %d session%s (%lld at full context) before the expert cache "
                      "reaches its %lld-slot floor%s",
                      (long long) cells, sessions, sessions == 1 ? "" : "s", (long long) full, (long long) floor_slots,
                      all_cards ? " (all cards)" : "");
}

/// The INFO word of a session whose state grows with its conversations, said at READY: the VRAM the state on `target`
/// (LoadProgress::cuda) can still take beyond what the load reported there (`xolotl load: kv`), and the tokens its
/// sessions hold together then.  The server's `kv` line prints the ceiling from it.
inline std::string kv_room_word(const std::string& target, uint64_t bytes, int64_t tokens) {
    return "kv_room=" + target + ":" + std::to_string(bytes) + ":" + std::to_string(tokens);
}

}  // namespace xolotl::core
