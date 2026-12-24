// include/xolotl/models/qwen4exp/serve/kv_line.hpp - the text of a slot's elastic KV line (host only).
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace xolotl::models::qwen4exp::serve {

/// A later card of a layer split: its device, the expert slots its cache holds now and the most it may hold.
struct KvLineStage {
    int dev = 0;
    int64_t slots = 0;
    int64_t full = 0;
};

/// The elastic KV line of slot `b`: the cells it backs, then the main card's expert cache, then one part per later card.
inline std::string kv_line_text(int64_t cells, int b, int64_t slots, int64_t full, const std::vector<KvLineStage>& stages) {
    char line[200];
    std::snprintf(line, sizeof line, "elastic KV: slot %d backs %lld cells, the expert cache %lld of %lld slots", b,
                  (long long) cells, (long long) slots, (long long) full);
    std::string out = line;
    for (const auto& st : stages) {
        char part[80];
        std::snprintf(part, sizeof part, ", CUDA%d %lld of %lld", st.dev, (long long) st.slots, (long long) st.full);
        out += part;
    }
    return out;
}

}  // namespace xolotl::models::qwen4exp::serve
