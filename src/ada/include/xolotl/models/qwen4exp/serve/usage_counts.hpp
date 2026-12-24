// include/xolotl/models/qwen4exp/serve/usage_counts.hpp - whether the engine counts expert usage for the adaptive tier (host only).
#pragma once

#include <cstdint>

namespace xolotl::models::qwen4exp::serve {

/// Usage is counted when the adaptive tier can swap: one card only while an expert is not resident; on a layer split
/// also while the elastic KV can evict experts (kv_floor > 0).
inline bool usage_counts_wanted(int64_t adapt_every, int64_t adapt_swaps, bool all_resident, bool multi_gpu, int64_t kv_floor) {
    return adapt_every > 0 && adapt_swaps > 0 && (!all_resident || (multi_gpu && kv_floor > 0));
}

}  // namespace xolotl::models::qwen4exp::serve
