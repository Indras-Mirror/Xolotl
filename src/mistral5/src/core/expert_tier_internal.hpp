// src/core/expert_tier_internal.hpp - the copy counts the routed-expert tiers' files share.
#pragma once

#include <cstddef>

namespace basalt::core {

constexpr size_t kMaxPending = 128;              // copies claimed a window
constexpr size_t kEvents = 2 * kMaxPending;      // a window's and the last one's copies

}  // namespace basalt::core
