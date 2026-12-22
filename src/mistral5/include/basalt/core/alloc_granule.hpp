// include/basalt/core/alloc_granule.hpp - the device memory one cudaMalloc takes, for the dry run's sums.
#pragma once

#include <cstdint>

namespace basalt::core {

/// The device memory a cudaMalloc of `bytes` maps: an allocation past 1 MiB takes whole 2 MiB pages, a smaller one shares
/// pages with others in 512-byte steps (the CUDA driver's allocator: the addresses of the starts' allocations, traced on
/// sm_120 cards).
constexpr uint64_t cuda_malloc_bytes(uint64_t bytes) {
    constexpr uint64_t kPage = 2ull << 20, kSmall = 512;
    return bytes > (1ull << 20) ? (bytes + kPage - 1) / kPage * kPage : (bytes + kSmall - 1) / kSmall * kSmall;
}

}  // namespace basalt::core
