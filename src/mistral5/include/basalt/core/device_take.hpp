// include/basalt/core/device_take.hpp - one device buffer into its owner's list.
//
// A session or a drafter takes its buffers one after another as it loads and frees the list at its end.  `ok` chains
// the takes: once one failed the rest return null without asking the driver, and the owner checks `ok` once.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <vector>

namespace basalt::core {

/// `bytes` of device memory (16 at least), listed in `owned`.  Null, with `ok` false, when this take or one before it
/// failed.
inline void* device_take(std::vector<void*>& owned, size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    owned.push_back(p);
    return p;
}

}  // namespace basalt::core
