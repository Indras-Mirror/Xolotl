// src/models/mistral5/kernels/peer_flags.cuh - the waits and flags of the card-to-card exchange (kernels.hpp, PeerLink): 64-bit
// words in device memory that a kernel on the other card stores into, read through volatile loads.
#pragma once

#include "xolotl/models/mistral5/kernels.hpp"

#include "xolotl/kernels/dp4a.hpp"

#include <cstdint>

namespace xolotl::models::mistral5 {
namespace {

__device__ __forceinline__ unsigned long long timer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ unsigned long long load_flag(const unsigned long long* p) {
    return *reinterpret_cast<const volatile unsigned long long*>(p);
}

__device__ __forceinline__ void store_flag(unsigned long long* p, unsigned long long v) {
    *reinterpret_cast<volatile unsigned long long*>(p) = v;
}

// Waits for *flag >= want (its value into *seen). False when the wait gave up after kPeerWaitNs or another wait had: `lost`
// then holds the wait's number in its low byte and, when the wait knows it, the layer plus one above that; every wait ends.
__device__ bool wait_flag(const unsigned long long* flag, unsigned long long want, volatile int32_t* lost, int who,
                          unsigned long long* seen = nullptr, int layer = -1) {
    unsigned long long v = load_flag(flag);
    const unsigned long long t0 = timer_ns();
    for (unsigned i = 1; v < want; ++i) {
        if ((i & 127u) == 0) {
            if (*lost) return false;
            if (timer_ns() - t0 > kPeerWaitNs) {
                *lost = who | ((layer + 1) << 8);
                __threadfence_system();
                return false;
            }
        }
        spin_pause();
        v = load_flag(flag);
    }
    __threadfence_system();
    if (seen) *seen = v;
    return true;
}

}  // namespace
}  // namespace xolotl::models::mistral5
