// The shared tail of the segmented expert cache (NVMe-direct lends its landing zone to the slots).  A grow maps the tail again and
// clears it; that clear must be over when grow returns, because the refill copies run on streams of their own.  A clear still on its
// way zeroed the front of the first expert put back.  Needs a CUDA device with virtual memory management (exits 77 without one).
// By hand: g++ -std=c++20 -I include -I $CUDA/include THIS.cpp libtiers.a libcore.a -L $CUDA/lib64 -lcudart -ldl -lpthread
#include "xolotl/core/expert_cache.hpp"
#include "xolotl/core/vmm.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

namespace {
int fail(const char* what, const std::string& err = "") {
    std::fprintf(stderr, "FAIL %s %s\n", what, err.c_str());
    return 1;
}
}  // namespace

int main() {
    namespace vmm = xolotl::core::vmm;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0 || !vmm::supported()) {
        std::puts("no CUDA device with virtual memory management: skipped");
        return 77;
    }
    constexpr int64_t kBlob = 4 << 20, kHead = 16, kTail = 128, kSlots = kHead + kTail;   // a tail of 512 MiB, as the engine's
    const unsigned long long handle = vmm::create((uint64_t) (kTail * kBlob));
    if (handle == 0) {
        std::puts("no 512 MiB free on the card: skipped");
        return 77;
    }
    xolotl::core::ExpertCache c;
    c.set_segment_bytes(16ll << 20);
    c.set_shared_tail(handle, kTail * kBlob);
    std::string err;
    if (!c.open(kSlots, 4, 64, kBlob, err)) return fail("open", err);
    if (c.shared_tail_mapped() != kTail * kBlob) return fail("the tail is not the shared one");

    uint8_t* host = nullptr;
    cudaStream_t copies = nullptr;
    if (cudaMallocHost((void**) &host, (size_t) kBlob) != cudaSuccess ||
        cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking) != cudaSuccess)   // as the tier's: a default stream would wait for the clear by itself
        return fail("host buffer / stream");
    std::vector<uint8_t> back((size_t) kBlob);
    int wiped = 0;
    constexpr int kRounds = 20;
    for (int round = 0; round < kRounds; ++round) {
        // the refill: the first or the last slot of the tail, at once, on another stream
        const int32_t slot = (int32_t) (round % 2 ? kSlots - 1 : kHead);
        for (int64_t i = 0; i < kBlob; ++i) host[i] = 0xa7;
        if (!c.shrink(kHead * kBlob, err) || c.shared_tail_mapped() != 0) return fail("shrink", err);
        if (!c.grow(c.full_bytes(), err) || c.slots() != kSlots) return fail("grow", err);
        if (cudaMemcpyAsync(c.device_slot(slot), host, (size_t) kBlob, cudaMemcpyHostToDevice, copies) != cudaSuccess ||
            cudaStreamSynchronize(copies) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpy(back.data(), c.device_slot(slot), back.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("refill");
        bool same = true;
        for (const uint8_t x : back) same = same && x == 0xa7;
        wiped += !same;
    }
    c.close();
    (void) vmm::release(handle);
    if (wiped > 0) return fail("refilled slots wiped by the tail's clear:", std::to_string(wiped) + " of " + std::to_string(kRounds));
    std::puts("shared tail: a slot refilled right after a grow keeps its bytes");
    return 0;
}
