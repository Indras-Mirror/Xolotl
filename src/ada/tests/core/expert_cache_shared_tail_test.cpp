// The shared tail of the segmented expert cache (NVMe-direct lends its landing zone to the slots).  A grow maps the tail again and
// clears it; that clear must be over when grow returns, because the refill copies run on streams of their own.  A clear still on its
// way zeroed the front of the first expert put back.  And the arena opens again on a nearly full card: the tail is allocated
// already, so free memory + tail is what it has to fit in.  Needs a CUDA device with virtual memory management (exits 77 without one).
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

// Another program fills the card up to 400 MiB; an arena of 128 MiB of its own and the 512 MiB tail still opens.
int opens_beside_its_tail(unsigned long long handle, int64_t blob, int64_t tail) {
    constexpr size_t kLeft = 400ull << 20;
    std::vector<void*> held;
    size_t free_b = 0, total_b = 0;
    while (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > kLeft + (16ull << 20)) {
        void* p = nullptr;
        if (cudaMalloc(&p, free_b > kLeft + (1ull << 30) ? 512ull << 20 : 16ull << 20) != cudaSuccess) break;
        held.push_back(p);
    }
    int rc = 0;
    {
        xolotl::core::ExpertCache c;
        c.set_segment_bytes(16ll << 20);
        c.set_shared_tail(handle, tail * blob);
        std::string err;
        const int64_t head = (128ll << 20) / blob;
        if (free_b < (200ull << 20) || free_b >= (uint64_t) ((head + tail) * blob)) std::puts("the card could not be filled: case skipped");
        else if (!c.open(head + tail, 4, 64, blob, err)) rc = fail("open beside the tail on a nearly full card", err);
        c.close();
    }
    for (void* p : held) cudaFree(p);
    return rc;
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
    const int refused = opens_beside_its_tail(handle, kBlob, kTail);
    (void) vmm::release(handle);
    if (refused) return refused;
    if (wiped > 0) return fail("refilled slots wiped by the tail's clear:", std::to_string(wiped) + " of " + std::to_string(kRounds));
    std::puts("shared tail: a slot refilled right after a grow keeps its bytes, and the arena opens beside it on a nearly full card");
    return 0;
}
