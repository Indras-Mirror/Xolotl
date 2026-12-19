// ncx_elastic_hip.hpp - elastic KV buffers on the HIP virtual memory management API (hipMemAddressReserve / hipMemCreate / hipMemMap).
// The address range of each KV buffer is reserved for the full context up front (pointers stay valid, kernels see one flat array);
// physical memory is mapped in 2 MiB chunks only as the context grows and unmapped when the context is reset. Nothing is paged out:
// the chunks are device allocations, so Windows (WDDM) / Linux (KFD) never has to evict anything for the KV cache.
// HIP only (STRATA_USE_HIP); the CUDA build keeps its plain cudaMalloc buffers.
#pragma once
#if defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace ncx {

class ElasticBuf {
public:
    // chunk size = one hipMemCreate / hipMemMap unit. NCX_EKV_CHUNK overrides (bytes, a multiple of the 64 KiB granularity).
    static size_t chunk_size() {
        static const size_t v = std::getenv("NCX_EKV_CHUNK") ? (size_t)std::atoll(std::getenv("NCX_EKV_CHUNK")) : (size_t)(2u << 20);
        return v;
    }

    static bool supported(int dev) {
        int v = 0;
        if (hipDeviceGetAttribute(&v, hipDeviceAttributeVirtualMemoryManagementSupported, dev) != hipSuccess || !v) return false;
        static int ok = -1;
        if (ok < 0) ok = selftest(dev) ? 1 : 0;
        return ok == 1;
    }

    // Two buffers, one chunk each, distinct patterns written and read back through the mapping: the Windows HIP runtime (TheRock 10.2.0a20260930) maps
    // every hipMemCreate chunk to the same physical memory (all buffers alias), which wrecks the KV cache. Off there, on where the chunks are independent.
    static bool selftest(int dev) {
        ElasticBuf a, b;
        bool ok = false;
        if (a.reserve(dev, chunk_size()) && b.reserve(dev, chunk_size()) && a.ensure(chunk_size()) && b.ensure(chunk_size())) {
            std::vector<uint32_t> pa(1024), pb(1024), rd(1024);
            for (int i = 0; i < 1024; ++i) { pa[i] = 0xA5A50000u + i; pb[i] = 0x5A5A0000u + i; }
            ok = hipMemcpy(a.base(), pa.data(), 4096, hipMemcpyHostToDevice) == hipSuccess && hipMemcpy(b.base(), pb.data(), 4096, hipMemcpyHostToDevice) == hipSuccess &&
                 hipMemcpy(rd.data(), a.base(), 4096, hipMemcpyDeviceToHost) == hipSuccess && rd == pa;
            if (ok) ok = hipMemcpy(rd.data(), b.base(), 4096, hipMemcpyDeviceToHost) == hipSuccess && rd == pb;
        }
        a.release();
        b.release();
        if (!ok) std::fprintf(stderr, "[ncx] elastic KV: the VMM self-test failed (chunks alias or the mapping is unusable): plain KV allocation\n");
        return ok;
    }

    bool reserve(int dev, size_t bytes) {
        dev_ = dev;
        prop_ = {};
        prop_.type = hipMemAllocationTypePinned;
        prop_.location.type = hipMemLocationTypeDevice;
        prop_.location.id = dev;
        size_t gran = 0;
        if (hipMemGetAllocationGranularity(&gran, &prop_, hipMemAllocationGranularityMinimum) != hipSuccess || gran == 0 || chunk_size() % gran != 0) return false;
        const size_t n = (bytes + chunk_size() - 1) / chunk_size();
        void* p = nullptr;
        if (hipMemAddressReserve(&p, n * chunk_size(), 0, nullptr, 0) != hipSuccess) return false;
        base_ = static_cast<uint8_t*>(p);
        h_.assign(n, nullptr);
        mapped_ = 0;
        return true;
    }

    uint8_t* base() const { return base_; }
    size_t mapped_bytes() const { return mapped_ * chunk_size(); }
    size_t reserved_bytes() const { return h_.size() * chunk_size(); }

    // make [0, bytes) backed by device memory
    bool ensure(size_t bytes) {
        const size_t need = (bytes + chunk_size() - 1) / chunk_size();
        if (need > h_.size()) return false;
        while (mapped_ < need) {
            hipMemGenericAllocationHandle_t h = nullptr;
            if (hipMemCreate(&h, chunk_size(), &prop_, 0) != hipSuccess) return false;
            uint8_t* at = base_ + mapped_ * chunk_size();
            if (hipMemMap(at, chunk_size(), 0, h, 0) != hipSuccess) { hipMemRelease(h); return false; }
            hipMemAccessDesc acc = {};
            acc.location = prop_.location;
            acc.flags = hipMemAccessFlagsProtReadWrite;
            if (hipMemSetAccess(at, chunk_size(), &acc, 1) != hipSuccess) { hipMemUnmap(at, chunk_size()); hipMemRelease(h); return false; }
            if (std::getenv("NCX_EKV_LOG")) std::fprintf(stderr, "[ekv] chunk handle %p at %p size %zu\n", (void*)h, (void*)at, chunk_size());
            if (std::getenv("NCX_EKV_MEMSET")) { hipMemset(at, 0, chunk_size()); hipDeviceSynchronize(); }
            h_[mapped_++] = h;
        }
        return true;
    }

    // give back everything above `bytes` (the stream must be idle)
    void trim(size_t bytes) {
        const size_t keep = (bytes + chunk_size() - 1) / chunk_size();
        while (mapped_ > keep) {
            --mapped_;
            hipMemUnmap(base_ + mapped_ * chunk_size(), chunk_size());
            hipMemRelease(h_[mapped_]);
            h_[mapped_] = nullptr;
        }
    }

    void release() {
        trim(0);
        if (base_) hipMemAddressFree(base_, h_.size() * chunk_size());
        base_ = nullptr;
        h_.clear();
    }

private:
    int dev_ = 0;
    hipMemAllocationProp prop_ = {};
    uint8_t* base_ = nullptr;
    std::vector<hipMemGenericAllocationHandle_t> h_;
    size_t mapped_ = 0;
};

}  // namespace ncx
#endif
