// engine/src/nemochonk/nc_elastic.hpp - Per-GPU CUDA Virtual Memory Management (VMM) for Elastic VRAM (--elastic).
// Reserves fixed virtual address ranges for DSA KV caches and MoE expert pools on each GPU,
// dynamically borrowing 2 MiB physical chunks from tail MoE expert slots as context grows
// and returning them on reset_state().
#pragma once

#if defined(STRATA_USE_HIP)
#include <cstdint>
#include <vector>

namespace strata::nemochonk {

// CUDA VMM (--elastic) is not yet wired for HIP; return unsupported cleanly so HIP builds do not require <cuda.h>.
inline uint64_t nc_vmm_granularity(int) { return 0; }
inline uint64_t nc_vmm_chunk_new(int, uint64_t) { return 0; }
inline void nc_vmm_chunk_free(uint64_t) {}

class NcVmmRange {
public:
    NcVmmRange() = default;
    ~NcVmmRange() = default;
    NcVmmRange(const NcVmmRange&) = delete;
    NcVmmRange& operator=(const NcVmmRange&) = delete;
    NcVmmRange(NcVmmRange&&) noexcept = default;
    NcVmmRange& operator=(NcVmmRange&&) noexcept = default;
    bool reserve(int, uint64_t) { return false; }
    void release() {}
    uint8_t* base() const { return nullptr; }
    uint64_t granularity() const { return 0; }
    int64_t chunks() const { return 0; }
    bool mapped(int64_t) const { return false; }
    int64_t mapped_prefix() const { return 0; }
    uint64_t mapped_bytes() const { return 0; }
    uint64_t unmap(int64_t) { return 0; }
    template <class TakeFn>
    bool map_range(int64_t, int64_t, TakeFn&&) { return false; }
};

}  // namespace strata::nemochonk
#else

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcVmmApi {
    bool ok = false;
    decltype(&cuDeviceGetAttribute)          dev_attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) get_gran = nullptr;
    decltype(&cuMemAddressReserve)           reserve  = nullptr;
    decltype(&cuMemAddressFree)              free_va  = nullptr;
    decltype(&cuMemCreate)                   create   = nullptr;
    decltype(&cuMemRelease)                  release  = nullptr;
    decltype(&cuMemMap)                      map      = nullptr;
    decltype(&cuMemUnmap)                    unmap    = nullptr;
    decltype(&cuMemSetAccess)                access   = nullptr;

    template <class F>
    static bool resolve(const char* name, F& f) {
        cudaDriverEntryPointQueryResult q{};
        void* p = nullptr;
#if CUDART_VERSION >= 12050
        const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else
        const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
        if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
            (void)cudaGetLastError();
            return false;
        }
        f = reinterpret_cast<F>(p);
        return true;
    }

    static const NcVmmApi& get() {
        static NcVmmApi a;
        static std::once_flag once;
        std::call_once(once, [] {
            if (!resolve("cuDeviceGetAttribute", a.dev_attr) ||
                !resolve("cuMemGetAllocationGranularity", a.get_gran) ||
                !resolve("cuMemAddressReserve", a.reserve) ||
                !resolve("cuMemAddressFree", a.free_va) ||
                !resolve("cuMemCreate", a.create) ||
                !resolve("cuMemRelease", a.release) ||
                !resolve("cuMemMap", a.map) ||
                !resolve("cuMemUnmap", a.unmap) ||
                !resolve("cuMemSetAccess", a.access)) {
                return;
            }
            a.ok = true;
        });
        return a;
    }
};

inline uint64_t nc_vmm_granularity(int dev_id) {
    const auto& a = NcVmmApi::get();
    if (!a.ok) return 0;
    int vmm = 0;
    if (a.dev_attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice)dev_id) != CUDA_SUCCESS || !vmm)
        return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev_id;
    size_t g = 0;
    if (a.get_gran(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return 0;
    return (uint64_t)g;
}

inline uint64_t nc_vmm_chunk_new(int dev_id, uint64_t gran) {
    const auto& a = NcVmmApi::get();
    if (!a.ok || gran == 0) return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev_id;
    CUmemGenericAllocationHandle h = 0;
    if (a.create(&h, (size_t)gran, &prop, 0) != CUDA_SUCCESS) return 0;
    return (uint64_t)h;
}

inline void nc_vmm_chunk_free(uint64_t h) {
    if (h != 0 && NcVmmApi::get().ok) {
        NcVmmApi::get().release((CUmemGenericAllocationHandle)h);
    }
}

class NcVmmRange {
public:
    NcVmmRange() = default;
    ~NcVmmRange() { release(); }
    NcVmmRange(const NcVmmRange&) = delete;
    NcVmmRange& operator=(const NcVmmRange&) = delete;
    NcVmmRange(NcVmmRange&& o) noexcept
        : dev_id_(o.dev_id_), gran_(o.gran_), base_(o.base_), h_(std::move(o.h_)) {
        o.dev_id_ = -1; o.gran_ = 0; o.base_ = 0;
    }
    NcVmmRange& operator=(NcVmmRange&& o) noexcept {
        if (this != &o) {
            release();
            dev_id_ = o.dev_id_; gran_ = o.gran_; base_ = o.base_; h_ = std::move(o.h_);
            o.dev_id_ = -1; o.gran_ = 0; o.base_ = 0;
        }
        return *this;
    }

    bool reserve(int dev_id, uint64_t bytes) {
        release();
        const auto& a = NcVmmApi::get();
        const uint64_t g = nc_vmm_granularity(dev_id);
        if (!a.ok || g == 0 || bytes == 0) return false;
        const uint64_t n = (bytes + g - 1) / g;
        CUdeviceptr p = 0;
        if (a.reserve(&p, (size_t)(n * g), 0, 0, 0) != CUDA_SUCCESS) return false;
        dev_id_ = dev_id;
        gran_ = g;
        base_ = (uint64_t)p;
        h_.assign((size_t)n, 0);
        return true;
    }

    void release() {
        if (base_ == 0) return;
        const auto& a = NcVmmApi::get();
        for (int64_t i = 0; i < chunks(); ++i) nc_vmm_chunk_free(unmap(i));
        a.free_va((CUdeviceptr)base_, (size_t)((uint64_t)h_.size() * gran_));
        base_ = 0;
        gran_ = 0;
        dev_id_ = -1;
        h_.clear();
    }

    uint8_t* base() const { return reinterpret_cast<uint8_t*>((uintptr_t)base_); }
    uint64_t granularity() const { return gran_; }
    int64_t chunks() const { return (int64_t)h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(size_t)i] != 0; }

    int64_t mapped_prefix() const {
        int64_t n = 0;
        while (n < chunks() && h_[(size_t)n] != 0) ++n;
        return n;
    }

    uint64_t mapped_bytes() const { return (uint64_t)mapped_prefix() * gran_; }

    uint64_t unmap(int64_t i) {
        if (!mapped(i)) return 0;
        const auto& a = NcVmmApi::get();
        const uint64_t h = h_[(size_t)i];
        if (a.unmap((CUdeviceptr)(base_ + (uint64_t)i * gran_), (size_t)gran_) != CUDA_SUCCESS) return 0;
        h_[(size_t)i] = 0;
        return h;
    }

    template <class TakeFn>
    bool map_range(int64_t lo, int64_t hi, TakeFn&& take) {
        lo = lo < 0 ? 0 : lo;
        hi = hi > chunks() ? chunks() : hi;
        int64_t run = -1;
        for (int64_t i = lo; i < hi; ++i) {
            if (mapped(i)) {
                if (run >= 0 && !commit_run(run, i)) return false;
                run = -1;
                continue;
            }
            uint64_t h = take();
            if (h == 0) h = nc_vmm_chunk_new(dev_id_, gran_);
            if (h == 0 || !map_one(i, h)) {
                if (h != 0) nc_vmm_chunk_free(h);
                if (run >= 0) commit_run(run, i);
                return false;
            }
            if (run < 0) run = i;
        }
        return run < 0 || commit_run(run, hi);
    }

private:
    bool map_one(int64_t i, uint64_t h) {
        const auto& a = NcVmmApi::get();
        if (a.map((CUdeviceptr)(base_ + (uint64_t)i * gran_), (size_t)gran_, 0, (CUmemGenericAllocationHandle)h, 0) != CUDA_SUCCESS)
            return false;
        h_[(size_t)i] = h;
        return true;
    }

    bool commit_run(int64_t lo, int64_t hi) {
        if (hi <= lo) return true;
        const auto& a = NcVmmApi::get();
        CUmemAccessDesc d{};
        d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        d.location.id = dev_id_;
        d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (a.access((CUdeviceptr)(base_ + (uint64_t)lo * gran_), (size_t)((uint64_t)(hi - lo) * gran_), &d, 1) == CUDA_SUCCESS)
            return true;
        for (int64_t c = lo; c < hi; ++c) nc_vmm_chunk_free(unmap(c));
        return false;
    }

    int dev_id_ = -1;
    uint64_t gran_ = 0;
    uint64_t base_ = 0;
    std::vector<uint64_t> h_;
};

}  // namespace strata::nemochonk
#endif  // !STRATA_USE_HIP
