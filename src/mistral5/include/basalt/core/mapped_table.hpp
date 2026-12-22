// include/basalt/core/mapped_table.hpp - allocate a device-readable table in mapped page-locked host memory,
// falling back to VRAM on the current device when host pinning fails (e.g. under WSL2's ~1 GiB pinned budget).
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::core {

struct MappedTable {
    void* host = nullptr;   ///< non-null when backed by cudaHostAlloc (release with cudaFreeHost)
    void* dev = nullptr;    ///< device-readable pointer (mapped host alias, or VRAM fallback)
    int device = 0;         ///< CUDA device holding `dev` when backed by VRAM (`host == nullptr`)

    bool in_vram() const { return host == nullptr && dev != nullptr; }
};

/// Allocates `bytes` for `it` (caller sets `file`, `off`, `bytes`) in mapped page-locked host memory (`it.host`),
/// or falls back to `alloc_vram(bytes)` on the current device (`it.dev`, `it.device`) with a warning under `log_tag`.
/// `try_pin` allows tests to inject a pinned-allocation failure without modifying the CUDA driver state.
template <class AllocVram, class TryPin>
inline bool alloc_mapped_or_vram(uint64_t bytes, LoadItem& it, const char* log_tag, const char* what,
                                 AllocVram&& alloc_vram, MappedTable& out, std::string& err, TryPin&& try_pin) {
    out = {};
    it.host = nullptr;
    it.dev = nullptr;
    void* host = nullptr;
    if (try_pin(&host, (size_t) bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        void* d = alloc_vram(bytes);
        if (!d) {
            (void) cudaGetLastError();
            err = std::string("cannot pin ") + what + ", nor place it in VRAM";
            return false;
        }
        int dev = 0;
        (void) cudaGetDevice(&dev);
        out.dev = d;
        out.device = dev;
        it.dev = d;
        it.device = dev;
        basalt::log::warn(log_tag, "cannot pin %llu MiB for %s, kept in VRAM instead",
                          (unsigned long long) (bytes >> 20), what);
        return true;
    }
    void* dev_ptr = nullptr;
    if (cudaHostGetDevicePointer(&dev_ptr, host, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFreeHost(host);
        err = std::string("cannot map ") + what;
        return false;
    }
    out.host = host;
    out.dev = dev_ptr;
    it.host = static_cast<uint8_t*>(host);
    return true;
}

template <class AllocVram>
inline bool alloc_mapped_or_vram(uint64_t bytes, LoadItem& it, const char* log_tag, const char* what,
                                 AllocVram&& alloc_vram, MappedTable& out, std::string& err) {
    return alloc_mapped_or_vram(
        bytes, it, log_tag, what, static_cast<AllocVram&&>(alloc_vram), out, err,
        [](void** p, size_t n, unsigned int flags) { return cudaHostAlloc(p, n, flags); });
}

}  // namespace basalt::core
