// include/xolotl/platform/shared_memory.hpp - cross-process kernel-backed shared memory region.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace xolotl::platform {

/// A named cross-process shared memory region backed by kernel-managed memory
/// (memfd_create + abstract AF_UNIX SCM_RIGHTS on Linux; Local\ CreateFileMappingW on Windows).
/// Reclaimed automatically by the OS when all processes unmap/close or exit.
class SharedMemoryRegion {
public:
    ~SharedMemoryRegion();
    SharedMemoryRegion(const SharedMemoryRegion&) = delete;
    SharedMemoryRegion& operator=(const SharedMemoryRegion&) = delete;

    /// Create (owner) or attach to the shared region identified by `key` with size `total_bytes`.
    /// Returns nullptr if the platform does not support it or creation/attach fails.
    static std::unique_ptr<SharedMemoryRegion> open_or_attach(const std::string& key, uint64_t total_bytes);

    void close();

    void* base() const { return base_; }
    uint64_t total_bytes() const { return total_bytes_; }
    bool is_owner() const { return is_owner_; }

    /// Byte offset reserved for the shared header so the payload keeps OS/THP alignment.
    static uint64_t header_alignment();

    /// Current process identifier compatible with `pid_alive`.
    static uint64_t current_pid();

    /// Whether `pid` is currently alive.
    static bool pid_alive(uint64_t pid);

private:
    struct Impl;
    SharedMemoryRegion() = default;

    void* base_ = nullptr;
    uint64_t total_bytes_ = 0;
    bool is_owner_ = false;
    std::unique_ptr<Impl> impl_;
};

}  // namespace xolotl::platform
