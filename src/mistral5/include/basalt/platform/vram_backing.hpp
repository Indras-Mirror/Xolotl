// include/basalt/platform/vram_backing.hpp - give back the system commit WDDM charges for GPU memory.
//
// Under WDDM every device allocation is charged its full size to the process commit when it is created: the video
// memory manager keeps committed, write-combined private regions to evict the allocation into, and leaves them
// untouched while the allocation stays in VRAM.  Decommitting them frees that much of the commit limit (RAM + page
// file).  The price: an allocation evicted afterwards (another program's GPU allocation while the engine idles, a
// sleep) has nowhere to go, and the engine can hang.  Off by default; --release-vram-commit turns it on; nothing happens
// off Windows.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::platform {

struct BackingSweep {
    uint64_t released_bytes = 0;     ///< decommitted by this sweep
    uint64_t released_regions = 0;
    uint64_t kept_bytes = 0;         ///< new regions retained by the sweep
    uint64_t total_released = 0;     ///< every region released and still decommitted
    bool evictions = false;          ///< the process had an eviction since the last sweep (or its count is unreadable): new regions kept
};

/// Exclude the driver's existing write-combined allocations before the model starts to allocate.
void protect_vram_context();

/// Only consider large, whole allocations created after context setup. A resident page or an eviction
/// since the previous sweep rules out release. Working-set absence alone cannot identify driver buffers.
BackingSweep release_vram_backing();

/// A sweep may release new regions only when the process's eviction count was read and has not moved since the last
/// sweep (`last` is 0 before the first): any eviction since then may have written a region first seen now.
inline bool backing_quiet(bool read, uint64_t evicted, uint64_t last) { return read && evicted == last; }

/// Commits every released region again.  Returns the bytes committed; `refused` gets those the commit limit refused.
uint64_t restore_vram_backing(uint64_t* refused = nullptr);

/// Restores the backing when the machine is about to sleep (VRAM is saved into it); what was restored stays
/// committed after the resume.  False with `why` when the notification is not available.
bool restore_vram_backing_on_suspend(std::string& why);

/// Whether this platform has a backing to release.
bool vram_backing_supported();

}  // namespace basalt::platform
