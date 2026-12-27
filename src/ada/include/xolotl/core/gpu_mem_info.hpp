// include/xolotl/core/gpu_mem_info.hpp - the current device's free and total memory, as a plan may spend it.
//
// Header-only, like device_copy.hpp; the host's available memory comes from `platform`.
#pragma once

#include "xolotl/core/device_copy.hpp"
#include "xolotl/platform/dynlib.hpp"
#include "xolotl/platform/memory.hpp"
#include "xolotl/platform/system.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace xolotl::core {

/// Whether the current device is an integrated GPU (cudaDevAttrIntegrated); false when the runtime cannot say.
inline bool current_device_integrated() {
    if (!any_integrated_device()) return false;
    int d = 0, integrated = 0;
    if (cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, d) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return integrated != 0;
}

/// The current device's memory as NVML reports it; false where NVML gives it no size.
inline bool nvml_device_memory(size_t& free_bytes, size_t& total_bytes) {
    static const xolotl::platform::DynLib lib = xolotl::platform::DynLib::open_nvml();
    static const auto init = lib.sym<int (*)()>("nvmlInit_v2");
    static const bool ready = init != nullptr && init() == 0;
    const auto by_bus = lib.sym<int (*)(const char*, void**)>("nvmlDeviceGetHandleByPciBusId_v2");
    const auto mem = lib.sym<int (*)(void*, unsigned long long*)>("nvmlDeviceGetMemoryInfo");
    int d = 0;
    char bus[32] = {};
    void* h = nullptr;
    unsigned long long m[3] = {};   // nvmlMemory_t: total, free, used
    if (!ready || !by_bus || !mem || cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetPCIBusId(bus, (int) sizeof bus, d) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (by_bus(bus, &h) != 0 || mem(h, m) != 0 || m[0] == 0) return false;
    total_bytes = (size_t) m[0];
    free_bytes = (size_t) m[1];
    return true;
}

/// What other processes hold on the current device: NVML's used memory less this process's own. False where NVML does not
/// list this process (in a container, on Windows).
inline bool nvml_others_bytes(uint64_t& bytes) {
    static const xolotl::platform::DynLib lib = xolotl::platform::DynLib::open_nvml();
    static const auto init = lib.sym<int (*)()>("nvmlInit_v2");
    static const bool ready = init != nullptr && init() == 0;
    struct Process { unsigned pid; unsigned long long used; unsigned gpu_instance, compute_instance; };   // nvmlProcessInfo_t
    const auto by_bus = lib.sym<int (*)(const char*, void**)>("nvmlDeviceGetHandleByPciBusId_v2");
    const auto mem = lib.sym<int (*)(void*, unsigned long long*)>("nvmlDeviceGetMemoryInfo");
    const auto list = lib.sym<int (*)(void*, unsigned*, Process*)>("nvmlDeviceGetComputeRunningProcesses_v3");
    int d = 0;
    char bus[32] = {};
    void* h = nullptr;
    unsigned long long m[3] = {};   // nvmlMemory_t: total, free, used
    Process p[128] = {};
    unsigned n = 128;
    if (!ready || !by_bus || !mem || !list || cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetPCIBusId(bus, (int) sizeof bus, d) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (by_bus(bus, &h) != 0 || list(h, &n, p) != 0 || mem(h, m) != 0) return false;
    const unsigned me = (unsigned) xolotl::platform::process_id();
    for (unsigned i = 0; i < n && i < 128; ++i)
        if (p[i].pid == me && p[i].used > 0 && p[i].used <= m[2]) {
            bytes = m[2] - p[i].used;
            return true;
        }
    return false;
}

/// An integrated GPU's free memory: the RAM this process can get (`host_available`, platform::available_memory), at
/// most the total; the runtime's own reading where the host gives none (0).
///
/// The runtime reports the host's MemFree, so the page cache counts as used: right after a large download or file read
/// it reports little free while most of the memory is available. Allocations take page cache back on demand, so the
/// host's available memory is what a plan can spend. That figure is also lowered to the room under the process's
/// cgroup memory limit, which the runtime's reading knows nothing of: a plan sized past it is killed or evicts the
/// page cache the engine reads its files through, so it is the bound even where it is below MemFree.
inline size_t integrated_free_bytes(size_t runtime_free, size_t total, uint64_t host_available) {
    if (host_available == 0) return std::min(runtime_free, total);
    return (size_t) std::min<uint64_t>(total, host_available);
}

/// cudaMemGetInfo, with an integrated GPU's free memory as the host's available memory (integrated_free_bytes).
///
/// A discrete card whose driver pages device memory out to system memory reports a per-process runtime budget rather
/// than the card's own free memory: it can underreport an idle card by the fallback reserve and overreport when other
/// processes already hold VRAM. Cap the plan at both the runtime budget and NVML's card-wide free memory, never above
/// total. This can leave space unused on an idle card, but planning above either limit can make the load fail.
/// Without NVML or paging, keep the runtime reading.
///
/// An integrated GPU with a carve-out of its own, which the OS does not see, has its size in NVML: cudaMemGetInfo adds
/// a shared segment of the OS's RAM to it and leaves out what the virtual memory API maps, so each figure is at most NVML's.
inline cudaError_t gpu_mem_info(size_t* free_bytes, size_t* total_bytes) {
    const cudaError_t e = cudaMemGetInfo(free_bytes, total_bytes);
    if (e != cudaSuccess) return e;
    if (!current_device_integrated()) {
        if (xolotl::platform::gpu_memory_pages()) {
            size_t nvml_free = 0, nvml_total = 0;
            if (nvml_device_memory(nvml_free, nvml_total)) {
                // WDDM's per-process budget is the runtime reading; NVML reports the card's free memory and can be
                // larger than what this process may still allocate.  Never plan above either figure.
                *free_bytes = std::min({*free_bytes, nvml_free, *total_bytes});
            }
        }
        return e;
    }
    size_t own_free = 0, own_total = 0;
    if (nvml_device_memory(own_free, own_total)) {
        *total_bytes = std::min(*total_bytes, own_total);
        *free_bytes = std::min({*free_bytes, own_free, *total_bytes});
        return e;
    }
    *free_bytes = integrated_free_bytes(*free_bytes, *total_bytes, xolotl::platform::available_memory());
    return e;
}

/// Minimum WDDM per-process runtime headroom kept free when subtracting a caller's reserve from NVML's physical free
/// memory (matches the paged-driver stall floor in serve/state.hpp).
inline constexpr size_t kPagedRuntimeFloor = size_t(256) << 20;

/// Free memory on a discrete GPU with driver paging (WDDM) available for allocations, given `reserve` bytes of
/// unallocated headroom the caller keeps free on the card.
///
/// WDDM's `runtime_free` is a per-process budget that already withholds the driver's fallback reserve, while
/// `nvml_free` is the card's physical free memory. Subtracting `reserve` from `nvml_free` and capping at
/// `runtime_free - min(reserve, runtime_floor)` avoids subtracting both full reserves while keeping WDDM's
/// per-process budget above the stall floor.
inline size_t paged_free_after_reserve(size_t runtime_free, size_t nvml_free, size_t total, size_t reserve,
                                       size_t runtime_floor = kPagedRuntimeFloor) {
    const size_t card_free = std::min(nvml_free, total);
    const size_t after_reserve = card_free > reserve ? card_free - reserve : 0;
    const size_t rt_reserve = std::min(reserve, runtime_floor);
    const size_t after_rt = runtime_free > rt_reserve ? runtime_free - rt_reserve : 0;
    return std::min({after_rt, after_reserve, total});
}

/// Device memory available for allocations after setting aside `reserve` bytes of unallocated headroom.
/// On non-paging platforms, integrated GPUs, or without NVML this is `gpu_mem_info()` minus `reserve`.
inline cudaError_t gpu_mem_info_after_reserve(size_t reserve, size_t* avail_bytes, size_t* total_bytes) {
    size_t rt_free = 0, total = 0;
    if (xolotl::platform::gpu_memory_pages() && !current_device_integrated()) {
        size_t nvml_free = 0, nvml_total = 0;
        if (nvml_device_memory(nvml_free, nvml_total)) {
            const cudaError_t e = cudaMemGetInfo(&rt_free, &total);
            if (e != cudaSuccess) return e;
            *avail_bytes = paged_free_after_reserve(rt_free, nvml_free, total, reserve);
            if (total_bytes) *total_bytes = total;
            return e;
        }
    }
    size_t free_b = 0;
    const cudaError_t ge = gpu_mem_info(&free_b, &total);
    if (ge != cudaSuccess) return ge;
    *avail_bytes = free_b > reserve ? free_b - reserve : 0;
    if (total_bytes) *total_bytes = total;
    return ge;
}

/// Whether the current device shares the host's physical RAM pool (an integrated GPU without a dedicated carve-out
/// reported by NVML, such as GB10 / DGX Spark).
inline bool current_device_unified_memory() {
    if (!current_device_integrated()) return false;
    size_t own_free = 0, own_total = 0;
    return !nvml_device_memory(own_free, own_total);
}

}  // namespace xolotl::core
