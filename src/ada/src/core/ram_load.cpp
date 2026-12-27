// src/core/ram_load.cpp - the RAM tier's memory: allocation, pinning and registration.
#include "xolotl/core/ram_load.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/core/vmm.hpp"
#include "xolotl/log.hpp"
#include "xolotl/platform/file.hpp"
#include "xolotl/platform/memory.hpp"

#include <cuda_runtime.h>
#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <thread>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>

namespace xolotl::core {

namespace {

struct PrimaryCtxFns {
    CUresult (CUDAAPI* device_get)(CUdevice*, int) = nullptr;
    CUresult (CUDAAPI* primary_ctx_state)(CUdevice, unsigned int*, int*) = nullptr;
    bool ok = false;
};

[[maybe_unused]] const PrimaryCtxFns& primary_ctx_fns() {
    static const PrimaryCtxFns f = [] {
        PrimaryCtxFns x;
        x.ok = vmm::driver_entry("cuDeviceGet", x.device_get) &&
               vmm::driver_entry("cuDevicePrimaryCtxGetState", x.primary_ctx_state);
        return x;
    }();
    return f;
}

[[maybe_unused]] bool device_ctx_active(int ordinal) {
    const PrimaryCtxFns& f = primary_ctx_fns();
    if (!f.ok) return false;
    CUdevice cu = 0;
    unsigned int flags = 0;
    int active = 0;
    return f.device_get(&cu, ordinal) == CUDA_SUCCESS &&
           f.primary_ctx_state(cu, &flags, &active) == CUDA_SUCCESS && active != 0;
}

bool query_host_pin_budget(uint64_t& limit, std::string& why, bool current_only) {
    if constexpr (!platform::kBoundHostRegistration) {
        (void) current_only;
        return platform::pin_budget(limit, why);
    } else {
        limit = 0;
        why.clear();
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) { (void) cudaGetLastError(); return false; }
        int current = -1;
        if (cudaGetDevice(&current) != cudaSuccess || current < 0 || current >= count) {
            (void) cudaGetLastError();
            current = -1;
        }
        std::vector<int> devices;
        if (current_only) {
            devices.push_back(current >= 0 ? current : 0);
        } else {
            for (int d = 0; d < count; ++d)
                if (d == current || device_ctx_active(d)) devices.push_back(d);
            if (devices.empty()) devices.push_back(0);
        }
        std::vector<cudaDeviceProp> props(devices.size());
        std::vector<bool> valid(devices.size(), false);
        for (size_t i = 0; i < devices.size(); ++i) {
            const int d = devices[i];
            if (cudaGetDeviceProperties(&props[i], d) != cudaSuccess) { (void) cudaGetLastError(); continue; }
            uint64_t unused = 0;
            std::string note;
            const auto& prop = props[i];
            if (!platform::pin_budget(unused, note, prop.luid, prop.luidDeviceNodeMask)) continue;
            valid[i] = true;
            // Create mapping consumers only on active or selected devices before registering portable pages,
            // without changing the caller's current device.
            const cudaError_t initialized = cudaInitDevice(d, 0, 0);
            if (initialized != cudaSuccess) {
                why = "CUDA" + std::to_string(d) + " context initialization refused: " + cudaGetErrorString(initialized);
                (void) cudaGetLastError();
                return true;
            }
        }
        const bool shared_mapping = !current_only && devices.size() > 1;
        bool known = false;
        for (size_t i = 0; i < devices.size(); ++i) {
            if (!valid[i]) continue;
            const int d = devices[i];
            const auto& prop = props[i];
            uint64_t allowance = 0;
            std::string note;
            if (!platform::pin_budget(allowance, note, prop.luid, prop.luidDeviceNodeMask, shared_mapping)) continue;
            if (!known || allowance < limit) {
                limit = allowance;
                why = "CUDA" + std::to_string(d) + " " + note;
            }
            known = true;
        }
        return known;
    }
}

}  // namespace

bool host_pin_budget(uint64_t& limit, std::string& why) {
    return query_host_pin_budget(limit, why, /*current_only=*/false);
}

bool host_vmm_pin_budget(uint64_t& limit, std::string& why, bool all_devices) {
    const bool known = query_host_pin_budget(limit, why, /*current_only=*/!all_devices);
    if constexpr (platform::kBoundHostRegistration) {
        // WDDM caps per-adapter shared system-memory commit at 50% of physical RAM even when DXGI Budget reports higher.
        const uint64_t half_ram = platform::total_physical_memory() / 2;
        if (half_ram > 0 && (!known || half_ram < limit)) {
            limit = half_ram;
            if (why.empty()) why = "WDDM 50% physical RAM shared-memory cap";
        }
        return known || half_ram > 0;
    }
    return known;
}

std::vector<uint64_t> ram_pin_slices(std::vector<uint64_t> starts, uint64_t end, uint64_t page, uint64_t target) {
    std::vector<uint64_t> cuts{0};
    if (!end) return cuts;
    page = std::max<uint64_t>(page, 1);
    target = std::max<uint64_t>(target, 1);
    std::sort(starts.begin(), starts.end());
    for (uint64_t at : starts)
        if (at < end && at % page == 0 && at - cuts.back() >= target) cuts.push_back(at);
    cuts.push_back(end);
    return cuts;
}

const uint8_t* ram_pin_alias(const std::vector<uint64_t>& starts,
                             const std::vector<const uint8_t*>& devices, uint64_t off) {
    if (starts.size() != devices.size()) return nullptr;
    const auto next = std::upper_bound(starts.begin(), starts.end(), off);
    if (next == starts.begin()) return nullptr;
    const size_t i = (size_t) (next - starts.begin() - 1);
    return devices[i] ? devices[i] + (size_t) (off - starts[i]) : nullptr;
}

namespace {
RamPin pin_ram_bounded(void* base, uint64_t bytes, uint64_t lock_bytes, const std::vector<uint64_t>& bounds,
                        bool mapped, const uint8_t** device, uint64_t remaining = ~uint64_t(0)) {
    RamPin p;
    if (device) *device = nullptr;
    uint64_t allowance = 0;
    const bool known = host_pin_budget(allowance, p.cap_why);
    if (known) remaining = std::min(remaining, allowance);
    if (remaining < bytes) {
        p.capped = true;
        p.cap = remaining;
        p.refused = "over the pin budget";
    }
    const unsigned flags = cudaHostRegisterPortable | (mapped ? cudaHostRegisterMapped : 0u);
    const auto register_range = [&](uint64_t off, uint64_t n, const uint8_t*& alias) {
        void* at = (uint8_t*) base + off;
        const char* operation = "cudaHostRegister";
        cudaError_t e = cudaHostRegister(at, (size_t) n, flags);
        if (e == cudaSuccess && device) {
            operation = "cudaHostGetDevicePointer";
            void* d = nullptr;
            e = cudaHostGetDevicePointer(&d, at, 0);
            if (e == cudaSuccess && d == nullptr) e = cudaErrorInvalidValue;
            if (e == cudaSuccess) alias = (const uint8_t*) d;
            else (void) cudaHostUnregister(at);
        }
        if (e == cudaSuccess) return true;
        p.refused = cudaGetErrorString(e);
        if (off != 0 || n != bytes)
            xolotl::log::warn("RAM registration", "%s at %llu MiB for %llu MiB: %d (%s)", operation,
                (unsigned long long) (off >> 20), (unsigned long long) (n >> 20), (int) e, p.refused.c_str());
        (void) cudaGetLastError();
        return false;
    };
    const uint8_t* alias = nullptr;
    if (bytes && !p.capped && register_range(0, bytes, alias)) {
        p.registered_bytes = bytes;
        if (device) *device = alias;
    } else if (bytes && bounds.size() >= 2) {
        p.sliced = true;
        const uint64_t page = platform::system_page_size();
        for (size_t i = 0; i + 1 < bounds.size(); ++i) {
            const uint64_t off = bounds[i], end = bounds[i + 1];
            if (off != p.registered_bytes || end <= off || end > bytes || !page || off % page || end % page ||
                (p.capped && end > p.cap)) break;
            alias = nullptr;
            if (!register_range(off, end - off, alias)) break;
            p.slice_starts.push_back(off);
            if (device) p.slice_devices.push_back(alias);
            p.registered_bytes = end;
            ++p.slices;
        }
        if (device && !p.slice_devices.empty()) *device = p.slice_devices.front();
        if (p.registered_bytes == bytes) p.refused.clear();
    }
    if (!bytes) p.refused = "over the pin budget";
    if (p.registered_bytes < lock_bytes) {
        if constexpr (platform::kBoundHostRegistration) {
            // Leave the unregistered tail pageable when host registration is bounded by an adapter budget,
            // so working-set locks do not compete for the same physical memory pool.
            p.lock_note = "none (kept pageable)";
        } else {
            p.lock_off = p.registered_bytes;
            const auto lr = platform::lock_resident((uint8_t*) base + p.lock_off, lock_bytes - p.lock_off);
            p.locked_bytes = lr.locked_bytes;
            p.lock_note = lr.note;
        }
    }
    return p;
}
}  // namespace

RamPin pin_ram(void* base, uint64_t register_bytes, uint64_t lock_bytes, const std::vector<uint64_t>& bounds, bool mapped,
               const uint8_t** device) {
    if (platform::kBoundHostRegistration || bounds.size() >= 2)
        return pin_ram_bounded(base, register_bytes, lock_bytes, bounds, mapped, device);
    RamPin p;
    const unsigned flags = cudaHostRegisterPortable | (mapped ? cudaHostRegisterMapped : 0u);
    const auto lock_rest = [&](uint64_t from) {
        const platform::LockResult lr = platform::lock_resident((uint8_t*) base + from, lock_bytes - from);
        p.locked_bytes = lr.locked_bytes;
        p.lock_off = from;
        p.lock_note = lr.note;
    };
    if (register_bytes == 0) {
        p.refused = "over the pin budget";
        lock_rest(0);
        return p;
    }
    const cudaError_t e = cudaHostRegister(base, (size_t) register_bytes, flags);
    if (e == cudaSuccess) {
        if (device == nullptr) {
            p.registered_bytes = register_bytes;
            return p;
        }
        void* alias = nullptr;
        if (cudaHostGetDevicePointer(&alias, base, 0) == cudaSuccess && alias != nullptr) {
            *device = (const uint8_t*) alias;
            p.registered_bytes = register_bytes;
            return p;
        }
        (void) cudaHostUnregister(base);
    }
    p.refused = cudaGetErrorString(e);
    // read here: an error left set would be reported by the next unrelated call that checks
    (void) cudaGetLastError();
    lock_rest(0);
    return p;
}

void unpin_ram(void* base, const RamPin& p) {
    if (p.allocation_backed) return;
    if (p.locked_bytes > 0) platform::unlock_resident((uint8_t*) base + p.lock_off, p.locked_bytes);
    if (p.sliced) {
        for (uint64_t off : p.slice_starts) (void) cudaHostUnregister((uint8_t*) base + off);
    } else if (p.registered_bytes > 0) {
        (void) cudaHostUnregister(base);
    }
}

bool hold_ram(void* base, uint64_t bytes, std::string& note) {
    if constexpr (platform::kBoundHostRegistration) {
        const platform::LockResult lr = platform::lock_resident(base, bytes);
        note = lr.note;
        return lr.ok && lr.locked_bytes >= bytes;
    } else {
        // mapped: a card that gathers the table's rows itself reads this one registration (held_ram_device)
        const cudaError_t e = cudaHostRegister(base, (size_t) bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (e == cudaSuccess) {
            note = "page-locked by the GPU driver";
            return true;
        }
        note = std::string("the GPU driver did not page-lock it: ") + cudaGetErrorString(e);
        // read here: an error left set would be reported by the next unrelated call that checks
        (void) cudaGetLastError();
        return false;
    }
}

void release_ram(void* base, uint64_t bytes) {
    if constexpr (platform::kBoundHostRegistration) {
        platform::unlock_resident(base, bytes);
    } else {
        (void) bytes;
        if (cudaHostUnregister(base) != cudaSuccess) (void) cudaGetLastError();
    }
}

const uint8_t* held_ram_device(const void* base) {
    if constexpr (platform::kBoundHostRegistration) {
        (void) base;
        return nullptr;
    } else {
        void* device = nullptr;
        if (cudaHostGetDevicePointer(&device, const_cast<void*>(base), 0) == cudaSuccess) return (const uint8_t*) device;
        (void) cudaGetLastError();   // not a registered range: huge pages the OS never pages out, held without the driver
        return nullptr;
    }
}

uint64_t ram_padded(uint64_t bytes) {
    constexpr uint64_t kHuge = 2ull << 20;
    return (bytes + kHuge - 1) / kHuge * kHuge;
}

uint8_t* alloc_ram(uint64_t bytes, bool huge) {
    const uint64_t padded = ram_padded(bytes);
    auto* p = (uint8_t*) platform::alloc_aligned((size_t) padded, 2ull << 20);
    if (p != nullptr) (huge ? platform::advise_hugepages : platform::advise_no_hugepages)(p, padded);
    return p;
}

bool pin_reaches_cma(uint64_t bytes, const platform::HostMemory& m) {
    // A CMA area below this moves too few huge pages at the pin to stall it; the tier keeps its huge pages.
    constexpr uint64_t kCmaFloor = 256ull << 20;
    const uint64_t cma = std::max(m.cma_free, m.cma_total);
    if (cma < kCmaFloor) return false;
    // what the pinnable RAM leaves once the fill is in, and what the free pages leave (page cache the fill would
    // reclaim does not keep the kernel out of the CMA pageblocks), each against what lies in them
    const bool by_room =
        m.pinnable < m.available && m.pinnable - std::min(m.pinnable, bytes) < m.available - m.pinnable;
    const uint64_t outside = m.free - std::min(m.free, m.cma_free);
    return by_room || outside - std::min(outside, bytes) < cma;
}

bool pin_reaches_cma(uint64_t bytes) {
    platform::HostMemory m;
    (void) platform::host_available_memory(m);   // a malformed cgroup file still leaves the meminfo figures
    return pin_reaches_cma(bytes, m);
}

namespace {
constexpr uint64_t kNvmlHeadroom = 512ull << 20;
constexpr uint64_t kNvmlPinRatio = 24;

uint64_t host_vmm_cap(uint64_t budget, bool shared) {
    const uint64_t total_ram = platform::total_physical_memory();
    const uint64_t safety =
        shared ? (total_ram > 0 ? std::clamp<uint64_t>(total_ram / 12, 2ull << 30, 16ull << 30) : (4ull << 30))
               : (3072ull << 20);
    return budget > safety ? budget - safety : 0;
}

struct HostVmmTrack {
    uint64_t pinned = 0;
    uint64_t initial_budget = 0;
    uint64_t initial_host_cap = ~uint64_t(0);
    uint64_t initial_vram_cap = ~uint64_t(0);
    uint64_t initial_nvml_free = ~uint64_t(0);
    uint64_t initial_cuda_free = ~uint64_t(0);
    bool initial_vram_ok = false;
    bool initial_has_nvml = false;
    std::string initial_why;
    bool budget_known = false;
    bool warned = false;
};
constexpr int kMaxTrackedDevices = 16;
std::mutex g_host_vmm_mu;
HostVmmTrack g_host_vmm_dev[kMaxTrackedDevices]{};
HostVmmTrack g_host_vmm_shared{};

// The per-device budgets cannot see the other cards' private mappings. Caller holds g_host_vmm_mu.
uint64_t aggregate_vmm_room(bool shared) {
    const uint64_t half = platform::total_physical_memory() / 2;
    if (!half) return ~uint64_t(0);
    const uint64_t cap = host_vmm_cap(half, shared);
    uint64_t pinned = g_host_vmm_shared.pinned;
    for (const auto& track : g_host_vmm_dev) pinned += track.pinned;
    return cap > pinned ? cap - pinned : 0;
}
}  // namespace

uint64_t host_vmm_peer_reserve(int device, uint64_t reserve, uint64_t bytes, uint64_t unit) {
    if constexpr (!platform::kBoundHostRegistration) return 0;
    OnDevice on(device);
    size_t room = 0, nvml = 0, total = 0;
    if (on.previous < 0 || gpu_mem_info(&room, &total) != cudaSuccess || !nvml_device_memory(nvml, total)) {
        (void) cudaGetLastError();
        return 0;
    }
    if (!unit || room <= reserve || reserve < kNvmlHeadroom || nvml < room) return 0;
    const uint64_t homes = room - reserve;
    const uint64_t cap = (nvml - homes - kNvmlHeadroom) * kNvmlPinRatio;
    if (bytes <= homes + cap) return 0;
    uint64_t budget = 0;
    std::string why;
    if (!host_vmm_pin_budget(budget, why, true)) return 0;
    const uint64_t host_cap = host_vmm_cap(budget, true);
    const uint64_t ram = bytes - homes;
    const uint64_t ram_room = ram_tier_room(platform::pinnable_memory(), platform::ram_reserve(), true);
    // Each byte given back adds one byte to RAM but raises the peer's pin limit by kNvmlPinRatio bytes.
    // Stop at the host limit even if part of the tier must remain pageable. Leave one unit for rounding.
    uint64_t extra = 0;
    while (cap + extra * kNvmlPinRatio < std::min(host_cap, ram + extra)) {
        const uint64_t next = extra + unit;
        if (next > room / 10 || next + unit > homes || ram + next + unit > ram_room) break;
        extra = next;
    }
    return extra;
}

RamAllocation::~RamAllocation() { reset(); }

RamAllocation::RamAllocation(RamAllocation&& other) noexcept { *this = std::move(other); }

RamAllocation& RamAllocation::operator=(RamAllocation&& other) noexcept {
    if (this == &other) return *this;
    reset();
    data_ = std::exchange(other.data_, nullptr);
    bytes_ = std::exchange(other.bytes_, 0);
    capacity_ = std::exchange(other.capacity_, 0);
    allocation_pinned_ = std::exchange(other.allocation_pinned_, false);
    vmm_capped_ = std::exchange(other.vmm_capped_, false);
    vmm_shared_ = std::exchange(other.vmm_shared_, false);
    vmm_device_ = std::exchange(other.vmm_device_, -1);
    return *this;
}

bool RamAllocation::allocate(uint64_t bytes, bool pin, bool huge, bool all_devices) {
    reset();
    if (!bytes) return true;
    if (bytes > SIZE_MAX - ((2ull << 20) - 1)) return false;
    if constexpr (platform::kPreferHostVmm) {
        const uint64_t granularity = pin ? vmm::host_granularity() : 0;
        if (granularity > 0) {
            std::lock_guard<std::mutex> lk(g_host_vmm_mu);
            int dev_count = 0;
            const bool multi_gpu = (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 1);
            if (!multi_gpu) (void) cudaGetLastError();
            int cur_dev = 0;
            if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev < 0 || cur_dev >= kMaxTrackedDevices) {
                (void) cudaGetLastError();
                cur_dev = 0;
            }
            const bool shared = all_devices && multi_gpu;
            HostVmmTrack& track = shared ? g_host_vmm_shared : g_host_vmm_dev[cur_dev];
            uint64_t budget = 0;
            std::string why;
            const bool known = host_vmm_pin_budget(budget, why, /*all_devices=*/shared);
            const uint64_t host_cap = known ? host_vmm_cap(budget, shared) : ~uint64_t(0);
            uint64_t cur_safe = host_cap;
            // On WDDM, mapping host VMM pages into a GPU context can hit a hidden local VidMm residency ceiling
            // that cudaMemGetInfo() does not deduct incrementally until it abruptly fails with code 2 (out of memory).
            // Bound cumulative host VMM per track from each mapped card's real free local VRAM (NVML when available,
            // falling back to cudaMemGetInfo) so single, peer, and split all fall back cleanly to pageable RAM
            // whenever dense weights or large contexts leave tight VRAM headroom.
            const auto min_mapped_vram = [&](uint64_t& min_nvml_vf, uint64_t& min_cuda_vf, bool& has_nvml) -> bool {
                if constexpr (!platform::kBoundHostRegistration) {
                    min_nvml_vf = min_cuda_vf = ~uint64_t(0);
                    has_nvml = false;
                    return true;
                } else {
                    min_nvml_vf = min_cuda_vf = ~uint64_t(0);
                    has_nvml = true;
                    const auto check_dev = [&](int d) -> bool {
                        const bool sw = d != cur_dev;
                        if (sw && cudaSetDevice(d) != cudaSuccess) { (void) cudaGetLastError(); return false; }
                        size_t vf = 0, vt = 0;
                        const cudaError_t e = cudaMemGetInfo(&vf, &vt);
                        size_t nf = 0, nt = 0;
                        const bool nvml_ok = (e == cudaSuccess) && nvml_device_memory(nf, nt);
                        if (sw) (void) cudaSetDevice(cur_dev);
                        if (e != cudaSuccess) { (void) cudaGetLastError(); return false; }
                        min_cuda_vf = std::min<uint64_t>(min_cuda_vf, (uint64_t) vf);
                        if (nvml_ok) min_nvml_vf = std::min<uint64_t>(min_nvml_vf, (uint64_t) nf);
                        else has_nvml = false;
                        return true;
                    };
                    if (shared) {
                        for (int d = 0; d < dev_count; ++d)
                            if ((d == cur_dev || device_ctx_active(d)) && !check_dev(d)) return false;
                        return min_cuda_vf != ~uint64_t(0);
                    }
                    return check_dev(cur_dev);
                }
            };
            const auto track_name = [&]() -> std::string {
                return shared ? "shared" : ("CUDA" + std::to_string(cur_dev));
            };
            const auto vram_cap_from = [](uint64_t nvml_vf, uint64_t cuda_vf, bool has_nvml) -> uint64_t {
                if (has_nvml) return nvml_vf > kNvmlHeadroom ? (nvml_vf - kNvmlHeadroom) * kNvmlPinRatio : 0;
                constexpr uint64_t kCudaHeadroom = 256ull << 20;
                return cuda_vf > kCudaHeadroom ? (cuda_vf - kCudaHeadroom) * 64ull : 0;
            };
            if (track.pinned == 0) {
                track.initial_host_cap = host_cap;
                track.initial_why = why;
                track.initial_vram_cap = ~uint64_t(0);
                track.initial_nvml_free = ~uint64_t(0);
                track.initial_cuda_free = ~uint64_t(0);
                track.initial_vram_ok = false;
                track.initial_has_nvml = false;
                if constexpr (platform::kBoundHostRegistration) {
                    uint64_t min_nvml_vf = ~uint64_t(0), min_cuda_vf = ~uint64_t(0);
                    bool has_nvml = false;
                    if (min_mapped_vram(min_nvml_vf, min_cuda_vf, has_nvml)) {
                        const uint64_t vram_cap = vram_cap_from(min_nvml_vf, min_cuda_vf, has_nvml);
                        track.initial_vram_ok = true;
                        track.initial_has_nvml = has_nvml;
                        track.initial_nvml_free = min_nvml_vf;
                        track.initial_cuda_free = min_cuda_vf;
                        track.initial_vram_cap = vram_cap;
                        cur_safe = std::min(cur_safe, vram_cap);
                        track.budget_known = true;
                        track.initial_budget = cur_safe;
                    } else {
                        track.budget_known = true;
                        track.initial_budget = 0;
                    }
                } else {
                    (void) vram_cap_from;
                    track.budget_known = known;
                    track.initial_budget = cur_safe;
                }
            }
            uint64_t remaining = cur_safe;
            if (track.budget_known) {
                const uint64_t tracked =
                    track.initial_budget > track.pinned ? track.initial_budget - track.pinned : 0;
                remaining = std::min(remaining, tracked);
            }
            if constexpr (platform::kBoundHostRegistration)
                remaining = std::min(remaining, aggregate_vmm_room(shared));
            // Track cumulative host-VMM allocations per adapter (or across adapters for shared peer mappings)
            // so multi-layer loops stay below WDDM host commit and hidden local VidMm ceilings.
            if (bytes <= remaining / granularity * granularity) {
                data_ = vmm::alloc_host(bytes, capacity_, all_devices);
                if (data_ != nullptr) {
                    bool post_ok = true;
                    if constexpr (platform::kBoundHostRegistration) {
                        uint64_t post_nvml = ~uint64_t(0), post_cuda = ~uint64_t(0);
                        bool post_has_nvml = false;
                        post_ok = min_mapped_vram(post_nvml, post_cuda, post_has_nvml);
                    }
                    if (!post_ok) {
                        vmm::free_host(data_, capacity_);
                        data_ = nullptr;
                        capacity_ = 0;
                        vmm_capped_ = true;
                        track.budget_known = true;
                        if constexpr (platform::kBoundHostRegistration) {
                            uint64_t rb_nvml = ~uint64_t(0), rb_cuda = ~uint64_t(0);
                            bool rb_has_nvml = false;
                            if (min_mapped_vram(rb_nvml, rb_cuda, rb_has_nvml)) {
                                const uint64_t rb_cap = vram_cap_from(rb_nvml, rb_cuda, rb_has_nvml);
                                track.initial_budget = std::min<uint64_t>(track.pinned, rb_cap);
                                xolotl::log::warn(
                                    "RAM allocation",
                                    "host VMM rollback on %s at %.2f GiB (re-derived limit %.2f GiB); keeping remaining spans pageable",
                                    track_name().c_str(), (double) track.pinned / 1073741824.0,
                                    (double) rb_cap / 1073741824.0);
                            } else {
                                track.initial_budget = track.pinned;
                                xolotl::log::warn(
                                    "RAM allocation",
                                    "host VMM rollback on %s at %.2f GiB: device memory query still failing; keeping remaining spans pageable",
                                    track_name().c_str(), (double) track.pinned / 1073741824.0);
                            }
                        } else {
                            track.initial_budget = track.pinned;
                        }
                        track.warned = true;
                    } else {
                        allocation_pinned_ = true;
                        vmm_shared_ = shared;
                        vmm_device_ = shared ? -1 : cur_dev;
                        track.pinned += capacity_;
                    }
                } else {
                    vmm_capped_ = true;
                    if (!track.warned) {
                        track.warned = true;
                        xolotl::log::warn(
                            "RAM allocation",
                            "host VMM allocation refused on %s at %.2f GiB (%.2f GiB requested); keeping remaining spans pageable",
                            track_name().c_str(), (double) track.pinned / 1073741824.0, (double) bytes / 1073741824.0);
                    }
                }
            } else {
                vmm_capped_ = true;
                if (!track.warned) {
                    track.warned = true;
                    auto fmt_gib = [](uint64_t v) -> std::string {
                        if (v == ~uint64_t(0)) return "unbounded";
                        char b[32];
                        std::snprintf(b, sizeof b, "%.2f GiB", (double) v / 1073741824.0);
                        return b;
                    };
                    std::string detail = "req " + fmt_gib(bytes) + ", host_cap " + fmt_gib(track.initial_host_cap);
                    if (!track.initial_why.empty()) detail += " (" + track.initial_why + ")";
                    if constexpr (platform::kBoundHostRegistration) {
                        if (track.initial_vram_ok) {
                            detail += ", nvml_free " +
                                      (track.initial_has_nvml ? fmt_gib(track.initial_nvml_free) : std::string("n/a")) +
                                      ", cuda_free " + fmt_gib(track.initial_cuda_free) + ", vram_cap " +
                                      fmt_gib(track.initial_vram_cap);
                        } else {
                            detail += ", vram_cap query-failed";
                        }
                    }
                    xolotl::log::warn(
                        "RAM allocation",
                        "host VMM cap reached on %s (%.2f GiB pinned, %.2f GiB limit; %s); keeping remaining spans pageable",
                        track_name().c_str(), (double) track.pinned / 1073741824.0,
                        (double) (track.budget_known ? track.initial_budget : cur_safe) / 1073741824.0,
                        detail.c_str());
                }
            }
        }
    }
    if (!data_) {
        data_ = alloc_ram(bytes, huge);
        if (data_) capacity_ = ram_padded(bytes);
    }
    if (!data_) return false;
    bytes_ = bytes;
    return true;
}

void RamAllocation::reset() {
    if (allocation_pinned_) {
        vmm::free_host(data_, capacity_);
        std::lock_guard<std::mutex> lk(g_host_vmm_mu);
        HostVmmTrack* track = vmm_shared_ ? &g_host_vmm_shared
                                          : (vmm_device_ >= 0 && vmm_device_ < kMaxTrackedDevices
                                                 ? &g_host_vmm_dev[vmm_device_]
                                                 : nullptr);
        if (track != nullptr) {
            track->pinned = track->pinned > capacity_ ? track->pinned - capacity_ : 0;
            if (track->pinned == 0) {
                track->budget_known = false;
                track->initial_budget = 0;
                track->warned = false;
            }
        }
    } else {
        platform::free_aligned(data_);
    }
    data_ = nullptr;
    bytes_ = capacity_ = 0;
    allocation_pinned_ = false;
    vmm_capped_ = false;
    vmm_shared_ = false;
    vmm_device_ = -1;
}

RamPin pin_ram(const RamAllocation& allocation, const std::vector<uint64_t>& bounds, bool mapped,
               const uint8_t** device) {
    if (device) *device = nullptr;
    if (!allocation.data()) return {};
    if (allocation.allocation_pinned()) {
        RamPin p;
        p.registered_bytes = allocation.capacity();
        p.allocation_backed = true;
        if (device) *device = allocation.data();
        return p;
    }
    return pin_ram(allocation.data(), allocation.capacity(), allocation.bytes(), bounds, mapped, device);
}

namespace {
// Runs f(part of a span, bytes) over all spans, in order, on `threads` threads.
template <class F>
void over_spans(const std::vector<RamAllocation>& allocations, int threads, F f) {
    constexpr uint64_t kPart = 64ull << 20;   // short, so that no call holds the address space for long
    std::vector<std::pair<uint8_t*, uint64_t>> parts;
    for (const RamAllocation& a : allocations)
        if (a.data() && !a.allocation_pinned())
            for (uint64_t at = 0; at < a.capacity(); at += kPart) parts.emplace_back(a.data() + at, std::min(kPart, a.capacity() - at));
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (int i = 0; i < threads; ++i)
        pool.emplace_back([&] {
            for (size_t k; (k = next++) < parts.size();)
                if (!f(parts[k].first, parts[k].second)) next = parts.size();
        });
    for (auto& t : pool) t.join();
}
}  // namespace

void populate_ram_spans(const std::vector<RamAllocation>& allocations, int threads) {
#if defined(__linux__)
    constexpr int kPopulateWrite = 23;   // MADV_POPULATE_WRITE (Linux 5.14), absent from older headers; present pages keep their bytes
    over_spans(allocations, threads, [](uint8_t* p, uint64_t n) { return madvise(p, (size_t) n, kPopulateWrite) == 0; });
#else
    (void) allocations, (void) threads;
#endif
}

void drop_ram_spans(const std::vector<RamAllocation>& allocations, int threads) {
#if defined(__linux__)
    over_spans(allocations, threads, [](uint8_t* p, uint64_t n) { (void) madvise(p, (size_t) n, MADV_DONTNEED); return true; });
#else
    (void) allocations, (void) threads;
#endif
}

std::vector<RamPin> pin_ram_spans(const std::vector<RamAllocation>& allocations, bool mapped) {
    std::vector<uint8_t*> ordinary;
    std::vector<uint64_t> bytes;
    bool has_ordinary = false;
    for (const auto& a : allocations) {
        const bool skip_reg = a.allocation_pinned() || (platform::kBoundHostRegistration && a.vmm_capped());
        ordinary.push_back(skip_reg ? nullptr : a.data());
        bytes.push_back(a.bytes());
        has_ordinary = has_ordinary || ordinary.back() != nullptr;
    }
    auto pins = has_ordinary ? pin_ram_spans(ordinary, bytes, mapped) : std::vector<RamPin>(allocations.size());
    for (size_t i = 0; i < allocations.size(); ++i) {
        if (allocations[i].allocation_pinned()) {
            pins[i] = pin_ram(allocations[i], {}, mapped);
        } else if (platform::kBoundHostRegistration && allocations[i].vmm_capped()) {
            pins[i].capped = true;
            pins[i].refused = "over the pin budget";
            pins[i].lock_note = "none (kept pageable)";
        }
    }
    return pins;
}

std::vector<RamPin> pin_ram_spans(const std::vector<uint8_t*>& spans, const std::vector<uint64_t>& bytes, bool mapped) {
    uint64_t budget = 0;
    std::string why;
    const size_t n = std::min(spans.size(), bytes.size());
    bool known = platform::kBoundHostRegistration ? host_pin_budget(budget, why) : platform::pin_budget(budget, why);
    std::vector<RamPin> pins(spans.size());
    uint64_t pinned = 0;
    if constexpr (platform::kBoundHostRegistration) {
        {
            std::lock_guard<std::mutex> lk(g_host_vmm_mu);
            const uint64_t room = aggregate_vmm_room(false);
            if (room != ~uint64_t(0)) {
                budget = known ? std::min(budget, room) : room;
                known = true;
            }
            if (known) {
                if (g_host_vmm_shared.budget_known) {
                    const uint64_t tracked = g_host_vmm_shared.initial_budget > g_host_vmm_shared.pinned
                                                 ? g_host_vmm_shared.initial_budget - g_host_vmm_shared.pinned
                                                 : 0;
                    budget = std::min(budget, tracked);
                }
                for (int d = 0; d < kMaxTrackedDevices; ++d) {
                    if (!g_host_vmm_dev[d].budget_known) continue;
                    const uint64_t tracked = g_host_vmm_dev[d].initial_budget > g_host_vmm_dev[d].pinned
                                                 ? g_host_vmm_dev[d].initial_budget - g_host_vmm_dev[d].pinned
                                                 : 0;
                    budget = std::min(budget, tracked);
                }
            }
        }
        for (size_t i = 0; i < n; ++i) {
            if (spans[i] == nullptr) continue;
            const uint64_t padded = ram_padded(bytes[i]);
            // Adapter usage can lag registration; also charge each span against the initial allowance.
            const uint64_t remaining = known ? (budget > pinned ? budget - pinned : 0) : ~uint64_t(0);
            pins[i] = pin_ram_bounded(spans[i], padded, bytes[i], {}, mapped, nullptr, remaining);
            pinned += pins[i].registered_bytes;
        }
    } else {
        uint64_t total = 0;
        for (size_t i = 0; i < n; ++i)
            if (spans[i] != nullptr) total += ram_padded(bytes[i]);
        const bool limited = known && budget < total;
        for (size_t i = 0; i < n; ++i) {
            if (spans[i] == nullptr) continue;
            const uint64_t padded = ram_padded(bytes[i]);
            const bool room = !limited || (pinned <= budget && padded <= budget - pinned);
            pins[i] = pin_ram(spans[i], room ? padded : 0, bytes[i], {}, mapped);
            pinned += pins[i].registered_bytes;
        }
    }
    return pins;
}

}  // namespace xolotl::core
