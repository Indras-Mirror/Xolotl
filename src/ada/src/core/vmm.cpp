// src/core/vmm.cpp - the driver's virtual memory functions through the runtime's entry points (no link against the
// driver library).  Read the header first.
#include "xolotl/core/vmm.hpp"
#include "xolotl/log.hpp"

#include <cuda_runtime.h>
#include <cuda.h>
#include <algorithm>
#include <vector>

namespace xolotl::core::vmm {
namespace {
struct Fns {
    CUresult (CUDAAPI* device_get)(CUdevice*, int) = nullptr;
    CUresult (CUDAAPI* attribute)(int*, CUdevice_attribute, CUdevice) = nullptr;
    CUresult (CUDAAPI* granularity)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
    CUresult (CUDAAPI* reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
    CUresult (CUDAAPI* address_free)(CUdeviceptr, size_t) = nullptr;
    CUresult (CUDAAPI* create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*,
                               unsigned long long) = nullptr;
    CUresult (CUDAAPI* release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult (CUDAAPI* map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
    CUresult (CUDAAPI* unmap)(CUdeviceptr, size_t) = nullptr;
    CUresult (CUDAAPI* set_access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
    CUresult (CUDAAPI* error_name)(CUresult, const char**) = nullptr;   // optional: only the warnings use it
    bool ok = false;
};

const Fns& fns() {
    static const Fns v = [] {
        Fns x;
        x.ok = driver_entry("cuDeviceGet", x.device_get) && driver_entry("cuDeviceGetAttribute", x.attribute) &&
               driver_entry("cuMemGetAllocationGranularity", x.granularity) &&
               driver_entry("cuMemAddressReserve", x.reserve) && driver_entry("cuMemAddressFree", x.address_free) &&
               driver_entry("cuMemCreate", x.create) && driver_entry("cuMemRelease", x.release) &&
               driver_entry("cuMemMap", x.map) && driver_entry("cuMemUnmap", x.unmap) &&
               driver_entry("cuMemSetAccess", x.set_access);
        (void) driver_entry("cuGetErrorName", x.error_name);
        return x;
    }();
    return v;
}

/// The driver's name for `r` (CUDA_ERROR_OUT_OF_MEMORY), or "unknown" when the driver gives none.
const char* error_name(CUresult r) {
    const char* s = nullptr;
    const Fns& v = fns();
    return v.error_name && v.error_name(r, &s) == CUDA_SUCCESS && s ? s : "unknown";
}

int current_device() {
    int dev = 0;
    cudaGetDevice(&dev);
    return dev;
}

CUmemAllocationProp device_prop(int dev) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    return prop;
}
}  // namespace

bool supported() {
    const Fns& v = fns();
    int supported = 0;
    CUdevice cu = 0;
    return v.ok && v.device_get(&cu, current_device()) == CUDA_SUCCESS &&
           v.attribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu) == CUDA_SUCCESS &&
           supported != 0;
}

uint64_t granularity() {
    const Fns& v = fns();
    if (!v.ok) return 0;
    const CUmemAllocationProp prop = device_prop(current_device());
    size_t g = 0;
    if (v.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS) return 0;
    return (uint64_t) g;
}

namespace {
// Separate backing allocations avoid the driver's single-allocation limit while preserving one address range.
constexpr uint64_t kHostPieceBytes = 2ull << 30;

bool host_prop(CUmemAllocationProp& prop, size_t& g) {
    const Fns& v = fns();
    int dev = 0, supported = 0, node = -1;
    CUdevice cu;
    if (!v.ok || cudaGetDevice(&dev) != cudaSuccess || v.device_get(&cu, dev) != CUDA_SUCCESS ||
        v.attribute(&supported, CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu) != CUDA_SUCCESS ||
        !supported || v.attribute(&node, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cu) != CUDA_SUCCESS) return false;
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = {CU_MEM_LOCATION_TYPE_HOST_NUMA, node < 0 ? 0 : node};
    return v.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && g;
}
}

uint64_t host_granularity() {
    CUmemAllocationProp prop{};
    size_t g = 0;
    return host_prop(prop, g) ? g : 0;
}

bool host_mappable(int dev) {
    const Fns& v = fns();
    CUdevice cu = 0;
    int can = 0;
    return v.ok && v.device_get(&cu, dev) == CUDA_SUCCESS &&
           v.attribute(&can, CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu) == CUDA_SUCCESS &&
           can != 0;
}

namespace {
// Who may read and write a host VMM piece: the host, the current card, and every other card that can map host VMM
// memory.  The device aliases of a host VMM range are read by more than the card that made it: a layer split's later
// stage with experts out of VRAM stages its PCIe groups out of the experts' RAM copy with a copy kernel on its own
// card, and a card left out of the access list faults on that read (an illegal memory access that ends the engine).
std::vector<CUmemAccessDesc> host_access(const CUmemLocation& host, int dev, bool all_devices) {
    std::vector<CUmemAccessDesc> a = {{host, CU_MEM_ACCESS_FLAGS_PROT_READWRITE},
                                      {{CU_MEM_LOCATION_TYPE_DEVICE, dev}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE}};
    if (!all_devices) return a;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) { (void) cudaGetLastError(); return a; }
    for (int d = 0; d < count; ++d)
        if (d != dev && host_mappable(d))
            a.push_back({{CU_MEM_LOCATION_TYPE_DEVICE, d}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE});
    return a;
}
}  // namespace

uint8_t* alloc_host(uint64_t bytes, uint64_t& mapped, bool all_devices) {
    mapped = 0;
    const Fns& v = fns();
    CUmemAllocationProp prop{};
    size_t g = 0;
    if (!bytes || !host_prop(prop, g) || kHostPieceBytes % g != 0) return nullptr;
    const int dev = current_device();
    if (bytes > SIZE_MAX - (g - 1)) return nullptr;
    size_t n = (bytes + g - 1) / g * g;
    CUdeviceptr p = 0;
    const auto refused = [&](const char* op, CUresult error, uint64_t off) {
        xolotl::log::warn("xolotl memory", "host VMM %s at %.2f of %.2f GiB on CUDA%d failed: %s (%d)",
                          op, off / 1073741824.0, n / 1073741824.0, dev, error_name(error), (int) error);
    };
    CUresult error = v.reserve(&p, n, 0, 0, 0);
    if (error != CUDA_SUCCESS) { refused("reserve", error, 0); return nullptr; }
    std::vector<CUmemAccessDesc> access = host_access(prop.location, dev, all_devices);
    uint64_t off = 0;
    for (; off < n;) {
        const uint64_t piece = std::min<uint64_t>(kHostPieceBytes, n - off);
        CUmemGenericAllocationHandle h;
        const char* op = "create";
        error = v.create(&h, piece, &prop, 0);
        if (error == CUDA_SUCCESS) {
            op = "map";
            error = v.map(p + off, piece, 0, h, 0);
            v.release(h);   // a successful mapping owns the physical allocation
            if (error == CUDA_SUCCESS) {
                op = "access";
                error = v.set_access(p + off, piece, access.data(), access.size());
                if (error == CUDA_SUCCESS) { off += piece; continue; }
                v.unmap(p + off, piece);
            }
        }
        refused(op, error, off);
        for (uint64_t at = 0; at < off; at += kHostPieceBytes)
            v.unmap(p + at, std::min<uint64_t>(kHostPieceBytes, off - at));
        v.address_free(p, n);
        return nullptr;
    }
    mapped = n;
    return reinterpret_cast<uint8_t*>(p);
}

void free_host(uint8_t* ptr, uint64_t mapped) {
    if (!ptr) return;
    auto p = reinterpret_cast<CUdeviceptr>(ptr);
    for (uint64_t off = 0; off < mapped; off += kHostPieceBytes)
        fns().unmap(p + off, std::min<uint64_t>(kHostPieceBytes, mapped - off));
    fns().address_free(p, mapped);
}

uint8_t* reserve(uint64_t bytes, uint64_t align) {
    const Fns& v = fns();
    CUdeviceptr va = 0;
    if (!v.ok || v.reserve(&va, (size_t) bytes, (size_t) align, 0, 0) != CUDA_SUCCESS) return nullptr;
    return reinterpret_cast<uint8_t*>(va);
}

bool release_range(uint8_t* va, uint64_t bytes) {
    if (va == nullptr || bytes == 0) return true;
    const Fns& v = fns();
    if (!v.ok) return false;
    const CUresult r = v.address_free(reinterpret_cast<CUdeviceptr>(va), (size_t) bytes);
    if (r == CUDA_SUCCESS) return true;
    xolotl::log::error("xolotl memory", "cuMemAddressFree failed: %s (%d) for %llu B",
                       error_name(r), (int) r, (unsigned long long) bytes);
    return false;
}

unsigned long long map(uint8_t* va, uint64_t bytes, bool* out_of_memory) {
    if (out_of_memory) *out_of_memory = false;
    const Fns& v = fns();
    if (!v.ok) return 0;
    const int dev = current_device();
    const CUmemAllocationProp prop = device_prop(dev);
    const CUdeviceptr p = reinterpret_cast<CUdeviceptr>(va);
    CUmemGenericAllocationHandle h = 0;
    if (const CUresult r = v.create(&h, (size_t) bytes, &prop, 0); r != CUDA_SUCCESS) {
        if (out_of_memory) *out_of_memory = r == CUDA_ERROR_OUT_OF_MEMORY;
        return 0;
    }
    if (const CUresult r = v.map(p, (size_t) bytes, 0, h, 0); r != CUDA_SUCCESS) {
        if (out_of_memory) *out_of_memory = r == CUDA_ERROR_OUT_OF_MEMORY;
        xolotl::log::warn("xolotl memory", "cuMemMap failed: %s (%d) for %llu B", error_name(r), (int) r,
                          (unsigned long long) bytes);
        v.release(h);
        return 0;
    }
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (const CUresult r = v.set_access(p, (size_t) bytes, &access, 1); r != CUDA_SUCCESS) {
        if (out_of_memory) *out_of_memory = r == CUDA_ERROR_OUT_OF_MEMORY;
        xolotl::log::warn("xolotl memory", "cuMemSetAccess failed: %s (%d) for %llu B", error_name(r), (int) r,
                          (unsigned long long) bytes);
        v.unmap(p, (size_t) bytes);
        v.release(h);
        return 0;
    }
    return (unsigned long long) h;
}

bool unmap(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    const Fns& v = fns();
    if (!v.ok || va == nullptr || bytes == 0 || handle == 0) return false;
    const CUresult ru = v.unmap(reinterpret_cast<CUdeviceptr>(va), (size_t) bytes);
    if (ru != CUDA_SUCCESS) {
        xolotl::log::warn("xolotl memory", "cuMemUnmap failed: %s (%d) for %llu B", error_name(ru), (int) ru,
                          (unsigned long long) bytes);
        return false;
    }
    const CUresult rr = v.release((CUmemGenericAllocationHandle) handle);
    if (rr != CUDA_SUCCESS) {
        xolotl::log::warn("xolotl memory", "cuMemRelease failed: %s (%d) after unmapping %llu B", error_name(rr),
                          (int) rr, (unsigned long long) bytes);
    }
    return true;
}

unsigned long long create(uint64_t bytes, bool* out_of_memory) {
    if (out_of_memory) *out_of_memory = false;
    const Fns& v = fns();
    if (!v.ok) return 0;
    const CUmemAllocationProp prop = device_prop(current_device());
    CUmemGenericAllocationHandle h = 0;
    const CUresult r = v.create(&h, (size_t) bytes, &prop, 0);
    if (out_of_memory) *out_of_memory = r == CUDA_ERROR_OUT_OF_MEMORY;
    return r == CUDA_SUCCESS ? (unsigned long long) h : 0;
}

bool map_handle(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    const Fns& v = fns();
    if (!v.ok || handle == 0) return false;
    const CUdeviceptr p = reinterpret_cast<CUdeviceptr>(va);
    if (v.map(p, (size_t) bytes, 0, (CUmemGenericAllocationHandle) handle, 0) != CUDA_SUCCESS) return false;
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = current_device();
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (v.set_access(p, (size_t) bytes, &access, 1) == CUDA_SUCCESS) return true;
    v.unmap(p, (size_t) bytes);
    return false;
}

bool unmap_only(uint8_t* va, uint64_t bytes) {
    if (va == nullptr || bytes == 0) return true;
    const Fns& v = fns();
    if (!v.ok) return false;
    const CUresult r = v.unmap(reinterpret_cast<CUdeviceptr>(va), (size_t) bytes);
    if (r == CUDA_SUCCESS) return true;
    xolotl::log::error("xolotl memory", "cuMemUnmap failed: %s (%d) for %llu B",
                       error_name(r), (int) r, (unsigned long long) bytes);
    return false;
}

bool release(unsigned long long handle) {
    if (handle == 0) return true;
    const Fns& v = fns();
    if (!v.ok) return false;
    const CUresult r = v.release((CUmemGenericAllocationHandle) handle);
    if (r == CUDA_SUCCESS) return true;
    xolotl::log::error("xolotl memory", "cuMemRelease failed: %s (%d)", error_name(r), (int) r);
    return false;
}

}  // namespace xolotl::core::vmm
