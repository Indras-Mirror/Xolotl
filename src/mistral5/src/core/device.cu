// src/core/device.cu - the CUDA side of the runtime core.
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/device.hpp"
#include "xolotl/core/cuda_cc.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/platform/dynlib.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <limits>

namespace xolotl::core {

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw CudaError(std::string(what) + ": " + cudaGetErrorString(e), (int) e);
    }
}

// A NaN pattern, not zero.  Zeros read from uninitialised memory are indistinguishable from real zeros in a
// dequantized weight or a masked attention score, which is exactly the kind of wrong-but-plausible value the
// Phase 1 harnesses kept catching.
__global__ void poison_kernel(float* p, uint64_t n_floats) {
    const uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_floats) p[i] = __int_as_float(0x7fc00000);
}


}  // namespace

namespace {
std::atomic<int> g_plan_device{-1};   // plan_sms_device
std::atomic<int> g_plan_sms[64];      // per ordinal, 0 until read
}  // namespace

void plan_sms_device(int ordinal) { g_plan_device.store(ordinal, std::memory_order_relaxed); }

int plan_sms(int ordinal) {
    int dev = g_plan_device.load(std::memory_order_relaxed);
    if (dev < 0) dev = ordinal;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        dev = 0;
    }
    if (dev < 0 || dev >= 64) dev = 0;
    int v = g_plan_sms[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || v <= 0) {
            cudaGetLastError();
            v = 1;
        }
        g_plan_sms[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

int device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return count < 0 ? 0 : count;
}

bool device_summary(int ordinal, std::string& name, std::string& detail) {
    cudaDeviceProp p{};
    if (ordinal < 0 || ordinal >= device_count() || cudaGetDeviceProperties(&p, ordinal) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "compute capability %d.%d, %.1f GiB", p.major, p.minor,
                  (double) p.totalGlobalMem / (1024.0 * 1024 * 1024));
    name = p.name;
    detail = buf;
    return true;
}

bool device_pci_bus_id(int ordinal, std::string& id) {
    char buf[64] = {};
    if (ordinal < 0 || cudaDeviceGetPCIBusId(buf, sizeof buf, ordinal) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    id = buf;
    return true;
}

bool device_is_integrated(int ordinal) {
    if (ordinal < 0) return false;
    int integrated = 0;
    if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, ordinal) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return integrated != 0;
}

DeviceRates device_rates(int ordinal) {
    DeviceRates r;
    std::string bus;
    int sms = 0;
    if (!device_pci_bus_id(ordinal, bus) || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, ordinal) != cudaSuccess) {
        cudaGetLastError();
        return r;
    }
    const platform::DynLib lib = platform::DynLib::open_nvml();
    if (!lib) return r;
    const auto init = lib.sym<int (*)()>("nvmlInit_v2");
    const auto shut = lib.sym<int (*)()>("nvmlShutdown");
    const auto by_bus = lib.sym<int (*)(const char*, void**)>("nvmlDeviceGetHandleByPciBusId_v2");
    const auto gen = lib.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetMaxPcieLinkGeneration");
    const auto width = lib.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetCurrPcieLinkWidth");
    const auto clk = lib.sym<int (*)(void*, int, unsigned*)>("nvmlDeviceGetMaxClockInfo");
    if (!init || !by_bus || init() != 0) return r;
    void* h = nullptr;
    unsigned g = 0, w = 0, mhz = 0;
    if (by_bus(bus.c_str(), &h) == 0) {
        // per lane and direction, after line encoding: 8b/10b to generation 2, 128b/130b from generation 3 on
        static constexpr double kLaneBytes[] = {0, 0.25e9, 0.5e9, 0.985e9, 1.969e9, 3.938e9, 7.877e9};
        // an integrated GPU hangs off no PCIe link, yet its driver answers generation 1 at width x1, both with
        // NVML_SUCCESS: a plan built on that 0.25 GB/s "link" is worse off than on nothing, which is what a card
        // NVML cannot open leaves as unknown.
        const bool on_link = !device_is_integrated(ordinal);
        if (on_link && gen && width && gen(h, &g) == 0 && width(h, &w) == 0 && g >= 1 && g <= 6)
            r.link_bytes = kLaneBytes[g] * w;
        if (clk && clk(h, 1 /* NVML_CLOCK_SM */, &mhz) == 0) r.sm_hz = (double) sms * mhz * 1e6;
    }
    if (shut) shut();
    return r;
}

namespace {

std::string device_fault(const char* call, cudaError_t e, int ordinal) {
    return std::string(call) + ": " + cudaGetErrorString(e) + " (code " + std::to_string((int) e) + "), device " +
           std::to_string(ordinal) + " of " + std::to_string(device_count());
}

}  // namespace

bool device_memory(int ordinal, uint64_t& free_bytes, uint64_t& total_bytes, std::string& why) {
    int prev = 0;
    cudaError_t e = cudaGetDevice(&prev);
    const int at = ordinal < 0 ? prev : ordinal;
    const char* call = "cudaGetDevice";
    if (e == cudaSuccess && ordinal >= 0 && ordinal != prev) {
        call = "cudaSetDevice";
        e = cudaSetDevice(ordinal);
    }
    size_t f = 0, t = 0;
    if (e == cudaSuccess) {
        call = "cudaMemGetInfo";
        e = xolotl::core::gpu_mem_info(&f, &t);
        if (ordinal >= 0 && ordinal != prev) cudaSetDevice(prev);
    }
    if (e != cudaSuccess) {
        why = device_fault(call, e, at);
        cudaGetLastError();
        return false;
    }
    free_bytes = f;
    total_bytes = t;
    return true;
}

bool devices_allocate(const std::vector<int>& ordinals, std::string& why) {
    for (int ordinal : ordinals) {
        uint64_t f = 0, t = 0;
        if (!device_memory(ordinal, f, t, why)) return false;
        int prev = 0;
        cudaGetDevice(&prev);
        const int d = ordinal < 0 ? prev : ordinal;
        void* p = nullptr;
        cudaError_t e = d == prev ? cudaSuccess : cudaSetDevice(d);
        if (e == cudaSuccess) {
            e = cudaMalloc(&p, 1ull << 20);
            if (e == cudaSuccess) cudaFree(p);
            if (d != prev) cudaSetDevice(prev);
        }
        if (e != cudaSuccess) {
            why = device_fault("cudaMalloc of 1 MiB", e, d);
            cudaGetLastError();
            return false;
        }
    }
    return true;
}

double device_h2d_gbps(int ordinal) {
    // The timed rate does not change in a run: probe once per card.
    static std::atomic<double> cached[64];
    if (ordinal >= 0 && ordinal < 64) {
        const double rate = cached[ordinal].load(std::memory_order_relaxed);
        if (rate > 0.0) return rate;
    }
    constexpr size_t kBytes = 256ull << 20;
    constexpr int kCopies = 6;
    int prev = 0;
    if (ordinal < 0 || ordinal >= device_count() || cudaGetDevice(&prev) != cudaSuccess || cudaSetDevice(ordinal) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    void* host = nullptr;
    void* dev = nullptr;
    cudaStream_t st = nullptr;
    cudaEvent_t ev[kCopies + 1] = {};
    bool ok = cudaHostAlloc(&host, kBytes, cudaHostAllocPortable) == cudaSuccess;
    ok = ok && cudaMalloc(&dev, kBytes) == cudaSuccess && cudaStreamCreate(&st) == cudaSuccess;
    for (cudaEvent_t& e : ev) ok = ok && cudaEventCreate(&e) == cudaSuccess;
    double best = 0;
    if (ok) {
        cudaMemcpyAsync(dev, host, kBytes, cudaMemcpyHostToDevice, st);   // the copy engine and the link up
        cudaStreamSynchronize(st);
        cudaEventRecord(ev[0], st);
        for (int i = 0; i < kCopies; ++i) {
            cudaMemcpyAsync(dev, host, kBytes, cudaMemcpyHostToDevice, st);
            cudaEventRecord(ev[i + 1], st);
        }
        if (cudaEventSynchronize(ev[kCopies]) == cudaSuccess)
            for (int i = 0; i < kCopies; ++i) {
                float ms = 0.f;
                if (cudaEventElapsedTime(&ms, ev[i], ev[i + 1]) == cudaSuccess && ms > 0.01f)
                    best = std::max(best, (double) kBytes / ((double) ms * 1e-3) / 1e9);
            }
    }
    for (cudaEvent_t e : ev)
        if (e) cudaEventDestroy(e);
    if (st) cudaStreamDestroy(st);
    if (dev) cudaFree(dev);
    if (host) cudaFreeHost(host);
    cudaGetLastError();
    cudaSetDevice(prev);
    if (best > 0.0 && ordinal >= 0 && ordinal < 64) cached[ordinal].store(best, std::memory_order_relaxed);
    return best;
}

}  // namespace xolotl::core


namespace xolotl::core {

std::string device_code_error() {
    // every .cu of the engine is compiled for the same CMAKE_CUDA_ARCHITECTURES, so this kernel stands for all
    cudaFuncAttributes a{};
    const cudaError_t e = cudaFuncGetAttributes(&a, poison_kernel);
    if (e == cudaSuccess) return {};
    cudaGetLastError();
    return cudaGetErrorString(e);
}

DeviceInfo device_info(int ordinal) {
    int count = 0;
    check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count == 0) {
        throw CudaError("no CUDA device is present; this build needs an NVIDIA GPU of compute capability " + cuda_cc_dotted(), -1);
    }
    if (ordinal < 0 || ordinal >= count) {
        throw CudaError("device ordinal " + std::to_string(ordinal) + " is out of range (have " +
                            std::to_string(count) + ")",
                        -1);
    }
    DeviceInfo d;
    d.ordinal = ordinal;
    check(cudaSetDevice(ordinal), "cudaSetDevice");

    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, ordinal), "cudaGetDeviceProperties");
    d.name = p.name;
    d.cc_major = p.major;
    d.cc_minor = p.minor;
    d.multi_processor_count = p.multiProcessorCount;

    size_t free_b = 0, total_b = 0;
    check(xolotl::core::gpu_mem_info(&free_b, &total_b), "cudaMemGetInfo");
    d.free_bytes = free_b;
    d.total_bytes = total_b;

    check(cudaDriverGetVersion(&d.driver_version), "cudaDriverGetVersion");
    check(cudaRuntimeGetVersion(&d.runtime_version), "cudaRuntimeGetVersion");

    // The binary holds code for one compute capability only; a card of another compute capability is refused here rather than failing
    // at its first kernel launch.
    if (!cuda_cc_is_ours(d.cc_major, d.cc_minor)) {
        const std::string hint = cuda_cc_package_hint(d.cc_major, d.cc_minor, kCudaCC);
        if (!hint.empty()) throw CudaError("device " + d.name + " is " + hint, -1);
        throw CudaError("device " + d.name + " reports compute capability " + std::to_string(d.cc_major) + "." +
                            std::to_string(d.cc_minor) + "; this build needs an NVIDIA GPU of compute capability " +
                            cuda_cc_dotted(),
                        -1);
    }
    return d;
}

DeviceArena::DeviceArena(uint64_t bytes, int ordinal, bool poison)
    : capacity_(bytes), ordinal_(ordinal), poison_(poison) {
    if (bytes == 0) throw CudaError("DeviceArena of 0 bytes", -1);
    check(cudaSetDevice(ordinal), "cudaSetDevice");
    // One allocation for the whole region.  cudaMalloc of a large block is the thing that can fail late, so it
    // happens once, here, before anything depends on it.
    check(cudaMalloc(&base_, (size_t) bytes), "cudaMalloc");
    if (poison_) {
        try {
            const int threads = 256;
            const uint64_t n = bytes / sizeof(float);
            const uint64_t blocks = (n + threads - 1) / threads;
            // gridDim.x is 32-bit, so a large region needs a loop.  12 GB of floats is 3e9 elements = 1.2e7
            // blocks, which fits, but the loop keeps it correct for any size rather than for today's sizes.
            const uint64_t max_blocks = 0x7FFFFFFFull;
            for (uint64_t b = 0; b < blocks; b += max_blocks) {
                const uint64_t chunk = (blocks - b < max_blocks) ? (blocks - b) : max_blocks;
                poison_kernel<<<(unsigned) chunk, threads>>>((float*) base_ + b * threads, n - b * threads);
                check(cudaGetLastError(), "poison_kernel");
            }
            check(cudaDeviceSynchronize(), "poison sync");
        } catch (...) {
            (void) cudaDeviceSynchronize();
            cudaFree(base_);
            base_ = nullptr;
            throw;
        }
    }
}

DeviceArena::~DeviceArena() {
    if (!base_) return;
    const OnDevice on(ordinal_);
    cudaFree(base_);          // best effort: a destructor must not throw
}

void* DeviceArena::alloc(uint64_t bytes, uint64_t align) {
    if (bytes == 0) return nullptr;
    if (align == 0 || (align & (align - 1)) != 0) {
        throw CudaError("DeviceArena::alloc alignment must be a power of two", -1);
    }
    const bool align_overflow = used_ > std::numeric_limits<uint64_t>::max() - (align - 1);
    const uint64_t start = align_overflow ? 0 : (used_ + align - 1) & ~(align - 1);
    if (align_overflow || start > capacity_ || bytes > capacity_ - start) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "DeviceArena out of memory: asked for %llu B at offset %llu (align %llu) in a %llu B "
                      "region - the memory plan did not close",
                      (unsigned long long) bytes, (unsigned long long) (align_overflow ? used_ : start),
                      (unsigned long long) align, (unsigned long long) capacity_);
        throw CudaError(msg, -1);
    }
    used_ = start + bytes;
    return (char*) base_ + start;
}

}  // namespace xolotl::core
