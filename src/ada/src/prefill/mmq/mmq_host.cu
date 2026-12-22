// The host side of the MMQ kernels: error reporting, the properties of each device and the cache of scratch buffers
// that the stream-k fixup of a launch takes from, and the explicit load of a kernel.
#include "mmq_common.cuh"
#include "xolotl/core/device.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/prefill/moe_mmq.hpp"

#include <cuda.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>
#include "xolotl/log.hpp"

[[noreturn]] void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    xolotl::log::error("xolotl", "mmq: %s: %s\n  in %s at %s:%d", msg, stmt, func, file, line);
    std::abort();
}

int ggml_cuda_get_device() {
    int id = 0;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

void ggml_cuda_func_load(const void * symbol) {
    using Load = CUresult (CUDAAPI *)(CUfunction);
    static const Load load = [] {
        void * p = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuFuncLoad", &p, 12040, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            (void) cudaGetLastError();
            p = nullptr;
        }
        return (Load) p;
    }();
    cudaFunction_t f = nullptr;
    CUDA_CHECK(cudaGetFuncBySymbol(&f, symbol));
    if (load == nullptr || load((CUfunction) f) != CUDA_SUCCESS)
        GGML_ABORT("cannot load a kernel (cuFuncLoad)");
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = [] {
        ggml_cuda_device_info in = {};
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess) n = 0;
        n = n > GGML_CUDA_MAX_DEVICES ? GGML_CUDA_MAX_DEVICES : n;
        in.device_count = n;
        for (int id = 0; id < n; ++id) {
            // cudaDeviceGetAttribute is ABI-stable across runtime versions, a cudaDeviceProp is not.
            auto attr = [id](cudaDeviceAttr a) {
                int v = 0;
                CUDA_CHECK(cudaDeviceGetAttribute(&v, a, id));
                return v;
            };
            auto & d = in.devices[id];
            d.smpbo = (size_t) attr(cudaDevAttrMaxSharedMemoryPerBlockOptin);
            d.nsm = xolotl::core::plan_sms(id);   // the stream-k split: the planning card's, so a stage computes its bits
            d.warp_size = attr(cudaDevAttrWarpSize);
        }
        return in;
    }();
    return info;
}

namespace {
// Buffers are kept and reused: MMQ asks for the same few sizes every launch (its stream-k fixup tiles).
struct CachingPool : ggml_cuda_pool {
    int device;
    explicit CachingPool(int dev) : device(dev) {}
    struct Buf { void * p; size_t size; bool used; };
    std::vector<Buf> bufs;
    std::mutex mu;
    cudaError_t acquire(size_t size, size_t * actual_size, void ** out) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto & b : bufs)
            if (!b.used && b.size >= size) {
                b.used = true;
                *actual_size = b.size;
                *out = b.p;
                return cudaSuccess;
            }
        const xolotl::core::OnDevice od(device);
        const cudaError_t status = cudaMalloc(out, size);
        if (status != cudaSuccess) return status;
        bufs.push_back({*out, size, true});
        *actual_size = size;
        return cudaSuccess;
    }
    bool reserve(size_t size) override {
        void * p = nullptr;
        size_t actual = 0;
        if (acquire(size, &actual, &p) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        free(p, actual);
        return true;
    }
    void * alloc(size_t size, size_t * actual_size) override {
        void * p = nullptr;
        CUDA_CHECK(acquire(size, actual_size, &p));
        return p;
    }
    void free(void * ptr, size_t) override {
        std::lock_guard<std::mutex> lk(mu);
        for (auto & b : bufs)
            if (b.p == ptr) { b.used = false; return; }
    }
    ~CachingPool() override {
        const xolotl::core::OnDevice od(device);
        for (auto & b : bufs) cudaFree(b.p);
    }
};
}  // namespace

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(int device) {
    return std::unique_ptr<ggml_cuda_pool>(new CachingPool(device));
}

ggml_backend_cuda_context::~ggml_backend_cuda_context() {}

namespace xolotl::prefill::mmq {

size_t Context::fixup_bytes(int device) {
    const auto& info = ggml_cuda_info();
    if (device < 0 || device >= info.device_count) return 0;
    return (size_t) info.devices[device].nsm * kMaxFixupElements * sizeof(float);
}

bool Context::reserve_fixup() {
    auto& ctx = *static_cast<ggml_backend_cuda_context*>(ctx_);
    const size_t bytes = fixup_bytes(ctx.device);
    return bytes != 0 && ctx.pool().reserve(bytes);
}

}  // namespace xolotl::prefill::mmq
