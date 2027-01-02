// src/models/qwen4exp/kernels/l2_read.cu - ranges of weights into L2 ahead of the kernels that read them.
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include "xolotl/log.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace xolotl::kernels {
namespace {

constexpr int kBlocks = 64, kThreads = 256;   // one load a thread in flight: more slow the kernels beside it
constexpr uint64_t kSector = 32;
// asked for only so that blocks of other kernels start beside this one: with less they would wait until it ends
constexpr int kSharedBytes = 16384;

__device__ uint32_t g_l2_read_sink;

__device__ __forceinline__ void l2_read_stage(const L2Ranges& r, uint32_t* s_acc, int blocks, int bi, int ti) {
    const uint64_t first = ((uint64_t) bi * kThreads + ti) * kSector, step = (uint64_t) blocks * kThreads * kSector;
    uint32_t acc = 0;
    for (int i = 0; i < r.count; ++i)
        for (uint64_t o = first; o < r.n[i]; o += step) acc ^= __ldcg((const uint32_t*) ((const char*) r.p[i] + o));
    if (acc == 0x9e3779b9u) {   // keeps the reads and the shared memory (never in practice)
        s_acc[ti] = acc;
        g_l2_read_sink = s_acc[ti ^ 1];
    }
}

__global__ void __launch_bounds__(kThreads) l2_read_kernel(const __grid_constant__ L2Ranges r) {
    extern __shared__ uint32_t s_acc[];
    l2_read_stage(r, s_acc, (int) gridDim.x, (int) blockIdx.x, (int) threadIdx.x);
}

}  // namespace

void l2_read(const L2Ranges& r, void* stream) {
    if (r.count == 0) return;
    l2_read_kernel<<<kBlocks, kThreads, kSharedBytes, (cudaStream_t) stream>>>(r);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        xolotl::log::error("xolotl", "l2_read: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace xolotl::kernels
