// src/models/mistral5/kernels/peer.cu - the exchange between the main card and a second card (kernels.hpp, PeerLink and
// PeerChain). The second card runs these too, so the file is compiled for the older architectures a peer build covers.
#include "xolotl/models/mistral5/kernels.hpp"

#include "peer_flags.cuh"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace xolotl::models::mistral5 {
namespace {

constexpr int kRingThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

// The main card's send of a layer to the peer: ids and rows into its memory, then (the last block) the count and the flag.
__global__ void __launch_bounds__(kRingThreads) peer_send_kernel(PeerLink l, const int32_t* __restrict__ ids,
                                                                 const float4* __restrict__ x, int pairs, int n4) {
    const int stride = gridDim.x * kRingThreads, first = blockIdx.x * kRingThreads + threadIdx.x;
    for (int i = first; i < pairs; i += stride) l.ids[i] = ids[i];
    float4* to = reinterpret_cast<float4*>(l.lat);
    for (int i = first; i < n4; i += stride) to[i] = x[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(l.arrive, 1u) == gridDim.x - 1) {
        atomicExch(l.arrive, 0u);
        const unsigned long long v = load_flag(l.sent) + 1;
        store_flag(l.sent, v);
        __threadfence_system();
        store_flag(l.go, v);
    }
}

constexpr int kWarmBlocks = 64;   // the blocks that pull the next weights into L2 while block 0 waits

__global__ void __launch_bounds__(kRingThreads) peer_wait_kernel(PeerLink l, const char* warm, size_t warm_bytes) {
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0 && !*l.lost) wait_flag(l.done, load_flag(l.sent), l.lost, 3);
        return;
    }
    const size_t lines = warm_bytes / 128, per = (lines + gridDim.x - 2) / (gridDim.x - 1);
    const size_t l0 = (size_t) (blockIdx.x - 1) * per, l1 = l0 + per < lines ? l0 + per : lines;
    for (size_t i = l0 + threadIdx.x; i < l1; i += kRingThreads) asm volatile("prefetch.global.L2 [%0];" ::"l"(warm + i * 128));
}

__global__ void peer_take_kernel(PeerChain c) {
    if (!c.live) return;
    unsigned long long v = 0;
    if (!wait_flag(c.go, load_flag(c.last) + 1, c.lost, 1, &v, c.layer)) return;
    store_flag(c.last, v);
}

// The main card's flag, once the rows are in (the copy before it on the stream has completed).
__global__ void peer_done_kernel(PeerChain c) {
    if (!c.live || *c.lost) return;
    if (c.behind) {
        const unsigned v = *reinterpret_cast<const volatile unsigned*>(c.behind);
        asm volatile("" ::"r"(v));
        __threadfence_system();
    }
    store_flag(c.done, load_flag(c.last));
    __threadfence_system();
}

// Row dst[i] of `out` into the same row of `rows` for every entry i of the plan, a block of threads a piece of a row.
__global__ void __launch_bounds__(kRingThreads) peer_rows_kernel(const float4* __restrict__ out, const int32_t* __restrict__ start,
                                                                 const int32_t* __restrict__ n_groups, const int32_t* __restrict__ dst,
                                                                 float4* __restrict__ rows, int n4) {
    const int i = blockIdx.y, c = blockIdx.x * kRingThreads + threadIdx.x;
    if (c >= n4 || i >= start[n_groups[0]]) return;
    const size_t at = (size_t) dst[i] * n4 + c;
    rows[at] = out[at];
}

}  // namespace

void peer_rows(const PeerChain& c, const float* out, const int32_t* start, const int32_t* n_groups, const int32_t* dst, int pairs,
               float* rows, int width, void* stream) {
    if (!c.live) return;
    const int n4 = width / 4;
    peer_rows_kernel<<<dim3((n4 + kRingThreads - 1) / kRingThreads, pairs), kRingThreads, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(out), start, n_groups, dst, reinterpret_cast<float4*>(rows), n4);
    check("peer_rows");
}

void peer_done(const PeerChain& c, void* stream) {
    peer_done_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(c);
    check("peer_done");
}

void peer_send(const PeerLink& link, const int32_t* ids, const float* x, int rows, int k, int width, void* stream) {
    if (rows <= 0) return;
    if (rows > kPeerRows || rows * k > kPeerPairs || width % 4 != 0 || (uintptr_t) x % 16 != 0)
        throw std::runtime_error("mistral5 peer_send: rows, pairs or width");
    peer_send_kernel<<<rows > 8 ? 16 : 4, kRingThreads, 0, (cudaStream_t) stream>>>(link, ids, reinterpret_cast<const float4*>(x), rows * k,
                                                                    rows * width / 4);
    check("peer_send");
}

void peer_wait(const PeerLink& link, void* stream, const void* warm, size_t warm_bytes) {
    const bool warmers = warm != nullptr && warm_bytes >= 128;
    peer_wait_kernel<<<warmers ? 1 + kWarmBlocks : 1, warmers ? kRingThreads : 1, 0, (cudaStream_t) stream>>>(
        link, static_cast<const char*>(warm), warmers ? warm_bytes : 0);
    check("peer_wait");
}

void peer_take(const PeerChain& c, void* stream) {
    peer_take_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(c);
    check("peer_take");
}

void peer_return(const PeerChain& c, const float* out, float* rows, size_t bytes, int to, int from, void* stream) {
    if (c.live) {
        (void) to, (void) from;   // unified addressing: the pointers say which cards
        if (const cudaError_t e = cudaMemcpyAsync(rows, out, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t) stream); e != cudaSuccess)
            throw std::runtime_error(std::string("mistral5 peer_return: ") + cudaGetErrorString(e));
    }
    peer_done_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(c);
    check("peer_done");
}

}  // namespace xolotl::models::mistral5
