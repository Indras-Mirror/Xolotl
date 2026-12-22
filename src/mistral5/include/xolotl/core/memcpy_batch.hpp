// include/xolotl/core/memcpy_batch.hpp - a list of copies queued on a stream with one runtime call.
//
// Header-only, so the model libraries and the test programs that do not link `core` use it too.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <vector>

namespace xolotl::core {

/// Queues dsts[i] <- srcs[i], lens[i] bytes each, on `stream` as one batched copy. A call for each copy costs the host
/// about as long as the link takes to move a layer's worth of them, which leaves the launches of the kernels behind it
/// waiting; one call for the list does not. The sources are a card's memory or page-locked host memory, the destinations a
/// card's memory or page-locked host memory (a copy out of a card on that card's own stream included). Returns false,
/// with nothing queued, when the runtime has no batched copy or refuses this one: the caller copies one by one.
inline bool memcpy_batch_async([[maybe_unused]] const std::vector<void*>& dsts, [[maybe_unused]] const std::vector<const void*>& srcs,
                               [[maybe_unused]] const std::vector<size_t>& lens, [[maybe_unused]] cudaStream_t stream) {
#if CUDART_VERSION >= 13000
    if (dsts.empty()) return true;
    cudaMemcpyAttributes attrs{};
    attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t attrs_from = 0;
    if (cudaMemcpyBatchAsync(dsts.data(), srcs.data(), lens.data(), dsts.size(), &attrs, &attrs_from, 1, stream) == cudaSuccess)
        return true;
    (void) cudaGetLastError();
#endif
    return false;
}

/// Check the actual peer-to-main transfer before trusting the driver's peer access report.
/// Some links accept the copy but return zeros. Check both the batch and its single-copy fallback.
inline bool peer_copy_verified(int peer, cudaStream_t stream) {
    int main = 0;
    if (cudaGetDevice(&main) != cudaSuccess || cudaSetDevice(peer) != cudaSuccess) return false;
    constexpr size_t bytes = 4096;
    void *src = nullptr, *dst = nullptr;
    bool ok = cudaMalloc(&src, bytes) == cudaSuccess && cudaMemset(src, 0xa5, bytes) == cudaSuccess &&
              cudaStreamSynchronize(nullptr) == cudaSuccess;
    ok = cudaSetDevice(main) == cudaSuccess && ok && cudaMalloc(&dst, bytes) == cudaSuccess;
    unsigned char data[bytes]{};
    const auto check = [&](bool batch) {
        if (cudaMemsetAsync(dst, 0, bytes, stream) != cudaSuccess) return false;
        if (batch) {
            if (!memcpy_batch_async({dst}, {src}, {bytes}, stream)) return false;
        } else if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            return false;
        }
        if (cudaMemcpyAsync(data, dst, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) return false;
        for (unsigned char b : data)
            if (b != 0xa5) return false;
        return true;
    };
    ok = ok && check(false) && check(true);
    if (dst) cudaFree(dst);
    if (src && cudaSetDevice(peer) == cudaSuccess) cudaFree(src);
    if (cudaSetDevice(main) != cudaSuccess) ok = false;
    if (!ok) (void) cudaGetLastError();
    return ok;
}

}  // namespace xolotl::core
