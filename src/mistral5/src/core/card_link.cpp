// src/core/card_link.cpp - see include/basalt/core/card_link.hpp.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/card_link.hpp"

#include "basalt/core/on_device.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>

namespace basalt::core {

int enable_peer_access(int n, int& tried) {
    int pairs = 0, prev = 0;
    tried = 0;
    cudaGetDevice(&prev);
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b) {
            int can = 0;
            if (a == b || cudaDeviceCanAccessPeer(&can, a, b) != cudaSuccess || !can) {
                (void) cudaGetLastError();
                continue;
            }
            ++tried;
            if (cudaSetDevice(a) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            const cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
            if (e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled) ++pairs;
            (void) cudaGetLastError();
        }
    (void) cudaSetDevice(prev);
    return pairs;
}

// A single timed burst can read a link that is still in a low-power state, or sharing DMA, far too low.  Such a disturbance
// only ever slows a copy: nothing makes a correctly timed copy faster than the link carries.  So 1 GiB is copied as four
// bursts of 256 MiB, timed one by one, and the fastest is the link's figure.  One round is not enough on a link that is
// still stepping up from a low-power state: at the low speed a whole round is over before the link reaches its top speed,
// and the low figure then sizes the whole session.  Rounds repeat while a round's
// best moves by more than a tenth either way (rising: still stepping up; falling: a disturbed copy). A plateau counts
// only after a second of rounds: a link resting at its low speed looks flat for the first rounds, and 16 rounds cap the cost.
double probe_h2d_gbps(std::string* samples) {
    constexpr size_t kBytes = 256ull << 20;
    constexpr int kBursts = 4;
    constexpr int kMaxRounds = 16;
    void* h = nullptr;
    void* d = nullptr;
    if (cudaMallocHost(&h, kBytes) != cudaSuccess) return -1.0;
    if (cudaMalloc(&d, kBytes) != cudaSuccess) {
        cudaFreeHost(h);
        return -1.0;
    }
    std::memset(h, 0, kBytes);   // fault the pages in before timing
    float ms[kBursts] = {};
    // the bursts run back to back on the stream, an event between each two
    cudaEvent_t ev[kBursts + 1];
    int n_ev = 0;
    while (n_ev <= kBursts && cudaEventCreate(&ev[n_ev]) == cudaSuccess) ++n_ev;
    bool ok = n_ev == kBursts + 1;
    bool queued = false;
    double bw = -1.0;
    if (samples != nullptr) samples->clear();
    const auto probe_t0 = std::chrono::steady_clock::now();
    for (int round = 0; round < kMaxRounds && ok; ++round) {
        if (round == 0) {
            // warmup: context up, copy engine primed
            if (cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice) == cudaSuccess) {
                queued = true;
            } else {
                ok = false;
            }
        }
        if (ok) ok = cudaEventRecord(ev[0]) == cudaSuccess;
        for (int b = 0; b < kBursts && ok; ++b) {
            ok = cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaEventRecord(ev[b + 1]) == cudaSuccess;
        }
        if (ok) ok = cudaEventSynchronize(ev[kBursts]) == cudaSuccess;
        double round_best = -1.0;
        std::string round_samples;
        for (int b = 0; b < kBursts && ok; ++b) {
            ok = cudaEventElapsedTime(&ms[b], ev[b], ev[b + 1]) == cudaSuccess;
            if (!ok) break;
            const double s = ms[b] > 0.01f ? (double) kBytes / (ms[b] * 1e-3) / 1e9 : -1.0;
            if (s < 0.0) continue;
            round_best = std::max(round_best, s);
            char buf[32];
            std::snprintf(buf, sizeof(buf), " %.1f", s);
            round_samples += buf;
        }
        if (!ok || round_best < 0.0) { ok = false; break; }   // a failed or unread round fails the probe
        if (samples != nullptr) {
            if (samples->empty()) *samples += round_samples.substr(1);
            else { *samples += " |"; *samples += round_samples; }
        }
        const double before = bw;
        bw = std::max(bw, round_best);
        const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - probe_t0).count();
        if (before > 0.0 && round_best >= before * 0.90 && round_best <= before * 1.10 && elapsed_s >= 1.0) break;   // stable for a second of rounds: the link has stopped moving
    }
    if (queued && !ok) (void) cudaStreamSynchronize(nullptr);
    for (int i = 0; i < n_ev; ++i) cudaEventDestroy(ev[i]);
    if (!ok) (void) cudaGetLastError();
    cudaFree(d);
    cudaFreeHost(h);
    return ok ? bw : -1.0;
}

uint64_t card_free_bytes(int device) {
    const OnDevice on(device);
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return free_b;
}

}  // namespace basalt::core
