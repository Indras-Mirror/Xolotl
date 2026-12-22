// xolotl-card-selftest [stage 1..4] [MiB] - card to card, one step at a time: 1 map + register only, 2 the small card writes 4 KiB and the
// big card checks it, 3 + the small card reads, 4 + all bytes both ways and speed against the driver's own copy.
#include "xolp2p.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define CK(x) do { CUresult e_ = (x); if (e_) { const char* n_ = "?"; cuGetErrorName(e_, &n_); printf("FAIL %s: %s\n", #x, n_); return 2; } } while (0)
using Clock = std::chrono::steady_clock;
int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int stage = argc > 1 ? atoi(argv[1]) : 1;
    const size_t want = (size_t) (argc > 2 ? atoi(argv[2]) : 32) << 20;
    CK(cuInit(0));
    int n = 0; CK(cuDeviceGetCount(&n));
    if (n < 2) { printf("needs two cards\n"); return 1; }
    CUdevice d[2]; size_t mem[2];
    for (int i = 0; i < 2; ++i) { CK(cuDeviceGet(&d[i], i)); CK(cuDeviceTotalMem(&mem[i], d[i])); }
    if (mem[1] > mem[0]) std::swap(d[0], d[1]);
    CUcontext big, small; CUctxCreateParams cp = {};
    CK(cuCtxCreate(&big, &cp, 0, d[0])); CK(cuCtxCreate(&small, &cp, 0, d[1]));
    std::string why;
    auto l = xolp2p::CardLink::open(want, big, small, &why);
    if (!l) { printf("UNAVAILABLE: %s\n", why.c_str()); return 2; }
    const size_t N = l->size();
    printf("stage 1 ok: %zu MiB at 0x%llx, the second card sees it at 0x%llx\n", N >> 20, l->dev(), l->peer());
    if (stage < 2) return 0;
    std::vector<uint32_t> a(N / 4), b(N / 4);
    for (size_t i = 0; i < a.size(); ++i) a[i] = (uint32_t) (i * 2654435761u) ^ 0x5a5a1234u;
    CUdeviceptr sm, bg; CUstream ss;
    CK(cuCtxSetCurrent(big)); CK(cuMemsetD8(l->dev(), 0, N)); CK(cuMemAlloc(&bg, N)); CK(cuCtxSynchronize());
    CK(cuCtxSetCurrent(small)); CK(cuMemAlloc(&sm, N)); CK(cuMemcpyHtoD(sm, a.data(), N)); CK(cuStreamCreate(&ss, 0));
    const auto check = [&](size_t bytes, const char* what) { size_t bad = 0; for (size_t i = 0; i < bytes / 4; ++i) bad += a[i] != b[i]; printf("%s: %zu bytes, %zu words differ\n", what, bytes, bad); return bad == 0; };
    const auto write = [&](size_t bytes) { CUresult e = cuMemcpyAsync(l->peer(), sm, bytes, ss); return e ? e : cuStreamSynchronize(ss); };
    const auto read = [&](size_t bytes) { CUresult e = cuMemcpyAsync(sm, l->peer(), bytes, ss); return e ? e : cuStreamSynchronize(ss); };
    CK(write(4096)); CK(cuCtxSetCurrent(big)); xolp2p::flush(); CK(cuMemcpyDtoH(b.data(), l->dev(), 4096));
    if (!check(4096, "stage 2, second card -> first")) return 2;
    if (stage < 3) return 0;
    CK(cuMemcpyHtoD(l->dev(), a.data(), 4096)); CK(cuCtxSynchronize());
    CK(cuCtxSetCurrent(small)); CK(cuMemsetD8(sm, 0, 4096)); CK(read(4096)); CK(cuMemcpyDtoH(b.data(), sm, 4096));
    if (!check(4096, "stage 3, first -> second card")) return 2;
    if (stage < 4) return 0;
    CK(cuMemcpyHtoD(sm, a.data(), N)); CK(write(N)); CK(cuCtxSetCurrent(big)); xolp2p::flush(); std::fill(b.begin(), b.end(), 0); CK(cuMemcpyDtoH(b.data(), l->dev(), N));
    if (!check(N, "stage 4, second card -> first")) return 2;
    CK(cuCtxSetCurrent(small)); CK(cuMemsetD8(sm, 0, N)); CK(read(N)); std::fill(b.begin(), b.end(), 0); CK(cuMemcpyDtoH(b.data(), sm, N));
    if (!check(N, "stage 4, first -> second card")) return 2;
    printf("%9s | first -> second: direct, driver | second -> first: direct, driver   (median ms, GB/s)\n", "KiB");
    for (size_t s : {4096ul, 65536ul, 1048576ul, 5242880ul, 33554432ul}) {
        if (s > N) break;
        double r[4];
        for (int k = 0; k < 4; ++k) {
            std::vector<double> t;
            for (int i = 0; i < 31; ++i) {
                const auto t0 = Clock::now();
                if (k == 0) CK(read(s)); else if (k == 2) CK(write(s));
                else { CK(k == 1 ? cuMemcpyPeerAsync(sm, small, bg, big, s, ss) : cuMemcpyPeerAsync(bg, big, sm, small, s, ss)); CK(cuStreamSynchronize(ss)); }
                t.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
            std::sort(t.begin(), t.end()); r[k] = t[15];
        }
        printf("%9zu |", s >> 10); for (int k = 0; k < 4; ++k) printf(" %8.3f %5.2f%s", r[k], s / r[k] / 1e6, k == 1 ? " |" : ""); printf("\n");
    }
    printf("ALL PASS\n");
}
