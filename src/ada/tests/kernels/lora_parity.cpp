// tests/kernels/lora_parity.cpp - lora_add against a double-precision host loop: every rank, one row and many, block-diagonal products, and that
// what is not addressed stays as it was. `--bench`: microseconds of a layer's eight products for 1, 4 and 1024 rows.
#include "xolotl/kernels/lora.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace xolotl::kernels;

namespace {
template <typename T>
T* on_card(const std::vector<T>& v) {
    void* p = nullptr;
    if (cudaMalloc(&p, v.size() * sizeof(T)) != cudaSuccess || cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) std::exit(2);
    return (T*) p;
}
uint16_t bf(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return (uint16_t) (b >> 16);
}
float val(uint16_t h) {
    const uint32_t b = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

bool check(int rows, int groups, int n_in, int n_out, int rank, float gain) {
    std::mt19937 rng((unsigned) (rows * 31 + groups * 7 + n_in + n_out + rank));
    std::normal_distribution<float> d;
    constexpr size_t guard = 64;
    std::vector<float> x((size_t) rows * groups * n_in), y((size_t) rows * groups * n_out + guard);
    std::vector<uint16_t> a((size_t) n_in * rank), b((size_t) groups * n_out * rank);
    for (float& v : x) v = d(rng);
    for (float& v : y) v = d(rng);
    for (uint16_t& v : a) v = bf(d(rng) * 0.02f);
    for (uint16_t& v : b) v = bf(d(rng) * 0.02f);
    float *dx = on_card(x), *dy = on_card(y), *dg = on_card(std::vector<float>{gain});
    uint16_t *da = on_card(a), *db = on_card(b);
    lora_add(dy, dx, rows, groups, n_in, n_out, Lora{da, db, rank, dg}, nullptr);
    std::vector<float> got(y.size());
    cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost);
    double worst = 0;
    bool same = true;
    std::vector<double> u((size_t) rank);
    for (int t = 0; t < rows; ++t)
        for (int g = 0; g < groups; ++g) {
            const float* xr = x.data() + ((size_t) t * groups + g) * n_in;
            std::fill(u.begin(), u.end(), 0.0);
            for (int h = 0; h < n_in; ++h)
                for (int j = 0; j < rank; ++j) u[(size_t) j] += (double) val(a[(size_t) h * rank + j]) * xr[h];
            for (int o = 0; o < n_out; ++o) {
                const size_t at = ((size_t) t * groups + g) * n_out + o;
                double w = 0;
                for (int j = 0; j < rank; ++j) w += (double) val(b[((size_t) g * n_out + o) * rank + j]) * u[(size_t) j];
                worst = std::max(worst, std::fabs(got[at] - (y[at] + gain * w)));
                if (gain == 0.0f) same = same && got[at] == y[at];
            }
        }
    for (size_t i = y.size() - guard; i < y.size(); ++i) same = same && got[i] == y[i];
    for (void* p : {(void*) dx, (void*) dy, (void*) dg, (void*) da, (void*) db}) cudaFree(p);
    const bool ok = worst < 2e-5 && same && cudaGetLastError() == cudaSuccess;
    std::printf("%s rows %d groups %d %d -> %d rank %d gain %g: worst %.2e\n", ok ? "ok  " : "FAIL", rows, groups, n_in, n_out, rank, gain, worst);
    return ok;
}

void bench() {
    const int dims[8][3] = {{5120, 1280, 1}, {1280, 32768, 1}, {5120, 512, 1}, {4096, 1024, 8}, {8192, 5120, 1}, {5120, 2304, 1}, {5120, 2304, 1}, {2304, 5120, 1}};
    float *x = on_card(std::vector<float>((size_t) 1024 * 32768, 1.0f)), *y = on_card(std::vector<float>((size_t) 1024 * 32768, 0.0f)), *g = on_card(std::vector<float>{0.001f});
    std::vector<Lora> l;
    for (const auto& k : dims) l.push_back({on_card(std::vector<uint16_t>((size_t) k[0] * 16, bf(0.01f))), on_card(std::vector<uint16_t>((size_t) k[1] * k[2] * 16, bf(0.01f))), 16, g});
    for (const int rows : {1, 4, 6, 1024}) {
        const int n = rows == 1024 ? 20 : 300;
        for (int pass = 0; pass < 2; ++pass) {
            cudaDeviceSynchronize();
            const auto t = std::chrono::steady_clock::now();
            for (int i = 0; i < n; ++i)
                for (int s = 0; s < 8; ++s) lora_add(y, x, rows, dims[s][2], dims[s][0], dims[s][1], l[(size_t) s], nullptr);
            cudaDeviceSynchronize();
            if (pass) std::printf("%d rows: %.1f us a layer\n", rows, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / n);
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return 77;
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) return bench(), 0;
    bool ok = true;
    for (const int rank : {8, 16, 32})
        for (const int rows : {1, 2, 4, 7}) ok = check(rows, 1, 1280, 2304, rank, 0.5f) && ok;
    ok = check(1, 8, 4096, 1024, 16, 2.0f) && ok;
    ok = check(5, 8, 4096, 1024, 16, 2.0f) && ok;
    ok = check(3, 1, 1280, 32768, 16, 2.0f) && ok;
    ok = check(66, 1, 5120, 512, 16, 1.0f) && ok;
    ok = check(16, 1, 1280, 2304, 16, 1.0f) && ok;   // the last window cut into parts, and the first that is not
    ok = check(17, 1, 1280, 2304, 16, 1.0f) && ok;
    ok = check(5, 1, 300, 700, 8, 1.0f) && ok;
    ok = check(5, 8, 512, 512, 16, 0.0f) && ok;
    Lora none;
    lora_add(nullptr, nullptr, 4, 1, 8, 8, none, nullptr);   // no adapter: nothing runs
    return ok ? 0 : 1;
}
