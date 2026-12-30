// src/kernels/cuda/ablation.cu - the ablation of a write into the residual stream (ablation.hpp).
#include "xolotl/kernels/ablation.hpp"
#include "xolotl/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace xolotl::kernels {

namespace {
constexpr int kAblK = 8;
__device__ __forceinline__ float abl_load(const float* p) { return *p; }
__device__ __forceinline__ float abl_load(const uint16_t* p) { return __uint_as_float((unsigned) *p << 16); }
__device__ __forceinline__ void abl_store(float* p, float v) { *p = v; }
__device__ __forceinline__ void abl_store(uint16_t* p, float v) {   // to the nearest BF16, ties to even
    const unsigned b = __float_as_uint(v);
    *p = (uint16_t) ((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}

template <typename E>
__global__ void __launch_bounds__(256) abl_project_kernel(E* __restrict__ u, const float* __restrict__ u2, int rows, int n,
                                                          const float* __restrict__ q, int k, float s) {
    __shared__ float red[8][kAblK];
    __shared__ float c[kAblK];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    pdl_wait();
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        E* y = u + (size_t) r * n;
        const float* y2 = u2 ? u2 + (size_t) r * n : nullptr;
        float acc[kAblK] = {};
        for (int h = tid; h < n; h += 256) {
            const float v = y2 ? abl_load(y + h) + y2[h] : abl_load(y + h);
#pragma unroll
            for (int j = 0; j < kAblK; ++j)
                if (j < k) acc[j] = fmaf(q[(size_t) h * k + j], v, acc[j]);
        }
#pragma unroll
        for (int j = 0; j < kAblK; ++j) {
            float a = acc[j];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) red[warp][j] = a;
        }
        __syncthreads();
        if (tid < kAblK) {
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) a += red[w][tid];
            c[tid] = a * s;
        }
        __syncthreads();
        for (int h = tid; h < n; h += 256) {
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < kAblK; ++j)
                if (j < k) d = fmaf(q[(size_t) h * k + j], c[j], d);
            abl_store(y + h, abl_load(y + h) - d);
        }
        __syncthreads();
    }
}

// block = row: the write is what x gained over `before`; both take the projected row
__global__ void __launch_bounds__(256) abl_write_kernel(uint16_t* __restrict__ x, uint16_t* __restrict__ before, int rows, int n,
                                                        const float* __restrict__ q, int k, float s) {
    __shared__ float red[8][kAblK];
    __shared__ float c[kAblK];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    pdl_wait();
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        uint16_t* y = x + (size_t) r * n;
        uint16_t* y0 = before + (size_t) r * n;
        if (k == 0) {
            for (int h = tid; h < n; h += 256) y0[h] = y[h];
            continue;
        }
        float acc[kAblK] = {};
        for (int h = tid; h < n; h += 256) {
            const float v = abl_load(y + h) - abl_load(y0 + h);
#pragma unroll
            for (int j = 0; j < kAblK; ++j)
                if (j < k) acc[j] = fmaf(q[(size_t) h * k + j], v, acc[j]);
        }
#pragma unroll
        for (int j = 0; j < kAblK; ++j) {
            float a = acc[j];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) red[warp][j] = a;
        }
        __syncthreads();
        if (tid < kAblK) {
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) a += red[w][tid];
            c[tid] = a * s;
        }
        __syncthreads();
        for (int h = tid; h < n; h += 256) {
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < kAblK; ++j)
                if (j < k) d = fmaf(q[(size_t) h * k + j], c[j], d);
            abl_store(y + h, abl_load(y + h) - d);
            y0[h] = y[h];
        }
        __syncthreads();
    }
}

__global__ void steer_add_kernel(float* __restrict__ u, long long total, int n, const float* __restrict__ v, const float* __restrict__ k) {
    pdl_wait();
    const float s = *k;
    if (s == 0.0f) return;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long) gridDim.x * blockDim.x) u[i] += s * v[i % n];
}

__global__ void steer_add_rows_kernel(float* __restrict__ u, long long total, int n, const float* __restrict__ v, const float* __restrict__ k) {
    pdl_wait();
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long) gridDim.x * blockDim.x)
        if (const float s = k[i / n]; s != 0.0f) u[i] += s * v[i % n];
}
}  // namespace

void steer_add(float* u, int rows, int n, const float* v, const float* k, void* stream) {
    if (rows <= 0 || !v || !k) return;
    const long long total = (long long) rows * n;
    launch_pdl(steer_add_kernel, dim3((unsigned) std::min<long long>((total + 255) / 256, 65535)), dim3(256), 0, (cudaStream_t) stream, u, total, n, v, k);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("steer_add: ") + cudaGetErrorString(e));
}

void steer_add_rows(float* u, int rows, int n, const float* v, const float* k, void* stream) {
    if (rows <= 0 || !v || !k) return;
    const long long total = (long long) rows * n;
    launch_pdl(steer_add_rows_kernel, dim3((unsigned) std::min<long long>((total + 255) / 256, 65535)), dim3(256), 0, (cudaStream_t) stream, u, total, n, v, k);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("steer_add_rows: ") + cudaGetErrorString(e));
}

void abl_project(float* u, const float* u2, int rows, int n, const float* q, int k, float s, void* stream) {
    if (rows <= 0 || k <= 0 || s == 0.0f || !q) return;
    launch_pdl(abl_project_kernel<float>, dim3((unsigned) std::min(rows, 65535)), dim3(256), 0, (cudaStream_t) stream, u, u2, rows, n, q,
                   std::min(k, kAblK), s);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("abl_project: ") + cudaGetErrorString(e));
}

void abl_project_bf16(uint16_t* u, int rows, int n, const float* q, int k, float s, void* stream) {
    if (rows <= 0 || k <= 0 || s == 0.0f || !q) return;
    launch_pdl(abl_project_kernel<uint16_t>, dim3((unsigned) std::min(rows, 65535)), dim3(256), 0, (cudaStream_t) stream, u, (const float*) nullptr, rows, n, q,
                   std::min(k, kAblK), s);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("abl_project_bf16: ") + cudaGetErrorString(e));
}

void abl_project_write(uint16_t* x, uint16_t* before, int rows, int n, const float* q, int k, float s, void* stream) {
    if (rows <= 0) return;
    if (s == 0.0f || !q) k = 0;
    launch_pdl(abl_write_kernel, dim3((unsigned) std::min(rows, 65535)), dim3(256), 0, (cudaStream_t) stream, x, before, rows, n, q,
               std::min(k, kAblK), s);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("abl_project_write: ") + cudaGetErrorString(e));
}

namespace {
struct Bank {
    std::vector<float> q;                      // every layer's Q, one after the other
    std::vector<Abl> layers;                   // q null here; its place is `at`
    std::vector<size_t> at;
    std::array<const float*, 64> on{};         // the values on each card
};
Bank& bank() {
    static Bank b;
    return b;
}
int card() {
    int d = 0;
    return cudaGetDevice(&d) == cudaSuccess && d >= 0 && d < (int) bank().on.size() ? d : 0;
}
}  // namespace

bool abl_bank_set(const AblFile& file, std::string& err) {
    Bank& b = bank();
    if (!b.layers.empty()) {
        err = "an ablation is loaded already";
        return false;
    }
    for (const AblFile::Layer& l : file.layers) {
        const bool live = l.k > 0 && (l.s0 != 0.0f || l.s1 != 0.0f);
        b.at.push_back(b.q.size());
        b.layers.push_back(live ? Abl{nullptr, l.k, l.s0, l.s1} : Abl{});
        if (live) b.q.insert(b.q.end(), l.q.begin(), l.q.end());
    }
    return abl_bank_here(err);
}

bool abl_bank_here(std::string& err) {
    Bank& b = bank();
    const float*& here = b.on[(size_t) card()];
    if (b.q.empty() || here != nullptr) return true;
    void* p = nullptr;
    if (cudaMalloc(&p, b.q.size() * sizeof(float)) != cudaSuccess || cudaMemcpy(p, b.q.data(), b.q.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        if (p != nullptr) cudaFree(p);
        err = "out of device memory for the ablation";
        return false;
    }
    here = (const float*) p;
    return true;
}

bool abl_bank_covers(int64_t layer) {
    const Bank& b = bank();
    return layer >= 0 && layer < (int64_t) b.layers.size() && b.layers[(size_t) layer].k > 0;
}

Abl abl_bank(int64_t layer) {
    if (!abl_bank_covers(layer)) return {};
    const Bank& b = bank();
    Abl a = b.layers[(size_t) layer];
    const float* const here = b.on[(size_t) card()];
    if (here == nullptr) throw std::runtime_error("the ablation is not on this card (abl_bank_here)");
    a.q = here + b.at[(size_t) layer];
    return a;
}

}  // namespace xolotl::kernels
