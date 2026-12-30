// src/kernels/cuda/lora.cu - a LoRA adapter beside a dense product (lora.hpp).
#include "xolotl/kernels/lora.hpp"
#include "xolotl/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace xolotl::kernels {
namespace {
constexpr int kTile = 4;      // rows a block: they share the reads of A and B
constexpr int kPart = 1024;   // outputs a block of a short window: one block for them all would keep one corner of the card busy
constexpr int kShort = 16;
__device__ __forceinline__ float bf(uint16_t v) { return __uint_as_float((unsigned) v << 16); }

template <int R, int N>
__global__ void __launch_bounds__(256) lora_add_kernel(float* __restrict__ y, const float* __restrict__ x, int rows, int groups, int n_in, int n_out,
                                                       const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, const float* __restrict__ gain, int parts) {
    __shared__ float red[8][N * R];
    __shared__ float c[N * R];
    pdl_wait();
    const float s = *gain;
    if (s == 0.0f) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int part = blockIdx.x % parts, rest = blockIdx.x / parts;   // each part forms A x for itself
    const int g = rest % groups, t0 = rest / groups * N, nt = min(N, rows - t0);
    const int o0 = parts > 1 ? part * kPart : 0, o1 = parts > 1 ? min(n_out, o0 + kPart) : n_out;
    const auto row = [&](int t) { return (size_t) (t0 + t) * groups + g; };
    float acc[N * R] = {};
    for (int h = tid; h < n_in; h += 256) {
        float v[N];
#pragma unroll
        for (int t = 0; t < N; ++t) v[t] = t < nt ? x[row(t) * n_in + h] : 0.0f;
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const float w = bf(a[(size_t) h * R + j]);
#pragma unroll
            for (int t = 0; t < N; ++t) acc[t * R + j] = fmaf(w, v[t], acc[t * R + j]);
        }
    }
#pragma unroll
    for (int j = 0; j < N * R; ++j) {
        float q = acc[j];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
        if (lane == 0) red[warp][j] = q;
    }
    __syncthreads();
    if (tid < N * R) {
        float q = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) q += red[w][tid];
        c[tid] = q * s;
    }
    __syncthreads();
    const uint16_t* bg = b + (size_t) g * n_out * R;
    for (int h = o0 + tid; h < o1; h += 256) {
        float d[N] = {};
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const float w = bf(bg[(size_t) h * R + j]);
#pragma unroll
            for (int t = 0; t < N; ++t) d[t] = fmaf(w, c[t * R + j], d[t]);
        }
#pragma unroll
        for (int t = 0; t < N; ++t)
            if (t < nt) y[row(t) * n_out + h] += d[t];
    }
}

template <int R>
void launch(float* y, const float* x, int rows, int groups, int n_in, int n_out, const Lora& l, cudaStream_t st) {
    const int parts = rows <= kShort ? (n_out + kPart - 1) / kPart : 1;
    if (rows == 1) launch_pdl(lora_add_kernel<R, 1>, dim3((unsigned) (groups * parts)), dim3(256), 0, st, y, x, rows, groups, n_in, n_out, l.a, l.b, l.gain, parts);
    else launch_pdl(lora_add_kernel<R, kTile>, dim3((unsigned) ((rows + kTile - 1) / kTile * groups * parts)), dim3(256), 0, st, y, x, rows, groups, n_in, n_out, l.a, l.b, l.gain, parts);
}
}  // namespace

void lora_add(float* y, const float* x, int rows, int groups, int n_in, int n_out, const Lora& l, void* stream) {
    if (!l || rows <= 0) return;
    const cudaStream_t st = (cudaStream_t) stream;
    if (l.rank == 8) launch<8>(y, x, rows, groups, n_in, n_out, l, st);
    else if (l.rank == 16) launch<16>(y, x, rows, groups, n_in, n_out, l, st);
    else if (l.rank == 32) launch<32>(y, x, rows, groups, n_in, n_out, l, st);
    else throw std::invalid_argument("lora_add: rank");
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("lora_add: ") + cudaGetErrorString(e));
}

}  // namespace xolotl::kernels
