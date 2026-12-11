// src/kernels/cuda/exl3_gemv.cu - EXL3 trellis decode + grouped small-batch linear (rows 1..8) for Xolotl.
//
// Format and arithmetic ported from exllamav3 (MIT, turboderp): codebook.cuh (3INST / MCG / mul1), exl3_dq.cuh
// (circular window), reconstruct.cu (in-tile tensor-core order), hadamard*.cuh (Sylvester 128).  Host oracle:
// src/core/exl3_ref.cpp (bit-exact vs exllamav3 on Ember-4 tensors).
//
// v1 (correctness first): three launches per grouped call -
//   pre : xr[r][k] = H128(x[r] * suh)                     fp32 scratch
//   main: z[r][n]  = sum_k xr[r][k] * W_hat[k][n]          one warp per 16-wide tile column per k-slice, fp32
//   post: y[r][n]  = H128(z[r]) * svh                      fp16
// Lane t of a warp decodes ring positions 8t..8t+7 of each tile, which land in tile columns t/4 and t/4 + 8 and
// tile rows 2(t%4) + {0,1,8,9} (reconstruct.cu:66-77), so a lane keeps 2 column sums per batch row and the 4
// lanes sharing columns reduce with two shuffles.
#include "strata/kernels/exl3.hpp"

#include <algorithm>

namespace strata::kernels::exl3 {
namespace {

constexpr int kWarpsMain = 4;   // k-slices per tile column (one warp each)

// codebook.cuh:69-103 - bit-exact: fp16 add / fma round once, as the host oracle does in double.
__device__ __forceinline__ float decode_code(uint32_t w, int cb) {
    if (cb == 2) {
        w *= 0x83DCD12Du;
        const uint32_t bsum = __dp4a(w, 0x01010101u, 0u);
        const __half h = __ushort_as_half((unsigned short) (0x6400u + bsum));
        const __half v = __hfma(h, __ushort_as_half((unsigned short) 0x1EEEu), __ushort_as_half((unsigned short) 0xC931u));
        return __half2float(v);
    }
    w = cb == 0 ? w * 89226354u + 64248484u : w * 0xCBAC1FEDu;
    w = (w & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const __half v = __hadd(__ushort_as_half((unsigned short) (w & 0xFFFFu)), __ushort_as_half((unsigned short) (w >> 16)));
    return __half2float(v);
}

// end bit (exclusive) of ring position i: K*(i+1) for integer K, KA*(i+1) + (i+1)/2 for the half rates
// (step_bits: KA + 1 on odd positions, exl3_dq.cuh:267-294)
__device__ __forceinline__ int ring_end(int i, int k2) { return (k2 >> 1) * (i + 1) + (k2 & 1) * ((i + 1) >> 1); }

__device__ __forceinline__ uint32_t tile_word(const uint16_t* t, int i) {
    return (uint32_t) __ldg(t + 2 * i) | ((uint32_t) __ldg(t + 2 * i + 1) << 16);
}

// 16-bit window ending at ring bit `end` (MSB first = earliest bit; ring bit 0 = MSB of word 0)
__device__ __forceinline__ uint32_t window(const uint16_t* t, int words, int end) {
    const int bits = words * 32;
    int b = end - 16;
    if (b < 0) b += bits;
    const int wi = b >> 5, o = b & 31;
    const uint64_t v = ((uint64_t) tile_word(t, wi) << 32) | tile_word(t, wi + 1 == words ? 0 : wi + 1);
    return (uint32_t) (v >> (48 - o)) & 0xFFFFu;
}

__device__ __forceinline__ int tile_u16(int k2) { return 8 * k2; }   // 16K u16 = 16*KA + 8 for the half rates too

// 128-point Sylvester Hadamard over 128 threads in shared memory, orthonormal (hadamard.cu:147)
__device__ __forceinline__ float hadamard128_block(float v, float* sm) {
    const int i = threadIdx.x;
    sm[i] = v;
    __syncthreads();
    for (int step = 1; step < 128; step <<= 1) {
        const float a = sm[i & ~step], b = sm[i | step];
        __syncthreads();
        sm[i] = (i & step) ? a - b : a + b;
        __syncthreads();
    }
    return sm[i] * 0.088388347648f;
}

// grid (max_k/128, n_jobs, rows), block 128
__global__ void pre_kernel(const Job* jobs, int rows, float* scratch) {
    __shared__ float sm[128];
    const Job j = jobs[blockIdx.y];
    const int kb = blockIdx.x * 128, r = blockIdx.z;
    if (kb >= j.k) return;
    const int i = kb + threadIdx.x;
    const float v = __half2float(j.x[(size_t) r * j.x_stride + i]) * __half2float(j.suh[i]);
    const float h = hadamard128_block(v, sm);
    scratch[j.scratch_off + (size_t) r * j.k + i] = h;
}

// grid (max_n/16, n_jobs), block 32 * kWarpsMain
template <int R>
__global__ void main_kernel(const Job* jobs, float* scratch) {
    __shared__ float red[kWarpsMain][R][16];
    const Job j = jobs[blockIdx.y];
    const int tn = blockIdx.x;
    if (tn * 16 >= j.n) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int tks = j.k >> 4, tns = j.n >> 4, tw = tile_u16(j.k2), words = tw >> 1;
    const float* xr = scratch + j.scratch_off;
    // this lane's 8 ring positions -> (row, col) inside the tile
    int ends[8], rr[8];
    bool hi_col[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int i = lane * 8 + q;
        ends[q] = ring_end(i, j.k2);
        rr[q] = 2 * (lane & 3) + (q & 1) + ((q & 2) ? 8 : 0);
        hi_col[q] = (q & 4) != 0;
    }
    float acc[R][2];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r][0] = acc[r][1] = 0.0f;
    for (int tk = warp; tk < tks; tk += kWarpsMain) {
        const uint16_t* t = j.trellis + ((size_t) tk * tns + tn) * tw;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float w = decode_code(window(t, words, ends[q]), j.cb);
            const int krow = tk * 16 + rr[q];
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r][hi_col[q] ? 1 : 0] += w * xr[(size_t) r * j.k + krow];
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float v = acc[r][c];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            if ((lane & 3) == 0) red[warp][r][(lane >> 2) + 8 * c] = v;
        }
    __syncthreads();
    if (threadIdx.x < 16 * R) {
        const int r = threadIdx.x >> 4, c = threadIdx.x & 15;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarpsMain; ++w) s += red[w][r][c];
        scratch[j.scratch_off + (size_t) R * j.k + (size_t) r * j.n + tn * 16 + c] = s;   // z follows xr (rows*k)
    }
}

// grid (max_n/128, n_jobs, rows), block 128
__global__ void post_kernel(const Job* jobs, int rows, const float* scratch) {
    __shared__ float sm[128];
    const Job j = jobs[blockIdx.y];
    const int nb = blockIdx.x * 128, r = blockIdx.z;
    if (nb >= j.n) return;
    const int i = nb + threadIdx.x;
    const float v = scratch[j.scratch_off + (size_t) rows * j.k + (size_t) r * j.n + i];
    const float h = hadamard128_block(v, sm);
    j.y[(size_t) r * j.y_stride + i] = __float2half_rn(h * __half2float(j.svh[i]));
}

__global__ void decode_kernel(const uint16_t* trellis, int k, int n, int k2, int cb, __half* w) {
    const int tk = blockIdx.y, tn = blockIdx.x, lane = threadIdx.x;
    const int tns = n >> 4, tw = tile_u16(k2);
    const uint16_t* t = trellis + ((size_t) tk * tns + tn) * tw;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int i = lane * 8 + q;
        const int r = 2 * (lane & 3) + (q & 1) + ((q & 2) ? 8 : 0);
        const int c = (lane >> 2) + ((q & 4) ? 8 : 0);
        w[(size_t) (tk * 16 + r) * n + tn * 16 + c] = __float2half_rn(decode_code(window(t, tw >> 1, ring_end(i, k2)), cb));
    }
}

}  // namespace

size_t assign_scratch(Job* jobs, int n_jobs, int rows) {
    size_t off = 0;
    for (int i = 0; i < n_jobs; ++i) {
        jobs[i].scratch_off = (long long) off;
        off += (size_t) rows * (size_t) (jobs[i].k + jobs[i].n);
    }
    return off;
}

cudaError_t grouped_linear(const Job* jobs_host, const Job* jobs_dev, int n_jobs, int rows, float* scratch,
                           cudaStream_t stream) {
    if (n_jobs <= 0) return cudaSuccess;
    if (rows < 1 || rows > 8) return cudaErrorInvalidValue;
    int max_k = 0, max_n = 0;
    for (int i = 0; i < n_jobs; ++i) {
        const Job& j = jobs_host[i];
        if (j.k % 128 || j.n % 128 || j.k2 < 2 || j.k2 > 16 || ((j.k2 & 1) && j.cb != 2)) return cudaErrorInvalidValue;
        max_k = std::max(max_k, j.k);
        max_n = std::max(max_n, j.n);
    }
    pre_kernel<<<dim3(max_k / 128, n_jobs, rows), 128, 0, stream>>>(jobs_dev, rows, scratch);
    const dim3 g(max_n / 16, n_jobs), b(32 * kWarpsMain);
    switch (rows) {
        case 1: main_kernel<1><<<g, b, 0, stream>>>(jobs_dev, scratch); break;
        case 2: main_kernel<2><<<g, b, 0, stream>>>(jobs_dev, scratch); break;
        case 3: main_kernel<3><<<g, b, 0, stream>>>(jobs_dev, scratch); break;
        case 4: main_kernel<4><<<g, b, 0, stream>>>(jobs_dev, scratch); break;
        case 5: main_kernel<5><<<g, b, 0, stream>>>(jobs_dev, scratch); break;
        case 6: main_kernel<6><<<g, b, 0, stream>>>(jobs_dev, scratch); break;
        case 7: main_kernel<7><<<g, b, 0, stream>>>(jobs_dev, scratch); break;
        default: main_kernel<8><<<g, b, 0, stream>>>(jobs_dev, scratch); break;
    }
    post_kernel<<<dim3(max_n / 128, n_jobs, rows), 128, 0, stream>>>(jobs_dev, rows, scratch);
    return cudaGetLastError();
}

cudaError_t decode_matrix(const uint16_t* trellis, int k, int n, int k2, int cb, __half* w, cudaStream_t stream) {
    if (k % 16 || n % 16 || k2 < 2 || k2 > 16) return cudaErrorInvalidValue;
    decode_kernel<<<dim3(n / 16, k / 16), 32, 0, stream>>>(trellis, k, n, k2, cb, w);
    return cudaGetLastError();
}

}  // namespace strata::kernels::exl3
