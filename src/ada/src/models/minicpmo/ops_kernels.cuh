// src/models/minicpmo/ops_kernels.cuh - what ops.cu and vocoder_ops.cu share.
#pragma once

#include "models/minicpmo/ops.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace xolotl::models::minicpmo::ops {
namespace {

__device__ __forceinline__ float value(const uint16_t* p) { return __uint_as_float((unsigned) *p << 16); }
__device__ __forceinline__ float value(const Half* p) { return __half2float(*(const __half*) p); }
__device__ __forceinline__ float value(const float* p) { return *p; }

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("minicpmo ") + what + ": " + cudaGetErrorString(e));
}
unsigned blocks(int64_t count, int per) { return (unsigned) std::max<int64_t>(1, std::min<int64_t>((count + per - 1) / per, 65535)); }

/// f(i) for every i below count
template <typename F>
__global__ void each_kernel(int64_t count, F f) {
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < count; i += (int64_t) gridDim.x * 256) f(i);
}

/// A value as two BF16 ones, the rounded value and what the rounding left: 16 bits of the FP32's 24.
__device__ __forceinline__ unsigned short bf16_of(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float of_bf16(unsigned short v) { return __uint_as_float((unsigned) v << 16); }
/// d += A B, 16 rows x 16 by 16 x 8 columns of BF16, the sums in FP32. Lane 4 g + c: d = rows g, g + 8 at columns 2 c, 2 c + 1; a = those rows at
/// 2 c, 2 c + 1 and 2 c + 8, 2 c + 9; b = column g there.
__device__ __forceinline__ void mma16(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

/// y[r][o] = b[o] + the sum over c of x(r, c) * w(o, c) on the tensor cores, in tiles of R rows and kTileWidth outputs: a warp has 16 rows and 32 outputs.
/// x goes in as two BF16 values, w as one when it is BF16 (kWhole), else as two; the product of the two small parts is left out. The next 64 columns
/// load while these are multiplied. x.four(r, c) and w.four(o, c): the values from a column c that four divides.
/// (A line of shared memory is 72 values: a warp's 32 lanes read 32 banks.)
template <int R> constexpr int kTileWidth = R >= 64 ? 64 : 128;
template <int R, bool kWhole, typename X, typename Y, typename B>
__global__ void tile_kernel(X x, Y w, const B* __restrict__ b, float* __restrict__ y, int n, int k, int m, int line) {
    constexpr int O = kTileWidth<R>, kThreads = R * O / 16, kC = 64, kLine = 72, NX = R * (kC / 4) / kThreads, NW = O * (kC / 4) / kThreads;
    __shared__ __align__(8) unsigned short sx[2][R][kLine], sw[kWhole ? 1 : 2][O][kLine];
    const int tid = threadIdx.x, warp = tid >> 5, g = (tid & 31) >> 2, c2 = (tid & 3) * 2, r0 = blockIdx.x * R, o0 = blockIdx.y * O;
    const int i0 = warp % (R / 16) * 16 + g, j0 = warp / (R / 16) * 32 + g;
    float acc[4][4] = {};
    float4 vx[NX], vw[NW];
    const auto load = [&](int at) {   // (k may end inside four columns: `four` gives zeros there)
#pragma unroll
        for (int q = 0; q < NX; ++q) {
            const int t = tid + q * kThreads, r = r0 + t / (kC / 4), c = at + t % (kC / 4) * 4;
            vx[q] = r < n && c < k ? x.four(r, c) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int q = 0; q < NW; ++q) {
            const int t = tid + q * kThreads, o = o0 + t / (kC / 4), c = at + t % (kC / 4) * 4;
            vw[q] = o < m && c < k ? w.four(o, c) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    const auto keep = [](float4 v, unsigned short* high, unsigned short* low) {
        const ushort4 h = make_ushort4(bf16_of(v.x), bf16_of(v.y), bf16_of(v.z), bf16_of(v.w));
        *(ushort4*) high = h;
        if (low) *(ushort4*) low = make_ushort4(bf16_of(v.x - of_bf16(h.x)), bf16_of(v.y - of_bf16(h.y)), bf16_of(v.z - of_bf16(h.z)), bf16_of(v.w - of_bf16(h.w)));
    };
    load(0);
    for (int at = 0; at < k; at += kC) {
        __syncthreads();
#pragma unroll
        for (int q = 0; q < NX; ++q) {
            const int t = tid + q * kThreads, r = t / (kC / 4), c = t % (kC / 4) * 4;
            keep(vx[q], &sx[0][r][c], &sx[1][r][c]);
        }
#pragma unroll
        for (int q = 0; q < NW; ++q) {
            const int t = tid + q * kThreads, o = t / (kC / 4), c = t % (kC / 4) * 4;
            keep(vw[q], &sw[0][o][c], kWhole ? nullptr : &sw[kWhole ? 0 : 1][o][c]);
        }
        if (at + kC < k) load(at + kC);
        __syncthreads();
#pragma unroll
        for (int q = 0; q < kC; q += 16) {
            unsigned a[2][4];
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                a[p][0] = *(const unsigned*) &sx[p][i0][q + c2];
                a[p][1] = *(const unsigned*) &sx[p][i0 + 8][q + c2];
                a[p][2] = *(const unsigned*) &sx[p][i0][q + c2 + 8];
                a[p][3] = *(const unsigned*) &sx[p][i0 + 8][q + c2 + 8];
            }
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const unsigned h[2] = {*(const unsigned*) &sw[0][j0 + z * 8][q + c2], *(const unsigned*) &sw[0][j0 + z * 8][q + c2 + 8]};
                mma16(acc[z], a[0], h);
                mma16(acc[z], a[1], h);
                if constexpr (!kWhole) {
                    const unsigned l[2] = {*(const unsigned*) &sw[1][j0 + z * 8][q + c2], *(const unsigned*) &sw[1][j0 + z * 8][q + c2 + 8]};
                    mma16(acc[z], a[0], l);
                }
            }
        }
    }
    const int c0 = j0 - g + c2;
#pragma unroll
    for (int z = 0; z < 4; ++z)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = r0 + i0 + (e >> 1) * 8, o = o0 + c0 + z * 8 + (e & 1);
            if (r < n && o < m) y[(size_t) r * line + o] = acc[z][e] + (b ? value(b + o) : 0.0f);
        }
}
template <bool kWhole, typename X, typename Y, typename B>
void tile_product(X x, Y w, const B* b, float* y, int n, int k, int m, void* stream, int line = 0) {   // `line`: values from a row of y to the next, 0: m
    if (line == 0) line = m;
    const auto grid = [&](int R, int O) { return dim3((unsigned) ((n + R - 1) / R), (unsigned) ((m + O - 1) / O)); };
    if (n > 32) tile_kernel<64, kWhole><<<grid(64, kTileWidth<64>), 256, 0, (cudaStream_t) stream>>>(x, w, b, y, n, k, m, line);
    else if (n > 16) tile_kernel<32, kWhole><<<grid(32, kTileWidth<32>), 256, 0, (cudaStream_t) stream>>>(x, w, b, y, n, k, m, line);
    else tile_kernel<16, kWhole><<<grid(16, kTileWidth<16>), 128, 0, (cudaStream_t) stream>>>(x, w, b, y, n, k, m, line);
}

/// Attention for eight rows and one head a block, which read the keys and values once for all eight. `C` gives them: key(batch, j), value(batch, j) point
/// at a head's `width` FP16 values, seen(i, j): row i of a batch may look at key j. With C::kDistance also u, v (a head's biases) and far(d) (the
/// positions' row at distance d).
constexpr int kTogether = 8, kSome = 32;
inline size_t group_bytes(int keys, int width, bool distance) {
    return sizeof(float) * ((size_t) kTogether * (keys + (distance ? 2 : 1) * width) + (size_t) (kSome + 1) * width +
                            (distance ? (size_t) (kSome + kTogether) * width : 0));
}
template <typename C>
__global__ void group_kernel(const float* __restrict__ q, C c, float* __restrict__ y, int n, int keys, int heads, int width) {
    extern __shared__ float mem[];
    const int per = (n + kTogether - 1) / kTogether, batch = blockIdx.x / per, first = blockIdx.x % per * kTogether, h = blockIdx.y;
    const int tid = threadIdx.x, i = tid >> 5, lane = tid & 31, stride = heads * width;
    float* const score = mem;
    float* const sq = score + kTogether * keys;                               // the rows (with C::kDistance: plus u, then plus v)
    float* const sk = sq + (C::kDistance ? 2 : 1) * kTogether * width;        // keys: a column a line of 33; values: a row a line
    float* const sp = sk + (kSome + 1) * width;                               // the distances' rows, a column a line of 40
    const float* const rows = q + ((size_t) batch * n + first) * stride + h * width;
    for (int t = tid; t < kTogether * width; t += 256) {
        const int r = t / width, z = t % width;
        const float a = first + r < n ? rows[(size_t) r * stride + z] : 0.0f;
        if constexpr (C::kDistance) {
            sq[t] = a + c.u(h, z);
            sq[kTogether * width + t] = a + c.v(h, z);
        } else {
            sq[t] = a;
        }
    }
    const float scale = rsqrtf((float) width);
    float top = -INFINITY;
    for (int g = 0; g < keys; g += kSome) {
        for (int t = tid; t < kSome * width; t += 256) {
            const int j = g + t / width;
            sk[t % width * (kSome + 1) + t / width] = j < keys ? __half2float(c.key(batch, h, j)[t % width]) : 0.0f;
        }
        if constexpr (C::kDistance)
            for (int t = tid; t < (kSome + kTogether - 1) * width; t += 256) {   // row e: distance first - g + kTogether - 1 - e
                const int e = t / width, d = first - g + kTogether - 1 - e;
                sp[t % width * (kSome + kTogether) + e] = c.has(d, n, keys) ? __half2float(c.far(h, d)[t % width]) : 0.0f;
            }
        __syncthreads();
        const int j = g + lane;
        if (j < keys) {
            float s = -INFINITY;
            if (c.seen(first + i, j)) {
                s = 0.0f;
                const float *a = sq + i * width, *b = sk + lane;
                for (int z = 0; z < width; ++z) s = fmaf(a[z], b[z * (kSome + 1)], s);
                if constexpr (C::kDistance) {
                    const float *av = sq + (kTogether + i) * width, *p = sp + kTogether - 1 - i + lane;
                    for (int z = 0; z < width; ++z) s = fmaf(av[z], p[z * (kSome + kTogether)], s);
                }
                s *= scale;
            }
            score[i * keys + j] = s;
            top = fmaxf(top, s);
        }
        __syncthreads();
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    float sum = 0.0f;
    for (int j = lane; j < keys; j += 32) sum += score[i * keys + j] = expf(score[i * keys + j] - top);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    float acc[4] = {};
    for (int g = 0; g < keys; g += kSome) {
        __syncthreads();
        for (int t = tid; t < kSome * width; t += 256) {
            const int j = g + t / width;
            sk[t] = j < keys ? __half2float(c.value(batch, h, j)[t % width]) : 0.0f;
        }
        __syncthreads();
        const int some = keys - g < kSome ? keys - g : kSome;
        for (int z = 0; z * 32 + lane < width; ++z)
            for (int j = 0; j < some; ++j) acc[z] = fmaf(score[i * keys + g + j], sk[j * width + z * 32 + lane], acc[z]);
    }
    if (first + i < n)
        for (int z = 0; z * 32 + lane < width; ++z) y[((size_t) batch * n + first + i) * stride + h * width + z * 32 + lane] = acc[z] / sum;
}
/// Whether group_kernel takes this call: enough rows to share, and its shared memory fits.
inline bool grouped(int n, int keys, int width, bool distance) { return n >= 4 && width <= 128 && group_bytes(keys, width, distance) <= 96 * 1024; }
template <typename C>
void group_attention(const float* q, const C& c, float* y, int batches, int n, int keys, int heads, int width, void* stream) {
    static const cudaError_t set = cudaFuncSetAttribute(group_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    if (set != cudaSuccess) throw std::runtime_error(std::string("minicpmo attention: ") + cudaGetErrorString(set));
    group_kernel<C><<<dim3(batches * ((n + kTogether - 1) / kTogether), heads), 256, group_bytes(keys, width, C::kDistance), (cudaStream_t) stream>>>(
        q, c, y, n, keys, heads, width);
}

}  // namespace
}  // namespace xolotl::models::minicpmo::ops
