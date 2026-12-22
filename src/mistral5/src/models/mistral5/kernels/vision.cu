// src/models/mistral5/kernels/vision.cu - the image encoder's glue between its cuBLAS products
// (basalt/models/mistral5/kernels.hpp). A block per row where a row reduces, its sums in a fixed order.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ uint16_t to_bf16(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

// A block's sum, the warps' partial sums added in warp order.
__device__ float block_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t += red[i];
    __syncthreads();
    return t;
}

__device__ float block_max(float v, float* red) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = -INFINITY;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t = fmaxf(t, red[i]);
    __syncthreads();
    return t;
}

__global__ void patches_kernel(const float* planar, int gx, int gy, int patch, float* out) {
    const int r = blockIdx.x, py = r / gx, px = r % gx;
    const int W = gx * patch, H = gy * patch, per = patch * patch;
    for (int i = threadIdx.x; i < 3 * per; i += blockDim.x) {
        const int c = i / per, ky = (i % per) / patch, kx = i % patch;
        out[(size_t) r * 3 * per + i] = planar[((size_t) c * H + py * patch + ky) * W + px * patch + kx];
    }
}

__global__ void rms_bf16_kernel(const float* x, const float* w, int n, float eps, uint16_t* out) {
    __shared__ float red[32];
    const float* xr = x + (size_t) blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(ss, red) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(size_t) blockIdx.x * n + i] = to_bf16(xr[i] * inv * w[i]);
}

// grid (rows, 3): y 0 q, 1 k, 2 v
__global__ void qkv_rope_kernel(const float* qkv, int gx, int heads, int hd, float theta, uint16_t* q, uint16_t* k,
                                uint16_t* v) {
    const int r = blockIdx.x, part = blockIdx.y, W = heads * hd;
    const float* src = qkv + (size_t) r * 3 * W + (size_t) part * W;
    uint16_t* dst = (part == 0 ? q : part == 1 ? k : v) + (size_t) r * W;
    if (part == 2) {
        for (int i = threadIdx.x; i < W; i += blockDim.x) dst[i] = to_bf16(src[i]);
        return;
    }
    const float y = (float) (r / gx), x = (float) (r % gx);
    const int half = hd / 2;
    for (int j = threadIdx.x; j < W / 2; j += blockDim.x) {
        const int i = j % half;   // the pair within its head
        // f[i]: freqs[::2] for the rows' half, freqs[1::2] for the columns'; freqs[m] = theta^(-2m / hd)
        const int m = i < half / 2 ? 2 * i : 2 * (i - half / 2) + 1;
        const float f = (float) pow((double) theta, -2.0 * m / hd);
        const float ang = (i < half / 2 ? y : x) * f;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        const float a = src[2 * j], b = src[2 * j + 1];
        dst[2 * j] = to_bf16(a * cs - b * sn);
        dst[2 * j + 1] = to_bf16(a * sn + b * cs);
    }
}

__global__ void softmax_kernel(const float* s, int n, uint16_t* p) {
    __shared__ float red[32];
    const float* row = s + (size_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, row[i]);
    m = block_max(m, red);
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += __expf(row[i] - m);
    const float inv = 1.f / block_sum(sum, red);
    for (int i = threadIdx.x; i < n; i += blockDim.x) p[(size_t) blockIdx.x * n + i] = to_bf16(__expf(row[i] - m) * inv);
}

__global__ void swiglu_kernel(const float* gu, int f, uint16_t* out) {
    const float* row = gu + (size_t) blockIdx.x * 2 * f;
    for (int i = threadIdx.x; i < f; i += blockDim.x) {
        const float g = row[i];
        out[(size_t) blockIdx.x * f + i] = to_bf16(g / (1.f + __expf(-g)) * row[f + i]);
    }
}

__global__ void unfold2_kernel(const uint16_t* x, int gx, int w, uint16_t* out) {
    const int mr = blockIdx.x, mx = gx / 2, by = mr / mx, bx = mr % mx;
    for (int i = threadIdx.x; i < 4 * w; i += blockDim.x) {
        const int c = i / 4, ky = (i % 4) / 2, kx = i % 2;
        out[(size_t) mr * 4 * w + i] = x[((size_t) (2 * by + ky) * gx + 2 * bx + kx) * w + c];
    }
}

__global__ void gelu_kernel(const float* x, int64_t count, uint16_t* out) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        const float t = tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v));
        out[i] = to_bf16(0.5f * v * (1.f + t));
    }
}

}  // namespace

void v_patches(const float* planar, int gx, int gy, int patch, float* out, void* stream) {
    patches_kernel<<<gx * gy, kThreads, 0, (cudaStream_t) stream>>>(planar, gx, gy, patch, out);
    check("v_patches");
}

void v_rms_bf16(const float* x, const float* w, int rows, int n, float eps, uint16_t* out, void* stream) {
    rms_bf16_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, w, n, eps, out);
    check("v_rms_bf16");
}

void v_qkv_rope(const float* qkv, int rows, int gx, int heads, int hd, float theta, uint16_t* q, uint16_t* k, uint16_t* v,
                void* stream) {
    qkv_rope_kernel<<<dim3(rows, 3), kThreads, 0, (cudaStream_t) stream>>>(qkv, gx, heads, hd, theta, q, k, v);
    check("v_qkv_rope");
}

void v_softmax_bf16(const float* s, int64_t rows, int n, uint16_t* p, void* stream) {
    softmax_kernel<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(s, n, p);
    check("v_softmax_bf16");
}

void v_swiglu(const float* gu, int rows, int f, uint16_t* out, void* stream) {
    swiglu_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(gu, f, out);
    check("v_swiglu");
}

void v_unfold2(const uint16_t* x, int gx, int gy, int w, uint16_t* out, void* stream) {
    unfold2_kernel<<<(gx / 2) * (gy / 2), kThreads, 0, (cudaStream_t) stream>>>(x, gx, w, out);
    check("v_unfold2");
}

void v_gelu_bf16(const float* x, int64_t count, uint16_t* out, void* stream) {
    gelu_kernel<<<(unsigned) std::min<int64_t>((count + kThreads - 1) / kThreads, 4096), kThreads, 0, (cudaStream_t) stream>>>(
        x, count, out);
    check("v_gelu_bf16");
}

}  // namespace basalt::models::mistral5
