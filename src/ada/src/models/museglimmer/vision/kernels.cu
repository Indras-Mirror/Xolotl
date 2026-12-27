// src/models/museglimmer/vision/kernels.cu - see kernels.hpp. The attention is adapted from src/vision/vision_kernels.cu's
// flash attention (heads of 96, a block table of windows and frames, fp32 out).
#include "models/museglimmer/vision/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace xolotl::models::museglimmer::vision {

namespace {

constexpr int kPatch = 14, kRow = 2 * 3 * kPatch * kPatch;   // a patch row: 2 frames x 3 channels x 14 x 14
constexpr int HD = 96, BQ = 64, BK = 64, kThreads = 128;

unsigned blocks(size_t n, unsigned b) { return (unsigned) ((n + b - 1) / b); }

__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f)); }

// a block's sum (blockDim.x == kThreads)
__device__ __forceinline__ float block_sum(float v, float* sh) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) t += sh[i];
    return t;
}

// mean and 1 / sqrt(var + eps) of a row of W (biased variance, two passes)
__device__ __forceinline__ void row_stats(const float* x, int W, float eps, float& mean, float& inv, float* sh) {
    float s = 0.f;
    for (int c = threadIdx.x; c < W; c += kThreads) s += x[c];
    mean = block_sum(s, sh) / (float) W;
    float q = 0.f;
    for (int c = threadIdx.x; c < W; c += kThreads) {
        const float d = x[c] - mean;
        q += d * d;
    }
    inv = 1.0f / sqrtf(block_sum(q, sh) / (float) W + eps);
}

// One warp's 32 values (one per lane) as E4M3 codes and their UE8M0 scale: prefill/moe_mxfp8.cu's store_mxfp8_4 rounding.
__device__ __forceinline__ void store_mx8(float v, uint8_t* code, uint8_t* scale) {
    float amax = fabsf(v);
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        e = max(-127, min(127, e));
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
    *code = (uint8_t) __nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
    if ((threadIdx.x & 31) == 0) *scale = sb;
}

__global__ void patch_rows_k(const uint8_t* a, const uint8_t* b, int gw, float* rows) {
    const int r = blockIdx.x, py = r / gw, px = r % gw, W = gw * kPatch;
    for (int i = threadIdx.x; i < kRow; i += blockDim.x) {
        const int t = i / (3 * kPatch * kPatch), rem = i % (3 * kPatch * kPatch), c = rem / (kPatch * kPatch);
        const int y = (rem / kPatch) % kPatch, x = rem % kPatch;
        const uint8_t* f = t ? b : a;
        const float v = f[((size_t) (py * kPatch + y) * W + px * kPatch + x) * 3 + c];
        rows[(size_t) r * kRow + i] = (v - 127.5f) / 127.5f;
    }
}

// one axis's two bilinear taps into a table of `side` entries for target index i of an axis of `size` (align_corners false,
// zero padding), in float as the reference computes them
__device__ __forceinline__ void taps(int i, int size, int side, int t[2], float w[2]) {
    const float src = ((float) i + 0.5f) * (float) side / (float) size - 0.5f;
    const float fl = floorf(src);
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        const int raw = (int) fl + o;
        const float d = fabsf(src - fl - (float) o);
        w[o] = fmaxf(1.0f - d, 0.0f) * (raw >= 0 && raw <= side - 1 ? 1.0f : 0.0f);
        t[o] = min(max(raw, 0), side - 1);
    }
}

__global__ void embed_k(const float* e, const int32_t* order, const float* table, int grid, const float* w, const float* b,
                        float* x, int W, int gh, int gw, float eps) {
    extern __shared__ float row[];
    __shared__ float sh[kThreads / 32];
    const int i = blockIdx.x, r = order[i];
    // the reference reads the table at (r / gh, r % gh) of a gw x gh grid
    int ta[2], tb[2];
    float wa[2], wb[2];
    taps(r / gh, gw, grid, ta, wa);
    taps(r % gh, gh, grid, tb, wb);
    for (int c = threadIdx.x; c < W; c += kThreads) {
        float p = 0.f;
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
            for (int v = 0; v < 2; ++v) p += table[((size_t) ta[u] * grid + tb[v]) * W + c] * (wa[u] * wb[v]);
        row[c] = e[(size_t) r * W + c] + p;
    }
    __syncthreads();
    float mean, inv;
    row_stats(row, W, eps, mean, inv, sh);
    for (int c = threadIdx.x; c < W; c += kThreads) x[(size_t) i * W + c] = (row[c] - mean) * inv * w[c] + b[c];
}

__global__ void ln_mx8_k(const float* x, const float* w, const float* b, int W, float eps, uint8_t* codes, uint8_t* scales) {
    __shared__ float sh[kThreads / 32];
    const int r = blockIdx.x;
    const float* xr = x + (size_t) r * W;
    float mean, inv;
    row_stats(xr, W, eps, mean, inv, sh);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int g = warp; g < W / 32; g += kThreads / 32) {
        const int c = g * 32 + lane;
        store_mx8((xr[c] - mean) * inv * w[c] + b[c], codes + (size_t) r * W + c, scales + (size_t) r * (W / 32) + g);
    }
}

__global__ void ln_bf16_k(const float* x, const float* w, const float* b, int W, float eps, __nv_bfloat16* y) {
    __shared__ float sh[kThreads / 32];
    const int r = blockIdx.x;
    const float* xr = x + (size_t) r * W;
    float mean, inv;
    row_stats(xr, W, eps, mean, inv, sh);
    for (int c = threadIdx.x; c < W; c += kThreads) y[(size_t) r * W + c] = __float2bfloat16_rn((xr[c] - mean) * inv * w[c] + b[c]);
}

__global__ void mx8_k(const float* x, const float* bias, bool gelu, int cols, int ld, uint8_t* codes, uint8_t* scales) {
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int g = warp; g < cols / 32; g += kThreads / 32) {
        const int c = g * 32 + lane;
        float v = x[(size_t) r * ld + c];
        if (bias) v += bias[c];
        if (gelu) v = gelu_erf(v);
        store_mx8(v, codes + (size_t) r * cols + c, scales + (size_t) r * (cols / 32) + g);
    }
}

__global__ void qkv_k(const float* g, const float* bias, const int32_t* order, const float* inv_freq, int gw, int r0, int n,
                      int heads, __half* q, __half* k, __half* v) {
    const int t = blockIdx.x, i = r0 + t, W = heads * HD;
    const int r = order[i], prow = r / gw, pcol = r % gw;
    const float* x = g + (size_t) t * 3 * W;
    for (int j = threadIdx.x; j < 2 * heads * 48; j += blockDim.x) {
        const int part = j / (heads * 48), rem = j % (heads * 48), h = rem / 48, p = rem % 48;
        const int base = part * W + h * HD;
        const float a = x[base + p] + bias[base + p], bb = x[base + p + 48] + bias[base + p + 48];
        const float ang = (float) (p < 24 ? pcol + 1 : prow + 1) * inv_freq[p % 24];
        float sn, cs;
        sincosf(ang, &sn, &cs);
        __half* dst = (part == 0 ? q : k) + ((size_t) h * n + i) * HD;
        dst[p] = __float2half_rn(a * cs - bb * sn);
        dst[p + 48] = __float2half_rn(bb * cs + a * sn);
    }
    for (int j = threadIdx.x; j < W; j += blockDim.x) {
        const int h = j / HD, d = j % HD;
        v[((size_t) h * n + i) * HD + d] = __float2half_rn(x[2 * W + j] + bias[2 * W + j]);
    }
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Flash attention, one head and one block entry (at most 64 queries, 4 warps of 16 rows) over the entry's keys.
__global__ void __launch_bounds__(128) attention_k(const __half* __restrict__ Q, const __half* __restrict__ K,
                                                    const __half* __restrict__ V, const AttnBlock* __restrict__ tab, int n,
                                                    int heads, float* __restrict__ O, float scale_log2) {
    constexpr int DS = HD + 8, KS = HD / 16, NT = HD / 8, CH = HD / 8;
    __shared__ __align__(16) __half sQ[BQ * DS], sK[BK * DS], sV[BK * DS];
    const AttnBlock e = tab[blockIdx.x];
    const int h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, tg = lane & 3;
    const int OW = heads * HD;
    const __half* Qh = Q + (size_t) h * n * HD;
    const __half* Kh = K + (size_t) h * n * HD;
    const __half* Vh = V + (size_t) h * n * HD;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < BQ * CH; i += 128) {
        const int r = i / CH, c = i % CH;
        *reinterpret_cast<uint4*>(&sQ[r * DS + c * 8]) =
            e.q0 + r < e.q1 ? *reinterpret_cast<const uint4*>(Qh + (size_t) (e.q0 + r) * HD + c * 8) : zero4;
    }
    __syncthreads();
    uint32_t qa[KS][4];
    const int r0 = warp * 16 + gq;
#pragma unroll
    for (int kk = 0; kk < KS; ++kk) {
        qa[kk][0] = *reinterpret_cast<const uint32_t*>(&sQ[r0 * DS + kk * 16 + tg * 2]);
        qa[kk][1] = *reinterpret_cast<const uint32_t*>(&sQ[(r0 + 8) * DS + kk * 16 + tg * 2]);
        qa[kk][2] = *reinterpret_cast<const uint32_t*>(&sQ[r0 * DS + kk * 16 + tg * 2 + 8]);
        qa[kk][3] = *reinterpret_cast<const uint32_t*>(&sQ[(r0 + 8) * DS + kk * 16 + tg * 2 + 8]);
    }
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    for (int k0 = e.k0; k0 < e.k1; k0 += BK) {
        __syncthreads();
        for (int i = tid; i < BK * CH; i += 128) {
            const int r = i / CH, c = i % CH;
            const bool ok = k0 + r < e.k1;
            *reinterpret_cast<uint4*>(&sK[r * DS + c * 8]) = ok ? *reinterpret_cast<const uint4*>(Kh + (size_t) (k0 + r) * HD + c * 8) : zero4;
            *reinterpret_cast<uint4*>(&sV[r * DS + c * 8]) = ok ? *reinterpret_cast<const uint4*>(Vh + (size_t) (k0 + r) * HD + c * 8) : zero4;
        }
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < KS; ++kk)
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[(nt * 8 + gq) * DS + kk * 16 + tg * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[(nt * 8 + gq) * DS + kk * 16 + tg * 2 + 8]);
                mma16816(s[nt], qa[kk], b0, b1);
            }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int key = k0 + nt * 8 + tg * 2 + (q & 1);
                s[nt][q] = key < e.k1 ? s[nt][q] * scale_log2 : -INFINITY;
                if (q < 2) mx0 = fmaxf(mx0, s[nt][q]); else mx1 = fmaxf(mx1, s[nt][q]);
            }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
        }
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = exp2f(m0 - mn0), al1 = exp2f(m1 - mn1);
        m0 = mn0;
        m1 = mn1;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - mn0);
            s[nt][1] = exp2f(s[nt][1] - mn0);
            s[nt][2] = exp2f(s[nt][2] - mn1);
            s[nt][3] = exp2f(s[nt][3] - mn1);
            sum0 += s[nt][0] + s[nt][1];
            sum1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * al0 + sum0;
        l1 = l1 * al1 + sum1;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            o[dt][0] *= al0;
            o[dt][1] *= al0;
            o[dt][2] *= al1;
            o[dt][3] *= al1;
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[4];
            a[0] = pack_half2(s[2 * kt][0], s[2 * kt][1]);
            a[1] = pack_half2(s[2 * kt][2], s[2 * kt][3]);
            a[2] = pack_half2(s[2 * kt + 1][0], s[2 * kt + 1][1]);
            a[3] = pack_half2(s[2 * kt + 1][2], s[2 * kt + 1][3]);
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                uint32_t b0, b1;
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(&sV[(kt * 16 + (lane & 15)) * DS + dt * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(addr));
                mma16816(o[dt], a, b0, b1);
            }
        }
    }
#pragma unroll
    for (int o2 = 1; o2 <= 2; o2 <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o2);
    }
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    const int ra = e.q0 + warp * 16 + gq, rb = ra + 8;
#pragma unroll
    for (int dt = 0; dt < NT; ++dt) {
        const int col = h * HD + dt * 8 + tg * 2;
        if (ra < e.q1) *reinterpret_cast<float2*>(&O[(size_t) ra * OW + col]) = make_float2(o[dt][0] * i0, o[dt][1] * i0);
        if (rb < e.q1) *reinterpret_cast<float2*>(&O[(size_t) rb * OW + col]) = make_float2(o[dt][2] * i1, o[dt][3] * i1);
    }
}

__global__ void bias_residual_k(float* x, const float* g, const float* bias, size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += g[i] + bias[i % cols];
}

__constant__ float kE2M1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__global__ void nvfp4_bf16_k(const uint8_t* planes, int rows, int K, __nv_bfloat16* y) {
    const size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x;   // a code byte: values 2j, 2j + 1 of the matrix
    if (j >= (size_t) rows * K / 2) return;
    const int r = (int) (j / (K / 2)), k = (int) (j % (K / 2)) * 2, g = k / 16, G = K / 16;
    const uint8_t* sc = planes + (size_t) rows * K / 2;
    const size_t at = (((size_t) (r / 128) * (G / 4) + g / 4) * 32 + r % 32) * 16 + ((r % 128) / 32) * 4 + g % 4;
    __nv_fp8_e4m3 e;
    e.__x = sc[at];
    const float s = (float) e;
    const uint8_t c = planes[j];
    y[(size_t) r * K + k] = __float2bfloat16_rn(kE2M1[c & 15] * s);
    y[(size_t) r * K + k + 1] = __float2bfloat16_rn(kE2M1[c >> 4] * s);
}

// One merged row's slot per block: pooled patch (pr, pc) of the (gh / pool) x (gw / pool) grid, the fp32 mean of its pool x pool
// patches' LN rows (summed in raster order, then times 1 / pool^2); pool 1 is the LN row itself.
__global__ void post_pool_shuffle_k(const float* x, const int32_t* at, const float* w, const float* b, int W, int gw, int pool,
                                    float eps, __nv_bfloat16* y) {
    extern __shared__ float acc[];   // [W]
    __shared__ float sh[kThreads / 32];
    const int pw = gw / pool, pr = blockIdx.x / pw, pc = blockIdx.x % pw;
    const int m = (pr / 2) * (pw / 2) + pc / 2, q = (pr % 2) * 2 + pc % 2;
    for (int dy = 0; dy < pool; ++dy)
        for (int dx = 0; dx < pool; ++dx) {
            const float* xr = x + (size_t) at[(pr * pool + dy) * gw + pc * pool + dx] * W;
            float mean, inv;
            row_stats(xr, W, eps, mean, inv, sh);
            const bool first = dy == 0 && dx == 0;
            for (int c = threadIdx.x; c < W; c += kThreads) {
                const float v = (xr[c] - mean) * inv * w[c] + b[c];
                acc[c] = first ? v : acc[c] + v;
            }
        }
    const float scale = 1.0f / (float) (pool * pool);
    for (int c = threadIdx.x; c < W; c += kThreads)
        y[(size_t) m * 4 * W + (size_t) c * 4 + q] = __float2bfloat16_rn(pool == 1 ? acc[c] : acc[c] * scale);
}

__global__ void gelu_bf16_k(const float* x, __nv_bfloat16* y, int64_t count, const float* bias, int cols) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = __float2bfloat16_rn(gelu_erf(bias ? x[i] + bias[i % cols] : x[i]));
}

__global__ void rms_k(float* x, int cols, float eps) {
    __shared__ float sh[kThreads / 32];
    float* xr = x + (size_t) blockIdx.x * cols;
    float s = 0.f;
    for (int c = threadIdx.x; c < cols; c += kThreads) s += xr[c] * xr[c];
    const float inv = 1.0f / sqrtf(block_sum(s, sh) / (float) cols + eps);
    for (int c = threadIdx.x; c < cols; c += kThreads) xr[c] *= inv;
}

}  // namespace

void launch_patch_rows(const uint8_t* a, const uint8_t* b, int gw, int n, float* rows, cudaStream_t s) {
    if (n > 0) patch_rows_k<<<n, 256, 0, s>>>(a, b, gw, rows);
}

void launch_embed(const float* e, const int32_t* order, const float* table, int grid, const float* w, const float* b, float* x,
                  int n, int W, int gh, int gw, float eps, cudaStream_t s) {
    if (n > 0) embed_k<<<n, kThreads, (size_t) W * 4, s>>>(e, order, table, grid, w, b, x, W, gh, gw, eps);
}

void launch_ln_mx8(const float* x, const float* w, const float* b, int rows, int W, float eps, void* act, cudaStream_t s) {
    uint8_t* codes = (uint8_t*) act;
    if (rows > 0) ln_mx8_k<<<rows, kThreads, 0, s>>>(x, w, b, W, eps, codes, codes + (size_t) rows * W);
}

void launch_ln_bf16(const float* x, const float* w, const float* b, int rows, int W, float eps, uint16_t* y, cudaStream_t s) {
    if (rows > 0) ln_bf16_k<<<rows, kThreads, 0, s>>>(x, w, b, W, eps, (__nv_bfloat16*) y);
}

void launch_mx8(const float* x, const float* bias, bool gelu, int rows, int cols, int ld, void* act, cudaStream_t s) {
    uint8_t* codes = (uint8_t*) act;
    if (rows > 0) mx8_k<<<rows, kThreads, 0, s>>>(x, bias, gelu, cols, ld, codes, codes + (size_t) rows * cols);
}

void launch_qkv(const float* g, const float* bias, const int32_t* order, const float* inv_freq, int gw, int r0, int rows,
                int n, int heads, uint16_t* q, uint16_t* k, uint16_t* v, cudaStream_t s) {
    if (rows > 0)
        qkv_k<<<rows, 256, 0, s>>>(g, bias, order, inv_freq, gw, r0, n, heads, (__half*) q, (__half*) k, (__half*) v);
}

void launch_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, const AttnBlock* tab, int count, int n,
                      int heads, float* out, cudaStream_t s) {
    if (count < 1) return;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    attention_k<<<dim3((unsigned) count, (unsigned) heads), 128, 0, s>>>((const __half*) q, (const __half*) k, (const __half*) v,
                                                                         tab, n, heads, out, scale_log2);
}

void launch_bias_residual(float* x, const float* g, const float* bias, int rows, int cols, cudaStream_t s) {
    const size_t total = (size_t) rows * cols;
    if (total) bias_residual_k<<<blocks(total, 256), 256, 0, s>>>(x, g, bias, total, cols);
}

void launch_nvfp4_bf16(const uint8_t* planes, int rows, int K, uint16_t* y, cudaStream_t s) {
    const size_t total = (size_t) rows * K / 2;
    if (total) nvfp4_bf16_k<<<blocks(total, 256), 256, 0, s>>>(planes, rows, K, (__nv_bfloat16*) y);
}

void launch_post_pool_shuffle(const float* x, const int32_t* at, const float* w, const float* b, int gh, int gw, int pool, int W,
                              float eps, uint16_t* y, cudaStream_t s) {
    const int cells = (gh / pool) * (gw / pool);
    if (cells > 0) post_pool_shuffle_k<<<cells, kThreads, (size_t) W * 4, s>>>(x, at, w, b, W, gw, pool, eps, (__nv_bfloat16*) y);
}

void launch_gelu_bf16(const float* x, uint16_t* y, int64_t count, cudaStream_t s, const float* bias, int cols) {
    if (count > 0) gelu_bf16_k<<<blocks((size_t) count, 256), 256, 0, s>>>(x, (__nv_bfloat16*) y, count, bias, cols);
}

void launch_rms(float* x, int rows, int cols, float eps, cudaStream_t s) {
    if (rows > 0) rms_k<<<rows, kThreads, 0, s>>>(x, cols, eps);
}

}  // namespace xolotl::models::museglimmer::vision
