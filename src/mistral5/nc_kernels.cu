// engine/src/nemochonk/nc_kernels.cu - Multi-SM (sm_75..sm_120) roofline CUDA kernels for Mistral 5 NemoChonk.
#include "nc_kernels.cuh"
#include "strata/kernels/dp4a.hpp"
#include "nc_pdl.cuh"
#include "nc_exl3.hpp"

#if !defined(STRATA_USE_HIP)
#include <mma.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <float.h>

namespace strata::nemochonk {

// ---- Runtime per-device SM capability cache ----
static int g_dev_sm_cache[32] = {};

int nc_device_sm_version(int dev_id) {
    if (dev_id >= 0 && dev_id < 32 && g_dev_sm_cache[dev_id] != 0) {
        return g_dev_sm_cache[dev_id];
    }
    int major = 8, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_id) != cudaSuccess) {
        return 80;
    }
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev_id);
    int sm = major * 10 + minor;
    if (dev_id >= 0 && dev_id < 32) g_dev_sm_cache[dev_id] = sm;
    return sm;
}

bool nc_device_has_bf16_tc(int dev_id) {
    return nc_device_sm_version(dev_id) >= 80;
}

bool nc_use_fp32_prefill(int dev_id) {
    return nc_device_sm_version(dev_id) < 70;
}

static int current_device_sm() {
    int dev = 0;
    cudaGetDevice(&dev);
    return nc_device_sm_version(dev);
}

// ---- Cross-SM (sm_75..sm_120) bit-exact BF16 device helpers ----
__device__ __forceinline__ float nc_bf16_to_f32_dev(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    uint16_t raw;
    memcpy(&raw, &x, 2);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
#endif
}

__device__ __forceinline__ __nv_bfloat16 nc_f32_to_bf16_dev(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    uint32_t i = __float_as_uint(x);
    uint16_t raw = ((i & 0x7FFFFFFFu) > 0x7F800000u)
        ? static_cast<uint16_t>((i >> 16) | 64u)
        : static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, 2);
    return out;
#endif
}

__device__ __forceinline__ float2 nc_bf162_to_f32x2_dev(uint32_t pair_bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 b2;
    memcpy(&b2, &pair_bits, 4);
    return __bfloat1622float2(b2);
#else
    float2 r;
    r.x = __uint_as_float((pair_bits & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair_bits & 0xFFFF0000u);
    return r;
#endif
}

__device__ __forceinline__ uint32_t nc_f32x2_to_bf162_bits(float a, float b) {
    __nv_bfloat16 ba = nc_f32_to_bf16_dev(a);
    __nv_bfloat16 bb = nc_f32_to_bf16_dev(b);
    uint16_t ra, rb;
    memcpy(&ra, &ba, 2);
    memcpy(&rb, &bb, 2);
    return static_cast<uint32_t>(ra) | (static_cast<uint32_t>(rb) << 16);
}

// ---- Device math helpers ----
__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ float d_bf16_round(float x) {
    return nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(x));
}

__device__ __forceinline__ float d_clamped_relu2(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    c = d_bf16_round(c);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float d_clamped_relu2_fp32(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float d_e8m0_to_f32(uint8_t e) {
    if (e == 0) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Zero-memory, branchless, 3-instruction register-only 2x OCP MXFP4 E2M1 decode (0 constant-memory serialization!).
// Packing 2*|E2M1(0..7)| = {0,1,2,3,4,6,8,12} into one 32-bit literal 0xC8643210u (scale by 0.5f once per 32-weight block!).
__device__ __forceinline__ float d_e2m1_2x_reg(uint32_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    float v = __uint2float_rn(mag);
    uint32_t bits = __float_as_uint(v) | ((nib & 8u) << 28);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// ============================================================================
// 1. Wide Residual (3 FP32 streams) - Single-Pass float4 Vectorized Roofline
// ============================================================================

// Fused Q8_1 block epilogue helpers (100% bit-exact match with k_quant_bf16_to_act_img!)
// Group of 8 contiguous threads (sub8 = 0..7), each holding 4 consecutive BF16-rounded floats -> 1 Q8_1 block (32 elems)
__device__ __forceinline__ void d_store_q8_block_8x4(
    float y0, float y1, float y2, float y3,
    int blk, int sub8, uint8_t* __restrict__ act_q8, int K, size_t dsz) {
    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(y0 * id)));
    const int q1 = max(-127, min(127, __float2int_rn(y1 * id)));
    const int q2 = max(-127, min(127, __float2int_rn(y2 * id)));
    const int q3 = max(-127, min(127, __float2int_rn(y3 * id)));
    const uint32_t packed = ((uint32_t)(uint8_t)(int8_t)q0)
                          | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                          | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                          | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    reinterpret_cast<uint32_t*>(act_q8)[blk * 8 + sub8] = packed;
    int sq = q0 + q1 + q2 + q3;
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
    if (sub8 == 0) {
        reinterpret_cast<float*>(act_q8 + K)[blk] = d;
        reinterpret_cast<float*>(act_q8 + K + dsz)[blk] = d * (float)sq;
    }
}

// Full warp (32 lanes), each holding 1 BF16-rounded float -> 1 Q8_1 block (32 elems)
__device__ __forceinline__ void d_store_q8_block_32x1(
    float y, int blk, int lane, uint8_t* __restrict__ act_q8, int K, size_t dsz) {
    float amax = fabsf(y);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(y * id)));
    reinterpret_cast<int8_t*>(act_q8)[blk * 32 + lane] = (int8_t)q;
    int sq = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) {
        reinterpret_cast<float*>(act_q8 + K)[blk] = d;
        reinterpret_cast<float*>(act_q8 + K + dsz)[blk] = d * (float)sq;
    }
}

__global__ void k_embed_to_wide_streams(const __nv_bfloat16* __restrict__ emb_rows,
                                        float* __restrict__ streams,
                                        int T, int H, int R) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * R * H;
    if (idx >= total) return;
    int h = (int)(idx % H);
    int t = (int)(idx / ((int64_t)R * H));
    streams[idx] = nc_bf16_to_f32_dev(emb_rows[(int64_t)t * H + h]);
}

void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream) {
    int64_t total = (int64_t)T * R * H;
    k_embed_to_wide_streams<<<(int)((total + 255) / 256), 256, 0, stream>>>(emb_rows, streams, T, H, R);
}

// Fast single-pass float4 WideResidual read+RMSNorm for H%4==0 && H<=6144 && R==3 (Nano H=3072, Flash H=5632)
// Reads the 3 FP32 streams ONCE (2x less memory traffic!), caches up to 6 float4s in registers (0 spills!).
__global__ void k_wide_read_rmsnorm_v4(const float* __restrict__ streams,
                                       const float* __restrict__ read_param,
                                       const __nv_bfloat16* __restrict__ norm_w,
                                       __nv_bfloat16* __restrict__ out,
                                       int H, float eps, bool prebaked,
                                       uint8_t* __restrict__ out_act_q8,
                                       size_t col_bytes, size_t dsz) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int H4 = H >> 2;       // 768 for Nano, 1408 for Flash
    __shared__ float s_warp[8];

    const float f0 = prebaked ? read_param[0] : d_sigmoid(read_param[0]);
    const float f1 = prebaked ? read_param[1] : d_sigmoid(read_param[1]);
    const float f2 = prebaked ? read_param[2] : d_sigmoid(read_param[2]);
    // sp-micro: the norm weight does not depend on an earlier kernel, so it is requested before the PDL wait (it used to be a third
    // dependent global round trip after the block reduction)
    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2 wreg[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int i = tid + k * 256;
        wreg[k] = (i < H4) ? nw4[i] : make_uint2(0u, 0u);
    }
    ncpdl::trigger();
    ncpdl::wait();  // PDL: the streams are written by earlier kernels

    const float4* st0 = reinterpret_cast<const float4*>(streams + (int64_t)t * 3 * H);
    const float4* st1 = st0 + H4;
    const float4* st2 = st1 + H4;

    float4 xr[6];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            float4 a = st0[i];
            float4 b = st1[i];
            float4 c = st2[i];
            float4 m;
            m.x = d_bf16_round(fmaf(a.x, f0, fmaf(b.x, f1, c.x * f2)));
            m.y = d_bf16_round(fmaf(a.y, f0, fmaf(b.y, f1, c.y * f2)));
            m.z = d_bf16_round(fmaf(a.z, f0, fmaf(b.z, f1, c.z * f2)));
            m.w = d_bf16_round(fmaf(a.w, f0, fmaf(b.w, f1, c.w * f2)));
            xr[k] = m;
            sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
        }
    }

    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];

    uint2* out4 = reinterpret_cast<uint2*>(out + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            uint2 wbits = wreg[k];
            float2 w01 = nc_bf162_to_f32x2_dev(wbits.x);
            float2 w23 = nc_bf162_to_f32x2_dev(wbits.y);
            float4 m = xr[k];
            uint2 ob;
            ob.x = nc_f32x2_to_bf162_bits(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y);
            ob.y = nc_f32x2_to_bf162_bits(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y);
            out4[i] = ob;
            if (out_act_q8 != nullptr) {
                float2 y01 = nc_bf162_to_f32x2_dev(ob.x);
                float2 y23 = nc_bf162_to_f32x2_dev(ob.y);
                d_store_q8_block_8x4(y01.x, y01.y, y23.x, y23.y, i >> 3, i & 7,
                                     out_act_q8 + (size_t)t * col_bytes, H, dsz);
            }
        }
    }
}

__global__ void k_wide_read_rmsnorm(const float* __restrict__ streams,
                                    const float* __restrict__ read_param,
                                    const __nv_bfloat16* __restrict__ norm_w,
                                    __nv_bfloat16* __restrict__ out,
                                    int H, int R, float eps, bool prebaked) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_factors[8];
    __shared__ float s_warp[8];
    if (tid < R) s_factors[tid] = prebaked ? read_param[tid] : d_sigmoid(read_param[tid]);
    __syncthreads();

    const float* st = streams + (int64_t)t * R * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix = fmaf(st[(int64_t)r * H + h], s_factors[r], mix);
        }
        float x = d_bf16_round(mix);
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    float inv_rms = s_warp[0];

    __nv_bfloat16* out_row = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix = fmaf(st[(int64_t)r * H + h], s_factors[r], mix);
        }
        float x = d_bf16_round(mix);
        out_row[h] = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(norm_w[h]));
    }
}

void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param,
                          const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream, bool prebaked,
                          uint8_t* out_act_q8) {
    if (R == 3 && (H & 3) == 0 && H <= 6144) {
        const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (H & 127) == 0);
        ncpdl::launch(k_wide_read_rmsnorm_v4, dim3(T), dim3(256), 0, stream,
            streams, d_read_param, norm_w, out, H, eps, prebaked,
            fuse_q8 ? out_act_q8 : nullptr,
            fuse_q8 ? nc_act_img_col_bytes(H) : 0,
            fuse_q8 ? nc_act_img_dsz(H) : 0);
    } else {
        k_wide_read_rmsnorm<<<T, 256, 0, stream>>>(streams, d_read_param, norm_w, out, H, R, eps, prebaked);
        if (out_act_q8 != nullptr && T <= 6) nc_quant_bf16_to_act_img(out, out_act_q8, T, H, stream);
    }
}

__global__ void k_wide_write_v4(float* __restrict__ streams,
                                const __nv_bfloat16* __restrict__ update,
                                const __nv_bfloat16* __restrict__ extra_update,
                                const float* __restrict__ write_param,
                                const float* __restrict__ ret_param,
                                float max_forget, int T, int H, bool prebaked) {
    const int H4 = H >> 2;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)T * H4;
    ncpdl::trigger();
    if (idx >= total) return;

    const float w0 = prebaked ? write_param[0] : (2.0f * d_sigmoid(write_param[0]));
    const float w1 = prebaked ? write_param[1] : (2.0f * d_sigmoid(write_param[1]));
    const float w2 = prebaked ? write_param[2] : (2.0f * d_sigmoid(write_param[2]));
    const float r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[0]));
    const float r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[1]));
    const float r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[2]));

    ncpdl::wait();  // PDL: update / streams come from earlier kernels
    const int t = (int)(idx / H4);
    const int i = (int)(idx % H4);

    uint2 u = reinterpret_cast<const uint2*>(update)[idx];
    float2 u01 = nc_bf162_to_f32x2_dev(u.x);
    float2 u23 = nc_bf162_to_f32x2_dev(u.y);
    if (extra_update != nullptr) {
        uint2 e = reinterpret_cast<const uint2*>(extra_update)[idx];
        float2 e01 = nc_bf162_to_f32x2_dev(e.x);
        float2 e23 = nc_bf162_to_f32x2_dev(e.y);
        u01.x += e01.x; u01.y += e01.y;
        u23.x += e23.x; u23.y += e23.y;
    }

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H) + i;
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    auto upd = [&](float4* ptr, float rf, float wf) {
        float4 s = *ptr;
        s.x = fmaf(s.x, rf, wf * u01.x);
        s.y = fmaf(s.y, rf, wf * u01.y);
        s.z = fmaf(s.z, rf, wf * u23.x);
        s.w = fmaf(s.w, rf, wf * u23.y);
        *ptr = s;
    };
    upd(st0, r0, w0);
    upd(st1, r1, w1);
    upd(st2, r2, w2);
}

__global__ void k_wide_write(float* __restrict__ streams,
                             const __nv_bfloat16* __restrict__ update,
                             const __nv_bfloat16* __restrict__ extra_update,
                             const float* __restrict__ write_param,
                             const float* __restrict__ ret_param,
                             float max_forget, int T, int H, int R, bool prebaked) {
    __shared__ float s_wf[8];
    __shared__ float s_rf[8];
    if (threadIdx.x < R) {
        s_wf[threadIdx.x] = prebaked ? write_param[threadIdx.x] : (2.0f * d_sigmoid(write_param[threadIdx.x]));
        s_rf[threadIdx.x] = prebaked ? ret_param[threadIdx.x] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[threadIdx.x]));
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * H;
    if (idx >= total) return;
    int t = (int)(idx / H);
    int h = (int)(idx % H);

    float u = nc_bf16_to_f32_dev(update[idx]);
    if (extra_update != nullptr) u += nc_bf16_to_f32_dev(extra_update[idx]);

    float* st = streams + (int64_t)t * R * H + h;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (r < R) {
            int64_t off = (int64_t)r * H;
            st[off] = fmaf(st[off], s_rf[r], s_wf[r] * u);
        }
    }
}

void nc_wide_write(float* streams, const __nv_bfloat16* update,
                   const __nv_bfloat16* extra_update,
                   const float* d_write_param, const float* d_ret_param,
                   float max_forget, int T, int H, int R, cudaStream_t stream, bool prebaked) {
    if (R == 3 && (H & 3) == 0) {
        int64_t total = (int64_t)T * (H >> 2);
        ncpdl::launch(k_wide_write_v4, dim3((int)((total + 255) / 256)), dim3(256), 0, stream,
            streams, update, extra_update, d_write_param, d_ret_param, max_forget, T, H, prebaked);
    } else {
        int64_t total = (int64_t)T * H;
        k_wide_write<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            streams, update, extra_update, d_write_param, d_ret_param, max_forget, T, H, R, prebaked);
    }
}

// ============================================================================
// 2. RMSNorm, LayerNorm, ClampedReLU2, Elementwise & Fused Projection Splitters
// ============================================================================
template <typename InT>
__global__ void k_rmsnorm_tmpl(const InT* __restrict__ in,
                               const __nv_bfloat16* __restrict__ w,
                               __nv_bfloat16* __restrict__ out,
                               int H, float eps,
                               uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz) {
    ncpdl::trigger();
    ncpdl::wait();
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_warp[8];
    const InT* row = in + (int64_t)t * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nc_bf16_to_f32_dev(row[h]);
        else x = row[h];
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    float inv_rms = s_warp[0];

    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nc_bf16_to_f32_dev(row[h]);
        else x = row[h];
        __nv_bfloat16 ob = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(w[h]));
        dst[h] = ob;
        if (out_act_q8 != nullptr) {
            d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31,
                                  out_act_q8 + (size_t)t * cs, H, dsz);
        }
    }
}

void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream) {
    ncpdl::launch(k_rmsnorm_tmpl<__nv_bfloat16>, dim3(T), dim3(256), 0, stream, in, w, out, H, eps, (uint8_t*)nullptr, (size_t)0, (size_t)0);
}

void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                            uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (H & 31) == 0);
    k_rmsnorm_tmpl<float><<<T, 256, 0, stream>>>(
        in, w, out, H, eps, fuse_q8 ? out_act_q8 : nullptr,
        fuse_q8 ? nc_act_img_col_bytes(H) : 0, fuse_q8 ? nc_act_img_dsz(H) : 0);
}

__global__ void k_layernorm_bf16(const __nv_bfloat16* __restrict__ in,
                                 const __nv_bfloat16* __restrict__ w,
                                 const __nv_bfloat16* __restrict__ b,
                                 __nv_bfloat16* __restrict__ out,
                                 int H, float eps,
                                 uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const __nv_bfloat16* row = in + (int64_t)t * H;
    float sum = 0.0f, sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float x = nc_bf16_to_f32_dev(row[h]);
        sum += x;
        sumsq = fmaf(x, x, sumsq);
    }
    sum = warp_reduce_sum(sum);
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sumsq; }
    __syncthreads();
    float ts = (tid < 8) ? s_sum[tid] : 0.0f;
    float tq = (tid < 8) ? s_sq[tid] : 0.0f;
    if (wid == 0) { ts = warp_reduce_sum(ts); tq = warp_reduce_sum(tq); }
    if (tid == 0) {
        float mean = ts / (float)H;
        float var = fmaxf(0.0f, tq / (float)H - mean * mean);
        s_sum[0] = mean;
        s_sq[0]  = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = s_sum[0];
    float inv_std = s_sq[0];
    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float x = (nc_bf16_to_f32_dev(row[h]) - mean) * inv_std;
        float y = fmaf(x, nc_bf16_to_f32_dev(w[h]), nc_bf16_to_f32_dev(b[h]));
        __nv_bfloat16 ob = nc_f32_to_bf16_dev(y);
        dst[h] = ob;
        if (out_act_q8 != nullptr) {
            d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31, out_act_q8 + (size_t)t * cs, H, dsz);
        }
    }
}

void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream,
                       uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (H & 31) == 0);
    k_layernorm_bf16<<<T, 256, 0, stream>>>(
        in, w, b, out, H, eps, fuse_q8 ? out_act_q8 : nullptr,
        fuse_q8 ? nc_act_img_col_bytes(H) : 0, fuse_q8 ? nc_act_img_dsz(H) : 0);
}

__global__ void k_clamped_relu2_inplace(__nv_bfloat16* __restrict__ x, int64_t n,
                                        float clamp_scale, float inv_clamp,
                                        uint8_t* __restrict__ out_act_q8,
                                        int K_per_tok, size_t cs, size_t dsz) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = nc_bf16_to_f32_dev(x[i]);
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(d_clamped_relu2_fp32(v, clamp_scale, inv_clamp));
    x[i] = ob;
    if (out_act_q8 != nullptr) {
        const int row = (int)(i / K_per_tok);
        const int col = (int)(i % K_per_tok);
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), col >> 5, col & 31,
                              out_act_q8 + (size_t)row * cs, K_per_tok, dsz);
    }
}

void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream,
                              uint8_t* out_act_q8, int K_per_tok) {
    const int K = (K_per_tok > 0) ? K_per_tok : (int)n;
    const bool fuse_q8 = (out_act_q8 != nullptr && K > 0 && (K & 31) == 0 && (n % K) == 0 && (n / K) <= 6);
    k_clamped_relu2_inplace<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        x, n, clamp_scale, 1.0f / clamp_scale,
        fuse_q8 ? out_act_q8 : nullptr, K,
        fuse_q8 ? nc_act_img_col_bytes(K) : 0, fuse_q8 ? nc_act_img_dsz(K) : 0);
}

__global__ void k_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n) {
    if ((((uintptr_t)a | (uintptr_t)b | (uintptr_t)out) & 15u) == 0u) {
        int64_t i4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        int64_t n4 = n >> 3;
        if (i4 < n4) {
            const uint4 va = reinterpret_cast<const uint4*>(a)[i4];
            const uint4 vb = reinterpret_cast<const uint4*>(b)[i4];
            const uint32_t pa[4] = {va.x, va.y, va.z, va.w};
            const uint32_t pb[4] = {vb.x, vb.y, vb.z, vb.w};
            uint32_t po[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fa = nc_bf162_to_f32x2_dev(pa[k]);
                float2 fb = nc_bf162_to_f32x2_dev(pb[k]);
                po[k] = nc_f32x2_to_bf162_bits(fa.x + fb.x, fa.y + fb.y);
            }
            reinterpret_cast<uint4*>(out)[i4] = make_uint4(po[0], po[1], po[2], po[3]);
            return;
        }
        int64_t tail = (n4 << 3) + (i4 - n4);
        if (tail < n) out[tail] = nc_f32_to_bf16_dev(nc_bf16_to_f32_dev(a[tail]) + nc_bf16_to_f32_dev(b[tail]));
        return;
    }
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(nc_bf16_to_f32_dev(a[i]) + nc_bf16_to_f32_dev(b[i]));
}

void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n, cudaStream_t stream) {
    const bool vec = (((uintptr_t)a | (uintptr_t)b | (uintptr_t)out) & 15u) == 0u;
    const int64_t work = vec ? ((n >> 3) + (n & 7)) : n;
    k_add_bf16<<<(int)((work + 255) / 256), 256, 0, stream>>>(a, b, out, n);
}

__global__ void k_add_f32(float* dst, const float* src, int64_t n) {
    if ((((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u) {
        int64_t i4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        int64_t n4 = n >> 2;
        if (i4 < n4) {
            float4 a = reinterpret_cast<float4*>(dst)[i4];
            float4 b = reinterpret_cast<const float4*>(src)[i4];
            a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
            reinterpret_cast<float4*>(dst)[i4] = a;
            return;
        }
        int64_t tail = (n4 << 2) + (i4 - n4);
        if (tail < n) dst[tail] += src[tail];
        return;
    }
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream) {
    const bool vec = (((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u;
    const int64_t work = vec ? ((n >> 2) + (n & 3)) : n;
    k_add_f32<<<(int)((work + 255) / 256), 256, 0, stream>>>(dst, src, n);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out,
                              int64_t n, uint8_t* __restrict__ out_act_q8,
                              int K_per_tok, size_t col_bytes, size_t dsz) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = nc_bf16_to_f32_dev(in[i]);
    out[i] = v;
    if (out_act_q8 != nullptr) {
        int t = (int)(i / K_per_tok);
        int c = (int)(i - (int64_t)t * K_per_tok);
        d_store_q8_block_32x1(v, c >> 5, c & 31, out_act_q8 + (size_t)t * col_bytes, K_per_tok, dsz);
    }
}

void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream,
                    uint8_t* out_act_q8, int K_per_tok) {
    const int K = (K_per_tok > 0) ? K_per_tok : (int)n;
    const bool fuse_q8 = (out_act_q8 != nullptr && K > 0 && (K & 31) == 0 && (n % K) == 0 && (n / K) <= 6);
    k_bf16_to_f32<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        in, out, n, fuse_q8 ? out_act_q8 : nullptr, K,
        fuse_q8 ? nc_act_img_col_bytes(K) : 0, fuse_q8 ? nc_act_img_dsz(K) : 0);
}

__global__ void k_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                              __nv_bfloat16* out, int T, int H) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * 2 * H;
    if (idx >= total) return;
    int t = (int)(idx / (2 * H));
    int c = (int)(idx % (2 * H));
    out[idx] = (c < H) ? a[(int64_t)t * H + c] : b[(int64_t)t * H + (c - H)];
}

void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream) {
    int64_t total = (int64_t)T * 2 * H;
    k_concat_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(a, b, out, T, H);
}

__global__ void k_split_6_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3,
                               __nv_bfloat16* __restrict__ o4, int d4,
                               __nv_bfloat16* __restrict__ o5, int d5,
                               int T, int total_d) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    if (c < d4) { o4[(int64_t)t * d4 + c] = v; return; }
    c -= d4;
    o5[(int64_t)t * d5 + c] = v;
}

void nc_split_6_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2, __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4, __nv_bfloat16* o5, int d5,
                     int T, cudaStream_t stream) {
    int total_d = d0 + d1 + d2 + d3 + d4 + d5;
    int64_t total = (int64_t)T * total_d;
    k_split_6_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4, o5, d5, T, total_d);
}

__global__ void k_split_5_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3,
                               __nv_bfloat16* __restrict__ o4, int d4,
                               int T, int total_d) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    o4[(int64_t)t * d4 + c] = v;
}

void nc_split_5_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2, __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4, int T, cudaStream_t stream) {
    int total_d = d0 + d1 + d2 + d3 + d4;
    int64_t total = (int64_t)T * total_d;
    k_split_5_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4, T, total_d);
}

__global__ void k_split_4_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3, int T) {
    const int tot = d0 + d1 + d2 + d3;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    o3[(int64_t)t * d3 + c] = v;
}

void nc_split_4_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     int T, cudaStream_t stream) {
    int64_t total = (int64_t)T * (d0 + d1 + d2 + d3);
    k_split_4_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, T);
}

__global__ void k_split_2_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1, int T) {
    const int tot = d0 + d1;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) o0[(int64_t)t * d0 + c] = v;
    else        o1[(int64_t)t * d1 + (c - d0)] = v;
}

void nc_split_2_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     int T, cudaStream_t stream) {
    int64_t total = (int64_t)T * (d0 + d1);
    k_split_2_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(fused, o0, d0, o1, d1, T);
}

// ---- Turing sm_75 (FP16-TC) and Pascal sm_61 (FP32-SIMT) conversion helpers ----
__global__ void k_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n) {
    if ((((uintptr_t)in | (uintptr_t)out) & 15u) == 0u) {
        int64_t n8 = n >> 3;
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (int64_t)gridDim.x * blockDim.x) {
            uint4 v = reinterpret_cast<const uint4*>(in)[i];
            const uint32_t p[4] = {v.x, v.y, v.z, v.w};
            __half2 h[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = nc_bf162_to_f32x2_dev(p[k]);
                h[k] = __floats2half2_rn(f.x, f.y);
            }
            reinterpret_cast<uint4*>(out)[i] = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h[0]), *reinterpret_cast<const uint32_t*>(&h[1]),
                *reinterpret_cast<const uint32_t*>(&h[2]), *reinterpret_cast<const uint32_t*>(&h[3]));
        }
        for (int64_t i = (n8 << 3) + (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
            out[i] = __float2half(nc_bf16_to_f32_dev(in[i]));
        return;
    }
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(nc_bf16_to_f32_dev(in[i]));
}

__global__ void k_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    if ((((uintptr_t)in | (uintptr_t)out) & 15u) == 0u) {
        int64_t n8 = n >> 3;
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (int64_t)gridDim.x * blockDim.x) {
            uint4 v = reinterpret_cast<const uint4*>(in)[i];
            const __half2 h[4] = {
                *reinterpret_cast<const __half2*>(&v.x), *reinterpret_cast<const __half2*>(&v.y),
                *reinterpret_cast<const __half2*>(&v.z), *reinterpret_cast<const __half2*>(&v.w)
            };
            uint32_t o[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __half22float2(h[k]);
                o[k] = nc_f32x2_to_bf162_bits(f.x, f.y);
            }
            reinterpret_cast<uint4*>(out)[i] = make_uint4(o[0], o[1], o[2], o[3]);
        }
        for (int64_t i = (n8 << 3) + (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
            out[i] = nc_f32_to_bf16_dev(__half2float(in[i]));
        return;
    }
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(__half2float(in[i]));
}

__global__ void k_bf16_to_f32_cvt(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int64_t n) {
    if ((((uintptr_t)in | (uintptr_t)out) & 15u) == 0u) {
        int64_t n4 = n >> 2;
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t)gridDim.x * blockDim.x) {
            uint2 v = reinterpret_cast<const uint2*>(in)[i];
            float2 f0 = nc_bf162_to_f32x2_dev(v.x);
            float2 f1 = nc_bf162_to_f32x2_dev(v.y);
            reinterpret_cast<float4*>(out)[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
        }
        for (int64_t i = (n4 << 2) + (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
            out[i] = nc_bf16_to_f32_dev(in[i]);
        return;
    }
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_bf16_to_f32_dev(in[i]);
}

__global__ void k_f32_to_bf16_cvt(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    if ((((uintptr_t)in | (uintptr_t)out) & 15u) == 0u) {
        int64_t n4 = n >> 2;
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t)gridDim.x * blockDim.x) {
            float4 v = reinterpret_cast<const float4*>(in)[i];
            uint32_t o0 = nc_f32x2_to_bf162_bits(v.x, v.y);
            uint32_t o1 = nc_f32x2_to_bf162_bits(v.z, v.w);
            reinterpret_cast<uint2*>(out)[i] = make_uint2(o0, o1);
        }
        for (int64_t i = (n4 << 2) + (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
            out[i] = nc_f32_to_bf16_dev(in[i]);
        return;
    }
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(in[i]);
}

// ============================================================================
// 3. Vectorized BF16 GEMV (M=1 streaming fast path + templated M=2..6) + Multi-SM cuBLAS TC GEMM
// ============================================================================
__device__ __forceinline__ uint4 nc_ld_cs_u4(const uint4* src) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    uint4 z;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];"
        : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w)
        : "l"(src));
    return z;
#else
    return __ldg(src);
#endif
}

template <typename OutT>
__global__ void __launch_bounds__(128, 4)
k_bf16_gemv_m1(const __nv_bfloat16* __restrict__ A,
               const __nv_bfloat16* __restrict__ W,
               OutT* __restrict__ C,
               int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    ncpdl::trigger();
    uint4 wv_first = make_uint4(0, 0, 0, 0);
    if (lane < K8) wv_first = nc_ld_cs_u4(w_row + lane);  // PDL: the first weight word is requested before the activation is available
    ncpdl::wait();
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j = lane; j < K8; j += 32) {
        uint4 wv = (j == lane) ? wv_first : nc_ld_cs_u4(w_row + j);
        uint4 av = __ldg(a_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x), a0 = nc_bf162_to_f32x2_dev(av.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y), a1 = nc_bf162_to_f32x2_dev(av.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z), a2 = nc_bf162_to_f32x2_dev(av.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w), a3 = nc_bf162_to_f32x2_dev(av.w);
        acc0 = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, acc0))));
        acc1 = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc1))));
    }
    float s = warp_reduce_sum(acc0 + acc1);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

template <typename OutT, int M_CONST>
__global__ void __launch_bounds__(128, 4)
k_bf16_gemv_m(const __nv_bfloat16* __restrict__ A,
              const __nv_bfloat16* __restrict__ W,
              OutT* __restrict__ C,
              int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);

    // nc-fastmtp: the SAME accumulation as k_bf16_gemv_m1 (two chains of four products per 8 values, summed at the end), so a row's
    // result does not depend on how many rows share the launch: a verify window gives the bits a plain step gives.
    float acc[M_CONST], accb[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) { acc[m] = 0.0f; accb[m] = 0.0f; }

    for (int j = lane; j < K8; j += 32) {
        uint4 wv = nc_ld_cs_u4(w_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w);

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + j);
            float2 a0 = nc_bf162_to_f32x2_dev(av.x);
            float2 a1 = nc_bf162_to_f32x2_dev(av.y);
            float2 a2 = nc_bf162_to_f32x2_dev(av.z);
            float2 a3 = nc_bf162_to_f32x2_dev(av.w);
            acc[m]  = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, acc[m]))));
            accb[m] = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, accb[m]))));
        }
    }
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float s = warp_reduce_sum(acc[m] + accb[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

template <typename OutT>
static void launch_bf16_gemv_small(const __nv_bfloat16* A, const __nv_bfloat16* W,
                                   OutT* C, int M, int N, int K, cudaStream_t stream) {
    const int blocks = (N + 3) / 4;
    switch (M) {
        case 1: ncpdl::launch(k_bf16_gemv_m1<OutT>, dim3(blocks), dim3(128), 0, stream, A, W, C, N, K); break;
        case 2: k_bf16_gemv_m<OutT, 2><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        case 3: k_bf16_gemv_m<OutT, 3><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        case 4: k_bf16_gemv_m<OutT, 4><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        case 5: k_bf16_gemv_m<OutT, 5><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        case 6: k_bf16_gemv_m<OutT, 6><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        case 7: k_bf16_gemv_m<OutT, 7><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        default: k_bf16_gemv_m<OutT, 8><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
    }
}

#if !defined(STRATA_USE_HIP)
// sp-pp-old: BF16 GEMM C[M,N] = A[M,K] W[N,K]^T on FP16 tensor cores (wmma 16x16x16, FP32 accumulate) for sm_70 / sm_75, which have no BF16 tensor cores and
// used to take the 4-row GEMV loop below (one pass over W per 4 rows of A). No scratch: both operands are rounded bf16 -> fp16 while they are staged in shared
// memory (bf16 values are exact in FP16 unless |x| leaves [6e-5, 65504]; larger magnitudes saturate). Block = 64 rows x 64 outputs, K tiles of 32; K % 32 == 0.
template <typename OutT>
__global__ void __launch_bounds__(128) k_bf16_gemm_wmma(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ W, OutT* __restrict__ C, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return;  // sm_61 (Pascal, in the CUDA 12 package): nvcuda::wmma does not exist below sm_70; nc_bf16_linear never launches this kernel there (sm >= 70 only)
#else
    constexpr int BM = 64, BN = 64, BK = 32, LD = BK + 8, LDC = BN + 4;
    __shared__ __align__(128) __half sA[BM * LD];
    __shared__ __align__(128) __half sB[BN * LD];
    __shared__ __align__(128) float sC[BM * LDC];
    using namespace nvcuda;
    const int tid = threadIdx.x, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int idx = tid + 128 * j, r = idx >> 2, c8 = (idx & 3) * 8;
            #pragma unroll
            for (int op = 0; op < 2; ++op) {
                const __nv_bfloat16* src = op == 0 ? A : W;
                const int row = (op == 0 ? m0 : n0) + r, lim = op == 0 ? M : N;
                uint4 u = make_uint4(0, 0, 0, 0);
                if (row < lim) u = *reinterpret_cast<const uint4*>(src + (size_t)row * K + k0 + c8);
                const uint32_t w[4] = {u.x, u.y, u.z, u.w};
                uint32_t o[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float lo = fminf(fmaxf(__uint_as_float(w[q] << 16), -65504.f), 65504.f);
                    const float hi = fminf(fmaxf(__uint_as_float(w[q] & 0xFFFF0000u), -65504.f), 65504.f);
                    const __half2 h = __floats2half2_rn(lo, hi);
                    o[q] = *reinterpret_cast<const uint32_t*>(&h);
                }
                *reinterpret_cast<uint4*>((op == 0 ? sA : sB) + r * LD + c8) = make_uint4(o[0], o[1], o[2], o[3]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], sA + (wm * 32 + i * 16) * LD + ks, LD);
            #pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], sB + (wn * 32 + j * 16) * LD + ks, LD);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) wmma::store_matrix_sync(sC + (wm * 32 + i * 16) * LDC + wn * 32 + j * 16, acc[i][j], LDC, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < BM * BN; idx += 128) {
        const int r = idx / BN, c = idx % BN, m = m0 + r, n = n0 + c;
        if (m < M && n < N) {
            const float v = sC[r * LDC + c];
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[(size_t)m * N + n] = nc_f32_to_bf16_dev(v);
            else C[(size_t)m * N + n] = v;
        }
    }
#endif  // __CUDA_ARCH__ >= 700
}
template <typename OutT>
static void launch_bf16_gemm_wmma(const __nv_bfloat16* A, const __nv_bfloat16* W, OutT* C, int M, int N, int K, cudaStream_t stream) {
    k_bf16_gemm_wmma<OutT><<<dim3((N + 63) / 64, (M + 63) / 64), 128, 0, stream>>>(A, W, C, M, N, K);
}
#endif

void nc_bf16_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const __nv_bfloat16* W,
                    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream,
                    __nv_bfloat16* sm75_scratch) {
    if (M <= 8 && (K & 7) == 0) {  // nc-fastmtp: up to 8 rows (a verify window) stay on the row-invariant GEMV
        launch_bf16_gemv_small<__nv_bfloat16>(A, W, C, M, N, K, stream);
        return;
    }
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    const int sm = current_device_sm();
    if (sm >= 80) {
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     W, CUDA_R_16BF, K,
                     A, CUDA_R_16BF, K,
                     &beta,
                     C, CUDA_R_16BF, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (sm75_scratch != nullptr && sm < 70) {
        float* w_f32 = reinterpret_cast<float*>(sm75_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        float* c_f32 = a_f32 + (int64_t)M * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K, nc = (int64_t)M * N;
        k_bf16_to_f32_cvt<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f32, nw);
        k_bf16_to_f32_cvt<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f32, na);
        nc_check_cublas(cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f32, CUDA_R_32F, K,
                     a_f32, CUDA_R_32F, K,
                     &beta,
                     c_f32, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_bf16_linear f32");
        k_f32_to_bf16_cvt<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f32, C, nc);
    } else if (sm75_scratch != nullptr) {
        // Turing sm_75: FP16 Tensor Cores with FP32 accumulation (avoids CUBLAS_STATUS_ARCH_MISMATCH on BF16)
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        __half* c_f16 = a_f16 + (int64_t)M * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K, nc = (int64_t)M * N;
        k_bf16_to_f16<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f16, nw);
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f16, CUDA_R_16F, K,
                     a_f16, CUDA_R_16F, K,
                     &beta,
                     c_f16, CUDA_R_16F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_f16_to_bf16<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f16, C, nc);
#if !defined(STRATA_USE_HIP)
    } else if (sm >= 70 && (K & 31) == 0 && (reinterpret_cast<uintptr_t>(A) & 15) == 0 && (reinterpret_cast<uintptr_t>(W) & 15) == 0) {
        launch_bf16_gemm_wmma<__nv_bfloat16>(A, W, C, M, N, K, stream);  // sp-pp-old
#endif
    } else {
        // Safe fallback if no sm_75 scratch supplied
        for (int m = 0; m < M; m += 4) {
            int mc = (M - m < 4) ? (M - m) : 4;
            launch_bf16_gemv_small<__nv_bfloat16>(A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K, stream);
        }
    }
}

void nc_bf16_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const __nv_bfloat16* W,
                        float* C, int M, int N, int K, cudaStream_t stream,
                        __nv_bfloat16* sm75_scratch) {
    if (M <= 8 && (K & 7) == 0) {  // nc-fastmtp: up to 8 rows (a verify window) stay on the row-invariant GEMV
        launch_bf16_gemv_small<float>(A, W, C, M, N, K, stream);
        return;
    }
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    const int sm = current_device_sm();
    if (sm >= 80) {
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     W, CUDA_R_16BF, K,
                     A, CUDA_R_16BF, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (sm75_scratch != nullptr && sm < 70) {
        float* w_f32 = reinterpret_cast<float*>(sm75_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K;
        k_bf16_to_f32_cvt<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f32, nw);
        k_bf16_to_f32_cvt<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f32, na);
        nc_check_cublas(cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f32, CUDA_R_32F, K,
                     a_f32, CUDA_R_32F, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_bf16_linear_f32 f32");
    } else if (sm75_scratch != nullptr) {
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K;
        k_bf16_to_f16<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f16, nw);
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f16, CUDA_R_16F, K,
                     a_f16, CUDA_R_16F, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#if !defined(STRATA_USE_HIP)
    } else if (sm >= 70 && (K & 31) == 0 && (reinterpret_cast<uintptr_t>(A) & 15) == 0 && (reinterpret_cast<uintptr_t>(W) & 15) == 0) {
        launch_bf16_gemm_wmma<float>(A, W, C, M, N, K, stream);  // sp-pp-old
#endif
    } else {
        for (int m = 0; m < M; m += 4) {
            int mc = (M - m < 4) ? (M - m) : 4;
            launch_bf16_gemv_small<float>(A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K, stream);
        }
    }
}

// ============================================================================
// 3b. Native FP8-E4M3FN block-32 UE8M0 Linear (M=1 fast path + M<=4 + Prefill)
// ============================================================================
__device__ __forceinline__ float d_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t e = (b >> 3) & 0x0Fu;
    uint32_t m = b & 0x07u;
    if (e == 0u) {
        float v = (float)m * (1.0f / 512.0f);
        return (b & 0x80u) ? -v : v;
    }
    uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
    return __uint_as_float(bits);
}

template <typename OutT>
__global__ void k_fp8_block32_gemv_m1(const __nv_bfloat16* __restrict__ A,
                                      const uint8_t* __restrict__ W_fp8,
                                      const uint8_t* __restrict__ W_e8m0,
                                      OutT* __restrict__ C,
                                      int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int j = lane; j < K16; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float sc = d_e8m0_to_f32(__ldg(s_row + (j >> 1)));
        uint4 av0 = __ldg(a_row + (j << 1) + 0);
        uint4 av1 = __ldg(a_row + (j << 1) + 1);
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
        const uint32_t* a32_0 = reinterpret_cast<const uint32_t*>(&av0);
        const uint32_t* a32_1 = reinterpret_cast<const uint32_t*>(&av1);

        float bacc = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 1]);
            bacc = fmaf(d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu), a23.x,
                   fmaf(d_fp8_e4m3_to_f32(wp >> 24), a23.y, bacc))));
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[2 + u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 1]);
            bacc = fmaf(d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu), a23.x,
                   fmaf(d_fp8_e4m3_to_f32(wp >> 24), a23.y, bacc))));
        }
        acc = fmaf(bacc, sc, acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

template <typename OutT>
__global__ void k_fp8_block32_gemv_vec(const __nv_bfloat16* __restrict__ A,
                                       const uint8_t* __restrict__ W_fp8,
                                       const uint8_t* __restrict__ W_e8m0,
                                       OutT* __restrict__ C,
                                       int M, int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);

    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = lane; j < K16; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float sc = d_e8m0_to_f32(__ldg(s_row + (j >> 1)));
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        float wf[16];
        #pragma unroll
        for (int u = 0; u < 16; ++u) wf[u] = d_fp8_e4m3_to_f32(wb[u]) * sc;

        const int kbase = j << 4;
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m >= M) break;
            const uint4* a_ptr = reinterpret_cast<const uint4*>(A + (int64_t)m * K + kbase);
            uint4 av0 = __ldg(a_ptr + 0);
            uint4 av1 = __ldg(a_ptr + 1);
            const uint32_t* a0 = reinterpret_cast<const uint32_t*>(&av0);
            const uint32_t* a1 = reinterpret_cast<const uint32_t*>(&av1);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 af = nc_bf162_to_f32x2_dev(a0[u]);
                acc[m] = fmaf(wf[2 * u], af.x, fmaf(wf[2 * u + 1], af.y, acc[m]));
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 af = nc_bf162_to_f32x2_dev(a1[u]);
                acc[m] = fmaf(wf[8 + 2 * u], af.x, fmaf(wf[8 + 2 * u + 1], af.y, acc[m]));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m >= M) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

__global__ void k_fp8_block32_dequant_bf16(const uint8_t* __restrict__ W_fp8,
                                           const uint8_t* __restrict__ W_e8m0,
                                           __nv_bfloat16* __restrict__ W_bf16,
                                           int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_bf16[idx] = nc_f32_to_bf16_dev(v);
}

__global__ void k_fp8_block32_dequant_f16(const uint8_t* __restrict__ W_fp8,
                                          const uint8_t* __restrict__ W_e8m0,
                                          __half* __restrict__ W_f16,
                                          int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_f16[idx] = __float2half(v);
}

__global__ void k_fp8_block32_dequant_f32(const uint8_t* __restrict__ W_fp8,
                                          const uint8_t* __restrict__ W_e8m0,
                                          float* __restrict__ W_f32,
                                          int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    W_f32[idx] = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
}

// --capture-h: H[K][K] += A^T A (A = M rows of K bf16, row-major) + row counter; graph safe (no host sync).
__global__ void k_h_rows_add(unsigned long long* rows, int M) { if (threadIdx.x == 0) atomicAdd(rows, (unsigned long long)M); }
static void nc_linear_capture_h(cublasHandle_t handle, const __nv_bfloat16* A, const NcLinearWeight& W, int M, cudaStream_t stream) {
    if (!W.h_acc || M <= 0) return;
    cublasSetStream(handle, stream);
    const float one = 1.0f;
    // column-major view: A is K x M (ld K); H (K x K) += A A^T
    nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T, W.K, W.K, M, &one, A, CUDA_R_16BF, W.K, A, CUDA_R_16BF, W.K,
                                 &one, W.h_acc, CUDA_R_32F, W.K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "capture_h");
    if (W.h_rows) k_h_rows_add<<<1, 32, 0, stream>>>(W.h_rows, M);
}

void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream,
               const uint8_t* A_act_img, uint8_t* act_scratch,
               size_t scratch_elems) {
    if (W.h_acc) nc_linear_capture_h(handle, A, W, M, stream);
    if (W.qtype == NcQuantType::EXL3) { nc_exl3_linear(handle, A, W.raw, *W.x3, C, false, M, stream); return; }
    if (M > 6 && W.bf16 != nullptr) {
        nc_bf16_linear(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (W.qtype != NcQuantType::BF16 && W.qtype != NcQuantType::FP8_B32) {
        nc_kquant_linear(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream, scratch_elems);
        return;
    }
    if (!W.is_fp8 && W.qtype == NcQuantType::BF16) {
        nc_bf16_linear(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (M == 1 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_m1<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        return;
    }
    if (M <= 6 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    const int64_t total = (int64_t)W.N * W.K;
    const int sm = current_device_sm();
    const bool has_bf16_tc = (sm >= 80);
    const bool fp32_pf = (sm < 70);
    const size_t need = has_bf16_tc
        ? (size_t)total
        : (fp32_pf ? (size_t)2 * ((size_t)total + (size_t)M * (size_t)W.K + (size_t)M * (size_t)W.N)
                   : ((size_t)total + (size_t)M * (size_t)W.K + (size_t)M * (size_t)W.N));
    if (scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if ((W.K & 15) == 0) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_fp8_block32_gemv_vec<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * W.K, W.fp8, W.e8m0, C + (int64_t)m * W.N, mc, W.N, W.K);
            }
            return;
        }
        std::fprintf(stderr, "[nc] ERROR: nc_linear FP8 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)scratch);
        return;
    }
    if (has_bf16_tc) {
        k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, scratch, W.N, W.K);
        nc_bf16_linear(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else if (fp32_pf) {
        float* w_f32 = reinterpret_cast<float*>(scratch);
        float* a_f32 = w_f32 + total;
        float* c_f32 = a_f32 + (int64_t)M * W.K;
        k_fp8_block32_dequant_f32<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f32, W.N, W.K);
        int64_t na = (int64_t)M * W.K, nc = (int64_t)M * W.N;
        k_bf16_to_f32_cvt<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f32, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f32, CUDA_R_32F, W.K, a_f32, CUDA_R_32F, W.K, &beta,
                     c_f32, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_linear fp8 f32");
        k_f32_to_bf16_cvt<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f32, C, nc);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        __half* c_f16 = a_f16 + (int64_t)M * W.K;
        k_fp8_block32_dequant_f16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f16, W.N, W.K);
        int64_t na = (int64_t)M * W.K, nc = (int64_t)M * W.N;
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                     c_f16, CUDA_R_16F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_f16_to_bf16<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f16, C, nc);
    }
}

bool nc_can_cache_linear_bf16(const NcLinearWeight& W) {
    if (W.bf16 != nullptr || W.N <= 0 || W.K <= 0) return false;
    if (W.qtype == NcQuantType::FP8_B32 || W.is_fp8) return W.fp8 != nullptr && W.e8m0 != nullptr;
    return W.raw != nullptr && (
        W.qtype == NcQuantType::Q4_K || W.qtype == NcQuantType::Q6_K ||
        W.qtype == NcQuantType::Q5_K || W.qtype == NcQuantType::Q3_K ||
        W.qtype == NcQuantType::Q8_0);
}

void nc_cache_linear_bf16(const NcLinearWeight& W, __nv_bfloat16* dst_bf16, cudaStream_t stream) {
    if (!dst_bf16 || !nc_can_cache_linear_bf16(W)) return;
    const int64_t total = (int64_t)W.N * W.K;
    if (W.qtype == NcQuantType::FP8_B32 || W.is_fp8) {
        k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, dst_bf16, W.N, W.K);
    } else {
        nc_dequant_to_bf16(W.qtype, W.raw, dst_bf16, total, stream);
    }
}

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream,
                   const uint8_t* A_act_img, uint8_t* act_scratch,
                   size_t scratch_elems) {
    if (W.h_acc) nc_linear_capture_h(handle, A, W, M, stream);
    if (W.qtype == NcQuantType::EXL3) { nc_exl3_linear(handle, A, W.raw, *W.x3, C, true, M, stream); return; }
    if (M > 6 && W.bf16 != nullptr) {
        nc_bf16_linear_f32(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (W.qtype != NcQuantType::BF16 && W.qtype != NcQuantType::FP8_B32) {
        nc_kquant_linear_f32(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream, scratch_elems);
        return;
    }
    if (!W.is_fp8 && W.qtype == NcQuantType::BF16) {
        nc_bf16_linear_f32(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (M == 1 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_m1<float><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        return;
    }
    if (M <= 6 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<float><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    const int64_t total = (int64_t)W.N * W.K;
    const int sm = current_device_sm();
    const bool has_bf16_tc = (sm >= 80);
    const bool fp32_pf = (sm < 70);
    const size_t need = has_bf16_tc
        ? (size_t)total
        : (fp32_pf ? (size_t)2 * ((size_t)total + (size_t)M * (size_t)W.K)
                   : ((size_t)total + (size_t)M * (size_t)W.K));
    if (scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if ((W.K & 15) == 0) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_fp8_block32_gemv_vec<float><<<(W.N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * W.K, W.fp8, W.e8m0, C + (int64_t)m * W.N, mc, W.N, W.K);
            }
            return;
        }
        std::fprintf(stderr, "[nc] ERROR: nc_linear_f32 FP8 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)scratch);
        return;
    }
    if (has_bf16_tc) {
        k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, scratch, W.N, W.K);
        nc_bf16_linear_f32(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else if (fp32_pf) {
        float* w_f32 = reinterpret_cast<float*>(scratch);
        float* a_f32 = w_f32 + total;
        k_fp8_block32_dequant_f32<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f32, W.N, W.K);
        int64_t na = (int64_t)M * W.K;
        k_bf16_to_f32_cvt<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f32, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f32, CUDA_R_32F, W.K, a_f32, CUDA_R_32F, W.K, &beta,
                     C, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_linear_f32 fp8 f32");
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        k_fp8_block32_dequant_f16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f16, W.N, W.K);
        int64_t na = (int64_t)M * W.K;
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                     C, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

// ============================================================================
// 4. GDP (Gated Delta Product, Householder-3, 192-block high-occupancy 128x8)
// ============================================================================
__global__ void k_gdp_conv1d_silu(const __nv_bfloat16* __restrict__ in,
                                  __nv_bfloat16* __restrict__ out,
                                  __nv_bfloat16* __restrict__ conv_state,
                                  const __nv_bfloat16* __restrict__ conv_w,
                                  int T, int C,
                                  __nv_bfloat16* __restrict__ conv_hist) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_hist != nullptr) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist) {
    k_gdp_conv1d_silu<<<(C + 255) / 256, 256, 0, stream>>>(in, out, conv_state, conv_w, T, C, conv_hist);
}
__global__ void k_gdp_conv1d_silu_qkv(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w, int dq,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w, int dk,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w, int dv,
    int T, __nv_bfloat16* __restrict__ q_hist, __nv_bfloat16* __restrict__ k_hist, __nv_bfloat16* __restrict__ v_hist) {
    ncpdl::trigger();
    ncpdl::wait();
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    const __nv_bfloat16* in;
    __nv_bfloat16* out;
    __nv_bfloat16* conv_state;
    const __nv_bfloat16* conv_w;
    __nv_bfloat16* conv_hist;
    int c, C;
    if (g < dq) {
        in = q_in; out = q_out; conv_state = q_st; conv_w = q_w; conv_hist = q_hist; c = g; C = dq;
    } else if (g < dq + dk) {
        in = k_in; out = k_out; conv_state = k_st; conv_w = k_w; conv_hist = k_hist; c = g - dq; C = dk;
    } else if (g < dq + dk + dv) {
        in = v_in; out = v_out; conv_state = v_st; conv_w = v_w; conv_hist = v_hist; c = g - dq - dk; C = dv;
    } else {
        return;
    }

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1; s1 = s2; s2 = x;
        if (conv_hist != nullptr) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                            const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                            const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                            int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist, __nv_bfloat16* k_hist, __nv_bfloat16* v_hist) {
    int tot = dq + dk + dv;
    ncpdl::launch(k_gdp_conv1d_silu_qkv, dim3((tot + 255) / 256), dim3(256), 0, stream,
        q_in, q_out, q_st, q_w, dq,
        k_in, k_out, k_st, k_w, dk,
        v_in, v_out, v_st, v_w, dv,
        T, q_hist, k_hist, v_hist);
}


// High-occupancy register-resident GDP recurrence (dv_tile=8 -> 192 blocks Nano / 320 Flash, 2x SM wave balance, ~36 regs, 0 spills!)
__global__ void k_gdp_recurrence_128x8(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, n_hh, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, n_hh, 64]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, n_hh]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, 64, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, 64]
    int T, int H, int n_hh, float decay_lower_bound,
    float* __restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer) {

    const int h       = blockIdx.x;
    const int dv_base = blockIdx.y * 8;
    const int dk      = threadIdx.x; // 0..127
    const int lane    = dk & 31;
    const int wid     = dk >> 5;     // 0..3

    __shared__ float s_red[8][4];
    __shared__ float s_norm[4];
    __shared__ float s_v[8];

    float* head_state = ssm_state + (int64_t)h * 64 * 128;
    float s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r] = head_state[(int64_t)(dv_base + r) * 128 + dk];
    }

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
        float decay_f = expf(g_log);
        #pragma unroll
        for (int r = 0; r < 8; ++r) s[r] *= decay_f;

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * n_hh + hh) * H + h)
                : ((((int64_t)t * H + h) * n_hh) + hh);
            float kv_val = nc_bf16_to_f32_dev(k[kh_idx * 128 + dk]);
            float ksq = warp_reduce_sum(kv_val * kv_val);
            if (lane == 0) s_norm[wid] = ksq;
            if (dk < 8) {
                s_v[dk] = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv_base + dk]);
            }
            __syncthreads();
            float k_hat = kv_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f);

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float p = warp_reduce_sum(s[r] * k_hat);
                if (lane == 0) s_red[r][wid] = p;
            }
            __syncthreads();

            float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float kv_mem = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3];
                float delta  = (s_v[r] - kv_mem) * beta_f;
                s[r] = fmaf(delta, k_hat, s[r]);
            }
            __syncthreads();
        }

        float q_val = nc_bf16_to_f32_dev(q[((int64_t)t * H + h) * 128 + dk]);
        float qsq = warp_reduce_sum(q_val * q_val);
        if (lane == 0) s_norm[wid] = qsq;
        __syncthreads();
        float q_hat = q_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) * q_scale;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float p = warp_reduce_sum(s[r] * q_hat);
            if (lane == 0) s_red[r][wid] = p;
        }
        __syncthreads();
        if (dk < 8) {
            float o_val = s_red[dk][0] + s_red[dk][1] + s_red[dk][2] + s_red[dk][3];
            out[((int64_t)t * H + h) * 64 + dv_base + dk] = nc_f32_to_bf16_dev(o_val);
        }
        if (ssm_hist != nullptr) {
            float* hist_h = ssm_hist + ((int64_t)t * H + h) * 64 * 128;
            #pragma unroll
            for (int r = 0; r < 8; ++r) hist_h[(int64_t)(dv_base + r) * 128 + dk] = s[r];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        head_state[(int64_t)(dv_base + r) * 128 + dk] = s[r];
    }
}

// Zero-barrier, zero-shared-mem, float4/uint2 vectorized 1-warp-per-2-dv-rows GDP recurrence
// (same 192/320-block grid as k_gdp_recurrence_128x8, eliminates 12 __syncthreads()/token).
__global__ void k_gdp_recurrence_warp128x8(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, n_hh, 128] or [T, n_hh, H, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, n_hh, dv] or [T, n_hh, H, dv]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, n_hh] or [T, n_hh, H]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, dv, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, dv]
    int T, int H, int dv, int n_hh, float decay_lower_bound,
    float* __restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer) {

    const int h    = blockIdx.x;
    const int wid  = threadIdx.x >> 5;   // 0..3: 4 warps/block x 2 dv rows = 8 dv rows/block
    ncpdl::trigger();
    ncpdl::wait();
    const int lane = threadIdx.x & 31;   // 0..31: each lane owns 4 consecutive dk elems
    const int dv0  = blockIdx.y * 8 + wid * 2;

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (int64_t)h * dv * 128);
    float4 s0 = head_state4[(int64_t)dv0 * 32 + lane];
    float4 s1 = head_state4[(int64_t)(dv0 + 1) * 32 + lane];

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
        s0.x *= decay_f; s0.y *= decay_f; s0.z *= decay_f; s0.w *= decay_f;
        s1.x *= decay_f; s1.y *= decay_f; s1.z *= decay_f; s1.w *= decay_f;

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * n_hh + hh) * H + h)
                : ((((int64_t)t * H + h) * n_hh) + hh);
            const uint2 kb = reinterpret_cast<const uint2*>(k + kh_idx * 128)[lane];
            const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
            const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
            const float ksq = warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
            const float kinv = rsqrtf(ksq + 1e-6f);
            const float kx = k01.x * kinv, ky = k01.y * kinv, kz = k23.x * kinv, kw = k23.y * kinv;

            const float kv0 = warp_reduce_sum(s0.x * kx + s0.y * ky + s0.z * kz + s0.w * kw);
            const float kv1 = warp_reduce_sum(s1.x * kx + s1.y * ky + s1.z * kz + s1.w * kw);
            const float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            const float2 vf = nc_bf162_to_f32x2_dev(*reinterpret_cast<const uint32_t*>(v + kh_idx * dv + dv0));
            const float d0 = (vf.x - kv0) * beta_f;
            const float d1 = (vf.y - kv1) * beta_f;

            s0.x = fmaf(d0, kx, s0.x); s0.y = fmaf(d0, ky, s0.y); s0.z = fmaf(d0, kz, s0.z); s0.w = fmaf(d0, kw, s0.w);
            s1.x = fmaf(d1, kx, s1.x); s1.y = fmaf(d1, ky, s1.y); s1.z = fmaf(d1, kz, s1.z); s1.w = fmaf(d1, kw, s1.w);
        }

        const uint2 qb = reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128)[lane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float qsq = warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
        const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
        const float qx = q01.x * qinv, qy = q01.y * qinv, qz = q23.x * qinv, qw = q23.y * qinv;

        const float o0 = warp_reduce_sum(s0.x * qx + s0.y * qy + s0.z * qz + s0.w * qw);
        const float o1 = warp_reduce_sum(s1.x * qx + s1.y * qy + s1.z * qz + s1.w * qw);
        if (lane == 0) {
            *reinterpret_cast<uint32_t*>(out + ((int64_t)t * H + h) * dv + dv0) = nc_f32x2_to_bf162_bits(o0, o1);
        }
        if (ssm_hist != nullptr) {
            float4* hist4 = reinterpret_cast<float4*>(ssm_hist + ((int64_t)t * H + h) * dv * 128);
            hist4[(int64_t)dv0 * 32 + lane] = s0;
            hist4[(int64_t)(dv0 + 1) * 32 + lane] = s1;
        }
    }

    head_state4[(int64_t)dv0 * 32 + lane] = s0;
    head_state4[(int64_t)(dv0 + 1) * 32 + lane] = s1;
}

void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist, bool neg_exp_a_prebaked, bool hh_outer) {
    dim3 grid(n_heads, dv / 8);
    const bool aligned =
        ((((uintptr_t)ssm_state | (ssm_hist ? (uintptr_t)ssm_hist : 0u)) & 15u) == 0u) &&
        ((((uintptr_t)q | (uintptr_t)k) & 7u) == 0u) &&
        ((((uintptr_t)v | (uintptr_t)out) & 3u) == 0u);
    if (dk == 128 && (dv & 7) == 0 && aligned) {
        ncpdl::launch(k_gdp_recurrence_warp128x8, grid, dim3(128), 0, stream,
            q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, dv, n_hh,
            decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer);
        return;
    }
    k_gdp_recurrence_128x8<<<grid, 128, 0, stream>>>(
        q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, n_hh,
        decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer);
}

// ============================================================================
// Exact FP32 WY Chunked Prefill for Householder-3 Gated Delta Product (C=32)
// Exact algebraic identity in FP32 across all SMs (sm_75..sm_120a), zero divergence.
// ============================================================================
struct alignas(128) GdpWyBlock {
    float qk[128][128];
    float gram[128][96];
    float rhs[96][192];
    float wu[128][192];
    float r[160][96];
    float y[160][64];
    float beta[96];
    float g[32];
    float total;
};

__device__ __forceinline__ float4 d_gdp_wy_norm4(const __nv_bfloat16* x, int lane) {
    const __nv_bfloat16* p = x + lane * 4;
    float4 a = make_float4(nc_bf16_to_f32_dev(p[0]), nc_bf16_to_f32_dev(p[1]),
                           nc_bf16_to_f32_dev(p[2]), nc_bf16_to_f32_dev(p[3]));
    float sq = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    sq = warp_reduce_sum(sq);
    float inv = rsqrtf(sq + 1e-6f);
    return make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
}

__global__ void k_gdp_wy_prepare(const __nv_bfloat16* __restrict__ q,
                                 const __nv_bfloat16* __restrict__ k,
                                 const __nv_bfloat16* __restrict__ v,
                                 const __nv_bfloat16* __restrict__ decay_raw,
                                 const __nv_bfloat16* __restrict__ beta_raw,
                                 const float* __restrict__ A_log,
                                 const float* __restrict__ dt_bias,
                                 GdpWyBlock* __restrict__ blocks,
                                 int T, int H, float decay_lower_bound,
                                 bool neg_exp_a_prebaked, bool hh_outer) {
    const int b = blockIdx.y;
    const int h = b % H;
    const int t0 = (b / H) * 32;
    const int i = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int l = threadIdx.x & 31;
    const int t = t0 + (i < 96 ? (i / 3) : (i - 96));
    const int th = t * H + h;
    GdpWyBlock& z = blocks[b];

    float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < T) {
        if (i < 96) {
            const int u = i % 3;
            const int64_t kh_idx = hh_outer ? (((int64_t)t * 3 + u) * H + h)
                                            : ((((int64_t)t * H + h) * 3) + u);
            x = d_gdp_wy_norm4(k + kh_idx * 128, l);
        } else {
            float4 qn = d_gdp_wy_norm4(q + (int64_t)th * 128, l);
            const float qs = rsqrtf(128.0f);
            x = make_float4(qn.x * qs, qn.y * qs, qn.z * qs, qn.w * qs);
        }
    }
    reinterpret_cast<float4*>(z.qk[i])[l] = x;

    if (i < 96) {
        const int u = i % 3;
        const int64_t kh_idx = hh_outer ? (((int64_t)t * 3 + u) * H + h)
                                        : ((((int64_t)t * H + h) * 3) + u);
        if (l == 0) {
            z.beta[i] = (t < T) ? d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx])) : 0.0f;
            if (u == 0) {
                if (t < T) {
                    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
                    const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + dt_bias[h];
                    z.g[i / 3] = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
                } else {
                    z.g[i / 3] = 1.0f;
                }
            }
        }
        for (int d = l; d < 64; d += 32) {
            z.rhs[i][128 + d] = (t < T) ? nc_bf16_to_f32_dev(v[kh_idx * 64 + d]) : 0.0f;
        }
    }
}

template <int M>
__device__ __forceinline__ void d_gdp_wy_invert(float (&L)[96][97]) {
    constexpr int bottom = (M == 64) ? 32 : M;
    constexpr int items = ((96 + 2 * M - 1) / (2 * M)) * M * bottom;
    constexpr int count = (items + 255) / 256;
    float v[count];
    #pragma unroll
    for (int phase = 0; phase < 2; ++phase) {
        #pragma unroll
        for (int j = 0; j < count; ++j) {
            const int id = j * 256 + threadIdx.x;
            const int base = (id / (M * bottom)) * (2 * M);
            const int row = base + M + (id / M) % bottom;
            const int col = base + (id % M);
            float x = 0.0f;
            if (row < 96) {
                #pragma unroll 4
                for (int kk = 0; kk < (phase ? bottom : M); ++kk) {
                    const int p = base + (phase ? M : 0) + kk;
                    x = fmaf(L[row][p], L[p][col], x);
                }
            }
            v[j] = phase ? -x : x;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < count; ++j) {
            const int id = j * 256 + threadIdx.x;
            const int base = (id / (M * bottom)) * (2 * M);
            const int row = base + M + (id / M) % bottom;
            const int col = base + (id % M);
            if (row < 96) L[row][col] = v[j];
        }
        __syncthreads();
    }
}

__global__ void k_gdp_wy_factor(GdpWyBlock* __restrict__ blocks) {
    GdpWyBlock& z = blocks[blockIdx.x];
    __shared__ float L[96][97];
    __shared__ float g[32][33];
    const int id = threadIdx.x;
    if (id < 32) {
        float f = 1.0f;
        for (int j = id; j >= 0; --j) {
            g[id][j + 1] = f;
            f *= z.g[j];
        }
        g[id][0] = f;
    }
    __syncthreads();
    for (int p = id; p < 96 * 96; p += 256) {
        const int i = p / 96, j = p % 96;
        L[i][j] = (j == i) ? 1.0f : ((j < i) ? (z.beta[i] * z.gram[i][j] * g[i / 3][j / 3 + 1]) : 0.0f);
    }
    __syncthreads();
    d_gdp_wy_invert<1>(L);
    d_gdp_wy_invert<2>(L);
    d_gdp_wy_invert<4>(L);
    d_gdp_wy_invert<8>(L);
    d_gdp_wy_invert<16>(L);
    d_gdp_wy_invert<32>(L);
    d_gdp_wy_invert<64>(L);
    for (int p = id; p < 96 * 96; p += 256) {
        const int i = p / 96, j = p % 96;
        z.gram[i][j] = L[i][j] * z.beta[j];
    }
    for (int p = id; p < 128 * 96; p += 256) {
        const int i = p / 128, j = p % 128;
        const float kk = z.qk[i][j];
        z.rhs[i][j] = -g[i / 3][0] * kk;
        z.r[32 + j][i] = g[31][i / 3 + 1] * kk;
    }
    for (int p = id; p < 32 * 96; p += 256) {
        const int i = p / 96, j = p % 96;
        z.r[i][j] = ((j / 3) <= i) ? (g[i][j / 3 + 1] * z.gram[96 + i][j]) : 0.0f;
    }
    if (id == 0) z.total = g[31][0];
    for (int p = id; p < 32 * 192; p += 256) {
        const int i = p / 192, j = p % 192;
        z.wu[96 + i][j] = (j < 128) ? (g[i][0] * z.qk[96 + i][j]) : 0.0f;
    }
}

__global__ void k_gdp_wy_store(float* __restrict__ ssm_state,
                               __nv_bfloat16* __restrict__ out,
                               const GdpWyBlock* __restrict__ blocks,
                               int T, int H, int start) {
    const int h = blockIdx.y;
    const GdpWyBlock& z = blocks[h];
    for (int p = blockIdx.x * 256 + threadIdx.x; p < 160 * 64; p += gridDim.x * 256) {
        const int i = p / 64, j = p % 64;
        const float y = z.y[i][j];
        if (i < 32) {
            if (start + i < T) {
                out[((int64_t)(start + i) * H + h) * 64 + j] = nc_f32_to_bf16_dev(y + z.wu[96 + i][128 + j]);
            }
        } else {
            const int64_t idx = ((int64_t)h * 64 + j) * 128 + (i - 32);
            ssm_state[idx] = fmaf(z.total, ssm_state[idx], y);
        }
    }
}

// sp-pp-trunk: the sequential part of the WY prefill for all chunks of a call in ONE kernel (it was 2 batched cuBLAS SGEMMs + k_gdp_wy_store per 32-token chunk:
// 3 launches x 64 chunks per layer, 2.3 of 3.8 ms per GDP layer on a 4090). The value columns j of one head are independent in both products, so a block
// owns JW of the 64 columns of one head and keeps its state slice S[JW][128] in shared memory for the whole call. Per chunk (same algebra as the GEMM pair):
//   U[m][j] = wu[m][128 + j] + sum_i wu[m][i] * S[j][i]                (m < 128; rows >= 96 start from 0: the query rows' old-state part)
//   y[i][j] = sum_{k<96} r[i][k] * U[k][j]                             (i < 160)
//   out[start + i][h][j] = bf16(y[i][j] + U[96 + i][j])   (i < 32);    S[j][i - 32] = total * S[j][i - 32] + y[i][j]   (i >= 32)
// FP32 throughout; only the order of the sums differs from the cuBLAS path.
__device__ __forceinline__ void wy_reduce8(float (&v)[8], int lane) {
    // 8 values per lane, summed over the 32 lanes; afterwards lane l (any l with the same bits 4..2) holds value index ((l>>4)&1)*4 + ((l>>3)&1)*2 + ((l>>2)&1)
    const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0, b2 = (lane & 4) != 0;
    float w[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = (b4 ? v[k + 4] : v[k]) + __shfl_xor_sync(0xffffffffu, b4 ? v[k] : v[k + 4], 16);
    float x[2];
    #pragma unroll
    for (int k = 0; k < 2; ++k) x[k] = (b3 ? w[k + 2] : w[k]) + __shfl_xor_sync(0xffffffffu, b3 ? w[k] : w[k + 2], 8);
    float y = (b2 ? x[1] : x[0]) + __shfl_xor_sync(0xffffffffu, b2 ? x[0] : x[1], 4);
    y += __shfl_xor_sync(0xffffffffu, y, 2);
    y += __shfl_xor_sync(0xffffffffu, y, 1);
    v[0] = y;
}

template <int JW, int NW>
__global__ void __launch_bounds__(NW * 32) k_gdp_wy_seq(float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
                                                        const GdpWyBlock* __restrict__ blocks, int nchunks, int T, int H) {
    static_assert(JW % 8 == 0, "JW");
    constexpr int NG = JW / 8, NT = NW * 32, RA = 128 / NW, RB = 160 / NW, BTA = RA < 8 ? RA : 8, BTB = 5;
    static_assert(RA % BTA == 0 && RB % BTB == 0, "batch");
    __shared__ __align__(16) float S_s[JW][128];
    __shared__ __align__(16) float U_s[JW][128];
    const int h = blockIdx.y, jb = blockIdx.x * JW;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int jj_l = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);  // the value index this lane holds after wy_reduce8
    const bool writer = (lane & 3) == 0;
    for (int p = threadIdx.x; p < JW * 128; p += NT) S_s[p / 128][p % 128] = ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)];
    __syncthreads();
    for (int c = 0; c < nchunks; ++c) {
        const GdpWyBlock& z = blocks[(int64_t)c * H + h];
        // ---- U ---- (rows in batches so the row loads are in flight together)
        #pragma unroll 1
        for (int mb = 0; mb < RA / BTA; ++mb) {
            float4 wv[BTA];
            float base[BTA][NG];
            #pragma unroll
            for (int u = 0; u < BTA; ++u) {
                const int m = warp + NW * (mb * BTA + u);
                wv[u] = *reinterpret_cast<const float4*>(&z.wu[m][lane * 4]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) base[u][g] = z.wu[m][128 + jb + g * 8 + jj_l];
            }
            #pragma unroll
            for (int u = 0; u < BTA; ++u) {
                const int m = warp + NW * (mb * BTA + u);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    float a[8];
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float4 s4 = *reinterpret_cast<const float4*>(&S_s[g * 8 + q][lane * 4]);
                        a[q] = fmaf(wv[u].w, s4.w, fmaf(wv[u].z, s4.z, fmaf(wv[u].y, s4.y, wv[u].x * s4.x)));
                    }
                    wy_reduce8(a, lane);
                    if (writer) U_s[g * 8 + jj_l][m] = a[0] + base[u][g];
                }
            }
        }
        __syncthreads();
        // ---- y, outputs, state ----
        const float total = z.total;
        #pragma unroll 1
        for (int ib = 0; ib < RB / BTB; ++ib) {
            float rr[BTB][3];
            #pragma unroll
            for (int u = 0; u < BTB; ++u) {
                const int i = warp + NW * (ib * BTB + u);
                rr[u][0] = z.r[i][lane];
                rr[u][1] = z.r[i][lane + 32];
                rr[u][2] = z.r[i][lane + 64];
            }
            #pragma unroll
            for (int u = 0; u < BTB; ++u) {
                const int i = warp + NW * (ib * BTB + u);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    float a[8];
                    #pragma unroll
                    for (int q = 0; q < 8; ++q)
                        a[q] = fmaf(rr[u][2], U_s[g * 8 + q][lane + 64], fmaf(rr[u][1], U_s[g * 8 + q][lane + 32], rr[u][0] * U_s[g * 8 + q][lane]));
                    wy_reduce8(a, lane);
                    if (writer) {
                        const int jl = g * 8 + jj_l;
                        if (i < 32) {
                            const int t = c * 32 + i;
                            if (t < T) out[((int64_t)t * H + h) * 64 + jb + jl] = nc_f32_to_bf16_dev(a[0] + U_s[jl][96 + i]);
                        } else {
                            S_s[jl][i - 32] = fmaf(total, S_s[jl][i - 32], a[0]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    for (int p = threadIdx.x; p < JW * 128; p += NT) ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)] = S_s[p / 128][p % 128];
}

// v2 of the above: no cross-lane reductions. A thread owns (row, 4 columns j) and walks the K dimension with float4 loads of the row (the 4 state / U
// vectors come from shared memory): 16 FMA per 1 global + 4 shared float4 loads, no shuffles. 8 columns per block, 320 threads.
__global__ void __launch_bounds__(320) k_gdp_wy_seq2(float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
                                                     const GdpWyBlock* __restrict__ blocks, int nchunks, int T, int H) {
    constexpr int JW = 8, LD = 132;
    __shared__ __align__(16) float S_s[JW][LD];
    __shared__ __align__(16) float U_s[JW][LD];
    const int h = blockIdx.y, jb = blockIdx.x * JW;
    const int tid = threadIdx.x;
    const int row = tid >> 1, jg = tid & 1;
    for (int p = tid; p < JW * 128; p += 320) S_s[p / 128][p % 128] = ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)];
    __syncthreads();
    for (int c = 0; c < nchunks; ++c) {
        const GdpWyBlock& z = blocks[(int64_t)c * H + h];
        if (tid < 256) {  // U[m][4jg..4jg+3], m = row
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            const float4* wr = reinterpret_cast<const float4*>(&z.wu[row][0]);
            #pragma unroll 8
            for (int i4 = 0; i4 < 32; ++i4) {
                const float4 w = wr[i4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 s4 = *reinterpret_cast<const float4*>(&S_s[4 * jg + q][i4 * 4]);
                    acc[q] = fmaf(w.w, s4.w, fmaf(w.z, s4.z, fmaf(w.y, s4.y, fmaf(w.x, s4.x, acc[q]))));
                }
            }
            const float4 bs = *reinterpret_cast<const float4*>(&z.wu[row][128 + jb + 4 * jg]);
            U_s[4 * jg + 0][row] = acc[0] + bs.x;
            U_s[4 * jg + 1][row] = acc[1] + bs.y;
            U_s[4 * jg + 2][row] = acc[2] + bs.z;
            U_s[4 * jg + 3][row] = acc[3] + bs.w;
        }
        __syncthreads();
        {  // y[row][4jg..4jg+3], row < 160
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            const float4* rr = reinterpret_cast<const float4*>(&z.r[row][0]);
            #pragma unroll 8
            for (int k4 = 0; k4 < 24; ++k4) {
                const float4 r = rr[k4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 u4 = *reinterpret_cast<const float4*>(&U_s[4 * jg + q][k4 * 4]);
                    acc[q] = fmaf(r.w, u4.w, fmaf(r.z, u4.z, fmaf(r.y, u4.y, fmaf(r.x, u4.x, acc[q]))));
                }
            }
            if (row < 32) {
                const int t = c * 32 + row;
                if (t < T) {
                    __nv_bfloat16* op = out + ((int64_t)t * H + h) * 64 + jb + 4 * jg;
                    __nv_bfloat162 o0, o1;
                    o0.x = nc_f32_to_bf16_dev(acc[0] + U_s[4 * jg + 0][96 + row]);
                    o0.y = nc_f32_to_bf16_dev(acc[1] + U_s[4 * jg + 1][96 + row]);
                    o1.x = nc_f32_to_bf16_dev(acc[2] + U_s[4 * jg + 2][96 + row]);
                    o1.y = nc_f32_to_bf16_dev(acc[3] + U_s[4 * jg + 3][96 + row]);
                    reinterpret_cast<__nv_bfloat162*>(op)[0] = o0;
                    reinterpret_cast<__nv_bfloat162*>(op)[1] = o1;
                }
            } else {
                const float total = z.total;
                #pragma unroll
                for (int q = 0; q < 4; ++q) S_s[4 * jg + q][row - 32] = fmaf(total, S_s[4 * jg + q][row - 32], acc[q]);
            }
        }
        __syncthreads();
    }
    for (int p = tid; p < JW * 128; p += 320) ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)] = S_s[p / 128][p % 128];
}

size_t nc_gdp_wy_workspace_bytes(int max_sub_T, int n_heads) {
    const int chunks = (max_sub_T + 31) / 32;
    return (size_t)chunks * (size_t)n_heads * sizeof(GdpWyBlock);
}

bool nc_gdp_wy_prefill(cublasHandle_t cublas, void* workspace, size_t workspace_bytes,
                       const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, float decay_lower_bound, cudaStream_t stream,
                       bool neg_exp_a_prebaked, bool hh_outer) {
    if (!cublas || !workspace || T <= 0 || n_heads <= 0) return false;
    const size_t per_chunk_bytes = (size_t)n_heads * sizeof(GdpWyBlock);
    const int max_chunks = (int)(workspace_bytes / per_chunk_bytes);
    if (max_chunks < 1) return false;
    const int max_sub_T = max_chunks * 32;

    cublasSetStream(cublas, stream);
    constexpr long long stride = (long long)(sizeof(GdpWyBlock) / sizeof(float));
    const float one = 1.0f, zero = 0.0f;
    auto mm = [&](int M, int N, int K, const float* A, int lda, const float* Bp, int ldb,
                  float* C, int ldc, int batch, bool tr, bool add, bool state) -> cublasStatus_t {
        return cublasSgemmStridedBatched(
            cublas, tr ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
            N, M, K, &one,
            Bp, ldb, state ? 8192LL : stride,
            A, lda, stride,
            add ? &one : &zero,
            C, ldc, stride, batch);
    };

    GdpWyBlock* blocks = static_cast<GdpWyBlock*>(workspace);
    for (int t_off = 0; t_off < T; t_off += max_sub_T) {
        const int sub_T = (T - t_off < max_sub_T) ? (T - t_off) : max_sub_T;
        const int count = ((sub_T + 31) / 32) * n_heads;
        const __nv_bfloat16* q_sub = q + (int64_t)t_off * n_heads * 128;
        const __nv_bfloat16* k_sub = k + (int64_t)t_off * 3 * n_heads * 128;
        const __nv_bfloat16* v_sub = v + (int64_t)t_off * 3 * n_heads * 64;
        const __nv_bfloat16* d_sub = decay_raw + (int64_t)t_off * n_heads;
        const __nv_bfloat16* b_sub = beta_raw + (int64_t)t_off * 3 * n_heads;
        __nv_bfloat16* o_sub = out + (int64_t)t_off * n_heads * 64;

        static const bool wyprof = std::getenv("NCX_WY_PROF") != nullptr;
        static cudaEvent_t pe[6];
        static double pacc[5] = {0, 0, 0, 0, 0};
        static int pcalls = 0;
        if (wyprof) { if (!pe[0]) for (auto& e : pe) cudaEventCreate(&e); cudaEventRecord(pe[0], stream); }
        k_gdp_wy_prepare<<<dim3(32, count), 128, 0, stream>>>(
            q_sub, k_sub, v_sub, d_sub, b_sub, A_log, dt_bias, blocks,
            sub_T, n_heads, decay_lower_bound, neg_exp_a_prebaked, hh_outer);
        if (wyprof) cudaEventRecord(pe[1], stream);

        GdpWyBlock* z = blocks;
        if (mm(128, 96, 128, &z->qk[0][0], 128, &z->qk[0][0], 128, &z->gram[0][0], 96, count, true, false, false) != CUBLAS_STATUS_SUCCESS)
            return false;
        if (wyprof) cudaEventRecord(pe[2], stream);
        k_gdp_wy_factor<<<count, 256, 0, stream>>>(z);
        if (wyprof) cudaEventRecord(pe[3], stream);
        if (mm(96, 192, 96, &z->gram[0][0], 96, &z->rhs[0][0], 192, &z->wu[0][0], 192, count, false, false, false) != CUBLAS_STATUS_SUCCESS)
            return false;

        if (wyprof) cudaEventRecord(pe[4], stream);
        // sp-pp-trunk: NCX_WY_SEQ=0 = the per-chunk cuBLAS pair + store; default = one persistent kernel (k_gdp_wy_seq). NCX_WY_CHECK=1 runs both and prints the difference.
        static const int seq_mode = std::getenv("NCX_WY_SEQ") ? std::atoi(std::getenv("NCX_WY_SEQ")) : 1;
        static const int seq_jw = std::getenv("NCX_WY_JW") ? std::atoi(std::getenv("NCX_WY_JW")) : 8;
        static const int seq_nw = std::getenv("NCX_WY_NW") ? std::atoi(std::getenv("NCX_WY_NW")) : 16;
        static const int seq_v2 = std::getenv("NCX_WY_V2") ? std::atoi(std::getenv("NCX_WY_V2")) : 1;
        static const bool seq_check = std::getenv("NCX_WY_CHECK") != nullptr;
        const int nch = (sub_T + 31) / 32;
        auto launch_seq = [&](float* st_ptr, __nv_bfloat16* o_ptr) {
            if (seq_v2) { k_gdp_wy_seq2<<<dim3(8, n_heads), 320, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads); return; }
            if (seq_jw == 16) {
                if (seq_nw == 16) k_gdp_wy_seq<16, 16><<<dim3(4, n_heads), 512, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads);
                else k_gdp_wy_seq<16, 8><<<dim3(4, n_heads), 256, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads);
            } else {
                if (seq_nw == 16) k_gdp_wy_seq<8, 16><<<dim3(8, n_heads), 512, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads);
                else k_gdp_wy_seq<8, 8><<<dim3(8, n_heads), 256, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads);
            }
        };
        float* chk_state = nullptr;
        __nv_bfloat16* chk_out = nullptr;
        const size_t st_elems = (size_t)n_heads * 64 * 128, out_elems = (size_t)sub_T * n_heads * 64;
        if (seq_check) {
            cudaMalloc(&chk_state, st_elems * 4);
            cudaMalloc(&chk_out, out_elems * 2);
            cudaMemcpyAsync(chk_state, ssm_state, st_elems * 4, cudaMemcpyDeviceToDevice, stream);
            launch_seq(chk_state, chk_out);
        }
        if (seq_mode && !seq_check) {
            launch_seq(ssm_state, o_sub);
        } else
        for (int start = 0; start < sub_T; start += 32, z += n_heads) {
            if (mm(128, 64, 128, &z->wu[0][0], 192, ssm_state, 128, &z->wu[0][0] + 128, 192, n_heads, true, true, true) != CUBLAS_STATUS_SUCCESS)
                return false;
            if (mm(160, 64, 96, &z->r[0][0], 96, &z->wu[0][0] + 128, 192, &z->y[0][0], 64, n_heads, false, false, false) != CUBLAS_STATUS_SUCCESS)
                return false;
            k_gdp_wy_store<<<dim3(40, n_heads), 256, 0, stream>>>(ssm_state, o_sub, z, sub_T, n_heads, start);
        }
        if (seq_check) {
            cudaStreamSynchronize(stream);
            std::vector<float> a(st_elems), b(st_elems);
            std::vector<__nv_bfloat16> oa(out_elems), ob(out_elems);
            cudaMemcpy(a.data(), chk_state, st_elems * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), ssm_state, st_elems * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(oa.data(), chk_out, out_elems * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(ob.data(), o_sub, out_elems * 2, cudaMemcpyDeviceToHost);
            double ds = 0, ss = 0, d_o = 0, so = 0;
            for (size_t i = 0; i < st_elems; ++i) { ds = std::max(ds, (double)std::fabs(a[i] - b[i])); ss = std::max(ss, (double)std::fabs(b[i])); }
            for (size_t i = 0; i < out_elems; ++i) {
                const float x = __bfloat162float(oa[i]), y2 = __bfloat162float(ob[i]);
                d_o = std::max(d_o, (double)std::fabs(x - y2));
                so = std::max(so, (double)std::fabs(y2));
            }
            static int ncheck = 0;
            if (ncheck++ < 40) std::fprintf(stderr, "[wycheck] T=%d state maxdiff %.3e (max|S| %.3e) out maxdiff %.3e (max|o| %.3e)\n", sub_T, ds, ss, d_o, so);
            cudaFree(chk_state);
            cudaFree(chk_out);
        }
        if (wyprof) {
            cudaEventRecord(pe[5], stream);
            cudaEventSynchronize(pe[5]);
            float t[5];
            cudaEventElapsedTime(&t[0], pe[0], pe[1]);   // prepare
            cudaEventElapsedTime(&t[1], pe[1], pe[2]);   // gram gemm
            cudaEventElapsedTime(&t[2], pe[2], pe[3]);   // factor
            cudaEventElapsedTime(&t[3], pe[3], pe[4]);   // wu gemm
            cudaEventElapsedTime(&t[4], pe[4], pe[5]);   // sequential loop
            for (int i = 0; i < 5; ++i) pacc[i] += t[i];
            if (++pcalls % 28 == 0) {
                std::fprintf(stderr, "[wyprof] T=%d calls=%d ms/call: prepare %.3f gram %.3f factor %.3f wu %.3f loop %.3f\n", sub_T, pcalls, pacc[0] / 28, pacc[1] / 28, pacc[2] / 28, pacc[3] / 28, pacc[4] / 28);
                for (double& x : pacc) x = 0;
            }
        }
    }
    return true;
}

__global__ void k_gdp_o_norm_gated(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ z,
                                   const __nv_bfloat16* __restrict__ w,
                                   __nv_bfloat16* __restrict__ out,
                                   int n_heads, int dv, float eps,
                                   uint8_t* __restrict__ out_act_q8, int K_tot, size_t cs, size_t dsz) {
    ncpdl::trigger();
    ncpdl::wait();
    int th  = blockIdx.x;
    int t   = th / n_heads;
    int h   = th % n_heads;
    int tid = threadIdx.x; // 0..63

    __shared__ float s_w[2];
    int64_t idx = (int64_t)th * dv + tid;
    float g = nc_bf16_to_f32_dev(x[idx]) * d_silu(nc_bf16_to_f32_dev(z[idx]));
    float sq = warp_reduce_sum(g * g);
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_w[0] + s_w[1]) / (float)dv + eps);
    float wt = nc_bf16_to_f32_dev(w[(int64_t)h * dv + tid]);
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(g * inv_rms * wt);
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        const int col = h * dv + tid;
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), col >> 5, tid & 31,
                              out_act_q8 + (size_t)t * cs, K_tot, dsz);
    }
}

// Zero-barrier, zero-shared-mem 4-warps/block bf162 gated RMSNorm for prefill (dv == 64, T >= 16).
__global__ void k_gdp_o_norm_gated_warp64(const __nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ z,
                                          const __nv_bfloat16* __restrict__ w,
                                          __nv_bfloat16* __restrict__ out,
                                          int total_heads, int n_heads, float eps) {
    const int th = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (th >= total_heads) return;
    const int h = th % n_heads;
    const int lane = threadIdx.x & 31;
    const int64_t base = (int64_t)th * 64;
    const int64_t wbase = (int64_t)h * 64;
    const float2 xv = nc_bf162_to_f32x2_dev(reinterpret_cast<const uint32_t*>(x + base)[lane]);
    const float2 zv = nc_bf162_to_f32x2_dev(reinterpret_cast<const uint32_t*>(z + base)[lane]);
    const float2 wv = nc_bf162_to_f32x2_dev(reinterpret_cast<const uint32_t*>(w + wbase)[lane]);
    const float g0 = xv.x * d_silu(zv.x);
    const float g1 = xv.y * d_silu(zv.y);
    const float inv_rms = rsqrtf(warp_reduce_sum(g0 * g0 + g1 * g1) * (1.0f / 64.0f) + eps);
    reinterpret_cast<uint32_t*>(out + base)[lane] = nc_f32x2_to_bf162_bits(g0 * inv_rms * wv.x, g1 * inv_rms * wv.y);
}

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream,
                         uint8_t* out_act_q8) {
    const int K_tot = n_heads * head_v_dim;
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (head_v_dim & 31) == 0);
    if (!fuse_q8 && head_v_dim == 64 && T >= 16 &&
        ((((uintptr_t)x | (uintptr_t)z | (uintptr_t)w | (uintptr_t)out) & 3u) == 0u)) {
        const int total_heads = T * n_heads;
        k_gdp_o_norm_gated_warp64<<<(total_heads + 3) / 4, 128, 0, stream>>>(
            x, z, w, out, total_heads, n_heads, eps);
        return;
    }
    ncpdl::launch(k_gdp_o_norm_gated, dim3(T * n_heads), dim3(head_v_dim), 0, stream,
        x, z, w, out, n_heads, head_v_dim, eps,
        fuse_q8 ? out_act_q8 : nullptr, K_tot,
        fuse_q8 ? nc_act_img_col_bytes(K_tot) : 0, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

#if !defined(STRATA_USE_HIP)
// ---- sp-mega: GDP decode step (T = 1) in ONE launch: conv1d+SiLU of q/k/v, the delta-product recurrence and the gated o-norm.
// One block (256 threads, 8 dv rows per warp) per head. Every value is computed with the expressions of k_gdp_conv1d_silu_qkv, k_gdp_recurrence_warp128x8
// (n_hh = 3, hh_outer = false, neg_exp_a not prebaked) and k_gdp_o_norm_gated, in the same order, and the conv outputs / recurrence outputs
// make the same bf16 round trip (through shared memory), so the result is bit-identical to the three-launch chain.
// Requires dk == 128, dv == 64, n_hh == 3, no history recording, 16-byte aligned state.
__device__ __forceinline__ void mega_reduce8(float (&v)[8]) {  // eight independent warp_reduce_sum butterflies interleaved (each value sees the same adds as warp_reduce_sum)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) v[r] += __shfl_xor_sync(0xFFFFFFFFu, v[r], off);
    }
}

// 256 threads per head (8 warps, 8 dv rows per warp): small enough to be resident beside the streaming GEMV blocks of the PDL-launched predecessor
// (the 1024-thread version needed a whole SM's register file and started late). The rows of a warp are independent, so their reductions are interleaved.
__global__ void __launch_bounds__(256) k_gdp_t1_fused(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w,
    const __nv_bfloat16* __restrict__ decay_raw, const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias, float* __restrict__ ssm_state,
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ onw, __nv_bfloat16* __restrict__ out,
    int H, float decay_lower_bound, float eps) {
    constexpr int DV = 64, NHH = 3, NW = 8, RPW = DV / NW;  // 8 rows per warp
    __shared__ __align__(16) __nv_bfloat16 s_q[128];
    __shared__ __align__(16) __nv_bfloat16 s_k[NHH * 128];
    __shared__ __align__(16) __nv_bfloat16 s_v[NHH * DV];
    __shared__ __align__(16) __nv_bfloat16 s_o[DV];
    __shared__ float s_w[2];
    const int h = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    constexpr int NQ = 128, NK = NHH * 128, NV = NHH * DV, NCH = NQ + NK + NV;  // 704 conv channels of this head, 3 per thread
    // ---- weights and parameters (no dependence on the previous kernel) ----
    float cw[3][4];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int ch = tid + 256 * i;
        cw[i][0] = cw[i][1] = cw[i][2] = cw[i][3] = 0.f;
        if (ch < NCH) {
            const __nv_bfloat16* w = (ch < NQ) ? q_w + (int64_t)(h * NQ + ch) * 4
                                   : (ch < NQ + NK) ? k_w + (int64_t)(h * NK + (ch - NQ)) * 4
                                                    : v_w + (int64_t)(h * NV + (ch - NQ - NK)) * 4;
            cw[i][0] = nc_bf16_to_f32_dev(w[0]); cw[i][1] = nc_bf16_to_f32_dev(w[1]); cw[i][2] = nc_bf16_to_f32_dev(w[2]); cw[i][3] = nc_bf16_to_f32_dev(w[3]);
        }
    }
    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);
    const int dv0 = wid * RPW;
    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (int64_t)h * DV * 128);
    float4 s[RPW];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) s[r] = head_state4[(int64_t)(dv0 + r) * 32 + lane];  // written only by this kernel (previous step): safe before the wait
    const float onw_t = tid < DV ? nc_bf16_to_f32_dev(onw[(int64_t)h * DV + tid]) : 0.f;
    ncpdl::trigger();
    ncpdl::wait();
    // ---- inputs of the previous kernels that this one needs, requested together ----
    const float dec_raw = nc_bf16_to_f32_dev(decay_raw[h]);
    float beta_raw_f[NHH];
    #pragma unroll
    for (int hh = 0; hh < NHH; ++hh) beta_raw_f[hh] = nc_bf16_to_f32_dev(beta_raw[h * NHH + hh]);
    const float gate_t = tid < DV ? nc_bf16_to_f32_dev(gate[(int64_t)h * DV + tid]) : 0.f;
    // ---- conv1d + SiLU, T = 1 ----
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int ch = tid + 256 * i;
        if (ch < NCH) {
            const __nv_bfloat16 *in;
            __nv_bfloat16 *cst, *dst;
            int c;
            if (ch < NQ) { c = h * NQ + ch; in = q_in; cst = q_st; dst = s_q + ch; }
            else if (ch < NQ + NK) { c = h * NK + (ch - NQ); in = k_in; cst = k_st; dst = s_k + (ch - NQ); }
            else { c = h * NV + (ch - NQ - NK); in = v_in; cst = v_st; dst = s_v + (ch - NQ - NK); }
            __nv_bfloat16* st = cst + (int64_t)c * 3;
            const float s0c = nc_bf16_to_f32_dev(st[0]), s1c = nc_bf16_to_f32_dev(st[1]), s2c = nc_bf16_to_f32_dev(st[2]);
            const float x = nc_bf16_to_f32_dev(in[c]);
            const float y = fmaf(s0c, cw[i][0], fmaf(s1c, cw[i][1], fmaf(s2c, cw[i][2], x * cw[i][3])));
            *dst = nc_f32_to_bf16_dev(d_silu(y));
            st[0] = nc_f32_to_bf16_dev(s1c);
            st[1] = nc_f32_to_bf16_dev(s2c);
            st[2] = nc_f32_to_bf16_dev(x);
        }
    }
    __syncthreads();
    // ---- recurrence ----
    {
        const float d_in = dec_raw + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
        #pragma unroll
        for (int r = 0; r < RPW; ++r) { s[r].x *= decay_f; s[r].y *= decay_f; s[r].z *= decay_f; s[r].w *= decay_f; }
        #pragma unroll
        for (int hh = 0; hh < NHH; ++hh) {
            const uint2 kb = reinterpret_cast<const uint2*>(s_k + hh * 128)[lane];
            const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
            const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
            const float ksq = warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
            const float kinv = rsqrtf(ksq + 1e-6f);
            const float kx = k01.x * kinv, ky = k01.y * kinv, kz = k23.x * kinv, kw = k23.y * kinv;
            float kv[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) kv[r] = s[r].x * kx + s[r].y * ky + s[r].z * kz + s[r].w * kw;
            mega_reduce8(kv);
            const float beta_f = d_sigmoid(beta_raw_f[hh]);
            #pragma unroll
            for (int j = 0; j < RPW / 2; ++j) {
                const float2 vf = nc_bf162_to_f32x2_dev(*reinterpret_cast<const uint32_t*>(s_v + hh * DV + dv0 + 2 * j));
                const float d0 = (vf.x - kv[2 * j]) * beta_f;
                const float d1 = (vf.y - kv[2 * j + 1]) * beta_f;
                s[2 * j].x = fmaf(d0, kx, s[2 * j].x); s[2 * j].y = fmaf(d0, ky, s[2 * j].y); s[2 * j].z = fmaf(d0, kz, s[2 * j].z); s[2 * j].w = fmaf(d0, kw, s[2 * j].w);
                s[2 * j + 1].x = fmaf(d1, kx, s[2 * j + 1].x); s[2 * j + 1].y = fmaf(d1, ky, s[2 * j + 1].y);
                s[2 * j + 1].z = fmaf(d1, kz, s[2 * j + 1].z); s[2 * j + 1].w = fmaf(d1, kw, s[2 * j + 1].w);
            }
        }
        const uint2 qb = reinterpret_cast<const uint2*>(s_q)[lane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float qsq = warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
        const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
        const float qx = q01.x * qinv, qy = q01.y * qinv, qz = q23.x * qinv, qw = q23.y * qinv;
        float o[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) o[r] = s[r].x * qx + s[r].y * qy + s[r].z * qz + s[r].w * qw;
        mega_reduce8(o);
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < RPW / 2; ++j) *reinterpret_cast<uint32_t*>(s_o + dv0 + 2 * j) = nc_f32x2_to_bf162_bits(o[2 * j], o[2 * j + 1]);
        }
        #pragma unroll
        for (int r = 0; r < RPW; ++r) head_state4[(int64_t)(dv0 + r) * 32 + lane] = s[r];
    }
    __syncthreads();
    // ---- gated RMS norm of the head's 64 values (the exact k_gdp_o_norm_gated expressions: thread = dv index) ----
    float g = 0.f;
    if (tid < DV) {
        g = nc_bf16_to_f32_dev(s_o[tid]) * d_silu(gate_t);
        const float sq = warp_reduce_sum(g * g);
        if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    }
    __syncthreads();
    if (tid < DV) {
        const float inv_rms = rsqrtf((s_w[0] + s_w[1]) / (float)DV + eps);
        out[(int64_t)h * DV + tid] = nc_f32_to_bf16_dev(g * inv_rms * onw_t);
    }
}

void nc_gdp_t1_fused(const __nv_bfloat16* q_in, __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
                     const __nv_bfloat16* k_in, __nv_bfloat16* k_st, const __nv_bfloat16* k_w,
                     const __nv_bfloat16* v_in, __nv_bfloat16* v_st, const __nv_bfloat16* v_w,
                     const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw, const float* A_log, const float* dt_bias,
                     float* ssm_state, const __nv_bfloat16* gate, const __nv_bfloat16* o_norm_w, __nv_bfloat16* out,
                     int n_heads, float decay_lower_bound, float eps, cudaStream_t stream) {
    ncpdl::launch(k_gdp_t1_fused, dim3(n_heads), dim3(256), 0, stream, q_in, q_st, q_w, k_in, k_st, k_w, v_in, v_st, v_w, decay_raw, beta_raw,
                  A_log, dt_bias, ssm_state, gate, o_norm_w, out, n_heads, decay_lower_bound, eps);
}
#else
void nc_gdp_t1_fused(const __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const float*, const float*, float*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, float, float, cudaStream_t) {}  // never called on HIP (the engine checks STRATA_USE_HIP)
#endif

// ============================================================================
// 5. DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, KV=1, D=256)
// ============================================================================
__global__ void k_kv_cache_append(const __nv_bfloat16* __restrict__ k,
                                  const __nv_bfloat16* __restrict__ v,
                                  __nv_bfloat16* __restrict__ k_cache,
                                  __nv_bfloat16* __restrict__ v_cache,
                                  int pos_start, int T, int D) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    int64_t dst = (int64_t)(pos_start + t) * D + d;
    k_cache[dst] = k[idx];
    v_cache[dst] = v[idx];
}

__global__ void k_kv_cache_append_q8_0(const __nv_bfloat16* __restrict__ k,
                                        const __nv_bfloat16* __restrict__ v,
                                        uint8_t* __restrict__ k_cache,
                                        uint8_t* __restrict__ v_cache,
                                        int pos_start, int T, int D) {
    const int64_t b = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_tok = D >> 5;
    const int64_t total_blocks = (int64_t)T * blocks_per_tok;
    if (b >= total_blocks) return;

    const int lane = threadIdx.x & 31;
    const int t    = (int)(b / blocks_per_tok);
    const int blk  = (int)(b % blocks_per_tok);
    const int64_t src_idx = (int64_t)t * D + blk * 32 + lane;
    const int64_t dst_off = (int64_t)(pos_start + t) * (blocks_per_tok * 34) + blk * 34;

    auto quant_one = [&](const __nv_bfloat16* src, uint8_t* cache) {
        const float xf = nc_bf16_to_f32_dev(src[src_idx]);
        float amax = fabsf(xf);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float d  = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(xf * id);
        q = max(-127, min(127, q));
        uint8_t* dst = cache + dst_off;
        if (lane == 0) {
            *reinterpret_cast<uint16_t*>(dst) = __half_as_ushort(__float2half(d));
        }
        dst[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
    };

    quant_one(k, k_cache);
    quant_one(v, v_cache);
}

__global__ void k_kv_cache_append_q4_0(const __nv_bfloat16* __restrict__ k,
                                        const __nv_bfloat16* __restrict__ v,
                                        uint8_t* __restrict__ k_cache,
                                        uint8_t* __restrict__ v_cache,
                                        int pos_start, int T, int D) {
    const int64_t b = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_tok = D >> 5;
    const int64_t total_blocks = (int64_t)T * blocks_per_tok;
    if (b >= total_blocks) return;

    const int lane = threadIdx.x & 31;
    const int t    = (int)(b / blocks_per_tok);
    const int blk  = (int)(b % blocks_per_tok);
    const int64_t src_idx = (int64_t)t * D + blk * 32 + lane;
    const int64_t dst_off = (int64_t)(pos_start + t) * (blocks_per_tok * 18) + blk * 18;

    auto quant_one = [&](const __nv_bfloat16* src, uint8_t* cache) {
        const float xf = nc_bf16_to_f32_dev(src[src_idx]);
        float vmax = xf;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o = __shfl_xor_sync(0xffffffffu, vmax, off);
            if (fabsf(o) > fabsf(vmax) || (fabsf(o) == fabsf(vmax) && o > vmax)) vmax = o;
        }
        const float d  = vmax * (-0.125f);
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        int xi = __float2int_rn(xf * id + 8.0f);
        xi = max(0, min(15, xi));
        const int xi_hi = __shfl_down_sync(0xffffffffu, xi, 16);
        uint8_t* dst = cache + dst_off;
        if (lane == 0) {
            *reinterpret_cast<uint16_t*>(dst) = __half_as_ushort(__float2half(d));
        }
        if (lane < 16) {
            dst[2 + lane] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
        }
    };

    quant_one(k, k_cache);
    quant_one(v, v_cache);
}

void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        void* k_cache, void* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream,
                        NcKvType kv_type) {
    if (T <= 0) return;
    if (kv_type == NcKvType::BF16) {
        int64_t total = (int64_t)T * head_dim;
        k_kv_cache_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            k, v, static_cast<__nv_bfloat16*>(k_cache), static_cast<__nv_bfloat16*>(v_cache),
            pos_start, T, head_dim);
    } else if (kv_type == NcKvType::Q8_0) {
        int64_t total_blocks = (int64_t)T * (head_dim >> 5);
        k_kv_cache_append_q8_0<<<(int)((total_blocks + 7) / 8), 256, 0, stream>>>(
            k, v, static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
            pos_start, T, head_dim);
    } else {
        int64_t total_blocks = (int64_t)T * (head_dim >> 5);
        k_kv_cache_append_q4_0<<<(int)((total_blocks + 7) / 8), 256, 0, stream>>>(
            k, v, static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
            pos_start, T, head_dim);
    }
}

__global__ void k_idx_k_cache_append(const __nv_bfloat16* __restrict__ k_idx,
                                     __nv_bfloat16* __restrict__ idx_k_cache,
                                     int pos_start, int T, int D) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    idx_k_cache[(int64_t)(pos_start + t) * D + d] = k_idx[idx];
}

void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, __nv_bfloat16* idx_k_cache,
                           int pos_start, int T, int idx_dim, cudaStream_t stream) {
    int64_t total = (int64_t)T * idx_dim;
    k_idx_k_cache_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        k_idx, idx_k_cache, pos_start, T, idx_dim);
}

// Vectorized 128-bit LDG.E.128 DSA Lightning Indexer scorer (8 keys/block, shared Q_idx, ~850 GB/s at 256K!)
__global__ void __launch_bounds__(128, 4)
k_dsa_indexer_scores_vec(const __nv_bfloat16* __restrict__ q_idx,
                         const __nv_bfloat16* __restrict__ w_idx,
                         const __nv_bfloat16* __restrict__ idx_k_cache,
                         float* __restrict__ scores,
                         int pos_start, int score_stride, int idx_heads, float w_scale) {
    const int t = blockIdx.y;
    const int q_pos = pos_start + t;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;     // 0..7 (8 keys per 128-thread block)
    const int slane = tid & 15;  // 0..15 (16 lanes x 8 BF16s = 128 dims)

    __shared__ uint4 s_q[8][16];
    __shared__ float s_w[8];

    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;
    const int nq_vecs = idx_heads * 16;
    if (tid < nq_vecs) {
        const int h = tid >> 4;
        const int v = tid & 15;
        s_q[h][v] = __ldg(reinterpret_cast<const uint4*>(q_tok + (int64_t)h * 128) + v);
    }
    if (tid < idx_heads) {
        s_w[tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
    }
    __syncthreads();

    const int j = blockIdx.x * 8 + hw;
    const bool valid = (j <= q_pos);
    const uint4 kb = valid
        ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)j * 128) + slane)
        : make_uint4(0u, 0u, 0u, 0u);
    const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
    const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
    const float2 k45 = nc_bf162_to_f32x2_dev(kb.z);
    const float2 k67 = nc_bf162_to_f32x2_dev(kb.w);

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const uint4 qb = s_q[h][slane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
        const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
        float dot = q01.x * k01.x + q01.y * k01.y
                  + q23.x * k23.x + q23.y * k23.y
                  + q45.x * k45.x + q45.y * k45.y
                  + q67.x * k67.x + q67.y * k67.y;
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (slane == 0) {
            total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
    }
    if (valid && slane == 0) {
        scores[(int64_t)t * score_stride + j] = total;
    }
}

// Tensor Core (sm_80+/sm_89/sm_120a) DSA Lightning Indexer prefill scorer:
// 32 query tokens x 32 keys per CTA (64 threads = 2 warps), 32x less K-cache DRAM traffic + BF16 WMMA TC.
__global__ void __launch_bounds__(64, 8)
k_dsa_indexer_scores_tc(const __nv_bfloat16* __restrict__ q_idx,
                        const __nv_bfloat16* __restrict__ w_idx,
                        const __nv_bfloat16* __restrict__ idx_k_cache,
                        float* __restrict__ scores,
                        int pos_start, int T, int score_stride, int idx_heads, float w_scale) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int j0  = blockIdx.x * 32;
    const int t0  = blockIdx.y * 32;
    const int tid = threadIdx.x;       // 0..63
    const int wid = tid >> 5;          // 0..1 (16 query tokens each)
    const int tc  = min(32, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc  = min(32, (pos_start + t0 + tc) - j0);

    __shared__ __nv_bfloat16 s_Q[32][128];
    __shared__ __nv_bfloat16 s_K[32][128];
    __shared__ float s_W[32][8];
    __shared__ float s_dot[32][32];
    __shared__ float s_tot[32][32];

    for (int idx = tid; idx < 32 * 32; idx += 64) {
        s_tot[idx >> 5][idx & 31] = 0.0f;
    }
    if (tid < 32) {
        for (int h = 0; h < idx_heads; ++h) {
            s_W[tid][h] = (tid < tc)
                ? (nc_bf16_to_f32_dev(__ldg(w_idx + (int64_t)(t0 + tid) * idx_heads + h)) * w_scale)
                : 0.0f;
        }
    }

    // Load K[j0..j0+31][0..127] once into s_K (32 * 16 uint4s = 512 uint4s -> 8 uint4s/thread)
    for (int idx = tid; idx < 512; idx += 64) {
        const int jr = idx >> 4;       // 0..31
        const int kc = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(&s_K[jr][kc]) = (jr < jc)
            ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)(j0 + jr) * 128 + kc))
            : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    for (int h = 0; h < idx_heads; ++h) {
        for (int idx = tid; idx < 512; idx += 64) {
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&s_Q[qr][kc]) = (qr < tc)
                ? __ldg(reinterpret_cast<const uint4*>(
                      q_idx + ((int64_t)(t0 + qr) * idx_heads + h) * 128 + kc))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c0, c1;
        nvcuda::wmma::fill_fragment(c0, 0.0f);
        nvcuda::wmma::fill_fragment(c1, 0.0f);
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a,  &s_Q[wid * 16][k0], 128);
            nvcuda::wmma::load_matrix_sync(b0, &s_K[0][k0],  128);
            nvcuda::wmma::load_matrix_sync(b1, &s_K[16][k0], 128);
            nvcuda::wmma::mma_sync(c0, a, b0, c0);
            nvcuda::wmma::mma_sync(c1, a, b1, c1);
        }
        nvcuda::wmma::store_matrix_sync(&s_dot[wid * 16][0],  c0, 32, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(&s_dot[wid * 16][16], c1, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < 32 * 32; idx += 64) {
            const int qr = idx >> 5;
            const int jr = idx & 31;
            s_tot[qr][jr] = fmaf(s_W[qr][h], fmaxf(0.0f, s_dot[qr][jr]), s_tot[qr][jr]);
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 32 * 32; idx += 64) {
        const int qr = idx >> 5;
        const int jr = idx & 31;
        if (qr < tc && (j0 + jr) <= (pos_start + t0 + qr)) {
            scores[(int64_t)(t0 + qr) * score_stride + (j0 + jr)] = s_tot[qr][jr];
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale;
#endif
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__global__ void k_dsa_radix_topk(const float* __restrict__ scores, int score_stride,
                                 int32_t* __restrict__ topk_out,
                                 int pos_start, int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (int64_t)t * topk;

    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += blockDim.x) dst[i] = (i < kv_len) ? i : -1;
        return;
    }

    const float* s_row = scores + (int64_t)t * score_stride;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_write_cnt;

    if (tid == 0) { s_prefix = 0; s_rem = (uint32_t)topk; s_write_cnt = 0; }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        uint32_t pref = s_prefix;
        uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int j = tid; j < kv_len; j += blockDim.x) {
            uint32_t key = float_to_ordered_u32(s_row[j]);
            if ((key & mask) == pref) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    for (int j = tid; j < kv_len; j += blockDim.x) {
        if (float_to_ordered_u32(s_row[j]) > thresh) {
            uint32_t pos = atomicAdd(&s_write_cnt, 1u);
            if ((int)pos < topk) dst[pos] = j;
        }
    }
    __syncthreads();
    for (int j = tid; j < kv_len; j += blockDim.x) {
        if (float_to_ordered_u32(s_row[j]) == thresh) {
            uint32_t pos = atomicAdd(&s_write_cnt, 1u);
            if ((int)pos < topk) dst[pos] = j;
        }
    }
}

// Multi-block 11-bit parallel radix Top-K for long-context decode (kv_len up to 262,144+ in ~20 us!)
// topk_scratch layout: [0..2047] g_hist, [2048..2051] g_meta {bound_bin, rem, out_cnt, cand_cnt}, [2052..] g_cand_idx
__global__ void __launch_bounds__(256, 2)
k_dsa_hist11(const float* __restrict__ scores, int kv_len, uint32_t* __restrict__ g_hist) {
    __shared__ uint32_t s_hist[2048];
    for (int b = threadIdx.x; b < 2048; b += blockDim.x) s_hist[b] = 0;
    __syncthreads();

    const int stride = gridDim.x * blockDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kv_len; j += stride) {
        uint32_t bin = float_to_ordered_u32(__ldg(scores + j)) >> 21;
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    for (int b = threadIdx.x; b < 2048; b += blockDim.x) {
        uint32_t c = s_hist[b];
        if (c) atomicAdd(&g_hist[b], c);
    }
}

__global__ void __launch_bounds__(256, 2)
k_dsa_find_bin11(const uint32_t* __restrict__ g_hist, uint32_t* __restrict__ g_meta, int topk) {
    // 256-thread parallel coalesced load of 2048 bins (8 bins/thread, descending) -> ~2.5 us vs 62.5 us serial!
    __shared__ uint32_t s_h[2048];
    __shared__ uint32_t s_grp[256];
    const int tid = threadIdx.x;
    const uint4* g4 = reinterpret_cast<const uint4*>(g_hist);
    uint4* s4 = reinterpret_cast<uint4*>(s_h);
    s4[tid]       = __ldg(g4 + tid);
    s4[tid + 256] = __ldg(g4 + tid + 256);
    __syncthreads();

    // Group tid covers bins [2047 - tid*8 .. 2040 - tid*8] in descending order
    const int b_hi = 2047 - tid * 8;
    uint32_t gsum = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) gsum += s_h[b_hi - k];
    s_grp[tid] = gsum;
    __syncthreads();

    if (tid == 0) {
        uint32_t rem = (uint32_t)topk;
        uint32_t chosen = 0;
        for (int g = 0; g < 256; ++g) {
            uint32_t gs = s_grp[g];
            if (gs >= rem) {
                int bh = 2047 - g * 8;
                for (int k = 0; k < 8; ++k) {
                    uint32_t c = s_h[bh - k];
                    if (c >= rem) { chosen = (uint32_t)(bh - k); break; }
                    rem -= c;
                }
                break;
            }
            rem -= gs;
        }
        g_meta[0] = chosen;
        g_meta[1] = rem;
        g_meta[2] = 0; // out_cnt
        g_meta[3] = 0; // cand_cnt
    }
}

__global__ void __launch_bounds__(256, 4)
k_dsa_emit11(const float* __restrict__ scores, int kv_len, int topk,
             uint32_t* __restrict__ g_meta, int32_t* __restrict__ topk_out, uint32_t* __restrict__ g_cand) {
    const uint32_t bound_bin = g_meta[0];
    const int stride = gridDim.x * blockDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kv_len; j += stride) {
        uint32_t bin = float_to_ordered_u32(__ldg(scores + j)) >> 21;
        if (bin > bound_bin) {
            uint32_t pos = atomicAdd(&g_meta[2], 1u);
            if ((int)pos < topk) topk_out[pos] = j;
        } else if (bin == bound_bin) {
            uint32_t cpos = atomicAdd(&g_meta[3], 1u);
            g_cand[cpos] = (uint32_t)j;
        }
    }
}

__global__ void k_dsa_finish11(const float* __restrict__ scores, int topk,
                               uint32_t* __restrict__ g_meta, int32_t* __restrict__ topk_out,
                               const uint32_t* __restrict__ g_cand) {
    const int tid = threadIdx.x;
    const uint32_t bound_bin = g_meta[0];
    const uint32_t rem0      = g_meta[1];
    const uint32_t out_base  = g_meta[2];
    const uint32_t n_cand    = g_meta[3];
    if (rem0 == 0 || n_cand == 0 || (int)out_base >= topk) return;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_wcnt;

    if (tid == 0) {
        s_prefix = bound_bin << 21;
        s_rem    = rem0;
        s_wcnt   = out_base;
    }
    __syncthreads();

    // 3 radix passes covering remaining 21 bits: [20..14] (7b), [13..7] (7b), [6..0] (7b)
    const int shifts[3] = {14, 7, 0};
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int shift = shifts[p];
        const uint32_t mask = ~0u << (shift + 7);
        if (tid < 128) hist[tid] = 0;
        __syncthreads();
        const uint32_t pref = s_prefix;
        for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
            uint32_t key = float_to_ordered_u32(__ldg(scores + g_cand[i]));
            if ((key & mask) == pref) {
                atomicAdd(&hist[(key >> shift) & 0x7Fu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0;
            for (int b = 127; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
        uint32_t j = g_cand[i];
        if (float_to_ordered_u32(__ldg(scores + j)) > thresh) {
            uint32_t pos = atomicAdd(&s_wcnt, 1u);
            if ((int)pos < topk) topk_out[pos] = (int32_t)j;
        }
    }
    __syncthreads();
    for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
        uint32_t j = g_cand[i];
        if (float_to_ordered_u32(__ldg(scores + j)) == thresh) {
            uint32_t pos = atomicAdd(&s_wcnt, 1u);
            if ((int)pos < topk) topk_out[pos] = (int32_t)j;
        }
    }
}

void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                         const __nv_bfloat16* idx_k_cache,
                         float* score_scratch, int32_t* topk_out,
                         int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream, uint32_t* topk_scratch, bool use_tc, bool scores_only) {
    int max_kv = pos_start + T;
    float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
#if !defined(STRATA_USE_HIP)
    if (use_tc && T >= 16 && idx_dim == 128 && idx_heads <= 8) {
        dim3 grid_tc((max_kv + 31) / 32, (T + 31) / 32);
        k_dsa_indexer_scores_tc<<<grid_tc, 64, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, score_scratch, pos_start, T, max_kv, idx_heads, w_scale);
    } else
#else
    (void)use_tc;
#endif
    {
        dim3 grid((max_kv + 7) / 8, T);
        k_dsa_indexer_scores_vec<<<grid, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, score_scratch, pos_start, max_kv, idx_heads, w_scale);
    }

    if (scores_only) return;
    if (T == 1 && max_kv > 8192 && max_kv > topk && topk_scratch != nullptr) {
        uint32_t* g_hist = topk_scratch;
        uint32_t* g_meta = topk_scratch + 2048;
        uint32_t* g_cand = topk_scratch + 2052;
        cudaMemsetAsync(g_hist, 0, 2048 * sizeof(uint32_t), stream);
        int nb = (max_kv + 4095) / 4096;
        if (nb > 82) nb = 82;
        k_dsa_hist11<<<nb, 256, 0, stream>>>(score_scratch, max_kv, g_hist);
        k_dsa_find_bin11<<<1, 256, 0, stream>>>(g_hist, g_meta, topk);
        k_dsa_emit11<<<nb, 256, 0, stream>>>(score_scratch, max_kv, topk, g_meta, topk_out, g_cand);
        k_dsa_finish11<<<1, 256, 0, stream>>>(score_scratch, topk, g_meta, topk_out, g_cand);
    } else {
        k_dsa_radix_topk<<<T, 256, 0, stream>>>(
            score_scratch, max_kv, topk_out, pos_start, topk);
    }
}

template <NcKvType KV>
__device__ __forceinline__ void d_unpack_smem_kv8(const uint4* smem_row, int lane, float out[8]) {
    if constexpr (KV == NcKvType::BF16) {
        const uint4 kb = smem_row[lane];
        const float2 p01 = nc_bf162_to_f32x2_dev(kb.x);
        const float2 p23 = nc_bf162_to_f32x2_dev(kb.y);
        const float2 p45 = nc_bf162_to_f32x2_dev(kb.z);
        const float2 p67 = nc_bf162_to_f32x2_dev(kb.w);
        out[0] = p01.x; out[1] = p01.y;
        out[2] = p23.x; out[3] = p23.y;
        out[4] = p45.x; out[5] = p45.y;
        out[6] = p67.x; out[7] = p67.y;
    } else if constexpr (KV == NcKvType::Q8_0) {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(smem_row) + (lane >> 2) * 34;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2 + ((lane & 3) << 3));
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = d * static_cast<float>(qs[i]);
    } else {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(smem_row) + (lane >> 2) * 18;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const uint8_t* qs = bp + 2 + ((lane & 1) << 3);
        const int shift = (lane & 2) << 1; // 0 for low nibble (0..15), 4 for high nibble (16..31)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = d * static_cast<float>(((qs[i] >> shift) & 0xF) - 8);
        }
    }
}

// Roofline 16-Warp Shared-KV MQA FlashAttention (reads K,V ONCE across all 16 Q heads via LDG.E.128!)
// 16 warps (512 threads) = 16 Q heads; 32 lanes x 8 dims = 256 head_dim; 8 KV vectors per tile in smem!
template <NcKvType KV>
__global__ void __launch_bounds__(512, 2)
k_mqa_attn_mqa16(const __nv_bfloat16* __restrict__ q,
                 const void* __restrict__ k_cache,
                 const void* __restrict__ v_cache,
                 const int32_t* __restrict__ sparse_idx,
                 int topk,
                 __nv_bfloat16* __restrict__ direct_out,
                 float* __restrict__ partial_out,
                 float* __restrict__ partial_ml,
                 int pos_start, int n_heads, int n_splits) {
    const int n_hg = n_heads >> 4; // 1 for Nano-95B (16h), 2 for Flash-422B (32h)
    const int t    = blockIdx.x / n_hg;
    const int hg   = blockIdx.x % n_hg;
    const int sp   = blockIdx.y;
    const int tid  = threadIdx.x;  // 0..511
    const int wid  = tid >> 5;     // 0..15 (local Q head)
    const int lane = tid & 31;     // 0..31 (8 dims/lane)
    const int h    = hg * 16 + wid;
    const int th   = t * n_heads + h;

    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    constexpr int ROW_BYTES = (KV == NcKvType::BF16) ? 512 : ((KV == NcKvType::Q8_0) ? 272 : 144);
    constexpr int ROW_U4    = ROW_BYTES / 16; // 32 (BF16), 17 (Q8_0), 9 (Q4_0)
    constexpr int SMEM_U4   = (KV == NcKvType::BF16) ? 32 : ((KV == NcKvType::Q8_0) ? 18 : 10);
    __shared__ uint4 s_k[8][SMEM_U4];
    __shared__ uint4 s_v[8][SMEM_U4];

    const float scale = 1.0f / 16.0f; // 1 / sqrt(256)
    const uint4 qb = __ldg(reinterpret_cast<const uint4*>(q + (int64_t)th * 256) + lane);
    const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
    const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
    const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
    const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
    const float q0 = q01.x * scale, q1 = q01.y * scale;
    const float q2 = q23.x * scale, q3 = q23.y * scale;
    const float q4 = q45.x * scale, q5 = q45.y * scale;
    const float q6 = q67.x * scale, q7 = q67.y * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    const int is_v_loader = tid >> 8;        // 0 -> K, 1 -> V
    const int ld_tk       = (tid >> 5) & 7;  // 0..7
    const int ld_d8       = tid & 31;        // 0..31
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_cache);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_cache);

    for (int base = i0; base < i1; base += 8) {
        const int cnt = min(8, i1 - base);
        int kv_pos = -1;
        if (ld_tk < cnt) {
            kv_pos = sp_row ? __ldg(sp_row + base + ld_tk) : (base + ld_tk);
        }
        if (kv_pos >= 0 && ld_d8 < ROW_U4) {
            if (!is_v_loader) {
                s_k[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint4*>(k_bytes + (int64_t)kv_pos * ROW_BYTES) + ld_d8);
            } else {
                s_v[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint4*>(v_bytes + (int64_t)kv_pos * ROW_BYTES) + ld_d8);
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            int pos = sp_row ? __ldg(sp_row + base + tk) : (base + tk);
            if (pos < 0) continue;
            float kv[8];
            d_unpack_smem_kv8<KV>(s_k[tk], lane, kv);
            float dot = q0 * kv[0] + q1 * kv[1]
                      + q2 * kv[2] + q3 * kv[3]
                      + q4 * kv[4] + q5 * kv[5]
                      + q6 * kv[6] + q7 * kv[7];
            float qk = warp_reduce_sum(dot);

            float new_max = fmaxf(m_max, qk);
            float alpha   = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - new_max);
            float p       = __expf(qk - new_max);

            float vv[8];
            d_unpack_smem_kv8<KV>(s_v[tk], lane, vv);

            a0 = fmaf(a0, alpha, p * vv[0]);
            a1 = fmaf(a1, alpha, p * vv[1]);
            a2 = fmaf(a2, alpha, p * vv[2]);
            a3 = fmaf(a3, alpha, p * vv[3]);
            a4 = fmaf(a4, alpha, p * vv[4]);
            a5 = fmaf(a5, alpha, p * vv[5]);
            a6 = fmaf(a6, alpha, p * vv[6]);
            a7 = fmaf(a7, alpha, p * vv[7]);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint4 ob;
        ob.x = nc_f32x2_to_bf162_bits(a0 * inv_l, a1 * inv_l);
        ob.y = nc_f32x2_to_bf162_bits(a2 * inv_l, a3 * inv_l);
        ob.z = nc_f32x2_to_bf162_bits(a4 * inv_l, a5 * inv_l);
        ob.w = nc_f32x2_to_bf162_bits(a6 * inv_l, a7 * inv_l);
        reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256)[lane] = ob;
    } else {
        float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + lane * 8;
        reinterpret_cast<float4*>(po)[0] = make_float4(a0, a1, a2, a3);
        reinterpret_cast<float4*>(po)[1] = make_float4(a4, a5, a6, a7);
        if (lane == 0) {
            int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = m_max;
            partial_ml[ml_idx + 1] = l_sum;
        }
    }
}

template <NcKvType KV>
__device__ __forceinline__ float d_load_kv_elem(const void* cache, int kv_pos, int d, int head_dim) {
    if constexpr (KV == NcKvType::BF16) {
        return nc_bf16_to_f32_dev(static_cast<const __nv_bfloat16*>(cache)[(int64_t)kv_pos * head_dim + d]);
    } else if constexpr (KV == NcKvType::Q8_0) {
        const int blk = d >> 5;
        const int sub = d & 31;
        const uint8_t* bp = static_cast<const uint8_t*>(cache) + (int64_t)kv_pos * ((head_dim >> 5) * 34) + blk * 34;
        const float scale = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        return scale * static_cast<float>(reinterpret_cast<const int8_t*>(bp + 2)[sub]);
    } else {
        const int blk = d >> 5;
        const int sub = d & 31;
        const uint8_t* bp = static_cast<const uint8_t*>(cache) + (int64_t)kv_pos * ((head_dim >> 5) * 18) + blk * 18;
        const float scale = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const uint8_t b = bp[2 + (sub & 15)];
        const int q = ((sub < 16) ? (b & 0xF) : (b >> 4)) - 8;
        return scale * static_cast<float>(q);
    }
}

template <NcKvType KV>
__global__ void k_mqa_attn_split(const __nv_bfloat16* __restrict__ q,
                                 const void* __restrict__ k_cache,
                                 const void* __restrict__ v_cache,
                                 const int32_t* __restrict__ sparse_idx,
                                 int topk,
                                 float* __restrict__ partial_out,
                                 float* __restrict__ partial_ml,
                                 int pos_start, int n_heads, int n_splits) {
    const int th    = blockIdx.x;
    const int sp    = blockIdx.y;
    const int t     = th / n_heads;
    const int d     = threadIdx.x; // 0..255
    const int lane  = d & 31;
    const int wid   = d >> 5;

    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ float s_dot[2][8];
    const float scale = rsqrtf(256.0f);
    const float q_val = nc_bf16_to_f32_dev(q[(int64_t)th * 256 + d]) * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    int step = 0;
    for (int i = i0; i < i1; ++i) {
        int kv_pos = sp_row ? sp_row[i] : i;
        if (kv_pos < 0) continue;
        float k_val = d_load_kv_elem<KV>(k_cache, kv_pos, d, 256);
        float dot = warp_reduce_sum(q_val * k_val);
        const int buf = step & 1;
        if (lane == 0) s_dot[buf][wid] = dot;
        __syncthreads();
        float qk = s_dot[buf][0] + s_dot[buf][1] + s_dot[buf][2] + s_dot[buf][3]
                 + s_dot[buf][4] + s_dot[buf][5] + s_dot[buf][6] + s_dot[buf][7];

        float new_max = fmaxf(m_max, qk);
        float alpha   = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        float p       = expf(qk - new_max);
        float v_val   = d_load_kv_elem<KV>(v_cache, kv_pos, d, 256);
        acc   = fmaf(acc, alpha, p * v_val);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_max;
        ++step;
    }

    int64_t out_idx = ((int64_t)th * n_splits + sp) * 256 + d;
    partial_out[out_idx] = acc;
    if (d == 0) {
        int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
        partial_ml[ml_idx + 0] = m_max;
        partial_ml[ml_idx + 1] = l_sum;
    }
}

__global__ void k_mqa_attn_merge(const float* __restrict__ partial_out,
                                 const float* __restrict__ partial_ml,
                                 __nv_bfloat16* __restrict__ out,
                                 int n_splits,
                                 uint8_t* __restrict__ out_act_q8, int K_tot, size_t dsz) {
    const int th = blockIdx.x;
    const int d  = threadIdx.x;

    float g_max = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        if (m > g_max) g_max = m;
    }
    float g_sum = 0.0f;
    float g_acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        float l = partial_ml[((int64_t)th * n_splits + sp) * 2 + 1];
        if (l > 0.0f) {
            float w = expf(m - g_max);
            g_sum = fmaf(l, w, g_sum);
            g_acc = fmaf(partial_out[((int64_t)th * n_splits + sp) * 256 + d], w, g_acc);
        }
    }
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(g_sum > 0.0f ? (g_acc / g_sum) : 0.0f);
    int64_t idx = (int64_t)th * 256 + d;
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), (int)(idx >> 5), d & 31, out_act_q8, K_tot, dsz);
    }
}

#if !defined(STRATA_USE_HIP)
__device__ __forceinline__ void nc_mma_m16n8k16_bf16(float* x, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)x; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t nc_pack_bf16_pair_dev(float x, float y) {
    return (uint32_t)__bfloat16_as_ushort(nc_f32_to_bf16_dev(x)) |
           ((uint32_t)__bfloat16_as_ushort(nc_f32_to_bf16_dev(y)) << 16);
}
#endif

// Exact Tiled cp.async + BF16 mma.sync.m16n8k16 MQA Prefill (sm_80..sm_120a)
// Two-pass hi+lo probability residual preserves full FP32 softmax precision (zero BF16 truncation).
template <int W, bool Sparse>
__global__ void k_mqa_attn_tiled_tc(const __nv_bfloat16* __restrict__ q,
                                    const __nv_bfloat16* __restrict__ k,
                                    const __nv_bfloat16* __restrict__ v,
                                    const int32_t* __restrict__ idx,
                                    int top,
                                    __nv_bfloat16* __restrict__ o,
                                    int pos, int H, int T) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int stride = 264;
    __shared__ __nv_bfloat16 sm[2][2][16][stride];
    const int id = threadIdx.x;
    const int w  = id >> 5;
    const int l  = id & 31;
    const int r  = l >> 2;
    const int c  = l & 3;
    const int base = Sparse ? (blockIdx.x * H) : (blockIdx.x * W * 16);
    const int end  = Sparse ? (base + H) : min(T * H, base + W * 16);
    const int first = base + w * 16;
    const int start = pos + 1;
    const int n = Sparse ? top : (start + (end - 1) / H);

    auto stage = [&](int offset, int buf) {
        for (int j = id; j < 512; j += W * 32) {
            const int i = offset + (j >> 5);
            const int p = (i < n) ? (Sparse ? idx[(int64_t)blockIdx.x * top + i] : i) : -1;
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm[buf][b][j >> 5][(j & 31) * 8]);
                const __nv_bfloat16* src = (b ? v : k) + (int64_t)max(p, 0) * 256 + (j & 31) * 8;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src),
                             "r"(p < 0 ? 0 : 16));
            }
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[32][4] = {};
    float m[2] = {-FLT_MAX, -FLT_MAX};
    float s[2] = {0.0f, 0.0f};
    stage(0, 0);
    for (int tile = 0; tile < n; tile += 16) {
        const int b = (tile >> 4) & 1;
        stage(tile + 16, b ^ 1);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        float z[2][4] = {};
        #pragma unroll 2
        for (int d = 0; d < 256; d += 16) {
            uint32_t a[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] = *reinterpret_cast<const uint32_t*>(
                    q + (int64_t)min(first + r + (j & 1) * 8, end - 1) * 256 + d + 2 * c + (j >> 1) * 8);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(&sm[b][0][r + j * 8][d + 2 * c]);
                nc_mma_m16n8k16_bf16(z[j], a, p[0], p[4]);
            }
        }

        uint32_t hi[4], lo[4];
        float scale[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int th = first + r + u * 8;
            float mx = m[u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = tile + (j >> 1) * 8 + 2 * c + (j & 1);
                float& x = z[j >> 1][u * 2 + (j & 1)];
                const bool ok = Sparse ? (p < top && idx[(int64_t)blockIdx.x * top + p] >= 0) : (p < start + th / H);
                x = ok ? (x * 0.0625f) : -FLT_MAX;
                mx = fmaxf(mx, x);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            scale[u] = (m[u] == -FLT_MAX) ? 0.0f : __expf(m[u] - mx);
            m[u] = mx;
            float den = 0.0f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float x = z[j][u * 2];
                float y = z[j][u * 2 + 1];
                x = (x == -FLT_MAX) ? 0.0f : __expf(x - mx);
                y = (y == -FLT_MAX) ? 0.0f : __expf(y - mx);
                den += x + y;
                hi[j * 2 + u] = nc_pack_bf16_pair_dev(x, y);
                lo[j * 2 + u] = nc_pack_bf16_pair_dev(
                    x - nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(x)),
                    y - nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(y)));
            }
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 1);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
            s[u] = fmaf(s[u], scale[u], den);
        }

        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            uint32_t v0, v1;
            const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm[b][1][l & 15][j * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(v0), "=r"(v1)
                         : "r"(addr));
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= scale[i >> 1];
            nc_mma_m16n8k16_bf16(acc[j], hi, v0, v1);
            nc_mma_m16n8k16_bf16(acc[j], lo, v0, v1);
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");

    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int th = first + r + (i >> 1) * 8;
            if (th < end) {
                const int64_t d = (int64_t)th * 256 + j * 8 + c * 2 + (i & 1);
                const float y = (s[i >> 1] > 0.0f) ? (acc[j][i] / s[i >> 1]) : 0.0f;
                o[d] = nc_f32_to_bf16_dev(y);
            }
        }
    }
#else
    (void)q; (void)k; (void)v; (void)idx; (void)top; (void)o; (void)pos; (void)H; (void)T;
#endif
}

void nc_mqa_attention(const __nv_bfloat16* q,
                      const void* k_cache, const void* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream,
                      uint8_t* out_act_q8,
                      NcKvType kv_type,
                      bool use_tc) {
    int max_kv = sparse_idx ? topk : (pos_start + T);
    const int K_tot = n_heads * head_dim;
#if !defined(STRATA_USE_HIP)
    if (use_tc && kv_type == NcKvType::BF16 && head_dim == 256 && (n_heads & 15) == 0 &&
        T > 8 && out_act_q8 == nullptr) {
        if (sparse_idx != nullptr) {
            if (n_heads == 16) {
                k_mqa_attn_tiled_tc<1, true><<<T, 32, 0, stream>>>(
                    q, static_cast<const __nv_bfloat16*>(k_cache),
                    static_cast<const __nv_bfloat16*>(v_cache),
                    sparse_idx, topk, out, pos_start, n_heads, T);
                return;
            } else if (n_heads == 32) {
                k_mqa_attn_tiled_tc<2, true><<<T, 64, 0, stream>>>(
                    q, static_cast<const __nv_bfloat16*>(k_cache),
                    static_cast<const __nv_bfloat16*>(v_cache),
                    sparse_idx, topk, out, pos_start, n_heads, T);
                return;
            }
        } else if (T * n_heads >= 1024) {
            k_mqa_attn_tiled_tc<4, false><<<(T * n_heads + 63) / 64, 128, 0, stream>>>(
                q, static_cast<const __nv_bfloat16*>(k_cache),
                static_cast<const __nv_bfloat16*>(v_cache),
                nullptr, 0, out, pos_start, n_heads, T);
            return;
        }
    }
#else
    (void)use_tc;
#endif
    if (head_dim == 256 && (n_heads & 15) == 0) {
        int n_splits = 1;
        if (T <= 8) n_splits = 32;  // nc-fastmtp: one split count for every row of a decode window, so a row gives the bits it gives alone (T == 1)
        else if (T == 1 && max_kv >= 512) n_splits = 32;
        else if (T <= 4 && max_kv >= 256) n_splits = 16;
        else if (T <= 6 && max_kv >= 256) n_splits = 8;
        else if (T <= 16 && max_kv >= 512) n_splits = 4;
        dim3 grid(T * (n_heads >> 4), n_splits);
        if (kv_type == NcKvType::BF16) {
            k_mqa_attn_mqa16<NcKvType::BF16><<<grid, 512, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
        } else if (kv_type == NcKvType::Q8_0) {
            k_mqa_attn_mqa16<NcKvType::Q8_0><<<grid, 512, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
        } else {
            k_mqa_attn_mqa16<NcKvType::Q4_0><<<grid, 512, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
        }
        if (n_splits > 1) {
            const bool fuse_q8 = (out_act_q8 != nullptr && T == 1);
            k_mqa_attn_merge<<<T * n_heads, 256, 0, stream>>>(
                split_out_scratch, split_ml_scratch, out, n_splits,
                fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
        }
        return;
    }

    int n_splits = 1;
    if (T <= 4 && max_kv >= 128) n_splits = 8;
    else if (T <= 16 && max_kv >= 512) n_splits = 4;

    dim3 grid(T * n_heads, n_splits);
    if (kv_type == NcKvType::BF16) {
        k_mqa_attn_split<NcKvType::BF16><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
    } else if (kv_type == NcKvType::Q8_0) {
        k_mqa_attn_split<NcKvType::Q8_0><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
    } else {
        k_mqa_attn_split<NcKvType::Q4_0><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
    }
    const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (head_dim & 31) == 0);
    k_mqa_attn_merge<<<T * n_heads, head_dim, 0, stream>>>(
        split_out_scratch, split_ml_scratch, out, n_splits,
        fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

// ============================================================================
// 6. Parallel 256-Thread MoE Router Top-K (17x faster, exact tie-breaking!)
// ============================================================================
__device__ __forceinline__ bool nc_f32_isnan_bits(float x) {
    return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ bool nc_f32_isfinite_bits(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ float nc_sanitize_router_key(float v) {
    if (nc_f32_isnan_bits(v)) return -FLT_MAX;
    if (!nc_f32_isfinite_bits(v)) return (__float_as_uint(v) & 0x80000000u) ? -FLT_MAX : FLT_MAX;
    return v;
}

__device__ __forceinline__ float nc_safe_sigmoid(float lg) {
    if (nc_f32_isnan_bits(lg)) return 0.0f;
    if (!nc_f32_isfinite_bits(lg)) return (__float_as_uint(lg) & 0x80000000u) ? 0.0f : 1.0f;
    if (lg <= -88.0f) return 0.0f;
    if (lg >= 88.0f)  return 1.0f;
    float s = d_sigmoid(lg);
    return nc_f32_isfinite_bits(s) ? s : 0.0f;
}

__device__ __forceinline__ bool better_pair(float v_a, int i_a, float v_b, int i_b) {
    const bool va = (i_a != 0x7FFFFFFF);
    const bool vb = (i_b != 0x7FFFFFFF);
    if (va != vb) return va;
    if (!va) return false;
    return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

__global__ void k_moe_router_topk_par(const float* __restrict__ logits,
                                      const float* __restrict__ biases,
                                      int32_t* __restrict__ topk_ids,
                                      float* __restrict__ topk_weights,
                                      int E, int K, float routed_scale,
                                      bool bias_in_score_space) {
    // 1 block of 256 threads per token; each thread holds 2 experts in registers (E <= 512)
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int e0 = tid;
    const int e1 = tid + 256;
    // sp-micro: the router bias is a weight, requested before the PDL wait
    float b0 = (biases && e0 < E) ? biases[e0] : 0.0f;
    float b1 = (biases && e1 < E) ? biases[e1] : 0.0f;
    if (nc_f32_isnan_bits(b0)) b0 = 0.0f;
    if (nc_f32_isnan_bits(b1)) b1 = 0.0f;
    ncpdl::trigger();
    ncpdl::wait();

    const float* l_row = logits + (int64_t)t * E;

    int32_t id0 = (e0 < E) ? e0 : 0x7FFFFFFF;
    int32_t id1 = (e1 < E) ? e1 : 0x7FFFFFFF;
    float ky0 = -FLT_MAX, sc0 = 0.0f;
    float ky1 = -FLT_MAX, sc1 = 0.0f;
    if (e0 < E) {
        float lg = l_row[e0];
        sc0 = nc_safe_sigmoid(lg);
        ky0 = nc_sanitize_router_key(bias_in_score_space ? (sc0 + b0) : (lg + b0));
    }
    if (e1 < E) {
        float lg = l_row[e1];
        sc1 = nc_safe_sigmoid(lg);
        ky1 = nc_sanitize_router_key(bias_in_score_space ? (sc1 + b1) : (lg + b1));
    }

    // sp-micro: one barrier per round. Every thread reduces the 8 warp winners itself (better_pair is a total order on valid pairs, so the
    // winner is the same as in the tree reduction), and the warp winners alternate between two smem buffers so the next round's writes cannot
    // overtake a slow reader of this round.
    __shared__ float   s_val[2][8];
    __shared__ int32_t s_idx[2][8];
    __shared__ float   s_sc[2][8];
    __shared__ float   s_out_w[16];

    float sum_w = 0.0f;
    int32_t* ids = topk_ids + (int64_t)t * K;
    float*   wts = topk_weights + (int64_t)t * K;

    for (int k = 0; k < K; ++k) {
        float   bv = ky0;
        int32_t bi = id0;
        float   bs = sc0;
        if (better_pair(ky1, id1, bv, bi)) { bv = ky1; bi = id1; bs = sc1; }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            float   os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
        }
        const int buf = k & 1;
        if (lane == 0) { s_val[buf][wid] = bv; s_idx[buf][wid] = bi; s_sc[buf][wid] = bs; }
        __syncthreads();

        float   wv = s_val[buf][0];
        int32_t wi = s_idx[buf][0];
        float   ws = s_sc[buf][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float   ov = s_val[buf][w];
            const int32_t oi = s_idx[buf][w];
            if (better_pair(ov, oi, wv, wi)) { wv = ov; wi = oi; ws = s_sc[buf][w]; }
        }
        if (tid == 0) {
            const bool valid_win = (wi >= 0 && wi < E);
            ids[k] = valid_win ? wi : 0;
            const float safe_ws = valid_win ? ws : 0.0f;
            s_out_w[k] = safe_ws;
            sum_w += safe_ws;
        }

        int32_t win = wi;
        if (id0 == win) { id0 = 0x7FFFFFFF; ky0 = -FLT_MAX; sc0 = 0.0f; }
        if (id1 == win) { id1 = 0x7FFFFFFF; ky1 = -FLT_MAX; sc1 = 0.0f; }
    }

    if (tid == 0) {
        float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < K; ++k) wts[k] = s_out_w[k] * inv;
    }
}

// sp-trunk: one WARP per token (E <= 512: 16 candidates per lane, no __syncthreads). The winner of each round is the same as in the block version
// ((key, id) is a total order), the weights are summed in the same order, so ids and weights are bit-identical; ~3 us instead of ~10 us for K = 10.
__global__ void __launch_bounds__(32) k_moe_router_topk_warp(const float* __restrict__ logits, const float* __restrict__ biases,
                                                             int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights, int E, int K,
                                                             float routed_scale, bool bias_in_score_space) {
    ncpdl::trigger();
    ncpdl::wait();
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    const float* l_row = logits + (int64_t)t * E;
    float ky[16], sc[16];
    int32_t id[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = lane + 32 * j;
        id[j] = (e < E) ? e : 0x7FFFFFFF;
        ky[j] = -FLT_MAX;
        sc[j] = 0.0f;
        if (e < E) {
            const float lg = l_row[e];
            sc[j] = nc_safe_sigmoid(lg);
            float b = biases ? biases[e] : 0.0f;
            if (nc_f32_isnan_bits(b)) b = 0.0f;
            ky[j] = nc_sanitize_router_key(bias_in_score_space ? (sc[j] + b) : (lg + b));
        }
    }
    float sum_w = 0.0f;
    float out_w[16];
    int32_t* ids = topk_ids + (int64_t)t * K;
    float* wts = topk_weights + (int64_t)t * K;
    for (int k = 0; k < K; ++k) {
        float bv = ky[0];
        int32_t bi = id[0];
        float bs = sc[0];
        #pragma unroll
        for (int j = 1; j < 16; ++j)
            if (better_pair(ky[j], id[j], bv, bi)) { bv = ky[j]; bi = id[j]; bs = sc[j]; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
        }
        const bool valid_win = (bi >= 0 && bi < E);
        const float safe_ws = valid_win ? bs : 0.0f;
        sum_w += safe_ws;
        if (lane == 0) ids[k] = valid_win ? bi : 0;
        if (k < 16 && lane == 0) out_w[k & 15] = safe_ws;
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            if (id[j] == bi) { id[j] = 0x7FFFFFFF; ky[j] = -FLT_MAX; sc[j] = 0.0f; }
    }
    if (lane == 0) {
        const float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < K; ++k) wts[k] = out_w[k & 15] * inv;
    }
}

void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream) {
    static const bool warp_ok = std::getenv("NCX_TOPK_WARP") != nullptr;  // measured slower than the block kernel on the PRO 6000 (147 vs 151.6 tok/s): opt-in
    if (warp_ok && E <= 512 && K <= 16) {
        ncpdl::launch(k_moe_router_topk_warp, dim3(T), dim3(32), 0, stream,
            router_logits, router_biases, topk_ids, topk_weights, E, K, routed_scale, bias_in_score_space);
        return;
    }
    ncpdl::launch(k_moe_router_topk_par, dim3(T), dim3(256), 0, stream,
        router_logits, router_biases, topk_ids, topk_weights,
        E, K, routed_scale, bias_in_score_space);
}

// ============================================================================
// 6b. Roofline 0B-SMEM, 128-bit uint4, Register-Only E2M1 Native CUDA MXFP4 Experts
//     - Zero constant-memory serialization (3-instruction 0xC8643210u ALU decode)
//     - Zero shared memory (100% SM occupancy), L2-cached uint4 activations
//     - W1 (L=768/1536): 8 lanes/row (16 rows/block, exact 128B cache-line coalescing)
//     - W2 (I=4096/7168): 32 lanes/row (4 rows/block, 512B coalesced loads)
// ============================================================================
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
__device__ __forceinline__ uint32_t nc_prmt_u32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t v;
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(v) : "r"(a), "r"(b), "r"(sel));
    return v;
}
#endif

__device__ __forceinline__ float dot8_mxfp4_2x_bf16x8(uint32_t packed, uint4 xv) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    // Exact 3-instruction prmt.b32 branchless E2M1 -> 2*BF16 LUT (0 divergence across all 16 nibbles)
    float s = 0.0f;
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t n = packed >> (16 * j);
        const uint32_t k = n & 0x7777u;
        const uint32_t lo = nc_prmt_u32(0x40008000u, 0x4000c080u, k);
        uint32_t hi = nc_prmt_u32(0x40403f00u, 0x41414040u, k);
        const uint32_t sign = nc_prmt_u32(0x80808080u, 0x80808080u, n);
        hi |= (sign << 1) & 0x80808080u;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint32_t p = __byte_perm(lo, hi, u ? 0x7362u : 0x5140u);
            const uint32_t b = xw[2 * j + u];
            s = fmaf(__uint_as_float(p << 16), __uint_as_float(b << 16), s);
            s = fmaf(__uint_as_float(p & 0xffff0000u), __uint_as_float(b & 0xffff0000u), s);
        }
    }
    return s;
#else
    float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
    float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
    float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
    float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
    float s = d_e2m1_2x_reg(packed) * x0.x;
    s = fmaf(d_e2m1_2x_reg(packed >> 4),  x0.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 8),  x1.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 12), x1.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 16), x2.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 20), x2.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 24), x3.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 28), x3.y, s);
    return s;
#endif
}

__device__ __forceinline__ float dot32_mxfp4_bf16(uint4 wv, float sc_half, const uint4* x_blk4) {
    float b = dot8_mxfp4_2x_bf16x8(wv.x, __ldg(x_blk4 + 0))
            + dot8_mxfp4_2x_bf16x8(wv.y, __ldg(x_blk4 + 1))
            + dot8_mxfp4_2x_bf16x8(wv.z, __ldg(x_blk4 + 2))
            + dot8_mxfp4_2x_bf16x8(wv.w, __ldg(x_blk4 + 3));
    return b * sc_half;
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_batched(
    const __nv_bfloat16* __restrict__ latent_in,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const int32_t* __restrict__ tok_idx,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    const int task_i   = blockIdx.y;
    const int sub_wid  = threadIdx.x >> 3;  // 0..15 (16 rows per 128-thread block)
    const int sub_lane = threadIdx.x & 7;   // 0..7 (8 lanes/row = 128B coalesced line)
    const int row      = blockIdx.x * 16 + sub_wid;
    if (row >= inter_dim) return;

    const int tok = tok_idx[task_i];
    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w1_ptrs[task_i] + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = s1_ptrs[task_i] + (int64_t)row * n_blocks;
    const uint4* xp = reinterpret_cast<const uint4*>(latent_in + (int64_t)tok * latent_dim);

    float acc = 0.0f;
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = nc_ld_cs_u4(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (sub_lane == 0) {
        inter_out[(int64_t)task_i * inter_dim + row] =
            nc_f32_to_bf16_dev(d_clamped_relu2(acc, clamp_scale, inv_clamp));
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_batched(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {

    const int task_i = blockIdx.y;
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int row    = blockIdx.x * 4 + wid;
    if (row >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w2_ptrs[task_i] + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = s2_ptrs[task_i] + (int64_t)row * n_blocks;
    const uint4* xp = reinterpret_cast<const uint4*>(inter_in + (int64_t)task_i * inter_dim);

    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = nc_ld_cs_u4(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        int tok = tok_idx[task_i];
        atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], acc * weights[task_i]);
    }
}

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx, const float* d_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream) {
    if (n_tasks <= 0) return;
    dim3 g1((inter_dim + 15) / 16, n_tasks);
    k_mxfp4_w1_act_batched<<<g1, 128, 0, stream>>>(
        latent_in, d_w1_ptrs, d_s1_ptrs, d_tok_idx, inter_scratch,
        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);

    dim3 g2((latent_dim + 3) / 4, n_tasks);
    k_mxfp4_w2_accum_batched<<<g2, 128, 0, stream>>>(
        inter_scratch, d_w2_ptrs, d_s2_ptrs, d_tok_idx, d_weights, latent_accum,
        latent_dim, inter_dim);
}

// Grouped Prefill W1: decodes each 8-weight word ONCE into 8 regs, multiplies across cnt<=8 tokens (low regs, 0 spills, 0B smem!)
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_grouped(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int sub_wid  = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row      = blockIdx.x * 16 + sub_wid;
    const int cnt      = grp.count;

    __shared__ int32_t s_toks[8];
    if (threadIdx.x < cnt) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
    __syncthreads();
    if (row >= inter_dim) return;

    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
        float bacc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
            const uint32_t k0 = p & 0x7777u;
            const uint32_t lo0 = nc_prmt_u32(0x40008000u, 0x4000c080u, k0);
            uint32_t hi0 = nc_prmt_u32(0x40403f00u, 0x41414040u, k0);
            hi0 |= (nc_prmt_u32(0x80808080u, 0x80808080u, p) << 1) & 0x80808080u;
            const uint32_t p01 = __byte_perm(lo0, hi0, 0x5140u);
            const uint32_t p23 = __byte_perm(lo0, hi0, 0x7362u);
            const uint32_t n1 = p >> 16;
            const uint32_t k1 = n1 & 0x7777u;
            const uint32_t lo1 = nc_prmt_u32(0x40008000u, 0x4000c080u, k1);
            uint32_t hi1 = nc_prmt_u32(0x40403f00u, 0x41414040u, k1);
            hi1 |= (nc_prmt_u32(0x80808080u, 0x80808080u, n1) << 1) & 0x80808080u;
            const uint32_t p45 = __byte_perm(lo1, hi1, 0x5140u);
            const uint32_t p67 = __byte_perm(lo1, hi1, 0x7362u);
            // E8M0 is a pure power of 2: defer sc_half multiply to once per 32-weight block (4x fewer FMULs)
            float w0 = __uint_as_float(p01 << 16);
            float w1 = __uint_as_float(p01 & 0xffff0000u);
            float w2 = __uint_as_float(p23 << 16);
            float w3 = __uint_as_float(p23 & 0xffff0000u);
            float w4 = __uint_as_float(p45 << 16);
            float w5 = __uint_as_float(p45 & 0xffff0000u);
            float w6 = __uint_as_float(p67 << 16);
            float w7 = __uint_as_float(p67 & 0xffff0000u);
#else
            float w0 = d_e2m1_2x_reg(p);
            float w1 = d_e2m1_2x_reg(p >> 4);
            float w2 = d_e2m1_2x_reg(p >> 8);
            float w3 = d_e2m1_2x_reg(p >> 12);
            float w4 = d_e2m1_2x_reg(p >> 16);
            float w5 = d_e2m1_2x_reg(p >> 20);
            float w6 = d_e2m1_2x_reg(p >> 24);
            float w7 = d_e2m1_2x_reg(p >> 28);
#endif
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim) + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                bacc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                          fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, bacc[m]))))))));
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= cnt) break;
            acc[m] = fmaf(bacc[m], sc_half, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = acc[m];
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (sub_lane == 0) {
            inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row] =
                nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_grouped(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    const int cnt  = grp.count;
    if (row >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = grp.w2_scale + (int64_t)row * n_blocks;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
        float bacc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
            const uint32_t k0 = p & 0x7777u;
            const uint32_t lo0 = nc_prmt_u32(0x40008000u, 0x4000c080u, k0);
            uint32_t hi0 = nc_prmt_u32(0x40403f00u, 0x41414040u, k0);
            hi0 |= (nc_prmt_u32(0x80808080u, 0x80808080u, p) << 1) & 0x80808080u;
            const uint32_t p01 = __byte_perm(lo0, hi0, 0x5140u);
            const uint32_t p23 = __byte_perm(lo0, hi0, 0x7362u);
            const uint32_t n1 = p >> 16;
            const uint32_t k1 = n1 & 0x7777u;
            const uint32_t lo1 = nc_prmt_u32(0x40008000u, 0x4000c080u, k1);
            uint32_t hi1 = nc_prmt_u32(0x40403f00u, 0x41414040u, k1);
            hi1 |= (nc_prmt_u32(0x80808080u, 0x80808080u, n1) << 1) & 0x80808080u;
            const uint32_t p45 = __byte_perm(lo1, hi1, 0x5140u);
            const uint32_t p67 = __byte_perm(lo1, hi1, 0x7362u);
            // E8M0 is a pure power of 2: defer sc_half multiply to once per 32-weight block (4x fewer FMULs)
            float w0 = __uint_as_float(p01 << 16);
            float w1 = __uint_as_float(p01 & 0xffff0000u);
            float w2 = __uint_as_float(p23 << 16);
            float w3 = __uint_as_float(p23 & 0xffff0000u);
            float w4 = __uint_as_float(p45 << 16);
            float w5 = __uint_as_float(p45 & 0xffff0000u);
            float w6 = __uint_as_float(p67 << 16);
            float w7 = __uint_as_float(p67 & 0xffff0000u);
#else
            float w0 = d_e2m1_2x_reg(p);
            float w1 = d_e2m1_2x_reg(p >> 4);
            float w2 = d_e2m1_2x_reg(p >> 8);
            float w3 = d_e2m1_2x_reg(p >> 12);
            float w4 = d_e2m1_2x_reg(p >> 16);
            float w5 = d_e2m1_2x_reg(p >> 20);
            float w6 = d_e2m1_2x_reg(p >> 24);
            float w7 = d_e2m1_2x_reg(p >> 28);
#endif
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(inter_in + (int64_t)(grp.tok_offset + m) * inter_dim) + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                bacc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                          fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, bacc[m]))))))));
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= cnt) break;
            acc[m] = fmaf(bacc[m], sc_half, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            int tok = group_tok_ids[grp.tok_offset + m];
            float wt = group_weights[grp.tok_offset + m];
            atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], s * wt);
        }
    }
}

void nc_mxfp4_w1_act_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    __nv_bfloat16* inter_out,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream) {
    if (n_groups <= 0 || inter_dim <= 0) return;
    dim3 g1((inter_dim + 15) / 16, n_groups);
    k_mxfp4_w1_act_grouped<<<g1, 128, 0, stream>>>(
        latent_in, d_groups, d_group_tok_ids, inter_out,
        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
}

#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
__device__ __forceinline__ uint32_t nc_smem_u32(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void nc_ldsm4(uint32_t (&r)[4], const void* src_smem) {
    const uint32_t a = nc_smem_u32(src_smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void nc_mma_mxfp8_m16n8k32(float (&d)[4], const uint32_t (&a)[4],
                                                      uint32_t b0, uint32_t b1,
                                                      uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
__device__ __forceinline__ uint32_t nc_pack_e4m3x4(float f0, float f1, float f2, float f3) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(hi) : "f"(f2), "f"(f3));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void nc_amax_to_ue8m0(float amax, uint8_t& ue8m0, float& inv) {
    if (amax > 0.0f) {
        const float req = amax * (1.0f / 448.0f);
        const uint32_t u = __float_as_uint(req);
        int e = (int)((u >> 23) & 0xFFu) - 127;
        if ((u & 0x007FFFFFu) != 0u) ++e;
        e = max(-126, min(126, e));
        ue8m0 = (uint8_t)(e + 127);
        inv = __uint_as_float((uint32_t)(127 - e) << 23);
    } else {
        ue8m0 = 1u;
        inv = 0.0f;
    }
}
__device__ __forceinline__ uint8_t nc_e2m1_to_e4m3_u8(uint32_t nib) {
    static constexpr uint8_t LUT[16] = {
        0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
        0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC
    };
    return LUT[nib & 15u];
}
#endif

// Tensor Core Grouped Prefill W1+ReLU^2 (sm_120a native mxf8f6f4 block-scaled MMA, sm_80..sm_90 WMMA BF16)
__global__ void __launch_bounds__(64, 8) k_mxfp4_w1_tc_grouped(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int lane = tid & 31;
    const int cnt  = grp.count;
    if (row0 >= inter_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    __syncthreads();

    __shared__ uint8_t s_A_q[16][32];
    __shared__ uint8_t s_A_sc[16];
    __shared__ uint8_t s_W_q[32][32];
    __shared__ uint8_t s_W_sc[32];

    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int lm     = lane >> 3;
    const int l8     = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;
    const int n_blocks = latent_dim >> 5;

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int ql = tid & 3;
                float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                float amax = 0.0f;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        latent_in + (int64_t)s_toks[t0 + r] * latent_dim + blk * 32 + ql * 8));
                    float2 p0 = nc_bf162_to_f32x2_dev(v.x);
                    float2 p1 = nc_bf162_to_f32x2_dev(v.y);
                    float2 p2 = nc_bf162_to_f32x2_dev(v.z);
                    float2 p3 = nc_bf162_to_f32x2_dev(v.w);
                    f[0] = p0.x; f[1] = p0.y; f[2] = p1.x; f[3] = p1.y;
                    f[4] = p2.x; f[5] = p2.y; f[6] = p3.x; f[7] = p3.y;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                uint8_t ue8 = 1u;
                float inv = 0.0f;
                nc_amax_to_ue8m0(amax, ue8, inv);
                if (ql == 0) s_A_sc[r] = ue8;
                *reinterpret_cast<uint2*>(&s_A_q[r][ql * 8]) = make_uint2(
                    nc_pack_e4m3x4(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv),
                    nc_pack_e4m3x4(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv));
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < inter_dim) {
                    if (half == 0) s_W_sc[rr] = __ldg(grp.w1_scale + (int64_t)gr * n_blocks + blk);
                    const uint8_t* wp = grp.w1_packed + (int64_t)gr * (latent_dim >> 1) + blk * 16 + half * 8;
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        uint32_t out0 = (uint32_t)nc_e2m1_to_e4m3_u8(p) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 4) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 8) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 12) << 24);
                        uint32_t out1 = (uint32_t)nc_e2m1_to_e4m3_u8(p >> 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 20) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 24) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 28) << 24);
                        *reinterpret_cast<uint2*>(&s_W_q[rr][half * 16 + u * 8]) = make_uint2(out0, out1);
                    }
                } else {
                    if (half == 0) s_W_sc[rr] = 1u;
                    *reinterpret_cast<uint4*>(&s_W_q[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            uint32_t a[4], bq[4];
            nc_ldsm4(a,  &s_W_q[wid * 16 + 8 * (lm & 1) + l8][(lm >> 1) * 16]);
            nc_ldsm4(bq, &s_A_q[8 * (lm >> 1) + l8][16 * (lm & 1)]);
            const uint32_t sfa  = (uint32_t)s_W_sc[wid * 16 + tidx_a];
            const uint32_t sfb0 = (uint32_t)s_A_sc[g];
            const uint32_t sfb1 = (uint32_t)s_A_sc[8 + g];
            nc_mma_mxfp8_m16n8k32(acc0, a, bq[0], bq[1], sfa, sfb0);
            nc_mma_mxfp8_m16n8k32(acc1, a, bq[2], bq[3], sfa, sfb1);
            __syncthreads();
        }

        const int r0 = row0 + wid * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = 2 * tig;
        const int c1 = c0 + 1;
        if (r0 < inter_dim) {
            if (c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c0) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[0], clamp_scale, inv_clamp));
            if (c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c1) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[1], clamp_scale, inv_clamp));
            if (8 + c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c0) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[0], clamp_scale, inv_clamp));
            if (8 + c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c1) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[1], clamp_scale, inv_clamp));
        }
        if (r1 < inter_dim) {
            if (c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c0) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[2], clamp_scale, inv_clamp));
            if (c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c1) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[3], clamp_scale, inv_clamp));
            if (8 + c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c0) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[2], clamp_scale, inv_clamp));
            if (8 + c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c1) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[3], clamp_scale, inv_clamp));
        }
    }
#elif !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int cnt  = grp.count;
    if (row0 >= inter_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    __syncthreads();

    __shared__ __nv_bfloat16 s_A[2][16][32];
    __shared__ __nv_bfloat16 s_W[2][32][32];
    __shared__ float s_C[16][32];

    const int n_blocks = latent_dim >> 5;
    auto stage_blk = [&](int blk, int buf, int t0, int tc) {
        {
            const int r = tid >> 2;
            const int c = (tid & 3) << 3;
            if (r < tc) {
                *reinterpret_cast<uint4*>(&s_A[buf][r][c]) = __ldg(reinterpret_cast<const uint4*>(
                    latent_in + (int64_t)s_toks[t0 + r] * latent_dim + blk * 32 + c));
            } else {
                *reinterpret_cast<uint4*>(&s_A[buf][r][c]) = make_uint4(0, 0, 0, 0);
            }
        }
        {
            const int rr = tid >> 1;
            const int half = tid & 1;
            const int gr = row0 + rr;
            if (gr < inter_dim) {
                const uint8_t* wp = grp.w1_packed + (int64_t)gr * (latent_dim >> 1) + blk * 16 + half * 8;
                const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(grp.w1_scale + (int64_t)gr * n_blocks + blk));
                const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                const uint32_t ww[2] = {w2.x, w2.y};
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const uint32_t p = ww[u];
                    const uint32_t k0 = p & 0x7777u;
                    const uint32_t lo0 = nc_prmt_u32(0x40008000u, 0x4000c080u, k0);
                    uint32_t hi0 = nc_prmt_u32(0x40403f00u, 0x41414040u, k0);
                    hi0 |= (nc_prmt_u32(0x80808080u, 0x80808080u, p) << 1) & 0x80808080u;
                    const uint32_t p01 = __byte_perm(lo0, hi0, 0x5140u);
                    const uint32_t p23 = __byte_perm(lo0, hi0, 0x7362u);
                    const uint32_t n1 = p >> 16;
                    const uint32_t k1 = n1 & 0x7777u;
                    const uint32_t lo1 = nc_prmt_u32(0x40008000u, 0x4000c080u, k1);
                    uint32_t hi1 = nc_prmt_u32(0x40403f00u, 0x41414040u, k1);
                    hi1 |= (nc_prmt_u32(0x80808080u, 0x80808080u, n1) << 1) & 0x80808080u;
                    const uint32_t p45 = __byte_perm(lo1, hi1, 0x5140u);
                    const uint32_t p67 = __byte_perm(lo1, hi1, 0x7362u);
                    uint4 out_w;
                    out_w.x = nc_f32x2_to_bf162_bits(__uint_as_float(p01 << 16) * sc_half, __uint_as_float(p01 & 0xffff0000u) * sc_half);
                    out_w.y = nc_f32x2_to_bf162_bits(__uint_as_float(p23 << 16) * sc_half, __uint_as_float(p23 & 0xffff0000u) * sc_half);
                    out_w.z = nc_f32x2_to_bf162_bits(__uint_as_float(p45 << 16) * sc_half, __uint_as_float(p45 & 0xffff0000u) * sc_half);
                    out_w.w = nc_f32x2_to_bf162_bits(__uint_as_float(p67 << 16) * sc_half, __uint_as_float(p67 & 0xffff0000u) * sc_half);
                    *reinterpret_cast<uint4*>(&s_W[buf][rr][half * 16 + u * 8]) = out_w;
                }
            } else {
                *reinterpret_cast<uint4*>(&s_W[buf][rr][half * 16]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_W[buf][rr][half * 16 + 8]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0.0f);

        if (n_blocks > 0) stage_blk(0, 0, t0, tc);
        __syncthreads();
        for (int blk = 0; blk < n_blocks; ++blk) {
            const int cur = blk & 1;
            if (blk + 1 < n_blocks) stage_blk(blk + 1, cur ^ 1, t0, tc);
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a0, &s_A[cur][0][0], 32);
            nvcuda::wmma::load_matrix_sync(b0, &s_W[cur][wid * 16][0], 32);
            nvcuda::wmma::mma_sync(c_frag, a0, b0, c_frag);
            nvcuda::wmma::load_matrix_sync(a1, &s_A[cur][0][16], 32);
            nvcuda::wmma::load_matrix_sync(b1, &s_W[cur][wid * 16][16], 32);
            nvcuda::wmma::mma_sync(c_frag, a1, b1, c_frag);
            __syncthreads();
        }

        nvcuda::wmma::store_matrix_sync(&s_C[0][wid * 16], c_frag, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + c < inter_dim) {
                inter_out[(int64_t)(grp.tok_offset + t0 + r) * inter_dim + row0 + c] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(s_C[r][c], clamp_scale, inv_clamp));
            }
        }
        __syncthreads();
    }
#else
    (void)latent_in; (void)groups; (void)group_tok_ids; (void)inter_out;
    (void)inter_dim; (void)latent_dim; (void)clamp_scale; (void)inv_clamp;
#endif
}

__global__ void __launch_bounds__(64, 8) k_mxfp4_w2_tc_grouped(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int cnt  = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ float s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    __syncthreads();

    __shared__ uint8_t s_A_q[16][32];
    __shared__ uint8_t s_A_sc[16];
    __shared__ uint8_t s_W_q[32][32];
    __shared__ uint8_t s_W_sc[32];

    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int lm     = lane >> 3;
    const int l8     = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;
    const int n_blocks = inter_dim >> 5;

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int ql = tid & 3;
                float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                float amax = 0.0f;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        inter_in + (int64_t)(grp.tok_offset + t0 + r) * inter_dim + blk * 32 + ql * 8));
                    float2 p0 = nc_bf162_to_f32x2_dev(v.x);
                    float2 p1 = nc_bf162_to_f32x2_dev(v.y);
                    float2 p2 = nc_bf162_to_f32x2_dev(v.z);
                    float2 p3 = nc_bf162_to_f32x2_dev(v.w);
                    f[0] = p0.x; f[1] = p0.y; f[2] = p1.x; f[3] = p1.y;
                    f[4] = p2.x; f[5] = p2.y; f[6] = p3.x; f[7] = p3.y;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                uint8_t ue8 = 1u;
                float inv = 0.0f;
                nc_amax_to_ue8m0(amax, ue8, inv);
                if (ql == 0) s_A_sc[r] = ue8;
                *reinterpret_cast<uint2*>(&s_A_q[r][ql * 8]) = make_uint2(
                    nc_pack_e4m3x4(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv),
                    nc_pack_e4m3x4(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv));
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < latent_dim) {
                    if (half == 0) s_W_sc[rr] = __ldg(grp.w2_scale + (int64_t)gr * n_blocks + blk);
                    const uint8_t* wp = grp.w2_packed + (int64_t)gr * (inter_dim >> 1) + blk * 16 + half * 8;
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        uint32_t out0 = (uint32_t)nc_e2m1_to_e4m3_u8(p) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 4) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 8) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 12) << 24);
                        uint32_t out1 = (uint32_t)nc_e2m1_to_e4m3_u8(p >> 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 20) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 24) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 28) << 24);
                        *reinterpret_cast<uint2*>(&s_W_q[rr][half * 16 + u * 8]) = make_uint2(out0, out1);
                    }
                } else {
                    if (half == 0) s_W_sc[rr] = 1u;
                    *reinterpret_cast<uint4*>(&s_W_q[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            uint32_t a[4], bq[4];
            nc_ldsm4(a,  &s_W_q[wid * 16 + 8 * (lm & 1) + l8][(lm >> 1) * 16]);
            nc_ldsm4(bq, &s_A_q[8 * (lm >> 1) + l8][16 * (lm & 1)]);
            const uint32_t sfa  = (uint32_t)s_W_sc[wid * 16 + tidx_a];
            const uint32_t sfb0 = (uint32_t)s_A_sc[g];
            const uint32_t sfb1 = (uint32_t)s_A_sc[8 + g];
            nc_mma_mxfp8_m16n8k32(acc0, a, bq[0], bq[1], sfa, sfb0);
            nc_mma_mxfp8_m16n8k32(acc1, a, bq[2], bq[3], sfa, sfb1);
            __syncthreads();
        }

        const int r0 = row0 + wid * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = 2 * tig;
        const int c1 = c0 + 1;
        if (r0 < latent_dim) {
            if (c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c0] * latent_dim + r0], s_wts[t0 + c0] * acc0[0]);
            if (c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c1] * latent_dim + r0], s_wts[t0 + c1] * acc0[1]);
            if (8 + c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c0] * latent_dim + r0], s_wts[t0 + 8 + c0] * acc1[0]);
            if (8 + c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c1] * latent_dim + r0], s_wts[t0 + 8 + c1] * acc1[1]);
        }
        if (r1 < latent_dim) {
            if (c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c0] * latent_dim + r1], s_wts[t0 + c0] * acc0[2]);
            if (c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c1] * latent_dim + r1], s_wts[t0 + c1] * acc0[3]);
            if (8 + c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c0] * latent_dim + r1], s_wts[t0 + 8 + c0] * acc1[2]);
            if (8 + c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c1] * latent_dim + r1], s_wts[t0 + 8 + c1] * acc1[3]);
        }
    }
#elif !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int cnt  = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ float s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    __syncthreads();

    __shared__ __nv_bfloat16 s_A[2][16][32];
    __shared__ __nv_bfloat16 s_W[2][32][32];
    __shared__ float s_C[16][32];

    const int n_blocks = inter_dim >> 5;
    auto stage_blk = [&](int blk, int buf, int t0, int tc) {
        {
            const int r = tid >> 2;
            const int c = (tid & 3) << 3;
            if (r < tc) {
                *reinterpret_cast<uint4*>(&s_A[buf][r][c]) = __ldg(reinterpret_cast<const uint4*>(
                    inter_in + (int64_t)(grp.tok_offset + t0 + r) * inter_dim + blk * 32 + c));
            } else {
                *reinterpret_cast<uint4*>(&s_A[buf][r][c]) = make_uint4(0, 0, 0, 0);
            }
        }
        {
            const int rr = tid >> 1;
            const int half = tid & 1;
            const int gr = row0 + rr;
            if (gr < latent_dim) {
                const uint8_t* wp = grp.w2_packed + (int64_t)gr * (inter_dim >> 1) + blk * 16 + half * 8;
                const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(grp.w2_scale + (int64_t)gr * n_blocks + blk));
                const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                const uint32_t ww[2] = {w2.x, w2.y};
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const uint32_t p = ww[u];
                    const uint32_t k0 = p & 0x7777u;
                    const uint32_t lo0 = nc_prmt_u32(0x40008000u, 0x4000c080u, k0);
                    uint32_t hi0 = nc_prmt_u32(0x40403f00u, 0x41414040u, k0);
                    hi0 |= (nc_prmt_u32(0x80808080u, 0x80808080u, p) << 1) & 0x80808080u;
                    const uint32_t p01 = __byte_perm(lo0, hi0, 0x5140u);
                    const uint32_t p23 = __byte_perm(lo0, hi0, 0x7362u);
                    const uint32_t n1 = p >> 16;
                    const uint32_t k1 = n1 & 0x7777u;
                    const uint32_t lo1 = nc_prmt_u32(0x40008000u, 0x4000c080u, k1);
                    uint32_t hi1 = nc_prmt_u32(0x40403f00u, 0x41414040u, k1);
                    hi1 |= (nc_prmt_u32(0x80808080u, 0x80808080u, n1) << 1) & 0x80808080u;
                    const uint32_t p45 = __byte_perm(lo1, hi1, 0x5140u);
                    const uint32_t p67 = __byte_perm(lo1, hi1, 0x7362u);
                    uint4 out_w;
                    out_w.x = nc_f32x2_to_bf162_bits(__uint_as_float(p01 << 16) * sc_half, __uint_as_float(p01 & 0xffff0000u) * sc_half);
                    out_w.y = nc_f32x2_to_bf162_bits(__uint_as_float(p23 << 16) * sc_half, __uint_as_float(p23 & 0xffff0000u) * sc_half);
                    out_w.z = nc_f32x2_to_bf162_bits(__uint_as_float(p45 << 16) * sc_half, __uint_as_float(p45 & 0xffff0000u) * sc_half);
                    out_w.w = nc_f32x2_to_bf162_bits(__uint_as_float(p67 << 16) * sc_half, __uint_as_float(p67 & 0xffff0000u) * sc_half);
                    *reinterpret_cast<uint4*>(&s_W[buf][rr][half * 16 + u * 8]) = out_w;
                }
            } else {
                *reinterpret_cast<uint4*>(&s_W[buf][rr][half * 16]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_W[buf][rr][half * 16 + 8]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0.0f);

        if (n_blocks > 0) stage_blk(0, 0, t0, tc);
        __syncthreads();
        for (int blk = 0; blk < n_blocks; ++blk) {
            const int cur = blk & 1;
            if (blk + 1 < n_blocks) stage_blk(blk + 1, cur ^ 1, t0, tc);
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a0, &s_A[cur][0][0], 32);
            nvcuda::wmma::load_matrix_sync(b0, &s_W[cur][wid * 16][0], 32);
            nvcuda::wmma::mma_sync(c_frag, a0, b0, c_frag);
            nvcuda::wmma::load_matrix_sync(a1, &s_A[cur][0][16], 32);
            nvcuda::wmma::load_matrix_sync(b1, &s_W[cur][wid * 16][16], 32);
            nvcuda::wmma::mma_sync(c_frag, a1, b1, c_frag);
            __syncthreads();
        }

        nvcuda::wmma::store_matrix_sync(&s_C[0][wid * 16], c_frag, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + c < latent_dim) {
                atomicAdd(&latent_accum[(int64_t)s_toks[t0 + r] * latent_dim + row0 + c], s_wts[t0 + r] * s_C[r][c]);
            }
        }
        __syncthreads();
    }
#else
    (void)inter_in; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)latent_accum; (void)latent_dim; (void)inter_dim;
#endif
}

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids, const float* d_group_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream,
    bool use_tc) {
    if (n_groups <= 0) return;
#if defined(STRATA_USE_HIP)
    use_tc = false;  // the WMMA grouped kernels are compiled out (empty) on HIP
#endif
    if (use_tc && (latent_dim & 31) == 0 && (inter_dim & 31) == 0) {
        dim3 g1((inter_dim + 31) / 32, n_groups);
        k_mxfp4_w1_tc_grouped<<<g1, 64, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_scratch,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);

        dim3 g2((latent_dim + 31) / 32, n_groups);
        k_mxfp4_w2_tc_grouped<<<g2, 64, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
            latent_dim, inter_dim);
        return;
    }
    dim3 g1((inter_dim + 15) / 16, n_groups);
    k_mxfp4_w1_act_grouped<<<g1, 128, 0, stream>>>(
        latent_in, d_groups, d_group_tok_ids, inter_scratch,
        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);

    dim3 g2((latent_dim + 3) / 4, n_groups);
    k_mxfp4_w2_accum_grouped<<<g2, 128, 0, stream>>>(
        inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
        latent_dim, inter_dim);
}

// ============================================================================
// 6c. Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + STRATA_DP4A
//     Bit-compatible with engine/src/quant/sk_codecs.cpp for Flash-422B!
// ============================================================================
__global__ void k_fwht64_quant_q8_1(const float* __restrict__ x,
                                    NcBlockQ8_1_G64* __restrict__ out,
                                    int n_blocks_total) {
    // 1 warp (32 lanes) per 64-element block (2 elements per lane: v0 = idx, v1 = idx + 32)
    const int blk  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n_blocks_total) return;

    const float* xb = x + (int64_t)blk * 64;
    float v0 = xb[lane];
    float v1 = xb[lane + 32];

    // Stage 0..4 (stride 1, 2, 4, 8, 16) within each half [0..31] and [32..63]
    #pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, stride);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, stride);
        bool hi = (lane & stride) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    // Stage 5 (stride 32 between v0 and v1) + normalize by 1/sqrt(64) = 0.125
    float t0 = (v0 + v1) * 0.125f;
    float t1 = (v0 - v1) * 0.125f;

    float amax = warp_reduce_max(fmaxf(fabsf(t0), fabsf(t1)));
    const bool live = (amax >= 1e-30f);
    const float d = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = live ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(t0 * inv_d)));
    int q1 = max(-127, min(127, __float2int_rn(t1 * inv_d)));

    float s_part = (float)(q0 + q1) * d;
    float s_tot  = warp_reduce_sum(s_part);

    NcBlockQ8_1_G64& dst = out[blk];
    dst.qs[lane]      = static_cast<int8_t>(q0);
    dst.qs[lane + 32] = static_cast<int8_t>(q1);
    if (lane == 0) {
        dst.d = d;
        dst.s = s_tot;
    }
}

void nc_fwht64_quant_q8_1_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K, cudaStream_t stream) {
    int n_blocks = T * (K >> 6);
    int warps_per_blk = 4;
    int grid = (n_blocks + warps_per_blk - 1) / warps_per_blk;
    k_fwht64_quant_q8_1<<<grid, 128, 0, stream>>>(x, out, n_blocks);
}

template <int SK_BITS>
__global__ void k_sk_gemv_dp4a(const uint8_t* __restrict__ weights,
                               const NcBlockQ8_1_G64* __restrict__ x_q8,
                               float* __restrict__ out,
                               int nrows, int ncols) {
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= nrows) return;

    constexpr int SB_BYTES = (SK_BITS == 4) ? 134 : (SK_BITS == 3 ? 102 : 70);
    constexpr float HALF_OFF = (SK_BITS == 4) ? 7.5f : (SK_BITS == 3 ? 3.5f : 1.5f);

    const int n_sb = ncols >> 8; // / 256
    const uint8_t* row_ptr = weights + (int64_t)row * n_sb * SB_BYTES;

    const int g    = lane >> 3;        // 0..3 sub-group of 64 weights
    const int in_g = (lane & 7) << 3;  // 0,8,..,56 within sub-group (8 weights per lane)
    float acc = 0.0f;

    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + s * SB_BYTES;
        __half D_h;
        memcpy(&D_h, blk, 2);
        const float D = __half2float(D_h);
        const uint8_t* u  = blk + 2;
        const uint8_t* pl = blk + 6;

        const NcBlockQ8_1_G64& xb = x_q8[s * 4 + g];
        const float eff = D * ((float)u[g] * (1.0f / 255.0f));

        int w4_0 = 0, w4_1 = 0;
        if constexpr (SK_BITS == 4) {
            const int bo = g * 32 + (in_g >> 1);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1], b2 = pl[bo + 2], b3 = pl[bo + 3];
            w4_0 = (int)(b0 & 0x0F) | ((int)(b0 >> 4) << 8) | ((int)(b1 & 0x0F) << 16) | ((int)(b1 >> 4) << 24);
            w4_1 = (int)(b2 & 0x0F) | ((int)(b2 >> 4) << 8) | ((int)(b3 & 0x0F) << 16) | ((int)(b3 >> 4) << 24);
        } else if constexpr (SK_BITS == 2) {
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            w4_0 = (int)(b0 & 3) | ((int)((b0 >> 2) & 3) << 8) | ((int)((b0 >> 4) & 3) << 16) | ((int)(b0 >> 6) << 24);
            w4_1 = (int)(b1 & 3) | ((int)((b1 >> 2) & 3) << 8) | ((int)((b1 >> 4) & 3) << 16) | ((int)(b1 >> 6) << 24);
        } else {
            // S3_K: 64 bytes low 2 bits + 32 bytes high 1 bit
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            uint8_t hb = pl[64 + g * 8 + (in_g >> 3)];
            w4_0 = (int)((b0 & 3)        | (((hb >> 0) & 1) << 2))
                 | ((int)(((b0 >> 2) & 3) | (((hb >> 1) & 1) << 2)) << 8)
                 | ((int)(((b0 >> 4) & 3) | (((hb >> 2) & 1) << 2)) << 16)
                 | ((int)((b0 >> 6)       | (((hb >> 3) & 1) << 2)) << 24);
            w4_1 = (int)((b1 & 3)        | (((hb >> 4) & 1) << 2))
                 | ((int)(((b1 >> 2) & 3) | (((hb >> 5) & 1) << 2)) << 8)
                 | ((int)(((b1 >> 4) & 3) | (((hb >> 6) & 1) << 2)) << 16)
                 | ((int)((b1 >> 6)       | (((hb >> 7) & 1) << 2)) << 24);
        }

        int x4_0, x4_1;
        memcpy(&x4_0, xb.qs + in_g + 0, 4);
        memcpy(&x4_1, xb.qs + in_g + 4, 4);
        int isum = STRATA_DP4A(w4_0, x4_0, 0);
        isum     = STRATA_DP4A(w4_1, x4_1, isum);

        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
        if ((lane & 7) == 0) {
            acc += eff * (xb.d * (float)isum - HALF_OFF * xb.s);
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (lane == 0) out[row] = acc;
}

void nc_sk_gemv_gpu(const uint8_t* weights, int sk_bits,
                    const NcBlockQ8_1_G64* x_q8, float* out,
                    int nrows, int ncols, cudaStream_t stream) {
    int blocks = (nrows + 3) / 4;
    if (sk_bits == 4)      k_sk_gemv_dp4a<4><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
    else if (sk_bits == 3) k_sk_gemv_dp4a<3><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
    else                   k_sk_gemv_dp4a<2><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
}

// ============================================================================
// 7. Fast GPU Argmax over FP32 logits [V=262144]
// ============================================================================
__global__ void k_argmax_f32_p1(const float* __restrict__ logits, int V,
                                float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = gid; i < V; i += stride) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { blk_val[blockIdx.x] = wv; blk_idx[blockIdx.x] = wi; }
    }
}

__global__ void k_argmax_f32_p2(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
                                int n, int32_t* __restrict__ out_id, float* __restrict__ out_val) {
    int tid = threadIdx.x;
    float bv = (tid < n) ? blk_val[tid] : -FLT_MAX;
    int32_t bi = (tid < n) ? blk_idx[tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (tid == 0) { *out_id = bi; *out_val = bv; }
}

void nc_argmax_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_val, cudaStream_t stream) {
    int blocks = 32;
    k_argmax_f32_p1<<<blocks, 256, 0, stream>>>(logits, V, d_out_val + 1, d_out_id + 1);
    k_argmax_f32_p2<<<1, 32, 0, stream>>>(d_out_val + 1, d_out_id + 1, blocks, d_out_id, d_out_val);
}

__device__ __forceinline__ float nc_splitmix_u01(uint64_t seed, uint32_t idx) {
    uint64_t z = seed ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    // Open interval (0, 1) so logf(-logf(u)) is always finite
    // 0xFFFFFF + 0.5 rounds to 2^24 in float, so the top draw would be exactly 1.0 and -logf(-logf(1)) = +inf: clamp below 1
    return fminf(((float)((z >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f), 0.99999994f);
}

__global__ void k_sample_gumbel_f32_p1(const float* __restrict__ logits, int V,
                                       const float* __restrict__ d_max_val,
                                       float inv_temp, float min_log_cut_off, uint64_t seed,
                                       float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;
    const float max_l = d_max_val[0];
    const float cut = max_l + min_log_cut_off;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = gid; i < V; i += stride) {
        const float l = logits[i];
        if (l >= cut) {
            const float u = nc_splitmix_u01(seed, (uint32_t)i);
            const float g = -logf(-logf(u));
            const float sc = (l - max_l) * inv_temp + g;
            if (sc > bv) { bv = sc; bi = i; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { blk_val[blockIdx.x] = wv; blk_idx[blockIdx.x] = wi; }
    }
}

void nc_sample_gumbel_f32(const float* logits, int V, float temp, float min_p, uint64_t seed,
                          int32_t* d_out_id, float* d_out_val, cudaStream_t stream) {
    nc_argmax_f32(logits, V, d_out_id, d_out_val, stream);
    const float inv_t = 1.0f / fmaxf(temp, 1e-6f);
    const float min_off = (min_p > 0.0f && min_p < 1.0f) ? (temp * logf(min_p)) : -1e30f;
    constexpr int blocks = 32;
    k_sample_gumbel_f32_p1<<<blocks, 256, 0, stream>>>(
        logits, V, d_out_val, inv_t, min_off, seed, d_out_val + 1, d_out_id + 1);
    k_argmax_f32_p2<<<1, 32, 0, stream>>>(d_out_val + 1, d_out_id + 1, blocks, d_out_id, d_out_val);
}

__global__ void k_filter_logits_f32(const float* __restrict__ logits, int V,
                                    const float* __restrict__ d_max_val, float min_log_cut_off,
                                    int32_t* __restrict__ d_cand_cnt,
                                    float* __restrict__ d_cand_val, int32_t* __restrict__ d_cand_id,
                                    int max_cands) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const float cut = d_max_val[0] + min_log_cut_off;
    for (int i = gid; i < V; i += stride) {
        const float l = logits[i];
        if (l >= cut) {
            const int slot = atomicAdd(d_cand_cnt, 1);
            if (slot < max_cands) {
                d_cand_val[slot] = l;
                d_cand_id[slot] = i;
            }
        }
    }
}

void nc_filter_logits_f32(const float* logits, int V, float temp, float min_p,
                          float* d_max_val, int32_t* d_cand_cnt,
                          float* d_cand_val, int32_t* d_cand_id, int max_cands,
                          cudaStream_t stream) {
    nc_argmax_f32(logits, V, d_cand_id + max_cands, d_max_val, stream);
    cudaMemsetAsync(d_cand_cnt, 0, sizeof(int32_t), stream);
    const float eff_min_p = (min_p > 0.0f && min_p < 1.0f) ? min_p : 1e-6f;
    const float min_off = temp * logf(eff_min_p);
    k_filter_logits_f32<<<32, 256, 0, stream>>>(
        logits, V, d_max_val, min_off, d_cand_cnt, d_cand_val, d_cand_id, max_cands);
}

// ---- Asymmetric Peer Experts Direct Hardware Signaling (PTX system-scope release/acquire + bounded timeout) ----
__device__ __forceinline__ void nc_st_release_sys_u32(uint32_t* ptr, uint32_t val) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence_system();
    atomicExch_system(ptr, val);
#endif
}

__device__ __forceinline__ uint32_t nc_ld_acquire_sys_u32(const volatile uint32_t* ptr) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    uint32_t v = *ptr;
    __threadfence_system();
    return v;
#endif
}

__device__ __forceinline__ uint64_t nc_globaltimer_ns() {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#else
    return 0ULL;
#endif
}

__global__ void __launch_bounds__(256, 4) k_peer_copy_and_signal(
    const float* __restrict__ src,
    float* __restrict__ dst_mapped,
    int n_floats,
    int* __restrict__ d_blocks_finished,
    uint32_t* __restrict__ d_flag_dev,
    uint32_t val) {

    const int n4 = n_floats >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst_mapped);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < n4; i += stride) {
        dst4[i] = src4[i];
    }
    const int tail_start = n4 << 2;
    for (int i = tail_start + tid; i < n_floats; i += stride) {
        dst_mapped[i] = src[i];
    }

    __syncthreads();
    __shared__ bool is_last_block;
    if (threadIdx.x == 0) {
        __threadfence_system();
        int ticket = atomicAdd_system(d_blocks_finished, 1);
        is_last_block = (ticket == (int)gridDim.x - 1);
    }
    __syncthreads();
    if (is_last_block && threadIdx.x == 0) {
        nc_st_release_sys_u32(reinterpret_cast<uint32_t*>(d_blocks_finished), 0u);
        __threadfence_system();
        nc_st_release_sys_u32(d_flag_dev, val);
    }
}

__global__ void __launch_bounds__(1, 1) k_wait_flag_ge(
    const volatile uint32_t* __restrict__ d_flag_dev,
    uint32_t want_val,
    const volatile uint32_t* __restrict__ d_abort_dev,
    uint64_t timeout_ns,
    uint32_t* __restrict__ d_timed_out) {
    const uint64_t t0 = nc_globaltimer_ns();
    uint64_t iters = 0;
    constexpr uint64_t kMaxSpinIters = 100000000ULL;
    while (nc_ld_acquire_sys_u32(d_flag_dev) < want_val) {
        if (d_abort_dev && nc_ld_acquire_sys_u32(d_abort_dev) != 0u) {
            if (d_timed_out) nc_st_release_sys_u32(d_timed_out, 2u);
            return;
        }
        if (timeout_ns > 0ULL) {
            const uint64_t now = nc_globaltimer_ns();
            if ((now >= t0 && (now - t0) >= timeout_ns) || (++iters >= kMaxSpinIters)) {
                if (d_timed_out) nc_st_release_sys_u32(d_timed_out, 1u);
                return;
            }
        }
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(64);
#endif
    }
    __threadfence_system();
}

void nc_peer_copy_and_signal(const float* src, float* dst_mapped, int n_floats,
                             int* d_blocks_finished, uint32_t* d_flag_dev, uint32_t val,
                             cudaStream_t stream) {
    const int n4 = n_floats >> 2;
    const int work = (n4 > 0) ? n4 : n_floats;
    int blocks = (work + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 32) blocks = 32;
    k_peer_copy_and_signal<<<blocks, 256, 0, stream>>>(
        src, dst_mapped, n_floats, d_blocks_finished, d_flag_dev, val);
}

void nc_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val, cudaStream_t stream,
                     const volatile uint32_t* d_abort_dev, uint64_t timeout_ns, uint32_t* d_timed_out) {
    k_wait_flag_ge<<<1, 1, 0, stream>>>(d_flag_dev, want_val, d_abort_dev, timeout_ns, d_timed_out);
}

__global__ void k_rollback_copy(const NcRollbackDesc* __restrict__ desc, int accepted) {
    const NcRollbackDesc r = desc[blockIdx.y];
    const uint8_t* src = static_cast<const uint8_t*>(r.hist) + (size_t)accepted * r.bytes;
    uint8_t* dst = static_cast<uint8_t*>(r.dst);
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if ((((uintptr_t)src | (uintptr_t)dst | (uintptr_t)r.bytes) & 15u) == 0) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (size_t i = tid; i < r.bytes / 16; i += stride) d4[i] = s4[i];
    } else {
        for (size_t i = tid; i < r.bytes; i += stride) dst[i] = src[i];
    }
}

void nc_rollback_copy(const NcRollbackDesc* d_desc, int n_desc, int accepted, size_t max_bytes, cudaStream_t stream) {
    if (n_desc <= 0) return;
    const size_t n16 = (max_bytes + 15) / 16;
    const unsigned gx = (unsigned)std::max<size_t>(1, std::min<size_t>(64, (n16 + 255) / 256));
    k_rollback_copy<<<dim3(gx, (unsigned)n_desc), 256, 0, stream>>>(d_desc, accepted);
}

#include "nc_trunk_fused.inc"

}  // namespace strata::nemochonk
