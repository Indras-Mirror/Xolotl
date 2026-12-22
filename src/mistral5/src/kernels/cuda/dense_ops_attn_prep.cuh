// src/kernels/cuda/dense_ops_attn_prep.cuh - the attention input kernels of dense_ops.cu: query/key preparation with
// RoPE and the KV store, and the dynamic two-tap convolution.
#pragma once

#include "dense_ops_common.cuh"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_cells.cuh"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace basalt::kernels {
namespace {

// Block (row t, head j): j < n_head a query head, else a key/value head; one thread per head dim.
__device__ __forceinline__ float ldf(const float* p) { return *p; }
__device__ __forceinline__ float ldf(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ void stf(float* p, float v) { *p = v; }
__device__ __forceinline__ void stf(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
// no segment table: the call's rows are one window's
struct NoPrepSegs {};
// device-resident segment table: shared metadata plus this layer's KV pointers at stride `kv_stride`
struct DevPrepSegs {
    const AttnBatchMeta* meta = nullptr;
    const AttnSegKv* kv = nullptr;
    int kv_stride = 1;
};
template <int HDW, class In = float, class QO = float, class Segs = NoPrepSegs>
// (launched through launch_pdl: the earlier kernels' outputs are read after pdl_wait, so they are not __restrict__)
__global__ void __launch_bounds__(HDW) attn_qk_prepare_kernel(const In* q_full, const In* k, const In* v,
                                                            const float* __restrict__ q_norm,
                                                            const float* __restrict__ k_norm, float eps, RopeSpec rope,
                                                            const int32_t* pos, int n_head, int n_kv, QO* q_out,
                                                            __half* k_cache, __half* v_cache, int64_t cell0, int q_stride,
                                                            int64_t cap, const int32_t* cell0_dev, KvInt8 q8, KvFar far_kv,
                                                            Segs segs) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float red[HDW / 32];
    __shared__ float xs[HDW], ks8[HDW], vs8[HDW];
    int64_t t = blockIdx.x;
    // a batch window's row t: its inputs and outputs at row t, its cells those of its segment's session from the segment's
    // first position (the same arithmetic as the segment's own launch)
    int64_t seg_t = t;
    int64_t seg_cell0 = cell0;
    if constexpr (!std::is_same_v<Segs, NoPrepSegs>) {
        int sk = 0;
        if constexpr (std::is_same_v<Segs, DevPrepSegs>) {
            const AttnBatchMeta& m = *segs.meta;
            while (sk + 1 < m.n && t >= m.row0[sk + 1]) ++sk;
            seg_t = t - m.row0[sk];
            const AttnSegKv& kv = segs.kv[(size_t) sk * (size_t) segs.kv_stride];
            k_cache = (__half*) kv.kc;
            v_cache = (__half*) kv.vc;
            cell0_dev = m.pos0 + sk;
            q8 = kv.q8;
            far_kv = kv.far_kv;
        } else {
            while (sk + 1 < segs.n && t >= segs.row0[sk + 1]) ++sk;
            seg_t = t - segs.row0[sk];
            k_cache = (__half*) segs.kc[sk];
            v_cache = (__half*) segs.vc[sk];
            cell0_dev = segs.cell0[sk];
            seg_cell0 = segs.cell_host[sk];
            q8 = segs.q8[sk];
            far_kv = segs.far_kv[sk];
        }
    }
    const int j = blockIdx.y, d = threadIdx.x;
    const bool is_q = j < n_head;
    const int head = is_q ? j : j - n_head;
    const float x = is_q ? ldf(q_full + (t * n_head + head) * q_stride + d) : ldf(k + (t * n_kv + head) * HDW + d);
    const float inv = rsqrtf(block_sum(x * x, red) / (float) HDW + eps);
    float y = x * inv * (is_q ? q_norm[d] : k_norm[d]);
    const int half = rope.rot / 2;
    xs[d] = y;
    __syncthreads();
    if (d < rope.rot) {
        const int i = d < half ? d : d - half;
        const float inv_freq = rope.inv_freq[i];
        const float ang = (float) pos[t * 3 + rope.axis[i]] * inv_freq;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        if (rope.mscale != 1.0f) {
            sn *= rope.mscale;
            cs *= rope.mscale;
        }
        y = d < half ? y * cs - xs[d + half] * sn : y * cs + xs[d - half] * sn;
    }
    // an NVFP4 cache holds the keys turned by the Hadamard transform, so the queries read against it are turned too (the
    // transform is orthonormal: every dot product is the same); K8V5 turns K, V and every query alike. The whole block
    // takes this branch or none of it.
    if constexpr (HDW == 256) {
        if (q8.fp4 || q8.k8v5) y = kv4_hadamard256(y, xs, d);
    }
    if (is_q) {
        stf(q_out + (t * n_head + head) * HDW + d, y);
        return;
    }
    const int64_t c0 = cell0_dev ? (int64_t) *cell0_dev : seg_cell0;
    int64_t cell = cap > 0 ? (c0 + seg_t) % cap : c0 + seg_t;
    const bool fa = cell >= far_kv.at;   // a split cache's far cell: its row in the far buffers
    if (fa) cell -= far_kv.at;
    const float vv = ldf(v + (t * n_kv + head) * HDW + d);
    if (!q8.k) {
        kv_head(fa ? (__half*) far_kv.k : k_cache, fa ? 0 : q8.cs, cell, n_kv, head, HDW)[d] = __float2half_rn(y);
        kv_head(fa ? (__half*) far_kv.v : v_cache, fa ? 0 : q8.cs, cell, n_kv, head, HDW)[d] = __float2half_rn(vv);
        return;
    }
    if (fa) q8 = far_kv.q8;
    if (q8.k8v5) {
        // K8V5: K's Q8_0 block and V's Q5_1 block of this 32-value group; the warp is the group (d / 32), the lane the
        // element. V was turned by the same transform as K and the query above, so the output is rotated back later.
        const float vr = kv4_hadamard256(vv, xs, d);
        const int b = d >> 5, lane = d & 31;
        uint16_t kd;
        const int8_t kq = kv8_q8_lane(y, kd);
        kv8_store_q8(kv_head(reinterpret_cast<block_q8_0_kv*>(q8.k), q8.cs, cell, n_kv, head,
                             (int64_t) (kv8_key_bytes(HDW) / sizeof(block_q8_0_kv))) + b, lane, kd, kq);
        uint16_t vd, vm;
        uint32_t qh;
        const uint8_t byte = kv8_q5_lane(vr, vd, vm, qh);
        kv8_store_q5(kv_head(reinterpret_cast<block_q5_1_kv*>(q8.v), q8.cs, cell, n_kv, head,
                             (int64_t) (kv8_value_bytes(HDW) / sizeof(block_q5_1_kv))) + b, lane, vd, vm, qh, byte);
        return;
    }
    if (q8.fp4) {
        // NVFP4: per 16 values (16 lanes of a warp) the E4M3 scale amax / 6, each value the nearest E2M1 code against the
        // decoded scale; a lane pair packs its two codes into one byte, the even dim in the low nibble
        const uint32_t sk = kv4_group_scale(kv4_amax16(y)), sv = kv4_group_scale(kv4_amax16(vv));
        const uint32_t ck = kv4_group_code(y, kv4_e4m3_value(sk)), cv = kv4_group_code(vv, kv4_e4m3_value(sv));
        const uint32_t nk = __shfl_down_sync(0xffffffffu, ck, 1), nv = __shfl_down_sync(0xffffffffu, cv, 1);
        if ((d & 1) == 0) {
            kv_head(reinterpret_cast<uint8_t*>(q8.k), q8.cs, cell, n_kv, head, HDW / 2)[d / 2] = (uint8_t) (ck | (nk << 4));
            kv_head(reinterpret_cast<uint8_t*>(q8.v), q8.cs, cell, n_kv, head, HDW / 2)[d / 2] = (uint8_t) (cv | (nv << 4));
        }
        if ((d & 15) == 0) {
            kv_head(reinterpret_cast<uint8_t*>(q8.ks), q8.cs, cell, n_kv, head, HDW / 16)[d / 16] = (uint8_t) sk;
            kv_head(reinterpret_cast<uint8_t*>(q8.vs), q8.cs, cell, n_kv, head, HDW / 16)[d / 16] = (uint8_t) sv;
        }
        return;
    }
    // int8: per 64 values, scale = amax / 127 (stored fp16), codes rounded to nearest against the stored scale; a group
    // is two warps: each warp's max by shuffles, then the pair's (a max is exact in any order)
    float ak = fabsf(y), av = fabsf(vv);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, o));
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
    }
    if ((d & 31) == 0) {
        ks8[d >> 5] = ak;
        vs8[d >> 5] = av;
    }
    __syncthreads();
    const int w0 = (d >> 5) & ~1;
    ak = fmaxf(ks8[w0], ks8[w0 + 1]);
    av = fmaxf(vs8[w0], vs8[w0 + 1]);
    const __half hk = __float2half_rn(ak / 127.0f), hv = __float2half_rn(av / 127.0f);
    const float sk = __half2float(hk), sv = __half2float(hv);
    const float qk = sk > 0.0f ? rintf(y / sk) : 0.0f, qv = sv > 0.0f ? rintf(vv / sv) : 0.0f;
    kv_head(q8.k, q8.cs, cell, n_kv, head, HDW)[d] = (int8_t) fmaxf(-127.0f, fminf(127.0f, qk));
    kv_head(q8.v, q8.cs, cell, n_kv, head, HDW)[d] = (int8_t) fmaxf(-127.0f, fminf(127.0f, qv));
    if ((d & 63) == 0) {
        kv_head(q8.ks, q8.cs, cell, n_kv, head, HDW / 64)[d / 64] = __half_as_ushort(hk);
        kv_head(q8.vs, q8.cs, cell, n_kv, head, HDW / 64)[d / 64] = __half_as_ushort(hv);
    }
}

// Mode 0: out = the convolution; 1: out += it (bitwise add_scaled after mode 0); 2: its bf16 rows into out16
// (bitwise window_gemm's pack after mode 0)
template <int Mode>
__global__ void dyn_conv2_kernel(const float* x, const float* dyn, int64_t ld_dyn, const float* __restrict__ base, float* out,
                                 uint16_t* out16, int64_t T, int64_t H, int group, WindowSegs segs) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * H) return;
    const int64_t t = i / H, c = i % H;
    const int64_t groups = H / group;
    const float* dr = dyn + t * ld_dyn;
    float acc = (base[c] + dr[c / group]) * x[i];
    if (t > seg_first(segs, (int) t)) acc += (base[H + c] + dr[groups + c / group]) * x[i - H];
    if constexpr (Mode == 0) out[i] = acc;
    else if constexpr (Mode == 1) out[i] += acc;
    else out16[i] = __bfloat16_as_ushort(__float2bfloat16_rn(acc));
}

}  // namespace
}  // namespace basalt::kernels
