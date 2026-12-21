// src/kernels/cuda/exl3_coop.cu - routed EXL3 experts through exllamav3's fused decode MoE kernels (exl3_moe_coop: gate/up
// in one launch, down in the next, rotations + activation + down rotation fused via completion counters; dp4a register
// streaming at one row).  Vendored from exllamav3 (MIT, turboderp - third_party/exllamav3/coop, see NOTICE there).
//
// Drop-in for exl3::expert_grouped's decode / verify calls: the same groups + entries + fp32 rows in, the same unweighted
// per-entry fp32 rows out.  Each entry is one coop "token" row with top-k 1 (routing weight 1.0, exact), selecting its
// group's expert; the pointer tables are built on the device from the blobs' record headers, so the call stays free of
// host data (graph-safe) apart from the host counts the caller already has.
#include "strata/kernels/exl3.hpp"

#include <cuda_fp16.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "../../../third_party/exllamav3/coop/quant/exl3_moe_coop.cuh"

namespace strata::kernels::exl3 {
namespace {

struct CoopLayout {   // byte offsets into the coop scratch for `cap` entries
    size_t tabs, sel, rw, x16, had_g, had_u, gu_g, gu_u, act, d_out, out, ctr, total;
};

inline size_t al256(size_t v) { return (v + 255) & ~(size_t) 255; }

CoopLayout layout(int cap, int n_embd, int n_ff) {
    CoopLayout L{};
    const int rows = cap < 8 ? 8 : cap;
    size_t o = 0;
    auto take = [&](size_t& at, size_t bytes) { at = o; o = al256(o + bytes); };
    take(L.tabs, 9 * (size_t) cap * 8);
    take(L.sel, (size_t) cap * 8);
    take(L.rw, (size_t) cap * 2);
    take(L.x16, (size_t) cap * n_embd * 2);
    take(L.had_g, (size_t) cap * n_embd * 2);
    take(L.had_u, (size_t) cap * n_embd * 2);
    take(L.gu_g, (size_t) cap * n_ff * 2);
    take(L.gu_u, (size_t) cap * n_ff * 2);
    take(L.act, (size_t) cap * n_ff * 2);
    take(L.d_out, (size_t) cap * n_embd * 4);
    take(L.out, (size_t) rows * n_embd * 4);
    take(L.ctr, (size_t) exl3_moe_coop_ctr_len(cap, rows, n_ff, n_embd) * 4);
    L.total = o;
    return L;
}

// One block per entry (rows: x16 = fp16(x[tok]), sel = its group, rw = 1); block 0 also writes the pointer tables.
__global__ void coop_prep(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, int ng,
                          const int32_t* __restrict__ ent_tok, const float* __restrict__ x, long long x_stride, int n_embd,
                          int64_t* __restrict__ tabs, int64_t* __restrict__ sel, __half* __restrict__ rw,
                          __half* __restrict__ x16, int* __restrict__ bad) {
    const int e = blockIdx.x;
    if (e == 0) {
        for (int g = threadIdx.x; g < ng; g += blockDim.x) {
            const uint8_t* rec = (const uint8_t*) (uintptr_t) grp_ptr[g];
            for (int r = 0; r < 3; ++r) {
                const uint16_t k2 = *(const uint16_t*) (rec + 4), cb = *(const uint16_t*) (rec + 6);
                const uint32_t k = *(const uint32_t*) (rec + 8), n = *(const uint32_t*) (rec + 12);
                if (cb != 2 && bad) atomicAdd(bad, 1);
                const uint8_t* suh = rec + 16;
                const uint8_t* svh = suh + 2 * (size_t) k;
                const uint8_t* tr = svh + 2 * (size_t) n;
                tabs[(size_t) (3 * r + 0) * ng + g] = (int64_t) (uintptr_t) tr;
                tabs[(size_t) (3 * r + 1) * ng + g] = (int64_t) (uintptr_t) suh;
                tabs[(size_t) (3 * r + 2) * ng + g] = (int64_t) (uintptr_t) svh;
                rec += record_bytes((int) k, (int) n, (int) k2);
            }
        }
    }
    if (threadIdx.x == 0) {
        int lo = 0, hi = ng - 1;   // the group g with grp_start[g] <= e < grp_start[g + 1]
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (grp_start[mid] <= e) lo = mid; else hi = mid - 1;
        }
        sel[e] = lo;
        rw[e] = __float2half(1.0f);
    }
    const float* xr = x + (size_t) ent_tok[e] * (size_t) x_stride;
    __half* yr = x16 + (size_t) e * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) yr[i] = __float2half_rn(xr[i]);
}

__device__ __forceinline__ void coop_had128(float (&v)[4], int lane) {
    const float s0 = v[0] + v[1], d0 = v[0] - v[1], s1 = v[2] + v[3], d1 = v[2] - v[3];
    v[0] = s0 + s1;
    v[1] = d0 + d1;
    v[2] = s0 - s1;
    v[3] = d0 - d1;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[i], m);
            v[i] = (lane & m) ? o - v[i] : v[i] + o;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.088388347648f;
}

// Fused prep + run-table build + input rotation (replaces coop_prep + exl3_moe_coop_rot_kernel for n_entries > 1).
// Reads fp32 x once, rounds through fp16 to match coop_prep + rot_kernel bit-for-bit, multiplies by gate/up suh, and
// writes rotated had_g / had_u directly (skipping the x16 global round-trip and saving 1 kernel launch per layer).
// Each block reads its group's suh pointers straight from grp_ptr[lo] (no race with block 0 writing tabs).
__global__ void coop_prep_rot(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, int ng,
                              int n_entries, int cap_entries, const int32_t* __restrict__ ent_tok,
                              const float* __restrict__ x, long long x_stride, int n_embd,
                              int64_t* __restrict__ tabs, int64_t* __restrict__ sel, __half* __restrict__ rw,
                              __half* __restrict__ had_g, __half* __restrict__ had_u, int* __restrict__ runs,
                              int* __restrict__ bad) {
    const int e = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (e == 0) {
        for (int g = threadIdx.x; g < ng; g += blockDim.x) {
            const uint8_t* rec = (const uint8_t*) (uintptr_t) grp_ptr[g];
            for (int r = 0; r < 3; ++r) {
                const uint16_t k2 = *(const uint16_t*) (rec + 4), cb = *(const uint16_t*) (rec + 6);
                const uint32_t k = *(const uint32_t*) (rec + 8), n = *(const uint32_t*) (rec + 12);
                if (cb != 2 && bad) atomicAdd(bad, 1);
                const uint8_t* suh = rec + 16;
                const uint8_t* svh = suh + 2 * (size_t) k;
                const uint8_t* tr = svh + 2 * (size_t) n;
                tabs[(size_t) (3 * r + 0) * ng + g] = (int64_t) (uintptr_t) tr;
                tabs[(size_t) (3 * r + 1) * ng + g] = (int64_t) (uintptr_t) suh;
                tabs[(size_t) (3 * r + 2) * ng + g] = (int64_t) (uintptr_t) svh;
                rec += record_bytes((int) k, (int) n, (int) k2);
            }
        }
        // Build p.runs directly from grp_start (already sorted by expert g; cut each group into runs of <= 8 slots).
        int* run_start = runs + 2;
        int* order = runs + 2 + cap_entries + 1;
        for (int i = threadIdx.x; i < n_entries; i += blockDim.x) order[i] = i;
        if (threadIdx.x == 0) {
            int nr = 0;
            for (int g = 0; g < ng; ++g) {
                const int a = grp_start[g], b = grp_start[g + 1];
                for (int s = a; s < b; s += 8) run_start[nr++] = s;
            }
            run_start[nr] = n_entries;
            runs[0] = nr;
        }
    }
    __shared__ int s_lo;
    if (threadIdx.x == 0) {
        int lo = 0, hi = ng - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (grp_start[mid] <= e) lo = mid; else hi = mid - 1;
        }
        s_lo = lo;
        sel[e] = lo;
        rw[e] = __float2half(1.0f);
    }
    __syncthreads();
    const uint8_t* rec_g = (const uint8_t*) (uintptr_t) grp_ptr[s_lo];
    const uint16_t k2_g = *(const uint16_t*) (rec_g + 4);
    const uint32_t k_g = *(const uint32_t*) (rec_g + 8), n_g = *(const uint32_t*) (rec_g + 12);
    const __half* g_suh = (const __half*) (rec_g + 16);
    const uint8_t* rec_u = rec_g + record_bytes((int) k_g, (int) n_g, (int) k2_g);
    const __half* u_suh = (const __half*) (rec_u + 16);
    const float* xr = x + (size_t) ent_tok[e] * (size_t) x_stride;
    __half* hg = had_g + (size_t) e * n_embd;
    __half* hu = had_u + (size_t) e * n_embd;
    const int n_chunks = n_embd / 128;
    const int n_warps = blockDim.x >> 5;
    for (int c = warp; c < n_chunks; c += n_warps) {
        const int col = c * 128 + lane * 4;
        const float4 xf = *reinterpret_cast<const float4*>(xr + col);
        const float x0 = __half2float(__float2half_rn(xf.x));
        const float x1 = __half2float(__float2half_rn(xf.y));
        const float x2 = __half2float(__float2half_rn(xf.z));
        const float x3 = __half2float(__float2half_rn(xf.w));
        const __half2* gs = reinterpret_cast<const __half2*>(g_suh + col);
        const __half2* us = reinterpret_cast<const __half2*>(u_suh + col);
        const float2 g0 = __half22float2(gs[0]), g1 = __half22float2(gs[1]);
        const float2 u0 = __half22float2(us[0]), u1 = __half22float2(us[1]);
        float vg[4] = {x0 * g0.x, x1 * g0.y, x2 * g1.x, x3 * g1.y};
        float vu[4] = {x0 * u0.x, x1 * u0.y, x2 * u1.x, x3 * u1.y};
        coop_had128(vg, lane);
        coop_had128(vu, lane);
        __half2* dg = reinterpret_cast<__half2*>(hg + col);
        __half2* du = reinterpret_cast<__half2*>(hu + col);
        dg[0] = __floats2half2_rn(vg[0], vg[1]);
        dg[1] = __floats2half2_rn(vg[2], vg[3]);
        du[0] = __floats2half2_rn(vu[0], vu[1]);
        du[1] = __floats2half2_rn(vu[2], vu[3]);
    }
}

__global__ void coop_scatter(const float* __restrict__ src, int src_stride, const int32_t* __restrict__ ent_dst, int n_embd,
                             float* __restrict__ out) {
    const int e = blockIdx.x;
    const float4* s = (const float4*) (src + (size_t) e * src_stride);
    float4* d = (float4*) (out + (size_t) ent_dst[e] * n_embd);
    for (int i = threadIdx.x; i < n_embd / 4; i += blockDim.x) d[i] = s[i];
}

}  // namespace

size_t expert_coop_scratch_bytes(int cap_entries, int n_embd, int n_ff) {
    return layout(cap_entries, n_embd, n_ff).total;
}

bool expert_coop_supported(int n_embd, int n_ff, int k2_gu, int k2_dn) {
    auto ok_k2 = [](int k2) { return k2 >= 2 && k2 <= 16 && (k2 % 2 == 0 || k2 <= 7); };   // K 1..8, half rates 1.5..3.5
    return n_embd % 128 == 0 && n_ff % 128 == 0 && ok_k2(k2_gu) && ok_k2(k2_dn);
}

cudaError_t expert_coop_init_scratch(void* scratch, int cap_entries, int n_embd, int n_ff, cudaStream_t stream) {
    const CoopLayout L = layout(cap_entries, n_embd, n_ff);
    return cudaMemsetAsync((uint8_t*) scratch + L.ctr, 0, L.total - L.ctr, stream);
}

cudaError_t expert_coop(const unsigned long long* grp_ptr, const int32_t* grp_start, int n_groups, const int32_t* ent_dst,
                        const int32_t* ent_tok, int n_entries, int cap_entries, const float* x, long long x_stride, int n_embd,
                        int n_ff, int k2_gu, int k2_dn, void* scratch, float* out, cudaStream_t stream, float swiglu_limit,
                        int* bad_cb) {
    if (n_entries <= 0 || n_groups <= 0) return cudaSuccess;
    if (n_entries > cap_entries || cap_entries > 256 || !expert_coop_supported(n_embd, n_ff, k2_gu, k2_dn))
        return cudaErrorInvalidValue;
    const CoopLayout L = layout(cap_entries, n_embd, n_ff);
    uint8_t* s = (uint8_t*) scratch;
    int64_t* tabs = (int64_t*) (s + L.tabs);
    static const bool fuse_prep = !(std::getenv("XOLOTL_COOP_PREP_FUSE") && std::getenv("XOLOTL_COOP_PREP_FUSE")[0] == '0');
    const int rows = cap_entries < 8 ? 8 : cap_entries;
    const int ctr_a_len = cap_entries * (n_ff / 128);
    const int ctr_b_len = rows * (n_embd / 128);
    int* ctr_a = (int*) (s + L.ctr);
    int* ctr_b = ctr_a + ctr_a_len;
    int* runs = ctr_b + ctr_b_len;
    const bool pre_rot = fuse_prep && n_entries > 1;
    if (pre_rot) {
        coop_prep_rot<<<n_entries, 256, 0, stream>>>(grp_ptr, grp_start, n_groups, n_entries, cap_entries, ent_tok, x, x_stride,
                                                     n_embd, tabs, (int64_t*) (s + L.sel), (__half*) (s + L.rw),
                                                     (__half*) (s + L.had_g), (__half*) (s + L.had_u), runs, bad_cb);
    } else {
        coop_prep<<<n_entries, 256, 0, stream>>>(grp_ptr, grp_start, n_groups, ent_tok, x, x_stride, n_embd, tabs,
                                                 (int64_t*) (s + L.sel), (__half*) (s + L.rw), (__half*) (s + L.x16), bad_cb);
    }
    cudaError_t err = cudaPeekAtLastError();
    if (err != cudaSuccess) return err;

    MoeCoopParams p = {};
    p.x = (const half*) (s + L.x16);
    p.x_stride = n_embd;
    p.sel = (const int64_t*) (s + L.sel);
    p.rw = (const half*) (s + L.rw);
    p.bsz = n_entries;
    p.topk = 1;
    p.H = n_embd;
    p.Hi = n_embd;
    p.I = n_ff;
    p.Ho = n_embd;
    p.H_out = n_embd;
    p.min_expert = -1;
    p.max_expert = -1;
    const size_t ng = (size_t) n_groups;
    p.g_trellis = tabs + 0 * ng; p.g_suh = tabs + 1 * ng; p.g_svh = tabs + 2 * ng;
    p.u_trellis = tabs + 3 * ng; p.u_suh = tabs + 4 * ng; p.u_svh = tabs + 5 * ng;
    p.d_trellis = tabs + 6 * ng; p.d_suh = tabs + 7 * ng; p.d_svh = tabs + 8 * ng;
    p.act = MOE_COOP_ACT_DS4;
    p.act_limit = swiglu_limit;
    p.act_limit2 = 0.0f;
    p.gated = true;
    p.had_g = (half*) (s + L.had_g);
    p.had_u = (half*) (s + L.had_u);
    p.pre_rotated = pre_rot;
    p.gu_g = s + L.gu_g;
    p.gu_u = s + L.gu_u;
    p.gu_f32 = false;
    p.act_out = (half*) (s + L.act);
    p.d_out = (float*) (s + L.d_out);
    p.slots_max = cap_entries;
    p.rows_max = rows;
    p.ctr_a_len = ctr_a_len;
    p.ctr_b_len = ctr_b_len;
    p.ctr_a = ctr_a;
    p.ctr_b = ctr_b;
    p.runs = runs;
    p.n_local = n_groups;
    p.out = (float*) (s + L.out);
    p.out_stride = n_embd;
    p.sh_out = nullptr;
    p.sh_gate_w = nullptr;
    int device = 0;
    cudaGetDevice(&device);
    try {
        exl3_moe_coop_launch(p, k2_gu * 0.5f, k2_dn * 0.5f, 2, device, stream);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "exl3::expert_coop: %s\n", ex.what());
        return cudaErrorLaunchFailure;
    }
    coop_scatter<<<n_entries, 256, 0, stream>>>((const float*) (s + L.out), n_embd, ent_dst, n_embd, out);
    return cudaPeekAtLastError();
}

}  // namespace strata::kernels::exl3
