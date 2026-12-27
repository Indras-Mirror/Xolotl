// src/kernels/cuda/mxfp4_cpasync.cuh - cp.async shared-memory MXFP4 grouped expert decode kernels.
//
// Each 16-block MXFP4 slice is 272 bytes (17 x 16 bytes), so any row whose length is a multiple of 512 elements
// streams into per-warp shared memory via 16-byte cp.async.ca copies while q8_1 activations stay in L1 and registers.
// Every lane executes the same call indices and warp reduction tree as row_dot_multi, preserving bitwise identity.
#pragma once

#include "iq_kernels_down.cuh"

#include <cstdint>
#include <type_traits>

namespace xolotl::kernels {
namespace {

__device__ __forceinline__ void mxfp4_cp_async_ca_16(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(glob_ptr));
#else
    *static_cast<uint4*>(smem_ptr) = *static_cast<const uint4*>(glob_ptr);
#endif
}

__device__ __forceinline__ void mxfp4_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template<int N>
__device__ __forceinline__ void mxfp4_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

struct Mxfp4Q8Half {
    int q0, q1, q4, q5;
    float d;
};

__device__ __forceinline__ Mxfp4Q8Half mxfp4_load_q8_half(const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(bq8_1->qs) + iqs;
    Mxfp4Q8Half r;
    r.q0 = __ldg(q8 + 0);
    r.q1 = __ldg(q8 + 1);
    r.q4 = __ldg(q8 + 4);
    r.q5 = __ldg(q8 + 5);
    r.d = __low2float(__ldg(&bq8_1->ds));
    return r;
}

__device__ __forceinline__ float mxfp4_apply_q8_half(const Split<39>::W& w, const Mxfp4Q8Half& x) {
    int sumi = 0;
    sumi = ggml_cuda_dp4a(w.v[0].x, x.q0, sumi);
    sumi = ggml_cuda_dp4a(w.v[0].y, x.q4, sumi);
    sumi = ggml_cuda_dp4a(w.v[1].x, x.q1, sumi);
    sumi = ggml_cuda_dp4a(w.v[1].y, x.q5, sumi);
    return (w.dw * x.d) * sumi;
}

__device__ __forceinline__ Split<39>::W mxfp4_load_smem(const uint8_t* __restrict__ s_base, int kbx_local, int iqs) {
    const int blk_off = kbx_local * 17;
    const uint8_t e = s_base[blk_off];
    const int p_off = blk_off + 1 + 4 * iqs;
    const unsigned rem = static_cast<unsigned>(p_off & 3);
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(s_base + (p_off & ~3));
    int q0, q1;
    if (rem == 0u) {
        q0 = static_cast<int>(wp[0]);
        q1 = static_cast<int>(wp[1]);
    } else {
        const uint32_t sh = rem * 8u;
        const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
        q0 = static_cast<int>(__funnelshift_r(w0, w1, sh));
        q1 = static_cast<int>(__funnelshift_r(w1, w2, sh));
    }
    Split<39>::W r;
    r.v[0] = get_int_from_table_16(q0, kvalues_mxfp4);
    r.v[1] = get_int_from_table_16(q1, kvalues_mxfp4);
    r.dw = mxfp4_scale(e);
    return r;
}

template<int NC, bool EXACT_N>
__device__ __forceinline__ void mxfp4_gu_rows2_pass(const uint8_t* __restrict__ wr0, const uint8_t* __restrict__ wr1,
                                                    uint8_t* __restrict__ sw_w, int n_passes,
                                                    const block_q8_1* __restrict__ xq, const int (&off)[NC], int n,
                                                    int lane, float* __restrict__ dst, int e, int64_t n_ff, int r0) {
    const int kbx_l = lane >> 1;
    const int iqs = (lane & 1) << 1;
    float s0[NC], s1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        s0[c] = 0.0f;
        s1[c] = 0.0f;
    }
    __syncwarp();
    if (lane < 17) mxfp4_cp_async_ca_16(sw_w + lane * 16, wr0 + lane * 16);
    if (lane < 17) mxfp4_cp_async_ca_16(sw_w + 272 + lane * 16, wr1 + lane * 16);
    mxfp4_cp_async_commit();
    for (int p = 0; p < n_passes; ++p) {
        const int cur = p & 1;
        const int nxt = cur ^ 1;
        if (p + 1 < n_passes) {
            uint8_t* ds = sw_w + nxt * 544;
            const size_t po = static_cast<size_t>(p + 1) * 272;
            if (lane < 17) mxfp4_cp_async_ca_16(ds + lane * 16, wr0 + po + lane * 16);
            if (lane < 17) mxfp4_cp_async_ca_16(ds + 272 + lane * 16, wr1 + po + lane * 16);
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<1>();
        } else {
            mxfp4_cp_async_wait<0>();
        }
        __syncwarp();
        const uint8_t* ss = sw_w + cur * 544;
        const Split<39>::W w0 = mxfp4_load_smem(ss, kbx_l, iqs);
        const Split<39>::W w1 = mxfp4_load_smem(ss + 272, kbx_l, iqs);
        __syncwarp();
        const int kbx = p * 16 + kbx_l;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                const Mxfp4Q8Half xh = mxfp4_load_q8_half(xq + off[c] + kbx, iqs);
                s0[c] += mxfp4_apply_q8_half(w0, xh);
                s1[c] += mxfp4_apply_q8_half(w1, xh);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            const float v0 = warp_sum(s0[c]);
            const float v1 = warp_sum(s1[c]);
            if (lane == 0) dst[static_cast<size_t>(e + c) * n_ff + r0 + 0] = v0;
            if (lane == 1) dst[static_cast<size_t>(e + c) * n_ff + r0 + 1] = v1;
        }
    }
}

__device__ __forceinline__ void mxfp4_gu_cpasync_stage(int bx, int by, int gy, int warp, int lane,
                                                       uint8_t* __restrict__ sw,
                                                       const unsigned long long* __restrict__ grp_ptr,
                                                       const int32_t* __restrict__ grp_start,
                                                       const int32_t* __restrict__ n_groups,
                                                       const int32_t* __restrict__ ent_tok,
                                                       const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                       float* __restrict__ gate, float* __restrict__ up) {
    const int ng = *n_groups;
    if (ng <= gy) pdl_launch_dependents();
    if (by >= ng) return;
    const int row0 = 2 * (bx * GU_ROWS + warp);
    if (row0 >= 2 * L.n_ff) return;
    const bool is_up = row0 >= L.n_ff;
    const int r0 = is_up ? row0 - static_cast<int>(L.n_ff) : row0;
    const size_t w_off = (is_up ? L.up_off : 0) + static_cast<size_t>(r0) * L.gu_row;
    const int xb = static_cast<int>(L.n_embd / 32);
    const int n_passes = xb / 16;
    uint8_t* sw_w = sw + warp * 1088;
    float* dst = is_up ? up : gate;
    for (int g = by; g < ng; g += gy) {
        const uint8_t* wr0 = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off;
        const uint8_t* wr1 = wr0 + L.gu_row;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const int off1[1] = {ent_tok[e] * xb};
                mxfp4_gu_rows2_pass<1, true>(wr0, wr1, sw_w, n_passes, xq, off1, 1, lane, dst, e, L.n_ff, r0);
            } else if (n == 2) {
                const int off2[2] = {ent_tok[e] * xb, ent_tok[e + 1] * xb};
                mxfp4_gu_rows2_pass<2, true>(wr0, wr1, sw_w, n_passes, xq, off2, 2, lane, dst, e, L.n_ff, r0);
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
                mxfp4_gu_rows2_pass<GRP_NC, false>(wr0, wr1, sw_w, n_passes, xq, off, n, lane, dst, e, L.n_ff, r0);
            }
        }
    }
}

template<int NFF_BLKS, int NC, bool EXACT_N>
__device__ __forceinline__ void mxfp4_down_sub16_dot(const uint8_t* __restrict__ s_row,
                                                     const block_q8_1* __restrict__ hq, const int (&off)[NC], int n,
                                                     int t, float (&s)[NC]) {
    constexpr int kPasses0 = (NFF_BLKS + 15) / 16;
    constexpr int kPasses1 = NFF_BLKS / 16;
    float a0[NC], a1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        a0[c] = 0.0f;
        a1[c] = 0.0f;
    }
    const int kbx0 = t >> 1;
    const int iqs = (t & 1) << 1;
    for (int p = 0; p < kPasses0; ++p) {
        const int kbx = p * 16 + kbx0;
        const Split<39>::W w = mxfp4_load_smem(s_row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) a0[c] += mxfp4_apply_q8_half(w, mxfp4_load_q8_half(hq + off[c] + kbx, iqs));
    }
    for (int p = 0; p < kPasses1; ++p) {
        const int kbx = p * 16 + 8 + kbx0;
        const Split<39>::W w = mxfp4_load_smem(s_row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) a1[c] += mxfp4_apply_q8_half(w, mxfp4_load_q8_half(hq + off[c] + kbx, iqs));
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(a0[c], a1[c]);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        }
    }
}

template<int NFF_BLKS, bool DEP>
__device__ __forceinline__ void mxfp4_down_cpasync_stage(int bx, int by, int gy, int warp, int lane,
                                                         uint8_t* __restrict__ sw,
                                                         const unsigned long long* __restrict__ grp_ptr,
                                                         const int32_t* __restrict__ grp_start,
                                                         const int32_t* __restrict__ n_groups,
                                                         const int32_t* __restrict__ ent_dst,
                                                         const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                         float* __restrict__ out) {
    static_assert(NFF_BLKS % 8 == 0);
    constexpr int kRowB = NFF_BLKS * 17;
    constexpr int kPairB = 2 * kRowB;
    constexpr int kPairU4 = kPairB / 16;
    const int ng = *n_groups;
    if (by >= ng) return;
    const int row0 = bx * 16 + warp * 2;
    const int half = lane >> 4;
    const int t = lane & 15;
    const int r = row0 + half;
    uint8_t* sw_w = sw + warp * kPairB;
    const size_t w_off0 = L.down_off + static_cast<size_t>(row0) * L.d_row;

    auto issue_pair = [&](const uint8_t* src) {
        constexpr int kFull = kPairU4 / 32;
        constexpr int kRem = kPairU4 % 32;
#pragma unroll
        for (int i = 0; i < kFull; ++i) {
            const int u = i * 32 + lane;
            mxfp4_cp_async_ca_16(sw_w + u * 16, src + u * 16);
        }
        if constexpr (kRem > 0) {
            if (lane < kRem) {
                const int u = kFull * 32 + lane;
                mxfp4_cp_async_ca_16(sw_w + u * 16, src + u * 16);
            }
        }
        mxfp4_cp_async_commit();
    };

    if constexpr (DEP) {
        if (row0 < L.n_embd) issue_pair(reinterpret_cast<const uint8_t*>(grp_ptr[by]) + w_off0);
        pdl_wait();
        pdl_launch_dependents();
    }
    if (row0 >= L.n_embd) return;
    const uint8_t* s_my_row = sw_w + half * kRowB;
    for (int g = by; g < ng; g += gy) {
        if (!DEP || g != by) {
            __syncwarp();
            issue_pair(reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off0);
        }
        mxfp4_cp_async_wait<0>();
        __syncwarp();
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const int off1[1] = {e * NFF_BLKS};
                float s1[1];
                mxfp4_down_sub16_dot<NFF_BLKS, 1, true>(s_my_row, hq, off1, 1, t, s1);
                if (t == 0) out[static_cast<size_t>(ent_dst[e]) * L.n_embd + r] = s1[0];
            } else if (n == 2) {
                const int off2[2] = {e * NFF_BLKS, (e + 1) * NFF_BLKS};
                float s2[2];
                mxfp4_down_sub16_dot<NFF_BLKS, 2, true>(s_my_row, hq, off2, 2, t, s2);
                if (t < 2) out[static_cast<size_t>(ent_dst[e + t]) * L.n_embd + r] = t == 0 ? s2[0] : s2[1];
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * NFF_BLKS;
                float s[GRP_NC];
                mxfp4_down_sub16_dot<NFF_BLKS, GRP_NC, false>(s_my_row, hq, off, n, t, s);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && t == c) out[static_cast<size_t>(ent_dst[e + c]) * L.n_embd + r] = s[c];
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) native_gu_mxfp4_cpasync_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq,
    NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) {
    __shared__ alignas(16) uint8_t sw[8 * 2 * 544];
    mxfp4_gu_cpasync_stage(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(gridDim.y),
                           static_cast<int>(threadIdx.x >> 5), static_cast<int>(threadIdx.x & 31), sw, grp_ptr,
                           grp_start, n_groups, ent_tok, xq, L, gate, up);
}

template<int NFF_BLKS, bool DEP = false>
__global__ void __launch_bounds__(256, 4) native_down_mxfp4_cpasync_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst, const block_q8_1* __restrict__ hq,
    NativeExpertLayout L, float* __restrict__ out) {
    __shared__ alignas(16) uint8_t sw[8 * 2 * NFF_BLKS * 17];
    mxfp4_down_cpasync_stage<NFF_BLKS, DEP>(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                                            static_cast<int>(gridDim.y), static_cast<int>(threadIdx.x >> 5),
                                            static_cast<int>(threadIdx.x & 31), sw, grp_ptr, grp_start, n_groups,
                                            ent_dst, hq, L, out);
}

// MXFP4 gate/up rows of 24 blocks (n_embd 768): a row is 408 bytes, so an even row and the next are 816 bytes from a
// 16-byte boundary (51 cp.async copies). Lane l takes calls l and l + 32 of each row (blocks l / 2 and 16 + l / 2, the
// second for l < 16), in row_dot_multi's order and warp tree, so the bits are native_gu_multi_kernel's.
__device__ __forceinline__ void mxfp4_pair24_copy(const uint8_t* __restrict__ wpair, uint8_t* __restrict__ sw, int lane) {
    for (int u = lane; u < 51; u += 32) mxfp4_cp_async_ca_16(sw + u * 16, wpair + u * 16);
}

template<int NC, bool EXACT_N>
__device__ __forceinline__ void mxfp4_gu_pair24(const uint8_t* __restrict__ sw, const block_q8_1* __restrict__ xq,
                                                const int (&off)[NC], int n, int lane, float* __restrict__ dst, int e,
                                                int64_t n_ff, int r0) {
    const int kbx_l = lane >> 1, iqs = (lane & 1) << 1;
    float s0[NC], s1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s0[c] = s1[c] = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int kbx = p * 16 + kbx_l;
        if (kbx < 24) {
            const Split<39>::W w0 = mxfp4_load_smem(sw, kbx, iqs);
            const Split<39>::W w1 = mxfp4_load_smem(sw + 408, kbx, iqs);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (EXACT_N || c < n) {
                    const Mxfp4Q8Half xh = mxfp4_load_q8_half(xq + off[c] + kbx, iqs);
                    s0[c] += mxfp4_apply_q8_half(w0, xh);
                    s1[c] += mxfp4_apply_q8_half(w1, xh);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            const float v0 = warp_sum(s0[c]);
            const float v1 = warp_sum(s1[c]);
            if (lane == 0) dst[static_cast<size_t>(e + c) * n_ff + r0 + 0] = v0;
            if (lane == 1) dst[static_cast<size_t>(e + c) * n_ff + r0 + 1] = v1;
        }
    }
}

// A warp a pair of rows (GU_ROWS pairs a block), the groups strided by gridDim.y as native_gu_mxfp4_cpasync_kernel.
__global__ void __launch_bounds__(256) native_gu_mxfp4_pair24_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq,
    NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) {
    __shared__ alignas(16) uint8_t sw[GU_ROWS * 816];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ng = *n_groups;
    if (ng <= (int) gridDim.y) pdl_launch_dependents();   // one pass of groups, as native_gu_multi_kernel<.., KC>
    if ((int) blockIdx.y >= ng) return;
    const int row0 = 2 * ((int) blockIdx.x * GU_ROWS + warp);
    if (row0 >= 2 * L.n_ff) return;
    const bool is_up = row0 >= L.n_ff;
    const int r0 = is_up ? row0 - static_cast<int>(L.n_ff) : row0;
    const size_t w_off = (is_up ? L.up_off : 0) + static_cast<size_t>(r0) * L.gu_row;
    const int xb = static_cast<int>(L.n_embd / 32);
    uint8_t* sw_w = sw + warp * 816;
    float* dst = is_up ? up : gate;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        __syncwarp();
        mxfp4_pair24_copy(reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off, sw_w, lane);
        mxfp4_cp_async_commit();
        mxfp4_cp_async_wait<0>();
        __syncwarp();
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const int off1[1] = {ent_tok[e] * xb};
                mxfp4_gu_pair24<1, true>(sw_w, xq, off1, 1, lane, dst, e, L.n_ff, r0);
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
                mxfp4_gu_pair24<GRP_NC, false>(sw_w, xq, off, n, lane, dst, e, L.n_ff, r0);
            }
        }
    }
}

inline bool mxfp4_gu_pair24_usable(const NativeExpertLayout& L) {
    return L.gu_type == 39 && L.up_type == 39 && L.n_embd == 768 && L.gu_row == 408 && L.n_ff % 2 == 0 &&
           L.up_off % 16 == 0 && L.bytes % 16 == 0;
}

inline bool mxfp4_gu_cpasync_usable(const NativeExpertLayout& L) {
    return L.gu_type == 39 && L.up_type == 39 && L.n_embd >= 512 && L.n_embd % 512 == 0 && L.n_ff % 2 == 0 &&
           L.gu_row % 16 == 0 && L.up_off % 16 == 0 && L.bytes % 16 == 0;
}

inline bool mxfp4_down_cpasync_usable(const NativeExpertLayout& L) {
    return L.d_type == 39 && (L.n_ff == 2304 || L.n_ff == 2048) && L.n_embd % 2 == 0 && L.down_off % 16 == 0 &&
           L.bytes % 16 == 0;
}

}  // namespace
}  // namespace xolotl::kernels
