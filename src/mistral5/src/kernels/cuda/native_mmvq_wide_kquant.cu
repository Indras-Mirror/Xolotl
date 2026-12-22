// Exact wide-column (ncols > 8) Q6_K, Q5_K, and Q4_K MMVQ on int8 tensor cores (mma.sync.aligned.m16n8k32.s8).
//
// Q6_K: each 256-element block splits into 4 byte-disjoint quarters hs = 0..3 (iqs = 8 * hs + q, q = 0..7),
// each touching 2 Q8_1 blocks (bq8_offset and bq8_offset + 2). Centered 6-bit weights [-32..31] fit signed int8,
// and k-masking mma.m16n8k32.s8 to a single q yields exact DP4A(vi, u, 0) for 16 rows x 8 columns at once.
// Four warps (hs = 0..3) cover 16 output rows x 16 columns (NTILES = 2), accumulate reference warps
// yy = 0..3 in ascending kbx and fold yy in ascending order into s_part[8 * hs + q][slot], then replay
// native_q6_k_mmvq_kernel's exact XOR butterfly (16, 8, 4, 2, 1).
//
// Q5_K / Q4_K: each 256-element block splits into 4 sub-block pairs j = 0..3 (bq8_offset = 2 * j), each with
// 4 lanes q = 0..3 computing DP4A(v0, u0, DP4A(v1, u1, 0)). Unsigned 4/5-bit weights [0..15]/[0..31] fit signed
// int8, so masking mma.m16n8k32.s8 to t == q yields exact dot1 for 16 rows x 8 columns in 1 MMA; dot2 depends
// only on x and is computed once per column and broadcast via warp shuffle. Eight warps (h = wp >> 2, j = wp & 3)
// accumulate reference warps yy = 0..3 (kbx = 2 * yy + h, +8, ...) and fold into s_part[4 * wp + q][slot], then
// replay native_q5_k_mmvq_kernel / native_q4_k_mmvq_kernel's exact XOR butterfly (16, 8, 4, 2, 1).
//
// Every output column is bitwise identical to a single-column native_mmvq call on the same Q8_1 bytes.
#include "basalt/kernels/dp4a.hpp"
#include "native_mmvq_wide.hpp"
#include "native_mmvq_wide_common.cuh"

#include <atomic>
#include <mutex>
#include <type_traits>

namespace basalt::kernels {
namespace {

using detail::WideQ4KBlock;
using detail::WideQ5KBlock;
using detail::WideQ6KBlock;
using detail::WideQ81Block;
using detail::wide_device_sms;
using detail::wide_launch_check;
using detail::wide_load_int_b2;
using detail::wide_part_smem_bytes;
using detail::wide_reduce_epilogue;

// ---- Q6_K (16 rows x 16 cols/CTA, 4 warps, 32 KiB SMEM) ----------------------------------------

__global__ void __launch_bounds__(128, 2)
native_q6k_mma_wide_kernel(const WideQ6KBlock* __restrict__ w, const WideQ81Block* __restrict__ x,
                           float* __restrict__ y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NTILES = 2;
    constexpr int SLOTS = 128 * NTILES;
    extern __shared__ float s_part[];   // [32][SLOTS]

    pdl_launch_dependents();
    pdl_wait();

    const int wp = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31), g = lane >> 2, t = lane & 3;
    const int hs = wp;                  // 0..3
    const int half = hs >> 1;
    const int sub = hs & 1;
    const int bq8_0 = 4 * half + sub;
    const int ql_w0 = 8 * hs + t, ql_w1 = 8 * hs + 4 + t;
    const int qh_w0 = 8 * half + t, qh_w1 = 8 * half + 4 + t;
    const int vh_shift = 2 * sub;
    const int sc_base = 8 * half + 2 * sub;

    const int row0 = int(blockIdx.x) * 16;
    const int c0 = int(blockIdx.y) * (8 * NTILES);
    const int nc = min(8 * NTILES, ncols - c0);
    const int nb = n_in / detail::kWideQK;
    const int x_stride = n_in / detail::kWideQ8K;
    const WideQ6KBlock* wa = w + std::size_t(min(row0 + g, n_out - 1)) * nb;
    const WideQ6KBlock* wb = w + std::size_t(min(row0 + g + 8, n_out - 1)) * nb;

#pragma unroll
    for (int yy = 0; yy < 4; ++yy) {
        float acc[NTILES][8][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
            for (int q = 0; q < 8; ++q)
#pragma unroll
                for (int f = 0; f < 4; ++f) acc[nt][q][f] = 0.0f;

        for (int kbx = yy; kbx < nb; kbx += 4) {
            const WideQ6KBlock* ba = wa + kbx;
            const WideQ6KBlock* bb = wb + kbx;
            const int vl_a0 = wide_load_int_b2(ba->ql, ql_w0);
            const int vl_a1 = wide_load_int_b2(ba->ql, ql_w1);
            const int vh_a0 = wide_load_int_b2(ba->qh, qh_w0) >> vh_shift;
            const int vh_a1 = wide_load_int_b2(ba->qh, qh_w1) >> vh_shift;
            const int vl_b0 = wide_load_int_b2(bb->ql, ql_w0);
            const int vl_b1 = wide_load_int_b2(bb->ql, ql_w1);
            const int vh_b0 = wide_load_int_b2(bb->qh, qh_w0) >> vh_shift;
            const int vh_b1 = wide_load_int_b2(bb->qh, qh_w1) >> vh_shift;

            const uint32_t a0_0 = uint32_t(__vsubss4((vl_a0 & 0x0f0f0f0f) | int((uint32_t(vh_a0) << 4) & 0x30303030u), 0x20202020));
            const uint32_t a2_0 = uint32_t(__vsubss4((vl_a1 & 0x0f0f0f0f) | int((uint32_t(vh_a1) << 4) & 0x30303030u), 0x20202020));
            const uint32_t a1_0 = uint32_t(__vsubss4((vl_b0 & 0x0f0f0f0f) | int((uint32_t(vh_b0) << 4) & 0x30303030u), 0x20202020));
            const uint32_t a3_0 = uint32_t(__vsubss4((vl_b1 & 0x0f0f0f0f) | int((uint32_t(vh_b1) << 4) & 0x30303030u), 0x20202020));

            const uint32_t a0_1 = uint32_t(__vsubss4(((vl_a0 >> 4) & 0x0f0f0f0f) | (vh_a0 & 0x30303030), 0x20202020));
            const uint32_t a2_1 = uint32_t(__vsubss4(((vl_a1 >> 4) & 0x0f0f0f0f) | (vh_a1 & 0x30303030), 0x20202020));
            const uint32_t a1_1 = uint32_t(__vsubss4(((vl_b0 >> 4) & 0x0f0f0f0f) | (vh_b0 & 0x30303030), 0x20202020));
            const uint32_t a3_1 = uint32_t(__vsubss4(((vl_b1 >> 4) & 0x0f0f0f0f) | (vh_b1 & 0x30303030), 0x20202020));

            const float da = __half2float(ba->d);
            const float db = __half2float(bb->d);
            const int sc0_a_lo = ba->scales[sc_base + 0], sc0_a_hi = ba->scales[sc_base + 1];
            const int sc1_a_lo = ba->scales[sc_base + 4], sc1_a_hi = ba->scales[sc_base + 5];
            const int sc0_b_lo = bb->scales[sc_base + 0], sc0_b_hi = bb->scales[sc_base + 1];
            const int sc1_b_lo = bb->scales[sc_base + 4], sc1_b_hi = bb->scales[sc_base + 5];

            const int x_blk0 = kbx * 8 + bq8_0;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int cb = c0 + 8 * nt;
                if (cb >= ncols) continue;
                const int cg = cb + g;
                const WideQ81Block* xg0 = cg < ncols ? x + std::size_t(cg) * x_stride + x_blk0 : nullptr;
                const WideQ81Block* xg1 = xg0 ? xg0 + 2 : nullptr;
                const uint32_t b0_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[t]) : 0u;
                const uint32_t b1_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[4 + t]) : 0u;
                const uint32_t b0_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[t]) : 0u;
                const uint32_t b1_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[4 + t]) : 0u;

                const WideQ81Block* xc0 = x + std::size_t(min(cb + 2 * t, ncols - 1)) * x_stride + x_blk0;
                const WideQ81Block* xc1 = x + std::size_t(min(cb + 2 * t + 1, ncols - 1)) * x_stride + x_blk0;
                const float d8_0_c0 = __low2float(xc0[0].ds), d8_1_c0 = __low2float(xc0[2].ds);
                const float d8_0_c1 = __low2float(xc1[0].ds), d8_1_c1 = __low2float(xc1[2].ds);

#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const bool mine = (t == (q & 3));
                    const bool hi = (q >= 4);
                    int d0[4], d1[4];
                    detail::wide_mma_s8(d0, mine && !hi ? a0_0 : 0u, mine && !hi ? a1_0 : 0u,
                                        mine && hi ? a2_0 : 0u, mine && hi ? a3_0 : 0u, b0_0, b1_0);
                    detail::wide_mma_s8(d1, mine && !hi ? a0_1 : 0u, mine && !hi ? a1_1 : 0u,
                                        mine && hi ? a2_1 : 0u, mine && hi ? a3_1 : 0u, b0_1, b1_1);
                    const int sc0_a = hi ? sc0_a_hi : sc0_a_lo;
                    const int sc1_a = hi ? sc1_a_hi : sc1_a_lo;
                    const int sc0_b = hi ? sc0_b_hi : sc0_b_lo;
                    const int sc1_b = hi ? sc1_b_hi : sc1_b_lo;
                    float s0 = 0.0f; s0 += d8_0_c0 * (d0[0] * sc0_a); s0 += d8_1_c0 * (d1[0] * sc1_a);
                    acc[nt][q][0] += da * s0;
                    float s1 = 0.0f; s1 += d8_0_c1 * (d0[1] * sc0_a); s1 += d8_1_c1 * (d1[1] * sc1_a);
                    acc[nt][q][1] += da * s1;
                    float s2 = 0.0f; s2 += d8_0_c0 * (d0[2] * sc0_b); s2 += d8_1_c0 * (d1[2] * sc1_b);
                    acc[nt][q][2] += db * s2;
                    float s3 = 0.0f; s3 += d8_0_c1 * (d0[3] * sc0_b); s3 += d8_1_c1 * (d1[3] * sc1_b);
                    acc[nt][q][3] += db * s3;
                }
            }
        }

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            if (c0 + 8 * nt >= ncols) continue;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int L = 8 * hs + q;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const int slot = (nt * 4 + f) * 32 + lane;
                    const int idx = L * SLOTS + slot;
                    s_part[idx] = yy == 0 ? acc[nt][q][f] : s_part[idx] + acc[nt][q][f];
                }
            }
        }
    }
    __syncthreads();
    wide_reduce_epilogue<NTILES, 128>(s_part, y, row0, c0, nc, n_out, std::size_t(n_out));
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

// ---- Q5_K & Q4_K -------------------------------------------------------------------------------

__device__ __forceinline__ void decode_q45_scales(const uint8_t* __restrict__ scales_bytes, int j,
                                                  int& sc0, int& sc1, int& m0, int& m1) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales_bytes);
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    const uint16_t a0 = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    const uint16_t a1 = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    sc0 = int(a0 & 0xffu);
    sc1 = int((a0 >> 8) & 0xffu);
    m0 = int(a1 & 0xffu);
    m1 = int((a1 >> 8) & 0xffu);
}

template <bool IsQ5K, int NTILES>
__global__ void __launch_bounds__(256, NTILES <= 2 ? 2 : 1)
native_q45k_mma_wide_kernel(const std::conditional_t<IsQ5K, WideQ5KBlock, WideQ4KBlock>* __restrict__ w,
                            const WideQ81Block* __restrict__ x, float* __restrict__ y,
                            int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using Block = std::conditional_t<IsQ5K, WideQ5KBlock, WideQ4KBlock>;
    constexpr int SLOTS = 128 * NTILES;
    extern __shared__ float s_part[];   // [32][SLOTS]

    pdl_launch_dependents();
    pdl_wait();

    const int wp = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31), g = lane >> 2, t = lane & 3;
    const int h = wp >> 2;              // 0..1 (half-warp of reference)
    const int j = wp & 3;               // 0..3 (sub-block pair)
    const int bq8_offset = 2 * j;
    const int qs_off = 16 * bq8_offset + 4 * t;

    const int row0 = int(blockIdx.x) * 16;
    const int c0 = int(blockIdx.y) * (8 * NTILES);
    const int nc = min(8 * NTILES, ncols - c0);
    const int nb = n_in / detail::kWideQK;
    const int x_stride = n_in / detail::kWideQ8K;
    const Block* wa = w + std::size_t(min(row0 + g, n_out - 1)) * nb;
    const Block* wb = w + std::size_t(min(row0 + g + 8, n_out - 1)) * nb;

#pragma unroll
    for (int yy = 0; yy < 4; ++yy) {
        float acc[NTILES][4][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
                for (int f = 0; f < 4; ++f) acc[nt][q][f] = 0.0f;

        for (int kbx = 2 * yy + h; kbx < nb; kbx += 8) {
            const Block* ba = wa + kbx;
            const Block* bb = wb + kbx;
            const int* qla = reinterpret_cast<const int*>(ba->qs + qs_off);
            const int* qlb = reinterpret_cast<const int*>(bb->qs + qs_off);
            const int vla0 = qla[0], vla1 = qla[4];
            const int vlb0 = qlb[0], vlb1 = qlb[4];

            uint32_t v00_a, v10_a, v01_a, v11_a;
            uint32_t v00_b, v10_b, v01_b, v11_b;
            if constexpr (IsQ5K) {
                const int* qha = reinterpret_cast<const int*>(ba->qh + 4 * t);
                const int* qhb = reinterpret_cast<const int*>(bb->qh + 4 * t);
                const int vha0 = qha[0] >> bq8_offset, vha1 = qha[4] >> bq8_offset;
                const int vhb0 = qhb[0] >> bq8_offset, vhb1 = qhb[4] >> bq8_offset;
                v00_a = uint32_t(vla0 & 0x0f0f0f0f) | ((uint32_t(vha0) << 4) & 0x10101010u);
                v10_a = uint32_t(vla1 & 0x0f0f0f0f) | ((uint32_t(vha1) << 4) & 0x10101010u);
                v01_a = uint32_t((vla0 >> 4) & 0x0f0f0f0f) | ((uint32_t(vha0 >> 1) << 4) & 0x10101010u);
                v11_a = uint32_t((vla1 >> 4) & 0x0f0f0f0f) | ((uint32_t(vha1 >> 1) << 4) & 0x10101010u);
                v00_b = uint32_t(vlb0 & 0x0f0f0f0f) | ((uint32_t(vhb0) << 4) & 0x10101010u);
                v10_b = uint32_t(vlb1 & 0x0f0f0f0f) | ((uint32_t(vhb1) << 4) & 0x10101010u);
                v01_b = uint32_t((vlb0 >> 4) & 0x0f0f0f0f) | ((uint32_t(vhb0 >> 1) << 4) & 0x10101010u);
                v11_b = uint32_t((vlb1 >> 4) & 0x0f0f0f0f) | ((uint32_t(vhb1 >> 1) << 4) & 0x10101010u);
            } else {
                v00_a = uint32_t(vla0 & 0x0f0f0f0f);
                v10_a = uint32_t(vla1 & 0x0f0f0f0f);
                v01_a = uint32_t((vla0 >> 4) & 0x0f0f0f0f);
                v11_a = uint32_t((vla1 >> 4) & 0x0f0f0f0f);
                v00_b = uint32_t(vlb0 & 0x0f0f0f0f);
                v10_b = uint32_t(vlb1 & 0x0f0f0f0f);
                v01_b = uint32_t((vlb0 >> 4) & 0x0f0f0f0f);
                v11_b = uint32_t((vlb1 >> 4) & 0x0f0f0f0f);
            }

            int sc0_a, sc1_a, m0_a, m1_a;
            int sc0_b, sc1_b, m0_b, m1_b;
            decode_q45_scales(ba->scales, j, sc0_a, sc1_a, m0_a, m1_a);
            decode_q45_scales(bb->scales, j, sc0_b, sc1_b, m0_b, m1_b);
            const float2 dmf_a = __half22float2(ba->dm);
            const float2 dmf_b = __half22float2(bb->dm);

            const int x_blk0 = kbx * 8 + bq8_offset;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int cb = c0 + 8 * nt;
                if (cb >= ncols) continue;
                const int cg = cb + g;
                const WideQ81Block* xg0 = cg < ncols ? x + std::size_t(cg) * x_stride + x_blk0 : nullptr;
                const WideQ81Block* xg1 = xg0 ? xg0 + 1 : nullptr;
                const uint32_t b0_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[t]) : 0u;
                const uint32_t b1_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[4 + t]) : 0u;
                const uint32_t b0_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[t]) : 0u;
                const uint32_t b1_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[4 + t]) : 0u;

                const int d2_0_my = DP4A(0x01010101, int(b0_0), DP4A(0x01010101, int(b1_0), 0));
                const int d2_1_my = DP4A(0x01010101, int(b0_1), DP4A(0x01010101, int(b1_1), 0));

                const WideQ81Block* xc0 = x + std::size_t(min(cb + 2 * t, ncols - 1)) * x_stride + x_blk0;
                const WideQ81Block* xc1 = x + std::size_t(min(cb + 2 * t + 1, ncols - 1)) * x_stride + x_blk0;
                const float d8_0_c0 = __low2float(xc0[0].ds), d8_1_c0 = __low2float(xc0[1].ds);
                const float d8_0_c1 = __low2float(xc1[0].ds), d8_1_c1 = __low2float(xc1[1].ds);

#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const bool mine = (t == q);
                    int d0[4], d1[4];
                    detail::wide_mma_s8(d0, mine ? v00_a : 0u, mine ? v00_b : 0u,
                                        mine ? v10_a : 0u, mine ? v10_b : 0u, b0_0, b1_0);
                    detail::wide_mma_s8(d1, mine ? v01_a : 0u, mine ? v01_b : 0u,
                                        mine ? v11_a : 0u, mine ? v11_b : 0u, b0_1, b1_1);
                    const int d2_0_c0 = __shfl_sync(0xffffffff, d2_0_my, 4 * (2 * t) + q);
                    const int d2_0_c1 = __shfl_sync(0xffffffff, d2_0_my, 4 * (2 * t + 1) + q);
                    const int d2_1_c0 = __shfl_sync(0xffffffff, d2_1_my, 4 * (2 * t) + q);
                    const int d2_1_c1 = __shfl_sync(0xffffffff, d2_1_my, 4 * (2 * t + 1) + q);

                    float sd0 = 0.0f, sm0 = 0.0f;
                    sd0 += d8_0_c0 * (d0[0] * sc0_a); sm0 += d8_0_c0 * (d2_0_c0 * m0_a);
                    sd0 += d8_1_c0 * (d1[0] * sc1_a); sm0 += d8_1_c0 * (d2_1_c0 * m1_a);
                    acc[nt][q][0] += dmf_a.x * sd0 - dmf_a.y * sm0;

                    float sd1 = 0.0f, sm1 = 0.0f;
                    sd1 += d8_0_c1 * (d0[1] * sc0_a); sm1 += d8_0_c1 * (d2_0_c1 * m0_a);
                    sd1 += d8_1_c1 * (d1[1] * sc1_a); sm1 += d8_1_c1 * (d2_1_c1 * m1_a);
                    acc[nt][q][1] += dmf_a.x * sd1 - dmf_a.y * sm1;

                    float sd2 = 0.0f, sm2 = 0.0f;
                    sd2 += d8_0_c0 * (d0[2] * sc0_b); sm2 += d8_0_c0 * (d2_0_c0 * m0_b);
                    sd2 += d8_1_c0 * (d1[2] * sc1_b); sm2 += d8_1_c0 * (d2_1_c0 * m1_b);
                    acc[nt][q][2] += dmf_b.x * sd2 - dmf_b.y * sm2;

                    float sd3 = 0.0f, sm3 = 0.0f;
                    sd3 += d8_0_c1 * (d0[3] * sc0_b); sm3 += d8_0_c1 * (d2_0_c1 * m0_b);
                    sd3 += d8_1_c1 * (d1[3] * sc1_b); sm3 += d8_1_c1 * (d2_1_c1 * m1_b);
                    acc[nt][q][3] += dmf_b.x * sd3 - dmf_b.y * sm3;
                }
            }
        }

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            if (c0 + 8 * nt >= ncols) continue;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int L = 4 * wp + q;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const int slot = (nt * 4 + f) * 32 + lane;
                    const int idx = L * SLOTS + slot;
                    s_part[idx] = yy == 0 ? acc[nt][q][f] : s_part[idx] + acc[nt][q][f];
                }
            }
        }
    }
    __syncthreads();
    wide_reduce_epilogue<NTILES, 256>(s_part, y, row0, c0, nc, n_out, std::size_t(n_out));
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

// ---- Capability cache & dispatch ---------------------------------------------------------------

std::mutex& kquant_wide_mutex() {
    static std::mutex m;
    return m;
}

int kquant_wide_mma_ready() {
    static std::atomic<int> state[64];   // 0 unknown, -1 unsupported, 1 <=32 KiB smem, 2 <=64 KiB dynamic smem
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    int v = state[dev].load(std::memory_order_acquire);
    if (v == 0) {
        std::lock_guard<std::mutex> lk(kquant_wide_mutex());
        v = state[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            int major = 0, sms = 0;
            cudaFuncAttributes fa[7]{};
            const bool ok =
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[0], native_q6k_mma_wide_kernel) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[1], native_q45k_mma_wide_kernel<true, 1>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[2], native_q45k_mma_wide_kernel<true, 2>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[3], native_q45k_mma_wide_kernel<true, 4>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[4], native_q45k_mma_wide_kernel<false, 1>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[5], native_q45k_mma_wide_kernel<false, 2>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[6], native_q45k_mma_wide_kernel<false, 4>) == cudaSuccess &&
                major >= 8 && sms > 0 &&
                fa[0].ptxVersion >= 80 && fa[1].ptxVersion >= 80 && fa[2].ptxVersion >= 80 &&
                fa[3].ptxVersion >= 80 && fa[4].ptxVersion >= 80 && fa[5].ptxVersion >= 80 &&
                fa[6].ptxVersion >= 80;
            if (!ok) {
                (void) cudaGetLastError();
                v = -1;
            } else {
                const int smem64 = int(wide_part_smem_bytes<4>());
                const bool s64 =
                    cudaFuncSetAttribute(native_q45k_mma_wide_kernel<true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         smem64) == cudaSuccess &&
                    cudaFuncSetAttribute(native_q45k_mma_wide_kernel<false, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         smem64) == cudaSuccess;
                if (!s64) (void) cudaGetLastError();
                v = s64 ? 2 : 1;
            }
            state[dev].store(v, std::memory_order_release);
        }
    }
    return v > 0 ? v : 0;
}

template <bool IsQ5K>
bool launch_q45k(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                 int sms, int cap, cudaStream_t s) {
    using Block = std::conditional_t<IsQ5K, WideQ5KBlock, WideQ4KBlock>;
    const auto* w = static_cast<const Block*>(weights);
    const auto* x = static_cast<const WideQ81Block*>(x_q8_1);
    const unsigned gx = unsigned((n_out + 15) / 16);
    const unsigned gy32 = unsigned((ncols + 31) / 32);
    const unsigned gy16 = unsigned((ncols + 15) / 16);
    const unsigned gy8 = unsigned((ncols + 7) / 8);
    if (cap >= 2 && ncols > 16 && gy32 <= 65535u && std::size_t(gx) * gy32 >= std::size_t(sms)) {
        launch_pdl(native_q45k_mma_wide_kernel<IsQ5K, 4>, dim3(gx, gy32), dim3(256), wide_part_smem_bytes<4>(), s,
                   w, x, y, n_in, n_out, ncols);
        wide_launch_check();
        return true;
    }
    if (gy16 <= 65535u && std::size_t(gx) * gy16 >= std::size_t(sms)) {
        launch_pdl(native_q45k_mma_wide_kernel<IsQ5K, 2>, dim3(gx, gy16), dim3(256), wide_part_smem_bytes<2>(), s,
                   w, x, y, n_in, n_out, ncols);
        wide_launch_check();
        return true;
    }
    if (gy8 <= 65535u) {
        launch_pdl(native_q45k_mma_wide_kernel<IsQ5K, 1>, dim3(gx, gy8), dim3(256), wide_part_smem_bytes<1>(), s,
                   w, x, y, n_in, n_out, ncols);
        wide_launch_check();
        return true;
    }
    return false;
}

}  // namespace

namespace detail {

bool launch_kquant_wide(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                        int n_in, int n_out, int ncols, void* stream) {
    const int sms = wide_device_sms();
    const int cap = sms > 0 ? kquant_wide_mma_ready() : 0;
    if (cap == 0) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    if (ggml_type == 14) {
        // Fall back to the 2-row tiled kernel when 16-row W16 tiles would not occupy every SM.
        const auto* w = static_cast<const WideQ6KBlock*>(weights);
        const auto* x = static_cast<const WideQ81Block*>(x_q8_1);
        const unsigned gx = unsigned((n_out + 15) / 16);
        const unsigned gy16 = unsigned((ncols + 15) / 16);
        if (gy16 <= 65535u && std::size_t(gx) * gy16 >= std::size_t(sms)) {
            launch_pdl(native_q6k_mma_wide_kernel, dim3(gx, gy16), dim3(128), wide_part_smem_bytes<2>(), s,
                       w, x, y, n_in, n_out, ncols);
            wide_launch_check();
            return true;
        }
        return false;
    }
    if (ggml_type == 13) return launch_q45k<true>(weights, x_q8_1, y, n_in, n_out, ncols, sms, cap, s);
    if (ggml_type == 12) return launch_q45k<false>(weights, x_q8_1, y, n_in, n_out, ncols, sms, cap, s);
    return false;
}

}  // namespace detail
}  // namespace basalt::kernels
