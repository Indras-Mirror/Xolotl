// src/kernels/cuda/gqa_decode_mma.cuh - the decode of gqa_attn.cu on the tensor cores: the shared-memory layouts, the
// kernel, its shared-memory opt-in and the segment and window launches.
#pragma once

#include "gqa_decode.cuh"
#include "gqa_mma.cuh"

#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_cells.cuh"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace basalt::kernels {
namespace {

// ---------------------------------------------------------------- decode on the tensor cores
// Block (split b, KV head, NTL tiles of 16 query rows): the rows are the window's (row, head) pairs of the KV group,
// m = t G + h.  Its chunks b, b + gx, ... of CHUNK cells: K and V decoded to fp16 in shared memory once for every tile,
// S = Q K^T on mma m16n8k16 (fp16 in, fp32 accumulate), an online softmax per row over its cells, O = O alpha + P V (P in
// fp16) on mma; the rows' partials {max, sum, O} go to the merge.  A tile stops at its own rows' last chunk.  Every row's
// arithmetic is its own (mma columns and rows never meet, a row keeps its place in its tile), the chunks follow positions
// and the splits the capacity, so a row's bits are the same at any window width and any NTL.
template <int HD, int NTL>
struct DecodeDynSmem {
    __half qs[16 * NTL][HD];
    __half ks[CHUNK][HD];
    __half vs[CHUNK][HD];
    int64_t rlo[16 * NTL], rhi[16 * NTL];
};

template <int HD, int NTL>
constexpr size_t decode_mma_dyn_smem() {
    if constexpr (HD == 256 && NTL == 2) return sizeof(DecodeDynSmem<HD, NTL>);
    else return 0;
}

template <bool Swizzle>
__device__ __forceinline__ int decode_smem_col(int row, int col) {
    if constexpr (Swizzle) return col ^ ((row & 7) << 3);
    else return col;
}

template <int HD, int NTL, bool Dyn>
struct DecodeStaticSmem {
    __half qs[16 * NTL][HD + 8];
    __half ks[CHUNK][HD + 8];
    __half vs[CHUNK][HD + 8];
    float ss[NTL == 2 ? 1 : 16 * NTL][NTL == 2 ? 1 : CHUNK + 1];
    float rm[NTL == 2 ? 1 : 16 * NTL], rl[NTL == 2 ? 1 : 16 * NTL], ra[NTL == 2 ? 1 : 16 * NTL];
    int64_t rlo[16 * NTL], rhi[16 * NTL];
};
template <int HD, int NTL>
struct DecodeStaticSmem<HD, NTL, true> {};

template <int HD, bool I8, bool F4, int NTL, class SegView = DecSegs>
// Two tiles: warp w takes tile w / 2 and the dims (w % 2) HD / 2 .. of its P V; S, the softmax and P of the tile's rows
// stay in its registers (the tile's two warps compute them alike), each row's sum taken in the order of the one-tile
// path's warp sum over the cell index, so a chunk needs two block barriers and the bits are the one-tile path's.
// (launched through launch_pdl: q and the cache come from the kernels before, read after pdl_wait, so not __restrict__;
// three blocks an SM at head width 128, two blocks an SM at head width 256 with NTL=2 swizzled dynamic shared memory)
// F4 (with I8): the quantized cache is NVFP4 (KvInt8::fp4), each 8 values from 4 code bytes and their group's scale byte
__global__ void __launch_bounds__(128, HD == 128 ? 3 : (NTL == 2 ? 2 : 1))
    decode_mma_kernel(const float* q_all, int n_head, int n_kv, const SegView segs, int n_chunks, float scale, float* part_all) {
    constexpr bool kDyn = (HD == 256 && NTL == 2);
    constexpr int LD = kDyn ? HD : (HD + 8);   // kDyn uses XOR bank-swizzle so two blocks fit in 100 KiB shared memory
    constexpr int NT = HD / 32;                // P V: a warp's 8-dim tiles
    constexpr int R = 16 * NTL;                // the block's rows
    constexpr int PL = CHUNK + 8;              // a probability row (halves): 16-byte aligned rows, ldmatrix without bank conflicts
    __shared__ __align__(16) DecodeStaticSmem<HD, NTL, kDyn> st_smem;
    auto& sm = [&]() -> auto& {
        if constexpr (kDyn) {
            extern __shared__ __align__(16) unsigned char dyn_smem[];
            return *reinterpret_cast<DecodeDynSmem<HD, NTL>*>(dyn_smem);
        } else {
            return st_smem;
        }
    }();
    auto& qs = sm.qs;
    auto& ks = sm.ks;
    auto& vs = sm.vs;
    auto& rlo = sm.rlo;
    auto& rhi = sm.rhi;
    // the chunk's fp16 probabilities, rows of PL, written over its K tile once every warp's S = Q K^T is done (the next
    // chunk's K is staged after the chunk's last barrier)
    [[maybe_unused]] __half* const ps = &ks[0][0];
    static_assert(R * PL <= CHUNK * LD, "decode attention: the probabilities fit the K tile");
    pdl_launch_dependents();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int kvh = blockIdx.y, gx = gridDim.x, G = n_head / n_kv;
    const int* tile0 = seg_tile0(segs);
    const int* rows0 = seg_row0(segs);
    const int sk = seg_of(tile0, seg_n(segs), (int) blockIdx.z), row0 = rows0[sk], T = rows0[sk + 1] - row0;
    const Range r = seg_range(segs, sk);
    const __half* kc = seg_kc(segs, sk);
    const __half* vc = seg_vc(segs, sk);
    const KvInt8 q8 = seg_q8(segs, sk);
    const KvFar fr = seg_far(segs, sk);
    const float* q = q_all + (int64_t) row0 * n_head * HD;
    float* part = part_all + (int64_t) row0 * n_head * gx * (HD + 2);
    const int M = T * G, m0 = ((int) blockIdx.z - tile0[sk]) * R;
    // the chunk's cells [from, to) of K and V as fp16 (int8: code x scale), zero past the last row's cells
    const auto load_kv = [&](int64_t c0, int64_t hi_max, int from, int to) {
        const int64_t cell0 = c0 % r.cap;
        for (int idx = tid; idx < CHUNK * HD / 8; idx += 128) {
            const int cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            if (cell < from || cell >= to) continue;
            uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
            if (c0 + cell < hi_max) {
                int64_t ce = cell0 + cell;
                if (ce >= r.cap) ce -= r.cap;
                const bool far_kv = kv_far(fr, ce);
                if (q8.k8v5) {
                    const KvInt8& c8 = far_kv ? fr.q8 : q8;
                    const auto* kb = kv_head(reinterpret_cast<const block_q8_0_kv*>(c8.k), c8.cs, ce, n_kv, kvh,
                                             (int64_t) (kv8_key_bytes(HD) / sizeof(block_q8_0_kv))) + d8 / 32;
                    const auto* vb = kv_head(reinterpret_cast<const block_q5_1_kv*>(c8.v), c8.cs, ce, n_kv, kvh,
                                             (int64_t) (kv8_value_bytes(HD) / sizeof(block_q5_1_kv))) + d8 / 32;
                    const int at = d8 % K8V5_BLOCK;
                    __half kh[8], vh[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        kh[e] = __float2half_rn(kv8_q8_value(*kb, at + e));
                        vh[e] = __float2half_rn(kv8_q5_value(*vb, at + e));
                    }
                    kw = *reinterpret_cast<uint4*>(kh);
                    vw = *reinterpret_cast<uint4*>(vh);
                } else if constexpr (F4) {
                    const KvInt8& c8 = far_kv ? fr.q8 : q8;
                    const uint8_t* kb = kv_head(reinterpret_cast<const uint8_t*>(c8.k), c8.cs, ce, n_kv, kvh, HD / 2) + d8 / 2;
                    const uint8_t* vb = kv_head(reinterpret_cast<const uint8_t*>(c8.v), c8.cs, ce, n_kv, kvh, HD / 2) + d8 / 2;
                    kw = kv4_decode8(*reinterpret_cast<const uint32_t*>(kb),
                                     kv_head(reinterpret_cast<const uint8_t*>(c8.ks), c8.cs, ce, n_kv, kvh, HD / 16)[d8 / 16]);
                    vw = kv4_decode8(*reinterpret_cast<const uint32_t*>(vb),
                                     kv_head(reinterpret_cast<const uint8_t*>(c8.vs), c8.cs, ce, n_kv, kvh, HD / 16)[d8 / 16]);
                } else if constexpr (I8) {
                    const KvInt8& c8 = far_kv ? fr.q8 : q8;
                    const float sk = __half2float(__ushort_as_half(kv_head((const uint16_t*) c8.ks, c8.cs, ce, n_kv, kvh, HD / 64)[d8 / 64]));
                    const float sv = __half2float(__ushort_as_half(kv_head((const uint16_t*) c8.vs, c8.cs, ce, n_kv, kvh, HD / 64)[d8 / 64]));
                    int8_t kb[8], vb[8];
                    *reinterpret_cast<int2*>(kb) = *reinterpret_cast<const int2*>(kv_head((const int8_t*) c8.k, c8.cs, ce, n_kv, kvh, HD) + d8);
                    *reinterpret_cast<int2*>(vb) = *reinterpret_cast<const int2*>(kv_head((const int8_t*) c8.v, c8.cs, ce, n_kv, kvh, HD) + d8);
                    __half2 kh[4], vh[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        kh[e] = __floats2half2_rn((float) kb[2 * e] * sk, (float) kb[2 * e + 1] * sk);
                        vh[e] = __floats2half2_rn((float) vb[2 * e] * sv, (float) vb[2 * e + 1] * sv);
                    }
                    kw = *reinterpret_cast<uint4*>(kh);
                    vw = *reinterpret_cast<uint4*>(vh);
                } else {
                    kw = *reinterpret_cast<const uint4*>(kv_head(far_kv ? (const __half*) fr.k : kc, far_kv ? 0 : q8.cs, ce, n_kv, kvh, HD) + d8);
                    vw = *reinterpret_cast<const uint4*>(kv_head(far_kv ? (const __half*) fr.v : vc, far_kv ? 0 : q8.cs, ce, n_kv, kvh, HD) + d8);
                }
            }
            *reinterpret_cast<uint4*>(&ks[cell][decode_smem_col<kDyn>(cell, d8)]) = kw;
            *reinterpret_cast<uint4*>(&vs[cell][decode_smem_col<kDyn>(cell, d8)]) = vw;
        }
    };
    // the next chunk's cells are fetched into registers while this one is computed (the same values, the same order of
    // arithmetic: only when the loads are issued changes); an int8 cache's codes take the first two words
    constexpr int NI = CHUNK * HD / 8 / 128;
    using Word = std::conditional_t<I8, uint2, uint4>;
    Word pk[NI], pv[NI];
    uint16_t psk[NI], psv[NI];
    unsigned pmask = 0;
    const auto fetch = [&](int64_t c0, int64_t hi_max, int to = CHUNK) {   // the cells [0, to) of the chunk
        const int64_t cell0 = c0 % r.cap;
        pmask = 0;
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int idx = tid + j * 128, cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            if (cell < to && c0 + cell < hi_max) {
                int64_t ce = cell0 + cell;
                if (ce >= r.cap) ce -= r.cap;
                const bool far_kv = kv_far(fr, ce);
                if constexpr (F4) {
                    const KvInt8& c8 = far_kv ? fr.q8 : q8;
                    psk[j] = kv_head(reinterpret_cast<const uint8_t*>(c8.ks), c8.cs, ce, n_kv, kvh, HD / 16)[d8 / 16];
                    psv[j] = kv_head(reinterpret_cast<const uint8_t*>(c8.vs), c8.cs, ce, n_kv, kvh, HD / 16)[d8 / 16];
                    pk[j].x = *reinterpret_cast<const uint32_t*>(kv_head(reinterpret_cast<const uint8_t*>(c8.k), c8.cs, ce, n_kv, kvh, HD / 2) + d8 / 2);
                    pv[j].x = *reinterpret_cast<const uint32_t*>(kv_head(reinterpret_cast<const uint8_t*>(c8.v), c8.cs, ce, n_kv, kvh, HD / 2) + d8 / 2);
                } else if constexpr (I8) {
                    const KvInt8& c8 = far_kv ? fr.q8 : q8;
                    psk[j] = kv_head((const uint16_t*) c8.ks, c8.cs, ce, n_kv, kvh, HD / 64)[d8 / 64];
                    psv[j] = kv_head((const uint16_t*) c8.vs, c8.cs, ce, n_kv, kvh, HD / 64)[d8 / 64];
                    pk[j] = *reinterpret_cast<const uint2*>(kv_head((const int8_t*) c8.k, c8.cs, ce, n_kv, kvh, HD) + d8);
                    pv[j] = *reinterpret_cast<const uint2*>(kv_head((const int8_t*) c8.v, c8.cs, ce, n_kv, kvh, HD) + d8);
                } else {
                    pk[j] = *reinterpret_cast<const uint4*>(kv_head(far_kv ? (const __half*) fr.k : kc, far_kv ? 0 : q8.cs, ce, n_kv, kvh, HD) + d8);
                    pv[j] = *reinterpret_cast<const uint4*>(kv_head(far_kv ? (const __half*) fr.v : vc, far_kv ? 0 : q8.cs, ce, n_kv, kvh, HD) + d8);
                }
                pmask |= 1u << j;
            }
        }
    };
    const auto commit = [&]() {
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int idx = tid + j * 128, cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
            if ((pmask >> j) & 1u) {
                if constexpr (F4) {
                    kw = kv4_decode8(pk[j].x, psk[j]);
                    vw = kv4_decode8(pv[j].x, psv[j]);
                } else if constexpr (I8) {
                    const float sk = __half2float(__ushort_as_half(psk[j]));
                    const float sv = __half2float(__ushort_as_half(psv[j]));
                    int8_t kb[8], vb[8];
                    *reinterpret_cast<uint2*>(kb) = pk[j];
                    *reinterpret_cast<uint2*>(vb) = pv[j];
                    __half2 kh[4], vh[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        kh[e] = __floats2half2_rn((float) kb[2 * e] * sk, (float) kb[2 * e + 1] * sk);
                        vh[e] = __floats2half2_rn((float) vb[2 * e] * sv, (float) vb[2 * e + 1] * sv);
                    }
                    kw = *reinterpret_cast<uint4*>(kh);
                    vw = *reinterpret_cast<uint4*>(vh);
                } else {
                    kw = pk[j];
                    vw = pv[j];
                }
            }
            *reinterpret_cast<uint4*>(&ks[cell][decode_smem_col<kDyn>(cell, d8)]) = kw;
            *reinterpret_cast<uint4*>(&vs[cell][decode_smem_col<kDyn>(cell, d8)]) = vw;
        }
    };
    bool staged = false;
    // before the wait: the rows' ranges (positions come from the host) and, of the block's first chunk, the cells below
    // the window's first position, which earlier windows wrote; the window's own cells and the queries come after it
    if (tid < R) {
        const int m = m0 + tid;
        rlo[tid] = m < M ? row_lo(r, m / G) : 0;
        rhi[tid] = m < M ? row_hi(r, m / G) : 0;
        if constexpr (NTL != 2) {
            st_smem.rm[tid] = kNeg;
            st_smem.rl[tid] = 0.0f;
        }
    }
    __syncthreads();
    int64_t hi_max = 0, tile_hi[NTL];   // past every row's cells, past each tile's
#pragma unroll
    for (int j = 0; j < NTL; ++j) {
        tile_hi[j] = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) tile_hi[j] = max(tile_hi[j], rhi[16 * j + i]);
        hi_max = max(hi_max, tile_hi[j]);
    }
    const int64_t own = row_pos0(r);   // cells from the window's first position on are this window's (written just before)
    const int64_t base = row_base_from(r, own);
    const int64_t first_c0 = (base + blockIdx.x) * CHUNK;
    if (first_c0 >= hi_max) return;   // a split past every row's cells: the merge reads none of its rows
    const int pre = (int) max((int64_t) 0, min((int64_t) CHUNK, own - first_c0));
    // An fp16 cache in device memory stages the first chunk and the queries with every load of a thread in flight at
    // once. The int8 and nvfp4 instances and a cache split into host memory keep the one-at-a-time staging: their chunk
    // loop is bound by how its reads are issued, and the code around it changes how the compiler schedules them.
    const bool burst = !I8 && !F4 && fr.at == INT64_MAX;
    if ((int) blockIdx.x < n_chunks && first_c0 < hi_max && pre > 0) {
        if (q8.k8v5 || !burst) {
            load_kv(first_c0, hi_max, 0, pre);
        } else {   // every load in flight at once; the cells from `pre` on are staged again after the wait
            fetch(first_c0, hi_max, pre);
            commit();
        }
    }
    pdl_wait();
    // the float4 query loads need a 16-byte aligned base (the rows' offsets are whole multiples of 4 floats)
    if (!burst || reinterpret_cast<uintptr_t>(q) % 16 != 0) {
        for (int idx = tid; idx < R * HD; idx += 128) {
            const int i = idx / HD, d = idx - i * HD, m = m0 + i;
            const float v = m < M ? q[((int64_t) (m / G) * n_head + kvh * G + m % G) * HD + d] * scale : 0.0f;
            qs[i][decode_smem_col<kDyn>(i, d)] = __float2half_rn(v);
        }
    } else {   // the queries: every load of a thread issued before its first store
        constexpr int NQ4 = R * HD / 4 / 128;
        static_assert(NQ4 * 128 * 4 == R * HD, "decode attention: the query tile in float4 per thread");
        float4 qv[NQ4];
#pragma unroll
        for (int j = 0; j < NQ4; ++j) {
            const int idx = tid + j * 128, i = idx / (HD / 4), d = (idx - i * (HD / 4)) * 4, m = m0 + i;
            qv[j] = m < M ? *reinterpret_cast<const float4*>(q + ((int64_t) (m / G) * n_head + kvh * G + m % G) * HD + d)
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int j = 0; j < NQ4; ++j) {
            const int idx = tid + j * 128, i = idx / (HD / 4), d = (idx - i * (HD / 4)) * 4, m = m0 + i;
            const float4 v = m < M ? make_float4(qv[j].x * scale, qv[j].y * scale, qv[j].z * scale, qv[j].w * scale)
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const __half2 lo = __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y));
            const __half2 hi = __halves2half2(__float2half_rn(v.z), __float2half_rn(v.w));
            uint2 u;
            u.x = *reinterpret_cast<const unsigned*>(&lo);
            u.y = *reinterpret_cast<const unsigned*>(&hi);
            *reinterpret_cast<uint2*>(&qs[i][decode_smem_col<kDyn>(i, d)]) = u;   // the swizzle moves whole groups of 8
        }
    }
    [[maybe_unused]] float acc[NTL == 2 ? 1 : NTL][NTL == 2 ? 1 : NT][4];
    if constexpr (NTL != 2) {
#pragma unroll
        for (int j = 0; j < NTL; ++j)
#pragma unroll
            for (int n = 0; n < NT; ++n) acc[j][n][0] = acc[j][n][1] = acc[j][n][2] = acc[j][n][3] = 0.0f;
    }
    [[maybe_unused]] float acc2[NTL == 2 ? HD / 16 : 1][4], rmr[2] = {kNeg, kNeg}, rlr[2] = {0.0f, 0.0f};   // two tiles: a warp's rows g, g + 8 of its tile
    if constexpr (NTL == 2) {
#pragma unroll
        for (int n = 0; n < HD / 16; ++n) acc2[n][0] = acc2[n][1] = acc2[n][2] = acc2[n][3] = 0.0f;
    }
    for (int chunk = blockIdx.x; chunk < n_chunks; chunk += gx) {
        const int64_t c0 = (base + chunk) * CHUNK;
        if (c0 >= hi_max) break;   // past every row's cells
        if (staged) commit();
        else load_kv(c0, hi_max, chunk == (int) blockIdx.x ? pre : 0, CHUNK);   // the first chunk's earlier cells are in
        staged = false;
        __syncthreads();
        if (!q8.k8v5 && chunk + gx < n_chunks) {   // the chunk after this one, in flight while this one is computed
            const int64_t c02 = (base + chunk + gx) * CHUNK;
            if (c02 < hi_max) {
                fetch(c02, hi_max);
                staged = true;
            }
        }
        if constexpr (NTL == 2) {
            const int j = warp >> 1, dh = warp & 1;
            if (c0 < tile_hi[j]) {
                // S of the tile's 16 rows and the chunk's 32 cells: s[nc] the cells nc 8 .. nc 8 + 7
                float s[CHUNK / 8][4];
#pragma unroll
                for (int nc = 0; nc < CHUNK / 8; ++nc) s[nc][0] = s[nc][1] = s[nc][2] = s[nc][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < HD; k += 16) {
                    unsigned a0, a1, a2, a3;
                    const int rq = 16 * j + (lane & 15);
                    ldsm_x4(a0, a1, a2, a3, &qs[rq][decode_smem_col<kDyn>(rq, k + (lane >> 4) * 8)]);
#pragma unroll
                    for (int nc = 0; nc < CHUNK / 8; ++nc) {
                        unsigned b0, b1;
                        const int rk = nc * 8 + (lane & 7);
                        ldsm_x2(b0, b1, &ks[rk][decode_smem_col<kDyn>(rk, k + ((lane >> 3) & 1) * 8)]);
                        mma16816(s[nc], a0, a1, a2, a3, b0, b1);
                    }
                }
                // rows ia (s[..][0..1]) and ib (s[..][2..3]), cell nc 8 + 2 c + e; a row's cells are its quad's
                const int ia = 16 * j + g, ib = ia + 8;
                float mxa = kNeg, mxb = kNeg;
#pragma unroll
                for (int nc = 0; nc < CHUNK / 8; ++nc)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int64_t pos = c0 + nc * 8 + 2 * c + e;
                        s[nc][e] = row_vis(r, (m0 + ia) / G, pos, rlo[ia], rhi[ia], own) ? s[nc][e] : -INFINITY;
                        s[nc][2 + e] = row_vis(r, (m0 + ib) / G, pos, rlo[ib], rhi[ib], own) ? s[nc][2 + e] : -INFINITY;
                        mxa = fmaxf(mxa, s[nc][e]);
                        mxb = fmaxf(mxb, s[nc][2 + e]);
                    }
#pragma unroll
                for (int o = 1; o <= 2; o <<= 1) {
                    mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, o));
                    mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, o));
                }
                const float mna = fmaxf(rmr[0], mxa), mnb = fmaxf(rmr[1], mxb);
#pragma unroll
                for (int nc = 0; nc < CHUNK / 8; ++nc)
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4)
                        s[nc][q4] = s[nc][q4] == -INFINITY ? 0.0f : exp2f(s[nc][q4] - (q4 < 2 ? mna : mnb));
                // each row's sum over the cell index's bits 4, 3 (the n blocks), 2, 1 (the quad), 0 (the pair)
                float l[2];
#pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                    float w[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float u0 = s[0][2 * hr + e] + s[2][2 * hr + e], u1 = s[1][2 * hr + e] + s[3][2 * hr + e];
                        w[e] = u0 + u1;
                        w[e] += __shfl_xor_sync(0xffffffffu, w[e], 2);
                        w[e] += __shfl_xor_sync(0xffffffffu, w[e], 1);
                    }
                    l[hr] = w[0] + w[1];
                }
                const float ala = exp2f(rmr[0] - mna), alb = exp2f(rmr[1] - mnb);
                rlr[0] = fmaf(rlr[0], ala, l[0]);
                rlr[1] = fmaf(rlr[1], alb, l[1]);
                rmr[0] = mna;
                rmr[1] = mnb;
#pragma unroll
                for (int n = 0; n < HD / 16; ++n) {
                    acc2[n][0] *= ala;
                    acc2[n][1] *= ala;
                    acc2[n][2] *= alb;
                    acc2[n][3] *= alb;
                }
                // O = O alpha + P V: P as the A fragments (k step kk the cells 16 kk ..), the warp's half of the dims
                const auto h2 = [](float lo, float hi) {
                    const __half2 h = __floats2half2_rn(lo, hi);
                    return *reinterpret_cast<const unsigned*>(&h);
                };
#pragma unroll
                for (int kk = 0; kk < CHUNK / 16; ++kk) {
                    const unsigned a0 = h2(s[2 * kk][0], s[2 * kk][1]), a1 = h2(s[2 * kk][2], s[2 * kk][3]);
                    const unsigned a2 = h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), a3 = h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
                    const int rv = kk * 16 + (lane & 15);
#pragma unroll
                    for (int n = 0; n < HD / 16; ++n) {
                        unsigned b0, b1;
                        ldsm_x2_t(b0, b1, &vs[rv][decode_smem_col<kDyn>(rv, dh * (HD / 2) + n * 8)]);
                        mma16816(acc2[n], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
        } else {
            // S = Q K^T: warp w the cells 8w .. 8w + 7 of each tile
#pragma unroll
            for (int job = warp; job < NTL * (CHUNK / 8); job += 4) {
                const int j = job / (CHUNK / 8), nc = job - j * (CHUNK / 8);
                if (c0 >= tile_hi[j]) continue;
                float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int k = 0; k < HD; k += 16) {
                    unsigned a0, a1, a2, a3, b0, b1;
                    ldsm_x4(a0, a1, a2, a3, &qs[16 * j + (lane & 15)][k + (lane >> 4) * 8]);
                    ldsm_x2(b0, b1, &ks[nc * 8 + (lane & 7)][k + ((lane >> 3) & 1) * 8]);
                    mma16816(s4, a0, a1, a2, a3, b0, b1);
                }
                st_smem.ss[16 * j + g][nc * 8 + 2 * c] = s4[0];
                st_smem.ss[16 * j + g][nc * 8 + 2 * c + 1] = s4[1];
                st_smem.ss[16 * j + g + 8][nc * 8 + 2 * c] = s4[2];
                st_smem.ss[16 * j + g + 8][nc * 8 + 2 * c + 1] = s4[3];
            }
            __syncthreads();
            // each row: the chunk's max over its cells, p = exp2(s - max') there (0 elsewhere), the running {max, sum}
            for (int i = warp; i < R; i += 4) {
                if (c0 >= tile_hi[i / 16]) continue;
                float pv[CHUNK / 32], mx = kNeg;
#pragma unroll
                for (int u = 0; u < CHUNK / 32; ++u) {
                    const int cc = lane + 32 * u;
                    const int64_t pos = c0 + cc;
                    pv[u] = row_vis(r, (m0 + i) / G, pos, rlo[i], rhi[i], own) ? st_smem.ss[i][cc] : -INFINITY;
                    mx = fmaxf(mx, pv[u]);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float mold = st_smem.rm[i], mnew = fmaxf(mold, mx);
                __syncwarp();   // every lane has read rm[i] before lane 0 writes it
                float l = 0.0f;
#pragma unroll
                for (int u = 0; u < CHUNK / 32; ++u) {
                    const float p = pv[u] == -INFINITY ? 0.0f : exp2f(pv[u] - mnew);
                    ps[i * PL + lane + 32 * u] = __float2half_rn(p);
                    l += p;
                }
                l = warp_sum(l);
                if (lane == 0) {
                    const float alpha = exp2f(mold - mnew);
                    st_smem.ra[i] = alpha;
                    st_smem.rl[i] = fmaf(st_smem.rl[i], alpha, l);
                    st_smem.rm[i] = mnew;
                }
            }
            __syncthreads();
            // O = O alpha + P V: warp w the dims w HD / 4 .. of each tile, a V fragment loaded once for every tile
            {
                bool on[NTL];
#pragma unroll
                for (int j = 0; j < NTL; ++j) {
                    on[j] = c0 < tile_hi[j];
                    if (!on[j]) continue;
                    const float ag = st_smem.ra[16 * j + g], ag8 = st_smem.ra[16 * j + g + 8];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        acc[j][n][0] *= ag;
                        acc[j][n][1] *= ag;
                        acc[j][n][2] *= ag8;
                        acc[j][n][3] *= ag8;
                    }
                }
#pragma unroll
                for (int kk = 0; kk < CHUNK; kk += 16) {
                    unsigned a[NTL][4];
#pragma unroll
                    for (int j = 0; j < NTL; ++j)
                        if (on[j])
                            ldsm_x4(a[j][0], a[j][1], a[j][2], a[j][3], &ps[(16 * j + (lane & 15)) * PL + kk + (lane >> 4) * 8]);
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        unsigned b0, b1;
                        ldsm_x2_t(b0, b1, &vs[kk + (lane & 15)][warp * (HD / 4) + n * 8]);
#pragma unroll
                        for (int j = 0; j < NTL; ++j)
                            if (on[j]) mma16816(acc[j][n], a[j][0], a[j][1], a[j][2], a[j][3], b0, b1);
                    }
                }
            }
        }
        __syncthreads();   // the shared tiles are free for the next chunk
    }
    if constexpr (NTL == 2) {
        const int j = warp >> 1, dh = warp & 1;
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int m = m0 + 16 * j + g + 8 * hr;
            if (m >= M) continue;
            float* out = part + (((int64_t) (m / G) * n_head + (int64_t) kvh * G + m % G) * gx + blockIdx.x) * (HD + 2);
            if (dh == 0 && c == 0) {
                out[0] = rmr[hr];
                out[1] = rlr[hr];
            }
#pragma unroll
            for (int n = 0; n < HD / 16; ++n) {
                const int d = dh * (HD / 2) + n * 8 + 2 * c;
                out[2 + d] = acc2[n][2 * hr];
                out[3 + d] = acc2[n][2 * hr + 1];
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < NTL; ++j)
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int i = 16 * j + g + 8 * hr, m = m0 + i;
                if (m >= M) continue;
                float* out = part + (((int64_t) (m / G) * n_head + (int64_t) kvh * G + m % G) * gx + blockIdx.x) * (HD + 2);
                if (warp == 0 && c == 0) {
                    out[0] = st_smem.rm[i];
                    out[1] = st_smem.rl[i];
                }
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int d = warp * (HD / 4) + n * 8 + 2 * c;
                    out[2 + d] = acc[j][n][2 * hr];
                    out[3 + d] = acc[j][n][2 * hr + 1];
                }
            }
    }
}

template <int HD, bool I8, bool F4, class SegView = DecSegs>
bool ensure_decode_dyn_smem(size_t smem) {
    if (smem == 0) return true;
    static std::atomic<int> state[64];   // 0 = unknown, 1 = ok, -1 = unsupported (per specialization and device)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    const int s = state[dev].load(std::memory_order_acquire);
    if (s != 0) return s > 0;
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if ((size_t) optin < smem) {
        state[dev].store(-1, std::memory_order_release);
        return false;
    }
    const cudaError_t err = cudaFuncSetAttribute(decode_mma_kernel<HD, I8, F4, 2, SegView>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    if (err == cudaSuccess) {
        state[dev].store(1, std::memory_order_release);
        return true;
    }
    (void) cudaGetLastError();
    if (err != cudaErrorStreamCaptureUnsupported && err != cudaErrorStreamCaptureInvalidated)
        state[dev].store(-1, std::memory_order_release);
    return false;
}

// segs.n and segs.row0 set: the blocks' tiles from the rows, then both kernels over every segment.  A block takes two
// tiles of a segment (K and V staged once for 32 rows) when its split holds at least 4 chunks: below that the second
// tile's latency costs more than the reads it saves.  At head width 256, NTL=2 uses XOR-swizzled dynamic shared memory
// so two blocks fit per SM and wider decode windows share one KV pass.
// `wide` (a drafter's call, whose rows need not match gqa_window_attn's bits): a split takes four chunks at least
// and a block both tiles of a segment's rows, reading their keys once; the splits follow n_chunks alone, so at a fixed
// n_chunks a segment's rows are the same in a launch of any segments.
template <int HD>
void launch_segs(const float* q, int n_head, int n_kv, DecSegs& segs, float* scratch, int n_chunks, float* out, cudaStream_t s,
                 const float* gate_q = nullptr, uint16_t* gated16 = nullptr, bool wide = false) {
    const float scale = 1.4426950408889634f / sqrtf((float) HD);
    const int gx = decode_splits(wide ? std::max(1, n_chunks / 4) : n_chunks);
    int tiles_max = 0;
    for (int k = 0; k < segs.n; ++k)
        tiles_max = std::max(tiles_max, ((segs.row0[k + 1] - segs.row0[k]) * (n_head / n_kv) + 15) / 16);
    const bool i8 = segs.q8[0].k != nullptr, f4 = i8 && segs.q8[0].fp4;
    const size_t smem2 = decode_mma_dyn_smem<HD, 2>();
    bool want_ntl2 = (HD == 128 || HD == 256) && tiles_max > 1 && (wide || n_chunks >= 4 * gx);
    if constexpr (HD == 256) {
        if (want_ntl2 && smem2 > 0) {
            if (f4) want_ntl2 = ensure_decode_dyn_smem<HD, true, true>(smem2);
            else if (i8) want_ntl2 = ensure_decode_dyn_smem<HD, true, false>(smem2);
            else want_ntl2 = ensure_decode_dyn_smem<HD, false, false>(smem2);
        }
    }
    const int ntl = want_ntl2 ? 2 : 1;
    for (int k = 0; k < segs.n; ++k) {
        const int tiles = ((segs.row0[k + 1] - segs.row0[k]) * (n_head / n_kv) + 15) / 16;
        segs.tile0[k + 1] = segs.tile0[k] + (tiles + ntl - 1) / ntl;
    }
    const dim3 grid((unsigned) gx, (unsigned) n_kv, (unsigned) segs.tile0[segs.n]);
    const size_t dyn_smem = ntl == 2 ? smem2 : 0;
    const auto run = [&](auto kernel) {
        launch_pdl(kernel, grid, dim3(128), dyn_smem, s, q, n_head, n_kv, segs, n_chunks, scale, scratch);
    };
    if constexpr (HD == 128 || HD == 256) {
        if (ntl == 2) {
            if (f4) run(decode_mma_kernel<HD, true, true, 2, DecSegs>);
            else if (i8) run(decode_mma_kernel<HD, true, false, 2, DecSegs>);
            else run(decode_mma_kernel<HD, false, false, 2, DecSegs>);
        }
    }
    if (ntl == 1) {
        if (f4) run(decode_mma_kernel<HD, true, true, 1, DecSegs>);
        else if (i8) run(decode_mma_kernel<HD, true, false, 1, DecSegs>);
        else run(decode_mma_kernel<HD, false, false, 1, DecSegs>);
    }
    check("gqa decode attention");
    launch_pdl(decode_merge_kernel<HD, DecSegs>, dim3((unsigned) n_head, (unsigned) segs.row0[segs.n]), dim3(HD), 0, s,
               (const float*) scratch, n_head, gx, out, gate_q, gated16, segs);
    check("gqa decode attention/merge");
}

template <int HD>
void launch_window(const float* q, const uint16_t* kc, const uint16_t* vc, int n_head, int n_kv, const Range& r, int T,
                   float* scratch, int n_chunks, float* out, cudaStream_t s, KvInt8 q8 = {}, const float* gate_q = nullptr,
                   uint16_t* gated16 = nullptr, KvFar far_kv = {}) {
    DecSegs segs;
    segs.row0[1] = T;
    segs.kc[0] = (const __half*) kc;
    segs.vc[0] = (const __half*) vc;
    segs.q8[0] = q8;
    segs.far_kv[0] = far_kv;
    segs.r[0] = r;
    launch_segs<HD>(q, n_head, n_kv, segs, scratch, n_chunks, out, s, gate_q, gated16);
}

}  // namespace
}  // namespace basalt::kernels
