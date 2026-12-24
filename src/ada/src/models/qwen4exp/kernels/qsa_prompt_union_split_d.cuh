// src/models/qwen4exp/kernels/qsa_prompt_union_split_d.cuh - split-D: the kernel for a tile whose union passed
// the cap, one CTA per (query, KV head) over the query's own cells.
#pragma once

#include "qsa_prompt_union_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace xolotl::kernels {
namespace {

// ---- split-D: a tile whose union passed the cap, one CTA per (query, KV head) over the query's own cells ----
// Adapted from NInfer's sparse_gqa/rtx5090/split_d.cuh (sparse_gqa_split_d_kernel, the block union's fallback): eight
// warps as four sequence warps (16 keys of a 64-key stage each) times two D warps (a half of the head dimension each).
// The D warps of a sequence warp add their partial logits through shared memory, then each accumulates its half of the
// value rows; the four sequence states merge at the end. Every MMA column is a query head (QK = K Q^T, PV = V^T P).
template <bool Q8>
struct SplitSmem {
    static constexpr int N = 64;
    union {
        struct {
            alignas(16) uint16_t dec[Q8 ? N * 256 : 2 * N * 256];
            alignas(16) uint8_t codes[Q8 ? N * 256 : 16];
            alignas(16) uint16_t scales[Q8 ? N * 4 : 8];
        } c;
        alignas(16) uint16_t queries[UHEADS * 256];
        struct {
            alignas(16) float out[4 * UHEADS * 256];
            float mxs[4 * UHEADS], sums[4 * UHEADS];
        } fin;
    };
};
// INT8: two CTAs an SM (sm_120 has 100 KiB of shared memory an SM, 1 KiB of it reserved per CTA); the D warps' logits
// go through each warp's expired K slice (NInfer's ReuseKeyTile) to stay within it
static_assert(sizeof(SplitSmem<true>) + 64 <= 50176, "split-D INT8 shared memory past two CTAs an SM");

template <bool Q8, bool GATE, bool BF>
__global__ void __launch_bounds__(256, 2)
    split_d_kernel(const void* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                   const int32_t* __restrict__ steps, int cap, const UnionTile* __restrict__ tiles, int n_q,
                   int n_kv_heads, int page_size, float* __restrict__ attn, const void* __restrict__ qfull,
                   uint16_t* __restrict__ o16, RowQ rq) {
    using S = SplitSmem<Q8>;
    constexpr int N = S::N;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S& s = *reinterpret_cast<S*>(smem_raw);
    const int qi = blockIdx.x, head = blockIdx.z;
    if (tiles[qi / UQ].count != UFALLBACK) return;
    const int end = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    if (end <= 0) return;
    const int32_t* my = ids + (size_t) qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int seq = warp >> 1, slice = warp & 1;
    const int n_head = n_kv_heads * UHEADS;

    for (int i = t; i < UHEADS * 32; i += 256) {
        const int h = i / 32, d = (i % 32) * 8;
        const size_t at = ((size_t) qi * n_head + head * UHEADS + h) * 256 + d;
        if constexpr (BF) {
            const uint4 r = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(q) + at));
            *reinterpret_cast<uint4*>(s.queries + h * 256 + swz(h, d)) =
                make_uint4(pack_h2(bf_lo(r.x), bf_hi(r.x)), pack_h2(bf_lo(r.y), bf_hi(r.y)),
                           pack_h2(bf_lo(r.z), bf_hi(r.z)), pack_h2(bf_lo(r.w), bf_hi(r.w)));
        } else {
            const float4* src = reinterpret_cast<const float4*>(static_cast<const float*>(q) + at);
            const float4 x = __ldg(src), y = __ldg(src + 1);
            *reinterpret_cast<uint4*>(s.queries + h * 256 + swz(h, d)) =
                make_uint4(pack_h2(x.x, x.y), pack_h2(x.z, x.w), pack_h2(y.x, y.y), pack_h2(y.z, y.w));
        }
    }
    __syncthreads();
    unsigned qf[8][2];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = lane & 7, d = (slice * 8 + k) * 16 + ((lane >> 3) & 1) * 8;
        ldsm_x2(qf[k][0], qf[k][1], saddr(s.queries + r * 256 + swz(r, d)));
    }
    __syncthreads();

    // Each sequence-warp pair (warps 2·seq and 2·seq+1) owns its 16 keys end to end: it fetches their rows, stages and
    // decodes them, and runs QK and PV on them. The stage loop therefore syncs only the pair (a 64-thread named
    // barrier), never the CTA. Both warps hold the pair's rows (lane L: key L%16), so no rows go through shared memory.
    // immediate barrier ids: a register id makes the compiler reserve all sixteen, one CTA an SM
    const auto pair_sync = [&]() {
        switch (seq) {
            case 0: asm volatile("bar.sync 1, 64;\n" ::: "memory"); break;
            case 1: asm volatile("bar.sync 2, 64;\n" ::: "memory"); break;
            case 2: asm volatile("bar.sync 3, 64;\n" ::: "memory"); break;
            default: asm volatile("bar.sync 4, 64;\n" ::: "memory"); break;
        }
    };
    const int first_key = seq * 16;
    // the stage's rows: the cell, then the page table (dependent loads), then the row. Each step is issued a stage
    // before the next needs it, so no warp waits on a load it has just issued.
    constexpr int kNoCell = -2147483647 - 1;   // a key past the end (a stored cell is never this)
    const auto load_cell = [&](int start) {
        const int key = start + first_key + (lane & 15);
        return key < end ? __ldg(my + key) : kNoCell;
    };
    const auto load_page = [&](int cell) { return cell != kNoCell ? __ldg(p.page_table + cell / page_size) : 0; };
    const auto make_row = [&](int cell, int page) {
        return cell != kNoCell ? (page * n_kv_heads + head) * page_size + (cell % page_size) : -1;
    };
    auto stage = [&](bool key, int rows) {
        if constexpr (Q8) {
            const int8_t* codes = key ? p.k_q : p.v_q;
            const uint16_t* sc = key ? p.k_scale : p.v_scale;
            // each D warp stages its own half's codes and scales: the half it decodes for K
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = j * 4 + (lane >> 3), c = slice * 8 + (lane & 7);
                const int r = __shfl_sync(0xffffffffu, rows, k);
                uint8_t* dst = s.c.codes + (first_key + k) * 256 + c * 16;
                if (r >= 0) cp16(dst, codes + (size_t) r * 256 + c * 16);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
            if (lane < 16) {
                uint16_t* dst = s.c.scales + (first_key + lane) * 4 + slice * 2;
                if (rows >= 0) cp4(dst, sc + (size_t) rows * 4 + slice * 2);
                else *reinterpret_cast<unsigned*>(dst) = 0u;
            }
        } else {
            const uint16_t* pool = key ? p.k_pool : p.v_pool;
            uint16_t* base = s.c.dec + (key ? 0 : N * 256);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int k = slice * 8 + j, row = first_key + k, d = lane * 8;
                const int r = __shfl_sync(0xffffffffu, rows, k);
                uint16_t* dst = base + row * 256 + swz(row, d);
                if (r >= 0) cp16(dst, pool + (size_t) r * 256 + d);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
    };
    // decodes one D half of the pair's 16 rows (the swizzle stays inside the half)
    auto expand = [&](int half) {
        if constexpr (Q8) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row = first_key + j * 2 + (lane >> 4), d = half * 128 + (lane & 15) * 8;
                const uint2 packed = *reinterpret_cast<const uint2*>(s.c.codes + row * 256 + d);
                // a group saved before the write clamp holds inf: inf * 0 is a NaN, so the scale reads as 0
                const __half sc0 = __ushort_as_half(s.c.scales[row * 4 + d / 64]);
                const __half sc = (__hisinf(sc0) || __hisnan(sc0)) ? __ushort_as_half(0) : sc0;
                const __half2 sc2 = __halves2half2(sc, sc);
                unsigned out[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned word = (i < 2 ? packed.x : packed.y) ^ 0x80808080u;
                    const unsigned b = __byte_perm(word, 0x64646464u, (i & 1) ? 0x4342 : 0x4140);
                    const unsigned bias = 0x64806480u;
                    const __half2 codes = __hsub2(*reinterpret_cast<const __half2*>(&b),
                                                  *reinterpret_cast<const __half2*>(&bias));
                    const __half2 v = __hmul2(codes, sc2);
                    out[i] = *reinterpret_cast<const unsigned*>(&v);
                }
                *reinterpret_cast<uint4*>(s.c.dec + row * 256 + swz(row, d)) = make_uint4(out[0], out[1], out[2], out[3]);
            }
        }
    };

    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float mx[2] = {-INFINITY, -INFINITY}, smx[2] = {0.0f, 0.0f}, sum[2] = {0.0f, 0.0f};
    constexpr float scale = 1.4426950408889634f / 16.0f;

    int cell0 = load_cell(0);
    int rows = make_row(cell0, load_page(cell0));
    stage(true, rows);
    cp_commit();
    int a_cell = load_cell(N);
    int a_page = load_page(a_cell);
    int c2 = load_cell(2 * N);
    for (int start = 0; start < end; start += N) {
        cp_wait0();
        pair_sync();   // K arrived (and the previous stage's PV is done with the decoded tile)
        expand(slice);   // each D warp decodes the K half it staged and reads
        __syncwarp();   // ... and only then stages V's codes over that half
        stage(false, rows);
        cp_commit();
        float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned kf[4];
            const int r = first_key + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int d = (slice * 8 + k) * 16 + (lane >> 4) * 8;
            ldsm_x4(kf, saddr(s.c.dec + r * 256 + swz(r, d)));
            mma(score, kf, qf[k][0], qf[k][1]);
        }
        // the partial logits into this warp's expired K slice (its 16 keys' rows, its half of the dimensions: no other
        // warp reads it, and the swizzle stays inside the half)
        __syncwarp();
        *reinterpret_cast<float4*>(s.c.dec + (first_key + (lane >> 3)) * 256 + slice * 128 + (lane & 7) * 8) =
            make_float4(score[0], score[1], score[2], score[3]);
        cp_wait0();
        pair_sync();   // QK done with K in both warps, the partner's logits published, V arrived
        {
            const float4 x = *reinterpret_cast<const float4*>(s.c.dec + (first_key + (lane >> 3)) * 256 +
                                                              (slice ^ 1) * 128 + (lane & 7) * 8);
            // addition is commutative: both D warps hold the same logits
            score[0] += x.x; score[1] += x.y; score[2] += x.z; score[3] += x.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (start + first_key + gid + (j / 2) * 8 >= end) score[j] = -INFINITY;
        // each D warp decodes V into the partner's half: the only bytes of it still read are the partner's logits,
        // which this warp has just read
        __syncwarp();
        expand(slice ^ 1);
        pair_sync();   // V decoded (and the K area's logits read before the next K lands)
        const uint16_t* vs = s.c.dec + (Q8 ? 0 : N * 256);
        if (start + N < end) {
            rows = make_row(a_cell, a_page);
            stage(true, rows);
            cp_commit();
            a_cell = c2;
            a_page = load_page(a_cell);
            c2 = load_cell(start + 3 * N);
        }
        float m[2] = {fmaxf(score[0], score[2]), fmaxf(score[1], score[3])};
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            const float prev = mx[h];
            mx[h] = fmaxf(mx[h], m[h]);
            smx[h] = mx[h] == -INFINITY ? 0.0f : mx[h] * scale;
            alpha[h] = ex2(__fmaf_rn(prev, scale, -smx[h]));
        }
        unsigned pf[2];
        float ts[2] = {0.0f, 0.0f};
        {
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = ex2(__fmaf_rn(score[j], scale, -smx[j % 2]));
                ts[j % 2] += pr[j];
            }
            const unsigned packed[2] = {pack_h2(pr[0], pr[1]), pack_h2(pr[2], pr[3])};
            const int src = lid * 8 + gid / 2;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned lo = __shfl_sync(0xffffffffu, packed[j], src);
                const unsigned hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                pf[j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j % 2];
            unsigned vf[4];
            const int r = first_key + (lane & 7) + (lane >> 4) * 8;
            const int d = (slice * 8 + n) * 16 + ((lane >> 3) & 1) * 8;
            ldsm_x4_t(vf, saddr(vs + r * 256 + swz(r, d)));
            mma(acc[n], vf, pf[0], pf[1]);
        }
    }
    cp_wait0();
    __syncthreads();
    // the sequence warps' states: unnormalized rows [seq][head][256], the log2 maximum and the sum per head
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float l = sum[h];
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (gid == 0 && slice == 0) {
            s.fin.mxs[seq * UHEADS + lid * 2 + h] = l > 0.0f ? smx[h] : -INFINITY;
            s.fin.sums[seq * UHEADS + lid * 2 + h] = l;
        }
    }
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            s.fin.out[(seq * UHEADS + lid * 2 + j % 2) * 256 + (slice * 8 + n) * 16 + gid + (j / 2) * 8] = acc[n][j];
    __syncthreads();
    float pmax = 0.0f;   // this thread's largest |stored value| (as FP16)
    {
        const int h = warp;
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) M = fmaxf(M, s.fin.mxs[w * UHEADS + h]);
        float wt[4], denom = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float mw = s.fin.mxs[w * UHEADS + h];
            wt[w] = mw == -INFINITY ? 0.0f : ex2(mw - M);
            denom = __fmaf_rn(wt[w], s.fin.sums[w * UHEADS + h], denom);
        }
        const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) a = __fmaf_rn(wt[w], s.fin.out[(w * UHEADS + h) * 256 + lane * 8 + i], a);
            v[i] = a * inv;
        }
        const int hh = head * UHEADS + h;
        const size_t at = ((size_t) qi * n_head + hh) * 256 + lane * 8;
        if constexpr (GATE) {
            const size_t gat = ((size_t) qi * n_head + hh) * 512 + 256 + lane * 8;
            float gg[8];
            if constexpr (BF) {
                const uint4 r = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(qfull) + gat);
                const unsigned w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) { gg[2 * i] = bf_lo(w[i]); gg[2 * i + 1] = bf_hi(w[i]); }
            } else {
                const float4* g = reinterpret_cast<const float4*>(static_cast<const float*>(qfull) + gat);
                const float4 g0 = g[0], g1 = g[1];
                const float t8[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) gg[i] = t8[i];
            }
            unsigned short r16[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __half g = __float2half_rn(v[i] * (1.0f / (1.0f + expf(-gg[i]))));
                pmax = fmaxf(pmax, fabsf(__half2float(g)));
                r16[i] = __half_as_ushort(g);
            }
            *reinterpret_cast<uint4*>(o16 + at) = *reinterpret_cast<const uint4*>(r16);
        } else {
            float4* dst = reinterpret_cast<float4*>(attn + at);
            dst[0] = make_float4(v[0], v[1], v[2], v[3]);
            dst[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
    }
    if constexpr (GATE) {
        if (rq.codes == nullptr) return;
        __shared__ float red[8];
        pmax = xolotl::prefill::i8::block_amax<256>(pmax, red);
        if (t == 0) rq.pamax[(size_t) qi * n_kv_heads + head] = pmax;
        if (!rowq_last(rq, qi, n_kv_heads)) return;
        rowq_emit(rq, o16, qi, n_kv_heads, t, 256);
    }
}

}  // namespace
}  // namespace xolotl::kernels
