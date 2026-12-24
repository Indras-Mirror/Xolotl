// src/models/qwen4exp/kernels/qsa_prompt_union_nvfp4.cuh - direct-decode split-D kernel for NVFP4 prompt attention.
#pragma once

#include "qsa_prompt_union_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace xolotl::kernels {
namespace {

struct SplitNv4Smem {
    static constexpr int N = 64;
    static constexpr int HSTRIDE = 80;   // 72B half-row (4 blocks x 18B) padded to 80B (20 words) -> 0 bank conflicts
    union {
        struct {
            alignas(16) uint8_t k_raw[8][16 * HSTRIDE];   // 10,240 B (private per warp)
            alignas(16) uint8_t v_raw[8][16 * HSTRIDE];   // 10,240 B (private per warp)
            alignas(16) float logits[2][4][2][128];       //  8,192 B (double-buffered by stage parity)
        } c;
        alignas(16) uint16_t queries[UHEADS * 256];       //  4,096 B
        struct {
            alignas(16) float out[4 * UHEADS * 256];      // 32,768 B
            float mxs[4 * UHEADS], sums[4 * UHEADS];      //    256 B
        } fin;
    };
};
static_assert(sizeof(SplitNv4Smem) + 64 <= 50176, "split-D NVFP4 smem past 2 CTAs/SM");

__device__ __forceinline__ unsigned hmul2_u32(uint32_t a, __half2 b) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), b);
    return *reinterpret_cast<const unsigned*>(&r);
}

template <bool GATE, bool BF>
__global__ void __launch_bounds__(256, 2)
    split_d_nvfp4_kernel(const void* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                         const int32_t* __restrict__ steps, int cap, int n_q, int n_kv_heads, int page_size,
                         float* __restrict__ attn, const void* __restrict__ qfull, uint16_t* __restrict__ o16,
                         RowQ rq) {
    using S = SplitNv4Smem;
    constexpr int N = S::N;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S& s = *reinterpret_cast<S*>(smem_raw);
    const int qi = blockIdx.x, head = blockIdx.z;
    if (qi >= n_q) return;
    const int end = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    if (end <= 0) return;
    const int32_t* my = ids + (size_t) qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int seq = warp >> 1, slice = warp & 1;
    const int n_head = n_kv_heads * UHEADS;

    // Q prologue: FWHT-256 + u_q_position permutation + ldsm_x2 into qf[8][2]
    {
        const int h = warp;
        const size_t at = ((size_t) qi * n_head + head * UHEADS + h) * 256;
        float reg[8];
        if constexpr (BF) {
            const uint16_t* qp = static_cast<const uint16_t*>(q) + at;
#pragma unroll
            for (int k = 0; k < 8; ++k) reg[k] = __uint_as_float((uint32_t) qp[32 * k + lane] << 16);
        } else {
            const float* qp = static_cast<const float*>(q) + at;
#pragma unroll
            for (int k = 0; k < 8; ++k) reg[k] = qp[32 * k + lane];
        }
        fwht256_regs(reg, lane, 1.0f / 16.0f);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int e = u_q_position(32 * k + lane);
            s.queries[h * 256 + swz(h, e)] = __half_as_ushort(__float2half_rn(reg[k]));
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

    const auto pair_sync = [&]() {
        switch (seq) {
            case 0: asm volatile("bar.sync 1, 64;\n" ::: "memory"); break;
            case 1: asm volatile("bar.sync 2, 64;\n" ::: "memory"); break;
            case 2: asm volatile("bar.sync 3, 64;\n" ::: "memory"); break;
            default: asm volatile("bar.sync 4, 64;\n" ::: "memory"); break;
        }
    };
    const int first_key = seq * 16;
    constexpr int kNoCell = -2147483647 - 1;
    const auto load_cell = [&](int start) {
        const int key = start + first_key + (lane & 15);
        return key < end ? __ldg(my + key) : kNoCell;
    };
    const auto load_page = [&](int cell) { return cell != kNoCell ? __ldg(p.page_table + cell / page_size) : 0; };
    const auto make_row = [&](int cell, int page) {
        return cell != kNoCell ? (page * n_kv_heads + head) * page_size + (cell % page_size) : -1;
    };
    auto stage_half = [&](bool key, int rows) {
        const uint8_t* src = (key ? p.k_q4 : p.v_q4) + slice * 72;
        uint8_t* dst_base = key ? s.c.k_raw[warp] : s.c.v_raw[warp];
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int idx = j * 32 + lane;
            const int k = (min(idx, 143) * 7282) >> 16;
            const int r = __shfl_sync(0xffffffffu, rows, k);
            if (idx < 144) {
                const int pc = idx - k * 9;
                const bool ok = r >= 0;
                cp8_zfill(dst_base + k * S::HSTRIDE + pc * 8,
                          src + (ok ? (size_t) r * UNV4_ROWB + pc * 8 : 0), ok);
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
    stage_half(true, rows);
    cp_commit();
    stage_half(false, rows);
    cp_commit();
    int a_cell = load_cell(N);
    int a_page = load_page(a_cell);
    int c2 = load_cell(2 * N);

    for (int start = 0, phase = 0; start < end; start += N, phase ^= 1) {
        cp_wait1();
        __syncwarp();
        float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float score_odd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint8_t* kbase = s.c.k_raw[warp];
        const int k_off = 2 + 4 * lid;
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint8_t* r0 = kbase + gid * S::HSTRIDE + 18 * bi;
            const uint8_t* r1 = kbase + (gid + 8) * S::HSTRIDE + 18 * bi;
            const __half2 sp0 = nv4_scale_pair(*reinterpret_cast<const uint16_t*>(r0));
            const __half2 sp1 = nv4_scale_pair(*reinterpret_cast<const uint16_t*>(r1));
            uint32_t w0, w1;
            if ((bi & 1) == 1) {
                w0 = *reinterpret_cast<const uint32_t*>(r0 + k_off);
                w1 = *reinterpret_cast<const uint32_t*>(r1 + k_off);
            } else {
                w0 = *reinterpret_cast<const uint16_t*>(r0 + k_off) |
                     ((uint32_t) *reinterpret_cast<const uint16_t*>(r0 + k_off + 2) << 16);
                w1 = *reinterpret_cast<const uint16_t*>(r1 + k_off) |
                     ((uint32_t) *reinterpret_cast<const uint16_t*>(r1 + k_off + 2) << 16);
            }
            uint32_t d0[4], d1[4];
            e2m1x8_f16x2(w0, d0);
            e2m1x8_f16x2(w1, d1);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t sel = h == 0 ? 0x5410u : 0x7632u;
                const __half2 sc0 = h == 0 ? __low2half2(sp0) : __high2half2(sp0);
                const __half2 sc1 = h == 0 ? __low2half2(sp1) : __high2half2(sp1);
                unsigned kf[4];
                kf[0] = hmul2_u32(__byte_perm(d0[0], d0[1], sel), sc0);
                kf[1] = hmul2_u32(__byte_perm(d1[0], d1[1], sel), sc1);
                kf[2] = hmul2_u32(__byte_perm(d0[2], d0[3], sel), sc0);
                kf[3] = hmul2_u32(__byte_perm(d1[2], d1[3], sel), sc1);
                mma(h == 0 ? score : score_odd, kf, qf[2 * bi + h][0], qf[2 * bi + h][1]);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) score[i] += score_odd[i];

        const bool has_next = start + N < end;
        const int next_rows = has_next ? make_row(a_cell, a_page) : -1;
        __syncwarp();
        if (has_next) stage_half(true, next_rows);
        cp_commit();

        *reinterpret_cast<float4*>(&s.c.logits[phase][seq][slice][lane * 4]) =
            make_float4(score[0], score[1], score[2], score[3]);
        pair_sync();
        {
            const float4 x = *reinterpret_cast<const float4*>(&s.c.logits[phase][seq][slice ^ 1][lane * 4]);
            score[0] += x.x; score[1] += x.y; score[2] += x.z; score[3] += x.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (start + first_key + gid + (j / 2) * 8 >= end) score[j] = -INFINITY;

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
        if (!__all_sync(0xffffffffu, alpha[0] == 1.0f && alpha[1] == 1.0f)) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[1];
                acc[n][2] *= alpha[0];
                acc[n][3] *= alpha[1];
            }
        }

        cp_wait1();
        __syncwarp();
        const uint8_t* vbase = s.c.v_raw[warp];
        const int key = 2 * lid, v_off = 2 + 2 * gid;
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint8_t* p0 = vbase + key * S::HSTRIDE + 18 * bi;
            const uint8_t* p1 = vbase + (key + 1) * S::HSTRIDE + 18 * bi;
            const uint8_t* p8 = vbase + (key + 8) * S::HSTRIDE + 18 * bi;
            const uint8_t* p9 = vbase + (key + 9) * S::HSTRIDE + 18 * bi;
            const __half2 hsp0 = nv4_scale_pair(*reinterpret_cast<const uint16_t*>(p0));
            const __half2 hsp1 = nv4_scale_pair(*reinterpret_cast<const uint16_t*>(p1));
            const __half2 hsp8 = nv4_scale_pair(*reinterpret_cast<const uint16_t*>(p8));
            const __half2 hsp9 = nv4_scale_pair(*reinterpret_cast<const uint16_t*>(p9));
            const uint32_t sp0 = *reinterpret_cast<const uint32_t*>(&hsp0);
            const uint32_t sp1 = *reinterpret_cast<const uint32_t*>(&hsp1);
            const uint32_t sp8 = *reinterpret_cast<const uint32_t*>(&hsp8);
            const uint32_t sp9 = *reinterpret_cast<const uint32_t*>(&hsp9);
            const uint32_t r0 = *reinterpret_cast<const uint16_t*>(p0 + v_off);
            const uint32_t r1 = *reinterpret_cast<const uint16_t*>(p1 + v_off);
            const uint32_t r2 = *reinterpret_cast<const uint16_t*>(p8 + v_off);
            const uint32_t r3 = *reinterpret_cast<const uint16_t*>(p9 + v_off);
            uint32_t d0[4], d1[4];
            e2m1x8_f16x2(r0 | (r1 << 16), d0);
            e2m1x8_f16x2(r2 | (r3 << 16), d1);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t sel = h == 0 ? 0x5410u : 0x7632u;
                const uint32_t s01_u = __byte_perm(sp0, sp1, sel), s89_u = __byte_perm(sp8, sp9, sel);
                const __half2 s01 = *reinterpret_cast<const __half2*>(&s01_u);
                const __half2 s89 = *reinterpret_cast<const __half2*>(&s89_u);
                unsigned vf[4];
                vf[0] = hmul2_u32(__byte_perm(d0[0], d0[2], sel), s01);
                vf[1] = hmul2_u32(__byte_perm(d0[1], d0[3], sel), s01);
                vf[2] = hmul2_u32(__byte_perm(d1[0], d1[2], sel), s89);
                vf[3] = hmul2_u32(__byte_perm(d1[1], d1[3], sel), s89);
                mma(acc[2 * bi + h], vf, pf[0], pf[1]);
            }
        }
        __syncwarp();
        if (has_next) {
            stage_half(false, next_rows);
            a_cell = c2;
            a_page = load_page(a_cell);
            c2 = load_cell(start + 3 * N);
        }
        cp_commit();
    }
    cp_wait0();
    __syncthreads();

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
            s.fin.out[(seq * UHEADS + lid * 2 + j % 2) * 256 + (slice * 8 + n) * 16 + 2 * gid + (j / 2)] = acc[n][j];
    __syncthreads();

    float pmax = 0.0f;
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
            for (int w = 0; w < 4; ++w) a = __fmaf_rn(wt[w], s.fin.out[(w * UHEADS + h) * 256 + i * 32 + lane], a);
            v[i] = a * inv;
        }
        fwht256_regs(v, lane, 1.0f / 16.0f);
        const int hh = head * UHEADS + h;
        const size_t at_base = ((size_t) qi * n_head + hh) * 256;
        if constexpr (GATE) {
            const size_t gat_base = ((size_t) qi * n_head + hh) * 512 + 256;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                float gg;
                if constexpr (BF) gg = __uint_as_float((uint32_t) static_cast<const uint16_t*>(qfull)[gat_base + d] << 16);
                else gg = static_cast<const float*>(qfull)[gat_base + d];
                const __half g = __float2half_rn(v[i] * (1.0f / (1.0f + expf(-gg))));
                pmax = fmaxf(pmax, fabsf(__half2float(g)));
                o16[at_base + d] = __half_as_ushort(g);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) attn[at_base + i * 32 + lane] = v[i];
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
