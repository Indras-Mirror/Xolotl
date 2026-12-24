// src/models/qwen4exp/kernels/hc_fused_i8.cuh - the int8-row form of hc_fused.cu (HcFusedArgs::i8_down / i8_up): the
// down dots, the up and mix stages, the router rows and the top-10 on int8 rows.
#pragma once

#include "hc_fused_common.cuh"
#include "hc_fused_prims.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace xolotl::kernels {
namespace {
// ---- the int8-row form (HcFusedArgs::i8_down / i8_up)
// cn_dot in the int8-row form: warp w's rows 4 w .. 4 w + 3 (codes in shared memory, row scales from global memory)
// against every token's q8_1 x. Lane (h, r, c) = (lane / 16, lane / 4 % 4, lane % 4) runs chain c (blocks c, c + 4, ..)
// of row 4 w + r for tokens h, h + 2, ..: each block's exact integer dot, then acc = fmaf(d_x, dot, acc); the
// chains end as ((c0 + c1) + (c2 + c3)) times the row's scale (native_mmvq's int8-row chain).
template <int T>
__device__ void cn_dot_i8(const HcFusedArgs& a, const CnRows& w, int tid, const char* smem, uint64_t* bars, unsigned ph,
                          float* cnp, const float* s_dw) {
    constexpr int TH = (T + 1) / 2;
    const int warp = tid >> 5, lane = tid & 31, c = lane & 3, r = (lane >> 2) & 3, h = lane >> 4;
    if (4 * warp >= w.nrows) return;
    const int row = w.row0 + 4 * warp + r;
    const float dw = s_dw != nullptr ? s_dw[row - w.row0] : __ldg(reinterpret_cast<const float*>(a.i8_down + (size_t) LR * D) + row);
    mbar_wait(&bars[warp], ph);
    const int8_t* qs = reinterpret_cast<const int8_t*>(smem + CN_XQOFF);
    const float* xd = reinterpret_cast<const float*>(smem + CN_XDOFF);
    const char* wr = smem + (4 * warp + r) * CN_W;
    float acc[TH];
#pragma unroll
    for (int i = 0; i < TH; ++i) acc[i] = 0.0f;
#pragma unroll 2
    for (int b = 0; b < CN_XB / 4; ++b) {
        const int kb = 4 * b + c;
        const int4 w0 = *reinterpret_cast<const int4*>(wr + 32 * kb), w1 = *reinterpret_cast<const int4*>(wr + 32 * kb + 16);
#pragma unroll
        for (int i = 0; i < TH; ++i) {
            const int k = 2 * i + h;
            if (k >= T) continue;
            const int4 x0 = *reinterpret_cast<const int4*>(qs + k * CN_W + 32 * kb);
            const int4 x1 = *reinterpret_cast<const int4*>(qs + k * CN_W + 32 * kb + 16);
            int v = __dp4a(w0.x, x0.x, 0);
            v = __dp4a(w0.y, x0.y, v); v = __dp4a(w0.z, x0.z, v); v = __dp4a(w0.w, x0.w, v);
            v = __dp4a(w1.x, x1.x, v); v = __dp4a(w1.y, x1.y, v); v = __dp4a(w1.z, x1.z, v); v = __dp4a(w1.w, x1.w, v);
            acc[i] = fmaf(xd[k * CN_XB + kb], float(v), acc[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < TH; ++i) {
        const float s01 = __fadd_rn(acc[i], __shfl_xor_sync(0xffffffffu, acc[i], 1));   // c0 + c1 at c = 0, c2 + c3 at c = 2
        const float tot = __fadd_rn(s01, __shfl_xor_sync(0xffffffffu, s01, 2));
        const int k = 2 * i + h;
        if (c == 0 && k < T) cnp[((size_t) k * CN_HS + w.hs) * CN_ROWS + row] = __fmul_rn(tot, dw);
    }
}
// An up item's lo (into lo_s, row stride ls) and rs (into rs_s) from the down items' sums, read once every down item
// has stored them (the read's down count); `out`: also the read's lo, rs and inject outputs.  lbar non-null: cnp and
// cns are a copy in shared memory that completes on lbar (phase lph).
template <int T, bool DBG>
__device__ void cn_lo(const HcFusedArgs& a, const float* cnp, const float* cns, int tid, float* lo_s, int ls,
                      float* rs_s, bool out, unsigned long long* dbg, int b, uint64_t* lbar, unsigned lph) {
    constexpr int NI = (T * LR + THREADS - 1) / THREADS;
    const bool sm = lbar != nullptr;
    const auto ld = [sm](const float* q) { return sm ? *q : __ldcg(q); };
    if (sm) mbar_wait(lbar, lph);
    float p[NI][CN_HS];
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const int idx = tid + THREADS * i, k = idx / LR, row = idx - k * LR;
#pragma unroll
        for (int h = 0; h < CN_HS; ++h)
            p[i][h] = idx < T * LR ? ld(cnp + ((size_t) k * CN_HS + h) * CN_ROWS + row) : 0.0f;
    }
    if (tid < T * HC) {
        const int k = tid / HC, c = tid - k * HC;
        const float s = ld(cns + k * CN_HS + 2 * c) + ld(cns + k * CN_HS + 2 * c + 1);
        rs_s[tid] = rsqrtf(s / (float) N + a.eps);
    }
    stamp<DBG>(dbg, b, 11, tid);
    __syncthreads();
    stamp<DBG>(dbg, b, 12, tid);
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const int idx = tid + THREADS * i, k = idx / LR, row = idx - k * LR;
        if (idx >= T * LR) continue;
        float v = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c)
            v = fmaf(rs_s[k * HC + c], p[i][2 * c] + p[i][2 * c + 1], v);
        const float x = v / (float) HC;
        const float l = x / (1.0f + __expf(-x));
        lo_s[k * ls + row] = l;
        if (out) a.lo[idx] = l;
    }
    stamp<DBG>(dbg, b, 14, tid);
    if (out && tid < T * HC) {
        a.rs[tid] = rs_s[tid];
        if (a.inject_out != nullptr && a.q_inject != nullptr) {
            const int k = tid / HC, r = tid - k * HC;
            float v = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c)
                v = fmaf(rs_s[k * HC + c], ld(cnp + ((size_t) k * CN_HS + 2 * c) * CN_ROWS + LR + r) +
                                               ld(cnp + ((size_t) k * CN_HS + 2 * c + 1) * CN_ROWS + LR + r), v);
            a.inject_out[tid] = v;
        }
    }
}


// The up CTA u of nu: columns [c0, c0 + nc) of every stream (nc <= UPCM_SL); its slice of w_up as 8-bit rows in
// shared memory.
struct UpSlice {
    int c0, nc;
};
__device__ __forceinline__ UpSlice up_slice(int u, int nu) {
    const int c0 = u * N / nu, c1 = (u + 1) * N / nu;
    return {c0, c1 - c0};
}
constexpr int SU8 = (LR / G8 + 7) & ~7;   // f16 per up row's scales (LR / G8 padded, as hc8_make pads: a 16-byte aligned run)
constexpr int UPG = 4;
constexpr int UPGB8 = UPG * LR + 16;   // 8-bit rows in groups of UPG, 16 bytes after each group
constexpr int LOS = LR + 8;   // the eight tokens' rows of one k-step on distinct banks per half-warp
constexpr int NG8 = LR / G8;  // scale groups per up row
// Shared memory of an up CTA: [the slice (UPCM bytes, or the grouped rows when larger)][lo T x LOS][rp T x 4 x nc: R']
// [px T x 4 x nc: R' * w_norm][g T x 4 x nc][the rows' scales 4 UPCM_SL x SU8 f16, 128-byte aligned]
struct UpSmem {
    float *lo, *rp, *px, *g;
    uint16_t* sc;
};
// The slice as one tensor copy (hc_up_tma): 16-byte k-chunk c of row slot r = 32 stream + col at c * UPCM_CH + 16 r
// (eight consecutive slots are one conflict-free ldmatrix matrix); scales at slot * SU8.
constexpr int UPCM_SL = 32;                    // row slots per stream
constexpr int UPCM_CH = HC * UPCM_SL * 16;     // bytes per k-chunk
constexpr int UPCM = LR / 16 * UPCM_CH;        // the slice's bytes
__device__ __forceinline__ int up_w8_bytes(int nc) { return nc * UPGB8 > UPCM ? nc * UPGB8 : UPCM; }
__device__ __forceinline__ UpSmem up_smem(char* smem, int nc, int T) {
    UpSmem u;
    u.lo = reinterpret_cast<float*>(smem + (size_t) up_w8_bytes(nc));
    u.rp = u.lo + T * LOS;
    u.px = u.rp + T * HC * nc;
    u.g = u.px + T * HC * nc;
    u.sc = reinterpret_cast<uint16_t*>((reinterpret_cast<uintptr_t>(u.g + T * HC * nc) + 127) & ~(uintptr_t) 127);
    return u;
}
// An up item's shared memory at the widest slice and tile: the slice's area, UpSmem, then the scales' area (the 8-bit
// rows' f16 scales, or in the int8-row form lo's q8_1 blocks) after its 128-byte alignment
constexpr int UPSC_B = 4 * UPCM_SL * SU8 * 2 > MAXT * (LR / 32) * 36 ? 4 * UPCM_SL * SU8 * 2 : MAXT * (LR / 32) * 36;
static_assert(128 + UPSC_B + HC * UPCM_SL * 4 + (UPCM_SL * UPGB8 > UPCM ? UPCM_SL * UPGB8 : UPCM) +
                  (MAXT * LOS + 3 * MAXT * HC * UPCM_SL) * 4 <= SMEM,
              "an up item fits, with its row slots' int8-row scales after the scales' area");

// Thread 0: the slice's 8-bit rows (32 slots per stream from column c0; slots past the slice hold other columns or
// zeros) and their scales in up_smem's chunk layout, completing on bar.
__device__ void hc_up_tma(UpSlice sl, char* smem, uint16_t* sc, const CUtensorMap* tm, uint64_t* bar, bool i8) {
    mbar_expect_tx(bar, UPCM + (i8 ? 0 : HC * UPCM_SL * SU8 * 2));
    tma_4d(smem, &tm[0], 0, sl.c0, 0, 0, bar);
    if (!i8) tma_3d(sc, &tm[1], 0, sl.c0, 0, bar);
}

// Cooperative cp.async.cg equivalent of hc_up_tma for sm_80/sm_89 (all THREADS participate).
__device__ void hc_up_cp(const HcFusedArgs& a, UpSlice sl, int tid, char* smem, uint16_t* sc) {
    constexpr int NK = LR / 16;   // 16-byte k-chunks (20 for LR=320, 16 for LR=256)
    for (int idx = tid; idx < NK * HC * UPCM_SL; idx += THREADS) {
        const int k = idx / (HC * UPCM_SL);
        const int slot = idx - k * (HC * UPCM_SL);
        const int c = slot / UPCM_SL;
        const int dd = slot - c * UPCM_SL;
        char* dst = smem + k * UPCM_CH + slot * 16;
        if (dd < sl.nc) {
            const char* src = reinterpret_cast<const char*>(a.q_up + ((size_t) c * N + (sl.c0 + dd)) * LR + k * 16);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                         ::"r"(smem_u32(dst)), "l"(src) : "memory");
        } else {
            *reinterpret_cast<int4*>(dst) = make_int4(0, 0, 0, 0);
        }
    }
    constexpr int S16 = SU8 * 2 / 16;   // 16-byte chunks per up row's scales (2 for LR=320, 1 for LR=256)
    static_assert(SU8 * 2 % 16 == 0, "SU8 scale row must be 16-byte aligned");
    for (int idx = tid; idx < HC * UPCM_SL * S16; idx += THREADS) {
        const int slot = idx / S16;
        const int chunk16 = idx - slot * S16;
        const int c = slot / UPCM_SL;
        const int dd = slot - c * UPCM_SL;
        char* dst = reinterpret_cast<char*>(sc + slot * SU8) + chunk16 * 16;
        if (dd < sl.nc) {
            const char* src = reinterpret_cast<const char*>(a.s_up + ((size_t) c * N + (sl.c0 + dd)) * SU8) + chunk16 * 16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                         ::"r"(smem_u32(dst)), "l"(src) : "memory");
        } else {
            *reinterpret_cast<int4*>(dst) = make_int4(0, 0, 0, 0);
        }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

// Before the down items are done: R' for the slice and R' * w_norm.
template <int T>
__device__ void hc_up_pre(const HcFusedArgs& a, UpSlice sl, int tid, char* smem) {
    const int nc = sl.nc;
    const UpSmem u = up_smem(smem, nc, T);
    for (int idx = tid; idx < T * HC * nc; idx += THREADS) {
        const int k = idx / (HC * nc), rem = idx - k * HC * nc, c = rem / nc, dd = rem - c * nc;
        const int i = c * N + sl.c0 + dd;
        float rv = a.R[(size_t) k * D + i];
        if (a.apply) rv = fmaf(bo_at<T == 1>(a, k, sl.c0 + dd), 2.0f * sigmoidf_(a.inj_prev[k * HC + c] / (float) HC), rv);
        u.rp[idx] = rv;
        u.px[idx] = rv * a.w_norm[i];
    }
}

// R' of the slice to the read's R.
template <int T>
__device__ void hc_up_rout(const HcFusedArgs& a, UpSlice sl, int tid, char* smem) {
    const int nc = sl.nc, c0 = sl.c0;
    const UpSmem u = up_smem(smem, nc, T);
    for (int idx = tid; idx < T * HC * nc; idx += THREADS) {
        const int k = idx / (HC * nc), rem = idx - k * HC * nc, c = rem / nc, dd = rem - c * nc;
        a.R_out[(size_t) k * D + c * N + c0 + dd] = u.rp[idx];
    }
}
// The 8-bit up rows on tensor cores: one ldmatrix.x4 of int8 rows covers a whole scale group (32 values) of the tile's
// 16 rows, thread (g, t4) holding bytes 4 t4..4 t4 + 3 of each 16-value half.  Those become f16 pairs (exact), the
// mma's k order permuted alike in A and B: the pair (4 t4, 4 t4 + 1) as k (2 t4, 2 t4 + 1), (4 t4 + 2, 4 t4 + 3) as
// (2 t4 + 8, 2 t4 + 9), so a token's lo loads as one float4 per half.  lo is split into f16 hi + lo parts; each
// group's sums are scaled by their row's scale into the fp32 total.
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void split_f16(float a, float b, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(a, b);
    const float2 hf = __half22float2(h);
    const __half2 l = __floats2half2_rn(a - hf.x, b - hf.y);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}
// The up rows on tensor cores: lo and rs come from the down items' sums (cn_lo; `out`: this item writes the read's lo,
// rs and inject), the slice from up_smem's chunk layout with warp w on slots 16 w .. 16 w + 15.  I8: the int8-row form.
template <int T, bool DBG, bool I8>
__device__ void hc_up_main_mma8(const HcFusedArgs& a, UpSlice sl, int tid, char* smem, unsigned long long* dbg, int b,
                                const float* cnp, const float* cns, bool out, uint64_t* lbar, unsigned lph,
                                uint64_t* wbar, unsigned wph, const float* s_udw) {
    static_assert(T <= 8, "one mma column per token");
    const int lane = tid & 31, warp = tid >> 5, nc = sl.nc, c0 = sl.c0, g = lane >> 2, t4 = lane & 3;
    const UpSmem u = up_smem(smem, nc, T);
    __shared__ float s_rsv8[MAXT * HC];
    cn_lo<T, DBG>(a, cnp, cns, tid, u.lo, LOS, s_rsv8, out, dbg, b, lbar, lph);
    if (a.apply) hc_up_rout<T>(a, sl, tid, smem);   // every down item has read R (the down count is complete)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    mbar_wait(wbar, wph);   // the slice's 8-bit rows
#else
    (void) wbar; (void) wph;
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
    __syncthreads();
    float rsr[2][HC];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int c = 0; c < HC; ++c) rsr[j][c] = 2 * t4 + j < T ? s_rsv8[(2 * t4 + j) * HC + c] : 0.0f;
    stamp<DBG>(dbg, b, 9, tid);
    constexpr int ks = 2 * UPCM_CH;   // bytes per k-step
    const unsigned addr = smem_u32(smem + (lane >> 4) * UPCM_CH + (16 * warp + (lane & 15)) * 16);
    const float* lb = u.lo + (g < T ? g : 0) * LOS + 4 * t4;
    const uint16_t* sc0 = u.sc + (16 * warp + g) * SU8;
    const uint16_t* sc1 = u.sc + (16 * warp + g + 8) * SU8;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (I8) {
        // lo as q8_1 blocks (cn_lo wrote it), then the int8-row chain on int8 tensor cores: block s's exact integer
        // dots of the tile's 16 rows x 8 tokens, chain s % 4 adding d_x times each in order, the sum
        // times the row's scale
        HcQ81* loq = reinterpret_cast<HcQ81*>(u.sc);
        for (int w = warp; w < T * (LR / 32); w += WARPS) {
            const int k = w / (LR / 32), j = w - k * (LR / 32);
            hc_q8_1_store_i8(u.lo[k * LOS + 32 * j + lane], loq, w, lane);
        }
        __syncthreads();
        const float* srow = reinterpret_cast<const float*>(a.i8_up + (size_t) D * LR);
        float dw[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int slot = 16 * warp + g + 8 * h, c = slot / UPCM_SL, dd = slot - c * UPCM_SL;
            dw[h] = s_udw != nullptr ? s_udw[slot] : dd < nc ? __ldg(srow + c * N + c0 + dd) : 0.0f;
        }
        float ch[4][4] = {};
#pragma unroll
        for (int s = 0; s < LR / 32; ++s) {
            uint32_t q[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(addr + s * ks) : "memory");
            const HcQ81& xb = loq[(g < T ? g : 0) * (LR / 32) + s];
            const uint32_t b0 = g < T ? *reinterpret_cast<const uint32_t*>(xb.qs + 4 * t4) : 0u;
            const uint32_t b1 = g < T ? *reinterpret_cast<const uint32_t*>(xb.qs + 16 + 4 * t4) : 0u;
            int d[4];
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(b0), "r"(b1), "r"(0));
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const int k = 2 * t4 + (jj & 1);
                const float dx = k < T ? __low2float(loq[k * (LR / 32) + s].ds) : 0.0f;
                ch[s & 3][jj] = fmaf(dx, float(d[jj]), ch[s & 3][jj]);
            }
        }
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) acc[jj] = __fmul_rn(__fadd_rn(__fadd_rn(ch[0][jj], ch[1][jj]), __fadd_rn(ch[2][jj], ch[3][jj])), dw[jj >> 1]);
    } else {
#pragma unroll
    for (int s = 0; s < NG8; ++s) {
        uint32_t q[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(addr + s * ks) : "memory");
        float gh[4] = {0.f, 0.f, 0.f, 0.f}, gl[4] = {0.f, 0.f, 0.f, 0.f};   // the group's hi and lo chains
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t af[4] = {i8x2_h2<false>(q[2 * h]), i8x2_h2<false>(q[2 * h + 1]), i8x2_h2<true>(q[2 * h]),
                                    i8x2_h2<true>(q[2 * h + 1])};
            float4 x = *reinterpret_cast<const float4*>(lb + 32 * s + 16 * h);
            if (g >= T) x = make_float4(0.f, 0.f, 0.f, 0.f);
            uint32_t h0, l0, h1, l1;
            split_f16(x.x, x.y, h0, l0);
            split_f16(x.z, x.w, h1, l1);
            mma_f16(gh, af, h0, h1);
            mma_f16(gl, af, l0, l1);
        }
        const float s0 = h2f(sc0[s]), s1 = h2f(sc1[s]);
        acc[0] = fmaf(s0, gh[0] + gl[0], acc[0]);
        acc[1] = fmaf(s0, gh[1] + gl[1], acc[1]);
        acc[2] = fmaf(s1, gh[2] + gl[2], acc[2]);
        acc[3] = fmaf(s1, gh[3] + gl[3], acc[3]);
    }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int k = 2 * t4 + (j & 1);
        const int slot = 16 * warp + g + 8 * (j >> 1), c = slot / UPCM_SL, dd = slot - c * UPCM_SL;
        if (dd >= nc || k >= T) continue;
        const int idx = (k * HC + c) * nc + dd;
        float rsc = rsr[j & 1][0];
#pragma unroll
        for (int cc = 1; cc < HC; ++cc) rsc = c == cc ? rsr[j & 1][cc] : rsc;
        const float x = u.px[idx] * rsc;
        u.g[idx] = x * sigmoidf_(acc[j]);
    }
    __syncthreads();
    stamp<DBG>(dbg, b, 4, tid);
    const bool q8i = up_q8_inline(a, c0, nc);   // a warp's 32 values are one q8_1 block of one token
    for (int i = tid; i < T * nc; i += THREADS) {
        const int k = i / nc, col = i - k * nc;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += u.g[(k * HC + c) * nc + col];
        a.mixed[(size_t) k * N + c0 + col] = s / (float) HC;
        if (q8i) hc_q8_1_store_native(s / (float) HC, static_cast<HcQ81*>(a.xq), k * (N / 32) + c0 / 32, tid & 31);
    }
    stamp<DBG>(dbg, b, 5, tid);
}

// warp_sum16 with the flush-to-zero adds of a fast-math build (mmvf_warp_sum)
__device__ __forceinline__ float warp_sum16_ftz(float (&v)[16], int lane) {
#pragma unroll
    for (int o = 16, n = 8; o >= 2; o >>= 1, n >>= 1) {
        const bool h = (lane & o) != 0;
#pragma unroll
        for (int j = 0; j < n; ++j) {
            const float keep = h ? v[j + n] : v[j], send = h ? v[j] : v[j + n];
            v[j] = add_ftz(keep, __shfl_xor_sync(0xffffffffu, send, o));
        }
    }
    return add_ftz(v[0], __shfl_xor_sync(0xffffffffu, v[0], 1));
}

// Router rows [e0, e1) (at most RT_MAX_ROWS, their weights at wsm): bf16_f32_mmvf_multi_kernel<256, *>'s per-row
// order - thread t's pairs t + 256 j, two ordered FMAs each, the warp's xor tree, then the tree over the 8 warp sums
// and 24 zeros - for every row and token at once; the xor trees run 16 values at a time (warp_sum16_ftz).
// `sh`: one row more at wsm, the shared expert's gate input, whose dot gives gate_sh (shared_expert_multi's sigmoid).
template <int T, int RMAX = RT_MAX_ROWS>
__device__ void hc_router_rows(const HcFusedArgs& a, const uint16_t* wsm, int e0, int e1, int tid,
                               float* partials /* [RMAX * T][WARPS] */, unsigned long long* lg64, unsigned tag,
                               bool sh) {
    const int lane = tid & 31, warp = tid >> 5, ne = e1 - e0, nr = ne + (sh ? 1 : 0);
    constexpr int PAIRS = N / 2 / THREADS;   // 5
    constexpr int TG = T < 4 ? T : 4;        // tokens per pass
    constexpr int NV = RMAX * TG;            // values per lane per pass (28 at most: two rounds of 16)
    constexpr int ROUNDS = (NV + 15) / 16;
    static_assert(NV <= 32, "two rounds at most");
    constexpr int TP = (T + TG - 1) / TG * TG;   // the passes' tokens, padded
    float2 xa[TP][PAIRS];   // every pass's mixed loaded up front: later passes do not wait on loads
#pragma unroll
    for (int q = 0; q < TP; ++q)
#pragma unroll
        for (int j = 0; j < PAIRS; ++j)
            xa[q][j] = q < T ? __ldcg(reinterpret_cast<const float2*>(a.mixed + (size_t) q * N) + tid + THREADS * j)
                             : make_float2(0.f, 0.f);
#pragma unroll
    for (int k0 = 0; k0 < T; k0 += TG) {
        float acc[32];
#pragma unroll
        for (int e = 0; e < RMAX; ++e) {
            uint32_t wr[PAIRS];
#pragma unroll
            for (int j = 0; j < PAIRS; ++j)
                wr[j] = e < nr ? reinterpret_cast<const uint32_t*>(wsm + (size_t) e * N)[tid + THREADS * j] : 0u;
#pragma unroll
            for (int q = 0; q < TG; ++q) {
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < PAIRS; ++j) {
                    const float w0 = __uint_as_float(wr[j] << 16), w1 = __uint_as_float(wr[j] & 0xffff0000u);
                    s = fma_ftz(w0, xa[k0 + q][j].x, s);
                    s = fma_ftz(w1, xa[k0 + q][j].y, s);
                }
                acc[e * TG + q] = s;
            }
        }
#pragma unroll
        for (int i = NV; i < 32; ++i) acc[i] = 0.0f;
        // the warp trees: value m of round r lands on lanes 2m, 2m + 1
#pragma unroll
        for (int r = 0; r < ROUNDS; ++r) {
            float v[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = acc[r * 16 + i];
            const float sum = warp_sum16_ftz(v, lane);
            const int m = r * 16 + (lane >> 1);
            if ((lane & 1) == 0 && m < NV) partials[m * WARPS + warp] = sum;
        }
        __syncthreads();
        // the tree over the warps: warp 0, lane l < 8 holds warp l's sum, the rest zeros
        if (warp == 0) {
#pragma unroll
            for (int r = 0; r < ROUNDS; ++r) {
                float v[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int m = r * 16 + i;
                    v[i] = lane < WARPS && m < NV ? partials[m * WARPS + lane] : 0.0f;
                }
                const float sum = warp_sum16_ftz(v, lane);
                const int m = r * 16 + (lane >> 1), e = m / TG, q = m - e * TG;
                if ((lane & 1) == 0 && m < NV && e < ne && k0 + q < T) {
                    a.logits[(size_t) (k0 + q) * NE + e0 + e] = sum;
                    if (lg64 != nullptr) st_tagged(lg64 + (size_t) (k0 + q) * NE + e0 + e, sum, tag);
                } else if ((lane & 1) == 0 && m < NV && e == ne && sh && k0 + q < T) {
                    a.gate_sh[k0 + q] = __fdividef(1.0f, 1.0f + __expf(-sum));
                }
            }
        }
        __syncthreads();
    }
}

// native_router.cu `route` for token k, on one warp, selecting by candidates instead of ten argmax passes.  The ten
// passes pick, in order, the largest p with ties to the lower expert - a total order - so the same ten come out of:
// theta = the 10th largest of the 32 lane maxima (every expert of the top ten is at least theta), then every expert
// at least theta ranked by counting.  `cand` is shared memory for 2 * 512 + 2 * 10 words.
// `tg` non-null: the logits come as tagged data (settled on `tag`) instead of plain floats from `logits`.
template <bool DBG>
__device__ void hc_top10(const float* logits, int32_t* ids, float* weights, int lane, uint32_t* cand,
                         unsigned long long* dbg, int b, const unsigned long long* tg, unsigned tag) {
    float values[16];
    if (tg != nullptr) {
        unsigned long long w[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i] = ld_tagged_raw(tg + lane + i * 32);
        tagged_settle(w, tag, [&](int i) { return tg + lane + i * 32; });
#pragma unroll
        for (int i = 0; i < 16; ++i) values[i] = __uint_as_float((unsigned) w[i]);
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) values[i] = __ldcg(logits + lane + i * 32);
    }
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max_ftz(maximum, values[i]);
    maximum = warp_max_ftz(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf_fast(sub_ftz(values[i], maximum));
        sum = add_ftz(sum, values[i]);
    }
    const float reciprocal = rcp_ftz(warp_sum_ftz(sum));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = mul_ftz(values[i], reciprocal);
        if (isnan(values[i])) values[i] = -FLT_MAX;
    }
    stamp<DBG>(dbg, b, 12, lane);
    // (v, e) before (v', e') when v > v' or (v == v' and e < e')
    auto before = [](float v, int e, float v2, int e2) { return v > v2 || (v == v2 && e < e2); };
    // the lane's maximum
    float bv = values[0];
    int be = lane;
#pragma unroll
    for (int i = 1; i < 16; ++i)
        if (values[i] > bv) { bv = values[i]; be = lane + 32 * i; }
    // theta: the lane maximum with exactly nine lane maxima before it
    int rank = 0;
#pragma unroll
    for (int m = 0; m < 32; ++m) {
        const float ov = __shfl_sync(0xffffffffu, bv, m);
        const int oe = __shfl_sync(0xffffffffu, be, m);
        rank += before(ov, oe, bv, be) ? 1 : 0;
    }
    const unsigned at9 = __ballot_sync(0xffffffffu, rank == KT - 1);
    const int src = __ffs(at9) - 1;
    const float tv = __shfl_sync(0xffffffffu, bv, src);
    const int te = __shfl_sync(0xffffffffu, be, src);
    // the candidates (not before theta is false), compacted into shared memory as (value bits, expert)
    unsigned mine = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i)
        if (!before(tv, te, values[i], lane + 32 * i)) mine |= 1u << i;
    const int cnt = __popc(mine);
    int off = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, off, o);
        if (lane >= o) off += y;
    }
    const int total = __shfl_sync(0xffffffffu, off, 31);
    off -= cnt;
#pragma unroll
    for (int i = 0; i < 16; ++i)
        if (mine >> i & 1u) {
            cand[2 * off] = __float_as_uint(values[i]);
            cand[2 * off + 1] = (uint32_t) (lane + 32 * i);
            ++off;
        }
    __syncwarp();
    stamp<DBG>(dbg, b, 13, lane);
    // rank every candidate; ranks 0..9 are the selection in order
    float* top_v = reinterpret_cast<float*>(cand + 2 * NE);
    int* top_e = reinterpret_cast<int*>(cand + 2 * NE + KT);
    for (int c = lane; c < total; c += 32) {
        const float v = __uint_as_float(cand[2 * c]);
        const int e = (int) cand[2 * c + 1];
        int r = 0;
        for (int d = 0; d < total; ++d) r += before(__uint_as_float(cand[2 * d]), (int) cand[2 * d + 1], v, e) ? 1 : 0;
        if (r < KT) { top_v[r] = v; top_e[r] = e; }
    }
    __syncwarp();
    stamp<DBG>(dbg, b, 14, lane);
    // route's sums: lane L adds, in rank order, the selected values of its experts (expert & 31 == L)
    float selected_sum = 0.0f;
#pragma unroll
    for (int r = 0; r < KT; ++r)
        if ((top_e[r] & 31) == lane) selected_sum = add_ftz(selected_sum, top_v[r]);
    const float selected = lane < KT ? top_v[lane] : 0.0f;
    const int sel_e = lane < KT ? top_e[lane] : 0;
    selected_sum = max_ftz(warp_sum_ftz(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = rcp_ftz(selected_sum);
    if (lane < KT) {
        ids[lane] = sel_e;
        weights[lane] = mul_ftz(selected, inverse_selected_sum);
    }
}

// One copy of the top-10's code for the item and its dry run, so the dry run loads the code the item runs.
template <bool DBG>
__device__ __noinline__ void hc_top10_item(const float* logits, int32_t* ids, float* weights, int lane, uint32_t* cand,
                                           unsigned long long* dbg, int b, const unsigned long long* tg,
                                           unsigned tag) {
    hc_top10<DBG>(logits, ids, weights, lane, cand, dbg, b, tg, tag);
}

}  // namespace
}  // namespace xolotl::kernels
