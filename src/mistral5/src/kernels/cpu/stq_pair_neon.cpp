// src/kernels/cpu/stq_pair_neon.cpp - the STQ-Trellis (PAIR1) rows, activation prep and output Hadamard finish on
// Arm64 NEON (baseline Armv8.0 ASIMD; no optional extensions required).  See include/basalt/kernels/cpu/exl3_cpu.hpp
// for the format and stq_pair_cpu.cpp for the arithmetic.
//
// Fast path (mirrors stq_pair_avx2.cpp's pure-integer INT16 decode and 4-quarter int32 accumulation, bit-exact with
// scalar, AVX2, AVX2-VNNI and AVX-512):
// 1. Odd-step-only extraction tables split into low (output g, inputs {0,1,2,3,8,9,10,11} / {4,5,6,7,12,13,14,15}) and
//    high (output g + 8, identical input order) 16-byte vqtbl1q_u8 shuffles with negative shifts for vshlq_u32.
// 2. Pure-integer exact FP16 halfSum decode: masked halves have exponent e in {0..3}; chained unsigned saturating
//    subtracts (vqsubq_u16) yield exact magnitude <= 8188, and arithmetic sign-bit mask applies sign branchlessly.
// 3. Single-instruction pairwise add (vpaddq_s16(s0, s1)) collapses both halves of each weight pair directly into
//    [w0[0..3], w1[0..3]], feeding two widening multiply-adds (vmlal_s16 + vmlal_high_s16) against pre-deinterleaved
//    [q_even, q_odd] q15 activations (|w_q| <= 15464, |qi| <= 16384 -> 8 products/lane <= 2.027e9 < INT32_MAX).
// 4. Pair-major band grouping (up to 8 bands = 128 output rows per prep_block_q) amortizes activation deinterleaving
//    and streams contiguously through each 2 KiB pair-major weight block.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace basalt::kernels::cpu::exl3_detail {
namespace {

#define STQ_FORCEINLINE BASALT_FORCEINLINE

// ---- Hadamard-128, stq_prep and exl3_finish on NEON (bit-exact with scalar / AVX2) -------------------------------

STQ_FORCEINLINE float32x4_t f16x4(const uint8_t* p) {
    uint16_t h[4];
    std::memcpy(h, p, sizeof h);
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(h)));
}

// hadamard128's butterflies on one block of 128 floats in 32 NEON registers: identical addition/subtraction order
// and final scale as exl3_cpu.cpp's scalar hadamard128.
STQ_FORCEINLINE void fwht128(float32x4_t r[32]) {
    alignas(16) constexpr uint32_t kEvenMaskData[4] = {0xffffffffu, 0u, 0xffffffffu, 0u};
    const uint32x4_t kEvenMask = vld1q_u32(kEvenMaskData);
    for (int i = 0; i < 32; ++i) {
        float32x4_t v = r[i];
        // len = 1: [a+b, a-b, c+d, c-d]
        const float32x4_t rev = vrev64q_f32(v);
        v = vbslq_f32(kEvenMask, vaddq_f32(v, rev), vsubq_f32(rev, v));
        // len = 2: [x0+x2, x1+x3, x0-x2, x1-x3]
        const float32x2_t lo = vget_low_f32(v);
        const float32x2_t hi = vget_high_f32(v);
        r[i] = vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi));
    }
    for (int len = 1; len < 32; len <<= 1)
        for (int i = 0; i < 32; i += len << 1)
            for (int j = i; j < i + len; ++j) {
                const float32x4_t a = r[j], c = r[j + len];
                r[j] = vaddq_f32(a, c);
                r[j + len] = vsubq_f32(a, c);
            }
    const float32x4_t scale = vdupq_n_f32(1.0f / std::sqrt((float) kExl3Had));
    for (int i = 0; i < 32; ++i) r[i] = vmulq_f32(r[i], scale);
}

// ---- STQ-PAIR1 extraction tables and pure-integer decode ---------------------------------------------------------

struct OddChunk {
    alignas(16) uint8_t bctl[2][16];   // [0]: output g, [1]: output g + 8
    alignas(16) int32_t bshr[2][4];    // negative right-shift counts for vshlq_u32
    int boff;
};

struct OddTables {
    OddChunk c[16];
    int share;   // 2: one 16-byte load serves both chunks of a group (n <= 40); 1: one load per chunk
};

// Reorder each chunk's 8 pairs so half 0 holds output g (inputs {0,1,2,3,8,9,10,11} for ch0, {4,5,6,7,12,13,14,15}
// for ch1) and half 1 holds output g + 8 with the identical input order.
constexpr int kLanePair[8] = {0, 4, 1, 5, 2, 6, 3, 7};

inline OddTables make_odd_tables(int n) {
    OddTables t{};
    const int bytes = 2 * n;
    const auto step_end = [&](int s) { return ((s + 1) * n) >> 4; };
    int pos[16][8][3], lo[16], hi[16];
    for (int u = 0; u < 16; ++u) {
        lo[u] = 1 << 30;
        hi[u] = -1;
        for (int m = 0; m < 8; ++m) {
            const int r = kLanePair[m];
            const int s = 16 * u + 2 * r + 1;
            const int e = step_end(s), s0 = e - 16;
            const int sb = s0 >= 0 ? s0 / 8 : -((-s0 + 7) / 8), off = s0 - 8 * sb;
            for (int j = 0; j < 3; ++j) {
                const int sj = sb + 2 - j, fl = sj >= 0 ? sj / 4 : -((-sj + 3) / 4);
                const int p = (j == 0 && off == 0) ? -1 : 4 * (fl + 1) + 3 - (sj - 4 * fl);
                pos[u][m][j] = p;
                if (p >= 0) {
                    lo[u] = p < lo[u] ? p : lo[u];
                    hi[u] = p > hi[u] ? p : hi[u];
                }
            }
            t.c[u].bshr[m / 4][m % 4] = -(8 - off);
        }
    }
    const auto place = [&](int u0, int cnt, bool set) {
        int l = 1 << 30, h = -1;
        for (int u = u0; u < u0 + cnt; ++u) {
            l = lo[u] < l ? lo[u] : l;
            h = hi[u] > h ? hi[u] : h;
        }
        const int boff = l < 4 ? -1 : (l - 4 + 16 <= bytes ? l - 4 : bytes - 16), at = boff < 0 ? 0 : boff + 4;
        if ((l < 4 && u0 != 0) || l < at || h - at > 15) return false;
        for (int u = u0; set && u < u0 + cnt; ++u) {
            OddChunk& ch = t.c[u];
            ch.boff = boff;
            for (int m = 0; m < 8; ++m)
                for (int j = 0; j < 4; ++j)
                    ch.bctl[m / 4][4 * (m % 4) + j] = (uint8_t) (j < 3 && pos[u][m][j] >= 0 ? pos[u][m][j] - at : 0x80);
        }
        return true;
    };
    t.share = 2;
    for (;; t.share /= 2) {
        bool ok = true;
        for (int u = 0; u < 16; u += t.share) ok = ok && place(u, t.share, false);
        if (ok) break;
        if (t.share == 1) {
            basalt::log::error("basalt", "stq pair neon tables: no window fits rate n=%d", n);
            std::abort();
        }
    }
    for (int u = 0; u < 16; u += t.share) place(u, t.share, true);
    return t;
}

inline const OddTables& odd_tables(int n) {
    struct All {
        OddTables t[65];
        All() {
            for (int r = kStqPairMinN; r <= kStqPairMaxN; r += 2) t[r] = make_odd_tables(r);
        }
    };
    static const All all;
    return all.t[n];
}

constexpr float kInvBlockScale = 1.0f / 4096.0f;

STQ_FORCEINLINE uint32x4_t extract4(uint8x16_t v, uint8x16_t bctl, int32x4_t bshr, uint32x4_t mask16) {
    const uint32x4_t shuf = vreinterpretq_u32_u8(vqtbl1q_u8(v, bctl));
    return vandq_u32(vshlq_u32(shuf, bshr), mask16);
}

// Exact pure-integer decode of 8 FP16 halves from `raw32` masked by `mask_abs = mask & 0x0fff0fff`.
STQ_FORCEINLINE int16x8_t half_signed_from_raw(uint32x4_t raw32, uint16x8_t mask_abs, uint16x8_t c2048, uint16x8_t c4096) {
    const uint16x8_t raw = vreinterpretq_u16_u32(raw32);
    const uint16x8_t x = vandq_u16(raw, mask_abs);
    const uint16x8_t u = vaddq_u16(x, vqsubq_u16(x, c2048));
    const uint16x8_t mag = vaddq_u16(u, vqsubq_u16(u, c4096));
    const int16x8_t sgn = vshrq_n_s16(vreinterpretq_s16_u16(raw), 15);
    return vsubq_s16(veorq_s16(vreinterpretq_s16_u16(mag), sgn), sgn);
}

// Decode 4 PAIR1 codewords into [w0[0..3], w1[0..3]] (int16x8_t, scaled by 4096, exact |w_q| <= 15464).
STQ_FORCEINLINE int16x8_t decode4_w01(uint32x4_t cw, uint32x4_t v_mult, uint16x8_t v_m0, uint16x8_t v_m1,
                                      uint16x8_t c2048, uint16x8_t c4096) {
    const uint32x4_t prod = vmulq_u32(cw, v_mult);
    const int16x8_t s0 = half_signed_from_raw(prod, v_m0, c2048, c4096);
    const uint32x4_t rot = vsliq_n_u32(vshrq_n_u32(prod, 29), prod, 3);
    const int16x8_t s1 = half_signed_from_raw(rot, v_m1, c2048, c4096);
    return vpaddq_s16(s0, s1);
}

STQ_FORCEINLINE int32x4_t mac4_w01(int32x4_t acc, int16x8_t w01, int16x8_t q_eo) {
    acc = vmlal_s16(acc, vget_low_s16(w01), vget_low_s16(q_eo));
    return vmlal_high_s16(acc, w01, q_eo);
}

// Horizontally sum 4 outputs' 4-lane float accumulators in exact order (l0 + l2) + (l1 + l3).
STQ_FORCEINLINE float32x4_t reduce4_f32(const float32x4_t* x) {
    const float32x4_t b01 = vaddq_f32(vzip1q_f32(x[0], x[1]), vzip2q_f32(x[0], x[1]));
    const float32x4_t b23 = vaddq_f32(vzip1q_f32(x[2], x[3]), vzip2q_f32(x[2], x[3]));
    return vaddq_f32(vcombine_f32(vget_low_f32(b01), vget_low_f32(b23)),
                     vcombine_f32(vget_high_f32(b01), vget_high_f32(b23)));
}

template<int NT>
STQ_FORCEINLINE void prep_block_q(const Exl3Act* const* a, int b, int16x8_t (&qa)[8][NT], int16x8_t (&qb)[8][NT]) {
    for (int k = 0; k < 8; ++k) {
        const int base_i = 16 * (8 * b + k);
        for (int t = 0; t < NT; ++t) {
            const int16x8_t q_lo = vld1q_s16(a[t]->qi + base_i);       // [0..7]
            const int16x8_t q_hi = vld1q_s16(a[t]->qi + base_i + 8);   // [8..15]
            const int32x4_t qe = vreinterpretq_s32_s16(vuzp1q_s16(q_lo, q_hi));   // [(0,2),(4,6),(8,10),(12,14)]
            const int32x4_t qo = vreinterpretq_s32_s16(vuzp2q_s16(q_lo, q_hi));   // [(1,3),(5,7),(9,11),(13,15)]
            qa[k][t] = vreinterpretq_s16_s32(vuzp1q_s32(qe, qo));   // [0,2,8,10 | 1,3,9,11]
            qb[k][t] = vreinterpretq_s16_s32(vuzp2q_s32(qe, qo));   // [4,6,12,14 | 5,7,13,15]
        }
    }
}

template<int NT, int SH>
STQ_FORCEINLINE void accum_band_block(const OddTables& tb, const StqPair& p, const uint8_t* blk_base, size_t tile,
                                      size_t tile_stride, const int16x8_t (&qa)[8][NT], const int16x8_t (&qb)[8][NT],
                                      const Exl3Act* const* a, int b, float32x4_t (&facc)[NT][4]) {
    const uint32_t m1_raw = p.rot == 19 ? ((p.mask1 >> 16) | (p.mask1 << 16)) : p.mask1;
    const uint32x4_t v_mult = vdupq_n_u32(p.mult);
    const uint16x8_t v_m0 = vreinterpretq_u16_u32(vdupq_n_u32(p.mask0 & 0x0fff0fffu));
    const uint16x8_t v_m1 = vreinterpretq_u16_u32(vdupq_n_u32(m1_raw & 0x0fff0fffu));
    const uint32x4_t mask16 = vdupq_n_u32(0xffffu);
    const uint16x8_t c2048 = vdupq_n_u16(2048);
    const uint16x8_t c4096 = vdupq_n_u16(4096);
    float32x4_t blk[NT][16];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
    for (int g = 0; g < 8; ++g) {
        const OddChunk& ch0 = tb.c[2 * g];
        const OddChunk& ch1 = tb.c[2 * g + 1];
        const uint8x16_t bctl0_lo = vld1q_u8(ch0.bctl[0]), bctl0_hi = vld1q_u8(ch0.bctl[1]);
        const int32x4_t bshr0_lo = vld1q_s32(ch0.bshr[0]), bshr0_hi = vld1q_s32(ch0.bshr[1]);
        const uint8x16_t bctl1_lo = vld1q_u8(ch1.bctl[0]), bctl1_hi = vld1q_u8(ch1.bctl[1]);
        const int32x4_t bshr1_lo = vld1q_s32(ch1.bshr[0]), bshr1_hi = vld1q_s32(ch1.bshr[1]);
        const int off0 = ch0.boff, off1 = ch1.boff;
        const bool wrap = (g == 0 && (off0 < 0 || (SH == 1 && off1 < 0)));
        for (int t = 0; t < NT; ++t) {
            blk[t][g] = vdupq_n_f32(0.0f);
            blk[t][g + 8] = vdupq_n_f32(0.0f);
        }
        if (!wrap) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
            for (int kh = 0; kh < 4; ++kh) {
                int32x4_t acc_lo[NT], acc_hi[NT];
                for (int t = 0; t < NT; ++t) {
                    acc_lo[t] = vdupq_n_s32(0);
                    acc_hi[t] = vdupq_n_s32(0);
                }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
                for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
                    const uint8_t* tp = blk_base + (size_t) k * tile_stride;
                    const uint8x16_t v0 = vld1q_u8(tp + off0);
                    const uint8x16_t v1 = (SH == 2) ? v0 : vld1q_u8(tp + off1);
                    const int16x8_t w0_lo = decode4_w01(extract4(v0, bctl0_lo, bshr0_lo, mask16), v_mult, v_m0, v_m1, c2048, c4096);
                    const int16x8_t w0_hi = decode4_w01(extract4(v0, bctl0_hi, bshr0_hi, mask16), v_mult, v_m0, v_m1, c2048, c4096);
                    for (int t = 0; t < NT; ++t) {
                        const int16x8_t q = qa[k][t];
                        acc_lo[t] = mac4_w01(acc_lo[t], w0_lo, q);
                        acc_hi[t] = mac4_w01(acc_hi[t], w0_hi, q);
                    }
                    const int16x8_t w1_lo = decode4_w01(extract4(v1, bctl1_lo, bshr1_lo, mask16), v_mult, v_m0, v_m1, c2048, c4096);
                    const int16x8_t w1_hi = decode4_w01(extract4(v1, bctl1_hi, bshr1_hi, mask16), v_mult, v_m0, v_m1, c2048, c4096);
                    for (int t = 0; t < NT; ++t) {
                        const int16x8_t q = qb[k][t];
                        acc_lo[t] = mac4_w01(acc_lo[t], w1_lo, q);
                        acc_hi[t] = mac4_w01(acc_hi[t], w1_hi, q);
                    }
                }
                for (int t = 0; t < NT; ++t) {
                    blk[t][g] = vaddq_f32(blk[t][g], vcvtq_f32_s32(acc_lo[t]));
                    blk[t][g + 8] = vaddq_f32(blk[t][g + 8], vcvtq_f32_s32(acc_hi[t]));
                }
            }
        } else {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
            for (int kh = 0; kh < 4; ++kh) {
                int32x4_t acc_lo[NT], acc_hi[NT];
                for (int t = 0; t < NT; ++t) {
                    acc_lo[t] = vdupq_n_s32(0);
                    acc_hi[t] = vdupq_n_s32(0);
                }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
                for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
                    const uint8_t* tp = blk_base + (size_t) k * tile_stride;
                    const uint8x16_t first = vextq_u8(vld1q_u8(tp + tile - 16), vld1q_u8(tp), 12);
                    const uint8x16_t v0 = off0 < 0 ? first : vld1q_u8(tp + off0);
                    const uint8x16_t v1 = (SH == 2) ? v0 : (off1 < 0 ? first : vld1q_u8(tp + off1));
                    const int16x8_t w0_lo = decode4_w01(extract4(v0, bctl0_lo, bshr0_lo, mask16), v_mult, v_m0, v_m1, c2048, c4096);
                    const int16x8_t w0_hi = decode4_w01(extract4(v0, bctl0_hi, bshr0_hi, mask16), v_mult, v_m0, v_m1, c2048, c4096);
                    for (int t = 0; t < NT; ++t) {
                        const int16x8_t q = qa[k][t];
                        acc_lo[t] = mac4_w01(acc_lo[t], w0_lo, q);
                        acc_hi[t] = mac4_w01(acc_hi[t], w0_hi, q);
                    }
                    const int16x8_t w1_lo = decode4_w01(extract4(v1, bctl1_lo, bshr1_lo, mask16), v_mult, v_m0, v_m1, c2048, c4096);
                    const int16x8_t w1_hi = decode4_w01(extract4(v1, bctl1_hi, bshr1_hi, mask16), v_mult, v_m0, v_m1, c2048, c4096);
                    for (int t = 0; t < NT; ++t) {
                        const int16x8_t q = qb[k][t];
                        acc_lo[t] = mac4_w01(acc_lo[t], w1_lo, q);
                        acc_hi[t] = mac4_w01(acc_hi[t], w1_hi, q);
                    }
                }
                for (int t = 0; t < NT; ++t) {
                    blk[t][g] = vaddq_f32(blk[t][g], vcvtq_f32_s32(acc_lo[t]));
                    blk[t][g + 8] = vaddq_f32(blk[t][g + 8], vcvtq_f32_s32(acc_hi[t]));
                }
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        const float32x4_t d = vdupq_n_f32(a[t]->d[b] * kInvBlockScale);
        for (int q = 0; q < 4; ++q) facc[t][q] = vfmaq_f32(facc[t][q], reduce4_f32(blk[t] + 4 * q), d);
    }
}

template<int NT, int SH>
BASALT_NOINLINE void stq_rows_nt(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, float* const* out, int r0,
                                 int r1) {
    const OddTables& tb = odd_tables(n);
    const StqPair& p = stq_pair_row(n);
    const int it = n_in / 16;
    const size_t tile = (size_t) 2 * n;
    const size_t tile_stride = (size_t) 4 * n;   // pair-major: 2 tiles per (pair, kt)
    const int band0 = r0 / 16, band1 = r1 / 16;
    constexpr int kMaxGroupBands = 8;   // up to 4 pair-major band-pairs = 128 output rows per prep_block_q
    for (int band = band0; band < band1;) {
        const int rem = band1 - band;
        const int n_bands = (band & 1) ? 1 : (rem >= kMaxGroupBands ? kMaxGroupBands : (rem >= 2 ? (rem & ~1) : 1));
        float32x4_t facc[kMaxGroupBands][NT][4];
        const uint8_t* band_base[kMaxGroupBands];
        for (int j = 0; j < n_bands; ++j) {
            const int bd = band + j;
            band_base[j] = w + (size_t) ((bd / 2) * it) * tile_stride + (size_t) (bd % 2) * tile;
            for (int t = 0; t < NT; ++t)
                for (int q = 0; q < 4; ++q) facc[j][t][q] = vdupq_n_f32(0.0f);
        }
        for (int b = 0; b < it / 8; ++b) {
            const size_t blk_off = (size_t) (8 * b) * tile_stride;
            int16x8_t qa[8][NT], qb[8][NT];
            prep_block_q<NT>(a, b, qa, qb);
            for (int j = 0; j < n_bands; ++j)
                accum_band_block<NT, SH>(tb, p, band_base[j] + blk_off, tile, tile_stride, qa, qb, a, b, facc[j]);
        }
        for (int j = 0; j < n_bands; ++j)
            for (int t = 0; t < NT; ++t)
                for (int q = 0; q < 4; ++q) vst1q_f32(out[t] + 16 * (band + j) + 4 * q, facc[j][t][q]);
        band += n_bands;
    }
}

template<int SH>
void stq_rows_sh(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: stq_rows_nt<1, SH>(n, w, n_in, a, out, r0, r1); break;
        case 2: stq_rows_nt<2, SH>(n, w, n_in, a, out, r0, r1); break;
        case 3: stq_rows_nt<3, SH>(n, w, n_in, a, out, r0, r1); break;
        case 4: stq_rows_nt<4, SH>(n, w, n_in, a, out, r0, r1); break;
        case 5: stq_rows_nt<5, SH>(n, w, n_in, a, out, r0, r1); break;
        case 6: stq_rows_nt<6, SH>(n, w, n_in, a, out, r0, r1); break;
        case 7: stq_rows_nt<7, SH>(n, w, n_in, a, out, r0, r1); break;
        default: stq_rows_nt<8, SH>(n, w, n_in, a, out, r0, r1); break;
    }
}

}  // namespace

void prep_stq_neon(const float* x, const uint8_t* suh_f16, int n, Exl3Act& a) {
    for (int b = 0; b < n / kExl3Had; ++b) {
        float32x4_t r[32];
        for (int i = 0; i < 32; ++i)
            r[i] = vmulq_f32(vld1q_f32(x + b * kExl3Had + 4 * i), f16x4(suh_f16 + 2 * (b * kExl3Had + 4 * i)));
        fwht128(r);
        float32x4_t m = vabsq_f32(r[0]);
        for (int i = 1; i < 32; ++i) m = vmaxq_f32(m, vabsq_f32(r[i]));
        const float amax = vmaxvq_f32(m);
        const bool live = amax >= kExl3MinAmax;
        const float32x4_t inv = vdupq_n_f32(live ? 16384.0f / amax : 0.0f);
        a.d[b] = live ? amax / 16384.0f : 0.0f;
        for (int i = 0; i < 16; ++i) {
            const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(r[2 * i], inv));
            const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(r[2 * i + 1], inv));
            vst1q_s16(a.qi + b * kExl3Had + 8 * i, vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1)));
        }
    }
}

void prep_exl3_neon(const float* x, const uint8_t* suh_f16, int n, Exl3Act& a) {
    float sum = 0.0f;
    for (int b = 0; b < n / kExl3Had; ++b) {
        float32x4_t r[32];
        for (int i = 0; i < 32; ++i)
            r[i] = vmulq_f32(vld1q_f32(x + b * kExl3Had + 4 * i), f16x4(suh_f16 + 2 * (b * kExl3Had + 4 * i)));
        fwht128(r);
        float32x4_t m = vabsq_f32(r[0]);
        for (int i = 1; i < 32; ++i) m = vmaxq_f32(m, vabsq_f32(r[i]));
        const float amax = vmaxvq_f32(m);
        const bool live = amax >= kExl3MinAmax;
        const float32x4_t inv = vdupq_n_f32(live ? 32767.0f / amax : 0.0f);
        a.d[b] = live ? amax / 32767.0f : 0.0f;
        int32_t qs = 0;
        for (int i = 0; i < 16; ++i) {
            const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(r[2 * i], inv));
            const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(r[2 * i + 1], inv));
            const int16x8_t q = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int16_t tmp[8];
            vst1q_s16(tmp, q);
            for (int j = 0; j < 8; ++j) qs += tmp[j];
            vst1q_s16(a.qi + b * kExl3Had + 8 * i, q);
        }
        a.qs[b] = qs;
        sum = std::fma((float) qs, a.d[b], sum);
        for (int kt = 0; kt < 8; ++kt) {
            int16_t* qp = a.qp[8 * b + kt];
            for (int s = 0; s < 32; ++s) qp[s] = a.qi[b * kExl3Had + 16 * kt + kExl3Slot[s]];
        }
    }
    a.off = sum * kExl3Offset;
}

void rows_neon(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    const int kt_n = n_in / 16;
    const size_t tile_bytes = (size_t) 16 * k2;
    uint16_t states[256];
    int16_t weights[16][16];
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint8_t* wb = w + (size_t) band * kt_n * tile_bytes;
        float acc[16][kExl3MaxTokens] = {};
        for (int b = 0; b < kt_n / 8; ++b) {
            int32_t sums[16][kExl3MaxTokens] = {};
            for (int kt = 8 * b; kt < 8 * b + 8; ++kt) {
                exl3_tile_states(wb + (size_t) kt * tile_bytes, k2, states);
                for (int s = 0; s < 256; ++s) {
                    const int in = kExl3Perm[s] / 16, o = kExl3Perm[s] % 16;
                    weights[o][in] = (int16_t)(exl3_bytesum(states[s]) - 510);
                }
                int16x8_t q0[kExl3MaxTokens], q1[kExl3MaxTokens];
                for (int t = 0; t < nt; ++t) {
                    q0[t] = vld1q_s16(a[t]->qi + 16 * kt);
                    q1[t] = vld1q_s16(a[t]->qi + 16 * kt + 8);
                }
                for (int o = 0; o < 16; ++o) for (int t = 0; t < nt; ++t) {
                    int32x4_t lo = vdupq_n_s32(0), hi = vdupq_n_s32(0);
                    const int16x8_t w0 = vld1q_s16(weights[o]), w1 = vld1q_s16(weights[o] + 8);
                    lo = vmlal_s16(lo, vget_low_s16(w0), vget_low_s16(q0[t]));
                    lo = vmlal_high_s16(lo, w0, q0[t]);
                    hi = vmlal_s16(hi, vget_low_s16(w1), vget_low_s16(q1[t]));
                    hi = vmlal_high_s16(hi, w1, q1[t]);
                    sums[o][t] += vaddvq_s32(vaddq_s32(lo, hi));
                }
            }
            for (int o = 0; o < 16; ++o) for (int t = 0; t < nt; ++t)
                acc[o][t] = std::fma((float)sums[o][t], a[t]->d[b], acc[o][t]);
        }
        for (int o = 0; o < 16; ++o) for (int t = 0; t < nt; ++t)
            out[t][16 * band + o] = std::fma(acc[o][t], kExl3KInv, a[t]->off);
    }
}

void finish_neon(float* v, const uint8_t* svh_f16, int r0, int r1) {
    for (int b = r0; b < r1; b += kExl3Had) {
        float32x4_t r[32];
        for (int i = 0; i < 32; ++i) r[i] = vld1q_f32(v + b + 4 * i);
        fwht128(r);
        for (int i = 0; i < 32; ++i) vst1q_f32(v + b + 4 * i, vmulq_f32(r[i], f16x4(svh_f16 + 2 * (b + 4 * i))));
    }
}

void stq_rows_neon(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    const int sh = odd_tables(n).share;
    if (sh == 2) stq_rows_sh<2>(n, w, n_in, a, nt, out, r0, r1);
    else stq_rows_sh<1>(n, w, n_in, a, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu::exl3_detail
