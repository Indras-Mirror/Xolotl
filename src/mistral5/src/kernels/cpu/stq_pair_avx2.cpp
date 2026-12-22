// src/kernels/cpu/stq_pair_avx2.cpp - the STQ-Trellis (PAIR1) rows on AVX2 + FMA + F16C.  See
// include/basalt/kernels/cpu/exl3_cpu.hpp for the format and stq_pair_cpu.cpp for the arithmetic.
// Compiled for AVX2 only and reached behind cpu_avx2_ok(), so nothing here can fault on an older CPU.
//
// Fast path (mirrors exl3_avx2.cpp's INT16 vpmaddwd + reduce8 structure, zero L2 LUT / gather traffic):
// 1. Odd-step-only extraction tables reordered per chunk so low 128-bit lane = output g (inputs
//    {0,1,2,3,8,9,10,11} for ch0, {4,5,6,7,12,13,14,15} for ch1) and high 128-bit lane = output g + 8
//    with the identical input order.
// 2. Pure-integer exact FP16 halfSum decode (zero vcvtph2ps, zero vpgatherdd / L2 LUT contention across
//    shared E-core L2 clusters): every PAIR1 mask (n = 24..64) clears FP16 exponent bits 14..12, so each
//    masked half has exponent e in {0, 1, 2, 3}.  Scaled by 2^24, its magnitude is sig * {1, 1, 2, 4}[e]
//    where sig = (h & 0x3ff) | min(h & 0xc00, 1024).  Applying sign via vpsignw and summing both halves per
//    dword via vpmaddwd(sig, sc) yields w * 4096 (max |w * 4096| = 15464).
// 3. Keeping exact w * 4096 (|w_q| <= 15464) with activations pre-quantized to signed 15-bit q15 by `stq_prep`
//    (|qi| <= 16384), splitting k = 0..7 into four 2-tile quarters gives 8 products per int32 lane:
//    max |acc| = 8 * 15464 * 16384 = 2.027e9 < INT32_MAX (mathematically overflow-free, so AVX-VNNI `vpdpwssd`
//    never saturates and is bit-exact with `vpmaddwd + vpaddd`, AVX-512, and scalar `rows_scalar`).
// 4. One `__m256i acc[NT]` per token holds both output g and g + 8 (compact inner accumulator; `blk[NT][8]` spills
//    to L1 stack at higher NT), accumulated per quarter into float and horizontally reduced by `reduce8_f32`, then
//    scaled by d[b] / 4096.
// 5. Pair-major band pairing (`band` and `band + 1` together) reads each 2 KiB pair-major weight block and
//    builds `qa`/`qb` once per 32 output rows instead of twice; non-unrolled g/k loops keep code compact in L1i.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"

#include <cstdlib>
#include <immintrin.h>

namespace basalt::kernels::cpu::exl3_detail {
namespace {

#define STQ_FORCEINLINE BASALT_FORCEINLINE

struct OddChunk {
    alignas(32) uint8_t bctl[32];
    alignas(32) uint32_t bshr[8];
    int boff;
};

struct OddTables {
    OddChunk c[16];
    int share;   // 2: one 16-byte load serves both chunks of a group (n <= 40); 1: one load per chunk
};

// Reorder each chunk's 8 pairs so low 128-bit lane holds output g (inputs {0,1,2,3,8,9,10,11} for ch0,
// {4,5,6,7,12,13,14,15} for ch1) and high 128-bit lane holds output g + 8 with the identical input order.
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
            const int s = 16 * u + 2 * r + 1;   // odd step 2*(8*u + r) + 1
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
            t.c[u].bshr[m] = (uint32_t) (8 - off);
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
                    ch.bctl[4 * m + j] = (uint8_t) (j < 3 && pos[u][m][j] >= 0 ? pos[u][m][j] - at : 0x80);
        }
        return true;
    };
    t.share = 2;
    for (;; t.share /= 2) {
        bool ok = true;
        for (int u = 0; u < 16; u += t.share) ok = ok && place(u, t.share, false);
        if (ok) break;
        if (t.share == 1) {
            basalt::log::error("basalt", "stq pair avx2 tables: no window fits rate n=%d", n);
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

STQ_FORCEINLINE __m256i bcast16(const uint8_t* p) { return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) p)); }

STQ_FORCEINLINE __m256i extract8(__m256i v, __m256i bctl, __m256i bshr) {
    return _mm256_and_si256(_mm256_srlv_epi32(_mm256_shuffle_epi8(v, bctl), bshr), _mm256_set1_epi32(0xffff));
}

constexpr float kInvBlockScale = 1.0f / 4096.0f;   // 1 / 4096 (q15 pre-quantized in stq_prep)

// Exact pure-integer decode of 16 FP16 halves from `raw` masked by `mask_abs = mask & 0x0fff0fff`.
// Every PAIR1 mask (n = 24..64) has sign bit 15 = 1 and exponent bits 14..12 = 0 in both halves, so `x = raw & mask_abs`
// equals 1024*e + m (e in 0..3, m in 0..1023) in a single vpand, and sign bit 15 of `raw` matches `raw & mask`.
// Chained saturation: u = x + max(x - 2048, 0) gives {x, x, 2x-2048, 2x-2048}; then u + max(u - 4096, 0) adds
// 2*(x - 3072) only for e == 3, yielding exact {m, 1024+m, 2048+2m, 4096+4m} <= 8188 in 6 instructions (down from 8).
STQ_FORCEINLINE __m256i half_signed_from_raw(__m256i raw, __m256i mask_abs) {
    const __m256i x = _mm256_and_si256(raw, mask_abs);
    const __m256i u = _mm256_add_epi16(x, _mm256_subs_epu16(x, _mm256_set1_epi16(2048)));
    const __m256i mag = _mm256_add_epi16(u, _mm256_subs_epu16(u, _mm256_set1_epi16(4096)));
    return _mm256_sign_epi16(mag, raw);
}

// Pure-integer decode of 8 PAIR1 codewords into 8 packed `(int16_t w0, int16_t w1)` pairs scaled by 4096 (exact, |w_q| <= 15464).
// All 21 PAIR1 rates have rot in {3, 19}; since rotl32(x, 19) is rotl32(x, 3) with swapped 16-bit halves and we sum the two
// halves commutatively, pre-swapping `mask1`'s halves for rot == 19 collapses all rates to a single rot == 3 shift.
STQ_FORCEINLINE __m256i decode8_int_i16(__m256i cw, __m256i v_mult, __m256i v_m0, __m256i v_m1) {
    const __m256i prod = _mm256_mullo_epi32(cw, v_mult);
    const __m256i s0 = half_signed_from_raw(prod, v_m0);
    const __m256i rot = _mm256_or_si256(_mm256_slli_epi32(prod, 3), _mm256_srli_epi32(prod, 29));
    const __m256i s1 = half_signed_from_raw(rot, v_m1);
    const __m256i w0 = _mm256_add_epi16(s0, _mm256_srli_epi32(s0, 16));   // low 16 bits of each dword
    const __m256i w1 = _mm256_add_epi16(s1, _mm256_slli_epi32(s1, 16));   // high 16 bits of each dword
    return _mm256_blend_epi16(w0, w1, 0xAA);
}

// Low-NT (NT <= 2) split-half dot product: feeds `s0` and `s1` directly to `vpdpwssd` against duplicated even/odd
// activations (`s0_lo*q + s0_hi*q == (s0_lo+s0_hi)*q`), skipping the 5-op pair-sum/blend bit-exactly.
STQ_FORCEINLINE void decode8_split_s01(__m256i cw, __m256i v_mult, __m256i v_m0, __m256i v_m1, __m256i& s0, __m256i& s1) {
    const __m256i prod = _mm256_mullo_epi32(cw, v_mult);
    s0 = half_signed_from_raw(prod, v_m0);
    const __m256i rot = _mm256_or_si256(_mm256_slli_epi32(prod, 3), _mm256_srli_epi32(prod, 29));
    s1 = half_signed_from_raw(rot, v_m1);
}

// Horizontally sum 8 groups' 4-lane float accumulators: low 128-bit lane of acc[g] -> output g,
// high 128-bit lane -> output g + 8.
STQ_FORCEINLINE void reduce8_f32(const __m256 (&acc)[8], __m256& lo, __m256& hi) {
    __m256 q[2];
    for (int h = 0; h < 2; ++h) {
        const __m256* x = acc + 4 * h;
        const __m256 b01 = _mm256_add_ps(_mm256_unpacklo_ps(x[0], x[1]), _mm256_unpackhi_ps(x[0], x[1]));
        const __m256 b23 = _mm256_add_ps(_mm256_unpacklo_ps(x[2], x[3]), _mm256_unpackhi_ps(x[2], x[3]));
        const __m256 lo64 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(b01), _mm256_castps_pd(b23)));
        const __m256 hi64 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(b01), _mm256_castps_pd(b23)));
        q[h] = _mm256_add_ps(lo64, hi64);
    }
    lo = _mm256_permute2f128_ps(q[0], q[1], 0x20);   // outputs 0 .. 7
    hi = _mm256_permute2f128_ps(q[0], q[1], 0x31);   // outputs 8 .. 15
}

STQ_FORCEINLINE __m256i stq_dpwssd(__m256i acc, __m256i w, __m256i q) {
#if defined(BASALT_STQ_VNNI) && BASALT_STQ_VNNI
    return _mm256_dpwssd_avx_epi32(acc, w, q);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(w, q));
#endif
}

// NT >= 5: one decoded 2-tile quarter's weights, accumulated in two spill-free token groups (0..3 and 4..NT-1). The
// 16 YMM registers cannot hold acc[NT] beside decode8_int_i16's temporaries, so each group keeps at most 4 accumulators.
template<int NT>
STQ_FORCEINLINE void accum_quarter(const __m256i (&w_pair)[2][2], const __m256i (&qa)[8][NT], const __m256i (&qb)[8][NT],
                                   int kh, __m256 (&bsum)[NT]) {
    __m256i acc0[4];
    for (int t = 0; t < 4; ++t) acc0[t] = _mm256_setzero_si256();
    for (int dk = 0; dk < 2; ++dk) {
        const int k = 2 * kh + dk;
        for (int t = 0; t < 4; ++t) acc0[t] = stq_dpwssd(acc0[t], w_pair[dk][0], qa[k][t]);
        for (int t = 0; t < 4; ++t) acc0[t] = stq_dpwssd(acc0[t], w_pair[dk][1], qb[k][t]);
    }
    for (int t = 0; t < 4; ++t) bsum[t] = _mm256_add_ps(bsum[t], _mm256_cvtepi32_ps(acc0[t]));
    __m256i acc1[NT - 4];
    for (int t = 0; t < NT - 4; ++t) acc1[t] = _mm256_setzero_si256();
    for (int dk = 0; dk < 2; ++dk) {
        const int k = 2 * kh + dk;
        for (int t = 4; t < NT; ++t) acc1[t - 4] = stq_dpwssd(acc1[t - 4], w_pair[dk][0], qa[k][t]);
        for (int t = 4; t < NT; ++t) acc1[t - 4] = stq_dpwssd(acc1[t - 4], w_pair[dk][1], qb[k][t]);
    }
    for (int t = 4; t < NT; ++t) bsum[t] = _mm256_add_ps(bsum[t], _mm256_cvtepi32_ps(acc1[t - 4]));
}

template<int NT, int SH>
STQ_FORCEINLINE void accum_band_block(const OddTables& tb, const StqPair& p, const uint8_t* blk_base, size_t tile,
                                      size_t tile_stride, const __m256i (&qa)[8][NT], const __m256i (&qb)[8][NT],
                                      const Exl3Act* const* a, int b, __m256 (&facc)[NT][2]) {
    const uint32_t m1_raw = p.rot == 19 ? ((p.mask1 >> 16) | (p.mask1 << 16)) : p.mask1;
    const __m256i v_mult = _mm256_set1_epi32((int) p.mult);
    const __m256i v_m0 = _mm256_set1_epi32((int) (p.mask0 & 0x0fff0fffu));
    const __m256i v_m1 = _mm256_set1_epi32((int) (m1_raw & 0x0fff0fffu));
    __m256 blk[NT][8];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
    for (int g = 0; g < 8; ++g) {
        const OddChunk& ch0 = tb.c[2 * g];
        const OddChunk& ch1 = tb.c[2 * g + 1];
        const __m256i bctl0 = _mm256_load_si256((const __m256i*) ch0.bctl);
        const __m256i bshr0 = _mm256_load_si256((const __m256i*) ch0.bshr);
        const __m256i bctl1 = _mm256_load_si256((const __m256i*) ch1.bctl);
        const __m256i bshr1 = _mm256_load_si256((const __m256i*) ch1.bshr);
        const int off0 = ch0.boff, off1 = ch1.boff;
        const bool wrap = (g == 0 && (off0 < 0 || (SH == 1 && off1 < 0)));
        __m256 bsum[NT];
        for (int t = 0; t < NT; ++t) bsum[t] = _mm256_setzero_ps();
        // Split k = 0..7 into four 2-tile quarters (8 products/lane each): 8 * 15464 * 16384 = 2.027e9 < INT32_MAX.
        if constexpr (NT <= 4) {
            if (!wrap) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
                for (int kh = 0; kh < 4; ++kh) {
                    __m256i acc[NT];
                    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
                    for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
                        const uint8_t* tp = blk_base + (size_t) k * tile_stride;
                        const __m256i v0 = bcast16(tp + off0);
                        const __m256i v1 = (SH == 2) ? v0 : bcast16(tp + off1);
                        const __m256i w0 = decode8_int_i16(extract8(v0, bctl0, bshr0), v_mult, v_m0, v_m1);
                        for (int t = 0; t < NT; ++t) acc[t] = stq_dpwssd(acc[t], w0, qa[k][t]);
                        const __m256i w1 = decode8_int_i16(extract8(v1, bctl1, bshr1), v_mult, v_m0, v_m1);
                        for (int t = 0; t < NT; ++t) acc[t] = stq_dpwssd(acc[t], w1, qb[k][t]);
                    }
                    for (int t = 0; t < NT; ++t) bsum[t] = _mm256_add_ps(bsum[t], _mm256_cvtepi32_ps(acc[t]));
                }
            } else {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
                for (int kh = 0; kh < 4; ++kh) {
                    __m256i acc[NT];
                    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
                    for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
                        const uint8_t* tp = blk_base + (size_t) k * tile_stride;
                        const __m128i last = _mm_loadu_si128((const __m128i*) (tp + tile - 16));
                        const __m256i first = _mm256_broadcastsi128_si256(
                            _mm_alignr_epi8(_mm_loadu_si128((const __m128i*) tp), last, 12));
                        const __m256i v0 = off0 < 0 ? first : bcast16(tp + off0);
                        const __m256i v1 = (SH == 2) ? v0 : (off1 < 0 ? first : bcast16(tp + off1));
                        const __m256i w0 = decode8_int_i16(extract8(v0, bctl0, bshr0), v_mult, v_m0, v_m1);
                        for (int t = 0; t < NT; ++t) acc[t] = stq_dpwssd(acc[t], w0, qa[k][t]);
                        const __m256i w1 = decode8_int_i16(extract8(v1, bctl1, bshr1), v_mult, v_m0, v_m1);
                        for (int t = 0; t < NT; ++t) acc[t] = stq_dpwssd(acc[t], w1, qb[k][t]);
                    }
                    for (int t = 0; t < NT; ++t) bsum[t] = _mm256_add_ps(bsum[t], _mm256_cvtepi32_ps(acc[t]));
                }
            }
        } else {
            // NT >= 5: decode each quarter once into w_pair (no accumulators live, so decode8_int_i16 spills nothing),
            // then accumulate it in two groups of at most 4 tokens each.
            alignas(32) __m256i w_pair[2][2];
            if (!wrap) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
                for (int kh = 0; kh < 4; ++kh) {
                    for (int dk = 0; dk < 2; ++dk) {
                        const int k = 2 * kh + dk;
                        const uint8_t* tp = blk_base + (size_t) k * tile_stride;
                        const __m256i v0 = bcast16(tp + off0);
                        const __m256i v1 = (SH == 2) ? v0 : bcast16(tp + off1);
                        w_pair[dk][0] = decode8_int_i16(extract8(v0, bctl0, bshr0), v_mult, v_m0, v_m1);
                        w_pair[dk][1] = decode8_int_i16(extract8(v1, bctl1, bshr1), v_mult, v_m0, v_m1);
                    }
                    accum_quarter<NT>(w_pair, qa, qb, kh, bsum);
                }
            } else {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
                for (int kh = 0; kh < 4; ++kh) {
                    for (int dk = 0; dk < 2; ++dk) {
                        const int k = 2 * kh + dk;
                        const uint8_t* tp = blk_base + (size_t) k * tile_stride;
                        const __m128i last = _mm_loadu_si128((const __m128i*) (tp + tile - 16));
                        const __m256i first = _mm256_broadcastsi128_si256(
                            _mm_alignr_epi8(_mm_loadu_si128((const __m128i*) tp), last, 12));
                        const __m256i v0 = off0 < 0 ? first : bcast16(tp + off0);
                        const __m256i v1 = (SH == 2) ? v0 : (off1 < 0 ? first : bcast16(tp + off1));
                        w_pair[dk][0] = decode8_int_i16(extract8(v0, bctl0, bshr0), v_mult, v_m0, v_m1);
                        w_pair[dk][1] = decode8_int_i16(extract8(v1, bctl1, bshr1), v_mult, v_m0, v_m1);
                    }
                    accum_quarter<NT>(w_pair, qa, qb, kh, bsum);
                }
            }
        }
        for (int t = 0; t < NT; ++t) blk[t][g] = bsum[t];
    }
    for (int t = 0; t < NT; ++t) {
        __m256 s0, s1;
        reduce8_f32(blk[t], s0, s1);
        const __m256 d = _mm256_set1_ps(a[t]->d[b] * kInvBlockScale);
        facc[t][0] = _mm256_fmadd_ps(s0, d, facc[t][0]);
        facc[t][1] = _mm256_fmadd_ps(s1, d, facc[t][1]);
    }
}

template<int NT, int SH>
STQ_FORCEINLINE void accum_band_block_split(const OddTables& tb, const StqPair& p, const uint8_t* blk_base, size_t tile,
                                            size_t tile_stride, const __m256i (&qa0)[8][NT], const __m256i (&qa1)[8][NT],
                                            const __m256i (&qb0)[8][NT], const __m256i (&qb1)[8][NT],
                                            const Exl3Act* const* a, int b, __m256 (&facc)[NT][2]) {
    const uint32_t m1_raw = p.rot == 19 ? ((p.mask1 >> 16) | (p.mask1 << 16)) : p.mask1;
    const __m256i v_mult = _mm256_set1_epi32((int) p.mult);
    const __m256i v_m0 = _mm256_set1_epi32((int) (p.mask0 & 0x0fff0fffu));
    const __m256i v_m1 = _mm256_set1_epi32((int) (m1_raw & 0x0fff0fffu));
    __m256 blk[NT][8];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
    for (int g = 0; g < 8; ++g) {
        const OddChunk& ch0 = tb.c[2 * g];
        const OddChunk& ch1 = tb.c[2 * g + 1];
        const __m256i bctl0 = _mm256_load_si256((const __m256i*) ch0.bctl);
        const __m256i bshr0 = _mm256_load_si256((const __m256i*) ch0.bshr);
        const __m256i bctl1 = _mm256_load_si256((const __m256i*) ch1.bctl);
        const __m256i bshr1 = _mm256_load_si256((const __m256i*) ch1.bshr);
        const int off0 = ch0.boff, off1 = ch1.boff;
        const bool wrap = (g == 0 && (off0 < 0 || (SH == 1 && off1 < 0)));
        for (int t = 0; t < NT; ++t) blk[t][g] = _mm256_setzero_ps();
        if (!wrap) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
            for (int kh = 0; kh < 4; ++kh) {
                if constexpr (NT == 1) {
                    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
                    for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
                        const uint8_t* tp = blk_base + (size_t) k * tile_stride;
                        const __m256i v0 = bcast16(tp + off0);
                        const __m256i v1 = (SH == 2) ? v0 : bcast16(tp + off1);
                        __m256i s0, s1;
                        decode8_split_s01(extract8(v0, bctl0, bshr0), v_mult, v_m0, v_m1, s0, s1);
                        acc0 = stq_dpwssd(acc0, s0, qa0[k][0]);
                        acc1 = stq_dpwssd(acc1, s1, qa1[k][0]);
                        decode8_split_s01(extract8(v1, bctl1, bshr1), v_mult, v_m0, v_m1, s0, s1);
                        acc0 = stq_dpwssd(acc0, s0, qb0[k][0]);
                        acc1 = stq_dpwssd(acc1, s1, qb1[k][0]);
                    }
                    blk[0][g] = _mm256_add_ps(blk[0][g], _mm256_cvtepi32_ps(_mm256_add_epi32(acc0, acc1)));
                } else {
                    __m256i acc[NT];
                    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
                    for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
                        const uint8_t* tp = blk_base + (size_t) k * tile_stride;
                        const __m256i v0 = bcast16(tp + off0);
                        const __m256i v1 = (SH == 2) ? v0 : bcast16(tp + off1);
                        __m256i s0, s1;
                        decode8_split_s01(extract8(v0, bctl0, bshr0), v_mult, v_m0, v_m1, s0, s1);
                        for (int t = 0; t < NT; ++t) {
                            acc[t] = stq_dpwssd(acc[t], s0, qa0[k][t]);
                            acc[t] = stq_dpwssd(acc[t], s1, qa1[k][t]);
                        }
                        decode8_split_s01(extract8(v1, bctl1, bshr1), v_mult, v_m0, v_m1, s0, s1);
                        for (int t = 0; t < NT; ++t) {
                            acc[t] = stq_dpwssd(acc[t], s0, qb0[k][t]);
                            acc[t] = stq_dpwssd(acc[t], s1, qb1[k][t]);
                        }
                    }
                    for (int t = 0; t < NT; ++t) blk[t][g] = _mm256_add_ps(blk[t][g], _mm256_cvtepi32_ps(acc[t]));
                }
            }
        } else {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
            for (int kh = 0; kh < 4; ++kh) {
                __m256i acc[NT];
                for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
                for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
                    const uint8_t* tp = blk_base + (size_t) k * tile_stride;
                    const __m128i last = _mm_loadu_si128((const __m128i*) (tp + tile - 16));
                    const __m256i first = _mm256_broadcastsi128_si256(
                        _mm_alignr_epi8(_mm_loadu_si128((const __m128i*) tp), last, 12));
                    const __m256i v0 = off0 < 0 ? first : bcast16(tp + off0);
                    const __m256i v1 = (SH == 2) ? v0 : (off1 < 0 ? first : bcast16(tp + off1));
                    __m256i s0, s1;
                    decode8_split_s01(extract8(v0, bctl0, bshr0), v_mult, v_m0, v_m1, s0, s1);
                    for (int t = 0; t < NT; ++t) {
                        acc[t] = stq_dpwssd(acc[t], s0, qa0[k][t]);
                        acc[t] = stq_dpwssd(acc[t], s1, qa1[k][t]);
                    }
                    decode8_split_s01(extract8(v1, bctl1, bshr1), v_mult, v_m0, v_m1, s0, s1);
                    for (int t = 0; t < NT; ++t) {
                        acc[t] = stq_dpwssd(acc[t], s0, qb0[k][t]);
                        acc[t] = stq_dpwssd(acc[t], s1, qb1[k][t]);
                    }
                }
                for (int t = 0; t < NT; ++t) blk[t][g] = _mm256_add_ps(blk[t][g], _mm256_cvtepi32_ps(acc[t]));
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m256 s0, s1;
        reduce8_f32(blk[t], s0, s1);
        const __m256 d = _mm256_set1_ps(a[t]->d[b] * kInvBlockScale);
        facc[t][0] = _mm256_fmadd_ps(s0, d, facc[t][0]);
        facc[t][1] = _mm256_fmadd_ps(s1, d, facc[t][1]);
    }
}

template<int NT>
STQ_FORCEINLINE void prep_block_q(const Exl3Act* const* a, int b, __m256i (&qa)[8][NT], __m256i (&qb)[8][NT]) {
    for (int k = 0; k < 8; ++k) {
        const int base_i = 16 * (8 * b + k);
        for (int t = 0; t < NT; ++t) {
            const __m256i q15 = _mm256_loadu_si256((const __m256i*) (a[t]->qi + base_i));
            const __m128i lo = _mm256_castsi256_si128(q15);
            const __m128i hi = _mm256_extracti128_si256(q15, 1);
            qa[k][t] = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(lo, hi));
            qb[k][t] = _mm256_broadcastsi128_si256(_mm_unpackhi_epi64(lo, hi));
        }
    }
}

template<int NT>
STQ_FORCEINLINE void prep_block_q_split(const Exl3Act* const* a, int b, __m256i (&qa0)[8][NT], __m256i (&qa1)[8][NT],
                                        __m256i (&qb0)[8][NT], __m256i (&qb1)[8][NT]) {
    for (int k = 0; k < 8; ++k) {
        const int base_i = 16 * (8 * b + k);
        for (int t = 0; t < NT; ++t) {
            const __m256i q15 = _mm256_loadu_si256((const __m256i*) (a[t]->qi + base_i));
            const __m128i lo = _mm256_castsi256_si128(q15);
            const __m128i hi = _mm256_extracti128_si256(q15, 1);
            const __m256i qa = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(lo, hi));
            const __m256i qb = _mm256_broadcastsi128_si256(_mm_unpackhi_epi64(lo, hi));
            qa0[k][t] = _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(qa, 0xA0), 0xA0);
            qa1[k][t] = _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(qa, 0xF5), 0xF5);
            qb0[k][t] = _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(qb, 0xA0), 0xA0);
            qb1[k][t] = _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(qb, 0xF5), 0xF5);
        }
    }
}

template<int NT, int SH>
void stq_rows_nt(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, float* const* out, int r0, int r1) {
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
        __m256 facc[kMaxGroupBands][NT][2];
        const uint8_t* band_base[kMaxGroupBands];
        for (int j = 0; j < n_bands; ++j) {
            const int bd = band + j;
            band_base[j] = w + (size_t) ((bd / 2) * it) * tile_stride + (size_t) (bd % 2) * tile;
            for (int t = 0; t < NT; ++t) facc[j][t][0] = facc[j][t][1] = _mm256_setzero_ps();
        }
        for (int b = 0; b < it / 8; ++b) {
            const size_t blk_off = (size_t) (8 * b) * tile_stride;
            if constexpr (NT <= 3) {
                __m256i qa0[8][NT], qa1[8][NT], qb0[8][NT], qb1[8][NT];
                prep_block_q_split<NT>(a, b, qa0, qa1, qb0, qb1);
                for (int j = 0; j < n_bands; ++j)
                    accum_band_block_split<NT, SH>(tb, p, band_base[j] + blk_off, tile, tile_stride, qa0, qa1, qb0, qb1,
                                                   a, b, facc[j]);
            } else {
                __m256i qa[8][NT], qb[8][NT];
                prep_block_q<NT>(a, b, qa, qb);
                for (int j = 0; j < n_bands; ++j)
                    accum_band_block<NT, SH>(tb, p, band_base[j] + blk_off, tile, tile_stride, qa, qb, a, b, facc[j]);
            }
        }
        for (int j = 0; j < n_bands; ++j)
            for (int t = 0; t < NT; ++t) {
                _mm256_storeu_ps(out[t] + 16 * (band + j), facc[j][t][0]);
                _mm256_storeu_ps(out[t] + 16 * (band + j) + 8, facc[j][t][1]);
            }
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

#if defined(BASALT_STQ_VNNI) && BASALT_STQ_VNNI
void stq_rows_avx2_vnni(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0,
                        int r1) {
#else
void stq_rows_avx2(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0,
                   int r1) {
#endif
    const int sh = odd_tables(n).share;
    if (sh == 2) stq_rows_sh<2>(n, w, n_in, a, nt, out, r0, r1);
    else stq_rows_sh<1>(n, w, n_in, a, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu::exl3_detail
