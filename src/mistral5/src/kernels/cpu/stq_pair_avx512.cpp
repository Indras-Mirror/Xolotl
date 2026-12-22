// src/kernels/cpu/stq_pair_avx512.cpp - the STQ-Trellis (PAIR1) rows on AVX-512 (F + BW + VL + VNNI + VBMI).
// See include/basalt/kernels/cpu/exl3_cpu.hpp for the format and stq_pair_avx2.cpp for the pure-integer arithmetic.
// Compiled for AVX-512 only and reached behind cpu_avx512_ok(), so nothing here can fault on an older CPU.
//
// 512-bit ZMM pure-integer + AVX-512 VNNI path (bit-exact with stq_pair_avx2.cpp and stq_pair_avx2_vnni.cpp):
// 1. Both chunks (ch0 in low 256-bit lane, ch1 in high 256-bit lane) of output group g / g + 8 are extracted
//    together into a single 512-bit ZMM register (16 odd codewords, 32 weights per tile).
// 2. Pure-integer exact FP16 halfSum decode (`half_signed_i16_512`) using `vpsubusw` + mask-negate (`vpmovw2m` +
//    `vpsubw {k}`), native `vprold` (`_mm512_rol_epi32`) for the PAIR1 rotation, and `vmovdqu16 {k}` blend:
//    0 KiB LUT, 0 vcvtph2ps, 0 vpgatherdd, 0 stack scatter.
// 3. Single 512-bit `_mm512_dpwssd_epi32` (`vpdpwssd zmm`) per token accumulates all 16 pairs (32 MACs/instr);
//    splitting k = 0..7 into four 2-tile quarters keeps every int32 lane strictly overflow-free even after folding
//    low + high 256-bit halves (`max |acc| = 8 * 15464 * 16384 = 2.027e9 < INT32_MAX`), guaranteeing bit-exact
//    equivalence with AVX2 / AVX-VNNI.
// 4. Pair-major band-group hoisting (up to 4 band-pairs = 128 output rows per `prep_block_q512`) amortizes
//    activation packing across 128 rows and keeps the inner decode loop compact in L1i / uop-cache.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"

#include <cstdlib>
#include <cstring>
#include <immintrin.h>

namespace basalt::kernels::cpu::exl3_detail {
namespace {

#define STQ512_FORCEINLINE BASALT_FORCEINLINE

struct OddGroup512 {
    alignas(64) uint8_t bctl[64];
    alignas(64) uint32_t bshr[16];
    int boff0;
    int boff1;
};

struct OddTables512 {
    OddGroup512 g[8];
    int share;   // 2: one 16-byte load serves both chunks of a group (n <= 40); 1: one load per chunk
};

// Reorder each chunk's 8 pairs so low 128-bit lane holds output g (inputs {0,1,2,3,8,9,10,11} for ch0,
// {4,5,6,7,12,13,14,15} for ch1) and high 128-bit lane holds output g + 8 with the identical input order.
constexpr int kLanePair512[8] = {0, 4, 1, 5, 2, 6, 3, 7};

inline OddTables512 make_odd_tables512(int n) {
    OddTables512 t{};
    const int bytes = 2 * n;
    const auto step_end = [&](int s) { return ((s + 1) * n) >> 4; };
    int pos[16][8][3], lo[16], hi[16];
    uint8_t ch_bctl[16][32];
    uint32_t ch_bshr[16][8];
    int ch_boff[16];
    for (int u = 0; u < 16; ++u) {
        lo[u] = 1 << 30;
        hi[u] = -1;
        for (int m = 0; m < 8; ++m) {
            const int r = kLanePair512[m];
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
            ch_bshr[u][m] = (uint32_t) (8 - off);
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
            ch_boff[u] = boff;
            for (int m = 0; m < 8; ++m)
                for (int j = 0; j < 4; ++j)
                    ch_bctl[u][4 * m + j] = (uint8_t) (j < 3 && pos[u][m][j] >= 0 ? pos[u][m][j] - at : 0x80);
        }
        return true;
    };
    t.share = 2;
    for (;; t.share /= 2) {
        bool ok = true;
        for (int u = 0; u < 16; u += t.share) ok = ok && place(u, t.share, false);
        if (ok) break;
        if (t.share == 1) {
            basalt::log::error("basalt", "stq pair avx512 tables: no window fits rate n=%d", n);
            std::abort();
        }
    }
    for (int u = 0; u < 16; u += t.share) place(u, t.share, true);
    for (int g = 0; g < 8; ++g) {
        std::memcpy(t.g[g].bctl, ch_bctl[2 * g], 32);
        std::memcpy(t.g[g].bctl + 32, ch_bctl[2 * g + 1], 32);
        std::memcpy(t.g[g].bshr, ch_bshr[2 * g], 8 * sizeof(uint32_t));
        std::memcpy(t.g[g].bshr + 8, ch_bshr[2 * g + 1], 8 * sizeof(uint32_t));
        t.g[g].boff0 = ch_boff[2 * g];
        t.g[g].boff1 = ch_boff[2 * g + 1];
    }
    return t;
}

inline const OddTables512& odd_tables512(int n) {
    struct All {
        OddTables512 t[65];
        All() {
            for (int r = kStqPairMinN; r <= kStqPairMaxN; r += 2) t[r] = make_odd_tables512(r);
        }
    };
    static const All all;
    return all.t[n];
}

constexpr float kInvBlockScale512 = 1.0f / 4096.0f;   // 1 / 4096 (q15 pre-quantized in stq_prep)

STQ512_FORCEINLINE __m512i extract16_512(__m512i v, __m512i bctl, __m512i bshr) {
    return _mm512_and_si512(_mm512_srlv_epi32(_mm512_shuffle_epi8(v, bctl), bshr), _mm512_set1_epi32(0xffff));
}

// Exact pure-integer decode of 32 FP16 halves from `raw` masked by `mask_abs = mask & 0x0fff0fff`.
// Every PAIR1 mask (n = 24..64) has sign bit 15 = 1 and exponent bits 14..12 = 0 in both halves, so `x = raw & mask_abs`
// equals 1024*e + m (e in 0..3, m in 0..1023) in a single vpandd, and bit 15 of `raw` equals bit 15 of `raw & mask`.
// Chained saturation: u = x + max(x - 2048, 0); mag = u + max(u - 4096, 0) yields exact {m, 1024+m, 2048+2m, 4096+4m}
// <= 8188 in 6 ZMM instructions (down from 9), negated wherever bit 15 of `raw` is set (`-0 == 0` matches `vpsignw`).
STQ512_FORCEINLINE __m512i half_signed_from_raw_512(__m512i raw, __m512i mask_abs) {
    const __m512i x = _mm512_and_si512(raw, mask_abs);
    const __m512i u = _mm512_add_epi16(x, _mm512_subs_epu16(x, _mm512_set1_epi16(2048)));
    const __m512i mag = _mm512_add_epi16(u, _mm512_subs_epu16(u, _mm512_set1_epi16(4096)));
    const __mmask32 neg = _mm512_movepi16_mask(raw);
    return _mm512_mask_sub_epi16(mag, neg, _mm512_setzero_si512(), mag);
}

// Pure-integer decode of 16 PAIR1 codewords into 16 packed `(int16_t w0, int16_t w1)` pairs scaled by 4096 (exact).
// All 21 PAIR1 rates have rot in {3, 19}; pre-swapping `mask1`'s 16-bit halves for rot == 19 collapses all rates to
// a single `vprold(..., 3)` because both 16-bit halves are summed commutatively.
STQ512_FORCEINLINE __m512i decode16_int_i16_512(__m512i cw, __m512i v_mult, __m512i v_m0, __m512i v_m1) {
    const __m512i prod = _mm512_mullo_epi32(cw, v_mult);
    const __m512i s0 = half_signed_from_raw_512(prod, v_m0);
    const __m512i rot = _mm512_rol_epi32(prod, 3);
    const __m512i s1 = half_signed_from_raw_512(rot, v_m1);
    const __m512i w0 = _mm512_add_epi16(s0, _mm512_srli_epi32(s0, 16));   // low 16 bits of each dword
    const __m512i w1 = _mm512_add_epi16(s1, _mm512_slli_epi32(s1, 16));   // high 16 bits of each dword
    return _mm512_mask_mov_epi16(w0, (__mmask32) 0xAAAAAAAAu, w1);
}

// Low-NT (NT <= 3) split-half decode: feeds `s0` and `s1` directly to `vpdpwssd` against duplicated even/odd
// activations (`s0_lo*q + s0_hi*q == (s0_lo+s0_hi)*q`), skipping the 5-op pair-sum/blend bit-exactly.
STQ512_FORCEINLINE void decode16_split_s01_512(__m512i cw, __m512i v_mult, __m512i v_m0, __m512i v_m1, __m512i& s0,
                                               __m512i& s1) {
    const __m512i prod = _mm512_mullo_epi32(cw, v_mult);
    s0 = half_signed_from_raw_512(prod, v_m0);
    const __m512i rot = _mm512_rol_epi32(prod, 3);
    s1 = half_signed_from_raw_512(rot, v_m1);
}

STQ512_FORCEINLINE __m512i stq_dpwssd_512(__m512i acc, __m512i w, __m512i q) {
#if defined(__AVX512VNNI__)
    return _mm512_dpwssd_epi32(acc, w, q);
#else
    return _mm512_add_epi32(acc, _mm512_madd_epi16(w, q));
#endif
}

STQ512_FORCEINLINE void reduce8_f32_512(const __m256 (&acc)[8], __m256& lo, __m256& hi) {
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

template<int SH>
STQ512_FORCEINLINE __m512i load_pair_v512(const uint8_t* tp, size_t tile, int off0, int off1, bool wrap) {
    if constexpr (SH == 2) {
        __m128i raw0;
        if (wrap) {
            const __m128i last = _mm_loadu_si128((const __m128i*) (tp + tile - 16));
            raw0 = _mm_alignr_epi8(_mm_loadu_si128((const __m128i*) tp), last, 12);
        } else {
            raw0 = _mm_loadu_si128((const __m128i*) (tp + off0));
        }
        return _mm512_broadcast_i32x4(raw0);
    } else {
        __m128i raw0, raw1;
        if (wrap) {
            const __m128i last = _mm_loadu_si128((const __m128i*) (tp + tile - 16));
            const __m128i first = _mm_alignr_epi8(_mm_loadu_si128((const __m128i*) tp), last, 12);
            raw0 = off0 < 0 ? first : _mm_loadu_si128((const __m128i*) (tp + off0));
            raw1 = off1 < 0 ? first : _mm_loadu_si128((const __m128i*) (tp + off1));
        } else {
            raw0 = _mm_loadu_si128((const __m128i*) (tp + off0));
            raw1 = _mm_loadu_si128((const __m128i*) (tp + off1));
        }
        return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_broadcastsi128_si256(raw0)),
                                  _mm256_broadcastsi128_si256(raw1), 1);
    }
}

template<int NT, int SH>
STQ512_FORCEINLINE void accum_band_block512(const OddTables512& tb, const StqPair& p, const uint8_t* blk_base,
                                            size_t tile, size_t tile_stride, const __m512i (&q512)[8][NT],
                                            const Exl3Act* const* a, int b, __m256 (&facc)[NT][2]) {
    const uint32_t m1_raw = p.rot == 19 ? ((p.mask1 >> 16) | (p.mask1 << 16)) : p.mask1;
    const __m512i v_mult = _mm512_set1_epi32((int) p.mult);
    const __m512i v_m0 = _mm512_set1_epi32((int) (p.mask0 & 0x0fff0fffu));
    const __m512i v_m1 = _mm512_set1_epi32((int) (m1_raw & 0x0fff0fffu));
    __m256 blk[NT][8];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
    for (int g = 0; g < 8; ++g) {
        const OddGroup512& gr = tb.g[g];
        const __m512i bctl = _mm512_load_si512((const __m512i*) gr.bctl);
        const __m512i bshr = _mm512_load_si512((const __m512i*) gr.bshr);
        const int off0 = gr.boff0, off1 = gr.boff1;
        const bool wrap = (g == 0 && (off0 < 0 || (SH == 1 && off1 < 0)));
        __m256 bsum[NT];
        for (int t = 0; t < NT; ++t) bsum[t] = _mm256_setzero_ps();
        // Split k = 0..7 into four 2-tile quarters: folding low+high 256-bit lanes gives 8 products/lane
        // (max |sum| = 8 * 15464 * 16384 = 2.027e9 < INT32_MAX, bit-exact with AVX2 / AVX-VNNI / scalar).
        if (!wrap) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
            for (int kh = 0; kh < 4; ++kh) {
                __m512i acc[NT];
                for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
                for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
                    const uint8_t* tp = blk_base + (size_t) k * tile_stride;
                    const __m512i v = load_pair_v512<SH>(tp, tile, off0, off1, false);
                    const __m512i w = decode16_int_i16_512(extract16_512(v, bctl, bshr), v_mult, v_m0, v_m1);
                    for (int t = 0; t < NT; ++t) acc[t] = stq_dpwssd_512(acc[t], w, q512[k][t]);
                }
                for (int t = 0; t < NT; ++t) {
                    const __m256i sum256 =
                        _mm256_add_epi32(_mm512_castsi512_si256(acc[t]), _mm512_extracti64x4_epi64(acc[t], 1));
                    bsum[t] = _mm256_add_ps(bsum[t], _mm256_cvtepi32_ps(sum256));
                }
            }
        } else {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
            for (int kh = 0; kh < 4; ++kh) {
                __m512i acc[NT];
                for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
                for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
                    const uint8_t* tp = blk_base + (size_t) k * tile_stride;
                    const __m512i v = load_pair_v512<SH>(tp, tile, off0, off1, true);
                    const __m512i w = decode16_int_i16_512(extract16_512(v, bctl, bshr), v_mult, v_m0, v_m1);
                    for (int t = 0; t < NT; ++t) acc[t] = stq_dpwssd_512(acc[t], w, q512[k][t]);
                }
                for (int t = 0; t < NT; ++t) {
                    const __m256i sum256 =
                        _mm256_add_epi32(_mm512_castsi512_si256(acc[t]), _mm512_extracti64x4_epi64(acc[t], 1));
                    bsum[t] = _mm256_add_ps(bsum[t], _mm256_cvtepi32_ps(sum256));
                }
            }
        }
        for (int t = 0; t < NT; ++t) blk[t][g] = bsum[t];
    }
    for (int t = 0; t < NT; ++t) {
        __m256 s0, s1;
        reduce8_f32_512(blk[t], s0, s1);
        const __m256 d = _mm256_set1_ps(a[t]->d[b] * kInvBlockScale512);
        facc[t][0] = _mm256_fmadd_ps(s0, d, facc[t][0]);
        facc[t][1] = _mm256_fmadd_ps(s1, d, facc[t][1]);
    }
}

template<int NT, int SH>
STQ512_FORCEINLINE void accum_band_block512_split(const OddTables512& tb, const StqPair& p, const uint8_t* blk_base,
                                                  size_t tile, size_t tile_stride, const __m512i (&q512_0)[8][NT],
                                                  const __m512i (&q512_1)[8][NT], const Exl3Act* const* a, int b,
                                                  __m256 (&facc)[NT][2]) {
    const uint32_t m1_raw = p.rot == 19 ? ((p.mask1 >> 16) | (p.mask1 << 16)) : p.mask1;
    const __m512i v_mult = _mm512_set1_epi32((int) p.mult);
    const __m512i v_m0 = _mm512_set1_epi32((int) (p.mask0 & 0x0fff0fffu));
    const __m512i v_m1 = _mm512_set1_epi32((int) (m1_raw & 0x0fff0fffu));
    __m256 blk[NT][8];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
    for (int g = 0; g < 8; ++g) {
        const OddGroup512& gr = tb.g[g];
        const __m512i bctl = _mm512_load_si512((const __m512i*) gr.bctl);
        const __m512i bshr = _mm512_load_si512((const __m512i*) gr.bshr);
        const int off0 = gr.boff0, off1 = gr.boff1;
        const bool wrap = (g == 0 && (off0 < 0 || (SH == 1 && off1 < 0)));
        for (int t = 0; t < NT; ++t) blk[t][g] = _mm256_setzero_ps();
        if (!wrap) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
            for (int kh = 0; kh < 4; ++kh) {
                if constexpr (NT == 1) {
                    __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
                    for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
                        const uint8_t* tp = blk_base + (size_t) k * tile_stride;
                        const __m512i v = load_pair_v512<SH>(tp, tile, off0, off1, false);
                        __m512i s0, s1;
                        decode16_split_s01_512(extract16_512(v, bctl, bshr), v_mult, v_m0, v_m1, s0, s1);
                        acc0 = stq_dpwssd_512(acc0, s0, q512_0[k][0]);
                        acc1 = stq_dpwssd_512(acc1, s1, q512_1[k][0]);
                    }
                    const __m512i acc = _mm512_add_epi32(acc0, acc1);
                    const __m256i sum256 =
                        _mm256_add_epi32(_mm512_castsi512_si256(acc), _mm512_extracti64x4_epi64(acc, 1));
                    blk[0][g] = _mm256_add_ps(blk[0][g], _mm256_cvtepi32_ps(sum256));
                } else {
                    __m512i acc[NT];
                    for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
                    for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
                        const uint8_t* tp = blk_base + (size_t) k * tile_stride;
                        const __m512i v = load_pair_v512<SH>(tp, tile, off0, off1, false);
                        __m512i s0, s1;
                        decode16_split_s01_512(extract16_512(v, bctl, bshr), v_mult, v_m0, v_m1, s0, s1);
                        for (int t = 0; t < NT; ++t) {
                            acc[t] = stq_dpwssd_512(acc[t], s0, q512_0[k][t]);
                            acc[t] = stq_dpwssd_512(acc[t], s1, q512_1[k][t]);
                        }
                    }
                    for (int t = 0; t < NT; ++t) {
                        const __m256i sum256 =
                            _mm256_add_epi32(_mm512_castsi512_si256(acc[t]), _mm512_extracti64x4_epi64(acc[t], 1));
                        blk[t][g] = _mm256_add_ps(blk[t][g], _mm256_cvtepi32_ps(sum256));
                    }
                }
            }
        } else {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
            for (int kh = 0; kh < 4; ++kh) {
                __m512i acc[NT];
                for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
                for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
                    const uint8_t* tp = blk_base + (size_t) k * tile_stride;
                    const __m512i v = load_pair_v512<SH>(tp, tile, off0, off1, true);
                    __m512i s0, s1;
                    decode16_split_s01_512(extract16_512(v, bctl, bshr), v_mult, v_m0, v_m1, s0, s1);
                    for (int t = 0; t < NT; ++t) {
                        acc[t] = stq_dpwssd_512(acc[t], s0, q512_0[k][t]);
                        acc[t] = stq_dpwssd_512(acc[t], s1, q512_1[k][t]);
                    }
                }
                for (int t = 0; t < NT; ++t) {
                    const __m256i sum256 =
                        _mm256_add_epi32(_mm512_castsi512_si256(acc[t]), _mm512_extracti64x4_epi64(acc[t], 1));
                    blk[t][g] = _mm256_add_ps(blk[t][g], _mm256_cvtepi32_ps(sum256));
                }
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m256 s0, s1;
        reduce8_f32_512(blk[t], s0, s1);
        const __m256 d = _mm256_set1_ps(a[t]->d[b] * kInvBlockScale512);
        facc[t][0] = _mm256_fmadd_ps(s0, d, facc[t][0]);
        facc[t][1] = _mm256_fmadd_ps(s1, d, facc[t][1]);
    }
}

template<int NT>
STQ512_FORCEINLINE void prep_block_q512(const Exl3Act* const* a, int b, __m512i (&q512)[8][NT]) {
    for (int k = 0; k < 8; ++k) {
        const int base_i = 16 * (8 * b + k);
        for (int t = 0; t < NT; ++t) {
            const __m256i q15 = _mm256_loadu_si256((const __m256i*) (a[t]->qi + base_i));
            const __m128i lo = _mm256_castsi256_si128(q15);
            const __m128i hi = _mm256_extracti128_si256(q15, 1);
            const __m256i qa = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(lo, hi));
            const __m256i qb = _mm256_broadcastsi128_si256(_mm_unpackhi_epi64(lo, hi));
            q512[k][t] = _mm512_inserti64x4(_mm512_castsi256_si512(qa), qb, 1);
        }
    }
}

template<int NT>
STQ512_FORCEINLINE void prep_block_q512_split(const Exl3Act* const* a, int b, __m512i (&q512_0)[8][NT],
                                              __m512i (&q512_1)[8][NT]) {
    for (int k = 0; k < 8; ++k) {
        const int base_i = 16 * (8 * b + k);
        for (int t = 0; t < NT; ++t) {
            const __m256i q15 = _mm256_loadu_si256((const __m256i*) (a[t]->qi + base_i));
            const __m128i lo = _mm256_castsi256_si128(q15);
            const __m128i hi = _mm256_extracti128_si256(q15, 1);
            const __m256i qa = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(lo, hi));
            const __m256i qb = _mm256_broadcastsi128_si256(_mm_unpackhi_epi64(lo, hi));
            const __m256i qa0 = _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(qa, 0xA0), 0xA0);
            const __m256i qa1 = _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(qa, 0xF5), 0xF5);
            const __m256i qb0 = _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(qb, 0xA0), 0xA0);
            const __m256i qb1 = _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(qb, 0xF5), 0xF5);
            q512_0[k][t] = _mm512_inserti64x4(_mm512_castsi256_si512(qa0), qb0, 1);
            q512_1[k][t] = _mm512_inserti64x4(_mm512_castsi256_si512(qa1), qb1, 1);
        }
    }
}

template<int NT, int SH>
void stq_rows_nt512(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, float* const* out, int r0, int r1) {
    const OddTables512& tb = odd_tables512(n);
    const StqPair& p = stq_pair_row(n);
    const int it = n_in / 16;
    const size_t tile = (size_t) 2 * n;
    const size_t tile_stride = (size_t) 4 * n;   // pair-major: 2 tiles per (pair, kt)
    const int band0 = r0 / 16, band1 = r1 / 16;
    constexpr int kMaxGroupBands = 8;   // up to 4 pair-major band-pairs = 128 output rows per prep_block_q512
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
                __m512i q512_0[8][NT], q512_1[8][NT];
                prep_block_q512_split<NT>(a, b, q512_0, q512_1);
                for (int j = 0; j < n_bands; ++j)
                    accum_band_block512_split<NT, SH>(tb, p, band_base[j] + blk_off, tile, tile_stride, q512_0, q512_1,
                                                      a, b, facc[j]);
            } else {
                __m512i q512[8][NT];
                prep_block_q512<NT>(a, b, q512);
                for (int j = 0; j < n_bands; ++j)
                    accum_band_block512<NT, SH>(tb, p, band_base[j] + blk_off, tile, tile_stride, q512, a, b, facc[j]);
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
void stq_rows_sh512(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0,
                    int r1) {
    switch (nt) {
        case 1: stq_rows_nt512<1, SH>(n, w, n_in, a, out, r0, r1); break;
        case 2: stq_rows_nt512<2, SH>(n, w, n_in, a, out, r0, r1); break;
        case 3: stq_rows_nt512<3, SH>(n, w, n_in, a, out, r0, r1); break;
        case 4: stq_rows_nt512<4, SH>(n, w, n_in, a, out, r0, r1); break;
        case 5: stq_rows_nt512<5, SH>(n, w, n_in, a, out, r0, r1); break;
        case 6: stq_rows_nt512<6, SH>(n, w, n_in, a, out, r0, r1); break;
        case 7: stq_rows_nt512<7, SH>(n, w, n_in, a, out, r0, r1); break;
        default: stq_rows_nt512<8, SH>(n, w, n_in, a, out, r0, r1); break;
    }
}

}  // namespace

void stq_rows_avx512(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0,
                     int r1) {
    const int sh = odd_tables512(n).share;
    if (sh == 2) stq_rows_sh512<2>(n, w, n_in, a, nt, out, r0, r1);
    else stq_rows_sh512<1>(n, w, n_in, a, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu::exl3_detail
