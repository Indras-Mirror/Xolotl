// src/kernels/cpu/exl3_avx512.cpp - the EXL3 rows on AVX-512 (F + BW + VL + DQ).  See exl3_cpu.hpp for the format
// and exl3_avx2.cpp for the table math; this widens the trellis state decode and dot product to 512 bits (16 states
// per register instead of 8), computing the exact same integers and float chain as the AVX2 and scalar kernels.
// Compiled for AVX-512 only and reached behind cpu_avx512_ok(), so nothing here can fault on an older CPU.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"

#include <cstdlib>
#include <immintrin.h>

namespace basalt::kernels::cpu::exl3_detail {
namespace {

#include "exl3_avx512_tables.hpp"

inline __m512i weights16(__m512i st) {
    const __m512i x = _mm512_mullo_epi32(st, _mm512_set1_epi32((int) kExl3Mul1));
    const __m512i s16 = _mm512_maddubs_epi16(x, _mm512_set1_epi8(1));
    return _mm512_madd_epi16(s16, _mm512_set1_epi16(1));
}

inline __m256i fold512(__m512i v) {
    return _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
}

inline void reduce8(const __m256i (&acc)[8], __m256i& lo, __m256i& hi) {
    __m256i q[2];
    for (int h = 0; h < 2; ++h) {
        const __m256i* x = acc + 4 * h;
        const __m256i b01 = _mm256_add_epi32(_mm256_unpacklo_epi32(x[0], x[1]), _mm256_unpackhi_epi32(x[0], x[1]));
        const __m256i b23 = _mm256_add_epi32(_mm256_unpacklo_epi32(x[2], x[3]), _mm256_unpackhi_epi32(x[2], x[3]));
        q[h] = _mm256_add_epi32(_mm256_unpacklo_epi64(b01, b23), _mm256_unpackhi_epi64(b01, b23));
    }
    lo = _mm256_permute2x128_si256(q[0], q[1], 0x20);
    hi = _mm256_permute2x128_si256(q[0], q[1], 0x31);
}

template<int NT, int SH>
void rows_nt_512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, float* const* out, int r0, int r1) {
    const Tables512& tb = tables512(k2);
    const int kt_n = n_in / 16;
    const size_t tile = (size_t) 16 * k2;
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint8_t* wb = w + (size_t) band * kt_n * tile;
        __m256 facc[NT][2];
        for (int t = 0; t < NT; ++t) facc[t][0] = facc[t][1] = _mm256_setzero_ps();
        for (int b = 0; b < kt_n / 8; ++b) {
            const uint8_t* bp = wb + (size_t) 8 * b * tile;
            __m256i blk[NT][8];
            for (int g = 0; g < 8; ++g) {
                const Chunk512& lo = tb.c[2 * g];
                const Chunk512& hi = tb.c[2 * g + 1];
                __m512i acc[NT];
                for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
                for (int i = 0; i < 8; ++i) {
                    __m512i st0, st1;
                    states32_512<SH>(bp + (size_t) i * tile, tile, g == 0, lo, hi, st0, st1);
                    const __m512i w01 = _mm512_packs_epi32(weights16(st0), weights16(st1));
                    for (int t = 0; t < NT; ++t) {
                        const __m512i q = _mm512_load_si512((const __m512i*) a[t]->qp[8 * b + i]);
                        acc[t] = _mm512_add_epi32(acc[t], _mm512_madd_epi16(w01, q));
                    }
                }
                for (int t = 0; t < NT; ++t) blk[t][g] = fold512(acc[t]);
            }
            for (int t = 0; t < NT; ++t) {
                __m256i s0, s1;
                reduce8(blk[t], s0, s1);
                const __m256 d = _mm256_set1_ps(a[t]->d[b]);
                const __m256i c510 = _mm256_set1_epi32((int) ((uint32_t) a[t]->qs[b] * 510u));
                facc[t][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s0, c510)), d, facc[t][0]);
                facc[t][1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s1, c510)), d, facc[t][1]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const __m256 kinv = _mm256_set1_ps(kExl3KInv), off = _mm256_set1_ps(a[t]->off);
            _mm256_storeu_ps(out[t] + 16 * band, _mm256_fmadd_ps(facc[t][0], kinv, off));
            _mm256_storeu_ps(out[t] + 16 * band + 8, _mm256_fmadd_ps(facc[t][1], kinv, off));
        }
    }
}

template<int SH>
void rows_nt1_512(int k2, const uint8_t* w, int n_in, const Exl3Act* a, float* out, int r0, int r1) {
    const Tables512& tb = tables512(k2);
    const int kt_n = n_in / 16;
    const size_t tile = (size_t) 16 * k2;
    const __m512i ones8 = _mm512_set1_epi8(1);
    const __m512i mul1 = _mm512_set1_epi32((int) kExl3Mul1);
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint8_t* wb = w + (size_t) band * kt_n * tile;
        __m256 facc0 = _mm256_setzero_ps(), facc1 = _mm256_setzero_ps();
        for (int b = 0; b < kt_n / 8; ++b) {
            const uint8_t* bp = wb + (size_t) 8 * b * tile;
            __m512i qd[8][2];
            for (int i = 0; i < 8; ++i) {
                const __m512i q = _mm512_load_si512((const __m512i*) a->qp[8 * b + i]);
                qd[i][0] = _mm512_unpacklo_epi16(q, q);
                qd[i][1] = _mm512_unpackhi_epi16(q, q);
            }
            const auto dot = [&](__m512i st, __m512i q) {
                const __m512i x = _mm512_mullo_epi32(st, mul1);
                return _mm512_madd_epi16(_mm512_maddubs_epi16(x, ones8), q);
            };
            __m256i blk[8];
            for (int g = 0; g < 8; ++g) {
                const Chunk512& lo = tb.c[2 * g];
                const Chunk512& hi = tb.c[2 * g + 1];
                __m512i acc = _mm512_setzero_si512();
                for (int i = 0; i < 8; ++i) {
                    __m512i st0, st1;
                    states32_512<SH>(bp + (size_t) i * tile, tile, g == 0, lo, hi, st0, st1);
                    acc = _mm512_add_epi32(acc, _mm512_add_epi32(dot(st0, qd[i][0]), dot(st1, qd[i][1])));
                }
                blk[g] = fold512(acc);
            }
            __m256i s0, s1;
            reduce8(blk, s0, s1);
            const __m256 d = _mm256_set1_ps(a->d[b]);
            const __m256i c510 = _mm256_set1_epi32((int) ((uint32_t) a->qs[b] * 510u));
            facc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s0, c510)), d, facc0);
            facc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s1, c510)), d, facc1);
        }
        const __m256 kinv = _mm256_set1_ps(kExl3KInv), off = _mm256_set1_ps(a->off);
        _mm256_storeu_ps(out + 16 * band, _mm256_fmadd_ps(facc0, kinv, off));
        _mm256_storeu_ps(out + 16 * band + 8, _mm256_fmadd_ps(facc1, kinv, off));
    }
}

template<int SH>
void rows_sh_512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: rows_nt1_512<SH>(k2, w, n_in, a[0], out[0], r0, r1); break;
        case 2: rows_nt_512<2, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 3: rows_nt_512<3, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 4: rows_nt_512<4, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 5: rows_nt_512<5, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 6: rows_nt_512<6, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 7: rows_nt_512<7, SH>(k2, w, n_in, a, out, r0, r1); break;
        default: rows_nt_512<8, SH>(k2, w, n_in, a, out, r0, r1); break;
    }
}

}  // namespace

void rows_avx512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    const int sh = tables512(k2).share;
    if (sh == 4) rows_sh_512<4>(k2, w, n_in, a, nt, out, r0, r1);
    else if (sh == 2) rows_sh_512<2>(k2, w, n_in, a, nt, out, r0, r1);
    else rows_sh_512<1>(k2, w, n_in, a, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu::exl3_detail
