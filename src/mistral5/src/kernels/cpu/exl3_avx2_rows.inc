// src/kernels/cpu/exl3_avx2_rows.inc - the EXL3 mul1 rows on AVX2 (and AVX-VNNI when BASALT_EXL3_VNNI is 1).
//
// Included by exl3_avx2.cpp (BASALT_EXL3_VNNI 0 -> rows_avx2_base) and exl3_avx2_vnni.cpp
// (BASALT_EXL3_VNNI 1 -> rows_avx2_vnni), which name the exported function through BASALT_EXL3_EXPORT.
//
// Both builds compute the exact same integers and float chain as the scalar kernel:
// - weights8: bytesum(state * mul1) is in [0, 1020], so AVX-VNNI vpdpbusd(0, x, ones8) never saturates and is
//   bit-exact with vpmaddubsw + vpmaddwd.
// - rows_nt<NT> and rows_nt1: each int32 accumulator lane sums 32 products of weights in [0, 1020] against
//   int16 activations in [-32767, 32767], so max |acc| = 32 * 1020 * 32767 = 1,069,514,880 < INT32_MAX / 2;
//   AVX-VNNI vpdpwssd therefore never saturates and is bit-exact with vpmaddwd + vpaddd.

namespace basalt::kernels::cpu::exl3_detail {
namespace {

#include "exl3_avx2_tables.hpp"

// bytesum(state * mul1) of 8 states, as int32 (the - 510 of the weight is taken from the block's sums once)
inline __m256i weights8(__m256i st, __m256i mul1, __m256i ones8) {
    const __m256i x = _mm256_mullo_epi32(st, mul1);
#if BASALT_EXL3_VNNI
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), x, ones8);
#else
    const __m256i s16 = _mm256_maddubs_epi16(x, ones8);
    return _mm256_madd_epi16(s16, _mm256_set1_epi16(1));
#endif
}

// Signed int16 dot-accumulate into int32 lanes: strictly below INT32_MAX / 2 across 8 tiles, so never saturates.
inline __m256i exl3_dpwssd(__m256i acc, __m256i w, __m256i q) {
#if BASALT_EXL3_VNNI
    return _mm256_dpwssd_avx_epi32(acc, w, q);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(w, q));
#endif
}

// The 16 sums of a block from its eight groups' accumulators: the low 128-bit lane of acc[g] is output g's, the
// high lane output g + 8's.  Integer adds, so any order gives the same sums.
inline void reduce8(const __m256i (&acc)[8], __m256i& lo, __m256i& hi) {
    __m256i q[2];
    for (int h = 0; h < 2; ++h) {
        const __m256i* x = acc + 4 * h;
        const __m256i b01 = _mm256_add_epi32(_mm256_unpacklo_epi32(x[0], x[1]), _mm256_unpackhi_epi32(x[0], x[1]));
        const __m256i b23 = _mm256_add_epi32(_mm256_unpacklo_epi32(x[2], x[3]), _mm256_unpackhi_epi32(x[2], x[3]));
        // lane j: groups 4 h .. 4 h + 3 summed over lane j
        q[h] = _mm256_add_epi32(_mm256_unpacklo_epi64(b01, b23), _mm256_unpackhi_epi64(b01, b23));
    }
    lo = _mm256_permute2x128_si256(q[0], q[1], 0x20);   // outputs 0 .. 7
    hi = _mm256_permute2x128_si256(q[0], q[1], 0x31);   // outputs 8 .. 15
}

// Process one 16x16 tile for group (lo, hi) across NT tokens.
// For NT <= 4, extracting all four state vectors upfront maximizes ILP; for NT >= 5, splitting half 0 and half 1
// bounds peak live registers so acc[0..NT-1] stay in YMM registers without spilling.
template<int NT, int SH, bool FirstGroup>
inline void tile_step_nt(const uint8_t* tp, size_t tile, const Chunk& lo, const Chunk& hi,
                         const int16_t* const (&qp_b)[NT], size_t qoff, __m256i mul1, __m256i ones8,
                         __m256i (&acc)[NT]) {
    if constexpr (NT <= 4) {
        __m256i st[4];
        states32<SH, FirstGroup>(tp, tile, lo, hi, st);
        const __m256i w0 = _mm256_packs_epi32(weights8(st[0], mul1, ones8), weights8(st[1], mul1, ones8));
        for (int t = 0; t < NT; ++t) {
            const __m256i q0 = _mm256_load_si256((const __m256i*) (qp_b[t] + qoff));
            acc[t] = exl3_dpwssd(acc[t], w0, q0);
        }
        const __m256i w1 = _mm256_packs_epi32(weights8(st[2], mul1, ones8), weights8(st[3], mul1, ones8));
        for (int t = 0; t < NT; ++t) {
            const __m256i q1 = _mm256_load_si256((const __m256i*) (qp_b[t] + qoff + 16));
            acc[t] = exl3_dpwssd(acc[t], w1, q1);
        }
    } else {
        __m256i v0, v1;
        if constexpr (FirstGroup) {
            v0 = first_window(tp, tile);
            if constexpr (SH == 4) v1 = v0;
            else v1 = bcast16(tp + hi.boff[0]);
        } else {
            (void) tile;
            v0 = bcast16(tp + lo.boff[0]);
            if constexpr (SH == 4) v1 = v0;
            else v1 = bcast16(tp + hi.boff[0]);
        }
        {
            const __m256i w0 = _mm256_packs_epi32(weights8(states8(v0, lo, 0), mul1, ones8),
                                                  weights8(states8(v1, hi, 0), mul1, ones8));
            for (int t = 0; t < NT; ++t) {
                const __m256i q0 = _mm256_load_si256((const __m256i*) (qp_b[t] + qoff));
                acc[t] = exl3_dpwssd(acc[t], w0, q0);
            }
        }
        {
            __m256i v2, v3;
            if constexpr (SH == 1) {
                v2 = bcast16(tp + lo.boff[1]);
                v3 = bcast16(tp + hi.boff[1]);
            } else if constexpr (!FirstGroup && NT >= 7) {
                // Reloading via boff[1] (equal to boff[0] when SH >= 2) keeps all 8 accumulators in registers.
                v2 = bcast16(tp + lo.boff[1]);
                if constexpr (SH == 4) v3 = v2;
                else v3 = bcast16(tp + hi.boff[1]);
            } else {
                v2 = v0;
                v3 = v1;
            }
            const __m256i w1 = _mm256_packs_epi32(weights8(states8(v2, lo, 1), mul1, ones8),
                                                  weights8(states8(v3, hi, 1), mul1, ones8));
            for (int t = 0; t < NT; ++t) {
                const __m256i q1 = _mm256_load_si256((const __m256i*) (qp_b[t] + qoff + 16));
                acc[t] = exl3_dpwssd(acc[t], w1, q1);
            }
        }
    }
}

template<int NT, int SH>
void rows_nt(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, float* const* out, int r0, int r1) {
    const Tables& tb = tables(k2);
    const int kt_n = n_in / 16;
    const size_t tile = (size_t) 16 * k2;
    const __m256i mul1 = _mm256_set1_epi32((int) kExl3Mul1);
    const __m256i ones8 = _mm256_set1_epi8(1);
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint8_t* wb = w + (size_t) band * kt_n * tile;
        __m256 facc[NT][2];
        for (int t = 0; t < NT; ++t) facc[t][0] = facc[t][1] = _mm256_setzero_ps();
        for (int b = 0; b < kt_n / 8; ++b) {
            const uint8_t* bp = wb + (size_t) 8 * b * tile;
            const int16_t* qp_b[NT];
            for (int t = 0; t < NT; ++t) qp_b[t] = a[t]->qp[8 * b];
            __m256i blk[NT][8];
            // Separate g == 0 from g = 1..7 so the wrapping window check is hoisted out of the 8-tile loop
            // without merging accumulator live ranges across a branch.
            {
                __m256i acc[NT];
                for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_si256();
                const uint8_t* tp = bp;
                for (int i = 0; i < 8; ++i, tp += tile)
                    tile_step_nt<NT, SH, true>(tp, tile, tb.c[0], tb.c[1], qp_b, (size_t) i * 32, mul1, ones8, acc);
                for (int t = 0; t < NT; ++t) blk[t][0] = acc[t];
            }
            for (int g = 1; g < 8; ++g) {
                const Chunk& lo = tb.c[2 * g];
                const Chunk& hi = tb.c[2 * g + 1];
                __m256i acc[NT];
                for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_si256();
                const uint8_t* tp = bp;
                for (int i = 0; i < 8; ++i, tp += tile)
                    tile_step_nt<NT, SH, false>(tp, tile, lo, hi, qp_b, (size_t) i * 32, mul1, ones8, acc);
                for (int t = 0; t < NT; ++t) blk[t][g] = acc[t];
            }
            for (int t = 0; t < NT; ++t) {
                // the sums hold sum S q with the int32 wrap (S up to 1020); the weight's - 510 is 510 sum q, and the
                // exact sum of (S - 510) q fits in int32, so the wrapped difference is exact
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

#if BASALT_EXL3_VNNI
// One token on AVX-VNNI: vpdpbusd computes each state's bytesum in one op, vpackssdw packs 32 weights into two
// registers on the shuffle port, and two independent vpdpwssd accumulators (acc0, acc1) dot directly against a->qp
// without building a doubled-word qd buffer, keeping weight reads contiguous and cutting multiply-add pressure.
template<int SH>
void rows_nt1(int k2, const uint8_t* w, int n_in, const Exl3Act* a, float* out, int r0, int r1) {
    const Tables& tb = tables(k2);
    const int kt_n = n_in / 16;
    const size_t tile = (size_t) 16 * k2;
    const __m256i mul1 = _mm256_set1_epi32((int) kExl3Mul1);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256 kinv = _mm256_set1_ps(kExl3KInv), off = _mm256_set1_ps(a->off);
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint8_t* wb = w + (size_t) band * kt_n * tile;
        __m256 facc0 = _mm256_setzero_ps(), facc1 = _mm256_setzero_ps();
        for (int b = 0; b < kt_n / 8; ++b) {
            const uint8_t* bp = wb + (size_t) 8 * b * tile;
            const int16_t* qp_b = a->qp[8 * b];
            __m256i blk[8];
            {
                __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
                const uint8_t* tp = bp;
                for (int i = 0; i < 8; ++i, tp += tile) {
                    __m256i st[4];
                    states32<SH, true>(tp, tile, tb.c[0], tb.c[1], st);
                    const __m256i w0 = _mm256_packs_epi32(weights8(st[0], mul1, ones8), weights8(st[1], mul1, ones8));
                    const __m256i w1 = _mm256_packs_epi32(weights8(st[2], mul1, ones8), weights8(st[3], mul1, ones8));
                    acc0 = _mm256_dpwssd_avx_epi32(acc0, w0, _mm256_load_si256((const __m256i*) (qp_b + 32 * i)));
                    acc1 = _mm256_dpwssd_avx_epi32(acc1, w1, _mm256_load_si256((const __m256i*) (qp_b + 32 * i + 16)));
                }
                blk[0] = _mm256_add_epi32(acc0, acc1);
            }
            for (int g = 1; g < 8; ++g) {
                const Chunk& lo = tb.c[2 * g];
                const Chunk& hi = tb.c[2 * g + 1];
                __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
                const uint8_t* tp = bp;
                for (int i = 0; i < 8; ++i, tp += tile) {
                    __m256i st[4];
                    states32<SH, false>(tp, tile, lo, hi, st);
                    const __m256i w0 = _mm256_packs_epi32(weights8(st[0], mul1, ones8), weights8(st[1], mul1, ones8));
                    const __m256i w1 = _mm256_packs_epi32(weights8(st[2], mul1, ones8), weights8(st[3], mul1, ones8));
                    acc0 = _mm256_dpwssd_avx_epi32(acc0, w0, _mm256_load_si256((const __m256i*) (qp_b + 32 * i)));
                    acc1 = _mm256_dpwssd_avx_epi32(acc1, w1, _mm256_load_si256((const __m256i*) (qp_b + 32 * i + 16)));
                }
                blk[g] = _mm256_add_epi32(acc0, acc1);
            }
            __m256i s0, s1;
            reduce8(blk, s0, s1);
            const __m256 d = _mm256_set1_ps(a->d[b]);
            const __m256i c510 = _mm256_set1_epi32((int) ((uint32_t) a->qs[b] * 510u));
            facc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s0, c510)), d, facc0);
            facc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s1, c510)), d, facc1);
        }
        _mm256_storeu_ps(out + 16 * band, _mm256_fmadd_ps(facc0, kinv, off));
        _mm256_storeu_ps(out + 16 * band + 8, _mm256_fmadd_ps(facc1, kinv, off));
    }
}
#else
// One state vector dotted against doubled-word activations qd (skips the vpmaddwd against ones and the pack).
inline __m256i state_dot_qd(__m256i acc, __m256i st, __m256i qd, __m256i mul1, __m256i ones8) {
    const __m256i x = _mm256_mullo_epi32(st, mul1);
    const __m256i s16 = _mm256_maddubs_epi16(x, ones8);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(s16, qd));
}

inline void build_qd_block(const Exl3Act* a, int b, __m256i (&qd)[8][4]) {
    for (int i = 0; i < 8; ++i) {
        const __m256i q0 = _mm256_load_si256((const __m256i*) a->qp[8 * b + i]);
        const __m256i q1 = _mm256_load_si256((const __m256i*) (a->qp[8 * b + i] + 16));
        qd[i][0] = _mm256_unpacklo_epi16(q0, q0);
        qd[i][1] = _mm256_unpackhi_epi16(q0, q0);
        qd[i][2] = _mm256_unpacklo_epi16(q1, q1);
        qd[i][3] = _mm256_unpackhi_epi16(q1, q1);
    }
}

template<int SH, bool FirstGroup>
inline void tile_step_qd(const uint8_t* tp, size_t tile, const Chunk& lo, const Chunk& hi, const __m256i (&qdi)[4],
                         __m256i mul1, __m256i ones8, __m256i& acc0, __m256i& acc1) {
    __m256i st[4];
    states32<SH, FirstGroup>(tp, tile, lo, hi, st);
    acc0 = state_dot_qd(acc0, st[0], qdi[0], mul1, ones8);
    acc1 = state_dot_qd(acc1, st[1], qdi[1], mul1, ones8);
    acc0 = state_dot_qd(acc0, st[2], qdi[2], mul1, ones8);
    acc1 = state_dot_qd(acc1, st[3], qdi[3], mul1, ones8);
}

constexpr int kPreQdBlocks = 32;

template<int SH>
void rows_nt1_pre(int k2, const uint8_t* w, int n_in, const Exl3Act* a, float* out, int r0, int r1) {
    const Tables& tb = tables(k2);
    const int kt_n = n_in / 16;
    const int n_blk = kt_n / 8;
    const size_t tile = (size_t) 16 * k2;
    const size_t band_bytes = (size_t) kt_n * tile;
    const __m256i mul1 = _mm256_set1_epi32((int) kExl3Mul1);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256 kinv = _mm256_set1_ps(kExl3KInv), off = _mm256_set1_ps(a->off);
    alignas(32) __m256i qd_all[kPreQdBlocks][8][4];
    for (int b = 0; b < n_blk; ++b) build_qd_block(a, b, qd_all[b]);
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint8_t* wb = w + (size_t) band * band_bytes;
        __m256 facc0 = _mm256_setzero_ps(), facc1 = _mm256_setzero_ps();
        for (int b = 0; b < n_blk; ++b) {
            const uint8_t* bp = wb + (size_t) 8 * b * tile;
            const auto& qd = qd_all[b];
            __m256i blk[8];
            {
                __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
                const uint8_t* tp = bp;
                for (int i = 0; i < 8; ++i, tp += tile)
                    tile_step_qd<SH, true>(tp, tile, tb.c[0], tb.c[1], qd[i], mul1, ones8, acc0, acc1);
                blk[0] = _mm256_add_epi32(acc0, acc1);
            }
            for (int g = 1; g < 8; ++g) {
                const Chunk& lo = tb.c[2 * g];
                const Chunk& hi = tb.c[2 * g + 1];
                __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
                const uint8_t* tp = bp;
                for (int i = 0; i < 8; ++i, tp += tile)
                    tile_step_qd<SH, false>(tp, tile, lo, hi, qd[i], mul1, ones8, acc0, acc1);
                blk[g] = _mm256_add_epi32(acc0, acc1);
            }
            __m256i s0, s1;
            reduce8(blk, s0, s1);
            const __m256 d = _mm256_set1_ps(a->d[b]);
            const __m256i c510 = _mm256_set1_epi32((int) ((uint32_t) a->qs[b] * 510u));
            facc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s0, c510)), d, facc0);
            facc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s1, c510)), d, facc1);
        }
        _mm256_storeu_ps(out + 16 * band, _mm256_fmadd_ps(facc0, kinv, off));
        _mm256_storeu_ps(out + 16 * band + 8, _mm256_fmadd_ps(facc1, kinv, off));
    }
}

template<int SH>
void rows_nt1_tiled(int k2, const uint8_t* w, int n_in, const Exl3Act* a, float* out, int r0, int r1) {
    const Tables& tb = tables(k2);
    const int kt_n = n_in / 16;
    const int n_blk = kt_n / 8;
    const size_t tile = (size_t) 16 * k2;
    const size_t band_bytes = (size_t) kt_n * tile;
    const __m256i mul1 = _mm256_set1_epi32((int) kExl3Mul1);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256 kinv = _mm256_set1_ps(kExl3KInv), off = _mm256_set1_ps(a->off);
    const int band_begin = r0 / 16, band_end = r1 / 16;
    constexpr int kBandGroup = 8;
    for (int band0 = band_begin; band0 < band_end; band0 += kBandGroup) {
        const int nb = (band_end - band0) < kBandGroup ? (band_end - band0) : kBandGroup;
        __m256 facc[kBandGroup][2];
        for (int j = 0; j < nb; ++j) facc[j][0] = facc[j][1] = _mm256_setzero_ps();
        for (int b = 0; b < n_blk; ++b) {
            alignas(32) __m256i qd[8][4];
            build_qd_block(a, b, qd);
            const __m256 d = _mm256_set1_ps(a->d[b]);
            const __m256i c510 = _mm256_set1_epi32((int) ((uint32_t) a->qs[b] * 510u));
            const uint8_t* bp = w + (size_t) band0 * band_bytes + (size_t) 8 * b * tile;
            for (int j = 0; j < nb; ++j, bp += band_bytes) {
                __m256i blk[8];
                {
                    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
                    const uint8_t* tp = bp;
                    for (int i = 0; i < 8; ++i, tp += tile)
                        tile_step_qd<SH, true>(tp, tile, tb.c[0], tb.c[1], qd[i], mul1, ones8, acc0, acc1);
                    blk[0] = _mm256_add_epi32(acc0, acc1);
                }
                for (int g = 1; g < 8; ++g) {
                    const Chunk& lo = tb.c[2 * g];
                    const Chunk& hi = tb.c[2 * g + 1];
                    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
                    const uint8_t* tp = bp;
                    for (int i = 0; i < 8; ++i, tp += tile)
                        tile_step_qd<SH, false>(tp, tile, lo, hi, qd[i], mul1, ones8, acc0, acc1);
                    blk[g] = _mm256_add_epi32(acc0, acc1);
                }
                __m256i s0, s1;
                reduce8(blk, s0, s1);
                facc[j][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s0, c510)), d, facc[j][0]);
                facc[j][1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s1, c510)), d, facc[j][1]);
            }
        }
        for (int j = 0; j < nb; ++j) {
            _mm256_storeu_ps(out + 16 * (band0 + j), _mm256_fmadd_ps(facc[j][0], kinv, off));
            _mm256_storeu_ps(out + 16 * (band0 + j) + 8, _mm256_fmadd_ps(facc[j][1], kinv, off));
        }
    }
}

// One token on base AVX2: the byte-pair sums of 8 states go to vpmaddwd against the activation with each value in
// both words of its dword, skipping the vpmaddwd against ones and the pack.  Precomputes qd once per call when the
// whole input fits within kPreQdBlocks (keeping weight reads contiguous), and tiles kBandGroup bands otherwise.
template<int SH>
void rows_nt1(int k2, const uint8_t* w, int n_in, const Exl3Act* a, float* out, int r0, int r1) {
    if (n_in / kExl3Had <= kPreQdBlocks) rows_nt1_pre<SH>(k2, w, n_in, a, out, r0, r1);
    else rows_nt1_tiled<SH>(k2, w, n_in, a, out, r0, r1);
}
#endif

template<int SH>
void rows_sh(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: rows_nt1<SH>(k2, w, n_in, a[0], out[0], r0, r1); break;
        case 2: rows_nt<2, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 3: rows_nt<3, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 4: rows_nt<4, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 5: rows_nt<5, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 6: rows_nt<6, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 7: rows_nt<7, SH>(k2, w, n_in, a, out, r0, r1); break;
        default: rows_nt<8, SH>(k2, w, n_in, a, out, r0, r1); break;
    }
}

}  // namespace

void BASALT_EXL3_EXPORT(rows_avx2)(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out,
                                   int r0, int r1) {
    const int sh = tables(k2).share;
    if (sh == 4) rows_sh<4>(k2, w, n_in, a, nt, out, r0, r1);
    else if (sh == 2) rows_sh<2>(k2, w, n_in, a, nt, out, r0, r1);
    else rows_sh<1>(k2, w, n_in, a, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu::exl3_detail
