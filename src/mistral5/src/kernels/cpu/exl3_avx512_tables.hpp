// src/kernels/cpu/exl3_avx512_tables.hpp - the AVX-512 state tables shared by the EXL3 mul1 rows (exl3_avx512.cpp) and
// the STQ-Trellis PAIR1 rows (stq_pair_avx512.cpp).  Internal: not installed, and compiled only into AVX-512
// translation units.  Included inside the anonymous namespace of `basalt::kernels::cpu::exl3_detail`; the includer
// provides exl3_cpu.hpp and <immintrin.h>.
//
// The AVX2 tables' windows, both halves of a chunk in one 64-byte vector: low 256 bits = half 0, high 256 bits = half 1.
// make_tables512 takes the step end as a rate / denominator pair, as exl3_avx2_tables.hpp's make_tables does.
#pragma once

struct Chunk512 {
    // Both halves of a 16-step chunk packed into 64-byte AVX-512 vectors: low 256 bits = half 0, high 256 bits = half 1.
    alignas(64) uint8_t bctl[64];
    alignas(64) uint32_t bshr[16];
    int boff[2];
};

struct Tables512 {
    Chunk512 c[16];
    int share;
};

// Step t ends at ((t + 1) * rate) / den bits, and a tile is 256 steps: 32 * rate / den bytes.
inline Tables512 make_tables512(int bytes, int rate, int den) {
    Tables512 t{};
    const auto step_end = [&](int s) { return (s + 1) * rate / den; };
    int pos[32][8][3], lo[32], hi[32];
    for (int u = 0; u < 32; ++u) {
        lo[u] = 1 << 30;
        hi[u] = -1;
        for (int m = 0; m < 8; ++m) {
            const int e = step_end(8 * u + m), s0 = e - 16;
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
            t.c[u / 2].bshr[(u % 2) * 8 + m] = (uint32_t) (8 - off);
        }
    }
    const auto place = [&](int u0, int n, bool set) {
        int l = 1 << 30, h = -1;
        for (int u = u0; u < u0 + n; ++u) {
            l = lo[u] < l ? lo[u] : l;
            h = hi[u] > h ? hi[u] : h;
        }
        const int boff = l < 4 ? -1 : (l - 4 + 16 <= bytes ? l - 4 : bytes - 16), at = boff < 0 ? 0 : boff + 4;
        if ((l < 4 && u0 != 0) || l < at || h - at > 15) return false;
        for (int u = u0; set && u < u0 + n; ++u) {
            Chunk512& ch = t.c[u / 2];
            ch.boff[u % 2] = boff;
            const int base = (u % 2) * 32;
            for (int m = 0; m < 8; ++m)
                for (int j = 0; j < 4; ++j)
                    ch.bctl[base + 4 * m + j] = (uint8_t) (j < 3 && pos[u][m][j] >= 0 ? pos[u][m][j] - at : 0x80);
        }
        return true;
    };
    t.share = 4;
    for (;; t.share /= 2) {
        bool ok = true;
        for (int u = 0; u < 32; u += t.share) ok = ok && place(u, t.share, false);
        if (ok) break;
        if (t.share == 1) {
            basalt::log::error("basalt", "exl3 avx512 tables: no window fits rate %d / %d", rate, den);
            std::abort();
        }
    }
    for (int u = 0; u < 32; u += t.share) place(u, t.share, true);
    return t;
}

inline const Tables512& tables512(int k2) {
    struct All {
        Tables512 t[17];
        All() {
            for (int k = 2; k <= 16; ++k)
                if (exl3_supported(kExl3TypeBase + k)) t[k] = make_tables512(16 * k, k, 2);
        }
    };
    static const All all;
    return all.t[k2];
}
// the PAIR1 tables, one per even rate n in 24 .. 64
inline const Tables512& pair_tables512(int n) {
    struct All {
        Tables512 t[65];
        All() {
            for (int r = kStqPairMinN; r <= kStqPairMaxN; r += 2) t[r] = make_tables512(2 * r, r, 16);
        }
    };
    static const All all;
    return all.t[n];
}

// 16 states (both halves of a chunk) from 512-bit window v
inline __m512i states16(__m512i v, const Chunk512& c) {
    const __m512i s = _mm512_shuffle_epi8(v, _mm512_load_si512((const __m512i*) c.bctl));
    return _mm512_and_si512(_mm512_srlv_epi32(s, _mm512_load_si512((const __m512i*) c.bshr)), _mm512_set1_epi32(0xffff));
}

inline __m512i bcast16_512(const uint8_t* p) { return _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) p)); }

inline __m512i window_pair(const uint8_t* tile, __m128i first128, bool g0, const Chunk512& c) {
    const __m128i w0 = (g0 && c.boff[0] < 0) ? first128 : _mm_loadu_si128((const __m128i*) (tile + c.boff[0]));
    const __m128i w1 = (g0 && c.boff[1] < 0) ? first128 : _mm_loadu_si128((const __m128i*) (tile + c.boff[1]));
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_broadcastsi128_si256(w0)), _mm256_broadcastsi128_si256(w1), 1);
}

// 32 states of group (lo, hi) in two 512-bit vectors: st0 = [(lo,0)|(lo,1)], st1 = [(hi,0)|(hi,1)].
template<int SH>
inline void states32_512(const uint8_t* tp, size_t tile, bool g0, const Chunk512& lo, const Chunk512& hi,
                         __m512i& st0, __m512i& st1) {
    __m128i first128 = _mm_setzero_si128();
    if (g0) {
        const __m128i last = _mm_loadu_si128((const __m128i*) (tp + tile - 16));
        first128 = _mm_alignr_epi8(_mm_loadu_si128((const __m128i*) tp), last, 12);
    }
    __m512i v0, v1;
    if constexpr (SH == 4) {
        v0 = v1 = (g0 && lo.boff[0] < 0) ? _mm512_broadcast_i32x4(first128) : bcast16_512(tp + lo.boff[0]);
    } else if constexpr (SH == 2) {
        v0 = (g0 && lo.boff[0] < 0) ? _mm512_broadcast_i32x4(first128) : bcast16_512(tp + lo.boff[0]);
        v1 = (g0 && hi.boff[0] < 0) ? _mm512_broadcast_i32x4(first128) : bcast16_512(tp + hi.boff[0]);
    } else {
        v0 = window_pair(tp, first128, g0, lo);
        v1 = window_pair(tp, first128, g0, hi);
    }
    st0 = states16(v0, lo);
    st1 = states16(v1, hi);
}
