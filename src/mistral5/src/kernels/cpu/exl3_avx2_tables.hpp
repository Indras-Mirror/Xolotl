// src/kernels/cpu/exl3_avx2_tables.hpp - the AVX2 state tables shared by the EXL3 mul1 rows (exl3_avx2.cpp) and the
// STQ-Trellis PAIR1 rows (stq_pair_avx2.cpp).  Internal: not installed, and compiled only into AVX2 translation units.
// Included inside the anonymous namespace of `basalt::kernels::cpu::exl3_detail`.
//
// Per block of 128 inputs (8 tiles) and group of 32 steps, a tile's 16 inputs against outputs g and g + 8.  Eight
// states come from a 16-byte read of the tile in place, broadcast to both lanes, with a vpshufb, a variable shift and
// a mask; one read serves a whole group at K <= 3 and a chunk at K <= 6 (Tables::share), and group 0 reads the tile's
// last word stitched to its first bytes.
//
// The two codebooks differ only in the bitstream: step t of a mul1 tile ends at exl3_step_end(k2, t) and a tile is
// 16 k2 bytes; step t of a PAIR1 tile ends at ((t + 1) n) >> 4 and a tile is 2 n bytes.  make_tables takes the step
// end as a rate / denominator pair, so one builder serves both.
#pragma once

// The includer provides exl3_cpu.hpp and <immintrin.h> (this file is included inside an anonymous namespace, where
// standard headers must not be opened).

struct Chunk {
    // The 16 states of steps 16 c .. 16 c + 15, per half h of the chunk (steps 16 c + 8 h .. + 7), from
    // the tile in place: one 16-byte read at tile byte boff[h] (-1: the tile's last word, then its bytes 0 .. 11; only
    // chunks 0 and 1 have it) goes to both 128-bit lanes, bctl[h] (vpshufb) puts each state's three stream bytes in its
    // dword, and the dword is shifted right by bshr[h] and masked to 16 bits.  Every read lies inside the tile.  Halves
    // that share a window (Tables::share) have the same boff.
    alignas(32) uint8_t bctl[2][32];
    alignas(32) uint32_t bshr[2][8];
    int boff[2];
};
struct Tables {
    Chunk c[16];
    // Half chunks per window: 4 (a group's 32 steps in one read, K <= 3), 2 (a chunk, K <= 6) or 1.
    int share;
};

// Step t ends at bit ((t + 1) * rate) / den; `bytes` is the tile's size (256 steps).
inline Tables make_tables(int bytes, int rate, int den) {
    Tables t{};
    const auto step_end = [&](int s) { return (s + 1) * rate / den; };
    // the byte-granular form, read from the tile in place.  Stream byte j (negative: the tile's last word,
    // which a tail-biting stream wraps to) is at 4 (floor(j / 4) + 1) + 3 - j mod 4 of [last word | words], i.e.
    // tile byte 4 floor(j / 4) + 3 - j mod 4.  State t: the three stream bytes from floor((e - 16) / 8) as a
    // big-endian 24-bit V, state = (V >> (8 - (e - 16) mod 8)) & 0xffff.
    int pos[32][8][3], lo[32], hi[32];   // per half chunk (2 c + h)
    for (int u = 0; u < 32; ++u) {
        lo[u] = 1 << 30;
        hi[u] = -1;
        for (int m = 0; m < 8; ++m) {
            const int e = step_end(8 * u + m), s0 = e - 16;
            const int sb = s0 >= 0 ? s0 / 8 : -((-s0 + 7) / 8), off = s0 - 8 * sb;
            for (int j = 0; j < 3; ++j) {   // dword byte j holds stream byte sb + 2 - j; byte 0 is unused at off 0
                const int sj = sb + 2 - j, fl = sj >= 0 ? sj / 4 : -((-sj + 3) / 4);
                const int p = (j == 0 && off == 0) ? -1 : 4 * (fl + 1) + 3 - (sj - 4 * fl);   // in [last word | words]
                pos[u][m][j] = p;
                if (p >= 0) {
                    lo[u] = p < lo[u] ? p : lo[u];
                    hi[u] = p > hi[u] ? p : hi[u];
                }
            }
            t.c[u / 2].bshr[u % 2][m] = (uint32_t) (8 - off);
        }
    }
    // One 16-byte window per `share` consecutive half chunks (4: a group, 2: a chunk, 1: a half), the widest that
    // every unit fits.  A window that reaches the last word reads [last word | tile bytes 0 .. 11] (boff -1, only in
    // the first window: chunks 0 and 1 at share 4); the others read 16 tile bytes, moved back from the tile's end, so no
    // read leaves the tile.
    const auto place = [&](int u0, int n, bool set) {
        int l = 1 << 30, h = -1;
        for (int u = u0; u < u0 + n; ++u) {
            l = lo[u] < l ? lo[u] : l;
            h = hi[u] > h ? hi[u] : h;
        }
        const int boff = l < 4 ? -1 : (l - 4 + 16 <= bytes ? l - 4 : bytes - 16), at = boff < 0 ? 0 : boff + 4;
        if ((l < 4 && u0 != 0) || l < at || h - at > 15) return false;
        for (int u = u0; set && u < u0 + n; ++u) {
            Chunk& ch = t.c[u / 2];
            ch.boff[u % 2] = boff;
            for (int m = 0; m < 8; ++m)
                for (int j = 0; j < 4; ++j)
                    ch.bctl[u % 2][4 * m + j] = (uint8_t) (j < 3 && pos[u][m][j] >= 0 ? pos[u][m][j] - at : 0x80);
        }
        return true;
    };
    t.share = 4;
    for (;; t.share /= 2) {
        bool ok = true;
        for (int u = 0; u < 32; u += t.share) ok = ok && place(u, t.share, false);
        if (ok) break;
        if (t.share == 1) {   // 8 steps of at most 8 bits and a 16-byte window always fit
            basalt::log::error("basalt", "exl3 tables: no window fits rate %d / %d", rate, den);
            std::abort();
        }
    }
    for (int u = 0; u < 32; u += t.share) place(u, t.share, true);
    // Group 0's first window (u < share) always wraps (step 0 ends at <= 8 bits, so s0 < 0); later windows never wrap.
    if (t.c[0].boff[0] >= 0) {
        basalt::log::error("basalt", "exl3 tables: expected wrap in first window for rate %d / %d", rate, den);
        std::abort();
    }
    return t;
}

// built on first use, which is behind cpu_avx2_ok
inline const Tables& tables(int k2) {
    struct All {
        Tables t[17];
        All() {
            for (int k = 2; k <= 16; ++k)
                if (exl3_supported(kExl3TypeBase + k)) t[k] = make_tables(16 * k, k, 2);
        }
    };
    static const All all;
    return all.t[k2];
}
// the PAIR1 tables, one per even rate n in 24 .. 64
inline const Tables& pair_tables(int n) {
    struct All {
        Tables t[65];
        All() {
            for (int r = kStqPairMinN; r <= kStqPairMaxN; r += 2) t[r] = make_tables(2 * r, r, 16);
        }
    };
    static const All all;
    return all.t[n];
}

// states 8 h .. 8 h + 7 of a 16-step chunk from the 16 bytes v (both lanes): a vpshufb that puts each state's three
// stream bytes in its dword, a variable shift and the 16-bit mask
inline __m256i states8(__m256i v, const Chunk& c, int h) {
    const __m256i s = _mm256_shuffle_epi8(v, _mm256_load_si256((const __m256i*) c.bctl[h]));
    return _mm256_and_si256(_mm256_srlv_epi32(s, _mm256_load_si256((const __m256i*) c.bshr[h])), _mm256_set1_epi32(0xffff));
}
inline __m256i bcast16(const uint8_t* p) { return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) p)); }
// the stitched [last word | bytes 0 .. 11] of a tile in both 128-bit lanes without spilling through memory
inline __m256i first_window(const uint8_t* tp, size_t tile) {
    const __m128i last = _mm_loadu_si128((const __m128i*) (tp + tile - 16));
    const __m128i f128 = _mm_alignr_epi8(_mm_loadu_si128((const __m128i*) tp), last, 12);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(f128), f128, 1);
}
// The four states8 vectors of group (lo, hi) of tile tp, (lo, 0) (hi, 0) (lo, 1) (hi, 1), from SH half chunks per
// window (Tables::share); FirstGroup: group 0, where make_tables guarantees only the first window (u < SH) wraps.
template<int SH, bool FirstGroup>
inline void states32(const uint8_t* tp, size_t tile, const Chunk& lo, const Chunk& hi, __m256i (&st)[4]) {
    __m256i v[4];
    if constexpr (FirstGroup) {
        const __m256i first = first_window(tp, tile);
        if constexpr (SH == 4) {
            v[0] = v[1] = v[2] = v[3] = first;
        } else if constexpr (SH == 2) {
            v[0] = v[2] = first;
            v[1] = v[3] = bcast16(tp + hi.boff[0]);
        } else {
            v[0] = first;
            v[1] = bcast16(tp + hi.boff[0]);
            v[2] = bcast16(tp + lo.boff[1]);
            v[3] = bcast16(tp + hi.boff[1]);
        }
    } else {
        (void) tile;
        if constexpr (SH == 4) {
            v[0] = v[1] = v[2] = v[3] = bcast16(tp + lo.boff[0]);
        } else if constexpr (SH == 2) {
            v[0] = v[2] = bcast16(tp + lo.boff[0]);
            v[1] = v[3] = bcast16(tp + hi.boff[0]);
        } else {
            v[0] = bcast16(tp + lo.boff[0]);
            v[1] = bcast16(tp + hi.boff[0]);
            v[2] = bcast16(tp + lo.boff[1]);
            v[3] = bcast16(tp + hi.boff[1]);
        }
    }
    st[0] = states8(v[0], lo, 0);
    st[1] = states8(v[1], hi, 0);
    st[2] = states8(v[2], lo, 1);
    st[3] = states8(v[3], hi, 1);
}
