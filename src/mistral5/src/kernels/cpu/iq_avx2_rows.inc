// src/kernels/cpu/iq_avx2_rows.inc - the i-quant expert rows in 256-bit lanes, several tokens at once.
//
// Included by iq_avx2.cpp (XOLOTL_IQ_VNNI 0: `madd` and `add`) and iq_avx2_vnni.cpp (XOLOTL_IQ_VNNI 1: the AVX-VNNI
// instruction that does both), which name the exported functions through XOLOTL_IQ_EXPORT.  XOLOTL_IQ_BMI2 1 builds the
// IQ3_S and IQ2_S grid indices with `pdep`; the build without it keeps the scalar index arithmetic, since `pdep` is
// slow on some AVX2 CPUs.
// The AVX-512 kernels' (iq_avx512.cpp) multi-token scheme on the CPUs without AVX-512: each 32-value chunk is decoded once - grid lookups, one sign vector,
// one scale vector - and every token of the verify window applies them with a load, a `sign`, a `maddubs`,
// a `madd` and an `add`.  ggml-cpu's own AVX2 dot products for these formats are single-token: every token
// re-does the codebook lookups and the sign expansion.  The sign vector is ggml's bit_selector pattern
// (ggml-cpu/arch/x86/quants.c): pshufb-broadcast of each sign byte, AND with the bit selector, CMPEQ, OR
// with one, `vpsignb`.  The arithmetic is ggml's (ggml-cpu/quants.c, the `_generic` references) - only the
// order of the float additions differs.
//
// Formats: IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23).  IQ1_M stays on ggml-cpu.

namespace xolotl::kernels::cpu {
namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// the index of the lowest set bit of a nonzero mask: the compiler's own scan
inline int lowest_bit(unsigned m) { return platform::ctz32(m); }

// 32 sign bits -> 32 bytes of -1 (bit set) / +1: ggml's bit_selector pattern, shared by all tokens.  The mask is
// broadcast to every dword, so one in-lane shuffle spreads bytes 0-1 over the low lane and 2-3 over the high one.
inline __m256i sgn_vec(uint32_t m) {
    const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int) m),
                                             _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                                              2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i sel = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80);
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel);
    return _mm256_or_si256(nz, _mm256_set1_epi8(1));
}

// The two 16-value scales of one 32-value half (IQ2_XS, IQ2_S): int16 lanes 0-7 = a (values 0-15),
// 8-15 = b (values 16-31).  NOT a broadcast dword [a,b] - that would alternate the scales lane by lane.
inline __m256i sc16(int a, int b) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16((short) a)),
                                   _mm_set1_epi16((short) b), 1);
}
// One scale for the whole 32-value half (IQ2_XXS, IQ3_XXS, IQ3_S).
inline __m256i sc32(int s) { return _mm256_set1_epi16(s); }

// keven_signs_q2xs (ggml keeps it static in arch/x86/quants.c): one u64 per 7-bit sign index, byte k
// = 0xFF when bit k of ksigns_iq2xs[i] is set, 0x01 otherwise.  With this a whole 32-value sign vector
// is four scalar loads and a set_epi64x - no ksigns byte packing chain and no bit_selector expansion.
//
// Computed at COMPILE time (constexpr), so this file has no static constructor at all.  This TU is compiled
// for AVX2, and a runtime constructor here runs before main() on every CPU: a compiler may turn its variable shift
// into BMI2 `shlx` or vectorise the loop into AVX2 (`vpbroadcastb`), which faults on CPUs without them.  ksigns_iq2xs[i] is i's 7 bits plus an even-parity bit 7 (ggml_common.h); a const
// array is not usable in a constant expression, so the byte is derived the same way here, and
// native_expert_parity checks these kernels against ggml-cpu's.
struct EvenSigns {
    uint64_t v[128];
    constexpr EvenSigns() : v{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int k = 0; k < 7; ++k) par ^= (i >> k) & 1;
            const int s = i | (par << 7);          // == ksigns_iq2xs[i]
            uint64_t r = 0;
            for (int k = 0; k < 8; ++k) r |= (uint64_t) (((s >> k) & 1) ? 0xFF : 0x01) << (8 * k);
            v[i] = r;
        }
    }
};
static constexpr EvenSigns even_signs{};
static_assert(even_signs.v[0] == 0x0101010101010101ull && even_signs.v[1] == 0xFF010101010101FFull,
              "keven_signs_q2xs: byte k = 0xFF when bit k of ksigns_iq2xs[i] is set");

inline float hsum8(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// ggml_cpu_dots.c's hsum_float_8, bit for bit: used by the exact multi-token down rows.
inline float hsum8_ggml(__m256 v) {
    __m128 r = _mm256_extractf128_ps(v, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(v));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

// The int16 products of a maddubs times a scale, summed in pairs into the int32 accumulator: one `madd` and one `add`,
// or the single AVX-VNNI instruction that is exactly that (no saturation in either).
inline __m256i iq_acc(__m256i acc, __m256i prod16, __m256i scale16) {
#if XOLOTL_IQ_VNNI
    return _mm256_dpwssd_avx_epi32(acc, prod16, scale16);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, scale16));
#endif
}

// Four-wise sums of u8 x s8 products into int32 lanes (maddubs, then madd with ones; the pair sums cannot saturate for
// the operands used here).
inline __m256i iq_dot4(__m256i u8, __m256i s8) {
#if XOLOTL_IQ_VNNI
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u8, s8);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), _mm256_set1_epi16(1));
#endif
}

// Software prefetch on the AVX-2 path: the pool streams the expert rows from DRAM, so ask for the bytes a few blocks
// before the decode needs them (in bytes: two gate/up rows ahead).
constexpr int prefetch_ahead = 2048;

inline void rows_ahead(const uint8_t* p) {
    if (prefetch_ahead <= 0) return;
    _mm_prefetch((const char*) p, _MM_HINT_T0);
    _mm_prefetch((const char*) p + 64, _MM_HINT_T0);
}

// ---- per format: one 32-value half (values 64*j + 32*half .. +31) -> grid magnitudes, sign vector, scales
template <int TY> struct Fmt32;

template <> struct Fmt32<16> {   // IQ2_XXS: d, qs[32] u16
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    XOLOTL_FORCEINLINE static void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t w0 = u32(q), w1 = u32(q + 4);
        g = _mm256_set_epi64x((long long) iq2xxs_grid[w0 >> 24], (long long) iq2xxs_grid[(w0 >> 16) & 255],
                              (long long) iq2xxs_grid[(w0 >> 8) & 255], (long long) iq2xxs_grid[w0 & 255]);
        sgn = _mm256_set_epi64x((long long) even_signs.v[(w1 >> 21) & 127], (long long) even_signs.v[(w1 >> 14) & 127],
                                (long long) even_signs.v[(w1 >> 7) & 127], (long long) even_signs.v[w1 & 127]);
        sc = sc32(2 * (int) (w1 >> 28) + 1);
    }
};

template <> struct Fmt32<17> {   // IQ2_XS: d, qs[32] u16 (9-bit grid index + 7-bit sign index), scales[8]
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    XOLOTL_FORCEINLINE static void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        uint16_t v[8];
        std::memcpy(v, b + 2 + 16 * j, 16);
        const int o = 4 * half;
        g = _mm256_set_epi64x((long long) iq2xs_grid[v[o + 3] & 511], (long long) iq2xs_grid[v[o + 2] & 511],
                              (long long) iq2xs_grid[v[o + 1] & 511], (long long) iq2xs_grid[v[o] & 511]);
        uint32_t s = 0;
        for (int l = 0; l < 4; ++l) s |= (uint32_t) ksigns_iq2xs[v[o + l] >> 9] << (8 * l);
        sgn = sgn_vec(s);
        const uint8_t sb = b[66 + 2 * j + half];
        sc = sc16(2 * (sb & 15) + 1, 2 * (sb >> 4) + 1);
    }
};

template <> struct Fmt32<22> {   // IQ2_S: d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    XOLOTL_FORCEINLINE static void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* qs = b + 2 + 8 * j + 4 * half;
        const uint8_t h = b[66 + 2 * j + half];
#if XOLOTL_IQ_BMI2
        // the four 10-bit indices as 16-bit fields of one register: qs[k] | (bits 2k, 2k+1 of qh) << 8
        const uint64_t a = _pdep_u64(u32(qs), 0x00FF00FF00FF00FFull) | _pdep_u64(h, 0x0300030003000300ull);
#define G2(k) (long long) iq2s_grid[(uint16_t) (a >> (16 * (k)))]
#else
#define G2(k) (long long) iq2s_grid[qs[k] | ((h << (8 - 2 * (k))) & 0x300)]
#endif
        g = _mm256_set_epi64x(G2(3), G2(2), G2(1), G2(0));
#undef G2
        sgn = sgn_vec(u32(b + 2 + 32 + 8 * j + 4 * half));
        const uint8_t sb = b[74 + 2 * j + half];
        sc = sc16(2 * (sb & 15) + 1, 2 * (sb >> 4) + 1);
    }
};

template <> struct Fmt32<18> {   // IQ3_XXS: d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    XOLOTL_FORCEINLINE static void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        g = _mm256_set_epi32((int) iq3xxs_grid[q[7]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[4]],
                             (int) iq3xxs_grid[q[3]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[0]]);
        const uint32_t w = u32(b + 2 + 64 + 8 * j + 4 * half);
        sgn = _mm256_set_epi64x((long long) even_signs.v[(w >> 21) & 127], (long long) even_signs.v[(w >> 14) & 127],
                                (long long) even_signs.v[(w >> 7) & 127], (long long) even_signs.v[w & 127]);
        sc = sc32(2 * (int) (w >> 28) + 1);
    }
};

template <> struct Fmt32<21> {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    XOLOTL_FORCEINLINE static void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t h = b[66 + 2 * j + half];
#if XOLOTL_IQ_BMI2
        // the eight 9-bit indices as 16-bit fields of two registers: q[k] | (bit k of qh) << 8
        const uint64_t q8 = u64(q);
        const uint64_t lo = _pdep_u64(q8, 0x00FF00FF00FF00FFull) | _pdep_u64(h, 0x0100010001000100ull);
        const uint64_t hi = _pdep_u64(q8 >> 32, 0x00FF00FF00FF00FFull) | _pdep_u64(h >> 4, 0x0100010001000100ull);
#define G3(k) (int) iq3s_grid[(uint16_t) (((k) < 4 ? lo : hi) >> (16 * ((k) & 3)))]
#else
#define G3(k) (int) iq3s_grid[q[k] | ((h << (8 - (k))) & 0x100)]
#endif
        g = _mm256_set_epi32(G3(7), G3(6), G3(5), G3(4), G3(3), G3(2), G3(1), G3(0));
#undef G3
        sgn = sgn_vec(u32(b + 74 + 8 * j + 4 * half));
        const uint8_t s = b[106 + j];
        sc = sc32(half ? 2 * (s >> 4) + 1 : 2 * (s & 15) + 1);
    }
};

template <> struct Fmt32<23> {   // IQ4_XS: d, scales_h, scales_l[4], qs[128] - 136 B, 8 signed sub-scales
    // ggml's ggml_vec_dot_iq4_xs_q8_K: the same 16-value codebook as IQ4_NL, but each of the eight 32-value
    // sub-blocks carries its own 6-bit scale, read as two nibbles of scales_l[p] plus two bits of scales_h, and
    // used SIGNED as (ls - 32).  The scale therefore folds into the int16 operand of madd_epi16 instead of
    // becoming a float multiply per sub-block, and the codebook sign is carried the way iq4nl_rows does it.
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    XOLOTL_FORCEINLINE static void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const int H = 2 * j + half;   // the eight 32-value sub-blocks, in the order the activation bytes come
        const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_iq4nl));
        const __m256i m4 = _mm256_set1_epi8(0x0f);
        const __m256i nibble = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
        const __m256i bits = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (b + 8 + 16 * H)));
        const __m256i q4 = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srlv_epi32(bits, nibble), m4));
        g   = _mm256_abs_epi8(q4);   // |w|, the unsigned operand of maddubs (kvalues_iq4nl has no -128)
        sgn = q4;                    // kvalues_iq4nl has no 0, so vpsignb(yv, q4) applies w's sign directly
        const int ls = ((b[4 + (H >> 1)] >> (4 * (H & 1))) & 0xf) | (((u16(b + 2) >> (2 * H)) & 3) << 4);
        sc = _mm256_set1_epi16((short) (ls - 32));
    }
};

template <int TY, int NT, int Half>
XOLOTL_FORCEINLINE void row_dot_half(const uint8_t* blk, int j, const block_q8_K* const* y, int i,
                                     __m256i (&acci)[NT][2]) {
    __m256i g, sgn, sc;
    Fmt32<TY>::decode(blk, j, Half, g, sgn, sc);
    const int off = 64 * j + 32 * Half;
    for (int t = 0; t < NT; ++t) {
        const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + off));
        const __m256i ys = _mm256_sign_epi8(yv, sgn);
        acci[t][Half] = iq_acc(acci[t][Half], _mm256_maddubs_epi16(g, ys), sc);
    }
}

template <int TY, int NT, bool Exact = false>
inline void row_dot(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    constexpr int kAcc = NT <= 2 ? 2 : 1;
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt32<TY>::bytes;
        rows_ahead(blk + prefetch_ahead);
        __m256i acci[NT][kAcc];
        for (int t = 0; t < NT; ++t) {
            acci[t][0] = _mm256_setzero_si256();
            if constexpr (kAcc == 2) acci[t][1] = _mm256_setzero_si256();
        }
        if constexpr (kAcc == 2) {
            for (int j = 0; j < 4; ++j) {
                row_dot_half<TY, NT, 0>(blk, j, y, i, acci);
                row_dot_half<TY, NT, 1>(blk, j, y, i, acci);
            }
        } else {
            for (int j = 0; j < 4; ++j) {
                for (int half = 0; half < 2; ++half) {
                    __m256i g, sgn, sc;
                    Fmt32<TY>::decode(blk, j, half, g, sgn, sc);
                    const int off = 64 * j + 32 * half;
                    for (int t = 0; t < NT; ++t) {
                        const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + off));
                        const __m256i ys = _mm256_sign_epi8(yv, sgn);
                        acci[t][0] = iq_acc(acci[t][0], _mm256_maddubs_epi16(g, ys), sc);
                    }
                }
            }
        }
        const float dx = Exact ? h2f(u16(blk)) : h2f(u16(blk)) * Fmt32<TY>::K;
        for (int t = 0; t < NT; ++t) {
            if constexpr (kAcc == 2) {
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d),
                                          _mm256_cvtepi32_ps(_mm256_add_epi32(acci[t][0], acci[t][1])), accf[t]);
            } else {
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(acci[t][0]), accf[t]);
            }
        }
    }
    if constexpr (Exact) {
        for (int t = 0; t < NT; ++t) res[t] = Fmt32<TY>::K * hsum8_ggml(accf[t]);
    } else {
        for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
    }
}

// ---- IQ3_S (21), IQ3_XXS (18) and IQ2_S (22) a 64-value group at a time: both halves' grid indices in one
// vector, their grid rows gathered, sign bytes broadcast from the block, the block's scales decoded once, the halves
// into two accumulators at NT <= 2 or two sequential half-sweeps into a single accumulator at NT >= 3.  The int32 lane
// sums are row_dot's, added in another order, so every float operation and its operands are unchanged and the output is
// bitwise row_dot's.

// 32 sign bits at p -> 32 bytes of -1 (bit set) / +1, as sgn_vec
inline __m256i sgn_at(const uint8_t* p, __m256i spread, __m256i bsel, __m256i one8) {
    const __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32((int) u32(p)), spread);
    return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(b, bsel), bsel), one8);
}

struct SgnConsts {
    __m256i spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                      2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    __m256i bsel = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char) 0x80, 1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                    1, 2, 4, 8, 16, 32, 64, (char) 0x80, 1, 2, 4, 8, 16, 32, 64, (char) 0x80);
    __m256i one8 = _mm256_set1_epi8(1);
};

// one 32-value half for every token into the single int32 accumulator (NT >= 3)
template <int NT>
XOLOTL_FORCEINLINE void half_tokens(__m256i (&acc)[NT][1], const block_q8_K* const* y, int i, int off, __m256i g,
                                    __m256i s, __m256i c) {
    for (int t = 0; t < NT; ++t) {
        const int8_t* yq = y[t][i].qs + off;
        acc[t][0] = iq_acc(acc[t][0], _mm256_maddubs_epi16(g, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) yq), s)), c);
    }
}

// one 64-value group's two halves for every token into dual int32 accumulators (NT <= 2)
template <int NT>
XOLOTL_FORCEINLINE void group_tokens(__m256i (&acc)[NT][2], const block_q8_K* const* y, int i, int off, __m256i g0,
                                     __m256i s0, __m256i c0, __m256i g1, __m256i s1, __m256i c1) {
    for (int t = 0; t < NT; ++t) {
        const int8_t* yq = y[t][i].qs + off;
        acc[t][0] = iq_acc(acc[t][0], _mm256_maddubs_epi16(g0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) yq), s0)), c0);
        acc[t][1] = iq_acc(acc[t][1], _mm256_maddubs_epi16(g1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (yq + 32)), s1)), c1);
    }
}

template <int NT, int kAcc>
inline void block_finish(__m256 (&accf)[NT], const __m256i (&acc)[NT][kAcc], const block_q8_K* const* y, int i, float dx) {
    for (int t = 0; t < NT; ++t) {
        if constexpr (kAcc == 2) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d),
                                      _mm256_cvtepi32_ps(_mm256_add_epi32(acc[t][0], acc[t][1])), accf[t]);
        } else {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(acc[t][0]), accf[t]);
        }
    }
}

template <int NT, bool Exact = false>
inline void row_dot_iq3s(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    constexpr int kAcc = NT <= 2 ? 2 : 1;
    const SgnConsts k;
    const __m256i shl = _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1), shr = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i bit8 = _mm256_set1_epi32(0x100);
    const __m128i m4 = _mm_set1_epi8(0xf), m1 = _mm_set1_epi8(1);
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt32<21>::bytes;
        rows_ahead(blk + prefetch_ahead);
        // half 2j + h takes nibble h of scales[j], as 2 * nibble + 1
        alignas(16) int16_t scl[8];
        const __m128i s = _mm_cvtsi32_si128((int) u32(blk + 106));
        const __m128i nib = _mm_unpacklo_epi8(_mm_and_si128(s, m4), _mm_and_si128(_mm_srli_epi16(s, 4), m4));
        _mm_store_si128((__m128i*) scl, _mm_cvtepu8_epi16(_mm_add_epi8(_mm_add_epi8(nib, nib), m1)));
        __m256i acc[NT][kAcc];
        for (int t = 0; t < NT; ++t) {
            acc[t][0] = _mm256_setzero_si256();
            if constexpr (kAcc == 2) acc[t][1] = _mm256_setzero_si256();
        }
        for (int j = 0; j < 4; ++j) {
            const uint8_t* q = blk + 2 + 16 * j;
            // bit k of qh[2j] (qh[2j + 1]) is bit 8 of index k of the first (second) half
            const __m256i hw = _mm256_set1_epi32((int) u16(blk + 66 + 2 * j));
            const __m256i i0 = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q)),
                                               _mm256_and_si256(_mm256_sllv_epi32(hw, shl), bit8));
            const __m256i i1 = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (q + 8))),
                                               _mm256_and_si256(_mm256_srlv_epi32(hw, shr), bit8));
            const __m256i g0 = _mm256_i32gather_epi32((const int*) iq3s_grid, i0, 4);
            const __m256i g1 = _mm256_i32gather_epi32((const int*) iq3s_grid, i1, 4);
            if constexpr (kAcc == 2) {
                group_tokens<NT>(acc, y, i, 64 * j, g0, sgn_at(blk + 74 + 8 * j, k.spread, k.bsel, k.one8),
                                 _mm256_set1_epi16(scl[2 * j]), g1, sgn_at(blk + 78 + 8 * j, k.spread, k.bsel, k.one8),
                                 _mm256_set1_epi16(scl[2 * j + 1]));
            } else {
                half_tokens<NT>(acc, y, i, 64 * j, g0, sgn_at(blk + 74 + 8 * j, k.spread, k.bsel, k.one8),
                                _mm256_set1_epi16(scl[2 * j]));
                half_tokens<NT>(acc, y, i, 64 * j + 32, g1, sgn_at(blk + 78 + 8 * j, k.spread, k.bsel, k.one8),
                                _mm256_set1_epi16(scl[2 * j + 1]));
            }
        }
        block_finish<NT, kAcc>(accf, acc, y, i, Exact ? h2f(u16(blk)) : h2f(u16(blk)) * Fmt32<21>::K);
    }
    if constexpr (Exact) {
        for (int t = 0; t < NT; ++t) res[t] = Fmt32<21>::K * hsum8_ggml(accf[t]);
    } else {
        for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
    }
}

template <int NT, bool Exact = false>
inline void row_dot_iq3xxs(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    constexpr int kAcc = NT <= 2 ? 2 : 1;
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt32<18>::bytes;
        rows_ahead(blk + prefetch_ahead);
        __m256i acc[NT][kAcc];
        for (int t = 0; t < NT; ++t) {
            acc[t][0] = _mm256_setzero_si256();
            if constexpr (kAcc == 2) acc[t][1] = _mm256_setzero_si256();
        }
        for (int j = 0; j < 4; ++j) {
            const uint8_t* q = blk + 2 + 16 * j;
            const uint32_t w0 = u32(blk + 66 + 8 * j), w1 = u32(blk + 70 + 8 * j);   // the halves' sign/scale words
            const __m256i g0 = _mm256_i32gather_epi32((const int*) iq3xxs_grid,
                                                      _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q)), 4);
            const __m256i g1 = _mm256_i32gather_epi32((const int*) iq3xxs_grid,
                                                      _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (q + 8))), 4);
            const __m256i s0 = _mm256_set_epi64x((long long) even_signs.v[(w0 >> 21) & 127], (long long) even_signs.v[(w0 >> 14) & 127],
                                                 (long long) even_signs.v[(w0 >> 7) & 127], (long long) even_signs.v[w0 & 127]);
            if constexpr (kAcc == 2) {
                const __m256i s1 = _mm256_set_epi64x((long long) even_signs.v[(w1 >> 21) & 127], (long long) even_signs.v[(w1 >> 14) & 127],
                                                     (long long) even_signs.v[(w1 >> 7) & 127], (long long) even_signs.v[w1 & 127]);
                group_tokens<NT>(acc, y, i, 64 * j, g0, s0, sc32(2 * (int) (w0 >> 28) + 1), g1, s1, sc32(2 * (int) (w1 >> 28) + 1));
            } else {
                half_tokens<NT>(acc, y, i, 64 * j, g0, s0, sc32(2 * (int) (w0 >> 28) + 1));
                const __m256i s1 = _mm256_set_epi64x((long long) even_signs.v[(w1 >> 21) & 127], (long long) even_signs.v[(w1 >> 14) & 127],
                                                     (long long) even_signs.v[(w1 >> 7) & 127], (long long) even_signs.v[w1 & 127]);
                half_tokens<NT>(acc, y, i, 64 * j + 32, g1, s1, sc32(2 * (int) (w1 >> 28) + 1));
            }
        }
        block_finish<NT, kAcc>(accf, acc, y, i, Exact ? h2f(u16(blk)) : h2f(u16(blk)) * Fmt32<18>::K);
    }
    if constexpr (Exact) {
        for (int t = 0; t < NT; ++t) res[t] = Fmt32<18>::K * hsum8_ggml(accf[t]);
    } else {
        for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
    }
}

template <int NT, bool Exact = false>
inline void row_dot_iq2s(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    static const uint8_t k_sc[128] = {   // half H -> scale bytes 2H (lanes 0-7), 2H+1 (lanes 8-15)
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
        8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
        12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15 };
    constexpr int kAcc = NT <= 2 ? 2 : 1;
    const SgnConsts k;
    // lanes 0-3 take the first half's qh byte, 4-7 the second's; index k's bits 8-9 are bits 2k, 2k+1 of it
    const __m256i hsel = _mm256_setr_epi32(0, 0, 0, 0, 8, 8, 8, 8), hsh = _mm256_setr_epi32(8, 6, 4, 2, 8, 6, 4, 2);
    const __m256i m300 = _mm256_set1_epi32(0x300);
    const __m128i m4 = _mm_set1_epi8(0xf), m1 = _mm_set1_epi8(1);
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt32<22>::bytes;
        rows_ahead(blk + prefetch_ahead);
        __m128i st = _mm_set1_epi64x((long long) u64(blk + 74));
        st = _mm_unpacklo_epi8(_mm_and_si128(st, m4), _mm_and_si128(_mm_srli_epi16(st, 4), m4));
        const __m128i scales = _mm_add_epi8(_mm_slli_epi16(st, 1), m1);
        __m256i acc[NT][kAcc];
        for (int t = 0; t < NT; ++t) {
            acc[t][0] = _mm256_setzero_si256();
            if constexpr (kAcc == 2) acc[t][1] = _mm256_setzero_si256();
        }
        for (int j = 0; j < 4; ++j) {
            const __m256i hw = _mm256_srlv_epi32(_mm256_set1_epi32((int) u16(blk + 66 + 2 * j)), hsel);
            const __m256i idx = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (blk + 2 + 8 * j))),
                                                _mm256_and_si256(_mm256_sllv_epi32(hw, hsh), m300));
            const __m256i g0 = _mm256_i32gather_epi64((const long long*) iq2s_grid, _mm256_castsi256_si128(idx), 8);
            const __m256i g1 = _mm256_i32gather_epi64((const long long*) iq2s_grid, _mm256_extracti128_si256(idx, 1), 8);
            if constexpr (kAcc == 2) {
                group_tokens<NT>(acc, y, i, 64 * j,
                                 g0, sgn_at(blk + 34 + 8 * j, k.spread, k.bsel, k.one8),
                                 _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*) k_sc + 2 * j))),
                                 g1, sgn_at(blk + 38 + 8 * j, k.spread, k.bsel, k.one8),
                                 _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*) k_sc + 2 * j + 1))));
            } else {
                half_tokens<NT>(acc, y, i, 64 * j,
                                g0, sgn_at(blk + 34 + 8 * j, k.spread, k.bsel, k.one8),
                                _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*) k_sc + 2 * j))));
                half_tokens<NT>(acc, y, i, 64 * j + 32,
                                g1, sgn_at(blk + 38 + 8 * j, k.spread, k.bsel, k.one8),
                                _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*) k_sc + 2 * j + 1))));
            }
        }
        block_finish<NT, kAcc>(accf, acc, y, i, Exact ? h2f(u16(blk)) : h2f(u16(blk)) * Fmt32<22>::K);
    }
    if constexpr (Exact) {
        for (int t = 0; t < NT; ++t) res[t] = Fmt32<22>::K * hsum8_ggml(accf[t]);
    } else {
        for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
    }
}

// ---- IQ2_XS (17) with ggml's vectorized sign decode (arch/x86/quants.c, ggml_vec_dot_iq2_xs_q8_K):
// the 7-bit sign indices never touch ksigns_iq2xs - the 8th sign bit is reconstructed by parity (two
// shifts, a xor and ggml's bit_helper pshufb) and the per-half sign vectors come out of shuffles of one
// 32-byte load.  The 8 scale bytes become all 16 half-scales with ggml's unpack trick.  The grid lookups
// stay scalar loads into set_epi64x (ggml does the same).  Every token still only pays a load, a sign,
// a maddubs, a madd and an add per half, into alternating accumulators (a single accumulator at NT >= 3).
template <int NT, bool Exact = false>
inline void row_dot_iq2xs(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    static const uint8_t bit_sel[32] = {
        1, 2, 4, 8, 16, 32, 64, (uint8_t) 0x80, 1, 2, 4, 8, 16, 32, 64, (uint8_t) 0x80,
        1, 2, 4, 8, 16, 32, 64, (uint8_t) 0x80, 1, 2, 4, 8, 16, 32, 64, (uint8_t) 0x80 };
    static const char shuf_even[32] = {   // sign bits of u16 0,1,2,3 (even bytes of the sign register)
        0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2,
        4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6 };
    static const char shuf_odd[32] = {    // sign bits of u16 4,5,6,7
        8, 8, 8, 8, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 10, 10,
        12, 12, 12, 12, 12, 12, 12, 12, 14, 14, 14, 14, 14, 14, 14, 14 };
    static const uint8_t bit_help[32] = {  // 0x80 when the 4-bit index has odd popcount (parity bit 7)
        0x00, (uint8_t) 0x80, (uint8_t) 0x80, 0x00, (uint8_t) 0x80, 0x00, 0x00, (uint8_t) 0x80,
        (uint8_t) 0x80, 0x00, 0x00, (uint8_t) 0x80, 0x00, (uint8_t) 0x80, (uint8_t) 0x80, 0x00,
        0x00, (uint8_t) 0x80, (uint8_t) 0x80, 0x00, (uint8_t) 0x80, 0x00, 0x00, (uint8_t) 0x80,
        (uint8_t) 0x80, 0x00, 0x00, (uint8_t) 0x80, 0x00, (uint8_t) 0x80, (uint8_t) 0x80, 0x00 };
    static const uint8_t k_sc_shuffle[128] = {  // half h -> scale bytes 2h (lanes 0-7), 2h+1 (lanes 8-15)
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
        6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
        8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
        10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
        12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
        14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15 };
    const __m256i bsel = _mm256_loadu_si256((const __m256i*) bit_sel);
    const __m256i shev = _mm256_loadu_si256((const __m256i*) shuf_even);
    const __m256i shod = _mm256_loadu_si256((const __m256i*) shuf_odd);
    const __m256i bhelp = _mm256_loadu_si256((const __m256i*) bit_help);
    const __m256i m511 = _mm256_set1_epi16(511);
    const __m128i m4 = _mm_set1_epi8(0xf), m1 = _mm_set1_epi8(1);
    const __m256i one8 = _mm256_set1_epi8(1);

    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * 74;
        rows_ahead(blk + prefetch_ahead);
        // the 8 scale bytes -> 16 half-scales of 2*s+1, interleaved [a0, b0, a1, b1, ...] (ggml's unpack)
        __m128i st = _mm_set1_epi64x((long long) u64(blk + 66));
        st = _mm_unpacklo_epi8(_mm_and_si128(st, m4), _mm_and_si128(_mm_srli_epi16(st, 4), m4));
        const __m128i scales = _mm_add_epi8(_mm_slli_epi16(st, 1), m1);
        constexpr int kAcc = NT <= 2 ? 2 : 1;
        __m256i acc[NT][kAcc];
        for (int t = 0; t < NT; ++t)
            for (int c = 0; c < kAcc; ++c) acc[t][c] = _mm256_setzero_si256();
        for (int jj = 0; jj < 2; ++jj) {   // 128 values (16 u16) per step
            const __m256i q2 = _mm256_loadu_si256((const __m256i*) (blk + 2 + 32 * jj));
            const __m256i p7 = _mm256_srli_epi16(q2, 9);              // 7 sign bits per u16, even bytes
            const __m256i p3 = _mm256_srli_epi16(q2, 13);             // sign index bits 4-6
            const __m256i fsb = _mm256_or_si256(p7,
                _mm256_shuffle_epi8(bhelp, _mm256_xor_si256(p7, p3)));  // + the parity sign bit 7
            const __m256i s01 = _mm256_broadcastsi128_si256(_mm256_castsi256_si128(fsb)); // u16 0-7
            const __m256i s23 = _mm256_broadcastsi128_si256(_mm256_extracti128_si256(fsb, 1)); // u16 8-15
            alignas(32) uint16_t gi[16];
            _mm256_store_si256((__m256i*) gi, _mm256_and_si256(q2, m511));
            for (int h = 0; h < 4; ++h) {   // the four 32-value halves of this group
                const int H = 4 * jj + h;   // global half index -> scales byte pair
                const __m256i g = _mm256_set_epi64x((long long) iq2xs_grid[gi[4 * h + 3]],
                                                   (long long) iq2xs_grid[gi[4 * h + 2]],
                                                   (long long) iq2xs_grid[gi[4 * h + 1]],
                                                   (long long) iq2xs_grid[gi[4 * h]]);
                const __m256i sb = _mm256_shuffle_epi8(h < 2 ? s01 : s23, (h & 1) ? shod : shev);
                const __m256i sgn = _mm256_or_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(sb, bsel), bsel), one8);
                const __m256i sc = _mm256_cvtepi8_epi16(
                    _mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*) k_sc_shuffle + H)));
                const int off = 128 * jj + 32 * h;
                const int slot = kAcc == 2 ? (h & 1) : 0;
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + off));
                    const __m256i ys = _mm256_sign_epi8(yv, sgn);
                    acc[t][slot] = iq_acc(acc[t][slot], _mm256_maddubs_epi16(g, ys), sc);
                }
            }
        }
        const float dx = Exact ? h2f(u16(blk)) : h2f(u16(blk)) * 0.125f;
        for (int t = 0; t < NT; ++t) {
            const __m256i sum = kAcc == 2 ? _mm256_add_epi32(acc[t][0], acc[t][1]) : acc[t][0];
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sum), accf[t]);
        }
    }
    if constexpr (Exact) {
        for (int t = 0; t < NT; ++t) res[t] = 0.125f * hsum8_ggml(accf[t]);
    } else {
        for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
    }
}

template <int TY, int NT, int M, bool Exact = false>
inline void row_dot_any(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    if constexpr (TY == 17)                 row_dot_iq2xs<NT, Exact>(row, nblocks, y, res);
    else if constexpr (TY == 21 && M == 1) row_dot_iq3s<NT, Exact>(row, nblocks, y, res);
    else if constexpr (TY == 18 && M == 1) row_dot_iq3xxs<NT, Exact>(row, nblocks, y, res);
    else if constexpr (TY == 22 && M == 1) row_dot_iq2s<NT, Exact>(row, nblocks, y, res);
    else                                    row_dot<TY, NT, Exact>(row, nblocks, y, res);
}

// Gathered grid rows pay on Intel performance cores and lose on efficient ones (core type 0x20 in CPUID leaf 0x1a) and on
// other vendors' cores: a hybrid part reads the calling thread's core type again every 64 calls, as the OS may move it.
// The base build never gathers.
inline bool core_gathers_fast() {
    unsigned r[4] = {0, 0, 0, 0};
    platform::cpuid(0x1a, 0, r);
    return (r[0] >> 24) != 0x20;
}

inline bool gather_here() {
#if XOLOTL_IQ_VNNI
    static const int kind = [] {   // 0: every core gathers fast, 1: no core does, 2: hybrid
        unsigned r[4] = {0, 0, 0, 0};
        platform::cpuid(0, 0, r);
        if (r[1] != 0x756e6547u) return 1;   // not "GenuineIntel": other vendors' gathers lose to the halves
        if (r[0] < 0x1a) return 0;
        platform::cpuid(7, 0, r);
        if (((r[3] >> 15) & 1u) != 0) return 2;
        return core_gathers_fast() ? 0 : 1;
    }();
    if (kind != 2) return kind == 0;
    thread_local int left = 0;
    thread_local bool fast = true;
    if (--left < 0) {
        fast = core_gathers_fast();
        left = 63;
    }
    return fast;
#else
    return false;
#endif
}

inline int rows_mode() { return gather_here() ? 1 : 0; }

template <int TY, int NT, int M>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff,
             int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot_any<TY, NT, M>(blob + (size_t) r * gu_row, nb, y, g);
        row_dot_any<TY, NT, M>(blob + up_off + (size_t) r * gu_row, nb, y, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int TY, int NT, int M, bool Exact = false>
void dot_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot_any<TY, NT, M, Exact>(w + (size_t) r * row_bytes, n / QK_K, y, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

template <int TY, int M>
void gu_rows_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    // Eight tokens a pass decode each weight block once for all of them (a window's tokens, or a prompt's, on the
    // pool's eight-token jobs); a narrower tile decodes it again for the next tokens.
    for (int t0 = 0; t0 < nt;) {
        const int k = nt - t0 < 8 ? nt - t0 : 8;
        switch (k) {
            case 1: gu_rows<TY, 1, M>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 2: gu_rows<TY, 2, M>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 3: gu_rows<TY, 3, M>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 4: gu_rows<TY, 4, M>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 5: gu_rows<TY, 5, M>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 6: gu_rows<TY, 6, M>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 7: gu_rows<TY, 7, M>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 8: gu_rows<TY, 8, M>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            default: break;
        }
        t0 += k;
    }
}

template <int TY, int M, bool Exact = false>
void dot_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
                 int r1) {
    if (nt <= 0 || r0 >= r1) return;
    // Eight tokens a pass decode each weight block once for all of them; single int32 accumulators at NT >= 3
    // keep the inner token sweep in registers through NT = 8 for both M == 0 and M == 1.
    for (int t0 = 0; t0 < nt;) {
        const int rem = nt - t0;
        const int k = rem > 8 ? 8 : rem;
        switch (k) {
            case 1: dot_rows<TY, 1, M, Exact>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 2: dot_rows<TY, 2, M, Exact>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 3: dot_rows<TY, 3, M, Exact>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 4: dot_rows<TY, 4, M, Exact>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 5: dot_rows<TY, 5, M, Exact>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 6: dot_rows<TY, 6, M, Exact>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 7: dot_rows<TY, 7, M, Exact>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 8: dot_rows<TY, 8, M, Exact>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            default: break;
        }
        t0 += k;
    }
}

// ---- IQ4_NL (type 20): 32-value blocks of 18 bytes (f16 d + 16 nibble bytes) against Q8_0 activations.
// ggml-cpu's own AVX-2 dot (ggml_vec_dot_iq4_nl_q8_0) is single-token: every token redoes the nibble ->
// kvalues_iq4nl pshufb decode.  Here each block is decoded once for all tokens, and a pass takes several rows at once:
// the rows share the tokens' activation loads and each row sums on its own chain.  The tokens' scales are converted
// once per call.  The madd build multiplies |w| by the activation signed like w; the VNNI build takes w + 128 as the
// unsigned operand and starts each four-wise sum at -128 times the activations' four-wise sum: the same integers for
// every code the Q8_0 quantizer writes (-127..127), without the two sign steps.  The arithmetic is ggml's - only the
// order of the float additions differs, and a row adds its blocks in the same order for any pass width and any number
// of tokens.
constexpr int iq4nl_max_blocks = 64;

#if XOLOTL_IQ_VNNI
// kvalues_iq4nl + 128: the weights as the unsigned operand of the VNNI dot
alignas(16) constexpr uint8_t iq4nl_values[16] = {1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241};
#else
const int8_t* const iq4nl_values = kvalues_iq4nl;
#endif

// R rows from row0 against NT tokens.  `pf` walks the call's bytes `prefetch_ahead` ahead of the reads, one prefetch per
// 64-byte line.
template <int R, int NT>
inline void iq4nl_pass(const uint8_t* row0, size_t row_bytes, int nb, const block_q8_0* const* y, const float* dy,
                       const __m256i* seed, float* const* out, int r, const uint8_t*& pf) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) iq4nl_values));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);   // values 0..15 in the low lane, 16..31 high
#if !XOLOTL_IQ_VNNI
    (void) seed;
#endif
    __m256 acc[R][NT];
    for (int i = 0; i < R; ++i)
        for (int t = 0; t < NT; ++t) acc[i][t] = _mm256_setzero_ps();
    if constexpr (R == 1) {
        (void) row_bytes;
        for (int ib = 0; ib < nb; ++ib) {
            for (const uint8_t* lim = row0 + (size_t) (ib + 1) * sizeof(block_iq4_nl) + prefetch_ahead; pf < lim; pf += 64)
                _mm_prefetch((const char*) pf, _MM_HINT_T0);
            const uint8_t* blk = row0 + (size_t) ib * sizeof(block_iq4_nl);
            const __m256i bits = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (blk + 2)));
            const __m256i q4 = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srlv_epi32(bits, nibble), m4b));
            // lane 0 of the conversion is d; the other lanes hold nibble bytes and are not used
            const __m256 dx = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i*) blk)));
#if XOLOTL_IQ_VNNI
            for (int t = 0; t < NT; ++t) {
                const __m256i q8_t = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                const __m256 dyv_t = _mm256_broadcast_ss(dy + t * iq4nl_max_blocks + ib);
                const __m256i p = _mm256_dpbusd_avx_epi32(seed[t * iq4nl_max_blocks + ib], q4, q8_t);
                acc[0][t] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dyv_t), _mm256_cvtepi32_ps(p), acc[0][t]);
            }
#else
            const __m256i aq = _mm256_sign_epi8(q4, q4);   // |w|: the unsigned operand of maddubs
            for (int t = 0; t < NT; ++t) {
                const __m256i q8_t = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                const __m256 dyv_t = _mm256_broadcast_ss(dy + t * iq4nl_max_blocks + ib);
                const __m256i p = iq_dot4(aq, _mm256_sign_epi8(q8_t, q4));
                acc[0][t] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dyv_t), _mm256_cvtepi32_ps(p), acc[0][t]);
            }
#endif
        }
    } else {
        for (int ib = 0; ib < nb; ++ib) {
            for (const uint8_t* lim = row0 + (size_t) (ib + 1) * R * sizeof(block_iq4_nl) + prefetch_ahead; pf < lim; pf += 64)
                _mm_prefetch((const char*) pf, _MM_HINT_T0);
            __m256i q8[NT];
            __m256 dyv[NT];
            for (int t = 0; t < NT; ++t) {
                q8[t] = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                dyv[t] = _mm256_broadcast_ss(dy + t * iq4nl_max_blocks + ib);
            }
            for (int i = 0; i < R; ++i) {
                const uint8_t* blk = row0 + (size_t) i * row_bytes + (size_t) ib * sizeof(block_iq4_nl);
                const __m256i bits = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (blk + 2)));
                const __m256i q4 = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srlv_epi32(bits, nibble), m4b));
                // lane 0 of the conversion is d; the other lanes hold nibble bytes and are not used
                const __m256 dx = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i*) blk)));
#if XOLOTL_IQ_VNNI
                for (int t = 0; t < NT; ++t) {
                    const __m256i p = _mm256_dpbusd_avx_epi32(seed[t * iq4nl_max_blocks + ib], q4, q8[t]);
                    acc[i][t] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dyv[t]), _mm256_cvtepi32_ps(p), acc[i][t]);
                }
#else
                const __m256i aq = _mm256_sign_epi8(q4, q4);   // |w|: the unsigned operand of maddubs
                for (int t = 0; t < NT; ++t) {
                    const __m256i p = iq_dot4(aq, _mm256_sign_epi8(q8[t], q4));
                    acc[i][t] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dyv[t]), _mm256_cvtepi32_ps(p), acc[i][t]);
                }
#endif
            }
        }
    }
    for (int i = 0; i < R; ++i)
        for (int t = 0; t < NT; ++t) out[t][r + i] = hsum8(acc[i][t]);
}

// Rows [r0, r1) in passes of R; n / 32 <= iq4nl_max_blocks (iq4nl256_fits).
template <int R, int NT>
void iq4nl_rows(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, float* const* out,
                int r0, int r1) {
    const int nb = n / QK4_NL;
    alignas(32) float dy[NT * iq4nl_max_blocks];
#if XOLOTL_IQ_VNNI
    __m256i seed[NT * iq4nl_max_blocks];
    const __m256i bias = _mm256_set1_epi8((char) 0x80);
#else
    const __m256i* seed = nullptr;
#endif
    for (int t = 0; t < NT; ++t)
        for (int ib = 0; ib < nb; ++ib) {
            dy[t * iq4nl_max_blocks + ib] = h2f(y[t][ib].d);
#if XOLOTL_IQ_VNNI
            const __m256i q8 = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
            seed[t * iq4nl_max_blocks + ib] =
                _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), bias, q8));
#endif
        }
    const uint8_t* pf = (const uint8_t*) ((uintptr_t) (w + (size_t) r0 * row_bytes + prefetch_ahead) & ~(uintptr_t) 63);
    int r = r0;
    for (; r + R <= r1; r += R) iq4nl_pass<R, NT>(w + (size_t) r * row_bytes, row_bytes, nb, y, dy, seed, out, r, pf);
    if constexpr (R > 1) {
        for (; r < r1; ++r) iq4nl_pass<1, NT>(w + (size_t) r * row_bytes, row_bytes, nb, y, dy, seed, out, r, pf);
    }
}

}  // namespace

void XOLOTL_IQ_EXPORT(iq256_gu_rows)(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    XOLOTL_IQ_EXPORT(iq256_gu_rows_mode)(rows_mode(), type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void XOLOTL_IQ_EXPORT(iq256_gu_rows_mode)(int mode, int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                                          const void* const* act, int nt, float* const* ff, int r0, int r1) {
    const int m = (type == 18 || type == 21 || type == 22) ? mode : 0;
    switch (type * 4 + m) {
        case 16 * 4: gu_rows_nt<16, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 17 * 4: gu_rows_nt<17, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18 * 4: gu_rows_nt<18, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18 * 4 + 1: gu_rows_nt<18, 1>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21 * 4: gu_rows_nt<21, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21 * 4 + 1: gu_rows_nt<21, 1>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22 * 4: gu_rows_nt<22, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22 * 4 + 1: gu_rows_nt<22, 1>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 23 * 4: gu_rows_nt<23, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}

void XOLOTL_IQ_EXPORT(iq256_rows)(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    XOLOTL_IQ_EXPORT(iq256_rows_mode)(rows_mode(), type, w, row_bytes, n, act, nt, out, r0, r1);
}

void XOLOTL_IQ_EXPORT(iq256_rows_mode)(int mode, int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                                       int nt, float* const* out, int r0, int r1) {
    const int m = (type == 18 || type == 21 || type == 22) ? mode : 0;
    switch (type * 4 + m) {
        case 16 * 4: dot_rows_nt<16, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17 * 4: dot_rows_nt<17, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18 * 4: dot_rows_nt<18, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18 * 4 + 1: dot_rows_nt<18, 1>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21 * 4: dot_rows_nt<21, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21 * 4 + 1: dot_rows_nt<21, 1>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22 * 4: dot_rows_nt<22, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22 * 4 + 1: dot_rows_nt<22, 1>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 23 * 4: dot_rows_nt<23, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

void XOLOTL_IQ_EXPORT(iq_exact_256_rows)(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                                         int nt, float* const* out, int r0, int r1) {
    const int m = (type == 18 || type == 21 || type == 22) ? rows_mode() : 0;
    switch (type * 4 + m) {
        case 16 * 4: dot_rows_nt<16, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17 * 4: dot_rows_nt<17, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18 * 4: dot_rows_nt<18, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18 * 4 + 1: dot_rows_nt<18, 1, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21 * 4: dot_rows_nt<21, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21 * 4 + 1: dot_rows_nt<21, 1, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22 * 4: dot_rows_nt<22, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22 * 4 + 1: dot_rows_nt<22, 1, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 23 * 4: dot_rows_nt<23, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

void XOLOTL_IQ_EXPORT(iq4nl256_down_rows)(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out,
                        int r0, int r1) {
    if (nt <= 0) return;
    // the tokens' block scales are held on the stack: rows of at most iq4nl_max_blocks blocks (iq4nl256_fits)
    if (n < 0 || n % QK4_NL != 0 || n / QK4_NL > iq4nl_max_blocks) {
        xolotl::log::error("xolotl", "iq4nl256_down_rows: rows of %d values; at most %d, in blocks of %d", n,
                           iq4nl_max_blocks * QK4_NL, QK4_NL);
        std::exit(1);
    }
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int k = nt - t0 < 8 ? nt - t0 : 8;
        const block_q8_0* y[8];
        // k is at most 8; the second bound lets an LTO build see that y holds the copy
        for (int t = 0; t < k && t < 8; ++t) y[t] = (const block_q8_0*) hq[t0 + t];
        switch (k) {
            case 1: iq4nl_rows<4, 1>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 2: iq4nl_rows<2, 2>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 3: iq4nl_rows<2, 3>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 4: iq4nl_rows<1, 4>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 5: iq4nl_rows<1, 5>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 6: iq4nl_rows<1, 6>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 7: iq4nl_rows<1, 7>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 8: iq4nl_rows<1, 8>(w, row_bytes, n, y, out + t0, r0, r1); break;
            default: break;
        }
    }
}

}  // namespace xolotl::kernels::cpu
