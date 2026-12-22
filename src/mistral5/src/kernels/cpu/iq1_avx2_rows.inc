// src/kernels/cpu/iq1_avx2_rows.inc - shared body of the AVX-2 (iq1_avx2.cpp) and AVX-VNNI + BMI2 (iq1_avx2_vnni.cpp)
// multi-token dot products for IQ1_S (19) and IQ1_M (29), bit-exact against ggml-cpu's single-token AVX-2 vec_dot.
//
// Each 32-value sub-block looks up four 8-weight rows from iq1s_grid once and selects its scale via SIMD shuffle,
// then sweeps all tokens in the tile while preserving every integer sum and float FMA order.

namespace basalt::kernels::cpu {
namespace {

static_assert(QK_K == 256, "IQ1 kernels assume 256-value superblocks");
constexpr int kIq1PrefetchAhead = 2048;

inline float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}

inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// Accumulate 32 scaled q8_K values into `acc` using signed byte selector `sgn` (in {-1,0,+1} or {-1,+1}) and
// unsigned odd scale bytes `vsc8` (in {1,3,...,15}).
// - AVX-VNNI: vpdpbusd accumulates directly into 8x int32 lanes.
// - Plain AVX2: vpmaddubsw yields 16x int16 pair sums in [-3840, +3810]; summing all 8 sub-blocks stays within
//   [-30720, +30480] (no int16 overflow), and one vpmaddwd with ones widens to exact 8x int32 per superblock.
BASALT_FORCEINLINE __m256i iq1_sub_acc(__m256i acc, __m256i q8b, __m256i sgn, __m256i vsc8) {
#if BASALT_IQ1_VNNI
    return _mm256_dpbusd_avx_epi32(acc, vsc8, _mm256_sign_epi8(q8b, sgn));
#else
    return _mm256_add_epi16(acc, _mm256_maddubs_epi16(vsc8, _mm256_sign_epi8(q8b, sgn)));
#endif
}

#if BASALT_IQ1_VNNI
BASALT_FORCEINLINE __m256i iq1_acc_merge(__m256i a, __m256i b) { return _mm256_add_epi32(a, b); }
#endif

BASALT_FORCEINLINE __m256i iq1_acc_to_i32(__m256i acc) {
#if BASALT_IQ1_VNNI
    return acc;
#else
    return _mm256_madd_epi16(acc, _mm256_set1_epi16(1));
#endif
}

// Zero-header compile-time unroll so epilogue loops index YMM register arrays by constant index without stack spills.
template<int I, int N, typename Fn>
BASALT_FORCEINLINE void unroll_range(Fn&& fn) {
    if constexpr (I < N) {
        fn.template operator()<I>();
        unroll_range<I + 1, N>(fn);
    } else {
        (void) fn;
    }
}

// Superblock FP32 accumulators: kept in YMM registers for small NT and in an L1 stack array (touched once per
// superblock) for wider tiles so the hot sub-block loop keeps all integer accumulators in registers without spills.
template<int NT, bool Stack>
struct Acc8 {
    __m256 v[NT];
    BASALT_FORCEINLINE void zero() {
        const __m256 z = _mm256_setzero_ps();
        unroll_range<0, NT>([&]<int T>() { v[T] = z; });
    }
    template<int T>
    BASALT_FORCEINLINE void fmadd(__m256 a, __m256 b) {
        v[T] = _mm256_fmadd_ps(a, b, v[T]);
    }
    template<int T>
    BASALT_FORCEINLINE __m256 load() const {
        return v[T];
    }
};

template<int NT>
struct Acc8<NT, true> {
    alignas(32) float v[NT][8];
    BASALT_FORCEINLINE void zero() {
        const __m256 z = _mm256_setzero_ps();
        unroll_range<0, NT>([&]<int T>() { _mm256_store_ps(v[T], z); });
    }
    template<int T>
    BASALT_FORCEINLINE void fmadd(__m256 a, __m256 b) {
        _mm256_store_ps(v[T], _mm256_fmadd_ps(a, b, _mm256_load_ps(v[T])));
    }
    template<int T>
    BASALT_FORCEINLINE __m256 load() const {
        return _mm256_load_ps(v[T]);
    }
};

// Compile-time shuffle masks selecting each sub-block's scale byte from a superblock scale vector:
// - IQ1_S: ls16 broadcast to both 128-bit lanes has ls[ib] at byte 2*ib.
// - IQ1_M: scv has even sub-blocks at bytes 0,2,4,6 and odd sub-blocks at bytes 8,10,12,14 in each lane.
struct Iq1sScaleIdx {
    alignas(32) uint8_t v[QK_K / 32][32];
    constexpr Iq1sScaleIdx() : v{} {
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const uint8_t idx = (uint8_t) (2 * ib);
            for (int k = 0; k < 32; ++k) v[ib][k] = idx;
        }
    }
};
static constexpr Iq1sScaleIdx kIq1sScaleIdx{};

struct Iq1mScaleIdx {
    alignas(32) uint8_t v[QK_K / 32][32];
    constexpr Iq1mScaleIdx() : v{} {
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const uint8_t idx = (uint8_t) ((ib & 1) * 8 + (ib & 6));
            for (int k = 0; k < 32; ++k) v[ib][k] = idx;
        }
    }
};
static constexpr Iq1mScaleIdx kIq1mScaleIdx{};

BASALT_FORCEINLINE __m256i iq1s_vls(__m256i ls_vec, int ib) {
    return _mm256_shuffle_epi8(ls_vec, _mm256_load_si256((const __m256i*) kIq1sScaleIdx.v[ib]));
}

BASALT_FORCEINLINE __m256i iq1m_vsc8(__m256i scv, int ib) {
    return _mm256_shuffle_epi8(scv, _mm256_load_si256((const __m256i*) kIq1mScaleIdx.v[ib]));
}

BASALT_FORCEINLINE __m256i decode_iq1s_q1b(const uint8_t* qs, uint16_t h) {
#if BASALT_IQ1_BMI2
    uint32_t qs4;
    std::memcpy(&qs4, qs, 4);
    const uint64_t idx = _pdep_u64(qs4, 0x00ff00ff00ff00ffULL) | _pdep_u64(h, 0x0700070007000700ULL);
    return _mm256_set_epi64x(
        (int64_t) iq1s_grid[idx >> 48], (int64_t) iq1s_grid[(idx >> 32) & 0xffff],
        (int64_t) iq1s_grid[(idx >> 16) & 0xffff], (int64_t) iq1s_grid[idx & 0xffff]);
#else
    return _mm256_set_epi64x(
        (int64_t) iq1s_grid[qs[3] | ((h >> 1) & 0x700)],
        (int64_t) iq1s_grid[qs[2] | ((h << 2) & 0x700)],
        (int64_t) iq1s_grid[qs[1] | ((h << 5) & 0x700)],
        (int64_t) iq1s_grid[qs[0] | ((h << 8) & 0x700)]);
#endif
}

// ---- IQ1_S x Q8_K (ggml_vec_dot_iq1_s_q8_K)
template<int NT>
BASALT_NOINLINE void iq1s_rows_nt(const uint8_t* w, size_t row_bytes, int nb, int nsub, const void* const* act,
                                  float* const* out, int r0, int r1) {
    const block_q8_K* y_base[NT];
    float* out_p[NT];
    unroll_range<0, NT>([&]<int T>() {
        y_base[T] = (const block_q8_K*) act[T];
        out_p[T] = out[T];
    });
    const uint8_t* w_row = w + (size_t) r0 * row_bytes;
    for (int r = r0; r < r1; ++r, w_row += row_bytes) {
        const block_iq1_s* xi = (const block_iq1_s*) w_row;
        const block_q8_K* y[NT];
        unroll_range<0, NT>([&]<int T>() { y[T] = y_base[T]; });
        Acc8<NT, (NT >= 5)> accum;
        accum.zero();
        float accum1[NT];
        unroll_range<0, NT>([&]<int T>() { accum1[T] = 0.f; });

        for (int i = 0; i < nb; ++i, ++xi) {
            _mm_prefetch((const char*) xi + kIq1PrefetchAhead, _MM_HINT_T0);
            const float xd = h2f(xi->d);
            const __m128i qh16 = _mm_loadu_si128((const __m128i*) xi->qh);
            const __m128i one16 = _mm_set1_epi16(1);
            const __m128i ls16 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qh16, 11), _mm_set1_epi16(14)), one16);
            const __m256i ls_vec = _mm256_broadcastsi128_si256(ls16);

            __m256i sumi[NT];
            const uint8_t* qs = xi->qs;
            const uint16_t* qh = xi->qh;

#if BASALT_IQ1_VNNI
            if constexpr (NT <= 2) {
                // Two independent accumulator chains per token hide vpdpbusd latency across sub-block pairs.
                __m256i sumi0[NT], sumi1[NT];
                unroll_range<0, NT>([&]<int T>() {
                    sumi0[T] = _mm256_setzero_si256();
                    sumi1[T] = _mm256_setzero_si256();
                });
                for (int ib = 0; ib < nsub; ib += 2) {
                    const __m256i q1b0 = decode_iq1s_q1b(qs, qh[ib]);
                    const __m256i vls0 = iq1s_vls(ls_vec, ib);
                    const __m256i q1b1 = decode_iq1s_q1b(qs + 4, qh[ib + 1]);
                    const __m256i vls1 = iq1s_vls(ls_vec, ib + 1);
                    qs += 8;
                    const int q8_off = ib * 32;
                    unroll_range<0, NT>([&]<int T>() {
                        const __m256i q8b0 = _mm256_loadu_si256((const __m256i*) (y[T]->qs + q8_off));
                        const __m256i q8b1 = _mm256_loadu_si256((const __m256i*) (y[T]->qs + q8_off + 32));
                        sumi0[T] = iq1_sub_acc(sumi0[T], q8b0, q1b0, vls0);
                        sumi1[T] = iq1_sub_acc(sumi1[T], q8b1, q1b1, vls1);
                    });
                }
                unroll_range<0, NT>([&]<int T>() { sumi[T] = iq1_acc_to_i32(iq1_acc_merge(sumi0[T], sumi1[T])); });
            } else
#endif
            {
                unroll_range<0, NT>([&]<int T>() { sumi[T] = _mm256_setzero_si256(); });
                for (int ib = 0; ib < nsub; ++ib) {
                    const __m256i q1b = decode_iq1s_q1b(qs, qh[ib]);
                    const __m256i vls = iq1s_vls(ls_vec, ib);
                    qs += 4;
                    const int q8_off = ib * 32;
                    unroll_range<0, NT>([&]<int T>() {
                        const __m256i q8b = _mm256_loadu_si256((const __m256i*) (y[T]->qs + q8_off));
                        sumi[T] = iq1_sub_acc(sumi[T], q8b, q1b, vls);
                    });
                }
                unroll_range<0, NT>([&]<int T>() { sumi[T] = iq1_acc_to_i32(sumi[T]); });
            }

            // Signed sub-block scales dls[ib] = (qh[ib] & 0x8000 ? -1 : +1) * ls[ib], duplicated across each pair
            // of bsums so one vpmaddwd sums all 16 bsums * dls per token.
            const __m128i dls16 = _mm_sign_epi16(_mm256_castsi256_si128(ls_vec), _mm_or_si128(qh16, one16));
            const __m256i dls_pairs =
                _mm256_set_m128i(_mm_unpackhi_epi16(dls16, dls16), _mm_unpacklo_epi16(dls16, dls16));
            unroll_range<0, NT>([&]<int T>() {
                const float d = y[T]->d * xd;
                accum.template fmadd<T>(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[T]));
                const __m256i bprod = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*) y[T]->bsums), dls_pairs);
                __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(bprod), _mm256_extracti128_si256(bprod, 1));
                s4 = _mm_add_epi32(s4, _mm_unpackhi_epi64(s4, s4));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 1));
#if defined(__FMA__)
                accum1[T] = _mm_cvtss_f32(
                    _mm_fmadd_ss(_mm_set_ss(d), _mm_set_ss((float) _mm_cvtsi128_si32(s4)), _mm_set_ss(accum1[T])));
#else
                accum1[T] += d * (float) _mm_cvtsi128_si32(s4);
#endif
                ++y[T];
            });
        }
        unroll_range<0, NT>([&]<int T>() { out_p[T][r] = hsum_float_8(accum.template load<T>()) + IQ1S_DELTA * accum1[T]; });
    }
}

// ---- IQ1_M x Q8_K (ggml_vec_dot_iq1_m_q8_K)
struct alignas(32) Iq1mSub {
    __m256i q1b;
    __m256i delta;
};

BASALT_FORCEINLINE void decode_iq1m_q1b_delta(const uint8_t* qs, const uint8_t* qh, __m256i mone8, __m256i& q1b,
                                              __m256i& delta) {
#if BASALT_IQ1_BMI2
    uint32_t qs4;
    uint16_t qh2;
    std::memcpy(&qs4, qs, 4);
    std::memcpy(&qh2, qh, 2);
    const uint64_t idx =
        _pdep_u64(qs4, 0x00ff00ff00ff00ffULL) | _pdep_u64(qh2 & 0x7777u, 0x0f000f000f000f00ULL);
    q1b = _mm256_set_epi64x(
        (int64_t) iq1s_grid[idx >> 48], (int64_t) iq1s_grid[(idx >> 32) & 0xffff],
        (int64_t) iq1s_grid[(idx >> 16) & 0xffff], (int64_t) iq1s_grid[idx & 0xffff]);
    const uint32_t dsign = (uint32_t) _pdep_u64(qh2 & 0x8888u, 0xf0f0f0f0ULL);
    delta = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_cvtsi32_si128((int) dsign)));
#else
    q1b = _mm256_set_epi64x(
        (int64_t) iq1s_grid[qs[3] | (((uint16_t) qh[1] << 4) & 0x700)],
        (int64_t) iq1s_grid[qs[2] | (((uint16_t) qh[1] << 8) & 0x700)],
        (int64_t) iq1s_grid[qs[1] | (((uint16_t) qh[0] << 4) & 0x700)],
        (int64_t) iq1s_grid[qs[0] | (((uint16_t) qh[0] << 8) & 0x700)]);
    uint16_t qh2;
    std::memcpy(&qh2, qh, 2);
    const __m128i dsh = _mm_set_epi32(16, 20, 24, 28);
    const __m128i dbits = _mm_srai_epi32(_mm_sllv_epi32(_mm_set1_epi32((int) qh2), dsh), 31);
    delta = _mm256_or_si256(mone8, _mm256_cvtepi32_epi64(dbits));
#endif
}

#if BASALT_IQ1_VNNI
BASALT_FORCEINLINE void decode_iq1m_pair(const uint8_t* qs, const uint8_t* qh, __m256i mone8, Iq1mSub& sub0,
                                         Iq1mSub& sub1) {
#if BASALT_IQ1_BMI2
    uint32_t qs0, qs1, qh4;
    std::memcpy(&qs0, qs, 4);
    std::memcpy(&qs1, qs + 4, 4);
    std::memcpy(&qh4, qh, 4);
    const uint64_t idx0 =
        _pdep_u64(qs0, 0x00ff00ff00ff00ffULL) | _pdep_u64(qh4 & 0x7777u, 0x0f000f000f000f00ULL);
    const uint64_t idx1 =
        _pdep_u64(qs1, 0x00ff00ff00ff00ffULL) | _pdep_u64((qh4 >> 16) & 0x7777u, 0x0f000f000f000f00ULL);
    sub0.q1b = _mm256_set_epi64x(
        (int64_t) iq1s_grid[idx0 >> 48], (int64_t) iq1s_grid[(idx0 >> 32) & 0xffff],
        (int64_t) iq1s_grid[(idx0 >> 16) & 0xffff], (int64_t) iq1s_grid[idx0 & 0xffff]);
    sub1.q1b = _mm256_set_epi64x(
        (int64_t) iq1s_grid[idx1 >> 48], (int64_t) iq1s_grid[(idx1 >> 32) & 0xffff],
        (int64_t) iq1s_grid[(idx1 >> 16) & 0xffff], (int64_t) iq1s_grid[idx1 & 0xffff]);
    const uint64_t dsign = _pdep_u64(qh4 & 0x88888888u, 0xf0f0f0f0f0f0f0f0ULL);
    sub0.delta = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_cvtsi32_si128((int) (uint32_t) dsign)));
    sub1.delta = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_cvtsi32_si128((int) (uint32_t) (dsign >> 32))));
#else
    decode_iq1m_q1b_delta(qs, qh, mone8, sub0.q1b, sub0.delta);
    decode_iq1m_q1b_delta(qs + 4, qh + 2, mone8, sub1.q1b, sub1.delta);
#endif
}
#endif

template<int NT>
BASALT_NOINLINE void iq1m_rows_nt(const uint8_t* w, size_t row_bytes, int nb, int nsub, const void* const* act,
                                  float* const* out, int r0, int r1) {
    const __m256i mone8 = _mm256_set1_epi8(1);
    const __m256i mask14 = _mm256_set1_epi8(14);
    const __m256i sc_shift = _mm256_set_epi64x(9, 3, 6, 0);
    const block_q8_K* y_base[NT];
    float* out_p[NT];
    unroll_range<0, NT>([&]<int T>() {
        y_base[T] = (const block_q8_K*) act[T];
        out_p[T] = out[T];
    });
    const uint8_t* w_row = w + (size_t) r0 * row_bytes;
    for (int r = r0; r < r1; ++r, w_row += row_bytes) {
        const block_iq1_m* xi = (const block_iq1_m*) w_row;
        const block_q8_K* y[NT];
        unroll_range<0, NT>([&]<int T>() { y[T] = y_base[T]; });
        Acc8<NT, (NT >= 3)> accum1;
        Acc8<NT, (NT >= 3)> accum2;
        accum1.zero();
        accum2.zero();

        for (int i = 0; i < nb; ++i, ++xi) {
            _mm_prefetch((const char*) xi + kIq1PrefetchAhead, _MM_HINT_T0);
            uint64_t sc64;
            std::memcpy(&sc64, xi->scales, 8);
            iq1m_scale_t scale;
#if BASALT_IQ1_BMI2
            scale.u16 = (uint16_t) _pext_u64(sc64, 0xf000f000f000f000ULL);
#else
            scale.u16 = (uint16_t) (((sc64 >> 12) & 0x000fULL) | ((sc64 >> 24) & 0x00f0ULL) |
                                    ((sc64 >> 36) & 0x0f00ULL) | ((sc64 >> 48) & 0xf000ULL));
#endif
            const float xd = h2f(scale.f16);
            __m256i scv = _mm256_srlv_epi64(_mm256_set1_epi64x((int64_t) sc64), sc_shift);
            scv = _mm256_or_si256(_mm256_and_si256(_mm256_add_epi8(scv, scv), mask14), mone8);
            const uint8_t* qs = xi->qs;
            const uint8_t* qh = xi->qh;

#if BASALT_IQ1_VNNI
            if constexpr (NT == 1) {
                __m256i s1a = _mm256_setzero_si256(), s1b = _mm256_setzero_si256();
                __m256i s2a = _mm256_setzero_si256(), s2b = _mm256_setzero_si256();
                const int8_t* q8 = y[0]->qs;
                for (int ib = 0; ib < nsub; ib += 2) {
                    Iq1mSub sub0, sub1;
                    decode_iq1m_pair(qs, qh, mone8, sub0, sub1);
                    qs += 8;
                    qh += 4;
                    const __m256i vsc0 = iq1m_vsc8(scv, ib);
                    const __m256i vsc1 = iq1m_vsc8(scv, ib + 1);
                    const int q8_off = ib * 32;
                    const __m256i q8a = _mm256_loadu_si256((const __m256i*) (q8 + q8_off));
                    const __m256i q8b = _mm256_loadu_si256((const __m256i*) (q8 + q8_off + 32));
                    s1a = iq1_sub_acc(s1a, q8a, sub0.q1b, vsc0);
                    s2a = iq1_sub_acc(s2a, q8a, sub0.delta, vsc0);
                    s1b = iq1_sub_acc(s1b, q8b, sub1.q1b, vsc1);
                    s2b = iq1_sub_acc(s2b, q8b, sub1.delta, vsc1);
                }
                const __m256 d = _mm256_set1_ps(y[0]->d * xd);
                accum1.template fmadd<0>(d, _mm256_cvtepi32_ps(iq1_acc_to_i32(iq1_acc_merge(s1a, s1b))));
                accum2.template fmadd<0>(d, _mm256_cvtepi32_ps(iq1_acc_to_i32(iq1_acc_merge(s2a, s2b))));
                ++y[0];
            } else
#endif
            if constexpr (NT <= 4) {
                __m256i sumi1[NT], sumi2[NT];
                unroll_range<0, NT>([&]<int T>() {
                    sumi1[T] = _mm256_setzero_si256();
                    sumi2[T] = _mm256_setzero_si256();
                });
                for (int ib = 0; ib < nsub; ++ib) {
                    __m256i q1b, delta;
                    decode_iq1m_q1b_delta(qs, qh, mone8, q1b, delta);
                    const __m256i vsc8 = iq1m_vsc8(scv, ib);
                    qs += 4;
                    qh += 2;
                    const int q8_off = ib * 32;
                    unroll_range<0, NT>([&]<int T>() {
                        const __m256i q8b = _mm256_loadu_si256((const __m256i*) (y[T]->qs + q8_off));
                        sumi1[T] = iq1_sub_acc(sumi1[T], q8b, q1b, vsc8);
                        sumi2[T] = iq1_sub_acc(sumi2[T], q8b, delta, vsc8);
                    });
                }
                unroll_range<0, NT>([&]<int T>() {
                    const __m256 d = _mm256_set1_ps(y[T]->d * xd);
                    accum1.template fmadd<T>(d, _mm256_cvtepi32_ps(iq1_acc_to_i32(sumi1[T])));
                    accum2.template fmadd<T>(d, _mm256_cvtepi32_ps(iq1_acc_to_i32(sumi2[T])));
                    ++y[T];
                });
            } else {
                // Fuse weight decode with token group 0..3 while caching decoded (q1b, delta) in L1 for group 4..NT-1.
                Iq1mSub dec[QK_K / 32];
                {
                    __m256i sumi1[4], sumi2[4];
                    unroll_range<0, 4>([&]<int T>() {
                        sumi1[T] = _mm256_setzero_si256();
                        sumi2[T] = _mm256_setzero_si256();
                    });
                    for (int ib = 0; ib < nsub; ++ib) {
                        __m256i q1b, delta;
                        decode_iq1m_q1b_delta(qs, qh, mone8, q1b, delta);
                        dec[ib].q1b = q1b;
                        dec[ib].delta = delta;
                        const __m256i vsc8 = iq1m_vsc8(scv, ib);
                        qs += 4;
                        qh += 2;
                        const int q8_off = ib * 32;
                        unroll_range<0, 4>([&]<int T>() {
                            const __m256i q8b = _mm256_loadu_si256((const __m256i*) (y[T]->qs + q8_off));
                            sumi1[T] = iq1_sub_acc(sumi1[T], q8b, q1b, vsc8);
                            sumi2[T] = iq1_sub_acc(sumi2[T], q8b, delta, vsc8);
                        });
                    }
                    unroll_range<0, 4>([&]<int T>() {
                        const __m256 d = _mm256_set1_ps(y[T]->d * xd);
                        accum1.template fmadd<T>(d, _mm256_cvtepi32_ps(iq1_acc_to_i32(sumi1[T])));
                        accum2.template fmadd<T>(d, _mm256_cvtepi32_ps(iq1_acc_to_i32(sumi2[T])));
                        ++y[T];
                    });
                }
                // Second spill-free token group 4..NT-1 consuming decoded sub-blocks from L1.
                constexpr int G1 = NT - 4;
#if BASALT_IQ1_VNNI
                if constexpr (G1 == 1) {
                    __m256i s1a = _mm256_setzero_si256(), s1b = _mm256_setzero_si256();
                    __m256i s2a = _mm256_setzero_si256(), s2b = _mm256_setzero_si256();
                    const int8_t* q8 = y[4]->qs;
                    for (int ib = 0; ib < nsub; ib += 2) {
                        const __m256i q8a = _mm256_loadu_si256((const __m256i*) (q8 + ib * 32));
                        const __m256i q8b = _mm256_loadu_si256((const __m256i*) (q8 + ib * 32 + 32));
                        const __m256i va = iq1m_vsc8(scv, ib);
                        const __m256i vb = iq1m_vsc8(scv, ib + 1);
                        s1a = iq1_sub_acc(s1a, q8a, dec[ib].q1b, va);
                        s2a = iq1_sub_acc(s2a, q8a, dec[ib].delta, va);
                        s1b = iq1_sub_acc(s1b, q8b, dec[ib + 1].q1b, vb);
                        s2b = iq1_sub_acc(s2b, q8b, dec[ib + 1].delta, vb);
                    }
                    const __m256 d = _mm256_set1_ps(y[4]->d * xd);
                    accum1.template fmadd<4>(d, _mm256_cvtepi32_ps(iq1_acc_to_i32(iq1_acc_merge(s1a, s1b))));
                    accum2.template fmadd<4>(d, _mm256_cvtepi32_ps(iq1_acc_to_i32(iq1_acc_merge(s2a, s2b))));
                    ++y[4];
                } else
#endif
                {
                    __m256i sumi1[G1], sumi2[G1];
                    unroll_range<0, G1>([&]<int G>() {
                        sumi1[G] = _mm256_setzero_si256();
                        sumi2[G] = _mm256_setzero_si256();
                    });
                    for (int ib = 0; ib < nsub; ++ib) {
                        const __m256i q1b = dec[ib].q1b;
                        const __m256i delta = dec[ib].delta;
                        const __m256i vsc8 = iq1m_vsc8(scv, ib);
                        const int q8_off = ib * 32;
                        unroll_range<0, G1>([&]<int G>() {
                            const __m256i q8b = _mm256_loadu_si256((const __m256i*) (y[4 + G]->qs + q8_off));
                            sumi1[G] = iq1_sub_acc(sumi1[G], q8b, q1b, vsc8);
                            sumi2[G] = iq1_sub_acc(sumi2[G], q8b, delta, vsc8);
                        });
                    }
                    unroll_range<0, G1>([&]<int G>() {
                        const __m256 d = _mm256_set1_ps(y[4 + G]->d * xd);
                        accum1.template fmadd<4 + G>(d, _mm256_cvtepi32_ps(iq1_acc_to_i32(sumi1[G])));
                        accum2.template fmadd<4 + G>(d, _mm256_cvtepi32_ps(iq1_acc_to_i32(sumi2[G])));
                        ++y[4 + G];
                    });
                }
            }
        }
        unroll_range<0, NT>([&]<int T>() {
            out_p[T][r] = hsum_float_8(accum1.template load<T>()) + IQ1M_DELTA * hsum_float_8(accum2.template load<T>());
        });
    }
}

}  // namespace

void BASALT_IQ1_EXPORT(iq1_256_rows)(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                                     int nt, float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    const int nb = n / QK_K;
    if (type == GGML_TYPE_IQ1_S) {
        for (int t0 = 0; t0 < nt;) {
            const int rem = nt - t0;
            const int m = rem > 8 ? 8 : rem;
            switch (m) {
                case 1: iq1s_rows_nt<1>(w, row_bytes, nb, QK_K / 32, act + t0, out + t0, r0, r1); break;
                case 2: iq1s_rows_nt<2>(w, row_bytes, nb, QK_K / 32, act + t0, out + t0, r0, r1); break;
                case 3: iq1s_rows_nt<3>(w, row_bytes, nb, QK_K / 32, act + t0, out + t0, r0, r1); break;
                case 4: iq1s_rows_nt<4>(w, row_bytes, nb, QK_K / 32, act + t0, out + t0, r0, r1); break;
                case 5: iq1s_rows_nt<5>(w, row_bytes, nb, QK_K / 32, act + t0, out + t0, r0, r1); break;
                case 6: iq1s_rows_nt<6>(w, row_bytes, nb, QK_K / 32, act + t0, out + t0, r0, r1); break;
                case 7: iq1s_rows_nt<7>(w, row_bytes, nb, QK_K / 32, act + t0, out + t0, r0, r1); break;
                case 8: iq1s_rows_nt<8>(w, row_bytes, nb, QK_K / 32, act + t0, out + t0, r0, r1); break;
                default: break;
            }
            t0 += m;
        }
    } else if (type == GGML_TYPE_IQ1_M) {
        for (int t0 = 0; t0 < nt;) {
            const int rem = nt - t0;
            const int m = rem > 8 ? 8 : rem;
            switch (m) {
                case 1: iq1m_rows_nt<1>(w, row_bytes, nb, QK_K / 32, act + t0, out + t0, r0, r1); break;
                case 2: iq1m_rows_nt<2>(w, row_bytes, nb, QK_K / 32, act + t0, out + t0, r0, r1); break;
                case 3: iq1m_rows_nt<3>(w, row_bytes, nb, QK_K / 32, act + t0, out + t0, r0, r1); break;
                case 4: iq1m_rows_nt<4>(w, row_bytes, nb, QK_K / 32, act + t0, out + t0, r0, r1); break;
                case 5: iq1m_rows_nt<5>(w, row_bytes, nb, QK_K / 32, act + t0, out + t0, r0, r1); break;
                case 6: iq1m_rows_nt<6>(w, row_bytes, nb, QK_K / 32, act + t0, out + t0, r0, r1); break;
                case 7: iq1m_rows_nt<7>(w, row_bytes, nb, QK_K / 32, act + t0, out + t0, r0, r1); break;
                case 8: iq1m_rows_nt<8>(w, row_bytes, nb, QK_K / 32, act + t0, out + t0, r0, r1); break;
                default: break;
            }
            t0 += m;
        }
    }
}

}  // namespace basalt::kernels::cpu
