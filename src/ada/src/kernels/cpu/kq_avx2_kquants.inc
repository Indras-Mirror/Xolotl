// src/kernels/cpu/kq_avx2_kquants.inc - Q2_K, Q3_K, Q4_K and Q5_K multi-token AVX2/AVX-VNNI kernels (included by kq_avx2_rows.inc).

// ---- Q2_K x Q8_K (ggml_vec_dot_q2_K_q8_K)
// Both q2 in [0..3] and scales in [0..15] are unsigned and share one scale per 16-element half-lane, so q2 * scale
// fits in [0..45] (uint8). Folding scales into 8 weight vectors via a 4-entry LUT per lane keeps all 8 vectors and
// 4 independent int32 accumulators in YMM registers for every NT = 1..8 (depth 2 vpdpbusd under AVX-VNNI; paired
// maddubs before madd_epi16 under base AVX2, max |p16_0 + p16_1| = 23040 <= 32767).
template<int NT>
void q2k_dot(const block_q2_K* x, int nb, const void* const* act, float* res) {
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0xF);
#if !XOLOTL_KQ_AVX2_VNNI
    if constexpr (NT == 1) {
        const block_q8_K* y = (const block_q8_K*) act[0];
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* dm_ptr = (const uint8_t*) &x[i] + sizeof(block_q2_K) - 4;
            float xd, xdmin;
            half_pair(dm_ptr, xd, xdmin);
            const __m128i mins_and_scales = _mm_loadu_si128((const __m128i*) x[i].scales);
            const __m128i scales8 = _mm_and_si128(mins_and_scales, m4);
            const __m128i mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
            const __m256i mins = _mm256_cvtepi8_epi16(mins8);
            const __m256i prod = _mm256_madd_epi16(mins, _mm256_loadu_si256((const __m256i*) y[i].bsums));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(-y[i].d * xdmin), _mm256_cvtepi32_ps(prod), acc);

            const __m256i all_scales = _mm256_cvtepi8_epi16(scales8);
            const __m128i l_sc = _mm256_extracti128_si256(all_scales, 0);
            const __m128i h_sc = _mm256_extracti128_si256(all_scales, 1);
            const __m256i sc[2] = {_mm256_insertf128_si256(_mm256_castsi128_si256(l_sc), l_sc, 1),
                                   _mm256_insertf128_si256(_mm256_castsi128_si256(h_sc), h_sc, 1)};
            const uint8_t* yq = (const uint8_t*) y[i].qs;
            __m256i sumi = _mm256_setzero_si256();
            for (int j = 0; j < 2; ++j) {
                const __m256i q2b = _mm256_loadu_si256((const __m256i*) (x[i].qs + j * 32));
                const __m256i p0 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(q2b, m3), _mm256_loadu_si256((const __m256i*) (yq + j * 128 + 0))),
                    _mm256_shuffle_epi8(sc[j], get_scale_shuffle_q3k(0)));
                const __m256i p1 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q2b, 2), m3),
                                         _mm256_loadu_si256((const __m256i*) (yq + j * 128 + 32))),
                    _mm256_shuffle_epi8(sc[j], get_scale_shuffle_q3k(1)));
                const __m256i p2 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q2b, 4), m3),
                                         _mm256_loadu_si256((const __m256i*) (yq + j * 128 + 64))),
                    _mm256_shuffle_epi8(sc[j], get_scale_shuffle_q3k(2)));
                const __m256i p3 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q2b, 6), m3),
                                         _mm256_loadu_si256((const __m256i*) (yq + j * 128 + 96))),
                    _mm256_shuffle_epi8(sc[j], get_scale_shuffle_q3k(3)));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(y[i].d * xd), _mm256_cvtepi32_ps(sumi), acc);
        }
        res[0] = hsum_float_8(acc);
    } else
#endif
    {
    const __m128i ev_idx = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i od_idx = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);
#if !XOLOTL_KQ_AVX2_VNNI
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    AccStore<NT, (NT > 2)> acc;
    acc.zero();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* dm_ptr = (const uint8_t*) &x[i] + sizeof(block_q2_K) - 4;
        float xd, xdmin;
        half_pair(dm_ptr, xd, xdmin);
        const __m128i mins_and_scales = _mm_loadu_si128((const __m128i*) x[i].scales);
        const __m128i scales8 = _mm_and_si128(mins_and_scales, m4);
        const __m128i mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
        const __m256i mins = _mm256_cvtepi8_epi16(mins8);
        const size_t y_off = (size_t) i * sizeof(block_q8_K);
        // Apply the bsums/mins term before unpacking weights so mins, xdmin, and the sign mask do not occupy YMMs
        // during the 8-sub-block dot loop.
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) ((const uint8_t*) act[t] + y_off);
            const __m256i prod = _mm256_madd_epi16(mins, _mm256_loadu_si256((const __m256i*) y->bsums));
            acc.fmadd(t, _mm256_set1_ps(-y->d * xdmin), _mm256_cvtepi32_ps(prod));
        }

        const __m128i ev = _mm_shuffle_epi8(scales8, ev_idx);
        const __m128i od = _mm_shuffle_epi8(scales8, od_idx);
        const __m256i s1 = _mm256_inserti128_si256(_mm256_castsi128_si256(ev), od, 1);
        const __m256i s2 = _mm256_add_epi8(s1, s1);
        const __m256i s3 = _mm256_add_epi8(s2, s1);
        const __m256i p01 = _mm256_unpacklo_epi8(_mm256_setzero_si256(), s1);
        const __m256i p23 = _mm256_unpacklo_epi8(s2, s3);
        const __m256i lut0 = _mm256_unpacklo_epi16(p01, p23);
        const __m256i lut1 = _mm256_unpackhi_epi16(p01, p23);

        const __m256i q2_0 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 0));
        const __m256i q2s0 = _mm256_shuffle_epi8(lut0, _mm256_and_si256(q2_0, m3));
        const __m256i q2s1 =
            _mm256_shuffle_epi8(_mm256_srli_si256(lut0, 4), _mm256_and_si256(_mm256_srli_epi16(q2_0, 2), m3));
        const __m256i q2s2 =
            _mm256_shuffle_epi8(_mm256_srli_si256(lut0, 8), _mm256_and_si256(_mm256_srli_epi16(q2_0, 4), m3));
        const __m256i q2s3 =
            _mm256_shuffle_epi8(_mm256_srli_si256(lut0, 12), _mm256_and_si256(_mm256_srli_epi16(q2_0, 6), m3));

        const __m256i q2_1 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32));
        const __m256i q2s4 = _mm256_shuffle_epi8(lut1, _mm256_and_si256(q2_1, m3));
        const __m256i q2s5 =
            _mm256_shuffle_epi8(_mm256_srli_si256(lut1, 4), _mm256_and_si256(_mm256_srli_epi16(q2_1, 2), m3));
        const __m256i q2s6 =
            _mm256_shuffle_epi8(_mm256_srli_si256(lut1, 8), _mm256_and_si256(_mm256_srli_epi16(q2_1, 4), m3));
        const __m256i q2s7 =
            _mm256_shuffle_epi8(_mm256_srli_si256(lut1, 12), _mm256_and_si256(_mm256_srli_epi16(q2_1, 6), m3));

        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) ((const uint8_t*) act[t] + y_off);
            const uint8_t* yq = (const uint8_t*) y->qs;
#if XOLOTL_KQ_AVX2_VNNI
            const __m256i z = _mm256_setzero_si256();
            __m256i a0 = _mm256_dpbusd_avx_epi32(z, q2s0, _mm256_loadu_si256((const __m256i*) (yq + 0)));
            __m256i a1 = _mm256_dpbusd_avx_epi32(z, q2s1, _mm256_loadu_si256((const __m256i*) (yq + 32)));
            __m256i a2 = _mm256_dpbusd_avx_epi32(z, q2s2, _mm256_loadu_si256((const __m256i*) (yq + 64)));
            __m256i a3 = _mm256_dpbusd_avx_epi32(z, q2s3, _mm256_loadu_si256((const __m256i*) (yq + 96)));
            a0 = _mm256_dpbusd_avx_epi32(a0, q2s4, _mm256_loadu_si256((const __m256i*) (yq + 128)));
            a1 = _mm256_dpbusd_avx_epi32(a1, q2s5, _mm256_loadu_si256((const __m256i*) (yq + 160)));
            a2 = _mm256_dpbusd_avx_epi32(a2, q2s6, _mm256_loadu_si256((const __m256i*) (yq + 192)));
            a3 = _mm256_dpbusd_avx_epi32(a3, q2s7, _mm256_loadu_si256((const __m256i*) (yq + 224)));
            const __m256i sumi = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
#else
            const __m256i p0 = _mm256_add_epi16(
                _mm256_maddubs_epi16(q2s0, _mm256_loadu_si256((const __m256i*) (yq + 0))),
                _mm256_maddubs_epi16(q2s1, _mm256_loadu_si256((const __m256i*) (yq + 32))));
            const __m256i p1 = _mm256_add_epi16(
                _mm256_maddubs_epi16(q2s2, _mm256_loadu_si256((const __m256i*) (yq + 64))),
                _mm256_maddubs_epi16(q2s3, _mm256_loadu_si256((const __m256i*) (yq + 96))));
            const __m256i p2 = _mm256_add_epi16(
                _mm256_maddubs_epi16(q2s4, _mm256_loadu_si256((const __m256i*) (yq + 128))),
                _mm256_maddubs_epi16(q2s5, _mm256_loadu_si256((const __m256i*) (yq + 160))));
            const __m256i p3 = _mm256_add_epi16(
                _mm256_maddubs_epi16(q2s6, _mm256_loadu_si256((const __m256i*) (yq + 192))),
                _mm256_maddubs_epi16(q2s7, _mm256_loadu_si256((const __m256i*) (yq + 224))));
            const __m256i sumi = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_madd_epi16(ones, p0), _mm256_madd_epi16(ones, p1)),
                _mm256_add_epi32(_mm256_madd_epi16(ones, p2), _mm256_madd_epi16(ones, p3)));
#endif
            acc.fmadd(t, _mm256_set1_ps(y->d * xd), _mm256_cvtepi32_ps(sumi));
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc.load(t));
    }
}

// ---- Q3_K x Q8_K (ggml_vec_dot_q3_K_q8_K)
template<int B>
inline __m256i q3k_high_bits(const __m256i hbits) {
    const __m256i bitmask = _mm256_set1_epi8(static_cast<char>(B == 7 ? -128 : (1 << B)));
    const __m256i masked = _mm256_andnot_si256(hbits, bitmask);
    if constexpr (B < 2) return _mm256_slli_epi16(masked, 2 - B);
    else if constexpr (B == 2) return masked;
    else return _mm256_srli_epi16(masked, B - 2);
}

template<int NT>
void q3k_dot(const block_q3_K* x, int nb, const void* const* act, float* res) {
    static const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m32 = _mm_set1_epi8(32);
    if constexpr (NT == 1) {
        const block_q8_K* y = (const block_q8_K*) act[0];
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float xd = h2f(x[i].d);
            uint32_t aux[3];
            std::memcpy(aux, x[i].scales, 12);
            __m128i scales128 = _mm_set_epi32(
                (int) (((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
                (int) (((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
                (int) ((aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4)),
                (int) ((aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4)));
            scales128 = _mm_sub_epi8(scales128, m32);
            const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
            const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
            const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
            const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].hmask);
            const uint8_t* yq = (const uint8_t*) y[i].qs;

            const __m256i sc0 = _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1);
            const __m256i qb0 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 0));
            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*) (yq + 0));
            __m256i a0 = _mm256_madd_epi16(
                _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qb0, m3), q8_0),
                                 _mm256_maddubs_epi16(q3k_high_bits<0>(hbits), q8_0)),
                _mm256_shuffle_epi8(sc0, get_scale_shuffle_q3k(0)));
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) (yq + 32));
            __m256i a1 = _mm256_madd_epi16(
                _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 2), m3), q8_1),
                                 _mm256_maddubs_epi16(q3k_high_bits<1>(hbits), q8_1)),
                _mm256_shuffle_epi8(sc0, get_scale_shuffle_q3k(1)));
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) (yq + 64));
            a0 = kq_acc_i16(
                a0,
                _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 4), m3), q8_2),
                                 _mm256_maddubs_epi16(q3k_high_bits<2>(hbits), q8_2)),
                _mm256_shuffle_epi8(sc0, get_scale_shuffle_q3k(2)));
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i*) (yq + 96));
            a1 = kq_acc_i16(
                a1,
                _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 6), m3), q8_3),
                                 _mm256_maddubs_epi16(q3k_high_bits<3>(hbits), q8_3)),
                _mm256_shuffle_epi8(sc0, get_scale_shuffle_q3k(3)));

            const __m256i sc1 = _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1);
            const __m256i qb1 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32));
            const __m256i q8_4 = _mm256_loadu_si256((const __m256i*) (yq + 128));
            a0 = kq_acc_i16(
                a0,
                _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qb1, m3), q8_4),
                                 _mm256_maddubs_epi16(q3k_high_bits<4>(hbits), q8_4)),
                _mm256_shuffle_epi8(sc1, get_scale_shuffle_q3k(0)));
            const __m256i q8_5 = _mm256_loadu_si256((const __m256i*) (yq + 160));
            a1 = kq_acc_i16(
                a1,
                _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 2), m3), q8_5),
                                 _mm256_maddubs_epi16(q3k_high_bits<5>(hbits), q8_5)),
                _mm256_shuffle_epi8(sc1, get_scale_shuffle_q3k(1)));
            const __m256i q8_6 = _mm256_loadu_si256((const __m256i*) (yq + 192));
            a0 = kq_acc_i16(
                a0,
                _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 4), m3), q8_6),
                                 _mm256_maddubs_epi16(q3k_high_bits<6>(hbits), q8_6)),
                _mm256_shuffle_epi8(sc1, get_scale_shuffle_q3k(2)));
            const __m256i q8_7 = _mm256_loadu_si256((const __m256i*) (yq + 224));
            a1 = kq_acc_i16(
                a1,
                _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 6), m3), q8_7),
                                 _mm256_maddubs_epi16(q3k_high_bits<7>(hbits), q8_7)),
                _mm256_shuffle_epi8(sc1, get_scale_shuffle_q3k(3)));

            acc = _mm256_fmadd_ps(_mm256_set1_ps(y[i].d * xd), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc);
        }
        res[0] = hsum_float_8(acc);
    } else {
    AccStore<NT, (NT > 2)> acc;
    acc.zero();
    for (int i = 0; i < nb; ++i) {
        const float xd = h2f(x[i].d);
        uint32_t aux[3];
        std::memcpy(aux, x[i].scales, 12);
        __m128i scales128 = _mm_set_epi32(
            (int) (((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
            (int) (((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
            (int) ((aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4)),
            (int) ((aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4)));
        scales128 = _mm_sub_epi8(scales128, m32);
        const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
        const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
        const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
        const size_t y_off = (size_t) i * sizeof(block_q8_K);
        alignas(32) int32_t sumi_buf[NT][8];

        // First half (sub-blocks 0..3): dual accumulators keep AVX-VNNI latency depth to 1.
        {
            const __m256i sc0 = _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1);
            const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].hmask);
            const __m256i q3b = _mm256_loadu_si256((const __m256i*) (x[i].qs + 0));
            const __m256i l0 = _mm256_and_si256(q3b, m3);
            const __m256i l1 = _mm256_and_si256(_mm256_srli_epi16(q3b, 2), m3);
            const __m256i l2 = _mm256_and_si256(_mm256_srli_epi16(q3b, 4), m3);
            const __m256i l3 = _mm256_and_si256(_mm256_srli_epi16(q3b, 6), m3);
            const __m256i h0 = q3k_high_bits<0>(hbits);
            const __m256i h1 = q3k_high_bits<1>(hbits);
            const __m256i h2 = q3k_high_bits<2>(hbits);
            const __m256i h3 = q3k_high_bits<3>(hbits);
            const __m256i s0 = _mm256_shuffle_epi8(sc0, get_scale_shuffle_q3k(0));
            const __m256i s1 = _mm256_shuffle_epi8(sc0, get_scale_shuffle_q3k(1));
            const __m256i s2 = _mm256_shuffle_epi8(sc0, get_scale_shuffle_q3k(2));
            const __m256i s3 = _mm256_shuffle_epi8(sc0, get_scale_shuffle_q3k(3));
            for (int t = 0; t < NT; ++t) {
                const uint8_t* yq = (const uint8_t*) ((const block_q8_K*) ((const uint8_t*) act[t] + y_off))->qs;
                const __m256i q8_0 = _mm256_loadu_si256((const __m256i*) (yq + 0));
                const __m256i p0 = _mm256_sub_epi16(_mm256_maddubs_epi16(l0, q8_0), _mm256_maddubs_epi16(h0, q8_0));
                __m256i a0 = _mm256_madd_epi16(p0, s0);
                const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) (yq + 32));
                const __m256i p1 = _mm256_sub_epi16(_mm256_maddubs_epi16(l1, q8_1), _mm256_maddubs_epi16(h1, q8_1));
                __m256i a1 = _mm256_madd_epi16(p1, s1);
                const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) (yq + 64));
                const __m256i p2 = _mm256_sub_epi16(_mm256_maddubs_epi16(l2, q8_2), _mm256_maddubs_epi16(h2, q8_2));
                a0 = kq_acc_i16(a0, p2, s2);
                const __m256i q8_3 = _mm256_loadu_si256((const __m256i*) (yq + 96));
                const __m256i p3 = _mm256_sub_epi16(_mm256_maddubs_epi16(l3, q8_3), _mm256_maddubs_epi16(h3, q8_3));
                a1 = kq_acc_i16(a1, p3, s3);
                _mm256_store_si256((__m256i*) sumi_buf[t], _mm256_add_epi32(a0, a1));
            }
        }
        // Second half (sub-blocks 4..7)
        {
            const __m256i sc1 = _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1);
            const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].hmask);
            const __m256i q3b = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32));
            const __m256i l0 = _mm256_and_si256(q3b, m3);
            const __m256i l1 = _mm256_and_si256(_mm256_srli_epi16(q3b, 2), m3);
            const __m256i l2 = _mm256_and_si256(_mm256_srli_epi16(q3b, 4), m3);
            const __m256i l3 = _mm256_and_si256(_mm256_srli_epi16(q3b, 6), m3);
            const __m256i h0 = q3k_high_bits<4>(hbits);
            const __m256i h1 = q3k_high_bits<5>(hbits);
            const __m256i h2 = q3k_high_bits<6>(hbits);
            const __m256i h3 = q3k_high_bits<7>(hbits);
            const __m256i s0 = _mm256_shuffle_epi8(sc1, get_scale_shuffle_q3k(0));
            const __m256i s1 = _mm256_shuffle_epi8(sc1, get_scale_shuffle_q3k(1));
            const __m256i s2 = _mm256_shuffle_epi8(sc1, get_scale_shuffle_q3k(2));
            const __m256i s3 = _mm256_shuffle_epi8(sc1, get_scale_shuffle_q3k(3));
            for (int t = 0; t < NT; ++t) {
                const block_q8_K* y = (const block_q8_K*) ((const uint8_t*) act[t] + y_off);
                const uint8_t* yq = (const uint8_t*) y->qs;
                const __m256i q8_0 = _mm256_loadu_si256((const __m256i*) (yq + 128));
                const __m256i p0 = _mm256_sub_epi16(_mm256_maddubs_epi16(l0, q8_0), _mm256_maddubs_epi16(h0, q8_0));
                __m256i a0 = _mm256_madd_epi16(p0, s0);
                const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) (yq + 160));
                const __m256i p1 = _mm256_sub_epi16(_mm256_maddubs_epi16(l1, q8_1), _mm256_maddubs_epi16(h1, q8_1));
                __m256i a1 = _mm256_madd_epi16(p1, s1);
                const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) (yq + 192));
                const __m256i p2 = _mm256_sub_epi16(_mm256_maddubs_epi16(l2, q8_2), _mm256_maddubs_epi16(h2, q8_2));
                a0 = kq_acc_i16(a0, p2, s2);
                const __m256i q8_3 = _mm256_loadu_si256((const __m256i*) (yq + 224));
                const __m256i p3 = _mm256_sub_epi16(_mm256_maddubs_epi16(l3, q8_3), _mm256_maddubs_epi16(h3, q8_3));
                a1 = kq_acc_i16(a1, p3, s3);
                const __m256i sumi = _mm256_add_epi32(_mm256_load_si256((const __m256i*) sumi_buf[t]),
                                                      _mm256_add_epi32(a0, a1));
                acc.fmadd(t, _mm256_set1_ps(y->d * xd), _mm256_cvtepi32_ps(sumi));
            }
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc.load(t));
    }
}

// ---- Q4_K x Q8_K (ggml_vec_dot_q4_K_q8_K)
template<int NT>
void q4k_dot(const block_q4_K* x, int nb, const void* const* act, float* res) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    if constexpr (NT == 1) {
        const block_q8_K* y = (const block_q8_K*) act[0];
        __m256 acc = _mm256_setzero_ps();
        __m128 acc_m = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            float xd, xdmin;
            half_pair(&x[i], xd, xdmin);
            uint32_t utmp[4];
            std::memcpy(utmp, x[i].scales, 12);
            utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
            const uint32_t uaux = utmp[1] & kmask1;
            utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
            utmp[2] = uaux;
            utmp[0] &= kmask1;
            const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
                _mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0]));
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0),
                                               _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
            acc_m = _mm_fmadd_ps(_mm_set1_ps(-y[i].d * xdmin), _mm_cvtepi32_ps(prod), acc_m);

            const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
            const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
            const uint8_t* yq = (const uint8_t*) y[i].qs;
            const __m256i qb0 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 0));
            __m256i a0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(qb0, m4), _mm256_loadu_si256((const __m256i*) (yq + 0))),
                _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(0)));
            __m256i a1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 4), m4),
                                     _mm256_loadu_si256((const __m256i*) (yq + 32))),
                _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(1)));
            for (int j = 1; j < 4; ++j) {
                const __m256i qb = _mm256_loadu_si256((const __m256i*) (x[i].qs + j * 32));
                a0 = kq_acc_i16(
                    a0,
                    _mm256_maddubs_epi16(_mm256_and_si256(qb, m4),
                                         _mm256_loadu_si256((const __m256i*) (yq + j * 64 + 0))),
                    _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0)));
                a1 = kq_acc_i16(
                    a1,
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb, 4), m4),
                                         _mm256_loadu_si256((const __m256i*) (yq + j * 64 + 32))),
                    _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1)));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(y[i].d * xd), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc);
        }
        acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
        acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
        res[0] = hsum_float_8(acc) + _mm_cvtss_f32(acc_m);
    } else {
    AccStore<NT, (NT > 2)> acc;
    Acc128Store<NT, (NT > 2)> acc_m;
    acc.zero();
    acc_m.zero();
    for (int i = 0; i < nb; ++i) {
        float xd, xdmin;
        half_pair(&x[i], xd, xdmin);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                           (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        const size_t y_off = (size_t) i * sizeof(block_q8_K);
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) ((const uint8_t*) act[t] + y_off);
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0),
                                               _mm256_extracti128_si256(q8sums, 1));
            acc_m.fmadd(t, _mm_set1_ps(-y->d * xdmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins, q8s)));
        }
        alignas(32) int32_t sumi_buf[NT][8];

        // First half (sub-blocks 0..3): 4 weights + 4 scales + 2 accumulators fit in 10 YMMs (zero spills).
        {
            const __m256i qb0 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 0));
            const __m256i qb1 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32));
            const __m256i q0 = _mm256_and_si256(qb0, m4);
            const __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(qb0, 4), m4);
            const __m256i q2 = _mm256_and_si256(qb1, m4);
            const __m256i q3 = _mm256_and_si256(_mm256_srli_epi16(qb1, 4), m4);
            const __m256i s0 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(0));
            const __m256i s1 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(1));
            const __m256i s2 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2));
            const __m256i s3 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(3));
            for (int t = 0; t < NT; ++t) {
                const uint8_t* yq = (const uint8_t*) ((const block_q8_K*) ((const uint8_t*) act[t] + y_off))->qs;
                __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256((const __m256i*) (yq + 0))), s0);
                __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i*) (yq + 32))), s1);
                a0 = kq_acc_i16(a0, _mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i*) (yq + 64))), s2);
                a1 = kq_acc_i16(a1, _mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i*) (yq + 96))), s3);
                _mm256_store_si256((__m256i*) sumi_buf[t], _mm256_add_epi32(a0, a1));
            }
        }
        // Second half (sub-blocks 4..7)
        {
            const __m256i qb2 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 64));
            const __m256i qb3 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 96));
            const __m256i q4 = _mm256_and_si256(qb2, m4);
            const __m256i q5 = _mm256_and_si256(_mm256_srli_epi16(qb2, 4), m4);
            const __m256i q6 = _mm256_and_si256(qb3, m4);
            const __m256i q7 = _mm256_and_si256(_mm256_srli_epi16(qb3, 4), m4);
            const __m256i s4 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(4));
            const __m256i s5 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(5));
            const __m256i s6 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(6));
            const __m256i s7 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(7));
            for (int t = 0; t < NT; ++t) {
                const block_q8_K* y = (const block_q8_K*) ((const uint8_t*) act[t] + y_off);
                const uint8_t* yq = (const uint8_t*) y->qs;
                __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256((const __m256i*) (yq + 128))), s4);
                __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q5, _mm256_loadu_si256((const __m256i*) (yq + 160))), s5);
                a0 = kq_acc_i16(a0, _mm256_maddubs_epi16(q6, _mm256_loadu_si256((const __m256i*) (yq + 192))), s6);
                a1 = kq_acc_i16(a1, _mm256_maddubs_epi16(q7, _mm256_loadu_si256((const __m256i*) (yq + 224))), s7);
                const __m256i sumi = _mm256_add_epi32(_mm256_load_si256((const __m256i*) sumi_buf[t]),
                                                      _mm256_add_epi32(a0, a1));
                acc.fmadd(t, _mm256_set1_ps(y->d * xd), _mm256_cvtepi32_ps(sumi));
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = acc_m.load(t);
        m = _mm_add_ps(m, _mm_movehl_ps(m, m));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum_float_8(acc.load(t)) + _mm_cvtss_f32(m);
    }
    }
}

// ---- Q5_K x Q8_K (ggml_vec_dot_q5_K_q8_K)
template<int B>
inline __m256i q5k_unpack(const __m256i q5bits, const __m256i hbits, const __m256i m4) {
    const __m256i q5l = (B & 1) == 0 ? _mm256_and_si256(q5bits, m4)
                                     : _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
    const __m256i bitmask = _mm256_set1_epi8(static_cast<char>(B == 7 ? -128 : (1 << B)));
    const __m256i masked = _mm256_and_si256(hbits, bitmask);
    __m256i q5h;
    if constexpr (B < 4) q5h = _mm256_slli_epi16(masked, 4 - B);
    else if constexpr (B == 4) q5h = masked;
    else q5h = _mm256_srli_epi16(masked, B - 4);
    return _mm256_or_si256(q5l, q5h);
}

template<int NT>
void q5k_dot(const block_q5_K* x, int nb, const void* const* act, float* res) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    if constexpr (NT == 1) {
        const block_q8_K* y = (const block_q8_K*) act[0];
        __m256 acc = _mm256_setzero_ps();
        float summs = 0.0f;
        for (int i = 0; i < nb; ++i) {
            float xd, xdmin;
            half_pair(&x[i], xd, xdmin);
            uint32_t utmp[4];
            std::memcpy(utmp, x[i].scales, 12);
            utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
            const uint32_t uaux = utmp[1] & kmask1;
            utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
            utmp[2] = uaux;
            utmp[0] &= kmask1;
            const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
                _mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0]));
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0),
                                               _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
            const __m128i h1 = _mm_hadd_epi32(prod, prod);
            const __m128i hsum = _mm_hadd_epi32(h1, h1);
            const float dmin = -y[i].d * xdmin;
            summs += dmin * (float) _mm_extract_epi32(hsum, 0);

            const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
            const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
            const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].qh);
            const uint8_t* yq = (const uint8_t*) y[i].qs;

            const __m256i qs0 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 0));
            __m256i a0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q5k_unpack<0>(qs0, hbits, m4), _mm256_loadu_si256((const __m256i*) (yq + 0))),
                _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(0)));
            __m256i a1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q5k_unpack<1>(qs0, hbits, m4), _mm256_loadu_si256((const __m256i*) (yq + 32))),
                _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(1)));
            const __m256i qs1 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32));
            a0 = kq_acc_i16(
                a0, _mm256_maddubs_epi16(q5k_unpack<2>(qs1, hbits, m4), _mm256_loadu_si256((const __m256i*) (yq + 64))),
                _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2)));
            a1 = kq_acc_i16(
                a1, _mm256_maddubs_epi16(q5k_unpack<3>(qs1, hbits, m4), _mm256_loadu_si256((const __m256i*) (yq + 96))),
                _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(3)));
            const __m256i qs2 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 64));
            a0 = kq_acc_i16(
                a0,
                _mm256_maddubs_epi16(q5k_unpack<4>(qs2, hbits, m4), _mm256_loadu_si256((const __m256i*) (yq + 128))),
                _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(4)));
            a1 = kq_acc_i16(
                a1,
                _mm256_maddubs_epi16(q5k_unpack<5>(qs2, hbits, m4), _mm256_loadu_si256((const __m256i*) (yq + 160))),
                _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(5)));
            const __m256i qs3 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 96));
            a0 = kq_acc_i16(
                a0,
                _mm256_maddubs_epi16(q5k_unpack<6>(qs3, hbits, m4), _mm256_loadu_si256((const __m256i*) (yq + 192))),
                _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(6)));
            a1 = kq_acc_i16(
                a1,
                _mm256_maddubs_epi16(q5k_unpack<7>(qs3, hbits, m4), _mm256_loadu_si256((const __m256i*) (yq + 224))),
                _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(7)));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(y[i].d * xd), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc);
        }
        res[0] = hsum_float_8(acc) + summs;
    } else {
    AccStore<NT, (NT > 2)> acc;
    alignas(32) float summs[NT] = {};
    acc.zero();
    for (int i = 0; i < nb; ++i) {
        float xd, xdmin;
        half_pair(&x[i], xd, xdmin);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                           (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        const size_t y_off = (size_t) i * sizeof(block_q8_K);
        // Apply bsums/mins before unpacking weights so mins and xdmin stay out of the half-block loops.
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) ((const uint8_t*) act[t] + y_off);
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0),
                                               _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            const __m128i h1 = _mm_hadd_epi32(prod, prod);
            const __m128i hsum = _mm_hadd_epi32(h1, h1);
            const float dmin = -y->d * xdmin;
            summs[t] += dmin * (float) _mm_extract_epi32(hsum, 0);
        }
        alignas(32) int32_t sumi_buf[NT][8];

        // First half (sub-blocks 0..3)
        {
            const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].qh);
            const __m256i qs0 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 0));
            const __m256i qs1 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32));
            const __m256i q0 = q5k_unpack<0>(qs0, hbits, m4);
            const __m256i q1 = q5k_unpack<1>(qs0, hbits, m4);
            const __m256i q2 = q5k_unpack<2>(qs1, hbits, m4);
            const __m256i q3 = q5k_unpack<3>(qs1, hbits, m4);
            const __m256i s0 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(0));
            const __m256i s1 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(1));
            const __m256i s2 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2));
            const __m256i s3 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(3));
            for (int t = 0; t < NT; ++t) {
                const uint8_t* yq = (const uint8_t*) ((const block_q8_K*) ((const uint8_t*) act[t] + y_off))->qs;
                __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256((const __m256i*) (yq + 0))), s0);
                __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i*) (yq + 32))), s1);
                a0 = kq_acc_i16(a0, _mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i*) (yq + 64))), s2);
                a1 = kq_acc_i16(a1, _mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i*) (yq + 96))), s3);
                _mm256_store_si256((__m256i*) sumi_buf[t], _mm256_add_epi32(a0, a1));
            }
        }
        // Second half (sub-blocks 4..7)
        {
            const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].qh);
            const __m256i qs2 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 64));
            const __m256i qs3 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 96));
            const __m256i q4 = q5k_unpack<4>(qs2, hbits, m4);
            const __m256i q5 = q5k_unpack<5>(qs2, hbits, m4);
            const __m256i q6 = q5k_unpack<6>(qs3, hbits, m4);
            const __m256i q7 = q5k_unpack<7>(qs3, hbits, m4);
            const __m256i s4 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(4));
            const __m256i s5 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(5));
            const __m256i s6 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(6));
            const __m256i s7 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(7));
            for (int t = 0; t < NT; ++t) {
                const block_q8_K* y = (const block_q8_K*) ((const uint8_t*) act[t] + y_off);
                const uint8_t* yq = (const uint8_t*) y->qs;
                __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256((const __m256i*) (yq + 128))), s4);
                __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q5, _mm256_loadu_si256((const __m256i*) (yq + 160))), s5);
                a0 = kq_acc_i16(a0, _mm256_maddubs_epi16(q6, _mm256_loadu_si256((const __m256i*) (yq + 192))), s6);
                a1 = kq_acc_i16(a1, _mm256_maddubs_epi16(q7, _mm256_loadu_si256((const __m256i*) (yq + 224))), s7);
                const __m256i sumi = _mm256_add_epi32(_mm256_load_si256((const __m256i*) sumi_buf[t]),
                                                      _mm256_add_epi32(a0, a1));
                acc.fmadd(t, _mm256_set1_ps(y->d * xd), _mm256_cvtepi32_ps(sumi));
            }
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc.load(t)) + summs[t];
    }
}

