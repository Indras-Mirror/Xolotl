// src/kernels/cpu/q2_avx2_rows.inc - the Q2_0 expert rows in 256-bit lanes, several tokens at once.
//
// Included by q2_avx2.cpp (BASALT_Q2_VNNI 0: `maddubs` and `madd`) and q2_avx2_vnni.cpp (BASALT_Q2_VNNI 1: the AVX-VNNI
// instruction that does both), which name the exported function through BASALT_Q2_EXPORT.  The arithmetic is the
// AVX-512 kernels': codes 0..3 against the int8 activation per 32-value chunk, times the weight scale and the chunk
// scale, minus the weight scale times the chunk's `hx` (the -1 code offset).  The four-wise integer sums are exact on
// both builds (codes 0..3, activations -127..127), so the two give the same bits.

namespace basalt::kernels::cpu {
namespace {

inline float h2f(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}

// 8 bytes of 2-bit codes (value i in byte i/4, bits 2*(i%4)) -> 32 unsigned byte codes in value order.
inline __m256i unpack32(const uint8_t* codes8) {
    const __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) codes8));
    const __m256i a = _mm256_or_si256(b, _mm256_slli_epi32(b, 12));
    const __m256i even = _mm256_and_si256(a, _mm256_set1_epi32(0x00030003));
    const __m256i odd = _mm256_and_si256(_mm256_slli_epi32(a, 6), _mm256_set1_epi32(0x03000300));
    return _mm256_or_si256(even, odd);
}

// Four-wise sums of u8 x s8 products into int32 lanes.
inline __m256i q2_dot4(__m256i u8, __m256i s8) {
#if BASALT_Q2_VNNI
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u8, s8);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), _mm256_set1_epi16(1));
#endif
}

inline float hsum8(__m256 acc) {
    const __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    const __m128 s = _mm_add_ps(h, _mm_movehl_ps(h, h));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

template <int I, int NT, class T>
inline T pick_ptr(T const* arr) {
    if constexpr (I < NT) return arr[I];
    else return nullptr;
}

// an ActQ holds at most MAXC chunks, so nblocks <= MAXC / 2
template <int NT>
void rows(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, float* const* out, int r0, int r1) {
    if (r0 >= r1) return;
    if (nblocks <= 0) {
        for (int t = 0; t < NT; ++t)
            for (int r = r0; r < r1; ++r) out[t][r] = 0.f;
        return;
    }
    // hxs[b * 8 + t]: the block's two chunk corrections summed per token (zero-padded to 8 lanes), computed once per call.
    alignas(32) float hxs[(MAXC / 2) * 8];
    for (int b = 0; b < nblocks; ++b) {
        float* hb = hxs + (size_t) b * 8;
        for (int t = 0; t < NT; ++t) hb[t] = a[t]->hx[2 * b] + a[t]->hx[2 * b + 1];
        if constexpr (NT < 8) {
            for (int t = NT; t < 8; ++t) hb[t] = 0.f;
        }
    }
    const ActQ* const p0 = pick_ptr<0, NT>(a);
    [[maybe_unused]] const ActQ* const p1 = pick_ptr<1, NT>(a);
    [[maybe_unused]] const ActQ* const p2 = pick_ptr<2, NT>(a);
    [[maybe_unused]] const ActQ* const p3 = pick_ptr<3, NT>(a);
    [[maybe_unused]] const ActQ* const p4 = pick_ptr<4, NT>(a);
    [[maybe_unused]] const ActQ* const p5 = pick_ptr<5, NT>(a);
    [[maybe_unused]] const ActQ* const p6 = pick_ptr<6, NT>(a);
    [[maybe_unused]] const ActQ* const p7 = pick_ptr<7, NT>(a);
    float* const o0 = pick_ptr<0, NT>(out);
    [[maybe_unused]] float* const o1 = pick_ptr<1, NT>(out);
    [[maybe_unused]] float* const o2 = pick_ptr<2, NT>(out);
    [[maybe_unused]] float* const o3 = pick_ptr<3, NT>(out);
    [[maybe_unused]] float* const o4 = pick_ptr<4, NT>(out);
    [[maybe_unused]] float* const o5 = pick_ptr<5, NT>(out);
    [[maybe_unused]] float* const o6 = pick_ptr<6, NT>(out);
    [[maybe_unused]] float* const o7 = pick_ptr<7, NT>(out);
    for (int r = r0; r < r1; ++r) {
        __m256 a0 = _mm256_setzero_ps();
        [[maybe_unused]] __m256 a1 = _mm256_setzero_ps();
        [[maybe_unused]] __m256 a2 = _mm256_setzero_ps();
        [[maybe_unused]] __m256 a3 = _mm256_setzero_ps();
        [[maybe_unused]] __m256 a4 = _mm256_setzero_ps();
        [[maybe_unused]] __m256 a5 = _mm256_setzero_ps();
        [[maybe_unused]] __m256 a6 = _mm256_setzero_ps();
        [[maybe_unused]] __m256 a7 = _mm256_setzero_ps();
        __m256 vcorr = _mm256_setzero_ps();
        const uint8_t* blk = w + (size_t) r * row_bytes;
        int b = 0;
        do {
            const __m256 vd = _mm256_set1_ps(h2f(blk));
            vcorr = _mm256_add_ps(vcorr, _mm256_mul_ps(vd, _mm256_load_ps(hxs + (size_t) b * 8)));
            auto mac = [&](__m256& acc, const int8_t* qp, const float* sp, __m256i wv) {
                const __m256i dot = q2_dot4(wv, _mm256_loadu_si256((const __m256i*) qp));
                acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_broadcast_ss(sp)), _mm256_cvtepi32_ps(dot), acc);
            };
            // Decode 32 codes at a time (lo then hi) so only one weight register is live across all NT tokens.
            for (int h = 0; h < 2; ++h) {
                const __m256i wv = unpack32(blk + 2 + (size_t) h * 8);
                const size_t qoff = (size_t) b * 64 + (size_t) h * 32;
                const size_t soff = (size_t) b * 2 + (size_t) h;
                if constexpr (NT > 0) mac(a0, p0->q + qoff, p0->scale + soff, wv);
                if constexpr (NT > 1) mac(a1, p1->q + qoff, p1->scale + soff, wv);
                if constexpr (NT > 2) mac(a2, p2->q + qoff, p2->scale + soff, wv);
                if constexpr (NT > 3) mac(a3, p3->q + qoff, p3->scale + soff, wv);
                if constexpr (NT > 4) mac(a4, p4->q + qoff, p4->scale + soff, wv);
                if constexpr (NT > 5) mac(a5, p5->q + qoff, p5->scale + soff, wv);
                if constexpr (NT > 6) mac(a6, p6->q + qoff, p6->scale + soff, wv);
                if constexpr (NT > 7) mac(a7, p7->q + qoff, p7->scale + soff, wv);
            }
            blk += 18;
        } while (++b < nblocks);
        alignas(32) float corr[8];
        _mm256_store_ps(corr, vcorr);
        if constexpr (NT > 0) o0[r] = hsum8(a0) - corr[0];
        if constexpr (NT > 1) o1[r] = hsum8(a1) - corr[1];
        if constexpr (NT > 2) o2[r] = hsum8(a2) - corr[2];
        if constexpr (NT > 3) o3[r] = hsum8(a3) - corr[3];
        if constexpr (NT > 4) o4[r] = hsum8(a4) - corr[4];
        if constexpr (NT > 5) o5[r] = hsum8(a5) - corr[5];
        if constexpr (NT > 6) o6[r] = hsum8(a6) - corr[6];
        if constexpr (NT > 7) o7[r] = hsum8(a7) - corr[7];
    }
}

}  // namespace

void BASALT_Q2_EXPORT(q2_0_gguf_rows_multi_avx2)(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a,
                                                 int nt, float* const* out, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int k = nt - t0 < MAXT ? nt - t0 : MAXT;
        switch (k) {
            case 1: rows<1>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 2: rows<2>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 3: rows<3>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 4: rows<4>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 5: rows<5>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 6: rows<6>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 7: rows<7>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 8: rows<8>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            default: break;
        }
    }
}

}  // namespace basalt::kernels::cpu
