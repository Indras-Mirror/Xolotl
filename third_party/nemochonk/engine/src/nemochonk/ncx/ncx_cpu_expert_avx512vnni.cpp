// ncx_cpu_expert_avx512vnni.cpp - optional int8-activation row kernels (AVX-512 VNNI + VBMI), runtime-selected.
// Activations quantised per 64-block (QAct); weights decoded to u8 in registers, one vpdpbusd per 64 weights:
//   S2_E8P: 8 group indices -> one 8x u64 gather of the e8p rows (magnitudes 0..4), the 64 sign bits as a k-mask
//           -> w_u = 4 +/- mag (bias 4 removed with the block sum of the activation)
//   S3_K:   two vpmultishiftqb (low 2-bit fields from the broadcast 16 low bytes, high bit from the broadcast u64)
//           + ternlog -> q in 0..7 (bias 3.5), against the S3-permuted activation copy
//   MXFP4 and other codes: the float AVX-512 kernel.
#include "ncx_cpu_expert_impl.hpp"

#include <immintrin.h>

#include <cstdlib>

namespace ncx::cpux {

namespace {

inline float sb_eff(const uint8_t* sb, int j) {
    const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(sb[0] | (sb[1] << 8))));
    return D * ((float)sb[2 + j] * (1.0f / 255.0f));
}

inline float hsum16(__m512 v) { return _mm512_reduce_add_ps(v); }

static bool kE8pGather = false;
struct E8pInit { E8pInit() { const char* s = std::getenv("NCX_CPU_E8P_GATHER"); kE8pGather = s && std::atoi(s) != 0; } } g_e8p_init;

inline float row_e8p_q(const Tables& T, const uint8_t* rowp, int nsb, const int8_t* xq, const float* d, const float* qs) {
    const __m128i split = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    const __m512i four = _mm512_set1_epi8(4);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    float bias = 0.f;
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * 70;
        for (int j = 0; j < 4; ++j) {
            const uint8_t* g8 = sb + 6 + 16 * j;
            __m512i m;
            if (kE8pGather) {
                const __m128i sp = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)g8), split);
                m = _mm512_i64gather_epi64(_mm512_cvtepu8_epi64(sp), (const void*)T.e8p_raw, 8);
            } else {  // 8 plain u64 loads + inserts (the gather is slow on some cores)
                const uint64_t* t64 = (const uint64_t*)T.e8p_raw;
                const __m128i a0 = _mm_insert_epi64(_mm_cvtsi64_si128((long long)t64[g8[0]]), (long long)t64[g8[2]], 1);
                const __m128i a1 = _mm_insert_epi64(_mm_cvtsi64_si128((long long)t64[g8[4]]), (long long)t64[g8[6]], 1);
                const __m128i a2 = _mm_insert_epi64(_mm_cvtsi64_si128((long long)t64[g8[8]]), (long long)t64[g8[10]], 1);
                const __m128i a3 = _mm_insert_epi64(_mm_cvtsi64_si128((long long)t64[g8[12]]), (long long)t64[g8[14]], 1);
                m = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set_m128i(a1, a0)), _mm256_set_m128i(a3, a2), 1);
            }
            uint64_t lo8, hi8;
            std::memcpy(&lo8, g8, 8);
            std::memcpy(&hi8, g8 + 8, 8);
            const __mmask64 k = _cvtu64_mask64(_pext_u64(lo8, 0xFF00FF00FF00FF00ull) | (_pext_u64(hi8, 0xFF00FF00FF00FF00ull) << 32));
            const __m512i w = _mm512_mask_sub_epi8(_mm512_add_epi8(m, four), k, four, m);
            const int sub = 4 * s + j;
            const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, _mm512_loadu_si512((const void*)(xq + 64 * sub)));
            const float sc = sb_eff(sb, j) * d[sub];
            bias += sc * qs[sub];
            if (j & 1) acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_set1_ps(sc), acc1);
            else acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_set1_ps(sc), acc0);
        }
    }
    return hsum16(_mm512_add_ps(acc0, acc1)) - 4.0f * bias;
}

inline float row_s3_q(const uint8_t* rowp, int nsb, const int8_t* xq, const float* d, const float* qs, __m512i ctl_lo, __m512i ctl_hi) {
    const __m512i three = _mm512_set1_epi8(3), seven = _mm512_set1_epi8(7);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    float bias = 0.f;
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * 102;
        for (int j = 0; j < 4; ++j) {
            const __m512i lo = _mm512_broadcast_i64x2(_mm_loadu_si128((const __m128i*)(sb + 6 + 16 * j)));
            unsigned long long h;
            std::memcpy(&h, sb + 70 + 8 * j, 8);
            const __m512i A = _mm512_multishift_epi64_epi8(ctl_lo, lo);
            const __m512i B = _mm512_multishift_epi64_epi8(ctl_hi, _mm512_set1_epi64((long long)h));
            const __m512i q = _mm512_and_si512(_mm512_ternarylogic_epi32(A, B, three, 0xE4), seven);  // (A&3)|(B&~3), &7
            const int sub = 4 * s + j;
            const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q, _mm512_loadu_si512((const void*)(xq + 64 * sub)));
            const float sc = sb_eff(sb, j) * d[sub];
            bias += sc * qs[sub];
            if (j & 1) acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_set1_ps(sc), acc1);
            else acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_set1_ps(sc), acc0);
        }
    }
    return hsum16(_mm512_add_ps(acc0, acc1)) - 3.5f * bias;
}

}  // namespace

void rows_dot_q_avx512vnni(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                           const float* x, const QAct& q, float* out) {
    if ((code == DC_E8P || code == DC_S3) && (K & 255) == 0) {
        const int nsb = K >> 8;
        const size_t rowb = (size_t)nsb * (size_t)sb_bytes(code);
        if (code == DC_E8P) {
            for (int i = 0; i < nrows; ++i) out[i] = row_e8p_q(T, base + (size_t)(r0 + i) * rowb, nsb, q.qn, q.d, q.qsum);
        } else {
            alignas(64) uint8_t cl[64], ch[64];
            for (int p = 0; p < 64; ++p) {
                const int j = p >> 3, k = p & 7;
                cl[p] = (uint8_t)(2 * (8 * (j >> 1) + k));          // bit offset in low qword (j & 1)
                ch[p] = (uint8_t)((s3_perm_elem(p) - 2) & 63);      // hi bit of the element lands on bit 2
            }
            const __m512i ctl_lo = _mm512_load_si512((const void*)cl), ctl_hi = _mm512_load_si512((const void*)ch);
            for (int i = 0; i < nrows; ++i) out[i] = row_s3_q(base + (size_t)(r0 + i) * rowb, nsb, q.qs3, q.d, q.qsum, ctl_lo, ctl_hi);
        }
        return;
    }
    rows_dot_avx512(T, code, base, rows, K, r0, nrows, x, out);
}

}  // namespace ncx::cpux
