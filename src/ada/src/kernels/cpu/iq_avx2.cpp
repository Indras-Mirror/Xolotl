// src/kernels/cpu/iq_avx2.cpp - the i-quant expert rows in 256-bit lanes, several tokens at once (iq_avx2_rows.inc),
// the activation quantizer, and the choice between this file's rows and the AVX-VNNI build of the same code.

#include "xolotl/kernels/cpu/iq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "xolotl/ggml/ggml_common.h"
#include "xolotl/log.hpp"
#include "xolotl/platform/compiler.hpp"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "xolotl/kernels/cpu/expert_layout.hpp"

#define XOLOTL_IQ_VNNI 0
#define XOLOTL_IQ_BMI2 0
#define XOLOTL_IQ_EXPORT(name) name##_base
#include "iq_avx2_rows.inc"

namespace xolotl::kernels::cpu {

// ggml's quantize_row_q8_K, bit for bit: the signed value of the first element of largest magnitude fixes the
// scale, codes are rounded to nearest-even (ggml's magic-number rounding) and capped at 127, and each 16 codes
// are summed.  An all-zero block writes d = 0 and zero codes and sums.
void quantize_q8_K_avx2(const float* x, void* dst, int64_t k) {
    block_q8_K* y = (block_q8_K*) dst;
    const int64_t nb = k / QK_K;
    const __m256i signbit = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    auto zero_tail = [](block_q8_K& b) {
        const __m256i z = _mm256_setzero_si256();
        _mm256_storeu_si256((__m256i*) (b.qs + 0), z);
        _mm256_storeu_si256((__m256i*) (b.qs + 32), z);
        _mm256_storeu_si256((__m256i*) (b.qs + 64), z);
        _mm256_storeu_si256((__m256i*) (b.qs + 96), z);
        _mm256_storeu_si256((__m256i*) (b.qs + 128), z);
        _mm256_storeu_si256((__m256i*) (b.qs + 160), z);
        _mm256_storeu_si256((__m256i*) (b.qs + 192), z);
        _mm256_storeu_si256((__m256i*) (b.qs + 224), z);
        _mm256_storeu_si256((__m256i*) b.bsums, z);
    };
    for (int64_t i = 0; i < nb; ++i, x += QK_K) {
        // Signed int32 max (from +0.0) tracks the largest positive magnitude and catches any +NaN (> 0x7f800000);
        // unsigned uint32 max (from -0.0 = 0x80000000) tracks the largest negative magnitude and catches any -NaN
        // (> 0xff800000).  When one sign strictly dominates, its signed extreme is mx without a second scan.
        __m256i ms0 = _mm256_setzero_si256();
        __m256i ms1 = _mm256_setzero_si256();
        __m256i mu0 = signbit;
        __m256i mu1 = signbit;
        for (int j = 0; j < QK_K; j += 32) {
            const __m256i v0 = _mm256_castps_si256(_mm256_loadu_ps(x + j));
            const __m256i v1 = _mm256_castps_si256(_mm256_loadu_ps(x + j + 8));
            ms0 = _mm256_max_epi32(ms0, v0);
            mu0 = _mm256_max_epu32(mu0, v0);
            ms1 = _mm256_max_epi32(ms1, v1);
            mu1 = _mm256_max_epu32(mu1, v1);
            const __m256i v2 = _mm256_castps_si256(_mm256_loadu_ps(x + j + 16));
            const __m256i v3 = _mm256_castps_si256(_mm256_loadu_ps(x + j + 24));
            ms0 = _mm256_max_epi32(ms0, v2);
            mu0 = _mm256_max_epu32(mu0, v2);
            ms1 = _mm256_max_epi32(ms1, v3);
            mu1 = _mm256_max_epu32(mu1, v3);
        }
        const __m256i ms = _mm256_max_epi32(ms0, ms1);
        const __m256i mu = _mm256_max_epu32(mu0, mu1);
        __m128i hs = _mm_max_epi32(_mm256_castsi256_si128(ms), _mm256_extracti128_si256(ms, 1));
        __m128i hu = _mm_max_epu32(_mm256_castsi256_si128(mu), _mm256_extracti128_si256(mu, 1));
        hs = _mm_max_epi32(hs, _mm_shuffle_epi32(hs, 0x4E));
        hu = _mm_max_epu32(hu, _mm_shuffle_epi32(hu, 0x4E));
        hs = _mm_max_epi32(hs, _mm_shuffle_epi32(hs, 0xB1));
        hu = _mm_max_epu32(hu, _mm_shuffle_epi32(hu, 0xB1));
        const uint32_t pos_mag = static_cast<uint32_t>(_mm_cvtsi128_si32(hs));
        const uint32_t max_u = static_cast<uint32_t>(_mm_cvtsi128_si32(hu));
        const uint32_t neg_mag = max_u & 0x7fffffffu;
        const bool pos_wins = pos_mag > neg_mag;
        const uint32_t amax_u = pos_wins ? pos_mag : neg_mag;
        if (amax_u > 0x7f800000u) {
            y[i].d = std::numeric_limits<float>::quiet_NaN();
            zero_tail(y[i]);
            continue;
        }
        if (amax_u == 0u) {
            y[i].d = 0.f;
            zero_tail(y[i]);
            continue;
        }

        const uint32_t mx_u = pos_wins ? pos_mag : max_u;
        float mx = _mm_cvtss_f32(_mm_castsi128_ps(_mm_cvtsi32_si128(static_cast<int>(mx_u))));
        if (pos_mag == neg_mag) {
            // Exact +-amax tie: scan four vectors per step for the lowest-index element with |x[j]| == amax.
            const __m256i absmask = _mm256_set1_epi32(0x7fffffff);
            const __m256i amv = _mm256_set1_epi32(static_cast<int>(amax_u));
            for (int j = 0; j < QK_K; j += 32) {
                const __m256i c0 = _mm256_cmpeq_epi32(
                    _mm256_and_si256(absmask, _mm256_castps_si256(_mm256_loadu_ps(x + j))), amv);
                const __m256i c1 = _mm256_cmpeq_epi32(
                    _mm256_and_si256(absmask, _mm256_castps_si256(_mm256_loadu_ps(x + j + 8))), amv);
                const __m256i c2 = _mm256_cmpeq_epi32(
                    _mm256_and_si256(absmask, _mm256_castps_si256(_mm256_loadu_ps(x + j + 16))), amv);
                const __m256i c3 = _mm256_cmpeq_epi32(
                    _mm256_and_si256(absmask, _mm256_castps_si256(_mm256_loadu_ps(x + j + 24))), amv);
                const __m256i any = _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3));
                if (_mm256_movemask_ps(_mm256_castsi256_ps(any)) != 0) {
                    const uint32_t m = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(c0)))
                                     | (static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(c1))) << 8)
                                     | (static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(c2))) << 16)
                                     | (static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(c3))) << 24);
                    mx = x[j + std::countr_zero(m)];
                    break;
                }
            }
        }

        const float iscale = -127.f / mx;
        const float d_val = 1.f / iscale;
        const uint32_t is_bits = std::bit_cast<uint32_t>(iscale) & 0x7fffffffu;
        if (is_bits - 1u >= 0x7f7fffffu) {
            y[i].d = d_val;
            zero_tail(y[i]);
            continue;
        }
        y[i].d = d_val;

        // Quantize 64 floats per half-step (128 per outer step) into 256-bit qs stores and packed 128-bit bsums.
        // For every finite nonzero iscale = -127/mx with |x[j]| <= |mx|, rounded codes stay in [-127, 127], and
        // packs_epi16 saturates signed values to [-128, 127] before both the qs stores and the byte sums.
        const __m256 is = _mm256_set1_ps(iscale);
        auto quant64 = [&](int off) -> __m256i {
            const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(is, _mm256_loadu_ps(x + off)));
            const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(is, _mm256_loadu_ps(x + off + 8)));
            const __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(is, _mm256_loadu_ps(x + off + 16)));
            const __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(is, _mm256_loadu_ps(x + off + 24)));
            const __m256i b01 = _mm256_packs_epi16(_mm256_packs_epi32(q0, q1), _mm256_packs_epi32(q2, q3));
            _mm256_storeu_si256((__m256i*) (y[i].qs + off), _mm256_permutevar8x32_epi32(b01, perm));
            const __m256i d01 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, b01), ones16);

            const __m256i q4 = _mm256_cvtps_epi32(_mm256_mul_ps(is, _mm256_loadu_ps(x + off + 32)));
            const __m256i q5 = _mm256_cvtps_epi32(_mm256_mul_ps(is, _mm256_loadu_ps(x + off + 40)));
            const __m256i q6 = _mm256_cvtps_epi32(_mm256_mul_ps(is, _mm256_loadu_ps(x + off + 48)));
            const __m256i q7 = _mm256_cvtps_epi32(_mm256_mul_ps(is, _mm256_loadu_ps(x + off + 56)));
            const __m256i b23 = _mm256_packs_epi16(_mm256_packs_epi32(q4, q5), _mm256_packs_epi32(q6, q7));
            _mm256_storeu_si256((__m256i*) (y[i].qs + off + 32), _mm256_permutevar8x32_epi32(b23, perm));
            const __m256i d23 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, b23), ones16);

            return _mm256_madd_epi16(_mm256_packs_epi32(d01, d23), ones16);
        };
        for (int j = 0; j < QK_K; j += 128) {
            const __m256i h0 = quant64(j);
            const __m256i h1 = quant64(j + 64);
            const __m256i p = _mm256_packs_epi32(h0, h1);
            const __m128i bs = _mm_add_epi16(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
            _mm_storeu_si128((__m128i*) (y[i].bsums + (j >> 4)), bs);
        }
    }
}

bool iq256_supported(int type) noexcept {
    return type == 16 || type == 17 || type == 18 || type == 21 || type == 22 || type == 23;
}

void iq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) iq256_gu_rows_vnni(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else iq256_gu_rows_base(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void iq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) iq256_rows_vnni(type, w, row_bytes, n, act, nt, out, r0, r1);
    else iq256_rows_base(type, w, row_bytes, n, act, nt, out, r0, r1);
}

void iq_exact_256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                       float* const* out, int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) iq_exact_256_rows_vnni(type, w, row_bytes, n, act, nt, out, r0, r1);
    else iq_exact_256_rows_base(type, w, row_bytes, n, act, nt, out, r0, r1);
}

bool iq4nl256_fits(int n) noexcept { return n > 0 && n % QK4_NL == 0 && n / QK4_NL <= iq4nl_max_blocks; }

void iq4nl256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out,
                        int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) iq4nl256_down_rows_vnni(w, row_bytes, n, hq, nt, out, r0, r1);
    else iq4nl256_down_rows_base(w, row_bytes, n, hq, nt, out, r0, r1);
}

}  // namespace xolotl::kernels::cpu
