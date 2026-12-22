// SPDX-License-Identifier: MIT
// CPU row dot products and activation quantizers of the ggml formats the native experts use, x86 AVX2 form.
// Taken from ggml/src/ggml-cpu/arch/x86/quants.c and ggml/src/ggml-cpu/quants.c of llama.cpp commit
// 3cf03257f219afbe7334045ff7c6a06ac68c627d (https://github.com/ggml-org/llama.cpp), with the other instruction
// sets stripped.  Copyright (c) 2023-2026 The ggml authors.  MIT licence: see THIRD_PARTY_LICENSES.
//
// Built twice, with AVX2 and with AVX-512 flags, each with its own name for ggml_get_type_traits_cpu; the
// dispatcher in ggml_cpu_dispatch.cpp picks one at run time.
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "xolotl/ggml/ggml_common.h"

#include "ggml_impl.h"

#include <assert.h>
#include <immintrin.h>
#include <math.h>

#if !defined(__AVX2__) || !defined(__F16C__)
#error "ggml_cpu_dots.c needs AVX2 and F16C"
#endif

// The vector F16C intrinsics also give the scalar conversions inline code in the dot loops.
static inline float ggml_cpu_fp16_to_fp32(unsigned short x) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) x)));
}

static inline unsigned short ggml_cpu_fp32_to_fp16(float x) {
    return (unsigned short) _mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(x), 0));
}

#define GGML_CPU_FP16_TO_FP32(x) ggml_cpu_fp16_to_fp32(x)
#define GGML_CPU_FP32_TO_FP16(x) ggml_cpu_fp32_to_fp16(x)
#define UNUSED GGML_UNUSED

void quantize_row_q8_K_ref(const float * GGML_RESTRICT x, block_q8_K * GGML_RESTRICT y, int64_t k);

// some compilers don't provide _mm256_set_m128i, e.g. gcc 7
#define MM256_SET_M128I(a, b) _mm256_insertf128_si256(_mm256_castsi128_si256(b), (a), 1)

// horizontally add 8 floats
static inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// horizontally add 8 int32_t
static inline int hsum_i32_8(const __m256i a) {
    const __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extractf128_si256(a, 1));
    const __m128i hi64 = _mm_unpackhi_epi64(sum128, sum128);
    const __m128i sum64 = _mm_add_epi32(hi64, sum128);
    const __m128i hi32  = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32));
}

static inline __m256i mul_add_epi8(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return _mm256_maddubs_epi16(ax, sy);
}

// spread 32 bits to 32 bytes { 0x00, 0xFF }
static inline __m256i bytes_from_bits_32(const uint8_t * x) {
    uint32_t x32;
    memcpy(&x32, x, sizeof(uint32_t));
    const __m256i shuf_mask = _mm256_set_epi64x(
            0x0303030303030303, 0x0202020202020202,
            0x0101010101010101, 0x0000000000000000);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(x32), shuf_mask);
    const __m256i bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe);
    bytes = _mm256_or_si256(bytes, bit_mask);
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}

// Unpack 32 4-bit fields into 32 bytes
// The output vector contains 32 bytes, each one in [ 0 .. 15 ] interval
static inline __m256i bytes_from_nibbles_32(const uint8_t * rsi)
{
    const __m128i tmp = _mm_loadu_si128((const __m128i *)rsi);
    const __m256i bytes = MM256_SET_M128I(_mm_srli_epi16(tmp, 4), tmp);
    const __m256i lowMask = _mm256_set1_epi8( 0xF );
    return _mm256_and_si256(lowMask, bytes);
}

// add int16_t pairwise and return as float vector
static inline __m256 sum_i16_pairs_float(const __m256i x) {
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i summed_pairs = _mm256_madd_epi16(ones, x);
    return _mm256_cvtepi32_ps(summed_pairs);
}

static inline __m256 mul_sum_us8_pairs_float(const __m256i ax, const __m256i sy) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i summed_pairs = _mm256_dpbusd_epi32(zero, ax, sy);
    return _mm256_cvtepi32_ps(summed_pairs);
#elif defined(__AVXVNNI__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i summed_pairs = _mm256_dpbusd_avx_epi32(zero, ax, sy);
    return _mm256_cvtepi32_ps(summed_pairs);
#else
    // Perform multiplication and create 16-bit values
    const __m256i dot = _mm256_maddubs_epi16(ax, sy);
    return sum_i16_pairs_float(dot);
#endif
}

// multiply int8_t, add results pairwise twice and return as float vector
static inline __m256 mul_sum_i8_pairs_float(const __m256i x, const __m256i y) {
#if __AVXVNNIINT8__
    const __m256i zero = _mm256_setzero_si256();
    const __m256i summed_pairs = _mm256_dpbssd_epi32(zero, x, y);
    return _mm256_cvtepi32_ps(summed_pairs);
#else
    // Get absolute values of x vectors
    const __m256i ax = _mm256_sign_epi8(x, x);
    // Sign the values of the y vectors
    const __m256i sy = _mm256_sign_epi8(y, x);
    return mul_sum_us8_pairs_float(ax, sy);
#endif
}

static void quantize_row_q8_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK8_0 == 32);
    assert(k % QK8_0 == 0);
    const int nb = k / QK8_0;

    block_q8_0 * GGML_RESTRICT y = vy;

    for (int i = 0; i < nb; i++) {
        // Load elements into 4 AVX vectors
        __m256 v0 = _mm256_loadu_ps( x );
        __m256 v1 = _mm256_loadu_ps( x + 8 );
        __m256 v2 = _mm256_loadu_ps( x + 16 );
        __m256 v3 = _mm256_loadu_ps( x + 24 );
        x += 32;

        // Compute max(abs(e)) for the block
        const __m256 signBit = _mm256_set1_ps( -0.0f );
        __m256 maxAbs = _mm256_andnot_ps( signBit, v0 );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v1 ) );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v2 ) );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v3 ) );

        __m128 max4 = _mm_max_ps( _mm256_extractf128_ps( maxAbs, 1 ), _mm256_castps256_ps128( maxAbs ) );
        max4 = _mm_max_ps( max4, _mm_movehl_ps( max4, max4 ) );
        max4 = _mm_max_ss( max4, _mm_movehdup_ps( max4 ) );
        const float maxScalar = _mm_cvtss_f32( max4 );

        // Quantize these floats
        const float d = maxScalar / 127.f;
        y[i].d = GGML_CPU_FP32_TO_FP16(d);
        const float id = ( maxScalar != 0.0f ) ? 127.f / maxScalar : 0.0f;
        const __m256 mul = _mm256_set1_ps( id );

        // Apply the multiplier
        v0 = _mm256_mul_ps( v0, mul );
        v1 = _mm256_mul_ps( v1, mul );
        v2 = _mm256_mul_ps( v2, mul );
        v3 = _mm256_mul_ps( v3, mul );

        // Round to nearest integer
        v0 = _mm256_round_ps( v0, _MM_ROUND_NEAREST );
        v1 = _mm256_round_ps( v1, _MM_ROUND_NEAREST );
        v2 = _mm256_round_ps( v2, _MM_ROUND_NEAREST );
        v3 = _mm256_round_ps( v3, _MM_ROUND_NEAREST );

        // Convert floats to integers
        __m256i i0 = _mm256_cvtps_epi32( v0 );
        __m256i i1 = _mm256_cvtps_epi32( v1 );
        __m256i i2 = _mm256_cvtps_epi32( v2 );
        __m256i i3 = _mm256_cvtps_epi32( v3 );

        // Convert int32 to int16
        i0 = _mm256_packs_epi32( i0, i1 );	// 0, 1, 2, 3,  8, 9, 10, 11,  4, 5, 6, 7, 12, 13, 14, 15
        i2 = _mm256_packs_epi32( i2, i3 );	// 16, 17, 18, 19,  24, 25, 26, 27,  20, 21, 22, 23, 28, 29, 30, 31
                                            // Convert int16 to int8
        i0 = _mm256_packs_epi16( i0, i2 );	// 0, 1, 2, 3,  8, 9, 10, 11,  16, 17, 18, 19,  24, 25, 26, 27,  4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31

        // We got our precious signed bytes, but the order is now wrong
        // These AVX2 pack instructions process 16-byte pieces independently
        // The following instruction is fixing the order
        const __m256i perm = _mm256_setr_epi32( 0, 4, 1, 5, 2, 6, 3, 7 );
        i0 = _mm256_permutevar8x32_epi32( i0, perm );

        _mm256_storeu_si256((__m256i *)y[i].qs, i0);
    }
}

static inline float q8_1_finite_c(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

static void quantize_row_q8_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK8_1 == 0);
    const int nb = k / QK8_1;

    block_q8_1 * GGML_RESTRICT y = vy;
    for (int i = 0; i < nb; i++) {
        // Load elements into 4 AVX vectors
        __m256 v0 = _mm256_loadu_ps( x );
        __m256 v1 = _mm256_loadu_ps( x + 8 );
        __m256 v2 = _mm256_loadu_ps( x + 16 );
        __m256 v3 = _mm256_loadu_ps( x + 24 );
        x += 32;

        // Preserve NaN in any lane (x86 vmaxps drops a NaN in its first operand).
        const __m256 nan_mask = _mm256_or_ps(
            _mm256_cmp_ps( v0, v1, _CMP_UNORD_Q ),
            _mm256_cmp_ps( v2, v3, _CMP_UNORD_Q ) );
        if (_mm256_movemask_ps(nan_mask) != 0) {
            const float qnan = fp32_from_bits(0x7fc00000u);
            y[i].d = GGML_CPU_FP32_TO_FP16(qnan);
            y[i].s = GGML_CPU_FP32_TO_FP16(qnan);
            memset(y[i].qs, 0, sizeof(y[i].qs));
            continue;
        }

        // Compute max(abs(e)) for the block
        const __m256 signBit = _mm256_set1_ps( -0.0f );
        __m256 maxAbs = _mm256_andnot_ps( signBit, v0 );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v1 ) );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v2 ) );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v3 ) );

        __m128 max4 = _mm_max_ps( _mm256_extractf128_ps( maxAbs, 1 ), _mm256_castps256_ps128( maxAbs ) );
        max4 = _mm_max_ps( max4, _mm_movehl_ps( max4, max4 ) );
        max4 = _mm_max_ss( max4, _mm_movehdup_ps( max4 ) );
        const float max_scalar = _mm_cvtss_f32( max4 );

        // Quantize these floats, keeping fp16 scale and sum finite (matching q8_1_finite.hpp on GPU)
        const float raw_d = max_scalar / 127.f;
        const int d_clamped = raw_d > 65504.0f;
        const float d = d_clamped ? 65504.0f : raw_d;
        y[i].d = GGML_CPU_FP32_TO_FP16(d);
        float id = d_clamped ? (1.0f / 65504.0f) : (( max_scalar != 0.0f ) ? 127.f / max_scalar : 0.0f);
        if (!isfinite(id)) id = 0.0f;
        const __m256 mul = _mm256_set1_ps( id );

        // Apply the multiplier
        v0 = _mm256_mul_ps( v0, mul );
        v1 = _mm256_mul_ps( v1, mul );
        v2 = _mm256_mul_ps( v2, mul );
        v3 = _mm256_mul_ps( v3, mul );

        // Round to nearest integer
        v0 = _mm256_round_ps( v0, _MM_ROUND_NEAREST );
        v1 = _mm256_round_ps( v1, _MM_ROUND_NEAREST );
        v2 = _mm256_round_ps( v2, _MM_ROUND_NEAREST );
        v3 = _mm256_round_ps( v3, _MM_ROUND_NEAREST );

        if (d_clamped) {
            const __m256 q_min = _mm256_set1_ps( -127.0f );
            const __m256 q_max = _mm256_set1_ps(  127.0f );
            v0 = _mm256_min_ps( _mm256_max_ps( v0, q_min ), q_max );
            v1 = _mm256_min_ps( _mm256_max_ps( v1, q_min ), q_max );
            v2 = _mm256_min_ps( _mm256_max_ps( v2, q_min ), q_max );
            v3 = _mm256_min_ps( _mm256_max_ps( v3, q_min ), q_max );
        }

        // Convert floats to integers
        __m256i i0 = _mm256_cvtps_epi32( v0 );
        __m256i i1 = _mm256_cvtps_epi32( v1 );
        __m256i i2 = _mm256_cvtps_epi32( v2 );
        __m256i i3 = _mm256_cvtps_epi32( v3 );

        // Compute the sum of the quants and set y[i].s
        const float sum_f = d * (float) hsum_i32_8(_mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
        y[i].s = GGML_CPU_FP32_TO_FP16(q8_1_finite_c(sum_f));

        // Convert int32 to int16
        i0 = _mm256_packs_epi32( i0, i1 );	// 0, 1, 2, 3,  8, 9, 10, 11,  4, 5, 6, 7, 12, 13, 14, 15
        i2 = _mm256_packs_epi32( i2, i3 );	// 16, 17, 18, 19,  24, 25, 26, 27,  20, 21, 22, 23, 28, 29, 30, 31
                                            // Convert int16 to int8
        i0 = _mm256_packs_epi16( i0, i2 );	// 0, 1, 2, 3,  8, 9, 10, 11,  16, 17, 18, 19,  24, 25, 26, 27,  4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31

        // We got our precious signed bytes, but the order is now wrong
        // These AVX2 pack instructions process 16-byte pieces independently
        // The following instruction is fixing the order
        const __m256i perm = _mm256_setr_epi32( 0, 4, 1, 5, 2, 6, 3, 7 );
        i0 = _mm256_permutevar8x32_epi32( i0, perm );

        _mm256_storeu_si256((__m256i *)y[i].qs, i0);
    }
}

static inline __m256i get_scale_shuffle_k4(int i) {
    static const uint8_t k_shuffle[256] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
         2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
         6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
        14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15
    };
    return _mm256_loadu_si256((const __m256i*)k_shuffle + i);
}

static inline __m128i get_scale_shuffle(int i) {
    static const uint8_t k_shuffle[128] = {
         0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15
    };
    return _mm_loadu_si128((const __m128i*)k_shuffle + i);
}

static void ggml_vec_dot_q5_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    int ib = 0;

    assert(n % qk == 0);
    assert(qk == QK5_0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    // Initialize accumulator with zeros
    __m256 acc = _mm256_setzero_ps();

    // Main loop
    for (; ib < nb; ++ib) {
        /* Compute combined scale for the block */
        const __m256 d = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d) * GGML_CPU_FP16_TO_FP32(y[ib].d));

        __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        __m256i bxhi = bytes_from_bits_32(x[ib].qh);
        bxhi = _mm256_andnot_si256(bxhi, _mm256_set1_epi8((char)0xF0));
        qx = _mm256_or_si256(qx, bxhi);

        __m256i qy = _mm256_loadu_si256((const __m256i *)y[ib].qs);

        const __m256 q = mul_sum_i8_pairs_float(qx, qy);

        /* Multiply q with scale and accumulate */
        acc = _mm256_fmadd_ps(d, q, acc);
    }

    *s = hsum_float_8(acc);
}

static void ggml_vec_dot_q5_1_q8_1(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    int ib = 0;

    assert(n % qk == 0);
    assert(qk == QK5_1);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

    // Initialize accumulator with zeros
    __m256 acc = _mm256_setzero_ps();

    float summs = 0.0f;

    // Main loop
    for (; ib < nb; ++ib) {
        const __m256 dx = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d));

        summs += GGML_CPU_FP16_TO_FP32(x[ib].m) * GGML_CPU_FP16_TO_FP32(y[ib].s);

        __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        __m256i bxhi = bytes_from_bits_32(x[ib].qh);
        bxhi = _mm256_and_si256(bxhi, _mm256_set1_epi8(0x10));
        qx = _mm256_or_si256(qx, bxhi);

        const __m256 dy = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[ib].d));
        const __m256i qy = _mm256_loadu_si256((const __m256i *)y[ib].qs);

        const __m256 q = mul_sum_us8_pairs_float(qx, qy);

        acc = _mm256_fmadd_ps(q, _mm256_mul_ps(dx, dy), acc);
    }

    *s = hsum_float_8(acc) + summs;
}

static void ggml_vec_dot_q8_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q8_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    // Initialize accumulator with zeros
    __m256 acc = _mm256_setzero_ps();

    // Main loop
    for (; ib < nb; ++ib) {
        // Compute combined scale for the block
        const __m256 d = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d) * GGML_CPU_FP16_TO_FP32(y[ib].d));
        __m256i qx = _mm256_loadu_si256((const __m256i *)x[ib].qs);
        __m256i qy = _mm256_loadu_si256((const __m256i *)y[ib].qs);

        const __m256 q = mul_sum_i8_pairs_float(qx, qy);

        // Multiply q with scale and accumulate
        acc = _mm256_fmadd_ps( d, q, acc );
    }

    sumf = hsum_float_8(acc);
    for (; ib < nb; ++ib) {
        int sumi = 0;

        for (int j = 0; j < qk; j++) {
            sumi += x[ib].qs[j]*y[ib].qs[j];
        }

        sumf += sumi*(GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d));
    }

    *s = sumf;
}

static inline __m256i get_scale_shuffle_q3k(int i) {
    static const uint8_t k_shuffle[128] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    };
    return _mm256_loadu_si256((const __m256i*)k_shuffle + i);
}

static void ggml_vec_dot_q2_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0xF);

    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        const uint8_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const __m128i mins_and_scales = _mm_loadu_si128((const __m128i*)x[i].scales);
        const __m128i scales8 = _mm_and_si128(mins_and_scales, m4);
        const __m128i mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
        const __m256i mins = _mm256_cvtepi8_epi16(mins8);
        const __m256i prod = _mm256_madd_epi16(mins, _mm256_loadu_si256((const __m256i*)y[i].bsums));

        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&dmin), _mm256_cvtepi32_ps(prod), acc);

        const __m256i all_scales = _mm256_cvtepi8_epi16(scales8);
        const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
        const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
        const __m256i scales[2] = {MM256_SET_M128I(l_scales, l_scales), MM256_SET_M128I(h_scales, h_scales)};

        __m256i sumi = _mm256_setzero_si256();

        for (int j = 0; j < QK_K/128; ++j) {

            const __m256i q2bits = _mm256_loadu_si256((const __m256i*)q2); q2 += 32;

            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            const __m256i q2_0 = _mm256_and_si256(q2bits, m3);
            const __m256i q2_1 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), m3);
            const __m256i q2_2 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), m3);
            const __m256i q2_3 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), m3);

            __m256i p0 = _mm256_maddubs_epi16(q2_0, q8_0);
            __m256i p1 = _mm256_maddubs_epi16(q2_1, q8_1);
            __m256i p2 = _mm256_maddubs_epi16(q2_2, q8_2);
            __m256i p3 = _mm256_maddubs_epi16(q2_3, q8_3);

            p0 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(0)), p0);
            p1 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(1)), p1);
            p2 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(2)), p2);
            p3 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(3)), p3);

            p0 = _mm256_add_epi32(p0, p1);
            p2 = _mm256_add_epi32(p2, p3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p2));
        }

        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);

    }

    *s = hsum_float_8(acc);
}

static void ggml_vec_dot_q3_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;

    const block_q3_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i mone = _mm256_set1_epi8(1);
    const __m128i m32 = _mm_set1_epi8(32);

    __m256 acc = _mm256_setzero_ps();

    uint32_t aux[3];

    for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        // Set up scales
        memcpy(aux, x[i].scales, 12);
        __m128i scales128 = _mm_set_epi32(
                ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4),
                ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4),
                (aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4),
                (aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4));
        scales128 = _mm_sub_epi8(scales128, m32);
        const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
        const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
        const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
        const __m256i scales[2] = {MM256_SET_M128I(l_scales, l_scales), MM256_SET_M128I(h_scales, h_scales)};

        // high bit
        const __m256i hbits = _mm256_loadu_si256((const __m256i*)x[i].hmask);

        // integer accumulator
        __m256i sumi = _mm256_setzero_si256();

        int bit = 0;
        int is  = 0;

        for (int j = 0; j < QK_K/128; ++j) {
            // load low 2 bits
            const __m256i q3bits = _mm256_loadu_si256((const __m256i*)q3); q3 += 32;

            // prepare low and high bits
            const __m256i q3l_0 = _mm256_and_si256(q3bits, m3);
            const __m256i q3h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
            ++bit;

            const __m256i q3l_1 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 2), m3);
            const __m256i q3h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
            ++bit;

            const __m256i q3l_2 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 4), m3);
            const __m256i q3h_2 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
            ++bit;

            const __m256i q3l_3 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 6), m3);
            const __m256i q3h_3 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
            ++bit;

            // load Q8 quants
            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            // Dot product: we multiply the 2 low bits and 1 high bit part separately, so we can use _mm256_maddubs_epi16,
            // and then subtract. The high bit part has the 2 already subtracted (and so, it is zero if the high bit was not set,
            // and 2 if the high bit was set)
            __m256i q8s_0 = _mm256_maddubs_epi16(q3h_0, q8_0);
            __m256i q8s_1 = _mm256_maddubs_epi16(q3h_1, q8_1);
            __m256i q8s_2 = _mm256_maddubs_epi16(q3h_2, q8_2);
            __m256i q8s_3 = _mm256_maddubs_epi16(q3h_3, q8_3);

            __m256i p16_0 = _mm256_maddubs_epi16(q3l_0, q8_0);
            __m256i p16_1 = _mm256_maddubs_epi16(q3l_1, q8_1);
            __m256i p16_2 = _mm256_maddubs_epi16(q3l_2, q8_2);
            __m256i p16_3 = _mm256_maddubs_epi16(q3l_3, q8_3);

            p16_0 = _mm256_sub_epi16(p16_0, q8s_0);
            p16_1 = _mm256_sub_epi16(p16_1, q8s_1);
            p16_2 = _mm256_sub_epi16(p16_2, q8s_2);
            p16_3 = _mm256_sub_epi16(p16_3, q8s_3);

            // multiply with scales
            p16_0 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(is + 0)), p16_0);
            p16_1 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(is + 1)), p16_1);
            p16_2 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(is + 2)), p16_2);
            p16_3 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(is + 3)), p16_3);

            // accumulate
            p16_0 = _mm256_add_epi32(p16_0, p16_1);
            p16_2 = _mm256_add_epi32(p16_2, p16_3);
            sumi  = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_2));

        }

        // multiply with block scale and accumulate
        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);

    }

    *s = hsum_float_8(acc);
}

static void ggml_vec_dot_q4_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];


    const __m256i m4 = _mm256_set1_epi8(0xF);

    __m256 acc = _mm256_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();

   for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));

        const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y[i].bsums);
        const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        const __m128i sc128  = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = MM256_SET_M128I(sc128, sc128);

        __m256i sumi = _mm256_setzero_si256();

        for (int j = 0; j < QK_K/64; ++j) {

            const __m256i scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+0));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+1));

            const __m256i q4bits = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            const __m256i q8l = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            __m256i p16l = _mm256_maddubs_epi16(q4l, q8l);
            p16l = _mm256_madd_epi16(scale_l, p16l);

            const __m256i q8h = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            __m256i p16h = _mm256_maddubs_epi16(q4h, q8h);
            p16h = _mm256_madd_epi16(scale_h, p16h);
            const __m256i sumj = _mm256_add_epi32(p16l, p16h);

            sumi = _mm256_add_epi32(sumi, sumj);
        }

        __m256 vd = _mm256_set1_ps(d);
        acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);

    }

    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));

    *s = hsum_float_8(acc) + _mm_cvtss_f32(acc_m);

}

static void ggml_vec_dot_q5_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy,  size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];


    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    const __m256i mone  = _mm256_set1_epi8(1);

    __m256 acc = _mm256_setzero_ps();

    float summs = 0.f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q5 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));

        const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y[i].bsums);
        const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
        summs += dmin * _mm_extract_epi32(hsum, 0);

        const __m128i sc128  = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = MM256_SET_M128I(sc128, sc128);

        const __m256i hbits = _mm256_loadu_si256((const __m256i*)x[i].qh);
        __m256i hmask = mone;

        __m256i sumi = _mm256_setzero_si256();

        int bit = 0;

        for (int j = 0; j < QK_K/64; ++j) {

            const __m256i scale_0 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+0));
            const __m256i scale_1 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+1));

            const __m256i q5bits = _mm256_loadu_si256((const __m256i*)q5); q5 += 32;

            const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
            const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_0  = _mm256_add_epi8(q5l_0, q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_1  = _mm256_add_epi8(q5l_1, q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            __m256i p16_0 = _mm256_maddubs_epi16(q5_0, q8_0);
            __m256i p16_1 = _mm256_maddubs_epi16(q5_1, q8_1);

            p16_0 = _mm256_madd_epi16(scale_0, p16_0);
            p16_1 = _mm256_madd_epi16(scale_1, p16_1);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));

        }

        __m256 vd = _mm256_set1_ps(d);
        acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);

    }

    *s = hsum_float_8(acc) + summs;

}

static const int8_t keven_signs_q2xs[1024] = {
     1,  1,  1,  1,  1,  1,  1,  1, -1,  1,  1,  1,  1,  1,  1, -1,  1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1,  1,  1,
     1,  1, -1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1,  1,  1,  1, -1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1, -1,
     1,  1,  1, -1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1,  1,  1,  1, -1,  1, -1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1, -1,
     1,  1, -1, -1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1, -1,  1, -1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1,  1,
     1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1,  1, -1,  1,  1,  1,  1, -1,  1,  1, -1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1, -1,
     1,  1, -1,  1, -1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1, -1,  1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1,  1,
     1,  1,  1, -1, -1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1,  1,
     1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1,  1,  1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1, -1,
     1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1,  1, -1,  1,  1,  1, -1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1,  1, -1,  1, -1,
     1,  1, -1,  1,  1, -1,  1,  1, -1,  1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1,  1,
     1,  1,  1, -1,  1, -1,  1,  1, -1,  1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1,  1,
     1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1,  1,  1, -1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1, -1,
     1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1,  1, -1, -1,  1, -1,  1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1,  1,
     1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1,  1,  1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1, -1,
     1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1,  1,  1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1, -1,
     1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1, -1,  1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1,  1,
     1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1,  1, -1,  1,  1, -1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1,  1, -1, -1,
     1,  1, -1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1,  1, -1, -1,  1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1,  1,
     1,  1,  1, -1,  1,  1, -1,  1, -1,  1,  1, -1,  1,  1, -1, -1,  1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1,  1,
     1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1,  1,  1, -1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1, -1,
     1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1,  1, -1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1,  1,
     1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1,  1,  1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1, -1,
     1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1, -1,
     1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1, -1,  1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1,  1,
     1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1,  1, -1, -1, -1,  1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1, -1,  1,
     1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1, -1,  1,  1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1, -1,
     1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1, -1,
     1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1,  1,
     1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1,  1,  1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1, -1,
     1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1, -1,  1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1,  1,
     1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1, -1,  1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1,  1,
     1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1,  1,  1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1, -1,
};

static void ggml_vec_dot_iq2_xxs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;


    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;

    uint32_t aux32[4];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            memcpy(aux32, q2, 4*sizeof(uint32_t)); q2 += 8;
            const __m256i q2_1 = _mm256_set_epi64x(iq2xxs_grid[aux8[ 3]], iq2xxs_grid[aux8[ 2]], iq2xxs_grid[aux8[1]], iq2xxs_grid[aux8[0]]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2xxs_grid[aux8[11]], iq2xxs_grid[aux8[10]], iq2xxs_grid[aux8[9]], iq2xxs_grid[aux8[8]]);
            const __m256i s2_1 = _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                                   signs64[(aux32[1] >>  7) & 127], signs64[(aux32[1] >>  0) & 127]);
            const __m256i s2_2 = _mm256_set_epi64x(signs64[(aux32[3] >> 21) & 127], signs64[(aux32[3] >> 14) & 127],
                                                   signs64[(aux32[3] >>  7) & 127], signs64[(aux32[3] >>  0) & 127]);
            const __m256i q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            const __m256i q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2);
            const uint16_t ls1 = aux32[1] >> 28;
            const uint16_t ls2 = aux32[3] >> 28;
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2*ls1+1));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2*ls2+1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);

    }

    *s = 0.125f * hsum_float_8(accumf);

}

static void ggml_vec_dot_iq2_xs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;


    const __m256i mone = _mm256_set1_epi8(1);
    static const char block_sign_shuffle_mask_1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06,
    };
    static const char block_sign_shuffle_mask_2[32] = {
        0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
        0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e,
    };
    static const uint8_t bit_selector_mask_bytes[32] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };

    const __m256i bit_selector_mask = _mm256_loadu_si256((const __m256i*)bit_selector_mask_bytes);
    const __m256i block_sign_shuffle_1 = _mm256_loadu_si256((const __m256i*)block_sign_shuffle_mask_1);
    const __m256i block_sign_shuffle_2 = _mm256_loadu_si256((const __m256i*)block_sign_shuffle_mask_2);

    static const uint8_t k_bit_helper[32] = {
        0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
        0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
    };
    const __m256i bit_helper = _mm256_loadu_si256((const __m256i*)k_bit_helper);
    const __m256i m511 = _mm256_set1_epi16(511);
    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m128i m1 = _mm_set1_epi8(1);

    uint64_t aux64;

    // somewhat hacky, but gives a significant boost in performance
    __m256i aux_gindex;
    const uint16_t * gindex = (const uint16_t *)&aux_gindex;

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;

        memcpy(&aux64, x[i].scales, 8);
        __m128i stmp = _mm_set1_epi64x(aux64);
        stmp = _mm_unpacklo_epi8(_mm_and_si128(stmp, m4), _mm_and_si128(_mm_srli_epi16(stmp, 4), m4));
        const __m128i scales = _mm_add_epi8(_mm_slli_epi16(stmp, 1), m1);

        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 4) {

            const __m256i q2_data = _mm256_loadu_si256((const __m256i*)q2);  q2 += 16;
            aux_gindex = _mm256_and_si256(q2_data, m511);

            const __m256i partial_sign_bits = _mm256_srli_epi16(q2_data, 9);
            const __m256i partial_sign_bits_upper = _mm256_srli_epi16(q2_data, 13);
            const __m256i partial_sign_bits_for_counting = _mm256_xor_si256(partial_sign_bits, partial_sign_bits_upper);

            const __m256i odd_bits = _mm256_shuffle_epi8(bit_helper, partial_sign_bits_for_counting);
            const __m256i full_sign_bits = _mm256_or_si256(partial_sign_bits, odd_bits);

            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_4 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;

            const __m256i q2_1 = _mm256_set_epi64x(iq2xs_grid[gindex[ 3]], iq2xs_grid[gindex[ 2]],
                                                   iq2xs_grid[gindex[ 1]], iq2xs_grid[gindex[ 0]]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2xs_grid[gindex[ 7]], iq2xs_grid[gindex[ 6]],
                                                   iq2xs_grid[gindex[ 5]], iq2xs_grid[gindex[ 4]]);
            const __m256i q2_3 = _mm256_set_epi64x(iq2xs_grid[gindex[11]], iq2xs_grid[gindex[10]],
                                                   iq2xs_grid[gindex[ 9]], iq2xs_grid[gindex[ 8]]);
            const __m256i q2_4 = _mm256_set_epi64x(iq2xs_grid[gindex[15]], iq2xs_grid[gindex[14]],
                                                   iq2xs_grid[gindex[13]], iq2xs_grid[gindex[12]]);

            const __m128i full_signs_l = _mm256_castsi256_si128(full_sign_bits);
            const __m128i full_signs_h = _mm256_extractf128_si256(full_sign_bits, 1);
            const __m256i full_signs_1 = MM256_SET_M128I(full_signs_l, full_signs_l);
            const __m256i full_signs_2 = MM256_SET_M128I(full_signs_h, full_signs_h);

            __m256i signs;
            signs = _mm256_shuffle_epi8(full_signs_1, block_sign_shuffle_1);
            signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_1 = _mm256_sign_epi8(q8_1, _mm256_or_si256(signs, mone));

            signs = _mm256_shuffle_epi8(full_signs_1, block_sign_shuffle_2);
            signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_2 = _mm256_sign_epi8(q8_2, _mm256_or_si256(signs, mone));

            signs = _mm256_shuffle_epi8(full_signs_2, block_sign_shuffle_1);
            signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_3 = _mm256_sign_epi8(q8_3, _mm256_or_si256(signs, mone));

            signs = _mm256_shuffle_epi8(full_signs_2, block_sign_shuffle_2);
            signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_4 = _mm256_sign_epi8(q8_4, _mm256_or_si256(signs, mone));

            const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2);
            const __m256i dot3  = _mm256_maddubs_epi16(q2_3, q8s_3);
            const __m256i dot4  = _mm256_maddubs_epi16(q2_4, q8s_4);

            const __m256i sc1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(ib32+0)));
            const __m256i sc2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(ib32+1)));
            const __m256i sc3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(ib32+2)));
            const __m256i sc4 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(ib32+3)));

            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, sc1));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, sc2));
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot3, sc3));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot4, sc4));
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);

    }

    *s = 0.125f * hsum_float_8(accumf);

}

static void ggml_vec_dot_iq2_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;


   static const uint8_t k_mask1[32] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
                                       0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03
   };

    static const uint8_t k_mask2[32] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
                                        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };

    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m128i m1 = _mm_set1_epi8(1);

    const __m256i mask1 = _mm256_loadu_si256((const __m256i*)k_mask1);
    const __m256i mask2 = _mm256_loadu_si256((const __m256i*)k_mask2);

    uint64_t aux64;

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const uint16_t * GGML_RESTRICT signs = (const uint16_t *)(x[i].qs + QK_K/8);
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        memcpy(&aux64, x[i].scales, 8);
        const __m128i scales8 = _mm_add_epi8(_mm_slli_epi16(_mm_and_si128(_mm_set_epi64x(aux64 >> 4, aux64), m4), 1), m1);
        const __m256i scales16 = _mm256_cvtepi8_epi16(scales8); // 0 2 4 6 8 10 12 14 1 3 5 7 9 11 13 15

        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q2_1 = _mm256_set_epi64x(iq2s_grid[qs[3] | ((qh[ib32+0] << 2) & 0x300)],
                                                   iq2s_grid[qs[2] | ((qh[ib32+0] << 4) & 0x300)],
                                                   iq2s_grid[qs[1] | ((qh[ib32+0] << 6) & 0x300)],
                                                   iq2s_grid[qs[0] | ((qh[ib32+0] << 8) & 0x300)]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2s_grid[qs[7] | ((qh[ib32+1] << 2) & 0x300)],
                                                   iq2s_grid[qs[6] | ((qh[ib32+1] << 4) & 0x300)],
                                                   iq2s_grid[qs[5] | ((qh[ib32+1] << 6) & 0x300)],
                                                   iq2s_grid[qs[4] | ((qh[ib32+1] << 8) & 0x300)]);
            qs += 8;

            __m256i aux256 = _mm256_set1_epi32(signs[0] | ((uint32_t) signs[1] << 16));
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256,mask1), mask2);
            const __m256i s2_1 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);

            aux256 = _mm256_set1_epi32(signs[2] | ((uint32_t) signs[3] << 16));
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256,mask1), mask2);
            const __m256i s2_2 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);

            signs += 4;

            const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1); // blocks 2*ib32+0, 2*ib32+1
            const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2); // blocks 2*ib32+2, 2*ib32+3

            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_shuffle_epi8(scales16, get_scale_shuffle_k4(ib32+0)));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_shuffle_epi8(scales16, get_scale_shuffle_k4(ib32+1)));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);

    }

    *s = 0.125f * hsum_float_8(accumf);

}

static void ggml_vec_dot_iq3_xxs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;


    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;

    uint32_t aux32[2];

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT gas = x[i].qs + QK_K/4;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q2_1 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                                  iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
            q3 += 8;
            const __m256i q2_2 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                                  iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
            q3 += 8;
            memcpy(aux32, gas, 8); gas += 8;
            const __m256i s2_1 = _mm256_set_epi64x(signs64[(aux32[0] >> 21) & 127], signs64[(aux32[0] >> 14) & 127],
                                                   signs64[(aux32[0] >>  7) & 127], signs64[(aux32[0] >>  0) & 127]);
            const __m256i s2_2 = _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                                   signs64[(aux32[1] >>  7) & 127], signs64[(aux32[1] >>  0) & 127]);
            const __m256i q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            const __m256i q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2);
            const uint16_t ls1 = aux32[0] >> 28;
            const uint16_t ls2 = aux32[1] >> 28;
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2*ls1+1));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2*ls2+1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);

    }

    *s = 0.25f * hsum_float_8(accumf);

}

static void ggml_vec_dot_iq3_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;


   static const uint8_t k_mask1[32] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
                                       0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03
   };

    static const uint8_t k_mask2[32] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
                                        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };

    const __m256i mask1 = _mm256_loadu_si256((const __m256i*)k_mask1);
    const __m256i mask2 = _mm256_loadu_si256((const __m256i*)k_mask2);

    const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
    const __m256i idx_mask  = _mm256_set1_epi32(256);

    typedef union {
        __m256i  vec[2];
        uint32_t index[16];
    } index_t;

    index_t idx;

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const uint16_t * GGML_RESTRICT signs = (const uint16_t *)x[i].signs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i idx_l = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)qs)); qs += 16;
            idx.vec[0] = _mm256_set1_epi32(qh[ib32+0]);
            idx.vec[1] = _mm256_set1_epi32(qh[ib32+1]);
            idx.vec[0] = _mm256_and_si256(_mm256_sllv_epi32(idx.vec[0], idx_shift), idx_mask);
            idx.vec[1] = _mm256_and_si256(_mm256_sllv_epi32(idx.vec[1], idx_shift), idx_mask);
            idx.vec[0] = _mm256_or_si256(idx.vec[0], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(idx_l)));
            idx.vec[1] = _mm256_or_si256(idx.vec[1], _mm256_cvtepi16_epi32(_mm256_extractf128_si256(idx_l, 1)));

            // At leat on my CPU (Ryzen 7950X), using _mm256_i32gather_epi32 is slower than _mm256_set_epi32. Strange.
            //const __m256i q2_1 = _mm256_i32gather_epi32((const int *)iq3s_grid, idx.vec[0], 4);
            //const __m256i q2_2 = _mm256_i32gather_epi32((const int *)iq3s_grid, idx.vec[1], 4);
            const __m256i q2_1 = _mm256_set_epi32(
                    iq3s_grid[idx.index[7]], iq3s_grid[idx.index[6]], iq3s_grid[idx.index[5]], iq3s_grid[idx.index[4]],
                    iq3s_grid[idx.index[3]], iq3s_grid[idx.index[2]], iq3s_grid[idx.index[1]], iq3s_grid[idx.index[0]]
            );
            const __m256i q2_2 = _mm256_set_epi32(
                    iq3s_grid[idx.index[15]], iq3s_grid[idx.index[14]], iq3s_grid[idx.index[13]], iq3s_grid[idx.index[12]],
                    iq3s_grid[idx.index[11]], iq3s_grid[idx.index[10]], iq3s_grid[idx.index[ 9]], iq3s_grid[idx.index[ 8]]
            );

            __m256i aux256 = _mm256_set1_epi32(signs[0] | (signs[1] << 16));
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256,mask1), mask2);
            const __m256i s2_1 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);

            aux256 = _mm256_set1_epi32(signs[2] | (signs[3] << 16));
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256,mask1), mask2);
            const __m256i s2_2 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);

            signs += 4;

            const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2);
            const uint16_t ls1 = x[i].scales[ib32/2] & 0xf;
            const uint16_t ls2 = x[i].scales[ib32/2] >>  4;
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2*ls1+1));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2*ls2+1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);

    }

    *s = hsum_float_8(accumf);

}

static void ggml_vec_dot_iq1_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    __m256 accum = _mm256_setzero_ps();
    float accum1 = 0;
    for (int i = 0; i < nb; ++i) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;

        __m256i sumi = _mm256_setzero_si256();
        int sumi1 = 0;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
#ifdef __BMI2__
            const uint64_t packed_idx1 = _pdep_u64(*(const uint32_t *)qs, 0x00ff00ff00ff00ffULL) | _pdep_u64(qh[ib], 0x700070007000700ULL);
            const uint64_t packed_idx2 = _pdep_u64(*(const uint32_t *)(qs + 4), 0x00ff00ff00ff00ffULL) | _pdep_u64(qh[ib + 1], 0x700070007000700ULL);
            const uint16_t *idx1 = (const uint16_t *)(&packed_idx1);
            const uint16_t *idx2 = (const uint16_t *)(&packed_idx2);
            const __m256i q1b_1 = _mm256_set_epi64x(iq1s_grid[idx1[3]], iq1s_grid[idx1[2]], iq1s_grid[idx1[1]], iq1s_grid[idx1[0]]);
            const __m256i q1b_2 = _mm256_set_epi64x(iq1s_grid[idx2[3]], iq1s_grid[idx2[2]], iq1s_grid[idx2[1]], iq1s_grid[idx2[0]]);
#else
            const __m256i q1b_1 = _mm256_set_epi64x(iq1s_grid[qs[3] | ((qh[ib+0] >> 1) & 0x700)], iq1s_grid[qs[2] | ((qh[ib+0] << 2) & 0x700)],
                                                    iq1s_grid[qs[1] | ((qh[ib+0] << 5) & 0x700)], iq1s_grid[qs[0] | ((qh[ib+0] << 8) & 0x700)]);
            const __m256i q1b_2 = _mm256_set_epi64x(iq1s_grid[qs[7] | ((qh[ib+1] >> 1) & 0x700)], iq1s_grid[qs[6] | ((qh[ib+1] << 2) & 0x700)],
                                                    iq1s_grid[qs[5] | ((qh[ib+1] << 5) & 0x700)], iq1s_grid[qs[4] | ((qh[ib+1] << 8) & 0x700)]);
#endif
            qs += 8;
            const __m256i q8b_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8b_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            const __m256i dot1 = mul_add_epi8(q1b_1, q8b_1);
            const __m256i dot2 = mul_add_epi8(q1b_2, q8b_2);
            const int16_t ls1 = 2*((qh[ib+0] >> 12) & 7) + 1;
            const int16_t ls2 = 2*((qh[ib+1] >> 12) & 7) + 1;
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(ls1));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(ls2));

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p1, p2));
            sumi1 += (y[i].bsums[2*ib+0] + y[i].bsums[2*ib+1]) * (qh[ib+0] & 0x8000 ? -1 : 1) * ls1
                   + (y[i].bsums[2*ib+2] + y[i].bsums[2*ib+3]) * (qh[ib+1] & 0x8000 ? -1 : 1) * ls2;
        }

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        accum = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accum);
        accum1 += d * sumi1;

    }

    *s = hsum_float_8(accum) + IQ1S_DELTA * accum1;
}

static void ggml_vec_dot_iq1_m_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_m * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    iq1m_scale_t scale;


    const __m256i mask = _mm256_set1_epi16(0x7);
    const __m256i mone = _mm256_set1_epi16(1);
    const __m256i mone8 = _mm256_set1_epi8(1);
    const __m256i mtwo8 = _mm256_set1_epi8(2);
    // VPSHUFB cannot cross 128-bit lanes so odd shifts go to upper half.
    const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);

    __m256 accum1 = _mm256_setzero_ps();
    __m256 accum2 = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint8_t  * qh = x[i].qh;
        const uint16_t * sc = (const uint16_t *)x[i].scales;

        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        // Extract 3-bit scales (16 values)
        __m256i scales = _mm256_set1_epi64x(*(const uint64_t*)sc);
        scales = _mm256_srlv_epi64(scales, scales_shift);
        scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);

        // Indices to repeat each scale 8 times.
        __m256i scales_idx1 = _mm256_set1_epi16(0x0100);
        __m256i scales_idx2 = _mm256_add_epi8(scales_idx1, _mm256_set1_epi8(8));

        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib = 0; ib < QK_K/32; ib += 2) {
#ifdef __BMI2__
            const uint64_t packed_idx1 = _pdep_u64(*(const uint32_t *)qs, 0x00ff00ff00ff00ffULL)
                                       | _pdep_u64(*(const uint16_t*)(qh) & 0x7777, 0xf000f000f000f00ULL);
            const uint64_t packed_idx2 = _pdep_u64(*(const uint32_t *)(qs + 4), 0x00ff00ff00ff00ffULL)
                                       | _pdep_u64(*(const uint16_t*)(qh + 2) & 0x7777, 0xf000f000f000f00ULL);
            const uint16_t *idx1 = (const uint16_t *)(&packed_idx1);
            const uint16_t *idx2 = (const uint16_t *)(&packed_idx2);
            const __m256i q1b_1 = _mm256_set_epi64x(iq1s_grid[idx1[3]], iq1s_grid[idx1[2]], iq1s_grid[idx1[1]], iq1s_grid[idx1[0]]);
            const __m256i q1b_2 = _mm256_set_epi64x(iq1s_grid[idx2[3]], iq1s_grid[idx2[2]], iq1s_grid[idx2[1]], iq1s_grid[idx2[0]]);

            // Convert signs to bytes 0x81 (negative) or 0x01 (positive)
            const uint64_t delta_sign = _pdep_u64(*(const uint32_t*)(qh) & 0x88888888, 0xf0f0f0f0f0f0f0f0ULL);
            const __m256i delta1 = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_set1_epi32(delta_sign)));
            const __m256i delta2 = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_set1_epi32(delta_sign >> 32)));
#else
            const __m256i q1b_1 = _mm256_set_epi64x(
                    iq1s_grid[qs[3] | (((uint16_t)qh[1] << 4) & 0x700)], iq1s_grid[qs[2] | (((uint16_t)qh[1] << 8) & 0x700)],
                    iq1s_grid[qs[1] | (((uint16_t)qh[0] << 4) & 0x700)], iq1s_grid[qs[0] | (((uint16_t)qh[0] << 8) & 0x700)]
            );
            const __m256i q1b_2 = _mm256_set_epi64x(
                    iq1s_grid[qs[7] | (((uint16_t)qh[3] << 4) & 0x700)], iq1s_grid[qs[6] | (((uint16_t)qh[3] << 8) & 0x700)],
                    iq1s_grid[qs[5] | (((uint16_t)qh[2] << 4) & 0x700)], iq1s_grid[qs[4] | (((uint16_t)qh[2] << 8) & 0x700)]
            );

            const __m256i delta1 = _mm256_set_epi64x(qh[1] & 0x80 ? 0xffffffffffffffff : 0x0101010101010101,
                                                     qh[1] & 0x08 ? 0xffffffffffffffff : 0x0101010101010101,
                                                     qh[0] & 0x80 ? 0xffffffffffffffff : 0x0101010101010101,
                                                     qh[0] & 0x08 ? 0xffffffffffffffff : 0x0101010101010101);
            const __m256i delta2 = _mm256_set_epi64x(qh[3] & 0x80 ? 0xffffffffffffffff : 0x0101010101010101,
                                                     qh[3] & 0x08 ? 0xffffffffffffffff : 0x0101010101010101,
                                                     qh[2] & 0x80 ? 0xffffffffffffffff : 0x0101010101010101,
                                                     qh[2] & 0x08 ? 0xffffffffffffffff : 0x0101010101010101);
#endif
            const __m256i q8b_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8b_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            const __m256i dot1 = mul_add_epi8(q1b_1, q8b_1);
            const __m256i dot2 = mul_add_epi8(q1b_2, q8b_2);
            const __m256i dot3 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_1, delta1));
            const __m256i dot4 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_2, delta2));

            __m256i scale1 = _mm256_shuffle_epi8(scales, scales_idx1);
            __m256i scale2 = _mm256_shuffle_epi8(scales, scales_idx2);

            scales_idx1 = _mm256_add_epi8(scales_idx1, mtwo8);
            scales_idx2 = _mm256_add_epi8(scales_idx2, mtwo8);

            const __m256i p1 = _mm256_madd_epi16(dot1, scale1);
            const __m256i p2 = _mm256_madd_epi16(dot2, scale2);
            const __m256i p3 = _mm256_madd_epi16(dot3, scale1);
            const __m256i p4 = _mm256_madd_epi16(dot4, scale2);

            sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p1, p2));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_add_epi32(p3, p4));

            qs += 8; qh += 4;
        }

        const __m256 d = _mm256_set1_ps(y[i].d * GGML_CPU_FP16_TO_FP32(scale.f16));

        accum1 = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sumi1), accum1);
        accum2 = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sumi2), accum2);
    }

    *s = hsum_float_8(accum1) + IQ1M_DELTA * hsum_float_8(accum2);

}

static void ggml_vec_dot_iq4_nl_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK4_NL == 0);
    static_assert(QK4_NL == QK8_0, "QK4_NL and QK8_0 must be the same");

    const block_iq4_nl * GGML_RESTRICT x = vx;
    const block_q8_0   * GGML_RESTRICT y = vy;

    const int nb = n / QK4_NL;

    int ib = 0;
    float sumf = 0;


    const __m128i values128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
    const __m128i m4b  = _mm_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi16(1);

    __m256 accum1 = _mm256_setzero_ps();
    __m256 accum2 = _mm256_setzero_ps();
    for (; ib + 1 < nb; ib += 2) {
        const __m128i q4bits_1 = _mm_loadu_si128((const __m128i*)x[ib + 0].qs);
        const __m128i q4bits_2 = _mm_loadu_si128((const __m128i*)x[ib + 1].qs);
        const __m256i q8b_1 = _mm256_loadu_si256((const __m256i *)y[ib + 0].qs);
        const __m256i q8b_2 = _mm256_loadu_si256((const __m256i *)y[ib + 1].qs);
        const __m256i q4b_1 = MM256_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                                              _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)));
        const __m256i q4b_2 = MM256_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                                              _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)));
        const __m256i p16_1 = mul_add_epi8(q4b_1, q8b_1);
        const __m256i p16_2 = mul_add_epi8(q4b_2, q8b_2);
        const __m256i p_1 = _mm256_madd_epi16(p16_1, mone);
        const __m256i p_2 = _mm256_madd_epi16(p16_2, mone);
        accum1 = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[ib + 0].d)*GGML_CPU_FP16_TO_FP32(x[ib + 0].d)),
                _mm256_cvtepi32_ps(p_1), accum1);
        accum2 = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[ib + 1].d)*GGML_CPU_FP16_TO_FP32(x[ib + 1].d)),
                _mm256_cvtepi32_ps(p_2), accum2);
    }

    sumf = hsum_float_8(_mm256_add_ps(accum1, accum2));

    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_CPU_FP16_TO_FP32(x[ib].d);
        int sumi1 = 0, sumi2 = 0;
        for (int j = 0; j < QK4_NL/2; ++j) {
            sumi1 += y[ib].qs[j+       0] * kvalues_iq4nl[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j+QK4_NL/2] * kvalues_iq4nl[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

// ggml uses a precomputed table for the E8M0 half scale on x86 (ggml-cpu/simd-mappings.h); the table holds exactly
// the values of ggml_e8m0_to_fp32_half (ggml-impl.h), so the function is what the table would return, bit for bit.
#define GGML_CPU_E8M0_TO_FP32_HALF(x) GGML_E8M0_TO_FP32_HALF(x)

// MXFP4 x Q8_0: a 32-value block with one E8M0 scale meets one Q8_0 block (QK_MXFP4 == QK8_0).  Ported from
// ggml_vec_dot_mxfp4_q8_0 of ggml/src/ggml-cpu/arch/x86/quants.c (the AVX-512 build runs the same AVX2 code there)
// with the scalar tail of the last block; ggml's scalar fallback (ggml_vec_dot_mxfp4_q8_0_generic, ggml-cpu/
// quants.c) is extracted as ggml_vec_dot_mxfp4_q8_0_ref in ggml_quants.c.
static void ggml_vec_dot_mxfp4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_MXFP4 == 0);
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 and QK8_0 must be the same");

    const block_mxfp4 * GGML_RESTRICT x = vx;
    const block_q8_0  * GGML_RESTRICT y = vy;

    const int nb = n / QK_MXFP4;

    int ib = 0;
    float sumf = 0;

    const __m128i values128 = _mm_loadu_si128((const __m128i*)kvalues_mxfp4);
    const __m128i m4b  = _mm_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi16(1);

    __m256 accum1 = _mm256_setzero_ps();
    __m256 accum2 = _mm256_setzero_ps();

    for (; ib + 1 < nb; ib += 2) {
        const __m128i q4bits_1 = _mm_loadu_si128((const __m128i*)x[ib + 0].qs);
        const __m128i q4bits_2 = _mm_loadu_si128((const __m128i*)x[ib + 1].qs);
        const __m256i q8b_1 = _mm256_loadu_si256((const __m256i *)y[ib + 0].qs);
        const __m256i q8b_2 = _mm256_loadu_si256((const __m256i *)y[ib + 1].qs);
        const __m256i q4b_1 = MM256_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                                              _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)));
        const __m256i q4b_2 = MM256_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                                              _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)));
        const __m256i p16_1 = mul_add_epi8(q4b_1, q8b_1);
        const __m256i p16_2 = mul_add_epi8(q4b_2, q8b_2);
        const __m256i p_1 = _mm256_madd_epi16(p16_1, mone);
        const __m256i p_2 = _mm256_madd_epi16(p16_2, mone);
        const __m256 scale0 = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[ib + 0].d)*GGML_CPU_E8M0_TO_FP32_HALF(x[ib + 0].e));
        const __m256 scale1 = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[ib + 1].d)*GGML_CPU_E8M0_TO_FP32_HALF(x[ib + 1].e));
        accum1 = _mm256_fmadd_ps(scale0, _mm256_cvtepi32_ps(p_1), accum1);
        accum2 = _mm256_fmadd_ps(scale1, _mm256_cvtepi32_ps(p_2), accum2);
    }

    sumf = hsum_float_8(_mm256_add_ps(accum1, accum2));

    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_CPU_E8M0_TO_FP32_HALF(x[ib].e);
        int sumi1 = 0;
        int sumi2 = 0;
        for (int j = 0; j < QK_MXFP4/2; ++j) {
            sumi1 += y[ib].qs[j +          0] * kvalues_mxfp4[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j + QK_MXFP4/2] * kvalues_mxfp4[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

// UE4M3 scale as ggml decodes it (half the value, kvalues_fp4 being doubled; 0x7F as 0; bit 7 ignored), built from
// its bits: exact, and the same as dequantize_row_nvfp4.
static inline float nvfp4_scale(uint8_t x) {
    const uint32_t v = x & 0x7F;
    if (v == 0 || v == 0x7F) return 0.0f;
    const uint32_t e = v >> 3, m = v & 7;
    if (e == 0) return (float) m * (1.0f / 1024.0f);
    const uint32_t bits = ((e + 119) << 23) | (m << 20);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// NVFP4 x Q8_0: a 64-value block meets two Q8_0 blocks; sub-block s (16 values) has scale d[s] and Q8_0 block s/2.
// The codes of sub-block s are qs[8s..8s+7], low nibbles first.  Integer sums per sub-block, scaled in float.
static void ggml_vec_dot_nvfp4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_NVFP4 == 0);
    static_assert(QK_NVFP4 == 2 * QK8_0, "an NVFP4 block spans two Q8_0 blocks");

    const block_nvfp4 * GGML_RESTRICT x = vx;
    const block_q8_0  * GGML_RESTRICT y = vy;
    const int nb = n / QK_NVFP4;
#if defined(__AVX512BW__) && defined(__AVX512F__)
    // one block per step: lanes are the four sub-blocks in order
    const __m512i values = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) kvalues_fp4));
    const __m512i m4b = _mm512_set1_epi8(0x0f);
    const __m512i ones = _mm512_set1_epi16(1);
    const __m512i lane = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    __m512 acc = _mm512_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const __m256i q = _mm256_loadu_si256((const __m256i *) x[ib].qs);
        const __m256i lo = _mm256_and_si256(q, _mm512_castsi512_si256(m4b));
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), _mm512_castsi512_si256(m4b));
        // per 128-bit lane: [lo 8 | hi 8] of one sub-block; unpack gives sub-blocks (0, 2) and (1, 3)
        const __m512i c02_13 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_unpacklo_epi64(lo, hi)),
                                                  _mm256_unpackhi_epi64(lo, hi), 1);
        const __m512i codes = _mm512_shuffle_i64x2(c02_13, c02_13, _MM_SHUFFLE(3, 1, 2, 0));
        const __m512i w = _mm512_shuffle_epi8(values, codes);
        const __m512i a = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) y[2*ib].qs)),
                                             _mm256_loadu_si256((const __m256i *) y[2*ib + 1].qs), 1);
        const __m512i aw = _mm512_abs_epi8(w);
        const __m512i sa = _mm512_mask_sub_epi8(a, _mm512_movepi8_mask(w), _mm512_setzero_si512(), a);
        const __m512i p = _mm512_madd_epi16(_mm512_maddubs_epi16(aw, sa), ones);
        const float d0 = GGML_CPU_FP16_TO_FP32(y[2*ib].d), d1 = GGML_CPU_FP16_TO_FP32(y[2*ib + 1].d);
        const __m128 sc = _mm_setr_ps(d0 * nvfp4_scale(x[ib].d[0]), d0 * nvfp4_scale(x[ib].d[1]),
                                      d1 * nvfp4_scale(x[ib].d[2]), d1 * nvfp4_scale(x[ib].d[3]));
        acc = _mm512_fmadd_ps(_mm512_permutexvar_ps(lane, _mm512_castps128_ps512(sc)), _mm512_cvtepi32_ps(p), acc);
    }
    *s = _mm512_reduce_add_ps(acc);
#else
    // one block per step: ymm a = sub-blocks (0, 2), ymm b = (1, 3), one per 128-bit lane
    const __m256i values = MM256_SET_M128I(_mm_loadu_si128((const __m128i *) kvalues_fp4),
                                           _mm_loadu_si128((const __m128i *) kvalues_fp4));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const __m256i q = _mm256_loadu_si256((const __m256i *) x[ib].qs);
        const __m256i lo = _mm256_and_si256(q, m4b);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
        const __m256i wa = _mm256_shuffle_epi8(values, _mm256_unpacklo_epi64(lo, hi));
        const __m256i wb = _mm256_shuffle_epi8(values, _mm256_unpackhi_epi64(lo, hi));
        const __m256i y0 = _mm256_loadu_si256((const __m256i *) y[2*ib].qs);
        const __m256i y1 = _mm256_loadu_si256((const __m256i *) y[2*ib + 1].qs);
        const __m256i ya = _mm256_permute2x128_si256(y0, y1, 0x20);
        const __m256i yb = _mm256_permute2x128_si256(y0, y1, 0x31);
        const __m256i pa = _mm256_madd_epi16(mul_add_epi8(wa, ya), ones);
        const __m256i pb = _mm256_madd_epi16(mul_add_epi8(wb, yb), ones);
        const float d0 = GGML_CPU_FP16_TO_FP32(y[2*ib].d), d1 = GGML_CPU_FP16_TO_FP32(y[2*ib + 1].d);
        const __m256 sa = _mm256_setr_m128(_mm_set1_ps(d0 * nvfp4_scale(x[ib].d[0])), _mm_set1_ps(d1 * nvfp4_scale(x[ib].d[2])));
        const __m256 sb = _mm256_setr_m128(_mm_set1_ps(d0 * nvfp4_scale(x[ib].d[1])), _mm_set1_ps(d1 * nvfp4_scale(x[ib].d[3])));
        acc1 = _mm256_fmadd_ps(sa, _mm256_cvtepi32_ps(pa), acc1);
        acc2 = _mm256_fmadd_ps(sb, _mm256_cvtepi32_ps(pb), acc2);
    }
    *s = hsum_float_8(_mm256_add_ps(acc1, acc2));
#endif
}

static void ggml_vec_dot_iq4_xs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    const block_iq4_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;


    const __m128i values128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
    const __m128i m4b  = _mm_set1_epi8(0x0f);

    __m256 accum = _mm256_setzero_ps();
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        uint16_t sh = x[ibl].scales_h;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const __m128i q4bits_1 = _mm_loadu_si128((const __m128i*)qs);  qs += 16;
            const __m128i q4bits_2 = _mm_loadu_si128((const __m128i*)qs);  qs += 16;
            const __m256i q8b_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8b_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q4b_1 = MM256_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                                                  _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)));
            const __m256i q4b_2 = MM256_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                                                  _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)));
            const __m256i p16_1 = mul_add_epi8(q4b_1, q8b_1);
            const __m256i p16_2 = mul_add_epi8(q4b_2, q8b_2);
            const int16_t ls1 = ((x[ibl].scales_l[ib/2] & 0xf) | ((sh << 4) & 0x30)) - 32;
            const int16_t ls2 = ((x[ibl].scales_l[ib/2] >>  4) | ((sh << 2) & 0x30)) - 32;
            sh >>= 4;
            const __m256i p_1 = _mm256_madd_epi16(p16_1, _mm256_set1_epi16(ls1));
            const __m256i p_2 = _mm256_madd_epi16(p16_2, _mm256_set1_epi16(ls2));
            sumi1 = _mm256_add_epi32(p_1, sumi1);
            sumi2 = _mm256_add_epi32(p_2, sumi2);
        }
        accum = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ibl].d)*y[ibl].d),
                _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accum);
    }

    *s = hsum_float_8(accum);

}

static void ggml_vec_dot_q2_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK2_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        float sumi = 0.0f;

        // group 64: one Q2_0 block (64 weights) maps to two Q8_0 blocks (2 * 32 = 64)
        for (int k = 0; k < 2; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 2 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;

            const uint8_t * GGML_RESTRICT qs = &x[i].qs[k * 8];
            const int8_t  * GGML_RESTRICT qy = yb->qs;

            for (int b = 0; b < 8; ++b) {
                const uint8_t byte = qs[b];
                // Extract 4 two-bit values, map {0,1,2,3} -> {-1,0,1,2}
                sumi_block += ((int)((byte >> 0) & 3) - 1) * qy[b*4 + 0];
                sumi_block += ((int)((byte >> 2) & 3) - 1) * qy[b*4 + 1];
                sumi_block += ((int)((byte >> 4) & 3) - 1) * qy[b*4 + 2];
                sumi_block += ((int)((byte >> 6) & 3) - 1) * qy[b*4 + 3];
            }

            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}


static void ggml_vec_dot_q6_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy,  size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q6_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i m2 = _mm256_set1_epi8(3);
    const __m256i m32s = _mm256_set1_epi8(32);

    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        const uint8_t * GGML_RESTRICT q4 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const __m128i scales = _mm_loadu_si128((const __m128i*)x[i].scales);

        __m256i sumi = _mm256_setzero_si256();

        int is = 0;

        for (int j = 0; j < QK_K/128; ++j) {
            const __m128i scale_0 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 0));
            const __m128i scale_1 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 1));
            const __m128i scale_2 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 2));
            const __m128i scale_3 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 3));
            is += 4;

            const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*)qh); qh += 32;

            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m2), 4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bitsH, 2), m2), 4);
            const __m256i q4h_2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bitsH, 4), m2), 4);
            const __m256i q4h_3 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bitsH, 6), m2), 4);

            const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m4), q4h_0);
            const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m4), q4h_1);
            const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m4), q4h_2);
            const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m4), q4h_3);

            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            __m256i q8s_0 = _mm256_maddubs_epi16(m32s, q8_0);
            __m256i q8s_1 = _mm256_maddubs_epi16(m32s, q8_1);
            __m256i q8s_2 = _mm256_maddubs_epi16(m32s, q8_2);
            __m256i q8s_3 = _mm256_maddubs_epi16(m32s, q8_3);

            __m256i p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
            __m256i p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
            __m256i p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
            __m256i p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

            p16_0 = _mm256_sub_epi16(p16_0, q8s_0);
            p16_1 = _mm256_sub_epi16(p16_1, q8s_1);
            p16_2 = _mm256_sub_epi16(p16_2, q8s_2);
            p16_3 = _mm256_sub_epi16(p16_3, q8s_3);

            p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_0), p16_0);
            p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_1), p16_1);
            p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_2), p16_2);
            p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_3), p16_3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
        }

        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);
    }

    *s = hsum_float_8(acc);
}

static void quantize_row_q8_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_K_ref(x, (block_q8_K *) y, k);
}

static const float k_mxfp8_e4m3[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, -0.0f
};

static _Alignas(64) const float k_mxfp8_ue8m0[256] = {
    0x1.0p-127f, 0x1.0p-126f, 0x1.0p-125f, 0x1.0p-124f, 0x1.0p-123f, 0x1.0p-122f, 0x1.0p-121f, 0x1.0p-120f,
    0x1.0p-119f, 0x1.0p-118f, 0x1.0p-117f, 0x1.0p-116f, 0x1.0p-115f, 0x1.0p-114f, 0x1.0p-113f, 0x1.0p-112f,
    0x1.0p-111f, 0x1.0p-110f, 0x1.0p-109f, 0x1.0p-108f, 0x1.0p-107f, 0x1.0p-106f, 0x1.0p-105f, 0x1.0p-104f,
    0x1.0p-103f, 0x1.0p-102f, 0x1.0p-101f, 0x1.0p-100f, 0x1.0p-99f,  0x1.0p-98f,  0x1.0p-97f,  0x1.0p-96f,
    0x1.0p-95f,  0x1.0p-94f,  0x1.0p-93f,  0x1.0p-92f,  0x1.0p-91f,  0x1.0p-90f,  0x1.0p-89f,  0x1.0p-88f,
    0x1.0p-87f,  0x1.0p-86f,  0x1.0p-85f,  0x1.0p-84f,  0x1.0p-83f,  0x1.0p-82f,  0x1.0p-81f,  0x1.0p-80f,
    0x1.0p-79f,  0x1.0p-78f,  0x1.0p-77f,  0x1.0p-76f,  0x1.0p-75f,  0x1.0p-74f,  0x1.0p-73f,  0x1.0p-72f,
    0x1.0p-71f,  0x1.0p-70f,  0x1.0p-69f,  0x1.0p-68f,  0x1.0p-67f,  0x1.0p-66f,  0x1.0p-65f,  0x1.0p-64f,
    0x1.0p-63f,  0x1.0p-62f,  0x1.0p-61f,  0x1.0p-60f,  0x1.0p-59f,  0x1.0p-58f,  0x1.0p-57f,  0x1.0p-56f,
    0x1.0p-55f,  0x1.0p-54f,  0x1.0p-53f,  0x1.0p-52f,  0x1.0p-51f,  0x1.0p-50f,  0x1.0p-49f,  0x1.0p-48f,
    0x1.0p-47f,  0x1.0p-46f,  0x1.0p-45f,  0x1.0p-44f,  0x1.0p-43f,  0x1.0p-42f,  0x1.0p-41f,  0x1.0p-40f,
    0x1.0p-39f,  0x1.0p-38f,  0x1.0p-37f,  0x1.0p-36f,  0x1.0p-35f,  0x1.0p-34f,  0x1.0p-33f,  0x1.0p-32f,
    0x1.0p-31f,  0x1.0p-30f,  0x1.0p-29f,  0x1.0p-28f,  0x1.0p-27f,  0x1.0p-26f,  0x1.0p-25f,  0x1.0p-24f,
    0x1.0p-23f,  0x1.0p-22f,  0x1.0p-21f,  0x1.0p-20f,  0x1.0p-19f,  0x1.0p-18f,  0x1.0p-17f,  0x1.0p-16f,
    0x1.0p-15f,  0x1.0p-14f,  0x1.0p-13f,  0x1.0p-12f,  0x1.0p-11f,  0x1.0p-10f,  0x1.0p-9f,   0x1.0p-8f,
    0x1.0p-7f,   0x1.0p-6f,   0x1.0p-5f,   0x1.0p-4f,   0x1.0p-3f,   0x1.0p-2f,   0x1.0p-1f,   0x1.0p+0f,
    0x1.0p+1f,   0x1.0p+2f,   0x1.0p+3f,   0x1.0p+4f,   0x1.0p+5f,   0x1.0p+6f,   0x1.0p+7f,   0x1.0p+8f,
    0x1.0p+9f,   0x1.0p+10f,  0x1.0p+11f,  0x1.0p+12f,  0x1.0p+13f,  0x1.0p+14f,  0x1.0p+15f,  0x1.0p+16f,
    0x1.0p+17f,  0x1.0p+18f,  0x1.0p+19f,  0x1.0p+20f,  0x1.0p+21f,  0x1.0p+22f,  0x1.0p+23f,  0x1.0p+24f,
    0x1.0p+25f,  0x1.0p+26f,  0x1.0p+27f,  0x1.0p+28f,  0x1.0p+29f,  0x1.0p+30f,  0x1.0p+31f,  0x1.0p+32f,
    0x1.0p+33f,  0x1.0p+34f,  0x1.0p+35f,  0x1.0p+36f,  0x1.0p+37f,  0x1.0p+38f,  0x1.0p+39f,  0x1.0p+40f,
    0x1.0p+41f,  0x1.0p+42f,  0x1.0p+43f,  0x1.0p+44f,  0x1.0p+45f,  0x1.0p+46f,  0x1.0p+47f,  0x1.0p+48f,
    0x1.0p+49f,  0x1.0p+50f,  0x1.0p+51f,  0x1.0p+52f,  0x1.0p+53f,  0x1.0p+54f,  0x1.0p+55f,  0x1.0p+56f,
    0x1.0p+57f,  0x1.0p+58f,  0x1.0p+59f,  0x1.0p+60f,  0x1.0p+61f,  0x1.0p+62f,  0x1.0p+63f,  0x1.0p+64f,
    0x1.0p+65f,  0x1.0p+66f,  0x1.0p+67f,  0x1.0p+68f,  0x1.0p+69f,  0x1.0p+70f,  0x1.0p+71f,  0x1.0p+72f,
    0x1.0p+73f,  0x1.0p+74f,  0x1.0p+75f,  0x1.0p+76f,  0x1.0p+77f,  0x1.0p+78f,  0x1.0p+79f,  0x1.0p+80f,
    0x1.0p+81f,  0x1.0p+82f,  0x1.0p+83f,  0x1.0p+84f,  0x1.0p+85f,  0x1.0p+86f,  0x1.0p+87f,  0x1.0p+88f,
    0x1.0p+89f,  0x1.0p+90f,  0x1.0p+91f,  0x1.0p+92f,  0x1.0p+93f,  0x1.0p+94f,  0x1.0p+95f,  0x1.0p+96f,
    0x1.0p+97f,  0x1.0p+98f,  0x1.0p+99f,  0x1.0p+100f, 0x1.0p+101f, 0x1.0p+102f, 0x1.0p+103f, 0x1.0p+104f,
    0x1.0p+105f, 0x1.0p+106f, 0x1.0p+107f, 0x1.0p+108f, 0x1.0p+109f, 0x1.0p+110f, 0x1.0p+111f, 0x1.0p+112f,
    0x1.0p+113f, 0x1.0p+114f, 0x1.0p+115f, 0x1.0p+116f, 0x1.0p+117f, 0x1.0p+118f, 0x1.0p+119f, 0x1.0p+120f,
    0x1.0p+121f, 0x1.0p+122f, 0x1.0p+123f, 0x1.0p+124f, 0x1.0p+125f, 0x1.0p+126f, 0x1.0p+127f, 0.0f
};

static inline float mxfp8_ue8m0_to_fp32(uint8_t u) {
    return k_mxfp8_ue8m0[u];
}

// The scalar row, the table-lookup reference of the vector rows below.  Each sub-block's four lane sums run over
// j = lane, lane + 4, ... in turn (the products are exact in fp32, so a fused and a separate multiply-add agree),
// they combine as (l0 + l1) + (l2 + l3), and (fp16 scale * UE8M0 scale) * sum is added to the row sum, sub-block
// by sub-block.  The build gives it its own name (CMakeLists.txt) so the unit test can call it beside the vector row.
void ggml_vec_dot_mxfp8_q8_0_scalar(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy);
void ggml_vec_dot_mxfp8_q8_0_scalar(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    assert(n % QK_MXFP8 == 0);
    const block_mxfp8 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;
    const int nb = n / QK_MXFP8;
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        for (int sb = 0; sb < QK_MXFP8 / QK_MXFP8_SUB; ++sb) {
            const block_q8_0 * yb = y + 4 * ib + sb;
            const uint8_t * q = x[ib].qs + sb * QK_MXFP8_SUB;
            const int8_t * a = yb->qs;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int j = 0; j < QK_MXFP8_SUB; j += 4) {
                d0 += k_mxfp8_e4m3[q[j + 0]] * (float) a[j + 0];
                d1 += k_mxfp8_e4m3[q[j + 1]] * (float) a[j + 1];
                d2 += k_mxfp8_e4m3[q[j + 2]] * (float) a[j + 2];
                d3 += k_mxfp8_e4m3[q[j + 3]] * (float) a[j + 3];
            }
            const float scale = GGML_CPU_FP16_TO_FP32(yb->d) * mxfp8_ue8m0_to_fp32(x[ib].d[sb]);
            // Prevent FP contraction from fusing scale * sum into sumf, matching the vector rows' separate mul and add.
            volatile float term = scale * ((d0 + d1) + (d2 + d3));
            sumf += term;
        }
    }
    *s = sumf;
}

// The vector rows give the scalar row's bits.  An E4M3 code is its fp16 bit pattern shifted,
// ((c & 0x7F) << 7) | ((c & 0x80) << 8), which is the fp16 of value / 256 (subnormals included), so F16C decodes a
// vector of weights in one instruction; the 2^8 is exact in the lane sums and is multiplied back in before the scales.  The code 0x7F / 0xFF (E4M3's NaN) is 0 in the table, so its seven low bits are cleared first.
//
// The activation of a row set is converted once ("prepped"): per 128 values, 128 floats re-ordered by 32-bit group
// (four values, one step of the lane sums) so that step t of several sub-blocks is one vector and every sub-block's
// lane sums add in the scalar order, then the four fp16 scales as floats, padded to MXFP8_PREP_BLOCK floats.  A
// weight block is decoded once and meets every token's prepped block (up to MXFP8_MAX_TOK): a token's result is
// the single-token dot's bits whatever the number of tokens.
#define MXFP8_PREP_BLOCK 144
#define MXFP8_MAX_TOK 8
#define MXFP8_MAX_ROWS 4

#if defined(__AVX512BW__) && defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512VBMI__)

// words holding a code in the high byte: shifted right by one with the sign repeated, the code's seven low bits land
// in bits 7 to 13 and its sign in bit 15; clearing bit 14 (the sign's copy) leaves the pattern above
static inline __m512i mxfp8_fp16_bits(__m512i w) {
    return _mm512_and_si512(_mm512_srai_epi16(w, 1), _mm512_set1_epi16((short) 0xBFFF));
}

// two steps of 16 weights each (a step is 16 bytes = 4 sub-blocks x 4 elements) from a block's 128 codes: one byte
// permute puts step 2s and 2s + 1 in 32 words (the code in the high byte), the shift makes them fp16 bits
static inline void mxfp8_decode2(__m512i c0, __m512i c1, const uint8_t * idx, __m512 * w) {
    const __m512i k = _mm512_maskz_permutex2var_epi8((__mmask64) 0xAAAAAAAAAAAAAAAAull, c0, _mm512_loadu_si512((const void *) idx), c1);
    const __m512i h = mxfp8_fp16_bits(k);
    w[0] = _mm512_cvtph_ps(_mm512_castsi512_si256(h));
    w[1] = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(h, 1));
}

// byte (sub-block sb, step t, element i) is at sb * 32 + 4 * t + i of a block's codes; the word w of the permute for
// steps 2s and 2s + 1 holds step 2s + w / 16, sub-block (w % 16) / 4, element w % 4 (the even bytes are zeroed)
#define MXFP8_E(s, u, sb, i) 0, (sb) * 32 + 4 * (2 * (s) + (u)) + (i)
#define MXFP8_SB(s, u, sb) MXFP8_E(s, u, sb, 0), MXFP8_E(s, u, sb, 1), MXFP8_E(s, u, sb, 2), MXFP8_E(s, u, sb, 3)
#define MXFP8_HALF(s, u) MXFP8_SB(s, u, 0), MXFP8_SB(s, u, 1), MXFP8_SB(s, u, 2), MXFP8_SB(s, u, 3)
#define MXFP8_ROW(s) { MXFP8_HALF(s, 0), MXFP8_HALF(s, 1) }
static _Alignas(64) const uint8_t k_mxfp8_steps[4][64] = {MXFP8_ROW(0), MXFP8_ROW(1), MXFP8_ROW(2), MXFP8_ROW(3)};

// dword (sub-block sb, step t) is at sb * 8 + t of the 32 dwords of a block's four sub-blocks; a vector takes four steps
static inline __m512i mxfp8_steps_a(void) { return _mm512_setr_epi32(0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27); }
static inline __m512i mxfp8_steps_b(void) { return _mm512_setr_epi32(4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23, 31); }

static inline void mxfp8_prep_block(const block_q8_0 * yb, float * o) {
    const __m512i q0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) yb[0].qs)),
                                          _mm256_loadu_si256((const __m256i *) yb[1].qs), 1);
    const __m512i q1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) yb[2].qs)),
                                          _mm256_loadu_si256((const __m256i *) yb[3].qs), 1);
    const __m512i qa = _mm512_permutex2var_epi32(q0, mxfp8_steps_a(), q1);
    const __m512i qb = _mm512_permutex2var_epi32(q0, mxfp8_steps_b(), q1);
    _mm512_storeu_ps(o + 0,  _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(qa))));
    _mm512_storeu_ps(o + 16, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qa, 1))));
    _mm512_storeu_ps(o + 32, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qa, 2))));
    _mm512_storeu_ps(o + 48, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qa, 3))));
    _mm512_storeu_ps(o + 64, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(qb))));
    _mm512_storeu_ps(o + 80, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qb, 1))));
    _mm512_storeu_ps(o + 96, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qb, 2))));
    _mm512_storeu_ps(o + 112, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qb, 3))));
    const __m128i dh = _mm_setr_epi16((short) yb[0].d, (short) yb[1].d, (short) yb[2].d, (short) yb[3].d, 0, 0, 0, 0);
    _mm_storeu_ps(o + 128, _mm_cvtph_ps(dh));
}

// A block's lane sums `acc` of one row and token, reduced and scaled, added to that row's sum in order.
static inline float mxfp8_block_sum(__m512 acc, const float * q, __m128 ue, float s) {
    // (l0 + l1) + (l2 + l3) in each group of four lanes, then the 2^8
    acc = _mm512_add_ps(acc, _mm512_shuffle_ps(acc, acc, 0xB1));
    acc = _mm512_mul_ps(_mm512_add_ps(acc, _mm512_shuffle_ps(acc, acc, 0x4E)), _mm512_set1_ps(256.0f));
    // (fp16 scale * UE8M0 scale) * sum of the four sub-blocks as one vector product, then added to the row sum in order
    const __m128 dv = _mm512_castps512_ps128(_mm512_permutexvar_ps(_mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), acc));
    float term[4];
    _mm_storeu_ps(term, _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(q + 128), ue), dv));
    for (int sb = 0; sb < 4; ++sb) s += term[sb];
    return s;
}

// `nt` tokens' sums over `nb` blocks of `nr` weight rows (at most MXFP8_MAX_ROWS), added to sumf[r][t].  A token's
// lane sums are one chain of eight dependent multiply-adds per row and block; with a full set of rows the rows'
// chains are interleaved step by step, so they fill each other's latency (each chain's operations and order are
// those of the single row's).
static inline void mxfp8_blocks(const block_mxfp8 * const * xr, int nr, int nb, const float * const * p, int nt, float (*sumf)[MXFP8_MAX_TOK]) {
    const __m512i k80 = _mm512_set1_epi8((char) 0x80);
    for (int ib = 0; ib < nb; ++ib) {
        __m512 w[MXFP8_MAX_ROWS][8];
        __m128 ue[MXFP8_MAX_ROWS];
        for (int r = 0; r < nr; ++r) {
            const block_mxfp8 * x = xr[r] + ib;
            __m512i c0 = _mm512_loadu_si512((const void *) x->qs);
            __m512i c1 = _mm512_loadu_si512((const void *) (x->qs + 64));
            const __mmask64 nan0 = _mm512_cmpeq_epi8_mask(_mm512_or_si512(c0, k80), _mm512_set1_epi8((char) 0xFF));
            const __mmask64 nan1 = _mm512_cmpeq_epi8_mask(_mm512_or_si512(c1, k80), _mm512_set1_epi8((char) 0xFF));
            if ((nan0 | nan1) != 0) {   // E4M3's NaN code: the table's 0, sign kept
                c0 = _mm512_mask_mov_epi8(c0, nan0, _mm512_and_si512(c0, k80));
                c1 = _mm512_mask_mov_epi8(c1, nan1, _mm512_and_si512(c1, k80));
            }
            for (int s = 0; s < 4; ++s) mxfp8_decode2(c0, c1, k_mxfp8_steps[s], w[r] + 2 * s);
            ue[r] = _mm_setr_ps(mxfp8_ue8m0_to_fp32(x->d[0]), mxfp8_ue8m0_to_fp32(x->d[1]),
                                mxfp8_ue8m0_to_fp32(x->d[2]), mxfp8_ue8m0_to_fp32(x->d[3]));
        }
        for (int t = 0; t < nt; ++t) {
            const float * q = p[t] + (size_t) ib * MXFP8_PREP_BLOCK;
            if (nr == MXFP8_MAX_ROWS) {
                __m512 q0 = _mm512_loadu_ps(q);
                __m512 a0 = _mm512_fmadd_ps(w[0][0], q0, _mm512_setzero_ps());
                __m512 a1 = _mm512_fmadd_ps(w[1][0], q0, _mm512_setzero_ps());
                __m512 a2 = _mm512_fmadd_ps(w[2][0], q0, _mm512_setzero_ps());
                __m512 a3 = _mm512_fmadd_ps(w[3][0], q0, _mm512_setzero_ps());
                for (int k = 1; k < 8; ++k) {
                    const __m512 qk = _mm512_loadu_ps(q + 16 * k);
                    a0 = _mm512_fmadd_ps(w[0][k], qk, a0);
                    a1 = _mm512_fmadd_ps(w[1][k], qk, a1);
                    a2 = _mm512_fmadd_ps(w[2][k], qk, a2);
                    a3 = _mm512_fmadd_ps(w[3][k], qk, a3);
                }
                sumf[0][t] = mxfp8_block_sum(a0, q, ue[0], sumf[0][t]);
                sumf[1][t] = mxfp8_block_sum(a1, q, ue[1], sumf[1][t]);
                sumf[2][t] = mxfp8_block_sum(a2, q, ue[2], sumf[2][t]);
                sumf[3][t] = mxfp8_block_sum(a3, q, ue[3], sumf[3][t]);
                continue;
            }
            for (int r = 0; r < nr; ++r) {
                __m512 acc = _mm512_fmadd_ps(w[r][0], _mm512_loadu_ps(q), _mm512_setzero_ps());
                for (int k = 1; k < 8; ++k) acc = _mm512_fmadd_ps(w[r][k], _mm512_loadu_ps(q + 16 * k), acc);
                sumf[r][t] = mxfp8_block_sum(acc, q, ue[r], sumf[r][t]);
            }
        }
    }
}

#else

// 16 codes -> their fp16 bits: the sign-extended code shifted left by 7 has the sign in bit 15, a copy of it in bit 14
// and the seven low bits in bits 7 to 13; clearing bit 14 leaves the pattern above
static inline __m256i mxfp8_fp16_bits(__m128i wc) {
    return _mm256_and_si256(_mm256_slli_epi16(_mm256_cvtepi8_epi16(wc), 7), _mm256_set1_epi16((short) 0xBF80));
}

static inline __m256 mxfp8_act8(__m128i q) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)); }

static inline void mxfp8_prep_block(const block_q8_0 * yb, float * o) {
    for (int p = 0; p < 2; ++p) {      // sub-blocks 2p and 2p + 1 share the vectors
        const __m256i qa = _mm256_loadu_si256((const __m256i *) yb[2 * p].qs);
        const __m256i qb = _mm256_loadu_si256((const __m256i *) yb[2 * p + 1].qs);
        // 32-bit groups interleaved: the low halves of ql / qh are steps 0 to 3, the high halves 4 to 7
        const __m256i ql = _mm256_unpacklo_epi32(qa, qb), qh = _mm256_unpackhi_epi32(qa, qb);
        const __m128i ql0 = _mm256_castsi256_si128(ql), ql1 = _mm256_extracti128_si256(ql, 1);
        const __m128i qh0 = _mm256_castsi256_si128(qh), qh1 = _mm256_extracti128_si256(qh, 1);
        float * f = o + 64 * p;
        _mm256_storeu_ps(f + 0,  mxfp8_act8(ql0));
        _mm256_storeu_ps(f + 8,  mxfp8_act8(_mm_srli_si128(ql0, 8)));
        _mm256_storeu_ps(f + 16, mxfp8_act8(qh0));
        _mm256_storeu_ps(f + 24, mxfp8_act8(_mm_srli_si128(qh0, 8)));
        _mm256_storeu_ps(f + 32, mxfp8_act8(ql1));
        _mm256_storeu_ps(f + 40, mxfp8_act8(_mm_srli_si128(ql1, 8)));
        _mm256_storeu_ps(f + 48, mxfp8_act8(qh1));
        _mm256_storeu_ps(f + 56, mxfp8_act8(_mm_srli_si128(qh1, 8)));
    }
    const __m128i dh = _mm_setr_epi16((short) yb[0].d, (short) yb[1].d, (short) yb[2].d, (short) yb[3].d, 0, 0, 0, 0);
    _mm_storeu_ps(o + 128, _mm_cvtph_ps(dh));
}

// Clear E4M3 NaN codes ({0x7F, 0xFF}) to zero: lane sums start at +0 and sum finite products, so +0 and -0 yield identical bits.
static inline __m256i mxfp8_clear_nan(__m256i c) {
    const __m256i low7 = _mm256_set1_epi8(0x7F);
    return _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(c, low7), low7), c);
}

// Four tokens' lane sums reduced together via hadd:
// (l0 + l1) + (l2 + l3) per sub-block, times 256, then (fp16 scale * UE8M0 scale) * sum, added to sum in sub-block order.
// Both sub-blocks are multiplied in one 256-bit vector before 128-bit adds so FP contraction cannot fuse mul+add into FMA.
static inline __m128 mxfp8_add_terms4(__m128 sum, __m256 a0, __m256 a1, __m256 a2, __m256 a3,
                                      __m128 dy0, __m128 dy1, __m128 ue0, __m128 ue1) {
    const __m256 dv = _mm256_mul_ps(_mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3)), _mm256_set1_ps(256.0f));
    const __m256 dy = _mm256_insertf128_ps(_mm256_castps128_ps256(dy0), dy1, 1);
    const __m256 ue = _mm256_insertf128_ps(_mm256_castps128_ps256(ue0), ue1, 1);
    const __m256 t = _mm256_mul_ps(_mm256_mul_ps(dy, ue), dv);
    return _mm_add_ps(_mm_add_ps(sum, _mm256_castps256_ps128(t)), _mm256_extractf128_ps(t, 1));
}

static inline __m128 mxfp8_load_dy4(const float * const * pt, int base, size_t off) {
    return _mm_setr_ps(pt[base + 0][off], pt[base + 1][off], pt[base + 2][off], pt[base + 3][off]);
}

// 2-3 tokens: interleave both half-blocks (pr = 0, 1) across tokens so 4 or 6 independent FMA chains hide FMA latency.
#define DEFINE_MXFP8_ROW_DUAL(NT) \
static void mxfp8_row_mt_##NT(const block_mxfp8 * xr, int nb, const float * const * p, float * out_sum) { \
    const float * pt[4]; \
    for (int t = 0; t < 4; ++t) pt[t] = p[t < NT ? t : 0]; \
    __m128 sum = _mm_setzero_ps(); \
    for (int ib = 0; ib < nb; ++ib) { \
        const block_mxfp8 * x = xr + ib; \
        _mm_prefetch((const char *) x + 512, _MM_HINT_T0); \
        const size_t qoff = (size_t) ib * MXFP8_PREP_BLOCK; \
        const __m256i wa0 = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (x->qs + 0))); \
        const __m256i wb0 = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (x->qs + 32))); \
        const __m256i wl0 = _mm256_unpacklo_epi32(wa0, wb0), wh0 = _mm256_unpackhi_epi32(wa0, wb0); \
        const __m256i wa1 = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (x->qs + 64))); \
        const __m256i wb1 = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (x->qs + 96))); \
        const __m256i wl1 = _mm256_unpacklo_epi32(wa1, wb1), wh1 = _mm256_unpackhi_epi32(wa1, wb1); \
        __m256 a0[NT], a1[NT]; \
        for (int t = 0; t < NT; ++t) { a0[t] = _mm256_setzero_ps(); a1[t] = _mm256_setzero_ps(); } \
        for (int j = 0; j < 4; ++j) { \
            const __m256i s0 = (j & 1) ? wh0 : wl0; \
            const __m256i h0 = mxfp8_fp16_bits(j < 2 ? _mm256_castsi256_si128(s0) : _mm256_extracti128_si256(s0, 1)); \
            const size_t o0 = qoff + 16 * j; \
            const __m256 w00 = _mm256_cvtph_ps(_mm256_castsi256_si128(h0)); \
            for (int t = 0; t < NT; ++t) a0[t] = _mm256_fmadd_ps(w00, _mm256_loadu_ps(pt[t] + o0), a0[t]); \
            const __m256 w01 = _mm256_cvtph_ps(_mm256_extracti128_si256(h0, 1)); \
            const __m256i s1 = (j & 1) ? wh1 : wl1; \
            const __m256i h1 = mxfp8_fp16_bits(j < 2 ? _mm256_castsi256_si128(s1) : _mm256_extracti128_si256(s1, 1)); \
            const size_t o1 = qoff + 64 + 16 * j; \
            const __m256 w10 = _mm256_cvtph_ps(_mm256_castsi256_si128(h1)); \
            for (int t = 0; t < NT; ++t) a1[t] = _mm256_fmadd_ps(w10, _mm256_loadu_ps(pt[t] + o1), a1[t]); \
            for (int t = 0; t < NT; ++t) a0[t] = _mm256_fmadd_ps(w01, _mm256_loadu_ps(pt[t] + o0 + 8), a0[t]); \
            const __m256 w11 = _mm256_cvtph_ps(_mm256_extracti128_si256(h1, 1)); \
            for (int t = 0; t < NT; ++t) a1[t] = _mm256_fmadd_ps(w11, _mm256_loadu_ps(pt[t] + o1 + 8), a1[t]); \
        } \
        sum = mxfp8_add_terms4(sum, a0[0], a0[1], a0[2 < NT ? 2 : 0], a0[3 < NT ? 3 : 0], \
                               mxfp8_load_dy4(pt, 0, qoff + 128), mxfp8_load_dy4(pt, 0, qoff + 129), \
                               _mm_set1_ps(mxfp8_ue8m0_to_fp32(x->d[0])), _mm_set1_ps(mxfp8_ue8m0_to_fp32(x->d[1]))); \
        sum = mxfp8_add_terms4(sum, a1[0], a1[1], a1[2 < NT ? 2 : 0], a1[3 < NT ? 3 : 0], \
                               mxfp8_load_dy4(pt, 0, qoff + 130), mxfp8_load_dy4(pt, 0, qoff + 131), \
                               _mm_set1_ps(mxfp8_ue8m0_to_fp32(x->d[2])), _mm_set1_ps(mxfp8_ue8m0_to_fp32(x->d[3]))); \
    } \
    float tmp[4]; \
    _mm_storeu_ps(tmp, sum); \
    for (int t = 0; t < NT; ++t) out_sum[t] = tmp[t]; \
}

// 4 tokens: interleave both half-blocks at step granularity so all eight accumulators stay in registers.
static void mxfp8_row_mt_4(const block_mxfp8 * xr, int nb, const float * const * p, float * out_sum) {
    const float * pt[4] = {p[0], p[1], p[2], p[3]};
    __m128 sum = _mm_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const block_mxfp8 * x = xr + ib;
        _mm_prefetch((const char *) x + 512, _MM_HINT_T0);
        const size_t qoff = (size_t) ib * MXFP8_PREP_BLOCK;
        const __m256i wa0 = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (x->qs + 0)));
        const __m256i wb0 = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (x->qs + 32)));
        const __m256i wl0 = _mm256_unpacklo_epi32(wa0, wb0), wh0 = _mm256_unpackhi_epi32(wa0, wb0);
        const __m256i wa1 = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (x->qs + 64)));
        const __m256i wb1 = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (x->qs + 96)));
        const __m256i wl1 = _mm256_unpacklo_epi32(wa1, wb1), wh1 = _mm256_unpackhi_epi32(wa1, wb1);
        __m256 a0[4], a1[4];
        for (int t = 0; t < 4; ++t) { a0[t] = _mm256_setzero_ps(); a1[t] = _mm256_setzero_ps(); }
        for (int j = 0; j < 4; ++j) {
            const __m256i s0 = (j & 1) ? wh0 : wl0;
            const __m256i h0 = mxfp8_fp16_bits(j < 2 ? _mm256_castsi256_si128(s0) : _mm256_extracti128_si256(s0, 1));
            const size_t o0 = qoff + 16 * j;
            const __m256 w00 = _mm256_cvtph_ps(_mm256_castsi256_si128(h0));
            for (int t = 0; t < 4; ++t) a0[t] = _mm256_fmadd_ps(w00, _mm256_loadu_ps(pt[t] + o0), a0[t]);
            const __m256 w01 = _mm256_cvtph_ps(_mm256_extracti128_si256(h0, 1));
            for (int t = 0; t < 4; ++t) a0[t] = _mm256_fmadd_ps(w01, _mm256_loadu_ps(pt[t] + o0 + 8), a0[t]);
            const __m256i s1 = (j & 1) ? wh1 : wl1;
            const __m256i h1 = mxfp8_fp16_bits(j < 2 ? _mm256_castsi256_si128(s1) : _mm256_extracti128_si256(s1, 1));
            const size_t o1 = qoff + 64 + 16 * j;
            const __m256 w10 = _mm256_cvtph_ps(_mm256_castsi256_si128(h1));
            for (int t = 0; t < 4; ++t) a1[t] = _mm256_fmadd_ps(w10, _mm256_loadu_ps(pt[t] + o1), a1[t]);
            const __m256 w11 = _mm256_cvtph_ps(_mm256_extracti128_si256(h1, 1));
            for (int t = 0; t < 4; ++t) a1[t] = _mm256_fmadd_ps(w11, _mm256_loadu_ps(pt[t] + o1 + 8), a1[t]);
        }
        sum = mxfp8_add_terms4(sum, a0[0], a0[1], a0[2], a0[3],
                               mxfp8_load_dy4(pt, 0, qoff + 128), mxfp8_load_dy4(pt, 0, qoff + 129),
                               _mm_set1_ps(mxfp8_ue8m0_to_fp32(x->d[0])), _mm_set1_ps(mxfp8_ue8m0_to_fp32(x->d[1])));
        sum = mxfp8_add_terms4(sum, a1[0], a1[1], a1[2], a1[3],
                               mxfp8_load_dy4(pt, 0, qoff + 130), mxfp8_load_dy4(pt, 0, qoff + 131),
                               _mm_set1_ps(mxfp8_ue8m0_to_fp32(x->d[2])), _mm_set1_ps(mxfp8_ue8m0_to_fp32(x->d[3])));
    }
    _mm_storeu_ps(out_sum, sum);
}

// 5-8 tokens: NT independent FMA chains per half-block with running sums held in two __m128 registers.
#define DEFINE_MXFP8_ROW_HI(NT) \
static void mxfp8_row_mt_##NT(const block_mxfp8 * xr, int nb, const float * const * p, float * out_sum) { \
    const float * pt[8]; \
    for (int t = 0; t < 8; ++t) pt[t] = p[t < NT ? t : 0]; \
    __m128 sum0 = _mm_setzero_ps(), sum1 = _mm_setzero_ps(); \
    for (int ib = 0; ib < nb; ++ib) { \
        const block_mxfp8 * x = xr + ib; \
        _mm_prefetch((const char *) x + 512, _MM_HINT_T0); \
        const size_t qoff = (size_t) ib * MXFP8_PREP_BLOCK; \
        for (int pr = 0; pr < 2; ++pr) { \
            const __m256i wa = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (x->qs + 64 * pr))); \
            const __m256i wb = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (x->qs + 64 * pr + 32))); \
            const __m256i wl = _mm256_unpacklo_epi32(wa, wb), wh = _mm256_unpackhi_epi32(wa, wb); \
            __m256 acc[NT]; \
            for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps(); \
            for (int j = 0; j < 4; ++j) { \
                const __m256i src = (j & 1) ? wh : wl; \
                const __m256i h = mxfp8_fp16_bits(j < 2 ? _mm256_castsi256_si128(src) : _mm256_extracti128_si256(src, 1)); \
                const size_t o = qoff + 64 * pr + 16 * j; \
                const __m256 w0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h)); \
                for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(pt[t] + o), acc[t]); \
                const __m256 w1 = _mm256_cvtph_ps(_mm256_extracti128_si256(h, 1)); \
                for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(pt[t] + o + 8), acc[t]); \
            } \
            const __m128 ue0 = _mm_set1_ps(mxfp8_ue8m0_to_fp32(x->d[2 * pr])); \
            const __m128 ue1 = _mm_set1_ps(mxfp8_ue8m0_to_fp32(x->d[2 * pr + 1])); \
            const size_t doff = qoff + 128 + 2 * pr; \
            sum0 = mxfp8_add_terms4(sum0, acc[0], acc[1], acc[2], acc[3], \
                                    mxfp8_load_dy4(pt, 0, doff), mxfp8_load_dy4(pt, 0, doff + 1), ue0, ue1); \
            sum1 = mxfp8_add_terms4(sum1, acc[4], acc[5 < NT ? 5 : 0], acc[6 < NT ? 6 : 0], acc[7 < NT ? 7 : 0], \
                                    mxfp8_load_dy4(pt, 4, doff), mxfp8_load_dy4(pt, 4, doff + 1), ue0, ue1); \
        } \
    } \
    float tmp[8]; \
    _mm_storeu_ps(tmp, sum0); \
    _mm_storeu_ps(tmp + 4, sum1); \
    for (int t = 0; t < NT; ++t) out_sum[t] = tmp[t]; \
}

DEFINE_MXFP8_ROW_DUAL(2)
DEFINE_MXFP8_ROW_DUAL(3)
DEFINE_MXFP8_ROW_HI(5)
DEFINE_MXFP8_ROW_HI(6)
DEFINE_MXFP8_ROW_HI(7)
DEFINE_MXFP8_ROW_HI(8)

#undef DEFINE_MXFP8_ROW_DUAL
#undef DEFINE_MXFP8_ROW_HI

// One token's sums over `nb` blocks of `NR` (1 or 2) rows, added to sumf[r]: each row's two half-blocks are separate
// chains, so 2 * NR chains run side by side and each weight vector is decoded right before its FMA.  A chain is
// the scalar row's chain (the same operations in the same order), and the terms add to the row sum in sub-block order.
#define MXFP8_ROWS_ONE 2
#define DEFINE_MXFP8_BLOCKS_ONE(NR) \
static void mxfp8_blocks_one_##NR(const block_mxfp8 * const * xr, int nb, const float * p, float * sumf) { \
    const block_mxfp8 * x[2]; \
    for (int r = 0; r < 2; ++r) x[r] = xr[r < (NR) ? r : 0]; \
    const float s1 = (NR) > 1 ? sumf[(NR) > 1 ? 1 : 0] : 0.0f; \
    __m128 sum = _mm_setr_ps(sumf[0], s1, 0.0f, 0.0f); \
    for (int ib = 0; ib < nb; ++ib) { \
        for (int r = 0; r < (NR); ++r) _mm_prefetch((const char *) (x[r] + ib) + 512, _MM_HINT_T0); \
        const float * q = p + (size_t) ib * MXFP8_PREP_BLOCK; \
        __m256i wl[2 * (NR)], wh[2 * (NR)]; \
        __m256 acc[2 * (NR)]; \
        for (int c = 0; c < 2 * (NR); ++c) { \
            const uint8_t * qs = x[c >> 1][ib].qs + 64 * (c & 1); \
            const __m256i wa = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) qs)); \
            const __m256i wb = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (qs + 32))); \
            wl[c] = _mm256_unpacklo_epi32(wa, wb); \
            wh[c] = _mm256_unpackhi_epi32(wa, wb); \
            acc[c] = _mm256_setzero_ps(); \
        } \
        for (int j = 0; j < 4; ++j) { \
            for (int c = 0; c < 2 * (NR); ++c) { \
                const __m256i src = (j & 1) ? wh[c] : wl[c]; \
                const __m256i h = mxfp8_fp16_bits(j < 2 ? _mm256_castsi256_si128(src) : _mm256_extracti128_si256(src, 1)); \
                const float * qc = q + 64 * (c & 1) + 16 * j; \
                const __m256 w0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h)); \
                acc[c] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(qc), acc[c]); \
                const __m256 w1 = _mm256_cvtph_ps(_mm256_extracti128_si256(h, 1)); \
                acc[c] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(qc + 8), acc[c]); \
            } \
        } \
        const __m128 ue0 = _mm_setr_ps(mxfp8_ue8m0_to_fp32(x[0][ib].d[0]), mxfp8_ue8m0_to_fp32(x[1][ib].d[0]), 0.0f, 0.0f); \
        const __m128 ue1 = _mm_setr_ps(mxfp8_ue8m0_to_fp32(x[0][ib].d[1]), mxfp8_ue8m0_to_fp32(x[1][ib].d[1]), 0.0f, 0.0f); \
        const __m128 ue2 = _mm_setr_ps(mxfp8_ue8m0_to_fp32(x[0][ib].d[2]), mxfp8_ue8m0_to_fp32(x[1][ib].d[2]), 0.0f, 0.0f); \
        const __m128 ue3 = _mm_setr_ps(mxfp8_ue8m0_to_fp32(x[0][ib].d[3]), mxfp8_ue8m0_to_fp32(x[1][ib].d[3]), 0.0f, 0.0f); \
        sum = mxfp8_add_terms4(sum, acc[0], acc[(NR) > 1 ? 2 : 0], acc[0], acc[0], \
                               _mm_set1_ps(q[128]), _mm_set1_ps(q[129]), ue0, ue1); \
        sum = mxfp8_add_terms4(sum, acc[1], acc[(NR) > 1 ? 3 : 0], acc[1], acc[1], \
                               _mm_set1_ps(q[130]), _mm_set1_ps(q[131]), ue2, ue3); \
    } \
    float tmp[4]; \
    _mm_storeu_ps(tmp, sum); \
    for (int r = 0; r < (NR); ++r) sumf[r] = tmp[r]; \
}

DEFINE_MXFP8_BLOCKS_ONE(1)
DEFINE_MXFP8_BLOCKS_ONE(2)

#undef DEFINE_MXFP8_BLOCKS_ONE

static inline void mxfp8_blocks_one(const block_mxfp8 * const * xr, int nr, int nb, const float * p, float * sumf) {
    if (nr == 2) mxfp8_blocks_one_2(xr, nb, p, sumf);
    else         mxfp8_blocks_one_1(xr, nb, p, sumf);
}

#endif

// The prepped activation of one Q8_0 row (n a multiple of 128): n / 128 * MXFP8_PREP_BLOCK floats.
void ggml_mxfp8_q8_0_prep(int n, const void * GGML_RESTRICT vy, float * GGML_RESTRICT out);
void ggml_mxfp8_q8_0_prep(int n, const void * GGML_RESTRICT vy, float * GGML_RESTRICT out) {
    assert(n % QK_MXFP8 == 0);
    const block_q8_0 * y = vy;
    for (int ib = 0; ib < n / QK_MXFP8; ++ib) mxfp8_prep_block(y + 4 * ib, out + (size_t) ib * MXFP8_PREP_BLOCK);
}

// out[t][r] for rows r in [r0, r1) of the weight rows `stride` bytes apart, `nt` <= MXFP8_MAX_TOK prepped activations
void ggml_mxfp8_q8_0_rows(int n, const void * GGML_RESTRICT vw, size_t stride, const float * const * prep, int nt, float * const * out, int r0, int r1);
void ggml_mxfp8_q8_0_rows(int n, const void * GGML_RESTRICT vw, size_t stride, const float * const * prep, int nt, float * const * out, int r0, int r1) {
    assert(n % QK_MXFP8 == 0 && nt <= MXFP8_MAX_TOK);
    if (nt <= 0 || r0 >= r1) return;
#ifdef MXFP8_ROWS_ONE
    const int nb = n / QK_MXFP8;
    if (nt == 1) {   // one token: rows two at a time through the side-by-side chains
        for (int r = r0; r < r1; r += MXFP8_ROWS_ONE) {
            const block_mxfp8 * xr[MXFP8_ROWS_ONE];
            float sumf[MXFP8_ROWS_ONE] = {0};
            xr[0] = (const block_mxfp8 *) ((const uint8_t *) vw + (size_t) r * stride);
            if (r + 1 < r1) {
                xr[1] = (const block_mxfp8 *) ((const uint8_t *) vw + (size_t) (r + 1) * stride);
                mxfp8_blocks_one(xr, 2, nb, prep[0], sumf);
                out[0][r + 1] = sumf[1];
            } else {
                mxfp8_blocks_one(xr, 1, nb, prep[0], sumf);
            }
            out[0][r] = sumf[0];
        }
        return;
    }
    for (int r = r0; r < r1; ++r) {
        const block_mxfp8 * xr = (const block_mxfp8 *) ((const uint8_t *) vw + (size_t) r * stride);
        float sumf[MXFP8_MAX_TOK];
        switch (nt) {
            case 2: mxfp8_row_mt_2(xr, nb, prep, sumf); break;
            case 3: mxfp8_row_mt_3(xr, nb, prep, sumf); break;
            case 4: mxfp8_row_mt_4(xr, nb, prep, sumf); break;
            case 5: mxfp8_row_mt_5(xr, nb, prep, sumf); break;
            case 6: mxfp8_row_mt_6(xr, nb, prep, sumf); break;
            case 7: mxfp8_row_mt_7(xr, nb, prep, sumf); break;
            case 8: mxfp8_row_mt_8(xr, nb, prep, sumf); break;
        }
        for (int t = 0; t < nt; ++t) out[t][r] = sumf[t];
    }
#else
    for (int r = r0; r < r1; r += MXFP8_MAX_ROWS) {
        const int nr = r1 - r < MXFP8_MAX_ROWS ? r1 - r : MXFP8_MAX_ROWS;
        const block_mxfp8 * xr[MXFP8_MAX_ROWS];
        float sumf[MXFP8_MAX_ROWS][MXFP8_MAX_TOK] = {{0}};
        for (int k = 0; k < nr; ++k) xr[k] = (const block_mxfp8 *) ((const uint8_t *) vw + (size_t) (r + k) * stride);
        mxfp8_blocks(xr, nr, n / QK_MXFP8, prep, nt, sumf);
        for (int k = 0; k < nr; ++k)
            for (int t = 0; t < nt; ++t) out[t][r + k] = sumf[k][t];
    }
#endif
}

static void ggml_vec_dot_mxfp8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_MXFP8 == 0);
    const block_mxfp8 * x = vx;
    const block_q8_0 * y = vy;
    const int nb = n / QK_MXFP8;
    enum { kChunk = 32 };      // blocks prepped at a time, a stack buffer of 18 KB
    _Alignas(64) float prep[kChunk * MXFP8_PREP_BLOCK];
#ifdef MXFP8_ROWS_ONE
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ib += kChunk) {
        const int m = nb - ib < kChunk ? nb - ib : kChunk;
        for (int j = 0; j < m; ++j) mxfp8_prep_block(y + 4 * (ib + j), prep + (size_t) j * MXFP8_PREP_BLOCK);
        const block_mxfp8 * xr = x + ib;
        mxfp8_blocks_one(&xr, 1, m, prep, &sumf);
    }
    *s = sumf;
#else
    float sumf[1][MXFP8_MAX_TOK] = {{0}};
    for (int ib = 0; ib < nb; ib += kChunk) {
        const int m = nb - ib < kChunk ? nb - ib : kChunk;
        for (int j = 0; j < m; ++j) mxfp8_prep_block(y + 4 * (ib + j), prep + (size_t) j * MXFP8_PREP_BLOCK);
        const float * p = prep;
        const block_mxfp8 * xr = x + ib;
        mxfp8_blocks(&xr, 1, m, &p, 1, sumf);
    }
    *s = sumf[0][0];
#endif
}

static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT] = {
    [GGML_TYPE_Q2_0]    = {NULL, ggml_vec_dot_q2_0_q8_0, GGML_TYPE_Q8_0, 1},
    [GGML_TYPE_Q5_0]    = {NULL, ggml_vec_dot_q5_0_q8_0, GGML_TYPE_Q8_0, 1},
    [GGML_TYPE_Q5_1]    = {NULL, ggml_vec_dot_q5_1_q8_1, GGML_TYPE_Q8_1, 1},
    [GGML_TYPE_Q8_0]    = {quantize_row_q8_0, ggml_vec_dot_q8_0_q8_0, GGML_TYPE_Q8_0, 1},
    [GGML_TYPE_Q8_1]    = {quantize_row_q8_1, NULL, GGML_TYPE_Q8_1, 1},
    [GGML_TYPE_Q2_K]    = {NULL, ggml_vec_dot_q2_K_q8_K, GGML_TYPE_Q8_K, 1},
    [GGML_TYPE_Q3_K]    = {NULL, ggml_vec_dot_q3_K_q8_K, GGML_TYPE_Q8_K, 1},
    [GGML_TYPE_Q4_K]    = {NULL, ggml_vec_dot_q4_K_q8_K, GGML_TYPE_Q8_K, 1},
    [GGML_TYPE_Q5_K]    = {NULL, ggml_vec_dot_q5_K_q8_K, GGML_TYPE_Q8_K, 1},
    [GGML_TYPE_Q6_K]    = {NULL, ggml_vec_dot_q6_K_q8_K, GGML_TYPE_Q8_K, 1},
    [GGML_TYPE_Q8_K]    = {quantize_row_q8_K, NULL, GGML_TYPE_Q8_K, 1},
    [GGML_TYPE_IQ2_XXS] = {NULL, ggml_vec_dot_iq2_xxs_q8_K, GGML_TYPE_Q8_K, 1},
    [GGML_TYPE_IQ2_XS]  = {NULL, ggml_vec_dot_iq2_xs_q8_K, GGML_TYPE_Q8_K, 1},
    [GGML_TYPE_IQ3_XXS] = {NULL, ggml_vec_dot_iq3_xxs_q8_K, GGML_TYPE_Q8_K, 1},
    [GGML_TYPE_IQ4_NL]  = {NULL, ggml_vec_dot_iq4_nl_q8_0, GGML_TYPE_Q8_0, 1},
    [GGML_TYPE_IQ3_S]   = {NULL, ggml_vec_dot_iq3_s_q8_K, GGML_TYPE_Q8_K, 1},
    [GGML_TYPE_IQ2_S]   = {NULL, ggml_vec_dot_iq2_s_q8_K, GGML_TYPE_Q8_K, 1},
    [GGML_TYPE_IQ4_XS]  = {NULL, ggml_vec_dot_iq4_xs_q8_K, GGML_TYPE_Q8_K, 1},
    [GGML_TYPE_IQ1_S]   = {NULL, ggml_vec_dot_iq1_s_q8_K, GGML_TYPE_Q8_K, 1},
    [GGML_TYPE_IQ1_M]   = {NULL, ggml_vec_dot_iq1_m_q8_K, GGML_TYPE_Q8_K, 1},
    [GGML_TYPE_MXFP4]   = {NULL, ggml_vec_dot_mxfp4_q8_0, GGML_TYPE_Q8_0, 1},
    [GGML_TYPE_NVFP4]   = {NULL, ggml_vec_dot_nvfp4_q8_0, GGML_TYPE_Q8_0, 1},
    [GGML_TYPE_MXFP8]   = {NULL, ggml_vec_dot_mxfp8_q8_0, GGML_TYPE_Q8_0, 1},
};

const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type) {
    if ((int) type < 0 || (int) type >= GGML_TYPE_COUNT) return NULL;
    const struct ggml_type_traits_cpu * t = &type_traits_cpu[type];
    return t->from_float != NULL || t->vec_dot != NULL ? t : NULL;
}
