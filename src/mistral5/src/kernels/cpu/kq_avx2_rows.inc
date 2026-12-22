// src/kernels/cpu/kq_avx2_rows.inc - shared body of the AVX-2 (kq_avx2.cpp) and AVX-VNNI (kq_avx2_vnni.cpp)
// multi-token dot products for K-quant (Q2_K..Q6_K), Q5_0, Q5_1, and Q8_0 expert rows, BIT-EXACT against ggml-cpu's
// single-token vec_dot for every token.
//
// Included with BASALT_KQ_AVX2_VNNI (0 or 1) and BASALT_KQ_EXPORT(name) defined by the wrapper translation unit.
// Weight blocks are unpacked once per half-block (four 32-value sub-blocks, or all eight for scale-folded Q2_K) so
// unpacked weight and scale vectors stay resident in YMM registers across all tokens without spilling, while dual/quad
// int32 accumulators keep the AVX-VNNI latency chain short and preserve every integer sum and float FMA order.

namespace basalt::kernels::cpu {
namespace {

constexpr int kKqMaxT = 8;
constexpr int kStackBlocks = 512;   // 16384 columns of 32-value block scales kept on the stack without allocation
constexpr int kPackBlocks = 256;    // 8192 columns of packed 32-byte Q8 payloads kept on the stack without TLS bloat

inline float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}
inline void half_pair(const void* ptr, float& a, float& b) {
    uint32_t u;
    std::memcpy(&u, ptr, 4);
    const __m128 f = _mm_cvtph_ps(_mm_cvtsi32_si128((int) u));
    a = _mm_cvtss_f32(f);
    b = _mm_cvtss_f32(_mm_movehdup_ps(f));
}

// ---- ggml's reduction and bit-unpack helpers (ggml-cpu/arch/x86/quants.c)
inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
inline __m256i bytes_from_bits_32(const uint8_t* x) {
    uint32_t x32;
    std::memcpy(&x32, x, sizeof(uint32_t));
    const __m256i shuf_mask = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL, 0x0101010101010101LL,
                                                0x0000000000000000LL);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int) x32), shuf_mask);
    const __m256i bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfeLL);
    bytes = _mm256_or_si256(bytes, bit_mask);
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}
inline __m256i bytes_from_nibbles_32(const uint8_t* rsi) {
    const __m128i tmp = _mm_loadu_si128((const __m128i*) rsi);
    const __m256i bytes = _mm256_insertf128_si256(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4), 1);
    const __m256i lowMask = _mm256_set1_epi8(0xF);
    return _mm256_and_si256(lowMask, bytes);
}

// Signed int16 dot-add into int32: exact non-saturating accumulation for K-quant sub-block sums.
// Keep `sc` as the second multiplicand (r/m256 operand) so spilled scales fold directly into vpdpwssd/vpmaddwd.
inline __m256i kq_acc_i16(const __m256i acc, const __m256i p16, const __m256i sc) {
#if BASALT_KQ_AVX2_VNNI
    return _mm256_dpwssd_avx_epi32(acc, p16, sc);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, sc));
#endif
}

// Unsigned byte x signed byte four-wise sum converted to fp32.
// With |ax| <= 128 and sy in [-128, 127], pair products stay in [-32768, 32512] and never saturate vpmaddubsw, so
// vpdpbusd produces the exact same 8 int32 sums as vpmaddubsw + vpmaddwd(ones).
inline __m256 mul_sum_us8_pairs_float(const __m256i ax, const __m256i sy) {
#if BASALT_KQ_AVX2_VNNI
    return _mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ax, sy));
#else
    const __m256i ones = _mm256_set1_epi16(1);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, _mm256_maddubs_epi16(ax, sy)));
#endif
}

alignas(32) constexpr uint8_t k_shuffle_k4[256] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};
inline __m256i get_scale_shuffle_k4(int i) { return _mm256_load_si256((const __m256i*) k_shuffle_k4 + i); }

alignas(32) constexpr uint8_t k_shuffle_q3k[128] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};
inline __m256i get_scale_shuffle_q3k(int i) { return _mm256_load_si256((const __m256i*) k_shuffle_q3k + i); }

alignas(16) constexpr uint8_t k_shuffle_q6k[128] = {
     0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
     2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,
     4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,
     6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,
     8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,
    10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
    12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
    14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15};
inline __m128i get_scale_shuffle_q6k(int i) { return _mm_load_si128((const __m128i*) k_shuffle_q6k + i); }

// Outer fp32 accumulators kept in aligned stack slots when NT > 2 so unpacked sub-blocks and inner accumulators stay
// resident in YMM registers with zero spills across all NT = 1..8.
template<int NT, bool Stack>
struct AccStore {
    __m256 v[NT];
    inline void zero() {
        for (int t = 0; t < NT; ++t) v[t] = _mm256_setzero_ps();
    }
    inline void fmadd(int t, __m256 a, __m256 b) { v[t] = _mm256_fmadd_ps(a, b, v[t]); }
    inline __m256 load(int t) const { return v[t]; }
};

template<int NT>
struct AccStore<NT, true> {
    alignas(32) float buf[NT][8];
    inline void zero() {
        const __m256 z = _mm256_setzero_ps();
        for (int t = 0; t < NT; ++t) _mm256_store_ps(buf[t], z);
    }
    inline void fmadd(int t, __m256 a, __m256 b) {
        _mm256_store_ps(buf[t], _mm256_fmadd_ps(a, b, _mm256_load_ps(buf[t])));
    }
    inline __m256 load(int t) const { return _mm256_load_ps(buf[t]); }
};

template<int NT, bool Stack>
struct Acc128Store {
    __m128 v[NT];
    inline void zero() {
        for (int t = 0; t < NT; ++t) v[t] = _mm_setzero_ps();
    }
    inline void fmadd(int t, __m128 a, __m128 b) { v[t] = _mm_fmadd_ps(a, b, v[t]); }
    inline __m128 load(int t) const { return v[t]; }
};

template<int NT>
struct Acc128Store<NT, true> {
    alignas(16) float buf[NT][4];
    inline void zero() {
        const __m128 z = _mm_setzero_ps();
        for (int t = 0; t < NT; ++t) _mm_store_ps(buf[t], z);
    }
    inline void fmadd(int t, __m128 a, __m128 b) {
        _mm_store_ps(buf[t], _mm_fmadd_ps(a, b, _mm_load_ps(buf[t])));
    }
    inline __m128 load(int t) const { return _mm_load_ps(buf[t]); }
};

#include "kq_avx2_kquants.inc"

// ---- Q6_K x Q8_K (ggml_vec_dot_q6_K_q8_K)
template<int NT>
void q6k_dot(const block_q6_K* x, int nb, const void* const* act, float* res) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    const __m256i m32s = _mm256_set1_epi8(32);
    if constexpr (NT == 1) {
        const block_q8_K* y = (const block_q8_K*) act[0];
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float xd = h2f(x[i].d);
            const __m128i scales = _mm_loadu_si128((const __m128i*) x[i].scales);
            const uint8_t* yq = (const uint8_t*) y[i].qs;

            const __m256i ql0 = _mm256_loadu_si256((const __m256i*) (x[i].ql + 0));
            const __m256i ql1 = _mm256_loadu_si256((const __m256i*) (x[i].ql + 32));
            const __m256i qh0 = _mm256_loadu_si256((const __m256i*) (x[i].qh + 0));
            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*) (yq + 0));
            __m256i a0 = _mm256_madd_epi16(
                _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(ql0, m4),
                                                                      _mm256_and_si256(_mm256_slli_epi16(qh0, 4), m30)),
                                                      q8_0),
                                 _mm256_maddubs_epi16(m32s, q8_0)),
                _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(0))));
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) (yq + 32));
            __m256i a1 = _mm256_madd_epi16(
                _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(ql1, m4),
                                                                      _mm256_and_si256(_mm256_slli_epi16(qh0, 2), m30)),
                                                      q8_1),
                                 _mm256_maddubs_epi16(m32s, q8_1)),
                _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(1))));
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) (yq + 64));
            a0 = kq_acc_i16(
                a0,
                _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                                                                      _mm256_and_si256(qh0, m30)),
                                                      q8_2),
                                 _mm256_maddubs_epi16(m32s, q8_2)),
                _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(2))));
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i*) (yq + 96));
            a1 = kq_acc_i16(
                a1,
                _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                                                                      _mm256_and_si256(_mm256_srli_epi16(qh0, 2), m30)),
                                                      q8_3),
                                 _mm256_maddubs_epi16(m32s, q8_3)),
                _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(3))));

            const __m256i ql2 = _mm256_loadu_si256((const __m256i*) (x[i].ql + 64));
            const __m256i ql3 = _mm256_loadu_si256((const __m256i*) (x[i].ql + 96));
            const __m256i qh1 = _mm256_loadu_si256((const __m256i*) (x[i].qh + 32));
            const __m256i q8_4 = _mm256_loadu_si256((const __m256i*) (yq + 128));
            a0 = kq_acc_i16(
                a0,
                _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(ql2, m4),
                                                                      _mm256_and_si256(_mm256_slli_epi16(qh1, 4), m30)),
                                                      q8_4),
                                 _mm256_maddubs_epi16(m32s, q8_4)),
                _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(4))));
            const __m256i q8_5 = _mm256_loadu_si256((const __m256i*) (yq + 160));
            a1 = kq_acc_i16(
                a1,
                _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(ql3, m4),
                                                                      _mm256_and_si256(_mm256_slli_epi16(qh1, 2), m30)),
                                                      q8_5),
                                 _mm256_maddubs_epi16(m32s, q8_5)),
                _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(5))));
            const __m256i q8_6 = _mm256_loadu_si256((const __m256i*) (yq + 192));
            a0 = kq_acc_i16(
                a0,
                _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql2, 4), m4),
                                                                      _mm256_and_si256(qh1, m30)),
                                                      q8_6),
                                 _mm256_maddubs_epi16(m32s, q8_6)),
                _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(6))));
            const __m256i q8_7 = _mm256_loadu_si256((const __m256i*) (yq + 224));
            a1 = kq_acc_i16(
                a1,
                _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql3, 4), m4),
                                                                      _mm256_and_si256(_mm256_srli_epi16(qh1, 2), m30)),
                                                      q8_7),
                                 _mm256_maddubs_epi16(m32s, q8_7)),
                _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(7))));

            acc = _mm256_fmadd_ps(_mm256_set1_ps(y[i].d * xd), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc);
        }
        res[0] = hsum_float_8(acc);
    } else {
    AccStore<NT, (NT > 2)> acc;
    acc.zero();
    for (int i = 0; i < nb; ++i) {
        const float xd = h2f(x[i].d);
        const __m128i scales = _mm_loadu_si128((const __m128i*) x[i].scales);
        const size_t y_off = (size_t) i * sizeof(block_q8_K);
        alignas(32) int32_t sumi_buf[NT][8];

        // First half (j = 0, sub-blocks 0..3): 4 weights + 4 scales + m32s + 2 accumulators fit in 14 YMMs.
        {
            const __m256i ql0 = _mm256_loadu_si256((const __m256i*) (x[i].ql + 0));
            const __m256i ql1 = _mm256_loadu_si256((const __m256i*) (x[i].ql + 32));
            const __m256i qh = _mm256_loadu_si256((const __m256i*) (x[i].qh + 0));
            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m30));
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30));
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_and_si256(qh, m30));
            const __m256i q3 =
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30));
            const __m256i s0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(0)));
            const __m256i s1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(1)));
            const __m256i s2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(2)));
            const __m256i s3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(3)));
            for (int t = 0; t < NT; ++t) {
                const uint8_t* yq = (const uint8_t*) ((const block_q8_K*) ((const uint8_t*) act[t] + y_off))->qs;
                const __m256i q8_0 = _mm256_loadu_si256((const __m256i*) (yq + 0));
                __m256i a0 = _mm256_madd_epi16(
                    _mm256_sub_epi16(_mm256_maddubs_epi16(q0, q8_0), _mm256_maddubs_epi16(m32s, q8_0)), s0);
                const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) (yq + 32));
                __m256i a1 = _mm256_madd_epi16(
                    _mm256_sub_epi16(_mm256_maddubs_epi16(q1, q8_1), _mm256_maddubs_epi16(m32s, q8_1)), s1);
                const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) (yq + 64));
                a0 = kq_acc_i16(a0, _mm256_sub_epi16(_mm256_maddubs_epi16(q2, q8_2), _mm256_maddubs_epi16(m32s, q8_2)), s2);
                const __m256i q8_3 = _mm256_loadu_si256((const __m256i*) (yq + 96));
                a1 = kq_acc_i16(a1, _mm256_sub_epi16(_mm256_maddubs_epi16(q3, q8_3), _mm256_maddubs_epi16(m32s, q8_3)), s3);
                _mm256_store_si256((__m256i*) sumi_buf[t], _mm256_add_epi32(a0, a1));
            }
        }
        // Second half (j = 1, sub-blocks 4..7)
        {
            const __m256i ql0 = _mm256_loadu_si256((const __m256i*) (x[i].ql + 64));
            const __m256i ql1 = _mm256_loadu_si256((const __m256i*) (x[i].ql + 96));
            const __m256i qh = _mm256_loadu_si256((const __m256i*) (x[i].qh + 32));
            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m30));
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30));
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_and_si256(qh, m30));
            const __m256i q3 =
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30));
            const __m256i s0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(4)));
            const __m256i s1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(5)));
            const __m256i s2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(6)));
            const __m256i s3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(7)));
            for (int t = 0; t < NT; ++t) {
                const block_q8_K* y = (const block_q8_K*) ((const uint8_t*) act[t] + y_off);
                const uint8_t* yq = (const uint8_t*) y->qs;
                const __m256i q8_0 = _mm256_loadu_si256((const __m256i*) (yq + 128));
                __m256i a0 = _mm256_madd_epi16(
                    _mm256_sub_epi16(_mm256_maddubs_epi16(q0, q8_0), _mm256_maddubs_epi16(m32s, q8_0)), s0);
                const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) (yq + 160));
                __m256i a1 = _mm256_madd_epi16(
                    _mm256_sub_epi16(_mm256_maddubs_epi16(q1, q8_1), _mm256_maddubs_epi16(m32s, q8_1)), s1);
                const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) (yq + 192));
                a0 = kq_acc_i16(a0, _mm256_sub_epi16(_mm256_maddubs_epi16(q2, q8_2), _mm256_maddubs_epi16(m32s, q8_2)), s2);
                const __m256i q8_3 = _mm256_loadu_si256((const __m256i*) (yq + 224));
                a1 = kq_acc_i16(a1, _mm256_sub_epi16(_mm256_maddubs_epi16(q3, q8_3), _mm256_maddubs_epi16(m32s, q8_3)), s3);
                const __m256i sumi = _mm256_add_epi32(_mm256_load_si256((const __m256i*) sumi_buf[t]),
                                                      _mm256_add_epi32(a0, a1));
                acc.fmadd(t, _mm256_set1_ps(y->d * xd), _mm256_cvtepi32_ps(sumi));
            }
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc.load(t));
    }
}

// ---- Q5_0 x Q8_0 (ggml_vec_dot_q5_0_q8_0, __AVX2__)
// Pre-packed 32-byte-aligned Q8_0/Q8_1 activation payloads eliminate 34/36-byte cache-line splits and free token GPRs.
template<int R, int NT, bool Packed>
void q5_0_dot_r(const block_q5_0* const* x, int nb, const void* const* act, const __m256i* yq, const float* yd,
                float (*res)[NT]) {
    (void) act;
    (void) yq;
    const __m256i mhi = _mm256_set1_epi8(static_cast<char>(-16));
    __m256 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        float xd[R];
        __m256i qx[R], ax[R];
        for (int k = 0; k < R; ++k) {
            xd[k] = h2f(x[k][ib].d);
            __m256i q = bytes_from_nibbles_32(x[k][ib].qs);
            const __m256i bxhi = _mm256_andnot_si256(bytes_from_bits_32(x[k][ib].qh), mhi);
            q = _mm256_or_si256(q, bxhi);
            qx[k] = q;
            ax[k] = _mm256_sign_epi8(q, q);
        }
        const float* yd_ib = yd + (size_t) ib * NT;
        for (int t = 0; t < NT; ++t) {
            __m256i qy;
            if constexpr (Packed) {
                qy = _mm256_load_si256(yq + (size_t) ib * NT + t);
            } else {
                qy = _mm256_loadu_si256((const __m256i*) ((const block_q8_0*) act[t] + ib)->qs);
            }
            const float dy = yd_ib[t];
            for (int k = 0; k < R; ++k) {
                const __m256 d = _mm256_set1_ps(xd[k] * dy);
                const __m256i sy = _mm256_sign_epi8(qy, qx[k]);
                const __m256 q = mul_sum_us8_pairs_float(ax[k], sy);
                acc[k][t] = _mm256_fmadd_ps(d, q, acc[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) res[k][t] = hsum_float_8(acc[k][t]);
}

// ---- Q5_1 x Q8_1 (ggml_vec_dot_q5_1_q8_1, __AVX2__)
template<int R, int NT, bool Packed>
void q5_1_dot_r(const block_q5_1* const* x, int nb, const void* const* act, const __m256i* yq, const float* yd,
                const float* ys, float (*res)[NT]) {
    (void) act;
    (void) yq;
    const __m256i m16 = _mm256_set1_epi8(0x10);
    __m256 acc[R][NT];
    float summs[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) {
            acc[k][t] = _mm256_setzero_ps();
            summs[k][t] = 0.0f;
        }
    for (int ib = 0; ib < nb; ++ib) {
        float xd[R], xm[R];
        __m256i qx[R];
        for (int k = 0; k < R; ++k) {
            half_pair(&x[k][ib], xd[k], xm[k]);
            __m256i q = bytes_from_nibbles_32(x[k][ib].qs);
            const __m256i bxhi = _mm256_and_si256(bytes_from_bits_32(x[k][ib].qh), m16);
            qx[k] = _mm256_or_si256(q, bxhi);
        }
        const float* yd_ib = yd + (size_t) ib * NT;
        const float* ys_ib = ys + (size_t) ib * NT;
        for (int t = 0; t < NT; ++t) {
            __m256i qy;
            if constexpr (Packed) {
                qy = _mm256_load_si256(yq + (size_t) ib * NT + t);
            } else {
                qy = _mm256_loadu_si256((const __m256i*) ((const block_q8_1*) act[t] + ib)->qs);
            }
            const float dy = yd_ib[t];
            const float sy = ys_ib[t];
            for (int k = 0; k < R; ++k) {
                summs[k][t] += xm[k] * sy;
                const __m256 d = _mm256_set1_ps(xd[k] * dy);
                const __m256 q = mul_sum_us8_pairs_float(qx[k], qy);
                acc[k][t] = _mm256_fmadd_ps(q, d, acc[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) res[k][t] = hsum_float_8(acc[k][t]) + summs[k][t];
}

// ---- Q8_0 x Q8_0 (ggml_vec_dot_q8_0_q8_0, __AVX2__)
template<int R, int NT, bool Packed>
void q8_0_dot_r(const block_q8_0* const* x, int nb, const void* const* act, const __m256i* yq, const float* yd,
                float (*res)[NT]) {
    (void) act;
    (void) yq;
    __m256 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        float xd[R];
        __m256i qx[R], ax[R];
        for (int k = 0; k < R; ++k) {
            xd[k] = h2f(x[k][ib].d);
            qx[k] = _mm256_loadu_si256((const __m256i*) x[k][ib].qs);
            ax[k] = _mm256_sign_epi8(qx[k], qx[k]);
        }
        const float* yd_ib = yd + (size_t) ib * NT;
        for (int t = 0; t < NT; ++t) {
            __m256i qy;
            if constexpr (Packed) {
                qy = _mm256_load_si256(yq + (size_t) ib * NT + t);
            } else {
                qy = _mm256_loadu_si256((const __m256i*) ((const block_q8_0*) act[t] + ib)->qs);
            }
            const float dy = yd_ib[t];
            for (int k = 0; k < R; ++k) {
                const __m256 d = _mm256_set1_ps(xd[k] * dy);
                const __m256i sy = _mm256_sign_epi8(qy, qx[k]);
                const __m256 q = mul_sum_us8_pairs_float(ax[k], sy);
                acc[k][t] = _mm256_fmadd_ps(d, q, acc[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) res[k][t] = hsum_float_8(acc[k][t]);
}

template<int NT, typename DotFn>
void rows_loop(DotFn dot, const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0,
               int r1) {
    float s[NT];
    for (int r = r0; r < r1; ++r) {
        dot(w + (size_t) r * row_bytes, nb, act, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

template<int NT, bool PackQ>
void prep_q8_0(const void* const* act, int nb, __m256i* yq, float* yd) {
    (void) yq;
    for (int ib = 0; ib < nb; ++ib) {
        float* dst_d = yd + (size_t) ib * NT;
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            dst_d[t] = h2f(y->d);
            if constexpr (PackQ) {
                _mm256_store_si256(yq + (size_t) ib * NT + t, _mm256_loadu_si256((const __m256i*) y->qs));
            }
        }
    }
}

template<int NT, bool PackQ>
void prep_q8_1(const void* const* act, int nb, __m256i* yq, float* yd, float* ys) {
    (void) yq;
    for (int ib = 0; ib < nb; ++ib) {
        float* dd = yd + (size_t) ib * NT;
        float* ds = ys + (size_t) ib * NT;
        for (int t = 0; t < NT; ++t) {
            const block_q8_1* y = (const block_q8_1*) act[t] + ib;
            half_pair(y, dd[t], ds[t]);
            if constexpr (PackQ) {
                _mm256_store_si256(yq + (size_t) ib * NT + t, _mm256_loadu_si256((const __m256i*) y->qs));
            }
        }
    }
}

template<int NT>
void rows_q5_0(const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0, int r1) {
    alignas(32) float yd_stack[kStackBlocks * NT];
    alignas(32) __m256i yq_stack[kPackBlocks * NT];
    std::vector<float> yd_heap;
    float* yd = yd_stack;
    if (nb > kStackBlocks) {
        yd_heap.resize((size_t) nb * NT);
        yd = yd_heap.data();
    }
    const bool pack = nb <= kPackBlocks && (r1 - r0) >= 8;
    __m256i* yq = pack ? yq_stack : nullptr;
    if (pack) prep_q8_0<NT, true>(act, nb, yq, yd);
    else prep_q8_0<NT, false>(act, nb, nullptr, yd);
    int r = r0;
    if constexpr (NT <= 2) {
        float s[2][NT];
        for (; r + 2 <= r1; r += 2) {
            const block_q5_0* xp[2] = {(const block_q5_0*) (w + (size_t) r * row_bytes),
                                       (const block_q5_0*) (w + (size_t) (r + 1) * row_bytes)};
            if (pack) q5_0_dot_r<2, NT, true>(xp, nb, act, yq, yd, s);
            else q5_0_dot_r<2, NT, false>(xp, nb, act, nullptr, yd, s);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = s[0][t];
                out[t][r + 1] = s[1][t];
            }
        }
    }
    float s1[1][NT];
    for (; r < r1; ++r) {
        const block_q5_0* xp[1] = {(const block_q5_0*) (w + (size_t) r * row_bytes)};
        if (pack) q5_0_dot_r<1, NT, true>(xp, nb, act, yq, yd, s1);
        else q5_0_dot_r<1, NT, false>(xp, nb, act, nullptr, yd, s1);
        for (int t = 0; t < NT; ++t) out[t][r] = s1[0][t];
    }
}

template<int NT>
void rows_q5_1(const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0, int r1) {
    alignas(32) float yd_stack[kStackBlocks * NT];
    alignas(32) float ys_stack[kStackBlocks * NT];
    alignas(32) __m256i yq_stack[kPackBlocks * NT];
    std::vector<float> yd_heap, ys_heap;
    float* yd = yd_stack;
    float* ys = ys_stack;
    if (nb > kStackBlocks) {
        yd_heap.resize((size_t) nb * NT);
        ys_heap.resize((size_t) nb * NT);
        yd = yd_heap.data();
        ys = ys_heap.data();
    }
    const bool pack = nb <= kPackBlocks && (r1 - r0) >= 8;
    __m256i* yq = pack ? yq_stack : nullptr;
    if (pack) prep_q8_1<NT, true>(act, nb, yq, yd, ys);
    else prep_q8_1<NT, false>(act, nb, nullptr, yd, ys);
    int r = r0;
    if constexpr (NT <= 2) {
        float s[2][NT];
        for (; r + 2 <= r1; r += 2) {
            const block_q5_1* xp[2] = {(const block_q5_1*) (w + (size_t) r * row_bytes),
                                       (const block_q5_1*) (w + (size_t) (r + 1) * row_bytes)};
            if (pack) q5_1_dot_r<2, NT, true>(xp, nb, act, yq, yd, ys, s);
            else q5_1_dot_r<2, NT, false>(xp, nb, act, nullptr, yd, ys, s);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = s[0][t];
                out[t][r + 1] = s[1][t];
            }
        }
    }
    float s1[1][NT];
    for (; r < r1; ++r) {
        const block_q5_1* xp[1] = {(const block_q5_1*) (w + (size_t) r * row_bytes)};
        if (pack) q5_1_dot_r<1, NT, true>(xp, nb, act, yq, yd, ys, s1);
        else q5_1_dot_r<1, NT, false>(xp, nb, act, nullptr, yd, ys, s1);
        for (int t = 0; t < NT; ++t) out[t][r] = s1[0][t];
    }
}

template<int NT>
void rows_q8_0(const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0, int r1) {
    alignas(32) float yd_stack[kStackBlocks * NT];
    alignas(32) __m256i yq_stack[kPackBlocks * NT];
    std::vector<float> yd_heap;
    float* yd = yd_stack;
    if (nb > kStackBlocks) {
        yd_heap.resize((size_t) nb * NT);
        yd = yd_heap.data();
    }
    const bool pack = nb <= kPackBlocks && (r1 - r0) >= 8;
    __m256i* yq = pack ? yq_stack : nullptr;
    if (pack) prep_q8_0<NT, true>(act, nb, yq, yd);
    else prep_q8_0<NT, false>(act, nb, nullptr, yd);
    int r = r0;
    if constexpr (NT <= 2) {
        float s[2][NT];
        for (; r + 2 <= r1; r += 2) {
            const block_q8_0* xp[2] = {(const block_q8_0*) (w + (size_t) r * row_bytes),
                                       (const block_q8_0*) (w + (size_t) (r + 1) * row_bytes)};
            if (pack) q8_0_dot_r<2, NT, true>(xp, nb, act, yq, yd, s);
            else q8_0_dot_r<2, NT, false>(xp, nb, act, nullptr, yd, s);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = s[0][t];
                out[t][r + 1] = s[1][t];
            }
        }
    }
    float s1[1][NT];
    for (; r < r1; ++r) {
        const block_q8_0* xp[1] = {(const block_q8_0*) (w + (size_t) r * row_bytes)};
        if (pack) q8_0_dot_r<1, NT, true>(xp, nb, act, yq, yd, s1);
        else q8_0_dot_r<1, NT, false>(xp, nb, act, nullptr, yd, s1);
        for (int t = 0; t < NT; ++t) out[t][r] = s1[0][t];
    }
}

template<int NT>
void rows_nt(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
             int r1) {
    switch (type) {
        case GGML_TYPE_Q2_K: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q2k_dot<NT>((const block_q2_K*) p, nb, a, s); }, w, row_bytes, n / QK_K, act, out, r0, r1); break;
        case GGML_TYPE_Q3_K: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q3k_dot<NT>((const block_q3_K*) p, nb, a, s); }, w, row_bytes, n / QK_K, act, out, r0, r1); break;
        case GGML_TYPE_Q4_K: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q4k_dot<NT>((const block_q4_K*) p, nb, a, s); }, w, row_bytes, n / QK_K, act, out, r0, r1); break;
        case GGML_TYPE_Q5_K: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q5k_dot<NT>((const block_q5_K*) p, nb, a, s); }, w, row_bytes, n / QK_K, act, out, r0, r1); break;
        case GGML_TYPE_Q6_K: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q6k_dot<NT>((const block_q6_K*) p, nb, a, s); }, w, row_bytes, n / QK_K, act, out, r0, r1); break;
        case GGML_TYPE_Q5_0: rows_q5_0<NT>(w, row_bytes, n / QK5_0, act, out, r0, r1); break;
        case GGML_TYPE_Q5_1: rows_q5_1<NT>(w, row_bytes, n / QK5_1, act, out, r0, r1); break;
        case GGML_TYPE_Q8_0: rows_q8_0<NT>(w, row_bytes, n / QK8_0, act, out, r0, r1); break;
        default: break;
    }
}

}  // namespace

void BASALT_KQ_EXPORT(kq256_rows)(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                                  float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kKqMaxT) {
        const int m = nt - t0 < kKqMaxT ? nt - t0 : kKqMaxT;
        switch (m) {
            case 1: rows_nt<1>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 2: rows_nt<2>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 3: rows_nt<3>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 4: rows_nt<4>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 5: rows_nt<5>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 6: rows_nt<6>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 7: rows_nt<7>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 8: rows_nt<8>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            default: break;
        }
    }
}

void BASALT_KQ_EXPORT(kq256_gu_rows)(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                                     const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    constexpr int kTile = 64;
    float ub[kKqMaxT][kTile];
    for (int t0 = 0; t0 < nt; t0 += kKqMaxT) {
        const int m = nt - t0 < kKqMaxT ? nt - t0 : kKqMaxT;
        for (int a = r0; a < r1; a += kTile) {
            const int b = a + kTile < r1 ? a + kTile : r1;
            float* up[kKqMaxT];
            for (int t = 0; t < m; ++t) up[t] = ub[t];
            BASALT_KQ_EXPORT(kq256_rows)(type, blob, gu_row, n, act + t0, m, ff + t0, a, b);
            BASALT_KQ_EXPORT(kq256_rows)(type, blob + up_off + (size_t) a * gu_row, gu_row, n, act + t0, m, up, 0,
                                         b - a);
            for (int t = 0; t < m; ++t)
                for (int r = a; r < b; ++r) {
                    const float g = ff[t0 + t][r], u = ub[t][r - a];
                    ff[t0 + t][r] = (g / (1.f + std::exp(-g))) * u;
                }
        }
    }
}

}  // namespace basalt::kernels::cpu
