// nomic_attn.hpp - bidirectional multi-head attention for one sequence, head dim 64, f32.
// AVX2 path: K transposed per head (Kt[e][j]) so 8 scores come out of one accumulator with no horizontal sums,
// 4 query rows share every K load, the 64-wide PV accumulator lives in 8 registers, exp is vectorised.
// v_expf: ggml's ggml_v_expf (ggml-cpu/vec.h, MIT, adapted from Arm's optimized-routines), max error ~1.95 ulp.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define NOMIC_AVX2 1
#endif

namespace nomic_attn {

#ifdef NOMIC_AVX2
inline __m256 v_expf(__m256 x) {
    const __m256 r = _mm256_set1_ps(0x1.8p23f);
    const __m256 z = _mm256_fmadd_ps(x, _mm256_set1_ps(0x1.715476p+0f), r);
    const __m256 n = _mm256_sub_ps(z, r);
    const __m256 b = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f), _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), x));
    const __m256i e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
    const __m256 k = _mm256_castsi256_ps(_mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1))));
    const __m256i c = _mm256_castps_si256(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(126), _CMP_GT_OQ));
    const __m256 u = _mm256_mul_ps(b, b);
    const __m256 j = _mm256_fmadd_ps(
        _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(0x1.0e4020p-7f), b, _mm256_set1_ps(0x1.573e2ep-5f)), u,
                        _mm256_fmadd_ps(_mm256_set1_ps(0x1.555e66p-3f), b, _mm256_set1_ps(0x1.fffdb6p-2f))),
        u, _mm256_mul_ps(_mm256_set1_ps(0x1.ffffecp-1f), b));
    if (!_mm256_movemask_ps(_mm256_castsi256_ps(c))) return _mm256_fmadd_ps(j, k, k);
    const __m256i g = _mm256_and_si256(_mm256_castps_si256(_mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ)), _mm256_set1_epi32(0x82000000u));
    const __m256 s1 = _mm256_castsi256_ps(_mm256_add_epi32(g, _mm256_set1_epi32(0x7f000000u)));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
    const __m256i d = _mm256_castps_si256(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(192), _CMP_GT_OQ));
    return _mm256_or_ps(
        _mm256_and_ps(_mm256_castsi256_ps(d), _mm256_mul_ps(s1, s1)),
        _mm256_andnot_ps(_mm256_castsi256_ps(d),
                         _mm256_or_ps(_mm256_and_ps(_mm256_castsi256_ps(c), _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1)),
                                      _mm256_andnot_ps(_mm256_castsi256_ps(c), _mm256_fmadd_ps(k, j, k)))));
}
inline float hmax(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m)); m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}
inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s)); s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
#endif

// Kt for head h: kt[e * Tp + j] = K[j][e], padded to Tp (multiple of 8) with zeros.
inline void transpose_k(const float* qkv, int T, int Tp, int H, int h, float* kt) {
    const int hd = 64;
    for (int j = 0; j < T; j++) {
        const float* k = qkv + size_t(j) * 3 * H + H + h * hd;
        for (int e = 0; e < hd; e++) kt[size_t(e) * Tp + j] = k[e];
    }
    for (int e = 0; e < hd; e++) for (int j = T; j < Tp; j++) kt[size_t(e) * Tp + j] = 0.f;
}

// Rows [q0, q1) of head h. sc: scratch of 4 * Tp floats. out row stride H.
inline void head_rows(const float* qkv, const float* kt, int T, int Tp, int H, int h, int q0, int q1, float scale,
                      float* sc, float* out) {
    const int hd = 64;
#ifdef NOMIC_AVX2
    for (int i0 = q0; i0 < q1; i0 += 4) {
        const int nr = (q1 - i0) < 4 ? (q1 - i0) : 4;
        const float* q[4];
        for (int r = 0; r < 4; r++) q[r] = qkv + size_t(i0 + (r < nr ? r : 0)) * 3 * H + h * hd;
        const __m256 vs = _mm256_set1_ps(scale);
        __m256 mx[4] = {_mm256_set1_ps(-INFINITY), _mm256_set1_ps(-INFINITY), _mm256_set1_ps(-INFINITY), _mm256_set1_ps(-INFINITY)};
        for (int j = 0; j < Tp; j += 8) {
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            for (int e = 0; e < hd; e++) {
                const __m256 kv = _mm256_loadu_ps(kt + size_t(e) * Tp + j);
                a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(q[0] + e), kv, a0);
                a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(q[1] + e), kv, a1);
                a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(q[2] + e), kv, a2);
                a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(q[3] + e), kv, a3);
            }
            __m256 a[4] = {_mm256_mul_ps(a0, vs), _mm256_mul_ps(a1, vs), _mm256_mul_ps(a2, vs), _mm256_mul_ps(a3, vs)};
            if (j + 8 > T) {   // mask the zero padding
                alignas(32) float m[8];
                for (int t = 0; t < 8; t++) m[t] = (j + t < T) ? 0.f : -INFINITY;
                const __m256 mm = _mm256_load_ps(m);
                for (int r = 0; r < 4; r++) a[r] = _mm256_add_ps(a[r], mm);
            }
            for (int r = 0; r < 4; r++) { _mm256_storeu_ps(sc + size_t(r) * Tp + j, a[r]); mx[r] = _mm256_max_ps(mx[r], a[r]); }
        }
        for (int r = 0; r < nr; r++) {
            float* s = sc + size_t(r) * Tp;
            const __m256 m = _mm256_set1_ps(hmax(mx[r]));
            __m256 sum = _mm256_setzero_ps();
            for (int j = 0; j < Tp; j += 8) {
                const __m256 p = v_expf(_mm256_sub_ps(_mm256_loadu_ps(s + j), m));
                _mm256_storeu_ps(s + j, p); sum = _mm256_add_ps(sum, p);
            }
            const float inv = 1.f / hsum(sum);
            __m256 o[8];
            for (int k = 0; k < 8; k++) o[k] = _mm256_setzero_ps();
            for (int j = 0; j < T; j++) {
                const float* v = qkv + size_t(j) * 3 * H + 2 * H + h * hd;
                const __m256 p = _mm256_broadcast_ss(s + j);
                for (int k = 0; k < 8; k++) o[k] = _mm256_fmadd_ps(p, _mm256_loadu_ps(v + 8 * k), o[k]);
            }
            float* dst = out + size_t(i0 + r) * H + h * hd;
            const __m256 vi = _mm256_set1_ps(inv);
            for (int k = 0; k < 8; k++) _mm256_storeu_ps(dst + 8 * k, _mm256_mul_ps(o[k], vi));
        }
    }
#else
    for (int i = q0; i < q1; i++) {
        const float* q = qkv + size_t(i) * 3 * H + h * hd;
        float mx = -INFINITY;
        for (int j = 0; j < T; j++) {
            float d = 0; for (int e = 0; e < hd; e++) d += q[e] * kt[size_t(e) * Tp + j];
            sc[j] = d * scale; mx = sc[j] > mx ? sc[j] : mx;
        }
        float sum = 0;
        for (int j = 0; j < T; j++) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
        float acc[64] = {0};
        for (int j = 0; j < T; j++) {
            const float* v = qkv + size_t(j) * 3 * H + 2 * H + h * hd;
            for (int e = 0; e < hd; e++) acc[e] += sc[j] * v[e];
        }
        float* dst = out + size_t(i) * H + h * hd;
        for (int e = 0; e < hd; e++) dst[e] = acc[e] / sum;
    }
#endif
}

}  // namespace nomic_attn
