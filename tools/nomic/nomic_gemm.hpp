// nomic_gemm.hpp - register-tiled Q8_0 x Q8_0 GEMM for AVX2 (no VNNI): y[t][r] = sum_b dW[r][b]*dX[t][b]*dot32(W[r][b], X[t][b]).
// ggml's per-pair vec_dot pays a call, setup and a horizontal sum for every (row, token) dot of 768 values; this kernel
// computes a 4-row x 3-token tile at a time with 12 accumulators, so each weight block is loaded once per 3 tokens and
// each activation block once per 4 rows, and the horizontal sums happen once per tile.  Same arithmetic as ggml's
// AVX2 q8_0 dot (|w| * sign(x, w) through maddubs -> madd -> f32 FMA with the block scales), the layout tinyBLAS
// (llamafile sgemm, Justine Tunney) uses; block scales are taken as f32 arrays converted once.
// Inputs: Q8_0 rows in ggml's block layout (34 bytes per 32 values: fp16 d + 32 int8).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define NOMIC_GEMM_AVX2 1
#endif

namespace nomic_gemm {

constexpr int QK = 32;
constexpr size_t BLK = 34;

#ifdef NOMIC_GEMM_AVX2
static inline __m256i ld(const uint8_t* p) { return _mm256_loadu_si256((const __m256i*) p); }
static inline __m256 dot32(__m256i w, __m256i x) {
    const __m256i p = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w));
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(p, _mm256_set1_epi16(1)));
}
static inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s)); s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// one RM x RN tile over all nb blocks
template <int RM, int RN>
static inline void tile(int nb, const uint8_t* const* w, const float* const* dw, const uint8_t* const* x,
                        const float* const* dx, float* const* y, int r0) {
    __m256 acc[RN][RM];
    for (int j = 0; j < RN; j++) for (int i = 0; i < RM; i++) acc[j][i] = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        __m256i wv[RM];
        for (int i = 0; i < RM; i++) wv[i] = ld(w[i] + b * BLK + 2);
        for (int j = 0; j < RN; j++) {
            const __m256i xv = ld(x[j] + b * BLK + 2);
            const float xs = dx[j][b];
            for (int i = 0; i < RM; i++)
                acc[j][i] = _mm256_fmadd_ps(_mm256_set1_ps(dw[i][b] * xs), dot32(wv[i], xv), acc[j][i]);
        }
    }
    for (int j = 0; j < RN; j++) for (int i = 0; i < RM; i++) y[j][r0 + i] = hsum(acc[j][i]);
}
#endif

// Rows [r0, r1) of W (row stride wrb bytes, f32 block scales dW[r*nb + b]) against tokens [0, T) of X (row stride
// xrb bytes, scales dX[t*nb + b]); y[t*ldy + yoff + r].  r1 - r0 should be a multiple of 4 for the fast path.
inline void q8_0_rows(int K, const uint8_t* W, size_t wrb, const float* dW, int r0, int r1,
                      const uint8_t* X, size_t xrb, const float* dX, int T, float* y, int ldy, int yoff) {
    const int nb = K / QK;
#ifdef NOMIC_GEMM_AVX2
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* w[4]; const float* dw[4];
        for (int i = 0; i < 4; i++) { w[i] = W + size_t(r + i) * wrb; dw[i] = dW + size_t(r + i) * nb; }
        int t = 0;
        for (; t + 3 <= T; t += 3) {
            const uint8_t* x[3]; const float* dx[3]; float* yy[3];
            for (int j = 0; j < 3; j++) { x[j] = X + size_t(t + j) * xrb; dx[j] = dX + size_t(t + j) * nb; yy[j] = y + size_t(t + j) * ldy + yoff; }
            tile<4, 3>(nb, w, dw, x, dx, yy, r);
        }
        for (; t < T; t++) {
            const uint8_t* x[1] = {X + size_t(t) * xrb}; const float* dx[1] = {dX + size_t(t) * nb};
            float* yy[1] = {y + size_t(t) * ldy + yoff};
            tile<4, 1>(nb, w, dw, x, dx, yy, r);
        }
    }
    for (; r < r1; r++) {
        const uint8_t* w[1] = {W + size_t(r) * wrb}; const float* dw[1] = {dW + size_t(r) * nb};
        for (int t = 0; t < T; t++) {
            const uint8_t* x[1] = {X + size_t(t) * xrb}; const float* dx[1] = {dX + size_t(t) * nb};
            float* yy[1] = {y + size_t(t) * ldy + yoff};
            tile<1, 1>(nb, w, dw, x, dx, yy, r);
        }
    }
#else
    for (int r = r0; r < r1; r++)
        for (int t = 0; t < T; t++) {
            float s = 0;
            for (int b = 0; b < nb; b++) {
                const int8_t* wq = (const int8_t*) (W + size_t(r) * wrb + b * BLK + 2);
                const int8_t* xq = (const int8_t*) (X + size_t(t) * xrb + b * BLK + 2);
                int acc = 0; for (int k = 0; k < QK; k++) acc += int(wq[k]) * int(xq[k]);
                s += dW[size_t(r) * nb + b] * dX[size_t(t) * nb + b] * float(acc);
            }
            y[size_t(t) * ldy + yoff + r] = s;
        }
#endif
}


// F16 weights x F32 activations: y[t*ldy + yoff + r] = W[r] . X[t*ldx], 4 rows x 3 tokens per tile, f32 FMA.  The
// activations stay f32 (ggml's F16 vec_dot rounds them to f16 first), so this is also closer to the f32 reference.
#ifdef NOMIC_GEMM_AVX2
template <int RM, int RN>
static inline void tile_f16(int K, const uint16_t* const* w, const float* const* x, float* const* y, int r0) {
    __m256 acc[RN][RM];
    for (int j = 0; j < RN; j++) for (int i = 0; i < RM; i++) acc[j][i] = _mm256_setzero_ps();
    for (int k = 0; k < K; k += 8) {
        __m256 wv[RM];
        for (int i = 0; i < RM; i++) wv[i] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (w[i] + k)));
        for (int j = 0; j < RN; j++) {
            const __m256 xv = _mm256_loadu_ps(x[j] + k);
            for (int i = 0; i < RM; i++) acc[j][i] = _mm256_fmadd_ps(wv[i], xv, acc[j][i]);
        }
    }
    for (int j = 0; j < RN; j++) for (int i = 0; i < RM; i++) y[j][r0 + i] = hsum(acc[j][i]);
}
#endif

// Rows [r0, r1) of an F16 matrix (row stride K halves) against tokens [0, T) of f32 X (row stride ldx floats).
// Needs K % 8 == 0 (nomic: 768 / 3072).  Returns false when the fast path does not apply (caller falls back).
inline bool f16_rows(int K, const uint16_t* W, int r0, int r1, const float* X, int ldx, int T, float* y, int ldy, int yoff) {
#ifdef NOMIC_GEMM_AVX2
    if (K % 8) return false;
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint16_t* w[4]; for (int i = 0; i < 4; i++) w[i] = W + size_t(r + i) * K;
        int t = 0;
        for (; t + 3 <= T; t += 3) {
            const float* x[3]; float* yy[3];
            for (int j = 0; j < 3; j++) { x[j] = X + size_t(t + j) * ldx; yy[j] = y + size_t(t + j) * ldy + yoff; }
            tile_f16<4, 3>(K, w, x, yy, r);
        }
        for (; t < T; t++) { const float* x[1] = {X + size_t(t) * ldx}; float* yy[1] = {y + size_t(t) * ldy + yoff}; tile_f16<4, 1>(K, w, x, yy, r); }
    }
    for (; r < r1; r++) {
        const uint16_t* w[1] = {W + size_t(r) * K};
        for (int t = 0; t < T; t++) { const float* x[1] = {X + size_t(t) * ldx}; float* yy[1] = {y + size_t(t) * ldy + yoff}; tile_f16<1, 1>(K, w, x, yy, r); }
    }
    return true;
#else
    (void) K; (void) W; (void) r0; (void) r1; (void) X; (void) ldx; (void) T; (void) y; (void) ldy; (void) yoff;
    return false;
#endif
}

}  // namespace nomic_gemm
