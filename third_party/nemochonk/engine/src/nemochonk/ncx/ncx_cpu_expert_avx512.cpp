// ncx_cpu_expert_avx512.cpp - AVX-512 (F/BW/VL/DQ + BMI2) row kernels for the CPU expert path, called only after a
// runtime CPU check. Float activations, 16 weights per register:
//   S2_E8P: two (idx, sign) pairs -> two 8-float magnitude rows (table) in one zmm, the 16 sign bits (pext of the
//           pair word) negate via a masked subtract
//   S3_K:   16 weights = one u32 of 2-bit fields + one u16 of high bits -> shifted per lane, merged with one
//           ternlog into a 4-bit index of a 16-float (q-3.5) LUT (vpermps)
//   MXFP4:  16 nibble bytes -> u8->u32 -> vpermps of the 16 E2M1 floats for the low and the high nibbles, against a
//           per-call even/odd de-interleaved copy of x (no nibble interleave in the weight path)
#include "ncx_cpu_expert_impl.hpp"

#include <immintrin.h>

#include <vector>

namespace ncx::cpux {

namespace {

inline float sb_scale(const uint8_t* sb, int j) {
    const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(sb[0] | (sb[1] << 8))));
    return D * ((float)sb[2 + j] * (1.0f / 255.0f));
}

inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint32_t ld16(const uint8_t* p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8); }

inline float row_e8p(const Tables& T, const uint8_t* rowp, int nsb, const float* x) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    const __m512 zero = _mm512_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * 70;
        const uint8_t* q = sb + 6;
        const float* xs = x + s * 256;
        for (int j = 0; j < 4; ++j) {
            __m512 b[4];
            for (int u = 0; u < 4; ++u) {
                const int h = 4 * j + u;
                const uint32_t v = ld32(q + 4 * h);
                const __m512 m = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_load_ps(T.e8p_mag[v & 0xFFu])),
                                                    _mm256_load_ps(T.e8p_mag[(v >> 16) & 0xFFu]), 1);
                const __mmask16 k = (__mmask16)_pext_u32(v, 0xFF00FF00u);
                const __m512 w = _mm512_mask_sub_ps(m, k, zero, m);
                b[u] = _mm512_mul_ps(w, _mm512_loadu_ps(xs + 16 * h));
            }
            const __m512 blk = _mm512_add_ps(_mm512_add_ps(b[0], b[1]), _mm512_add_ps(b[2], b[3]));
            if (j & 1) acc1 = _mm512_fmadd_ps(blk, _mm512_set1_ps(sb_scale(sb, j)), acc1);
            else acc0 = _mm512_fmadd_ps(blk, _mm512_set1_ps(sb_scale(sb, j)), acc0);
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

inline float row_s3(const uint8_t* rowp, int nsb, const float* x) {
    const __m512i sh2 = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i sh1 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i three = _mm512_set1_epi32(3);
    const __m512 lut = _mm512_setr_ps(-3.5f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 3.5f,
                                      -3.5f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 3.5f);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * 102;
        const uint8_t* lo = sb + 6;
        const uint8_t* hi = sb + 70;
        const float* xs = x + s * 256;
        for (int j = 0; j < 4; ++j) {
            __m512 b[4];
            for (int u = 0; u < 4; ++u) {
                const int h = 4 * j + u;
                const __m512i A = _mm512_srlv_epi32(_mm512_set1_epi32((int)ld32(lo + 4 * h)), sh2);
                const __m512i B = _mm512_srlv_epi32(_mm512_set1_epi32((int)(ld16(hi + 2 * h) << 2)), sh1);
                const __m512i idx = _mm512_ternarylogic_epi32(A, B, three, 0xE4);  // (A & 3) | (B & ~3)
                const __m512 w = _mm512_permutexvar_ps(idx, lut);
                b[u] = _mm512_mul_ps(w, _mm512_loadu_ps(xs + 16 * h));
            }
            const __m512 blk = _mm512_add_ps(_mm512_add_ps(b[0], b[1]), _mm512_add_ps(b[2], b[3]));
            if (j & 1) acc1 = _mm512_fmadd_ps(blk, _mm512_set1_ps(sb_scale(sb, j)), acc1);
            else acc0 = _mm512_fmadd_ps(blk, _mm512_set1_ps(sb_scale(sb, j)), acc0);
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

inline __m512 mx_blk(const uint8_t* wp, const float* xp, __m512 lut) {
    const __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)wp));
    const __m512 wl = _mm512_permutexvar_ps(v, lut);                          // vpermps uses index bits 3:0
    const __m512 wh = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
    return _mm512_fmadd_ps(wl, _mm512_load_ps(xp), _mm512_mul_ps(wh, _mm512_load_ps(xp + 16)));
}

inline float row_mx(const Tables& T, const uint8_t* w, const uint8_t* sc, int K, const float* xp) {
    const __m512 lut = _mm512_setr_ps(0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    const int nb = K >> 5;
    for (int b = 0; b < nb; b += 2) {
        acc0 = _mm512_fmadd_ps(mx_blk(w + 16 * b, xp + 32 * b, lut), _mm512_set1_ps(T.mx_one[sc[b]]), acc0);
        acc1 = _mm512_fmadd_ps(mx_blk(w + 16 * (b + 1), xp + 32 * (b + 1), lut), _mm512_set1_ps(T.mx_one[sc[b + 1]]), acc1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

}  // namespace

void rows_dot_avx512(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                     float* out) {
    if (code == DC_MX && (K & 63) == 0 && K <= 8192) {
        // even/odd de-interleave of x per 32-block: xp[32b + i] = x[32b + 2i], xp[32b + 16 + i] = x[32b + 2i + 1]
        alignas(64) float xp[8192];
        const __m512i ie = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i io = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        for (int b = 0; b < K; b += 32) {
            const __m512 a = _mm512_loadu_ps(x + b), c = _mm512_loadu_ps(x + b + 16);
            _mm512_store_ps(xp + b, _mm512_permutex2var_ps(a, ie, c));
            _mm512_store_ps(xp + b + 16, _mm512_permutex2var_ps(a, io, c));
        }
        const size_t rb = (size_t)(K >> 1), sb = (size_t)(K >> 5);
        const uint8_t* scb = base + (size_t)rows * rb;
        for (int i = 0; i < nrows; ++i) {
            const int r = r0 + i;
            out[i] = row_mx(T, base + (size_t)r * rb, scb + (size_t)r * sb, K, xp);
        }
        return;
    }
    if ((code == DC_E8P || code == DC_S3) && (K & 255) == 0) {
        const int nsb = K >> 8;
        const size_t rowb = (size_t)nsb * (size_t)sb_bytes(code);
        for (int i = 0; i < nrows; ++i) {
            const uint8_t* rowp = base + (size_t)(r0 + i) * rowb;
            out[i] = code == DC_E8P ? row_e8p(T, rowp, nsb, x) : row_s3(rowp, nsb, x);
        }
        return;
    }
    rows_dot_avx2(T, code, base, rows, K, r0, nrows, x, out);
}

// ---------------- clamped relu^2 + FWHT128 on 8 zmm ----------------
namespace {
// rational tanh approximation (the float coefficients of Eigen's generic_fast_tanh_float), clamp at +-7.9053
inline __m512 tanh16(__m512 x) {
    x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(7.90531110763549805f)), _mm512_set1_ps(-7.90531110763549805f));
    const __m512 x2 = _mm512_mul_ps(x, x);
    __m512 p = _mm512_fmadd_ps(x2, _mm512_set1_ps(-2.76076847742355e-16f), _mm512_set1_ps(2.00018790482477e-13f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(-8.60467152213735e-11f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(5.12229709037114e-08f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(1.48572235717979e-05f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(6.37261928875436e-04f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(4.89352455891786e-03f));
    p = _mm512_mul_ps(p, x);
    __m512 q = _mm512_fmadd_ps(x2, _mm512_set1_ps(1.19825839466702e-06f), _mm512_set1_ps(1.18534705686654e-04f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(2.26843463243900e-03f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(4.89352518554385e-03f));
    const __mmask16 tiny = _mm512_cmp_ps_mask(_mm512_abs_ps(x), _mm512_set1_ps(0.0004f), _CMP_LT_OQ);
    return _mm512_mask_blend_ps(tiny, _mm512_div_ps(p, q), x);
}
}  // namespace

void post128_avx512(float* h, int mode) {
    __m512 v[8];
    for (int i = 0; i < 8; ++i) v[i] = _mm512_loadu_ps(h + 16 * i);
    if (mode & 1) {
        const __m512 inv = _mm512_set1_ps(1.0f / 16.0f), c = _mm512_set1_ps(16.0f), z = _mm512_setzero_ps();
        for (int i = 0; i < 8; ++i) {
            const __m512 r = _mm512_max_ps(_mm512_mul_ps(c, tanh16(_mm512_mul_ps(v[i], inv))), z);
            v[i] = _mm512_mul_ps(r, r);
        }
    }
    if (mode & 2) {
        const __m512i iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        for (int len = 1; len < 16; len <<= 1) {
            const __m512i idx = _mm512_xor_si512(iota, _mm512_set1_epi32(len));
            const __mmask16 hi = _mm512_test_epi32_mask(iota, _mm512_set1_epi32(len));
            for (int i = 0; i < 8; ++i) {
                const __m512 p = _mm512_permutexvar_ps(idx, v[i]);
                v[i] = _mm512_mask_sub_ps(_mm512_add_ps(v[i], p), hi, p, v[i]);  // lanes with the bit: partner - self
            }
        }
        for (int d = 1; d < 8; d <<= 1)
            for (int i = 0; i < 8; ++i)
                if (!(i & d)) {
                    const __m512 a = v[i], b = v[i + d];
                    v[i] = _mm512_add_ps(a, b);
                    v[i + d] = _mm512_sub_ps(a, b);
                }
        const __m512 s = _mm512_set1_ps(0.08838834764831845f);
        for (int i = 0; i < 8; ++i) v[i] = _mm512_mul_ps(v[i], s);
    }
    for (int i = 0; i < 8; ++i) _mm512_storeu_ps(h + 16 * i, v[i]);
}

// ---------------- multi-RHS (M tokens through the same expert): decode each weight vector once ----------------
namespace {

template <int M>
void rows_e8p_m(const Tables& T, const uint8_t* base, size_t rowb, int s0, int nsb, int r0, int nrows, const float* const* xs,
                float* const* outs) {
    const __m512 zero = _mm512_setzero_ps();
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + (size_t)(r0 + i) * rowb;
        __m512 acc[M];
        for (int m = 0; m < M; ++m) acc[m] = zero;
        for (int s = s0; s < nsb; ++s) {
            const uint8_t* sb = rowp + (size_t)s * 70;
            const uint8_t* q = sb + 6;
            for (int j = 0; j < 4; ++j) {
                __m512 blk[M];
                for (int m = 0; m < M; ++m) blk[m] = zero;
                for (int u = 0; u < 4; ++u) {
                    const int h = 4 * j + u;
                    const uint32_t v = ld32(q + 4 * h);
                    const __m512 mg = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_load_ps(T.e8p_mag[v & 0xFFu])),
                                                         _mm256_load_ps(T.e8p_mag[(v >> 16) & 0xFFu]), 1);
                    const __m512 w = _mm512_mask_sub_ps(mg, (__mmask16)_pext_u32(v, 0xFF00FF00u), zero, mg);
                    const int off = s * 256 + 16 * h;
                    for (int m = 0; m < M; ++m) blk[m] = _mm512_fmadd_ps(w, _mm512_loadu_ps(xs[m] + off), blk[m]);
                }
                const __m512 sc = _mm512_set1_ps(sb_scale(sb, j));
                for (int m = 0; m < M; ++m) acc[m] = _mm512_fmadd_ps(blk[m], sc, acc[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = (s0 ? outs[m][i] : 0.f) + _mm512_reduce_add_ps(acc[m]);
    }
}

template <int M>
void rows_s3_m(const uint8_t* base, size_t rowb, int s0, int nsb, int r0, int nrows, const float* const* xs, float* const* outs) {
    const __m512i sh2 = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i sh1 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i three = _mm512_set1_epi32(3);
    const __m512 lut = _mm512_setr_ps(-3.5f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 3.5f,
                                      -3.5f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 3.5f);
    const __m512 zero = _mm512_setzero_ps();
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + (size_t)(r0 + i) * rowb;
        __m512 acc[M];
        for (int m = 0; m < M; ++m) acc[m] = zero;
        for (int s = s0; s < nsb; ++s) {
            const uint8_t* sb = rowp + (size_t)s * 102;
            const uint8_t* lo = sb + 6;
            const uint8_t* hi = sb + 70;
            for (int j = 0; j < 4; ++j) {
                __m512 blk[M];
                for (int m = 0; m < M; ++m) blk[m] = zero;
                for (int u = 0; u < 4; ++u) {
                    const int h = 4 * j + u;
                    const __m512i A = _mm512_srlv_epi32(_mm512_set1_epi32((int)ld32(lo + 4 * h)), sh2);
                    const __m512i B = _mm512_srlv_epi32(_mm512_set1_epi32((int)(ld16(hi + 2 * h) << 2)), sh1);
                    const __m512 w = _mm512_permutexvar_ps(_mm512_ternarylogic_epi32(A, B, three, 0xE4), lut);
                    const int off = s * 256 + 16 * h;
                    for (int m = 0; m < M; ++m) blk[m] = _mm512_fmadd_ps(w, _mm512_loadu_ps(xs[m] + off), blk[m]);
                }
                const __m512 sc = _mm512_set1_ps(sb_scale(sb, j));
                for (int m = 0; m < M; ++m) acc[m] = _mm512_fmadd_ps(blk[m], sc, acc[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = (s0 ? outs[m][i] : 0.f) + _mm512_reduce_add_ps(acc[m]);
    }
}

// xps[m]: even/odd de-interleaved copies of the inputs (as in rows_dot_avx512)
template <int M>
void rows_mx_m(const Tables& T, const uint8_t* base, int rows, int K, int b0, int b1, int r0, int nrows, const float* const* xps,
               float* const* outs) {
    const __m512 lut = _mm512_setr_ps(0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
    const size_t rb = (size_t)(K >> 1), sbn = (size_t)(K >> 5);
    const uint8_t* scb = base + (size_t)rows * rb;
    for (int i = 0; i < nrows; ++i) {
        const int r = r0 + i;
        const uint8_t* w = base + (size_t)r * rb;
        const uint8_t* sc = scb + (size_t)r * sbn;
        __m512 acc[M];
        for (int m = 0; m < M; ++m) acc[m] = _mm512_setzero_ps();
        for (int b = b0; b < b1; ++b) {
            const __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(w + 16 * b)));
            const __m512 s = _mm512_set1_ps(T.mx_one[sc[b]]);
            const __m512 wl = _mm512_mul_ps(_mm512_permutexvar_ps(v, lut), s);
            const __m512 wh = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut), s);
            for (int m = 0; m < M; ++m) {
                acc[m] = _mm512_fmadd_ps(wl, _mm512_load_ps(xps[m] + 32 * b), acc[m]);
                acc[m] = _mm512_fmadd_ps(wh, _mm512_load_ps(xps[m] + 32 * b + 16), acc[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = (b0 ? outs[m][i] : 0.f) + _mm512_reduce_add_ps(acc[m]);
    }
}

template <int M>
void rows_m_dispatch(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* const* xs,
                     float* const* outs, float* xp_scratch) {
    if (code == DC_MX) {
        const __m512i ie = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i io = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        const float* xps[M];
        for (int m = 0; m < M; ++m) {
            float* xp = xp_scratch + (size_t)m * K;
            for (int b = 0; b < K; b += 32) {
                const __m512 a = _mm512_loadu_ps(xs[m] + b), c = _mm512_loadu_ps(xs[m] + b + 16);
                _mm512_store_ps(xp + b, _mm512_permutex2var_ps(a, ie, c));
                _mm512_store_ps(xp + b + 16, _mm512_permutex2var_ps(a, io, c));
            }
            xps[m] = xp;
        }
        const int cb = 8 * (6144 / (256 * M) > 0 ? 6144 / (256 * M) : 1), nb = K >> 5;  // ~24 KiB of inputs per K-chunk (L1)
        for (int rr = 0; rr < nrows; rr += 16) {  // 16-row blocks stay in L1/L2 across the K-chunks
            float* o2[M];
            for (int m = 0; m < M; ++m) o2[m] = outs[m] + rr;
            const int nr = nrows - rr < 16 ? nrows - rr : 16;
            for (int b0 = 0; b0 < nb; b0 += cb) rows_mx_m<M>(T, base, rows, K, b0, b0 + cb < nb ? b0 + cb : nb, r0 + rr, nr, xps, o2);
        }
        return;
    }
    const int nsb = K >> 8;
    const size_t rowb = (size_t)nsb * (size_t)sb_bytes(code);
    const int cs = 6144 / (256 * M) > 0 ? 6144 / (256 * M) : 1;  // superblocks per K-chunk: ~24 KiB of inputs stay in L1
    for (int rr = 0; rr < nrows; rr += 16) {
        float* o2[M];
        for (int m = 0; m < M; ++m) o2[m] = outs[m] + rr;
        const int nr = nrows - rr < 16 ? nrows - rr : 16;
        for (int s0 = 0; s0 < nsb; s0 += cs) {
            const int s1 = s0 + cs < nsb ? s0 + cs : nsb;
            if (code == DC_E8P) rows_e8p_m<M>(T, base, rowb, s0, s1, r0 + rr, nr, xs, o2);
            else rows_s3_m<M>(base, rowb, s0, s1, r0 + rr, nr, xs, o2);
        }
    }
}

}  // namespace

void rows_dot_m_avx512(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                       const float* const* xs, int M, float* const* outs) {
    const bool ok = (code == DC_MX && (K & 63) == 0 && K <= 8192) || ((code == DC_E8P || code == DC_S3) && (K & 255) == 0);
    if (!ok) {
        for (int m = 0; m < M; ++m) rows_dot_avx512(T, code, base, rows, K, r0, nrows, xs[m], outs[m]);
        return;
    }
    static thread_local std::vector<float> xp_buf;
    if (xp_buf.size() < (size_t)8 * 8192 + 16) xp_buf.resize((size_t)8 * 8192 + 16);
    float* xp_scratch = (float*)(((uintptr_t)xp_buf.data() + 63) & ~(uintptr_t)63);
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mc = M - m0 < 8 ? M - m0 : 8;
        const float* const* x = xs + m0;
        float* const* o = outs + m0;
        switch (mc) {
            case 1: rows_dot_avx512(T, code, base, rows, K, r0, nrows, x[0], o[0]); break;
            case 2: rows_m_dispatch<2>(T, code, base, rows, K, r0, nrows, x, o, xp_scratch); break;
            case 3: rows_m_dispatch<3>(T, code, base, rows, K, r0, nrows, x, o, xp_scratch); break;
            case 4: rows_m_dispatch<4>(T, code, base, rows, K, r0, nrows, x, o, xp_scratch); break;
            case 5: rows_m_dispatch<5>(T, code, base, rows, K, r0, nrows, x, o, xp_scratch); break;
            case 6: rows_m_dispatch<6>(T, code, base, rows, K, r0, nrows, x, o, xp_scratch); break;
            case 7: rows_m_dispatch<7>(T, code, base, rows, K, r0, nrows, x, o, xp_scratch); break;
            default: rows_m_dispatch<8>(T, code, base, rows, K, r0, nrows, x, o, xp_scratch); break;
        }
    }
}

}  // namespace ncx::cpux
