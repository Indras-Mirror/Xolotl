// ncx_cpu_expert_avx2.cpp - AVX2+FMA+F16C row kernels for the CPU expert path (compiled with -mavx2 -mfma -mf16c,
// called only after a runtime CPU check). Float activations; weights are decoded to float in registers:
//   S2_E8P: 8 weights = one (idx, sign) byte pair -> float magnitude row from a 256x8 table, sign by xor with a
//           256x8 sign-mask table; two rows per pass share the activation loads
//   S3_K:   8 weights = 2 low-bit bytes + 1 high-bit byte -> (q-3.5) from two small float tables, added
//   MXFP4:  32 weights = 16 nibble bytes -> pshufb with the 2x E2M1 int8 LUT (idea from PR #10138 nc_cpu_mxfp4_avx2.cpp)
//           -> int32 -> float, one FMA per 8, block scale 0.5*2^(e-127)
#include "ncx_cpu_expert_impl.hpp"

#include <immintrin.h>

namespace ncx::cpux {

namespace {

inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

inline float sb_scale(const uint8_t* sb, int j) {
    const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(sb[0] | (sb[1] << 8))));
    return D * ((float)sb[2 + j] * (1.0f / 255.0f));
}

// R rows at once (x loaded once per group for all rows); the 16 (idx, sign) bytes of a 64-weight sub-block come in as
// two u64 and are split with shifts instead of 16 byte loads
template <int R>
inline void rows_e8p_r(const Tables& T, const uint8_t* rowp0, size_t rowb, int nsb, const float* x, float* out) {
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        for (int j = 0; j < 4; ++j) {
            uint64_t qw[R][2];
            for (int r = 0; r < R; ++r) std::memcpy(qw[r], rowp0 + (size_t)r * rowb + (size_t)s * 70 + 6 + 16 * j, 16);
            __m256 b[R][2];
            for (int u = 0; u < 8; ++u) {
                const __m256 xv = _mm256_loadu_ps(xs + 64 * j + 8 * u);
                for (int r = 0; r < R; ++r) {
                    const uint32_t pr = (uint32_t)(qw[r][u >> 2] >> (16 * (u & 3)));
                    const __m256 w = _mm256_xor_ps(_mm256_load_ps(T.e8p_mag[pr & 0xFFu]),
                                                   _mm256_castsi256_ps(_mm256_load_si256((const __m256i*)T.sign8[(pr >> 8) & 0xFFu])));
                    if (u < 2) b[r][u] = _mm256_mul_ps(w, xv);
                    else b[r][u & 1] = _mm256_fmadd_ps(w, xv, b[r][u & 1]);
                }
            }
            for (int r = 0; r < R; ++r) {
                const uint8_t* sb = rowp0 + (size_t)r * rowb + (size_t)s * 70;
                acc[r] = _mm256_fmadd_ps(_mm256_add_ps(b[r][0], b[r][1]), _mm256_set1_ps(sb_scale(sb, j)), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

inline float row_s3(const Tables& T, const uint8_t* rowp, int nsb, const float* x) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * 102;
        const uint8_t* lo = sb + 6;
        const uint8_t* hi = sb + 70;
        const float* xs = x + s * 256;
        for (int j = 0; j < 4; ++j) {
            __m256 b[4];
            for (int u = 0; u < 8; ++u) {
                const int g = 8 * j + u;
                const __m256 ql = _mm256_set_m128(_mm_load_ps(T.s3_lo[lo[2 * g + 1]]), _mm_load_ps(T.s3_lo[lo[2 * g]]));
                const __m256 w = _mm256_add_ps(ql, _mm256_load_ps(T.s3_hi[hi[g]]));
                if (u < 4) b[u] = _mm256_mul_ps(w, _mm256_loadu_ps(xs + 8 * g));
                else b[u - 4] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs + 8 * g), b[u - 4]);
            }
            const __m256 blk = _mm256_add_ps(_mm256_add_ps(b[0], b[1]), _mm256_add_ps(b[2], b[3]));
            if (j & 1) acc1 = _mm256_fmadd_ps(blk, _mm256_set1_ps(sb_scale(sb, j)), acc1);
            else acc0 = _mm256_fmadd_ps(blk, _mm256_set1_ps(sb_scale(sb, j)), acc0);
        }
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

inline __m256 mx_blk(const uint8_t* wp, const float* xs, __m128i lut, __m128i m0f) {
    const __m128i raw = _mm_loadu_si128((const __m128i*)wp);
    const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
    const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
    const __m128i e0 = _mm_unpacklo_epi8(lo, hi);  // elements 0..15
    const __m128i e1 = _mm_unpackhi_epi8(lo, hi);  // 16..31
    const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e0));
    const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e0, 8)));
    const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e1));
    const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e1, 8)));
    __m256 a = _mm256_mul_ps(f0, _mm256_loadu_ps(xs));
    __m256 b = _mm256_mul_ps(f1, _mm256_loadu_ps(xs + 8));
    a = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xs + 16), a);
    b = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xs + 24), b);
    return _mm256_add_ps(a, b);
}

inline float row_mx(const Tables& T, const uint8_t* w, const uint8_t* sc, int K, const float* x) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    const int nb = K >> 5;
    for (int b = 0; b < nb; b += 2) {
        acc0 = _mm256_fmadd_ps(mx_blk(w + 16 * b, x + 32 * b, lut, m0f), _mm256_set1_ps(T.mx_half[sc[b]]), acc0);
        acc1 = _mm256_fmadd_ps(mx_blk(w + 16 * (b + 1), x + 32 * (b + 1), lut, m0f), _mm256_set1_ps(T.mx_half[sc[b + 1]]), acc1);
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

}  // namespace

void rows_dot_avx2(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                   float* out) {
    if (code == DC_MX && (K & 63) == 0) {
        const size_t rb = (size_t)(K >> 1), sb = (size_t)(K >> 5);
        const uint8_t* scb = base + (size_t)rows * rb;
        for (int i = 0; i < nrows; ++i) {
            const int r = r0 + i;
            out[i] = row_mx(T, base + (size_t)r * rb, scb + (size_t)r * sb, K, x);
        }
        return;
    }
    if ((code == DC_E8P || code == DC_S3) && (K & 255) == 0) {
        const int nsb = K >> 8;
        const size_t rowb = (size_t)nsb * (size_t)sb_bytes(code);
        if (code == DC_E8P) {
            int i = 0;
            for (; i + 2 <= nrows; i += 2) rows_e8p_r<2>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, x, out + i);
            if (i < nrows) rows_e8p_r<1>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, x, out + i);
            return;
        }
        for (int i = 0; i < nrows; ++i) {
            const uint8_t* rowp = base + (size_t)(r0 + i) * rowb;
            out[i] = row_s3(T, rowp, nsb, x);
        }
        return;
    }
    rows_dot_scalar(T, code, base, rows, K, r0, nrows, x, out);
}

// ---------------- clamped relu^2 + FWHT128 on 16 ymm ----------------
namespace {
// rational tanh approximation (the float coefficients of Eigen's generic_fast_tanh_float), clamp at +-7.9053
inline __m256 tanh8(__m256 x) {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(7.90531110763549805f)), _mm256_set1_ps(-7.90531110763549805f));
    const __m256 x2 = _mm256_mul_ps(x, x);
    __m256 p = _mm256_fmadd_ps(x2, _mm256_set1_ps(-2.76076847742355e-16f), _mm256_set1_ps(2.00018790482477e-13f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-8.60467152213735e-11f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(5.12229709037114e-08f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.48572235717979e-05f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(6.37261928875436e-04f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(4.89352455891786e-03f));
    p = _mm256_mul_ps(p, x);
    __m256 q = _mm256_fmadd_ps(x2, _mm256_set1_ps(1.19825839466702e-06f), _mm256_set1_ps(1.18534705686654e-04f));
    q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(2.26843463243900e-03f));
    q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(4.89352518554385e-03f));
    const __m256 ax = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    const __m256 tiny = _mm256_cmp_ps(ax, _mm256_set1_ps(0.0004f), _CMP_LT_OQ);
    return _mm256_blendv_ps(_mm256_div_ps(p, q), x, tiny);
}
}  // namespace

void post128_avx2(float* h, int mode) {
    __m256 v[16];
    for (int i = 0; i < 16; ++i) v[i] = _mm256_loadu_ps(h + 8 * i);
    if (mode & 1) {
        const __m256 inv = _mm256_set1_ps(1.0f / 16.0f), c = _mm256_set1_ps(16.0f), z = _mm256_setzero_ps();
        for (int i = 0; i < 16; ++i) {
            const __m256 r = _mm256_max_ps(_mm256_mul_ps(c, tanh8(_mm256_mul_ps(v[i], inv))), z);
            v[i] = _mm256_mul_ps(r, r);
        }
    }
    if (mode & 2) {
        const __m256i iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        for (int len = 1; len < 8; len <<= 1) {
            const __m256i idx = _mm256_xor_si256(iota, _mm256_set1_epi32(len));
            const __m256 hi = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(iota, _mm256_set1_epi32(len)), _mm256_set1_epi32(len)));
            for (int i = 0; i < 16; ++i) {
                const __m256 p = _mm256_permutevar8x32_ps(v[i], idx);
                v[i] = _mm256_blendv_ps(_mm256_add_ps(v[i], p), _mm256_sub_ps(p, v[i]), hi);  // lanes with the bit: partner - self
            }
        }
        for (int d = 1; d < 16; d <<= 1)
            for (int i = 0; i < 16; ++i)
                if (!(i & d)) {
                    const __m256 a = v[i], b = v[i + d];
                    v[i] = _mm256_add_ps(a, b);
                    v[i + d] = _mm256_sub_ps(a, b);
                }
        const __m256 s = _mm256_set1_ps(0.08838834764831845f);
        for (int i = 0; i < 16; ++i) v[i] = _mm256_mul_ps(v[i], s);
    }
    for (int i = 0; i < 16; ++i) _mm256_storeu_ps(h + 8 * i, v[i]);
}

// ---------------- multi-RHS (M <= 4 per pass): decode each weight vector once, M FMAs ----------------
namespace {

template <int M>
void rows_e8p_m(const Tables& T, const uint8_t* base, size_t rowb, int s0, int nsb, int r0, int nrows, const float* const* xs,
                float* const* outs) {
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + (size_t)(r0 + i) * rowb;
        __m256 acc[M];
        for (int m = 0; m < M; ++m) acc[m] = _mm256_setzero_ps();
        for (int s = s0; s < nsb; ++s) {
            const uint8_t* sb = rowp + (size_t)s * 70;
            const uint8_t* q = sb + 6;
            for (int j = 0; j < 4; ++j) {
                __m256 blk[M];
                for (int m = 0; m < M; ++m) blk[m] = _mm256_setzero_ps();
                for (int u = 0; u < 8; ++u) {
                    const int g = 8 * j + u;
                    const __m256 w = _mm256_xor_ps(_mm256_load_ps(T.e8p_mag[q[2 * g]]),
                                                   _mm256_castsi256_ps(_mm256_load_si256((const __m256i*)T.sign8[q[2 * g + 1]])));
                    const int off = s * 256 + 8 * g;
                    for (int m = 0; m < M; ++m) blk[m] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[m] + off), blk[m]);
                }
                const __m256 sc = _mm256_set1_ps(sb_scale(sb, j));
                for (int m = 0; m < M; ++m) acc[m] = _mm256_fmadd_ps(blk[m], sc, acc[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = (s0 ? outs[m][i] : 0.f) + hsum8(acc[m]);
    }
}

template <int M>
void rows_s3_m(const Tables& T, const uint8_t* base, size_t rowb, int s0, int nsb, int r0, int nrows, const float* const* xs,
               float* const* outs) {
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + (size_t)(r0 + i) * rowb;
        __m256 acc[M];
        for (int m = 0; m < M; ++m) acc[m] = _mm256_setzero_ps();
        for (int s = s0; s < nsb; ++s) {
            const uint8_t* sb = rowp + (size_t)s * 102;
            const uint8_t* lo = sb + 6;
            const uint8_t* hi = sb + 70;
            for (int j = 0; j < 4; ++j) {
                __m256 blk[M];
                for (int m = 0; m < M; ++m) blk[m] = _mm256_setzero_ps();
                for (int u = 0; u < 8; ++u) {
                    const int g = 8 * j + u;
                    const __m256 ql = _mm256_set_m128(_mm_load_ps(T.s3_lo[lo[2 * g + 1]]), _mm_load_ps(T.s3_lo[lo[2 * g]]));
                    const __m256 w = _mm256_add_ps(ql, _mm256_load_ps(T.s3_hi[hi[g]]));
                    const int off = s * 256 + 8 * g;
                    for (int m = 0; m < M; ++m) blk[m] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[m] + off), blk[m]);
                }
                const __m256 sc = _mm256_set1_ps(sb_scale(sb, j));
                for (int m = 0; m < M; ++m) acc[m] = _mm256_fmadd_ps(blk[m], sc, acc[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = (s0 ? outs[m][i] : 0.f) + hsum8(acc[m]);
    }
}

template <int M>
void rows_mx_m(const Tables& T, const uint8_t* base, int rows, int K, int b0, int b1, int r0, int nrows, const float* const* xs, float* const* outs) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const size_t rb = (size_t)(K >> 1), sbn = (size_t)(K >> 5);
    const uint8_t* scb = base + (size_t)rows * rb;
    for (int i = 0; i < nrows; ++i) {
        const int r = r0 + i;
        const uint8_t* wr = base + (size_t)r * rb;
        const uint8_t* sc = scb + (size_t)r * sbn;
        __m256 acc[M];
        for (int m = 0; m < M; ++m) acc[m] = _mm256_setzero_ps();
        for (int b = b0; b < b1; ++b) {
            const __m128i raw = _mm_loadu_si128((const __m128i*)(wr + 16 * b));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
            const __m128i e0 = _mm_unpacklo_epi8(lo, hi), e1 = _mm_unpackhi_epi8(lo, hi);
            const __m256 s = _mm256_set1_ps(T.mx_half[sc[b]]);
            const __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e0)), s);
            const __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e0, 8))), s);
            const __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e1)), s);
            const __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e1, 8))), s);
            for (int m = 0; m < M; ++m) {
                const float* xb = xs[m] + 32 * b;
                acc[m] = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xb), acc[m]);
                acc[m] = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + 8), acc[m]);
                acc[m] = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xb + 16), acc[m]);
                acc[m] = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb + 24), acc[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = (b0 ? outs[m][i] : 0.f) + hsum8(acc[m]);
    }
}

template <int M>
void rows_m_dispatch(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* const* xs,
                     float* const* outs) {
    if (code == DC_MX) {
        const int cb = 8 * (6144 / (256 * M) > 0 ? 6144 / (256 * M) : 1), nb = K >> 5;
        for (int rr = 0; rr < nrows; rr += 16) {  // 16-row blocks stay in L1/L2 across the K-chunks
            float* o2[M];
            for (int m = 0; m < M; ++m) o2[m] = outs[m] + rr;
            const int nr = nrows - rr < 16 ? nrows - rr : 16;
            for (int b0 = 0; b0 < nb; b0 += cb) rows_mx_m<M>(T, base, rows, K, b0, b0 + cb < nb ? b0 + cb : nb, r0 + rr, nr, xs, o2);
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
            else rows_s3_m<M>(T, base, rowb, s0, s1, r0 + rr, nr, xs, o2);
        }
    }
}

}  // namespace

void rows_dot_m_avx2(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                     const float* const* xs, int M, float* const* outs) {
    const bool ok = (code == DC_MX && (K & 63) == 0) || ((code == DC_E8P || code == DC_S3) && (K & 255) == 0);
    if (!ok) {
        for (int m = 0; m < M; ++m) rows_dot_avx2(T, code, base, rows, K, r0, nrows, xs[m], outs[m]);
        return;
    }
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = M - m0 < 4 ? M - m0 : 4;
        switch (mc) {
            case 1: rows_dot_avx2(T, code, base, rows, K, r0, nrows, xs[m0], outs[m0]); break;
            case 2: rows_m_dispatch<2>(T, code, base, rows, K, r0, nrows, xs + m0, outs + m0); break;
            case 3: rows_m_dispatch<3>(T, code, base, rows, K, r0, nrows, xs + m0, outs + m0); break;
            default: rows_m_dispatch<4>(T, code, base, rows, K, r0, nrows, xs + m0, outs + m0); break;
        }
    }
}

}  // namespace ncx::cpux
