// src/vision/preprocess_avx2.cpp - AVX2 bit-exact separable bicubic resampler (22-bit fixed point).
//
// Compiled with AVX2 flags on x86-64 only; callers probe basalt::platform::cpu_has_avx2() first.
// Produces the exact same uint8 output byte-for-byte as resample_x_scalar and resample_y_scalar.
#include "preprocess_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <vector>

namespace basalt::vision::detail {

namespace {

inline uint8_t clip8_scalar(int32_t v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

inline __m256i combine128(__m128i lo, __m128i hi) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// Transpose 8 source rows over columns [in_lo, in_hi) from interleaved RGB [row][col * 3 + ch]
// into L1-resident column-major [col - in_lo][ch][row 0..7] (24 bytes per column: 8 R, 8 G, 8 B).
// Reads never exceed `iw * 3` bytes on any row.
void transpose_8rows_rgb(const uint8_t* const rows[8], int iw, int in_lo, int in_hi, uint8_t* buf) {
    int c = in_lo;
    // Fast 8x12 byte transpose: 4 columns at a time. Requires c + 4 <= in_hi AND c * 3 + 16 <= iw * 3 (c <= iw - 6).
    const int c_simd_end = std::min(in_hi - 3, iw - 5);
    for (; c < c_simd_end; c += 4) {
        const size_t off = static_cast<size_t>(c) * 3;
        const __m256i m04 = combine128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[0] + off)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[4] + off)));
        const __m256i m15 = combine128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[1] + off)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[5] + off)));
        const __m256i m26 = combine128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[2] + off)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[6] + off)));
        const __m256i m37 = combine128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[3] + off)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[7] + off)));

        const __m256i a0 = _mm256_unpacklo_epi8(m04, m15);
        const __m256i a1 = _mm256_unpackhi_epi8(m04, m15);
        const __m256i a2 = _mm256_unpacklo_epi8(m26, m37);
        const __m256i a3 = _mm256_unpackhi_epi8(m26, m37);

        const __m256i b0 = _mm256_unpacklo_epi16(a0, a2);  // bytes 0..3 of rows 0..3 (lo) and 4..7 (hi)
        const __m256i b1 = _mm256_unpackhi_epi16(a0, a2);  // bytes 4..7
        const __m256i b2 = _mm256_unpacklo_epi16(a1, a3);  // bytes 8..11

        uint8_t* out = buf + static_cast<size_t>(c - in_lo) * 24;
        const __m128i b0_lo = _mm256_castsi256_si128(b0);
        const __m128i b0_hi = _mm256_extracti128_si256(b0, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 0), _mm_unpacklo_epi32(b0_lo, b0_hi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 16), _mm_unpackhi_epi32(b0_lo, b0_hi));

        const __m128i b1_lo = _mm256_castsi256_si128(b1);
        const __m128i b1_hi = _mm256_extracti128_si256(b1, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 32), _mm_unpacklo_epi32(b1_lo, b1_hi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 48), _mm_unpackhi_epi32(b1_lo, b1_hi));

        const __m128i b2_lo = _mm256_castsi256_si128(b2);
        const __m128i b2_hi = _mm256_extracti128_si256(b2, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 64), _mm_unpacklo_epi32(b2_lo, b2_hi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 80), _mm_unpackhi_epi32(b2_lo, b2_hi));
    }

    for (; c < in_hi; ++c) {
        uint8_t* out = buf + static_cast<size_t>(c - in_lo) * 24;
        const size_t off = static_cast<size_t>(c) * 3;
        for (int r = 0; r < 8; ++r) {
            const uint8_t* p = rows[r] + off;
            out[r] = p[0];
            out[8 + r] = p[1];
            out[16 + r] = p[2];
        }
    }
}

// Untranspose [x - x0][ch][row 0..7] back to interleaved RGB rows drows[0..rem-1] for columns [x0, x1).
// Writes 16-byte chunks (12 valid bytes + 4 pad overwritten by x + 4) while x + 4 <= x1 AND x * 3 + 16 <= ow * 3.
void untranspose_8rows_rgb(const uint8_t* obuf, uint8_t* const drows[8], int rem, int x0, int x1, int ow) {
    int x = x0;
    const int x_simd_end = (rem == 8) ? std::min(x1 - 3, ow - 5) : x0;
    const __m128i zero128 = _mm_setzero_si128();
    for (; x < x_simd_end; x += 4) {
        const uint8_t* o = obuf + static_cast<size_t>(x - x0) * 24;
        const __m128i b01 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(o + 0));
        const __m128i b23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(o + 16));
        const __m128i b45 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(o + 32));
        const __m128i b67 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(o + 48));
        const __m128i b89 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(o + 64));
        const __m128i bab = _mm_loadu_si128(reinterpret_cast<const __m128i*>(o + 80));

        const __m128i p0 = _mm_unpacklo_epi8(b01, _mm_srli_si128(b01, 8));
        const __m128i p1 = _mm_unpacklo_epi8(b23, _mm_srli_si128(b23, 8));
        const __m128i p2 = _mm_unpacklo_epi8(b45, _mm_srli_si128(b45, 8));
        const __m128i p3 = _mm_unpacklo_epi8(b67, _mm_srli_si128(b67, 8));
        const __m128i p4 = _mm_unpacklo_epi8(b89, _mm_srli_si128(b89, 8));
        const __m128i p5 = _mm_unpacklo_epi8(bab, _mm_srli_si128(bab, 8));

        const __m128i q0_lo = _mm_unpacklo_epi16(p0, p1);
        const __m128i q0_hi = _mm_unpackhi_epi16(p0, p1);
        const __m128i q1_lo = _mm_unpacklo_epi16(p2, p3);
        const __m128i q1_hi = _mm_unpackhi_epi16(p2, p3);
        const __m128i q2_lo = _mm_unpacklo_epi16(p4, p5);
        const __m128i q2_hi = _mm_unpackhi_epi16(p4, p5);

        const __m128i r01_0 = _mm_unpacklo_epi32(q0_lo, q1_lo);
        const __m128i r23_0 = _mm_unpackhi_epi32(q0_lo, q1_lo);
        const __m128i r45_0 = _mm_unpacklo_epi32(q0_hi, q1_hi);
        const __m128i r67_0 = _mm_unpackhi_epi32(q0_hi, q1_hi);

        const __m128i r01_1 = _mm_unpacklo_epi32(q2_lo, zero128);
        const __m128i r23_1 = _mm_unpackhi_epi32(q2_lo, zero128);
        const __m128i r45_1 = _mm_unpacklo_epi32(q2_hi, zero128);
        const __m128i r67_1 = _mm_unpackhi_epi32(q2_hi, zero128);

        const size_t x3 = static_cast<size_t>(x) * 3;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(drows[0] + x3), _mm_unpacklo_epi64(r01_0, r01_1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(drows[1] + x3), _mm_unpackhi_epi64(r01_0, r01_1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(drows[2] + x3), _mm_unpacklo_epi64(r23_0, r23_1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(drows[3] + x3), _mm_unpackhi_epi64(r23_0, r23_1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(drows[4] + x3), _mm_unpacklo_epi64(r45_0, r45_1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(drows[5] + x3), _mm_unpackhi_epi64(r45_0, r45_1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(drows[6] + x3), _mm_unpacklo_epi64(r67_0, r67_1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(drows[7] + x3), _mm_unpackhi_epi64(r67_0, r67_1));
    }

    for (; x < x1; ++x) {
        const uint8_t* o = obuf + static_cast<size_t>(x - x0) * 24;
        const size_t x3 = static_cast<size_t>(x) * 3;
        for (int r = 0; r < rem; ++r) {
            drows[r][x3] = o[r];
            drows[r][x3 + 1] = o[8 + r];
            drows[r][x3 + 2] = o[16 + r];
        }
    }
}

// Shift four int32 YMM vectors right by kBicubicBits, saturate to uint8 [0, 255], and store 32 contiguous bytes.
// Every lane of (int32 >> 22) lies in [-512, 511], which fits in int16 with zero saturation;
// packus_epi16 then performs exact [0, 255] signed-to-unsigned clamping identical to clip8.
inline void pack32_store(uint8_t* out, __m256i a0, __m256i a1, __m256i a2, __m256i a3, __m256i vperm) {
    const __m256i s0 = _mm256_srai_epi32(a0, kBicubicBits);
    const __m256i s1 = _mm256_srai_epi32(a1, kBicubicBits);
    const __m256i s2 = _mm256_srai_epi32(a2, kBicubicBits);
    const __m256i s3 = _mm256_srai_epi32(a3, kBicubicBits);
    const __m256i p01 = _mm256_packs_epi32(s0, s1);
    const __m256i p23 = _mm256_packs_epi32(s2, s3);
    const __m256i u = _mm256_packus_epi16(p01, p23);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_permutevar8x32_epi32(u, vperm));
}

inline void resample_y_row_two_seg(const uint8_t* base0, int n0, const uint8_t* base1, int n1,
                                   const int32_t* k, uint8_t* dst_row, size_t row,
                                   __m256i vround, __m256i vperm) {
    size_t j = 0;
    // 64 contiguous bytes (one cache line) per inner loop, kept entirely in 8 YMM accumulators.
    for (; j + 64 <= row; j += 64) {
        __m256i a0 = vround, a1 = vround, a2 = vround, a3 = vround;
        __m256i a4 = vround, a5 = vround, a6 = vround, a7 = vround;
        const uint8_t* s = base0 + j;
        for (int i = 0; i < n0; ++i, s += row) {
            const __m256i vk = _mm256_set1_epi32(k[i]);
            a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 0))), vk));
            a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 8))), vk));
            a2 = _mm256_add_epi32(a2, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 16))), vk));
            a3 = _mm256_add_epi32(a3, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 24))), vk));
            a4 = _mm256_add_epi32(a4, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 32))), vk));
            a5 = _mm256_add_epi32(a5, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 40))), vk));
            a6 = _mm256_add_epi32(a6, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 48))), vk));
            a7 = _mm256_add_epi32(a7, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 56))), vk));
        }
        if (n1 > 0) {
            s = base1 + j;
            const int32_t* k1 = k + n0;
            for (int i = 0; i < n1; ++i, s += row) {
                const __m256i vk = _mm256_set1_epi32(k1[i]);
                a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 0))), vk));
                a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 8))), vk));
                a2 = _mm256_add_epi32(a2, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 16))), vk));
                a3 = _mm256_add_epi32(a3, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 24))), vk));
                a4 = _mm256_add_epi32(a4, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 32))), vk));
                a5 = _mm256_add_epi32(a5, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 40))), vk));
                a6 = _mm256_add_epi32(a6, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 48))), vk));
                a7 = _mm256_add_epi32(a7, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 56))), vk));
            }
        }
        pack32_store(dst_row + j, a0, a1, a2, a3, vperm);
        pack32_store(dst_row + j + 32, a4, a5, a6, a7, vperm);
    }

    if (j + 32 <= row) {
        __m256i a0 = vround, a1 = vround, a2 = vround, a3 = vround;
        const uint8_t* s = base0 + j;
        for (int i = 0; i < n0; ++i, s += row) {
            const __m256i vk = _mm256_set1_epi32(k[i]);
            a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 0))), vk));
            a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 8))), vk));
            a2 = _mm256_add_epi32(a2, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 16))), vk));
            a3 = _mm256_add_epi32(a3, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 24))), vk));
        }
        if (n1 > 0) {
            s = base1 + j;
            const int32_t* k1 = k + n0;
            for (int i = 0; i < n1; ++i, s += row) {
                const __m256i vk = _mm256_set1_epi32(k1[i]);
                a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 0))), vk));
                a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 8))), vk));
                a2 = _mm256_add_epi32(a2, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 16))), vk));
                a3 = _mm256_add_epi32(a3, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 24))), vk));
            }
        }
        pack32_store(dst_row + j, a0, a1, a2, a3, vperm);
        j += 32;
    }

    if (j + 16 <= row) {
        __m256i a0 = vround, a1 = vround;
        const uint8_t* s = base0 + j;
        for (int i = 0; i < n0; ++i, s += row) {
            const __m256i vk = _mm256_set1_epi32(k[i]);
            a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 0))), vk));
            a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 8))), vk));
        }
        if (n1 > 0) {
            s = base1 + j;
            const int32_t* k1 = k + n0;
            for (int i = 0; i < n1; ++i, s += row) {
                const __m256i vk = _mm256_set1_epi32(k1[i]);
                a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 0))), vk));
                a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 8))), vk));
            }
        }
        const __m256i s0 = _mm256_srai_epi32(a0, kBicubicBits);
        const __m256i s1 = _mm256_srai_epi32(a1, kBicubicBits);
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(s0, s1), 0xD8);
        const __m128i u16 = _mm_packus_epi16(_mm256_castsi256_si128(p01), _mm256_extracti128_si256(p01, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + j), u16);
        j += 16;
    }

    if (j + 8 <= row) {
        __m256i a0 = vround;
        const uint8_t* s = base0 + j;
        for (int i = 0; i < n0; ++i, s += row) {
            const __m256i vk = _mm256_set1_epi32(k[i]);
            a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s))), vk));
        }
        if (n1 > 0) {
            s = base1 + j;
            const int32_t* k1 = k + n0;
            for (int i = 0; i < n1; ++i, s += row) {
                const __m256i vk = _mm256_set1_epi32(k1[i]);
                a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s))), vk));
            }
        }
        const __m256i s0 = _mm256_srai_epi32(a0, kBicubicBits);
        const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(s0), _mm256_extracti128_si256(s0, 1));
        const __m128i u8 = _mm_packus_epi16(p0, p0);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_row + j), u8);
        j += 8;
    }

    for (; j < row; ++j) {
        int32_t acc = 1 << (kBicubicBits - 1);
        const uint8_t* s = base0 + j;
        for (int i = 0; i < n0; ++i, s += row) acc += static_cast<int32_t>(*s) * k[i];
        if (n1 > 0) {
            s = base1 + j;
            const int32_t* k1 = k + n0;
            for (int i = 0; i < n1; ++i, s += row) acc += static_cast<int32_t>(*s) * k1[i];
        }
        dst_row[j] = clip8_scalar(acc >> kBicubicBits);
    }
}

}  // namespace

void resample_x_avx2(const uint8_t* src, uint8_t* dst, int iw, int ih, int ow, const Taps& t) {
    if (iw <= 0 || ih <= 0 || ow <= 0) return;

    const size_t src_stride = static_cast<size_t>(iw) * 3;
    const size_t dst_stride = static_cast<size_t>(ow) * 3;
    const int* starts = t.start.data();
    const int* counts = t.count.data();
    const int32_t* weights = t.w.data();
    const size_t ksize = static_cast<size_t>(t.ksize);

    // Keep both the transposed input strip (12 KB) and output strip (6 KB) comfortably inside L1D (18 KB total).
    constexpr int kInTile = 512;
    constexpr int kOutTile = 256;
    alignas(32) uint8_t stack_buf[kInTile * 24];
    alignas(32) uint8_t obuf[kOutTile * 24];
    std::vector<uint8_t> heap_buf;

    const __m256i vround = _mm256_set1_epi32(1 << (kBicubicBits - 1));

    for (int y = 0; y < ih; y += 8) {
        const int rem = std::min(8, ih - y);
        const uint8_t* rows[8];
        uint8_t* drows[8];
        rows[0] = src + static_cast<size_t>(y) * src_stride;
        drows[0] = dst + static_cast<size_t>(y) * dst_stride;
        for (int r = 1; r < 8; ++r) {
            rows[r] = (r < rem) ? rows[r - 1] + src_stride : rows[r - 1];
            drows[r] = (r < rem) ? drows[r - 1] + dst_stride : drows[r - 1];
        }

        int x0 = 0;
        while (x0 < ow) {
            const int in_lo = starts[x0];
            int in_hi = starts[x0] + counts[x0];
            int x1 = x0 + 1;
            while (x1 < ow && (x1 - x0) < kOutTile) {
                const int s = starts[x1];
                const int e = s + counts[x1];
                if (s < in_lo || std::max(in_hi, e) - in_lo > kInTile) break;
                if (e > in_hi) in_hi = e;
                ++x1;
            }

            const int span = in_hi - in_lo;
            uint8_t* buf = stack_buf;
            if (span > kInTile) {
                heap_buf.resize(static_cast<size_t>(span) * 24);
                buf = heap_buf.data();
            }
            if (span > 0) transpose_8rows_rgb(rows, iw, in_lo, in_hi, buf);

            for (int x = x0; x < x1; ++x) {
                const int cnt = counts[x];
                const int32_t* k = weights + static_cast<size_t>(x) * ksize;
                const uint8_t* col = buf + static_cast<size_t>(starts[x] - in_lo) * 24;

                __m256i accR = vround;
                __m256i accG = vround;
                __m256i accB = vround;

                int i = 0;
                for (; i + 2 <= cnt; i += 2, col += 48) {
                    const __m256i vk0 = _mm256_set1_epi32(k[i]);
                    accR = _mm256_add_epi32(accR, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 0))), vk0));
                    accG = _mm256_add_epi32(accG, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 8))), vk0));
                    accB = _mm256_add_epi32(accB, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 16))), vk0));

                    const __m256i vk1 = _mm256_set1_epi32(k[i + 1]);
                    accR = _mm256_add_epi32(accR, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 24))), vk1));
                    accG = _mm256_add_epi32(accG, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 32))), vk1));
                    accB = _mm256_add_epi32(accB, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 40))), vk1));
                }
                if (i < cnt) {
                    const __m256i vk0 = _mm256_set1_epi32(k[i]);
                    accR = _mm256_add_epi32(accR, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 0))), vk0));
                    accG = _mm256_add_epi32(accG, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 8))), vk0));
                    accB = _mm256_add_epi32(accB, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 16))), vk0));
                }

                const __m256i sR = _mm256_srai_epi32(accR, kBicubicBits);
                const __m256i sG = _mm256_srai_epi32(accG, kBicubicBits);
                const __m256i sB = _mm256_srai_epi32(accB, kBicubicBits);
                const __m128i r16 = _mm_packs_epi32(_mm256_castsi256_si128(sR), _mm256_extracti128_si256(sR, 1));
                const __m128i g16 = _mm_packs_epi32(_mm256_castsi256_si128(sG), _mm256_extracti128_si256(sG, 1));
                const __m128i b16 = _mm_packs_epi32(_mm256_castsi256_si128(sB), _mm256_extracti128_si256(sB, 1));

                uint8_t* o = obuf + static_cast<size_t>(x - x0) * 24;
                _mm_storeu_si128(reinterpret_cast<__m128i*>(o + 0), _mm_packus_epi16(r16, g16));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(o + 16), _mm_packus_epi16(b16, b16));
            }

            untranspose_8rows_rgb(obuf, drows, rem, x0, x1, ow);
            x0 = x1;
        }
    }
}

void resample_y_row_ring_avx2(const uint8_t* ring, int ring_cap, int start_slot, int cnt,
                              const int32_t* k, uint8_t* dst_row, size_t row_bytes) {
    if (row_bytes == 0) return;
    const __m256i vround = _mm256_set1_epi32(1 << (kBicubicBits - 1));
    const __m256i vperm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const int n0 = std::min(cnt, ring_cap - start_slot);
    const int n1 = cnt - n0;
    resample_y_row_two_seg(ring + static_cast<size_t>(start_slot) * row_bytes, n0,
                           ring, n1, k, dst_row, row_bytes, vround, vperm);
}

void resample_y_avx2(const uint8_t* src, uint8_t* dst, int iw, int oh, const Taps& t) {
    if (iw <= 0 || oh <= 0) return;

    const size_t row = static_cast<size_t>(iw) * 3;
    const __m256i vround = _mm256_set1_epi32(1 << (kBicubicBits - 1));
    const __m256i vperm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    const int* starts = t.start.data();
    const int* counts = t.count.data();
    const int32_t* weights = t.w.data();
    const size_t ksize = static_cast<size_t>(t.ksize);

    for (int y = 0; y < oh; ++y) {
        resample_y_row_two_seg(src + static_cast<size_t>(starts[y]) * row, counts[y],
                               nullptr, 0,
                               weights + static_cast<size_t>(y) * ksize,
                               dst + static_cast<size_t>(y) * row,
                               row, vround, vperm);
    }
}

}  // namespace basalt::vision::detail
