// src/core/exl3_ref.cpp - host-only EXL3 reference decoder, bit-exact against exllamav3.
//
// File:line map into exllamav3 @ 896a4f1 (MIT, turboderp):
//   exllamav3/modules/quant/exl3.py:74-76          K from trellis.shape[-1]/16
//   exllamav3/modules/quant/exl3_lib/quantize.py:107-123  frac_k / trellis_words
//   exllamav3/exllamav3_ext/quant/bits_k.cuh:13-20  K decomposition
//   exllamav3/exllamav3_ext/quant/exl3_dq.cuh:15-50 window bit index
//   exllamav3/exllamav3_ext/quant/exl3_dq.cuh:267-320 half-K alternating widths
//   exllamav3/exllamav3_ext/quant/reconstruct.cu:18-95 tensor-core -> row-major permutation
//   exllamav3/exllamav3_ext/quant/codebook.cuh:69-103 3INST / MCG / mul1
//   exllamav3/exllamav3_ext/quant/hadamard_inner.cuh:19-43 natural Sylvester butterfly
//   exllamav3/exllamav3_ext/quant/hadamard.cu:147 r_scale = 1/sqrt(128)
//   exllamav3/modules/quant/exl3.py:359-369        W = svh * H (suh * H W_hat)
//   tests/testlib/trellis.py                       independent NumPy statement of the same format
//
// No CUDA, no ggml: this is the M1 CPU oracle. Everything that must be bit-exact (the codebook arithmetic and
// the ring unpack) is done in double, which holds the exact intermediate values, and rounded to fp16 once -
// the same single-rounding the CUDA half ops perform (tests/testlib/trellis.py:decode).

#include "strata/core/exl3_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace strata::core::exl3 {
namespace {

inline double f16_to_double_impl(uint16_t h) {
    const int e = (h >> 10) & 0x1F;
    const int m = h & 0x3FF;
    double v;
    if (e == 0) v = std::ldexp((double) m, -24);
    else if (e == 31) v = m ? std::nan("") : INFINITY;
    else v = std::ldexp((double) (1024 + m), e - 25);
    return (h & 0x8000) ? -v : v;
}

inline uint16_t double_to_f16_impl(double v) {
    const uint16_t sign = (v < 0.0) ? 0x8000 : 0;
    if (v == 0.0) return sign;                       // keeps -0
    if (std::isnan(v)) return 0x7E00;
    const double a = std::fabs(v);
    if (a >= 65520.0) return sign | 0x7C00;          // rounds to inf at >= (65504+65536)/2
    if (a < 0x1p-14) {                               // subnormal (or the smallest normal on carry)
        const long long q = std::llrint(std::ldexp(a, 24));
        if (q >= 1024) return sign | 0x0400;
        return (uint16_t) (sign | (uint16_t) q);
    }
    int e;
    const double m = std::frexp(a, &e);              // a = m*2^e, m in [0.5,1)
    long long q = std::llrint(std::ldexp(m, 11));    // 11-bit significand, RNE
    if (q == 2048) { q = 1024; ++e; }
    const int exp16 = e - 1 + 15;
    if (exp16 >= 31) return sign | 0x7C00;
    return (uint16_t) (sign | ((exp16 & 31) << 10) | (uint16_t) (q - 1024));
}

// One circular tile bitstream (see header comment). words = tile_u16(K)/2 u32 words.
class Stream {
public:
    Stream(const uint16_t* p, int words) : p_(p), words_(words), bits_(words * 32) {}

    uint32_t word(int i) const {
        i %= words_;
        return (uint32_t) p_[2 * i] | ((uint32_t) p_[2 * i + 1] << 16);
    }
    // Ring bit b (MSB first within each u32), b already taken modulo bits_.
    uint32_t bit(int b) const { return (word(b >> 5) >> (31 - (b & 31))) & 1u; }

    // 16-bit codeword of ring position i: bits [S(i)-16, S(i)) MSB first (MSB = earliest ring bit).
    uint32_t window(int end) const {
        int b = (end - 16) % bits_;                  // end >= 16 for K >= 1 except S(0)-16 = K-16 < 0
        if (b < 0) b += bits_;
        uint32_t code = 0;
        for (int i = 0; i < 16; ++i) {
            code = (code << 1) | bit(b);
            if (++b == bits_) b = 0;
        }
        return code;
    }

private:
    const uint16_t* p_;
    int words_;
    int bits_;
};

// prefix-sum of D(i), 256 entries, computed from the same rule as quantize.py:107-123
void ring_ends(double K, int ends[256]) {
    int s = 0;
    for (int i = 0; i < 256; ++i) {
        s += step_bits(i, K);
        ends[i] = s;
    }
}

// Row-major tile element index (r*16+c) held by ring position i (reconstruct.cu:66-77; trellis.py:tile_perm).
inline int tile_perm(int i) {
    const int t = i >> 3, j = i & 7;
    const int r = 2 * (t & 3) + (j & 1) + ((j & 2) ? 8 : 0);
    const int c = (t >> 2) + ((j & 4) ? 8 : 0);
    return r * 16 + c;
}

void decode_tile_impl(const uint16_t* packed, double K, Codebook cb, int ends[256], uint16_t* out_f16) {
    const Stream s(packed, tile_u16(K) / 2);
    for (int i = 0; i < 256; ++i) out_f16[tile_perm(i)] = (uint16_t) decode_code(s.window(ends[i]), cb);
}

}  // namespace

double f16_to_double(uint16_t h) { return f16_to_double_impl(h); }
uint16_t double_to_f16(double v) { return double_to_f16_impl(v); }

uint32_t decode_code(uint32_t w, Codebook cb) {
    double value;
    if (cb == Codebook::ThreeInst) {
        // codebook.cuh:70-79
        w = w * 89226354u + 64248484u;
        w = (w & 0x8FFF8FFFu) ^ 0x3B603B60u;
        value = f16_to_double_impl((uint16_t) (w & 0xFFFF)) + f16_to_double_impl((uint16_t) (w >> 16));
    } else if (cb == Codebook::Mcg) {
        // codebook.cuh:80-88
        w = w * 0xCBAC1FEDu;
        w = (w & 0x8FFF8FFFu) ^ 0x3B603B60u;
        value = f16_to_double_impl((uint16_t) (w & 0xFFFF)) + f16_to_double_impl((uint16_t) (w >> 16));
    } else {
        // codebook.cuh:89-102: dp4a(x,0x01010101,0x6400) -> half bits, one fp16 fma with 0x1eee / 0xc931
        w = w * 0x83DCD12Du;
        const uint32_t bsum = (w & 0xFFu) + ((w >> 8) & 0xFFu) + ((w >> 16) & 0xFFu) + ((w >> 24) & 0xFFu);
        const double h = f16_to_double_impl((uint16_t) (0x6400u + bsum));   // 1024..2044, exact
        const double k_inv = f16_to_double_impl(0x1EEEu);                   // ~0.00677 = 1/147.7
        const double k_bias = f16_to_double_impl(0xC931u);                  // ~-10.39
        value = h * k_inv + k_bias;                                         // exact in double, one fp16 rounding
    }
    return double_to_f16_impl(value);
}

void decode_tile(const uint16_t* packed, double K, Codebook cb, uint16_t* out_f16) {
    int ends[256];
    ring_ends(K, ends);
    decode_tile_impl(packed, K, cb, ends, out_f16);
}

void decode_matrix(const uint16_t* trellis, int k, int n, double K, Codebook cb, uint16_t* out_f16) {
    int ends[256];
    ring_ends(K, ends);
    const int tw = tile_u16(K);
    const int tks = k / 16, tns = n / 16;
    std::vector<uint16_t> tile(256);
    for (int tk = 0; tk < tks; ++tk)
        for (int tn = 0; tn < tns; ++tn) {
            decode_tile_impl(trellis + ((size_t) tk * tns + tn) * tw, K, cb, ends, tile.data());
            for (int r = 0; r < 16; ++r)
                std::memcpy(out_f16 + (size_t) (tk * 16 + r) * n + tn * 16, tile.data() + r * 16, 16 * sizeof(uint16_t));
        }
}

void hadamard128(float* v) {
    // Natural Sylvester butterfly (hadamard_inner.cuh:19-43 computes the same 128-point transform in fp32).
    for (int step = 1; step < 128; step <<= 1)
        for (int i = 0; i < 128; i += 2 * step)
            for (int j = 0; j < step; ++j) {
                const float a = v[i + j], b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
    const float r = 1.0f / std::sqrt(128.0f);        // hadamard.cu:147 (0.088388347648f)
    for (int i = 0; i < 128; ++i) v[i] *= r;
}

void reconstruct_full(const uint16_t* trellis, const uint16_t* suh, const uint16_t* svh,
                      int k, int n, double K, Codebook cb, uint16_t* out_f16) {
    std::vector<uint16_t> what((size_t) k * n);
    decode_matrix(trellis, k, n, K, cb, what.data());

    std::vector<float> a((size_t) k * n);
    for (size_t i = 0; i < a.size(); ++i) a[i] = (float) f16_to_double(what[i]);

    // exl3.py:363-367: H_k, then *suh, then H_n, then *svh.
    for (int kb = 0; kb < k; kb += 128)
        for (int c = 0; c < n; ++c) {
            float blk[128];
            for (int i = 0; i < 128; ++i) blk[i] = a[(size_t) (kb + i) * n + c];
            hadamard128(blk);
            for (int i = 0; i < 128; ++i) blk[i] *= (float) f16_to_double(suh[kb + i]);
            for (int i = 0; i < 128; ++i) a[(size_t) (kb + i) * n + c] = blk[i];
        }
    for (int nb = 0; nb < n; nb += 128)
        for (int r = 0; r < k; ++r) {
            float* row = a.data() + (size_t) r * n + nb;
            hadamard128(row);
            for (int i = 0; i < 128; ++i) row[i] *= (float) f16_to_double(svh[nb + i]);
        }
    for (size_t i = 0; i < a.size(); ++i) out_f16[i] = double_to_f16_impl(a[i]);
}

void linear_forward(const uint16_t* trellis, const uint16_t* suh, const uint16_t* svh,
                    int k, int n, double K, Codebook cb,
                    const uint16_t* x, int rows, uint16_t* y_f16) {
    std::vector<uint16_t> what((size_t) k * n);
    decode_matrix(trellis, k, n, K, cb, what.data());
    std::vector<float> w((size_t) k * n);
    for (size_t i = 0; i < w.size(); ++i) w[i] = (float) f16_to_double(what[i]);

    std::vector<float> xr((size_t) k), z((size_t) n);
    for (int row = 0; row < rows; ++row) {
        const uint16_t* xrow = x + (size_t) row * k;
        for (int kb = 0; kb < k; kb += 128) {
            for (int i = 0; i < 128; ++i)
                xr[kb + i] = (float) (f16_to_double(xrow[kb + i]) * f16_to_double(suh[kb + i]));
            hadamard128(&xr[kb]);
        }
        std::fill(z.begin(), z.end(), 0.0f);
        for (int kb = 0; kb < k; ++kb) {
            const float xv = xr[kb];
            const float* wr = w.data() + (size_t) kb * n;
            for (int c = 0; c < n; ++c) z[c] += xv * wr[c];
        }
        for (int nb = 0; nb < n; nb += 128) {
            hadamard128(&z[nb]);
            for (int i = 0; i < 128; ++i)
                y_f16[(size_t) row * n + nb + i] = double_to_f16_impl(z[nb + i] * f16_to_double(svh[nb + i]));
        }
    }
}

}  // namespace strata::core::exl3
