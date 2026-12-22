// src/kernels/cpu/mxfp4_neon.cpp - Arm64 NEON (+dotprod) multi-token MXFP4 expert rows against Q8_0 activations.
//
// Each quad of block_mxfp4 (128 values = 4 Q8_0 blocks) is decoded ONCE for all NT tokens. Per token and row the
// arithmetic matches ggml_vec_dot_mxfp4_q8_0 in ggml_mxfp4_neon.inc bit-for-bit: same sdot int32 sums per block,
// same vpaddq_s32 fold, same d_y * e8m0_half scale, same vfmaq_f32 accumulator and vaddvq_f32 reduction, and the
// same scalar-block tail when nb % 4 != 0.
#include "basalt/kernels/cpu/mxfp4_neon.hpp"
#include "basalt/platform/compiler.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <bit>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

struct E8M0HalfLut {
    float v[256];
    constexpr E8M0HalfLut() : v{} {
        for (uint32_t x = 0; x < 256; ++x) {
            const uint32_t bits = x < 2 ? (0x00200000u << x) : ((x - 1u) << 23);
            v[x] = std::bit_cast<float>(bits);
        }
    }
};
constexpr E8M0HalfLut kE8m0Lut{};

constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;

inline float h2f(uint16_t h) {
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0);
}

// Pre-unpacked quad of 4 Q8_0 blocks (128 values) per token, interleaved by token for L1 streaming.
struct alignas(16) TokQuad {
    int8_t qs[4][32];
    float d[4];
};

TokQuad* tok_buf() {
    alignas(16) static thread_local TokQuad buf[kMaxT * kMaxN / (4 * QK_MXFP4)];
    return buf;
}

template <int NT>
inline void prep_tokens(const block_q8_0* const* y, int nquads, TokQuad* tb) {
    for (int iq = 0; iq < nquads; ++iq) {
        for (int t = 0; t < NT; ++t) {
            TokQuad& dst = tb[(size_t) iq * NT + t];
            const block_q8_0* src = y[t] + 4 * iq;
            for (int k = 0; k < 4; ++k) {
                std::memcpy(dst.qs[k], src[k].qs, 32);
                dst.d[k] = h2f(src[k].d);
            }
        }
    }
}

template <int R, int NT>
inline void rows_dot(const block_mxfp4* const* w, int nb, const block_q8_0* const* y, const TokQuad* tb,
                     float (*res)[kMaxT]) {
    const int8x16_t values = vld1q_s8(kvalues_mxfp4);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    const int32x4_t zero = vdupq_n_s32(0);
    const int nquads = nb / 4;

    float32x4_t acc[R][NT];
    for (int r = 0; r < R; ++r)
        for (int t = 0; t < NT; ++t) acc[r][t] = vdupq_n_f32(0.0f);

    for (int iq = 0; iq < nquads; ++iq) {
        int8x16_t w0[R][4], w1[R][4];
        float32x4_t sw[R];
        for (int r = 0; r < R; ++r) {
            const block_mxfp4* x = w[r] + 4 * iq;
            float s[4];
            for (int k = 0; k < 4; ++k) {
                const uint8x16_t q4 = vld1q_u8(x[k].qs);
                w0[r][k] = vqtbl1q_s8(values, vandq_u8(q4, m4b));
                w1[r][k] = vqtbl1q_s8(values, vshrq_n_u8(q4, 4));
                s[k] = kE8m0Lut.v[x[k].e];
            }
            sw[r] = vld1q_f32(s);
        }
        const TokQuad* tk = tb + (size_t) iq * NT;
        for (int t = 0; t < NT; ++t) {
            const int8x16_t a00 = vld1q_s8(tk[t].qs[0]), a01 = vld1q_s8(tk[t].qs[0] + 16);
            const int8x16_t a10 = vld1q_s8(tk[t].qs[1]), a11 = vld1q_s8(tk[t].qs[1] + 16);
            const int8x16_t a20 = vld1q_s8(tk[t].qs[2]), a21 = vld1q_s8(tk[t].qs[2] + 16);
            const int8x16_t a30 = vld1q_s8(tk[t].qs[3]), a31 = vld1q_s8(tk[t].qs[3] + 16);
            const float32x4_t dy = vld1q_f32(tk[t].d);
            for (int r = 0; r < R; ++r) {
                const int32x4_t p0 = vdotq_s32(vdotq_s32(zero, w0[r][0], a00), w1[r][0], a01);
                const int32x4_t p1 = vdotq_s32(vdotq_s32(zero, w0[r][1], a10), w1[r][1], a11);
                const int32x4_t p2 = vdotq_s32(vdotq_s32(zero, w0[r][2], a20), w1[r][2], a21);
                const int32x4_t p3 = vdotq_s32(vdotq_s32(zero, w0[r][3], a30), w1[r][3], a31);
                const int32x4_t sumi = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
                acc[r][t] = vfmaq_f32(acc[r][t], vcvtq_f32_s32(sumi), vmulq_f32(dy, sw[r]));
            }
        }
    }

    for (int r = 0; r < R; ++r)
        for (int t = 0; t < NT; ++t) res[r][t] = vaddvq_f32(acc[r][t]);

    for (int ib = 4 * nquads; ib < nb; ++ib) {
        for (int r = 0; r < R; ++r) {
            const uint8x16_t q4 = vld1q_u8(w[r][ib].qs);
            const int8x16_t rw0 = vqtbl1q_s8(values, vandq_u8(q4, m4b));
            const int8x16_t rw1 = vqtbl1q_s8(values, vshrq_n_u8(q4, 4));
            const float sw = kE8m0Lut.v[w[r][ib].e];
            for (int t = 0; t < NT; ++t) {
                const int8x16_t a0 = vld1q_s8(y[t][ib].qs);
                const int8x16_t a1 = vld1q_s8(y[t][ib].qs + 16);
                const int32x4_t p = vdotq_s32(vdotq_s32(zero, rw0, a0), rw1, a1);
                res[r][t] += h2f(y[t][ib].d) * sw * (float) vaddvq_s32(p);
            }
        }
    }
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu, const void* const* act,
             float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_MXFP4;
    TokQuad* tb = tok_buf();
    prep_tokens<NT>(y, nb / 4, tb);
    float res[2][kMaxT];
    for (int r = r0; r < r1; ++r) {
        const block_mxfp4* w[2] = {(const block_mxfp4*) (blob + (size_t) r * gu_row),
                                   (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row)};
        if constexpr (NT <= 2) {
            rows_dot<2, NT>(w, nb, y, tb, res);
        } else {
            rows_dot<1, NT>(&w[0], nb, y, tb, &res[0]);
            rows_dot<1, NT>(&w[1], nb, y, tb, &res[1]);
        }
        for (int t = 0; t < NT; ++t) ff[t][r] = swiglu(glu, res[0][t], res[1][t]);
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_MXFP4;
    TokQuad* tb = tok_buf();
    prep_tokens<NT>(y, nb / 4, tb);
    float res[2][kMaxT];
    int r = r0;
    if constexpr (NT <= 2) {
        for (; r + 2 <= r1; r += 2) {
            const block_mxfp4* w[2] = {(const block_mxfp4*) (w0 + (size_t) r * row_bytes),
                                       (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes)};
            rows_dot<2, NT>(w, nb, y, tb, res);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = res[0][t];
                out[t][r + 1] = res[1][t];
            }
        }
    }
    for (; r < r1; ++r) {
        const block_mxfp4* w[1] = {(const block_mxfp4*) (w0 + (size_t) r * row_bytes)};
        rows_dot<1, NT>(w, nb, y, tb, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[0][t];
    }
}

}  // namespace

bool mxfp4_neon_fits(int n_embd, int n_ff) noexcept {
    return n_embd > 0 && n_ff > 0 && n_embd % QK_MXFP4 == 0 && n_ff % QK_MXFP4 == 0 && n_embd <= kMaxN &&
           n_ff <= kMaxN;
}

void mxfp4_neon_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                        const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows<1>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 5: gu_rows<5>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 6: gu_rows<6>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 7: gu_rows<7>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            default: gu_rows<8>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
        }
    }
}

void mxfp4_neon_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                          int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows<1>(w, row_bytes, n, a, o, r0, r1); break;
            case 2: down_rows<2>(w, row_bytes, n, a, o, r0, r1); break;
            case 3: down_rows<3>(w, row_bytes, n, a, o, r0, r1); break;
            case 4: down_rows<4>(w, row_bytes, n, a, o, r0, r1); break;
            case 5: down_rows<5>(w, row_bytes, n, a, o, r0, r1); break;
            case 6: down_rows<6>(w, row_bytes, n, a, o, r0, r1); break;
            case 7: down_rows<7>(w, row_bytes, n, a, o, r0, r1); break;
            default: down_rows<8>(w, row_bytes, n, a, o, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
