// src/kernels/cpu/native_expert.cpp - native (GGUF-form) experts on the CPU through the extracted ggml dot products.
// See the header.  The activation quantizers and the row dot products here are ggml's (src/kernels/cpu/ggml), so an
// IQ expert computes what llama.cpp's CPU backend computes for it.
#include "xolotl/kernels/cpu/native_expert.hpp"
#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/cpu/expert.hpp"
#include "xolotl/kernels/cpu/iq_avx512.hpp"
#include "xolotl/kernels/cpu/iq_avx2.hpp"
#include "xolotl/kernels/cpu/iq1_avx2.hpp"
#include "xolotl/kernels/cpu/kq_avx2.hpp"
#include "xolotl/kernels/cpu/nvfp4_avx512.hpp"
#include "xolotl/kernels/cpu/nvfp4_avx2.hpp"
#include "xolotl/kernels/cpu/mxfp4_avx512.hpp"
#include "xolotl/kernels/cpu/mxfp4_avx2.hpp"
#include "xolotl/kernels/cpu/mxfp4_neon.hpp"
#include "xolotl/kernels/cpu/expert_layout.hpp"
#include "xolotl/kernels/cpu/swiglu.hpp"
#include "xolotl/platform/compiler.hpp"

#include "xolotl/ggml/ggml.h"

#include <cmath>
#include <algorithm>
#include <cstring>
#include <vector>

namespace xolotl::kernels::cpu {
namespace {

const ggml_type_traits_cpu* traits(int type) { return ggml_get_type_traits_cpu((ggml_type) type); }

SwiGlu glu_of(const NativeFmt& f) { return {f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu}; }

// The gate/up rows through ggml's single-token dot, then the layer's SwiGLU.
void gu_rows_ggml(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                  int r1, float sg, float su) {
    const SwiGlu glu = glu_of(f);
    const ggml_vec_dot_t dot = traits(f.gu_type)->vec_dot, dot_u = traits(f.up_type)->vec_dot;
    const int n = (int) f.n_embd;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * f.gu_row;
        const uint8_t* ur = blob + f.up_off + (size_t) r * f.up_row;
        for (int t = 0; t < nt; ++t) {
            float g = 0.f, u = 0.f;
            dot(n, &g, 0, gr, 0, act[t], 0, 1);
            dot_u(n, &u, 0, ur, 0, act[t], 0, 1);
            if (f.tail) {
                g *= sg;
                u *= su;
            }
            ff[t][r] = swiglu(glu, g, u);
        }
    }
}

// A layer whose gate and up types differ: each half through a multi-token row kernel (`rows`: iq512_rows or
// iq256_rows), then native_gu_rows' SwiGLU expression.  A token's dots are the uniform layers' bits for each type.
template<typename Rows>
void gu_rows_mixed(Rows rows, const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                   int r0, int r1) {
    constexpr int kTile = 64, kTok = 8;
    float ub[kTok][kTile];
    for (int t0 = 0; t0 < nt; t0 += kTok) {
        const int m = nt - t0 < kTok ? nt - t0 : kTok;
        for (int a = r0; a < r1; a += kTile) {
            const int b = a + kTile < r1 ? a + kTile : r1;
            float* up[kTok];
            for (int t = 0; t < m; ++t) up[t] = ub[t];
            rows(f.gu_type, blob, f.gu_row, (int) f.n_embd, act + t0, m, ff + t0, a, b);
            rows(f.up_type, blob + f.up_off + (size_t) a * f.up_row, f.up_row, (int) f.n_embd, act + t0, m, up, 0, b - a);
            for (int t = 0; t < m; ++t)
                for (int r = a; r < b; ++r) {
                    const float g = ff[t0 + t][r], u = ub[t][r - a];
                    ff[t0 + t][r] = (g / (1.f + std::exp(-g))) * u;
                }
        }
    }
}

bool kq256_kquant(int type) noexcept {
    return type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_Q6_K;
}

bool kq256_use_type(int type, int nt, bool avx2, bool avx512, bool avxvnni) noexcept {
    if (!avx2 || nt <= 0) return false;
    if (nt < 2 && (avx512 || !avxvnni)) return false;
    if (kq256_kquant(type)) return true;
    if (type == GGML_TYPE_Q5_1) return !avx512 || nt >= 3;
    if (type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q8_0) return !avx512;
    return false;
}

void gu_rows_kq(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                int r1) {
    if (nt <= 0 || r0 >= r1) return;
    const SwiGlu glu = glu_of(f);
    constexpr int kTile = 64, kTok = 8;
    float ub[kTok][kTile];
    for (int t0 = 0; t0 < nt; t0 += kTok) {
        const int m = nt - t0 < kTok ? nt - t0 : kTok;
        for (int a = r0; a < r1; a += kTile) {
            const int b = a + kTile < r1 ? a + kTile : r1;
            float* up[kTok];
            for (int t = 0; t < m; ++t) up[t] = ub[t];
            kq256_rows(f.gu_type, blob, f.gu_row, (int) f.n_embd, act + t0, m, ff + t0, a, b);
            kq256_rows(f.up_type, blob + f.up_off + (size_t) a * f.up_row, f.up_row, (int) f.n_embd, act + t0, m, up, 0,
                       b - a);
            for (int t = 0; t < m; ++t)
                for (int r = a; r < b; ++r) ff[t0 + t][r] = swiglu(glu, ff[t0 + t][r], ub[t][r - a]);
        }
    }
}

bool iq_any_exact_256_supported(int type) noexcept {
    return iq256_supported(type) || iq1_256_supported(type);
}

void iq_any_exact_256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                           float* const* out, int r0, int r1) {
    if (iq1_256_supported(type)) {
        iq1_256_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
    } else {
        iq_exact_256_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
    }
}

// Bit-exact AVX2 multi-token gate/up for IQ1/IQ2/IQ3/IQ4_XS layers (including mixed pairs and clamped/softcapped/GELU).
void gu_rows_iq_exact_256(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                          int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    const SwiGlu glu = glu_of(f);
    constexpr int kTile = 64, kTok = 8;
    float ub[kTok][kTile];
    for (int t0 = 0; t0 < nt;) {
        const int rem = nt - t0;
        const int m = rem > kTok ? kTok : rem;
        for (int a = r0; a < r1; a += kTile) {
            const int b = a + kTile < r1 ? a + kTile : r1;
            float* up[kTok];
            for (int t = 0; t < m; ++t) up[t] = ub[t];
            iq_any_exact_256_rows(f.gu_type, blob, f.gu_row, (int) f.n_embd, act + t0, m, ff + t0, a, b);
            iq_any_exact_256_rows(f.up_type, blob + f.up_off + (size_t) a * f.up_row, f.up_row, (int) f.n_embd,
                                  act + t0, m, up, 0, b - a);
            for (int t = 0; t < m; ++t)
                for (int r = a; r < b; ++r) ff[t0 + t][r] = swiglu(glu, ff[t0 + t][r], ub[t][r - a]);
        }
        t0 += m;
    }
}

// MXFP8 (type 46) rows: each token's activation is converted once, a weight block decoded once for every token of the
// call (the vec_dot of the table is single-token), and each token's dot is that vec_dot's bits.  `out[t][r]`, r in [r0, r1).
constexpr int kMx8Tok = 8;
struct Mx8Act {
    float* p[kMx8Tok];
    Mx8Act(const void* const* act, int m, int n) {
        thread_local std::vector<float> buf;   // one set per pool worker, grown to the widest row it has met
        const size_t per = (size_t) (n / 128) * GGML_MXFP8_PREP_BLOCK;
        if (buf.size() < (size_t) m * per) buf.resize((size_t) kMx8Tok * per);
        for (int t = 0; t < m; ++t) {
            p[t] = buf.data() + (size_t) t * per;
            ggml_mxfp8_q8_0_prep(n, act[t], p[t]);
        }
    }
};

void mx8_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                 int r1) {
    const SwiGlu glu = glu_of(f);
    const int n = (int) f.n_embd;
    thread_local std::vector<float> ub((size_t) kMx8Tok * (size_t) kNativeMaxFF);
    for (int t0 = 0; t0 < nt; t0 += kMx8Tok) {
        const int m = nt - t0 < kMx8Tok ? nt - t0 : kMx8Tok;
        Mx8Act a(act + t0, m, n);
        float* up[kMx8Tok];
        for (int t = 0; t < m; ++t) up[t] = ub.data() + (size_t) t * kNativeMaxFF;
        ggml_mxfp8_q8_0_rows(n, blob, f.gu_row, a.p, m, ff + t0, r0, r1);
        ggml_mxfp8_q8_0_rows(n, blob + f.up_off, f.up_row, a.p, m, up, r0, r1);
        for (int t = 0; t < m; ++t)
            for (int r = r0; r < r1; ++r) ff[t0 + t][r] = swiglu(glu, ff[t0 + t][r], up[t][r]);
    }
}

void mx8_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out, int r0,
                   int r1) {
    const int n = (int) f.n_ffk;
    for (int t0 = 0; t0 < nt; t0 += kMx8Tok) {
        const int m = nt - t0 < kMx8Tok ? nt - t0 : kMx8Tok;
        Mx8Act a(hq + t0, m, n);
        ggml_mxfp8_q8_0_rows(n, blob + f.down_off, f.d_row, a.p, m, out + t0, r0, r1);
    }
}

}  // namespace

bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err,
                float swiglu_limit, int up_type) {
    if (up_type < 0) up_type = gu_type;
    const bool pair = stq_pair_supported(gu_type) || stq_pair_supported(d_type);
    if (exl3_supported(gu_type) || exl3_supported(d_type) || pair) {
        // one trellis codebook per layer: the mul1 ids and the PAIR1 ids do not mix
        if ((!exl3_supported(gu_type) && !stq_pair_supported(gu_type)) ||
            (!exl3_supported(d_type) && !stq_pair_supported(d_type)) || up_type != gu_type ||
            stq_pair_supported(gu_type) != stq_pair_supported(d_type)) {
            err = "native experts: an EXL3 layer needs EXL3 gate, up and down of one gate/up type";
            return false;
        }
        if (n_embd <= 0 || n_ff <= 0) {
            err = "native experts: EXL3 expert geometry " + std::to_string(n_embd) + " x " + std::to_string(n_ff) +
                  " is empty";
            return false;
        }
        if (n_embd % kExl3Had || n_ff % kExl3Had) {
            err = "native experts: EXL3 expert geometry is not whole 128-value blocks";
            return false;
        }
        if (n_embd > kExl3MaxN || n_ff > kExl3MaxN) {
            err = "native experts: EXL3 experts take at most " + std::to_string(kExl3MaxN) + " inputs per matrix";
            return false;
        }
        f.gu_type = gu_type;
        f.up_type = gu_type;
        f.d_type = d_type;
        f.gu_act = f.d_act = kNativeActF32;
        f.n_embd = n_embd;
        f.n_ff = f.n_ffk = n_ff;
        f.swiglu_limit = swiglu_limit > 0.f ? swiglu_limit : 0.f;
        f.gate_softcap = f.up_softcap = 0.f;
        f.gu_row = pair ? stq_pair_matrix_bytes(gu_type, n_embd, 1) : exl3_matrix_bytes(gu_type, n_embd, 1);
        f.up_row = f.gu_row;
        f.d_row = pair ? stq_pair_matrix_bytes(d_type, n_ff, 1) : exl3_matrix_bytes(d_type, n_ff, 1);
        f.up_off = f.gu_row * (size_t) n_ff;
        f.down_off = 2 * f.up_off;
        f.tail = exl3_vec_bytes(n_embd, n_ff);
        f.bytes = f.down_off + f.d_row * (size_t) n_embd + f.tail;
        f.act_bytes = sizeof(float) * (size_t) n_embd;
        f.h_bytes = sizeof(float) * (size_t) n_ff;
        // the activation has no fixed buffer here (n_embd <= kExl3MaxN above): callers size it by native_act_stride()
        if (f.h_bytes > kNativeHBytes) {
            err = "native experts: activation larger than the pool's buffers";
            return false;
        }
        return true;
    }
    const ggml_type_traits_cpu* tg = traits(gu_type);
    const ggml_type_traits_cpu* tu = traits(up_type);
    const ggml_type_traits_cpu* td = traits(d_type);
    if (tg == nullptr || tg->vec_dot == nullptr || td == nullptr || td->vec_dot == nullptr || tu == nullptr ||
        tu->vec_dot == nullptr) {
        err = "native experts: no CPU dot product for type " +
              std::to_string(!(tg && tg->vec_dot) ? gu_type : !(tu && tu->vec_dot) ? up_type : d_type);
        return false;
    }
    if (tu->vec_dot_type != tg->vec_dot_type || n_embd % ggml_blck_size((ggml_type) up_type) ||
        (up_type != gu_type && (gu_type == GGML_TYPE_NVFP4 || up_type == GGML_TYPE_NVFP4 || gu_type == GGML_TYPE_Q2_0 ||
                               up_type == GGML_TYPE_Q2_0))) {
        // NVFP4 and Q2_0 gate and up matrices must use the same type.
        err = "native experts: gate type " + std::to_string(gu_type) + " and up type " + std::to_string(up_type) +
              " cannot share one layer";
        return false;
    }
    const ggml_type_traits_cpu* ag = traits(tg->vec_dot_type);
    const ggml_type_traits_cpu* ad = traits(td->vec_dot_type);
    if (ag == nullptr || ag->from_float == nullptr || ad == nullptr || ad->from_float == nullptr) {
        err = "native experts: cannot quantize an activation for this layer";
        return false;
    }
    if (n_embd <= 0 || n_ff <= 0) {
        err = "native experts: invalid expert geometry";
        return false;
    }
    if (n_ff > kNativeMaxFF) {
        err = "native experts: intermediate width larger than the pool's buffers";
        return false;
    }
    if ((gu_type == GGML_TYPE_Q2_0 && n_embd > kActMaxWidth) || (d_type == GGML_TYPE_Q2_0 && n_ff > kActMaxWidth)) {
        err = "native experts: Q2_0 row width larger than the pool's buffers";
        return false;
    }
    // an MXFP8 down reads whole 128-value blocks: its rows end in zero columns past n_ff
    const int64_t n_ffk = d_type == GGML_TYPE_MXFP8 ? (n_ff + 127) / 128 * 128 : n_ff;
    if (n_embd % ggml_blck_size((ggml_type) gu_type) || n_ffk % ggml_blck_size((ggml_type) d_type) ||
        n_embd % ggml_blck_size(tg->vec_dot_type) || n_ffk % ggml_blck_size(td->vec_dot_type)) {
        err = "native experts: expert geometry is not whole blocks";
        return false;
    }
    f.gu_type = gu_type;
    f.d_type = d_type;
    f.gu_act = (int) tg->vec_dot_type;
    f.d_act = (int) td->vec_dot_type;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    f.n_ffk = n_ffk;
    f.swiglu_limit = swiglu_limit;
    f.gate_softcap = f.up_softcap = 0.f;
    f.up_type = up_type;
    f.gu_row = ggml_row_size((ggml_type) gu_type, n_embd);
    f.up_row = ggml_row_size((ggml_type) up_type, n_embd);
    f.d_row = ggml_row_size((ggml_type) d_type, n_ffk);
    f.up_off = f.gu_row * (size_t) n_ff;
    f.down_off = f.up_off + f.up_row * (size_t) n_ff;
    f.bytes = f.down_off + f.d_row * (size_t) n_embd;
    if (!native_scales_supported(gu_type, up_type, d_type)) {
        err = "native experts: NVFP4 projections can share an expert with Q8_0 only";
        return false;
    }
    f.tail = native_scale_bytes(gu_type, d_type);
    f.bytes += f.tail;
    f.act_bytes = ggml_row_size(tg->vec_dot_type, n_embd);
    f.h_bytes = ggml_row_size(td->vec_dot_type, n_ffk);
    if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes) {
        err = "native experts: activation larger than the pool's buffers";
        return false;
    }
    return true;
}

void native_fmt_gateless(NativeFmt& f, float cap) {
    f.relu2_cap = cap;
    f.up_off = 0;
    f.down_off = f.up_row * (size_t) f.n_ff;
    if (exl3_supported(f.gu_type)) f.tail = exl3_gateless_vec_bytes(f.n_embd, f.n_ff);   // no gate vectors either
    f.bytes = f.down_off + f.d_row * (size_t) f.n_embd + f.tail;
}

size_t native_act_stride() {
    size_t n = kNativeActBytes;
    for (const NativeFmt& f : expert_layout().fmt) n = std::max(n, f.act_bytes);
    return (n + 63) / 64 * 64;
}

namespace {

void quantize_act(int act_type, const float* x, void* dst, int64_t n) {
    if constexpr (platform::kArm64) {   // every activation format through the NEON build's quantizer
        traits(act_type)->from_float(x, dst, n);
        return;
    }
    static const bool avx512 = cpu_avx512_ok();
    if (act_type == GGML_TYPE_Q8_K) {   // ggml's reference quantizer is scalar
        if (avx512) {
            quantize_q8_K_avx512(x, dst, n);
            return;
        }
        quantize_q8_K_avx2(x, dst, n);   // the engine runs on AVX2 CPUs at least
        return;
    }
    traits(act_type)->from_float(x, dst, n);
}

}  // namespace

void native_quant_act(const NativeFmt& f, const float* x, void* dst) {
    if (f.gu_act == kNativeActF32) {   // EXL3: transformed per expert, inside the row kernels
        std::memcpy(dst, x, f.act_bytes);
        return;
    }
    quantize_act(f.gu_act, x, dst, f.n_embd);
}

void native_quant_h(const NativeFmt& f, const float* h, void* dst) {
    if (f.d_act == kNativeActF32) {
        std::memcpy(dst, h, f.h_bytes);
        return;
    }
    if (f.n_ffk > f.n_ff) {   // the padded columns' zeros
        thread_local std::vector<float> hk;
        hk.assign((size_t) f.n_ffk, 0.f);
        std::memcpy(hk.data(), h, (size_t) f.n_ff * sizeof(float));
        quantize_act(f.d_act, hk.data(), dst, f.n_ffk);
        return;
    }
    quantize_act(f.d_act, h, dst, f.n_ff);
}

void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1) {
    if (f.relu2_cap > 0.f && exl3_supported(f.gu_type)) {
        exl3_gateless_up_rows(exl3_isa(), f, blob, (const float* const*) act, nt, ff, r0, r1);
        return;
    }
    if (f.relu2_cap > 0.f) {   // gateless: the up rows as a down product over n_embd, then the squared ReLU in place
        NativeFmt u = f;
        u.relu2_cap = 0.f;
        u.d_type = f.up_type;
        u.d_act = f.gu_act;
        u.d_row = f.up_row;
        u.down_off = f.up_off;
        u.n_ff = u.n_ffk = f.n_embd;
        u.n_embd = f.n_ff;
        u.tail = 0;
        native_down_rows(u, blob, act, nt, ff, r0, r1);
        const float c = f.relu2_cap;
        for (int t = 0; t < nt; ++t)
            for (int r = r0; r < r1; ++r) {
                // The positive cap preserves the sign. A nonpositive row squares to +0 after ReLU.
                const float x = ff[t][r];
                const float v = x <= 0.f && std::isfinite(c) ? 0.f : c * std::tanh(x / c);
                ff[t][r] = v * v;
            }
        return;
    }
    if (exl3_supported(f.gu_type) || stq_pair_supported(f.gu_type)) {
        if (stq_pair_supported(f.gu_type)) stq_gu_rows(exl3_isa(), f, blob, (const float* const*) act, nt, ff, r0, r1);
        else exl3_gu_rows(exl3_isa(), f, blob, (const float* const*) act, nt, ff, r0, r1);
        return;
    }
    // The multi-token kernels decode the weights once for all tokens; the single-token ggml dot below serves the
    // formats without one.  A token's rows round the same alone as in a group, so greedy output does not depend on
    // the number of drafts in a window.  A format with only an AVX-2 kernel (IQ4_XS) takes it on AVX-2 CPUs
    // only: an AVX-512 CPU keeps the ggml dot for it.
    static const bool avx512 = cpu_avx512_ok();
    static const bool avx2 = cpu_avx2_ok();
    static const bool avxvnni = cpu_avxvnni_ok();
    static const bool cpu512 = avx512;
    // only the NVFP4 rows below take the softcapped SwiGLU: a softcapped layer of another type takes the ggml dot
    const bool soft = f.gate_softcap > 0.f || f.up_softcap > 0.f;
    if (f.up_type != f.gu_type) {   // gate and up of two types: each half on its type's row kernel
        if (f.swiglu_limit <= 0.f && f.tail == 0 && !soft && !f.gelu) {
            if (avx512 && iq512_supported(f.gu_type) && iq512_supported(f.up_type)) {
                gu_rows_mixed(iq512_rows, f, blob, act, nt, ff, r0, r1);
                return;
            }
            if (!cpu512 && avx2 && iq256_supported(f.gu_type) && iq256_supported(f.up_type)) {
                gu_rows_mixed(iq256_rows, f, blob, act, nt, ff, r0, r1);
                return;
            }
        }
        if (!avx512 && avx2 && f.tail == 0 && f.n_embd > 0 && f.n_embd % 256 == 0 &&
            iq_any_exact_256_supported(f.gu_type) && iq_any_exact_256_supported(f.up_type) &&
            (nt >= 2 || (avxvnni && iq1_256_supported(f.gu_type) && iq1_256_supported(f.up_type)))) {
            gu_rows_iq_exact_256(f, blob, act, nt, ff, r0, r1);
            return;
        }
        if (f.tail == 0 && kq256_use_type(f.gu_type, nt, avx2, avx512, avxvnni) &&
            kq256_use_type(f.up_type, nt, avx2, avx512, avxvnni)) {
            gu_rows_kq(f, blob, act, nt, ff, r0, r1);
            return;
        }
        gu_rows_ggml(f, blob, act, nt, ff, r0, r1, 1.f, 1.f);
        return;
    }
    // the multi-token kernels have the plain SwiGLU built in: limited/softcapped/GELU layers take the exact path below
    if (f.swiglu_limit <= 0.f && !soft && !f.gelu && (iq512_supported(f.gu_type) || (!cpu512 && iq256_supported(f.gu_type)))) {
        if (avx512 && iq512_supported(f.gu_type)) {
            iq512_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
        if (avx2 && iq256_supported(f.gu_type)) {
            iq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
    }
    if (!avx512 && avx2 && f.tail == 0 && nt >= 2 && f.n_embd > 0 && f.n_embd % 256 == 0 && iq256_supported(f.gu_type)) {
        gu_rows_iq_exact_256(f, blob, act, nt, ff, r0, r1);
        return;
    }
    if (f.tail == 0 && kq256_use_type(f.gu_type, nt, avx2, avx512, avxvnni)) {
        gu_rows_kq(f, blob, act, nt, ff, r0, r1);
        return;
    }
    if (!avx512 && avx2 && f.tail == 0 && (nt >= 2 || avxvnni) && iq1_256_supported(f.gu_type) && iq1_256_fits((int) f.n_embd)) {
        gu_rows_iq_exact_256(f, blob, act, nt, ff, r0, r1);
        return;
    }
    if (f.gu_type == GGML_TYPE_MXFP8 && f.up_type == GGML_TYPE_MXFP8 && f.n_ff <= kNativeMaxFF) {
        mx8_gu_rows(f, blob, act, nt, ff, r0, r1);
        return;
    }
    const int n = (int) f.n_embd;
    float sg = 1.f, su = 1.f;
    if (f.gu_type == GGML_TYPE_NVFP4) {
        std::memcpy(&sg, blob + f.bytes - f.tail, 4);
        std::memcpy(&su, blob + f.bytes - f.tail + 4, 4);
    }
    // IQ1_S on AVX-512: bitwise equal per token to the ggml dot, the SwiGLU limit included.
    if (avx512 && !soft && !f.gelu && f.gu_type == GGML_TYPE_IQ1_S && iq1s_512_fits(n)) {
        iq1s_512_gu_rows(blob, f.gu_row, f.up_off, n, sg, su, f.tail != 0, f.swiglu_limit, act, nt, ff, r0, r1);
        return;
    }
    const bool exact_gu_nt =
        nt >= 2 || f.gu_type == GGML_TYPE_IQ1_M || f.gu_type == GGML_TYPE_IQ2_XXS || f.gu_type == GGML_TYPE_IQ2_XS;
    if (avx512 && !soft && !f.gelu && iq_exact_512_supported(f.gu_type) && exact_gu_nt && iq1s_512_fits(n)) {
        iq_exact_512_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, n, sg, su, f.tail != 0, f.swiglu_limit, act, nt, ff, r0, r1);
        return;
    }
    // NVFP4 on AVX-512: the multi-token kernel, bitwise equal per token to the ggml dot it replaces (the layer's SwiGLU
    // included).
    if (avx512 && f.gu_type == GGML_TYPE_NVFP4 && nvfp4_512_fits((int) f.n_embd, (int) f.n_ff)) {
        nvfp4_512_gu_rows(blob, f.gu_row, f.up_off, n, sg, su, glu_of(f), act, nt, ff, r0, r1);
        return;
    }
    // The same on AVX2 CPUs, bitwise equal per token to the AVX2 ggml dot.
    if (!avx512 && avx2 && f.gu_type == GGML_TYPE_NVFP4 && nvfp4_256_fits((int) f.n_embd, (int) f.n_ff)) {
        nvfp4_256_gu_rows(blob, f.gu_row, f.up_off, n, sg, su, glu_of(f), act, nt, ff, r0, r1);
        return;
    }
    // MXFP4 multi-token AVX-512 / AVX2 / AVX-VNNI / NEON kernel (bitwise equal per token to ggml_vec_dot_mxfp4_q8_0, incl. SiTU-GLU).
    if (avx512 && f.gu_type == GGML_TYPE_MXFP4 && mxfp4_512_fits((int) f.n_embd, (int) f.n_ff)) {
        mxfp4_512_gu_rows(blob, f.gu_row, f.up_off, n, glu_of(f), act, nt, ff, r0, r1);
        return;
    }
    if (avx2 && f.gu_type == GGML_TYPE_MXFP4 && mxfp4_256_fits((int) f.n_embd, (int) f.n_ff)) {
        mxfp4_256_gu_rows(blob, f.gu_row, f.up_off, n, glu_of(f), act, nt, ff, r0, r1);
        return;
    }
    if constexpr (platform::kArm64) {
        static const bool neon = cpu_neon_ok();
        if (neon && f.gu_type == GGML_TYPE_MXFP4 && mxfp4_neon_fits((int) f.n_embd, (int) f.n_ff)) {
            mxfp4_neon_gu_rows(blob, f.gu_row, f.up_off, n, glu_of(f), act, nt, ff, r0, r1);
            return;
        }
    }
    gu_rows_ggml(f, blob, act, nt, ff, r0, r1, sg, su);
}

void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1) {
    if (exl3_supported(f.d_type) || stq_pair_supported(f.d_type)) {
        if (stq_pair_supported(f.d_type)) stq_down_rows(exl3_isa(), f, blob, (const float* const*) hq, nt, out, r0, r1);
        else exl3_down_rows(exl3_isa(), f, blob, (const float* const*) hq, nt, out, r0, r1);
        return;
    }
    static const bool avx512 = cpu_avx512_ok();
    static const bool avx2 = cpu_avx2_ok();
    static const bool avxvnni = cpu_avxvnni_ok();
    // IQ4_NL down rows: the AVX-2 multi-token kernel decodes the nibbles once per block instead of once per token;
    // the ggml dot is single-token.
    if (avx2 && f.d_type == 20 && iq4nl256_fits((int) f.n_ff)) {   // the same rule as the gate/up rows
        iq4nl256_down_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    if (f.d_type == GGML_TYPE_MXFP8) {
        mx8_down_rows(f, blob, hq, nt, out, r0, r1);
        return;
    }
    const int n = (int) f.n_ff;
    // Multi-token K-quant, Q5_0, Q5_1, and Q8_0 rows amortize weight loads and bit-unpacking across tokens.
    if (f.tail == 0 && kq256_use_type(f.d_type, nt, avx2, avx512, avxvnni)) {
        kq256_rows(f.d_type, blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1);
        return;
    }
    const ggml_vec_dot_t dot = traits(f.d_type)->vec_dot;
    float sd = 1.f;
    if (f.d_type == GGML_TYPE_NVFP4) std::memcpy(&sd, blob + f.bytes - f.tail + 8, 4);
    if (!avx512 && avx2 && !f.tail && (nt >= 2 || avxvnni) && iq1_256_supported(f.d_type) && iq1_256_fits(n)) {
        iq1_256_rows(f.d_type, blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1);
        return;
    }
    if (avx512 && f.d_type == GGML_TYPE_NVFP4 && nvfp4_512_fits((int) f.n_embd, (int) f.n_ff)) {
        nvfp4_512_down_rows(blob + f.down_off, f.d_row, n, sd, hq, nt, out, r0, r1);
        return;
    }
    if (!avx512 && avx2 && f.d_type == GGML_TYPE_NVFP4 && nvfp4_256_fits((int) f.n_embd, (int) f.n_ff)) {
        nvfp4_256_down_rows(blob + f.down_off, f.d_row, n, sd, hq, nt, out, r0, r1);
        return;
    }
    if (avx512 && f.d_type == GGML_TYPE_MXFP4 && mxfp4_512_fits((int) f.n_embd, (int) f.n_ff)) {
        mxfp4_512_down_rows(blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1);
        return;
    }
    if (avx2 && f.d_type == GGML_TYPE_MXFP4 && mxfp4_256_fits((int) f.n_embd, (int) f.n_ff)) {
        mxfp4_256_down_rows(blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1);
        return;
    }
    if constexpr (platform::kArm64) {
        static const bool neon = cpu_neon_ok();
        if (neon && f.d_type == GGML_TYPE_MXFP4 && mxfp4_neon_fits((int) f.n_embd, (int) f.n_ff)) {
            mxfp4_neon_down_rows(blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1);
            return;
        }
    }
    if (avx512 && f.d_type == GGML_TYPE_IQ1_S && !f.tail && iq1s_512_fits(n)) {
        iq1s_512_rows(blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1);
        return;
    }
    // IQ1_M wins at nt == 1 (IQ1_S already took iq1s_512_rows above); the IQ2/IQ3 multi-token kernels only pay off
    // once weight decode is amortized across two or more tokens.
    if (avx512 && !f.tail && iq_exact_512_supported(f.d_type) && (f.d_type == GGML_TYPE_IQ1_M || nt >= 2) &&
        iq1s_512_fits(n)) {
        iq_exact_512_rows(f.d_type, blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1);
        return;
    }
    if (!avx512 && cpu_avx2_ok() && !f.tail && nt >= 2 && iq256_supported(f.d_type) && n > 0 && n % 256 == 0) {
        iq_exact_256_rows(f.d_type, blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1);
        return;
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* dr = blob + f.down_off + (size_t) r * f.d_row;
        for (int t = 0; t < nt; ++t) {
            float s = 0.f;
            dot(n, &s, 0, dr, 0, hq[t], 0, 1);
            out[t][r] = f.tail ? s * sd : s;
        }
    }
}

}  // namespace xolotl::kernels::cpu
