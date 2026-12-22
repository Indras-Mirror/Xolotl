// src/kernels/cpu/exl3_cpu.cpp - see include/xolotl/kernels/cpu/exl3_cpu.hpp: the scalar reference decoder and
// kernel, the activation transform and the run-time ISA choice.  Compiled for the baseline x86-64 (no AVX), so
// everything here runs on any CPU; the AVX2 kernel, which AVX-512 CPUs also run, is in its own translation unit.
//
// THE ARITHMETIC, identical on every ISA so every path gives the same bits (and so does any token-group size):
//   xr      = H (suh * x), in float (hadamard128)
//   per block b of 128 inputs:  d[b] = max|xr| / 32767,  q = round-to-nearest-even(xr * (32767 / max|xr|)) as int16;
//                               a block with max|xr| < 2^-100 (zero, subnormal or tiny) has d[b] = 0 and q = 0
//   I[b][r] = sum over the block's inputs k of (S[k][r] - 510) * q[k]                 exact in int32
//   acc[r]  = fma((float) I[b][r], d[b], acc[r])                                      blocks in order
//   inner_r = fma(acc[r], k_inv, off),  off = (1534 k_inv + k_bias) * sum_b d[b] * sum_k q[k]
//   y       = H (inner) * svh, in float
// The weight is the codebook's affine form before its rounding to fp16 (within 2^-10 of the fp16 value).
#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/cpu/expert_layout.hpp"
#include "xolotl/kernels/cpu/swiglu.hpp"
#include "xolotl/kernels/f16_bits.hpp"
#include "xolotl/log.hpp"
#include "xolotl/platform/compiler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace xolotl::kernels::cpu {
namespace {

constexpr int kRowOf4[4] = {0, 1, 8, 9};

struct Perm {
    uint8_t p[256];
    constexpr Perm() : p() {
        for (int t = 0; t < 32; ++t)
            for (int j = 0; j < 8; ++j)
                p[t * 8 + j] = (uint8_t) (((t % 4) * 2 + kRowOf4[j % 4]) * 16 + t / 4 + 8 * (j / 4));
    }
};
// Slot 8 L + m of a 32-weight group holds the group's step 4 L + m (m < 4) or 16 + 4 L + m - 4: the order
// a 32-to-16-bit pack of two 16-step halves leaves them in.  A group's step s is tile input 2 (s / 8) + {0, 1, 8, 9}[s % 4].
struct Slot {
    uint8_t s[32];
    constexpr Slot() : s() {
        for (int l = 0; l < 4; ++l)
            for (int m = 0; m < 8; ++m) {
                const int step = m < 4 ? 4 * l + m : 16 + 4 * l + m - 4;
                s[8 * l + m] = (uint8_t) (2 * (step / 8) + kRowOf4[step % 4]);
            }
    }
};
constexpr Perm kPermV;
constexpr Slot kSlotV;

uint32_t ld32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;   // x86 is little-endian
}
float f16(const uint8_t* p, int i) {
    uint16_t v;
    std::memcpy(&v, p + 2 * i, 2);
    return f32_from_f16(v);
}

// Each block of 128 values -> H x / sqrt(128), H the Sylvester Hadamard matrix (entry (-1)^popcount(r & c)), as an
// in-place fast transform in natural order with the scale last: the order the AVX2 kernel replicates.
void hadamard128(float* x, int n) {
    const float scale = 1.0f / std::sqrt((float) kExl3Had);
    for (int b0 = 0; b0 < n; b0 += kExl3Had) {
        float* v = x + b0;
        for (int len = 1; len < kExl3Had; len <<= 1)
            for (int i = 0; i < kExl3Had; i += len << 1)
                for (int j = i; j < i + len; ++j) {
                    const float a = v[j], c = v[j + len];
                    v[j] = a + c;
                    v[j + len] = a - c;
                }
        for (int i = 0; i < kExl3Had; ++i) v[i] *= scale;
    }
}


void rows_scalar(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    const int kt_n = n_in / 16;
    const size_t tile = (size_t) 16 * k2;
    uint8_t slot_of[16];
    for (int s = 0; s < 32; ++s) slot_of[kExl3Slot[s]] = (uint8_t) s;
    uint16_t st[256];
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint8_t* wb = w + (size_t) band * kt_n * tile;
        float acc[kExl3MaxTokens][16] = {};
        for (int b = 0; b < kt_n / 8; ++b) {
            int32_t sum[kExl3MaxTokens][16] = {};
            for (int kt = 8 * b; kt < 8 * b + 8; ++kt) {
                exl3_tile_states(wb + (size_t) kt * tile, k2, st);
                for (int s = 0; s < 256; ++s) {
                    const int wv = exl3_bytesum(st[s]) - 510, in = kExl3Perm[s] / 16, o = kExl3Perm[s] % 16;
                    for (int t = 0; t < nt; ++t) sum[t][o] += wv * a[t]->qp[kt][slot_of[in]];
                }
            }
            for (int t = 0; t < nt; ++t)
                for (int o = 0; o < 16; ++o) acc[t][o] = std::fma((float) sum[t][o], a[t]->d[b], acc[t][o]);
        }
        for (int t = 0; t < nt; ++t)
            for (int o = 0; o < 16; ++o) out[t][16 * band + o] = std::fma(acc[t][o], kExl3KInv, a[t]->off);
    }
}

}  // namespace

const uint8_t kExl3Perm[256] = {
#define P4(i) kPermV.p[i], kPermV.p[(i) + 1], kPermV.p[(i) + 2], kPermV.p[(i) + 3]
#define P16(i) P4(i), P4((i) + 4), P4((i) + 8), P4((i) + 12)
#define P64(i) P16(i), P16((i) + 16), P16((i) + 32), P16((i) + 48)
    P64(0), P64(64), P64(128), P64(192)};
#undef P64
#undef P16
#undef P4
const uint8_t kExl3Slot[32] = {
#define S4(i) kSlotV.s[i], kSlotV.s[(i) + 1], kSlotV.s[(i) + 2], kSlotV.s[(i) + 3]
    S4(0), S4(4), S4(8), S4(12), S4(16), S4(20), S4(24), S4(28)};
#undef S4

bool exl3_isa_ok(Exl3Isa isa) {
    if (isa == Exl3Isa::scalar) return true;
    if (isa == Exl3Isa::avx2) return cpu_avx2_ok();
    if (isa == Exl3Isa::avx512) return cpu_avx512_ok();
    if (isa == Exl3Isa::neon) return platform::kArm64;
    return false;
}
Exl3Isa exl3_isa() {
    static const Exl3Isa isa = exl3_isa_ok(Exl3Isa::avx512) ? Exl3Isa::avx512
                             : exl3_isa_ok(Exl3Isa::avx2)   ? Exl3Isa::avx2
                             : exl3_isa_ok(Exl3Isa::neon)   ? Exl3Isa::neon
                                                            : Exl3Isa::scalar;
    return isa;
}
const char* exl3_isa_name(Exl3Isa isa) {
    return isa == Exl3Isa::avx512 ? "avx512" : isa == Exl3Isa::avx2 ? "avx2" : isa == Exl3Isa::neon ? "neon" : "scalar";
}

int exl3_step_end(int k2, int t) noexcept {
    if (k2 % 2 == 0) return (t + 1) * (k2 / 2);
    return ((t + 1) / 2) * k2 + (t % 2 == 0 ? k2 / 2 : 0);
}

void exl3_tile_states(const uint8_t* tile, int k2, uint16_t st[256]) {
    const int nw = 4 * k2;
    for (int t = 0; t < 256; ++t) {
        const int e = exl3_step_end(k2, t), hi = (e - 1) / 32, lo = (hi + nw - 1) % nw;
        const uint64_t v = ((uint64_t) ld32(tile + 4 * lo) << 32) | ld32(tile + 4 * hi);
        st[t] = (uint16_t) (v >> ((hi + 1) * 32 - e));
    }
}

float exl3_mul1_of_sum(int sum) noexcept {
    // the product and the sum are exact in double, so the conversions round once, as the fma does
    const double v = (double) (1024 + sum) * (double) kExl3KInv + (double) kExl3KBias;
    return f32_from_f16(f16_from_f32((float) v));
}

float exl3_mul1_value(uint32_t state) noexcept { return exl3_mul1_of_sum(exl3_bytesum(state & 0xffffu)); }

void exl3_dequant_inner(int type, const uint8_t* w, int n_in, int n_out, float* out) {
    const int k2 = exl3_k2(type), kt_n = n_in / 16;
    const size_t tile = (size_t) 16 * k2;
    uint16_t st[256];
    for (int nt = 0; nt < n_out / 16; ++nt)
        for (int kt = 0; kt < kt_n; ++kt) {
            exl3_tile_states(w + ((size_t) nt * kt_n + kt) * tile, k2, st);
            for (int t = 0; t < 256; ++t)
                out[(size_t) (16 * nt + kExl3Perm[t] % 16) * n_in + 16 * kt + kExl3Perm[t] / 16] = exl3_mul1_value(st[t]);
        }
}

void exl3_prep(Exl3Isa isa, const float* x, const uint8_t* suh_f16, int n, Exl3Act& a) {
    if constexpr (platform::kArm64) {
        if (isa == Exl3Isa::neon) {
            exl3_detail::prep_exl3_neon(x, suh_f16, n, a);
            return;
        }
    }
    if (isa == Exl3Isa::avx2 || isa == Exl3Isa::avx512) {
        exl3_detail::prep_avx2(x, suh_f16, n, a);
        return;
    }
    alignas(64) float v[kExl3MaxN];
    for (int i = 0; i < n; ++i) v[i] = x[i] * f16(suh_f16, i);
    hadamard128(v, n);
    float sum = 0.0f;
    for (int b = 0; b < n / kExl3Had; ++b) {
        const float* vb = v + b * kExl3Had;
        float amax = 0.0f;
        for (int i = 0; i < kExl3Had; ++i) {
            const float m = std::fabs(vb[i]);
            if (m > amax) amax = m;
        }
        const bool live = amax >= kExl3MinAmax;   // else exact zeros (32767 / amax may not be finite)
        const float inv = live ? 32767.0f / amax : 0.0f;
        a.d[b] = live ? amax / 32767.0f : 0.0f;
        int32_t qs = 0;
        for (int kt = 0; kt < 8; ++kt) {
            int16_t q[16];
            for (int i = 0; i < 16; ++i) {
                q[i] = (int16_t) std::lrintf(vb[16 * kt + i] * inv);
                qs += q[i];
            }
            int16_t* qp = a.qp[8 * b + kt];
            for (int s = 0; s < 32; ++s) qp[s] = q[kExl3Slot[s]];
            std::memcpy(a.qi + 16 * (8 * b + kt), q, 32);
        }
        a.qs[b] = qs;
        sum = std::fma((float) qs, a.d[b], sum);
    }
    a.off = sum * kExl3Offset;
}

void stq_prep(Exl3Isa isa, const float* x, const uint8_t* suh_f16, int n, Exl3Act& a) {
    if constexpr (platform::kArm64) {
        if (isa == Exl3Isa::neon) {
            exl3_detail::prep_stq_neon(x, suh_f16, n, a);
            return;
        }
    }
    if (isa == Exl3Isa::avx2 || isa == Exl3Isa::avx512) {
        exl3_detail::prep_stq_avx2(x, suh_f16, n, a);
        return;
    }
    alignas(64) float v[kExl3MaxN];
    for (int i = 0; i < n; ++i) v[i] = x[i] * f16(suh_f16, i);
    hadamard128(v, n);
    for (int b = 0; b < n / kExl3Had; ++b) {
        const float* vb = v + b * kExl3Had;
        float amax = 0.0f;
        for (int i = 0; i < kExl3Had; ++i) {
            const float m = std::fabs(vb[i]);
            if (m > amax) amax = m;
        }
        const bool live = amax >= kExl3MinAmax;
        const float inv = live ? 16384.0f / amax : 0.0f;
        a.d[b] = live ? amax / 16384.0f : 0.0f;
        for (int i = 0; i < kExl3Had; ++i) a.qi[b * kExl3Had + i] = (int16_t) std::lrintf(vb[i] * inv);
    }
}

void exl3_finish(Exl3Isa isa, float* v, const uint8_t* svh_f16, int r0, int r1) {
    if constexpr (platform::kArm64) {
        if (isa == Exl3Isa::neon) {
            exl3_detail::finish_neon(v, svh_f16, r0, r1);
            return;
        }
    }
    if (isa == Exl3Isa::avx2 || isa == Exl3Isa::avx512) {
        exl3_detail::finish_avx2(v, svh_f16, r0, r1);
        return;
    }
    hadamard128(v + r0, r1 - r0);
    for (int r = r0; r < r1; ++r) v[r] *= f16(svh_f16, r);
}

void exl3_rows(Exl3Isa isa, int type, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out,
               int r0, int r1) {
    const int k2 = exl3_k2(type);
    // caller bugs: a type or an ISA this CPU does not have, or a shape the kernels do not take
    if (k2 == 0 || !exl3_isa_ok(isa) || nt > kExl3MaxTokens || n_in > kExl3MaxN || n_in % kExl3Had || (r0 | r1) % 16) {
        xolotl::log::error("xolotl", "exl3_rows: type %d, isa %d, %d tokens, n_in %d, rows [%d, %d) are not supported", type,
                           (int) isa, nt, n_in, r0, r1);
        std::abort();
    }
    if constexpr (platform::kArm64) {
        if (isa == Exl3Isa::neon) {
            exl3_detail::rows_neon(k2, w, n_in, a, nt, out, r0, r1);
            return;
        }
    }
    if (isa == Exl3Isa::avx512) exl3_detail::rows_avx512(k2, w, n_in, a, nt, out, r0, r1);
    else if (isa == Exl3Isa::avx2) exl3_detail::rows_avx2(k2, w, n_in, a, nt, out, r0, r1);
    else rows_scalar(k2, w, n_in, a, nt, out, r0, r1);
}

namespace {

struct Scratch {
    Exl3Act a[kExl3MaxTokens];   // the prepared activations of the matrix being run (gate, then up, then down)
    alignas(64) float v[2][kExl3MaxTokens][kExl3MaxN];
};
Scratch& scratch() {
    thread_local std::unique_ptr<Scratch> s(new Scratch);
    return *s;
}
int up16(int r) { return (r + 15) / 16 * 16; }
int up128(int r) { return (r + kExl3Had - 1) / kExl3Had * kExl3Had; }

// one group of at most kExl3MaxTokens tokens, rows [r0, r1) already rounded
void gu_group(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt, float* const* ff,
              int r0, int r1) {
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const uint8_t* vec = blob + f.bytes - f.tail;
    const uint8_t* suh[2] = {vec, vec + 2 * (ne + nf)};
    const uint8_t* svh[2] = {vec + 2 * ne, vec + 2 * (2 * ne + nf)};
    Scratch& s = scratch();
    for (int m = 0; m < 2; ++m) {
        const Exl3Act* ap[kExl3MaxTokens];
        float* vp[kExl3MaxTokens];
        for (int t = 0; t < nt; ++t) {
            exl3_prep(isa, x[t], suh[m], ne, s.a[t]);
            ap[t] = &s.a[t];
            vp[t] = s.v[m][t];
        }
        exl3_rows(isa, f.gu_type, blob + (m ? f.up_off : 0), ne, ap, nt, vp, r0, r1);
        for (int t = 0; t < nt; ++t) exl3_finish(isa, s.v[m][t], svh[m], r0, r1);
    }
    const SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
    for (int t = 0; t < nt; ++t)
        for (int r = r0; r < r1; ++r) ff[t][r] = swiglu(glu, s.v[0][t][r], s.v[1][t][r]);
}

void relu2_rows(float* v, float c, int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        const float u = v[r] <= 0.f ? 0.f : c * std::tanh(v[r] / c);
        v[r] = u * u;
    }
}

void down_group(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt,
                float* const* out, int r0, int r1) {
    const int nf = (int) f.n_ff;
    const uint8_t* vec = exl3_suh(f, blob, 2);   // suh_d, then svh_d
    Scratch& s = scratch();
    const Exl3Act* ap[kExl3MaxTokens];
    for (int t = 0; t < nt; ++t) {
        exl3_prep(isa, h[t], vec, nf, s.a[t]);
        ap[t] = &s.a[t];
    }
    exl3_rows(isa, f.d_type, blob + f.down_off, nf, ap, nt, out, r0, r1);
    for (int t = 0; t < nt; ++t) exl3_finish(isa, out[t], vec + 2 * nf, r0, r1);
}

}  // namespace

void exl3_gu_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                  float* const* ff, int r0, int r1) {
    r0 = up128(r0);
    r1 = up128(r1);
    if (r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kExl3MaxTokens)   // the scratch holds kExl3MaxTokens tokens
        gu_group(isa, f, blob, x + t0, std::min(nt - t0, kExl3MaxTokens), ff + t0, r0, r1);
}

void exl3_gu_rows_raw(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                      float* const* g_out, float* const* u_out, int r0, int r1) {
    r0 = up16(r0);
    r1 = up16(r1);
    if (r0 >= r1) return;
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const uint8_t* vec = blob + f.bytes - f.tail;
    const uint8_t* suh[2] = {vec, vec + 2 * (ne + nf)};
    Scratch& s = scratch();
    for (int t0 = 0; t0 < nt; t0 += kExl3MaxTokens) {
        const int n = std::min(nt - t0, kExl3MaxTokens);
        for (int m = 0; m < 2; ++m) {
            const Exl3Act* ap[kExl3MaxTokens];
            for (int t = 0; t < n; ++t) {
                exl3_prep(isa, x[t0 + t], suh[m], ne, s.a[t]);
                ap[t] = &s.a[t];
            }
            exl3_rows(isa, f.gu_type, blob + (m ? f.up_off : 0), ne, ap, n, (m ? u_out : g_out) + t0, r0, r1);
        }
    }
}

void exl3_gu_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* g_act,
                          const Exl3Act* const* u_act, int nt, float* const* g_out, float* const* u_out, int r0, int r1) {
    r0 = up16(r0);
    r1 = up16(r1);
    if (r0 >= r1) return;
    const int ne = (int) f.n_embd;
    for (int t0 = 0; t0 < nt; t0 += kExl3MaxTokens) {
        const int n = std::min(nt - t0, kExl3MaxTokens);
        exl3_rows(isa, f.gu_type, blob, ne, g_act + t0, n, g_out + t0, r0, r1);
        exl3_rows(isa, f.gu_type, blob + f.up_off, ne, u_act + t0, n, u_out + t0, r0, r1);
    }
}

void exl3_down_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* d_act, int nt,
                            float* const* out, int r0, int r1) {
    r0 = up128(r0);
    r1 = up128(r1);
    if (r0 >= r1) return;
    const int nf = (int) f.n_ff;
    const uint8_t* svh_d = exl3_suh(f, blob, 2) + 2 * nf;
    for (int t0 = 0; t0 < nt; t0 += kExl3MaxTokens) {
        const int n = std::min(nt - t0, kExl3MaxTokens);
        exl3_rows(isa, f.d_type, blob + f.down_off, nf, d_act + t0, n, out + t0, r0, r1);
        for (int t = 0; t < n; ++t) exl3_finish(isa, out[t0 + t], svh_d, r0, r1);
    }
}

void exl3_gu_finish_swiglu(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt,
                           float* const* g_buf, float* const* u_buf, float* const* ff) {
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const uint8_t* vec = blob + f.bytes - f.tail;
    const uint8_t* svh_g = vec + 2 * ne;
    const uint8_t* svh_u = vec + 2 * (2 * ne + nf);
    const SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
    for (int t = 0; t < nt; ++t) {
        exl3_finish(isa, g_buf[t], svh_g, 0, nf);
        exl3_finish(isa, u_buf[t], svh_u, 0, nf);
        for (int r = 0; r < nf; ++r) ff[t][r] = swiglu(glu, g_buf[t][r], u_buf[t][r]);
    }
}

const uint8_t* exl3_suh(const NativeFmt& f, const uint8_t* blob, int m) noexcept {
    return blob + f.bytes - f.tail + (size_t) (f.relu2_cap > 0.f ? m - 1 : m) * 2 * (size_t) (f.n_embd + f.n_ff);
}

void exl3_gateless_up_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* u_act, int nt,
                              float* const* u_out, int r0, int r1) {
    r0 = up16(r0);
    r1 = up16(r1);
    if (r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kExl3MaxTokens)
        exl3_rows(isa, f.up_type, blob + f.up_off, (int) f.n_embd, u_act + t0, std::min(nt - t0, kExl3MaxTokens), u_out + t0, r0, r1);
}

void exl3_gateless_finish(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt, float* const* ff) {
    const int nf = (int) f.n_ff;
    const uint8_t* svh_u = exl3_suh(f, blob, 1) + 2 * f.n_embd;
    for (int t = 0; t < nt; ++t) {
        exl3_finish(isa, ff[t], svh_u, 0, nf);
        relu2_rows(ff[t], f.relu2_cap, 0, nf);
    }
}

void exl3_gateless_up_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                           float* const* ff, int r0, int r1) {
    r0 = up128(r0);
    r1 = up128(r1);
    if (r0 >= r1) return;
    const uint8_t* suh = exl3_suh(f, blob, 1);
    Scratch& s = scratch();
    for (int t0 = 0; t0 < nt; t0 += kExl3MaxTokens) {
        const int n = std::min(nt - t0, kExl3MaxTokens);
        const Exl3Act* ap[kExl3MaxTokens];
        for (int t = 0; t < n; ++t) {
            exl3_prep(isa, x[t0 + t], suh, (int) f.n_embd, s.a[t]);
            ap[t] = &s.a[t];
        }
        exl3_rows(isa, f.up_type, blob + f.up_off, (int) f.n_embd, ap, n, ff + t0, r0, r1);
        for (int t = 0; t < n; ++t) {
            exl3_finish(isa, ff[t0 + t], suh + 2 * f.n_embd, r0, r1);
            relu2_rows(ff[t0 + t], f.relu2_cap, r0, r1);
        }
    }
}

void exl3_down_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt,
                    float* const* out, int r0, int r1) {
    r0 = up128(r0);
    r1 = up128(r1);
    if (r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kExl3MaxTokens)
        down_group(isa, f, blob, h + t0, std::min(nt - t0, kExl3MaxTokens), out + t0, r0, r1);
}

}  // namespace xolotl::kernels::cpu
