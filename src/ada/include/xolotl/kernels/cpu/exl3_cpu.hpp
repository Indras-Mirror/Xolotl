// include/xolotl/kernels/cpu/exl3_cpu.hpp - EXL3 routed experts (ExLlamaV3's trellis format, mul1 codebook) on the
// CPU: the scalar reference decoder and the decode-and-dot kernels, on AVX2 or plain C++.
//
// A matrix of n_in inputs and n_out outputs is W = diag(suh) H inner H diag(svh): suh / svh fp16 vectors, H the
// normalized Hadamard matrix per block of 128 inputs, inner a trellis (tools/convert/exl3.py has it in numpy). So
// y = (H (inner^T (H (suh * x)))) * svh, and an activation is transformed per expert and per matrix.
// inner is 16 x 16 tiles (16 inputs x 16 outputs), each a tail-biting bit stream of 256 steps of K bits (at K = KA + 0.5
// alternately KA and KA + 1), read as little-endian uint32 words, most significant bit first; step t's state is the 16
// bits that end at its last bit. Step t is input kExl3Perm[t] / 16, output kExl3Perm[t] % 16 of the tile.
// The mul1 codebook maps a state s to fp16(fma(1024 + S, 0x1eee, 0xc931)), S = bytesum(s * 0x83DCD12D mod 2^32).
// Type id kExl3TypeBase + 2 K. An expert blob is [gate | up | down | suh_g svh_g suh_u svh_u suh_d svh_d], each matrix
// output-major: tile (kt, nt) at nt * n_in/16 + kt. The arithmetic is the same on every ISA: see exl3_cpu.cpp.
#pragma once

#include <cstddef>
#include <cstdint>

namespace xolotl::kernels::cpu {

struct NativeFmt;

inline constexpr int kExl3TypeBase = 160;
inline constexpr int kExl3Had = 128;
inline constexpr int kExl3MaxN = 8192;                            ///< widest input
inline constexpr int kExl3MaxTokens = 8;                          ///< largest token group per call
inline constexpr uint32_t kExl3Mul1 = 0x83DCD12Du;
inline constexpr float kExl3KInv = 0.00676727294921875f;          ///< fp16 0x1eee
inline constexpr float kExl3KBias = -10.3828125f;                 ///< fp16 0xc931
inline constexpr float kExl3Offset = -0.0018157958984375f;        ///< 1534 k_inv + k_bias, exact
inline constexpr float kExl3MinAmax = 0x1p-100f;                  ///< a block below it is exact zeros (the GPU's rule)

/// Types kExl3TypeBase + 2 K for K = 1 .. 8 and 1.5 / 2.5 / 3.5.
inline bool exl3_supported(int type) noexcept {
    if (type < kExl3TypeBase + 2 || type > kExl3TypeBase + 16) return false;   // before the subtraction: no overflow
    const int k2 = type - kExl3TypeBase;
    return k2 % 2 == 0 || k2 <= 7;
}
/// The bitrate in half-bit units (2 K); 0 for any other type.
inline int exl3_k2(int type) noexcept { return exl3_supported(type) ? type - kExl3TypeBase : 0; }
/// Bytes of a matrix's trellis.
inline size_t exl3_matrix_bytes(int type, int64_t n_in, int64_t n_out) noexcept {
    return (size_t) (n_in * n_out * exl3_k2(type) / 16);
}
/// Bytes of an expert blob's six fp16 vectors.
inline size_t exl3_vec_bytes(int64_t n_embd, int64_t n_ff) noexcept { return (size_t) (6 * (n_embd + n_ff)); }
/// A gateless expert's blob is [up | down | suh_u svh_u suh_d svh_d]: four vectors.
inline size_t exl3_gateless_vec_bytes(int64_t n_embd, int64_t n_ff) noexcept { return (size_t) (4 * (n_embd + n_ff)); }

enum class Exl3Isa : int { scalar = 0, avx2 = 1, avx512 = 2, neon = 3 };
Exl3Isa exl3_isa();
bool exl3_isa_ok(Exl3Isa isa);
const char* exl3_isa_name(Exl3Isa isa);

/// Step -> tile element (input * 16 + output).
extern const uint8_t kExl3Perm[256];
/// The bit just past step t's last bit.
int exl3_step_end(int k2, int t) noexcept;
/// The 256 states of one tile (8 * k2 uint16).
void exl3_tile_states(const uint8_t* tile, int k2, uint16_t st[256]);
/// bytesum(state * 0x83DCD12D), 0 .. 1020.
inline int exl3_bytesum(uint32_t state) noexcept {
    const uint32_t x = state * kExl3Mul1;
    return (int) ((x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24));
}
/// The fp16 weight of a state whose bytesum is `sum` (0 .. 1020), as ExLlamaV3 computes it.
float exl3_mul1_of_sum(int sum) noexcept;
/// The fp16 weight of a state.
float exl3_mul1_value(uint32_t state) noexcept;
/// The reference: an output-major trellis decoded to its inner matrix, out[r * n_in + k] (row r = output).
void exl3_dequant_inner(int type, const uint8_t* w, int n_in, int n_out, float* out);

/// One activation ready for a matrix: H (suh * x) as int16 with a scale per 128-value block.
struct Exl3Act {
    /// per 16-input tile, the 16 values in the order the kernels' weight pairs meet them (each value twice)
    alignas(64) int16_t qp[kExl3MaxN / 16][32];
    /// the same 16 values in input order (0 .. 15): the PAIR1 codebook's weight is the value itself, so its kernels
    /// meet the inputs one by one instead of through the mul1 slot pairs
    alignas(64) int16_t qi[kExl3MaxN];
    alignas(64) float d[kExl3MaxN / kExl3Had];
    alignas(64) int32_t qs[kExl3MaxN / kExl3Had];   ///< per block, the sum of its int16 values
    float off;
};
/// qp slot -> the tile input it holds.
extern const uint8_t kExl3Slot[32];
void exl3_prep(Exl3Isa isa, const float* x, const uint8_t* suh_f16, int n, Exl3Act& a);
/// STQ PAIR1 activation prep: quantizes H (suh * x) directly to signed 15-bit q15 (`|qi| <= 16384`, `d = amax / 16384`)
/// and skips unused EXL3 `a.qp`/`qs`/`off`. Bit-exact across scalar, AVX2 and NEON.
void stq_prep(Exl3Isa isa, const float* x, const uint8_t* suh_f16, int n, Exl3Act& a);
/// out[t][r] = inner_r . a[t] for rows [r0, r1), both multiples of 16; `w` is the matrix's trellis.
void exl3_rows(Exl3Isa isa, int type, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out,
               int r0, int r1);
/// In place over rows [r0, r1), both multiples of 128: v = H (v) * svh.
void exl3_finish(Exl3Isa isa, float* v, const uint8_t* svh_f16, int r0, int r1);

// ---- STQ-Trellis (PAIR1) -----------------------------------------------------------------------------------------
//
// PAIR1 is the same trellis architecture with two differences: one codeword decodes to a PAIR of weights (the odd
// weight's 16-bit window), and the tiles are stored pair-major, [OT/2][IT][2][n], so an output pair's whole K range
// is one run.  The rate is the halfword count n (even, 24 .. 64) and a type id is kStqPairTypeBase + (n - 24) / 2.
//
// decodePair(cw, row): product = cw * mult (uint32 wrap); w0 = halfSum(product & mask0); w1 = halfSum(rotl(product,
// rot) & mask1); halfSum(h) = f16(f16(h & 0xffff) + f16(h >> 16)), then * 4096 and one more f16 rounding.  The
// constants are Sushi's PAIR1_ROWS (expert_exl3.zig) verbatim; every ISA produces the same fp16 bits.
inline constexpr int kStqPairTypeBase = 192;
inline constexpr int kStqPairMinN = 24;
inline constexpr int kStqPairMaxN = 64;

/// Types kStqPairTypeBase + (n - 24) / 2, n even in 24 .. 64.
inline bool stq_pair_supported(int type) noexcept {
    if (type < kStqPairTypeBase || type > kStqPairTypeBase + (kStqPairMaxN - kStqPairMinN) / 2) return false;
    return true;
}
/// The halfword count n of a PAIR1 type; 0 for any other type.
inline int stq_pair_n(int type) noexcept { return stq_pair_supported(type) ? kStqPairMinN + 2 * (type - kStqPairTypeBase) : 0; }
/// Bytes of a matrix's pair-major trellis: (n_in/16) * (n_out/16) tiles of 2*n bytes = n_in * n_out * n / 128.
inline size_t stq_pair_matrix_bytes(int type, int64_t n_in, int64_t n_out) noexcept {
    return (size_t) (n_in * n_out * stq_pair_n(type) / 128);
}
/// The six fp16 vectors of a PAIR1 blob: the same layout as EXL3's.
inline size_t stq_pair_vec_bytes(int64_t n_embd, int64_t n_ff) noexcept { return exl3_vec_bytes(n_embd, n_ff); }

/// One row of the PAIR1 codebook: the constants of a rate n, scale always 4096.
struct StqPair {
    uint32_t mult;
    uint32_t rot;
    uint32_t mask0, mask1;
};
/// The row of rate n; aborts on an odd or out-of-range rate (a caller bug: the type ids are even by construction).
const StqPair& stq_pair_row(int n);
/// The two fp16 bits of a codeword, as the reference computes them.
void stq_decode_pair(uint16_t codeword, const StqPair& p, uint16_t& w0, uint16_t& w1) noexcept;
/// The 128 codewords of a pair-major tile (the odd weight's window of each pair), tail-biting.
void stq_tile_codewords(const uint8_t* tile, int n, uint16_t cw[128]) noexcept;
/// The reference: a pair-major trellis decoded to its inner matrix, out[r * n_in + k] (row r = output).
void stq_dequant_inner(int type, const uint8_t* w, int n_in, int n_out, float* out);
/// The PAIR1 rows: out[t][r] = inner_r . a[t] for rows [r0, r1), both multiples of 16; `w` is the pair-major trellis.
/// The activation must be prepared by stq_prep (`|qi| <= 16384`, `d = amax / 16384`). Bit-exact across scalar/AVX2/AVX-512/NEON.
void stq_rows(Exl3Isa isa, int type, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out,
              int r0, int r1);
/// Gate, up and SwiGLU of one PAIR1 blob; the same contract as exl3_gu_rows.
void stq_gu_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt, float* const* ff,
                 int r0, int r1);
/// The raw gate/up rows and the SwiGLU finish, as exl3_gu_rows_raw / exl3_gu_finish_swiglu.
void stq_gu_rows_raw(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                     float* const* g_out, float* const* u_out, int r0, int r1);
/// Same as stq_gu_rows_raw / stq_down_rows using caller-prepped Exl3Act arrays (avoids repeating exl3_prep per pool slice).
void stq_gu_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* g_act,
                         const Exl3Act* const* u_act, int nt, float* const* g_out, float* const* u_out, int r0, int r1);
void stq_down_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* d_act, int nt,
                           float* const* out, int r0, int r1);
void stq_gu_finish_swiglu(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt, float* const* g_buf,
                          float* const* u_buf, float* const* ff);
/// out[t][r] = (down h[t])_r over the 128-row blocks that start in [r0, r1); the same contract as exl3_down_rows.
void stq_down_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt,
                   float* const* out, int r0, int r1);

/// Gate, up and SwiGLU of one expert blob: ff[t][r] = silu(g) * u over the 128-row blocks that start in [r0, r1);
/// x[t] is the token's n_embd floats.
void exl3_gu_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                  float* const* ff, int r0, int r1);
/// Raw pre-Hadamard gate and up rows over the 16-row tiles that start in [r0, r1), for finer pool splitting;
/// finish with exl3_gu_finish_swiglu once all tiles of the expert are done.
void exl3_gu_rows_raw(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                      float* const* g_out, float* const* u_out, int r0, int r1);
/// Same as exl3_gu_rows_raw / exl3_down_rows using caller-prepped Exl3Act arrays (avoids repeating exl3_prep per pool slice).
void exl3_gu_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* g_act,
                          const Exl3Act* const* u_act, int nt, float* const* g_out, float* const* u_out, int r0, int r1);
void exl3_down_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* d_act, int nt,
                            float* const* out, int r0, int r1);
void exl3_gu_finish_swiglu(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt,
                           float* const* g_buf, float* const* u_buf, float* const* ff);
/// The suh of matrix `m` (0 gate, 1 up, 2 down) of a blob, its svh right behind it (n_in fp16 values on); a gateless
/// blob has no gate vectors.
const uint8_t* exl3_suh(const NativeFmt& f, const uint8_t* blob, int m) noexcept;
/// A gateless expert's rows [r0, r1) (whole 128-row blocks) of h = relu(c tanh(u / c))^2, c = f.relu2_cap; x[t] is the
/// token's n_embd floats.
void exl3_gateless_up_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                           float* const* ff, int r0, int r1);
/// The same in two steps for the pool: the raw up rows over 16-row tiles from prepared activations, then the whole
/// expert's output transform and activation in place.
void exl3_gateless_up_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* u_act, int nt,
                              float* const* u_out, int r0, int r1);
void exl3_gateless_finish(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt, float* const* ff);
/// out[t][r] = (down h[t])_r over the 128-row blocks that start in [r0, r1); h[t] is the token's n_ff floats.
void exl3_down_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt,
                    float* const* out, int r0, int r1);

namespace exl3_detail {
void rows_avx2(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1);
void rows_avx2_base(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1);
void rows_avx2_vnni(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1);
void rows_avx512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1);
// the same values as the plain C++ in exl3_cpu.cpp
void prep_avx2(const float* x, const uint8_t* suh_f16, int n, Exl3Act& a);
void prep_stq_avx2(const float* x, const uint8_t* suh_f16, int n, Exl3Act& a);
void finish_avx2(float* v, const uint8_t* svh_f16, int r0, int r1);
void prep_stq_neon(const float* x, const uint8_t* suh_f16, int n, Exl3Act& a);
void prep_exl3_neon(const float* x, const uint8_t* suh_f16, int n, Exl3Act& a);
void rows_neon(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1);
void finish_neon(float* v, const uint8_t* svh_f16, int r0, int r1);
// the PAIR1 rows (stq_rows), n the halfword count; the same floats as the scalar kernel
void stq_rows_avx2(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1);
void stq_rows_avx2_vnni(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0,
                        int r1);
void stq_rows_avx512(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1);
void stq_rows_neon(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1);
}  // namespace exl3_detail

}  // namespace xolotl::kernels::cpu
