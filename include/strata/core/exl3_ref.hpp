// include/strata/core/exl3_ref.hpp - host-only (no CUDA) EXL3 reference decoder.
//
// Bit-exact semantics of exllamav3's EXL3 trellis format (MIT, turboderp) as documented in
// exllamav3/exllamav3_ext/quant/{bits_k,codebook,exl3_dq,hadamard_inner}.cuh and the independent NumPy
// reference tests/testlib/trellis.py:
//
//   * one 16x16 tile holds 256 positions in one circular bitstream; position i owns D(i) new bits
//     (D(i) = K, or for half-integer K = KA + 0.5, D(i) = KA + bit(i mod 16) of 0xAAAA) and its codeword
//     is the 16-bit ring window [S(i)-16, S(i)) (S = prefix sum) read MSB first, wrapping modulo R = S(255);
//   * ring bit 0 is the MSB of u32 word 0; the packed tile is 2*(R/32) little-endian uint16 words
//     (u16 2j is the low half of word j) - exactly the on-disk `trellis` tensor;
//   * ring position i = t*8+j holds row-major tile element (r,c) with r = 2*(t%4) + (j&1) + 8*((j>>1)&1),
//     c = t/4 + 8*((j>>2)&1) (the m16n8k16 tensor-core permutation);
//   * codeword -> fp16 weight through 3INST / MCG / mul1 (mul1: dp4a byte sum + fp16 fma), every step rounded
//     exactly like the CUDA half arithmetic (see decode_tile).
//
// The EXL3 linear is W = diag(svh) H (diag(suh) H W_hat) with H the natural Sylvester Hadamard of length 128
// scaled by 1/sqrt(128), applied per 128 block along the input (k) and output (n) dimensions; the forward is
// y = H(W_hat^T H(x*suh)) * svh (see exllamav3/modules/quant/exl3.py:359-369 get_weight_tensor).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::core::exl3 {

enum class Codebook : int { ThreeInst = 0, Mcg = 1, Mul1 = 2 };

/// Bits a ring position advances. K is an integer 1..8 or 1.5 / 2.5 / 3.5 (half-integer is mul1-only).
inline int step_bits(int position, double K) {
    const int ka = (int) K;
    if ((double) ka == K) return ka;
    return ka + (int) ((0xAAAAu >> (position & 15)) & 1u);
}

/// u16 words per tile: 16*K for integer K, 16*KA + 8 for the half-integer rates (exl3.py:74).
inline int tile_u16(double K) {
    const int ka = (int) K;
    return (double) ka == K ? 16 * ka : 16 * ka + 8;
}

/// Decode one packed tile (tile_u16(K) little-endian u16 words) into out[16*16], row-major (out[r*16+c]).
/// Every value is an fp16 codebook entry; the arithmetic matches the CUDA kernels bit for bit.
void decode_tile(const uint16_t* packed, double K, Codebook cb, uint16_t* out_f16);

/// Decode a [k/16][n/16] tile grid into the rotated-basis matrix W_hat, row-major [k*n] fp16
/// (W_hat[tk*16+r][tn*16+c] from tile (tk,tn)).
void decode_matrix(const uint16_t* trellis, int k, int n, double K, Codebook cb, uint16_t* out_f16);

/// Normalized natural-order Sylvester Hadamard of one 128-point block, in place, fp32.
void hadamard128(float* v);

/// Original-basis weights: W = diag(svh) H_n (diag(suh) H_k W_hat), row-major [k*n] fp16.
void reconstruct_full(const uint16_t* trellis, const uint16_t* suh, const uint16_t* svh,
                      int k, int n, double K, Codebook cb, uint16_t* out_f16);

/// y[row] = H(W_hat^T H(x*suh)) * svh in fp32 with fp16 output; x [rows*k] f16, y [rows*n] f16.
void linear_forward(const uint16_t* trellis, const uint16_t* suh, const uint16_t* svh,
                    int k, int n, double K, Codebook cb,
                    const uint16_t* x, int rows, uint16_t* y_f16);

/// f16 helpers, exact (shared with the check tool).
double f16_to_double(uint16_t h);
uint16_t double_to_f16(double v);
uint32_t decode_code(uint32_t window, Codebook cb);

}  // namespace strata::core::exl3
