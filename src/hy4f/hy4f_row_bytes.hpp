// src/hy4f/hy4f_row_bytes.hpp - Hy4 flash GGUF type ids and per-row byte arithmetic.
//
// Vendored from Project Maya (src/hy4f/hy4f.cu:85-127, MIT, see src/hy4f/NOTICE.md) and split into a
// CUDA-free header so the type table can be unit-tested against ggml's ggml_row_size on a CPU-only build
// (tests/hy4f/hy4f_row_bytes_test.cpp).  Xolotl/Hy4-port A1: IQ1_S (19), IQ4_NL (20), IQ4_XS (23) and
// IQ1_M (29) were missing from row_bytes(); an XQ file carries experts in all four and the loader threw
// "hy4f: unsupported tensor type" on the first one it met.
//
// The ids are ggml's own (ggml.h enum ggml_type); the byte sizes are sizeof() the block structs in
// ggml-common.h (QK_K == 256):
//   IQ1_S   block_iq1_s   = half(2) + qs[32] + qh[8]*2              = 50
//   IQ4_NL  block_iq4_nl  = half(2) + qs[16]                        = 18   (block 32)
//   IQ4_XS  block_iq4_xs  = half(2) + scales_h(2) + scales_l[4] + qs[128] = 136
//   IQ1_M   block_iq1_m   = qs[32] + qh[16] + scales[8]             = 56
//
// Xolotl's TQP5/6/7 (147/148/149, the Gyro pair-trellis experts; ggml-common-tq.h, QK_TQP == 128) were also added,
// merged from the conductor's Maya commit b21afac (branch xolotl-s1-pcie-split).  Block = 2 + 8*(K*4) bytes for
// K = 5/6/7 -> 42/50/58; one byte of padding-free scale per lane pair, so the formula is Maya's, kept verbatim.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::hy4f::types {

// Internal device layout, never a GGUF tensor type.  (Hy4 uses it for the router's packed projection.)
inline constexpr int T_ROUTER_PACKED = -2;

enum : int {
    T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q8_0 = 8, T_Q3_K = 11, T_Q4_K = 12, T_Q6_K = 14,
    T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ1_S = 19, T_IQ4_NL = 20, T_IQ3_S = 21,
    T_IQ2_S = 22, T_IQ4_XS = 23, T_IQ1_M = 29, T_BF16 = 30, T_F8 = 43,
    T_F8X = 243,   // xolotl: our GgufFile retags a 1-byte type-43 tensor (F8_E4M3) to strata::kTypeF8E4M3 = 243
    T_TQP5 = 147, T_TQP6 = 148, T_TQP7 = 149,   // Xolotl pair trellis (ggml-common-tq.h, QK_TQP 128)
};

inline std::size_t row_bytes(int type, int64_t n) {
    switch (type) {
    case T_F32: return (std::size_t) n * 4;
    case T_F16:
    case T_BF16: return (std::size_t) n * 2;
    case T_F8:
    case T_F8X: return (std::size_t) n;
    case T_Q4_0: return (std::size_t) n / 32 * 18;
    case T_Q8_0: return (std::size_t) n / 32 * 34;
    case T_Q3_K: return (std::size_t) n / 256 * 110;
    case T_Q4_K: return (std::size_t) n / 256 * 144;
    case T_Q6_K: return (std::size_t) n / 256 * 210;
    case T_IQ2_XXS: return (std::size_t) n / 256 * 66;
    case T_IQ2_XS: return (std::size_t) n / 256 * 74;
    case T_IQ2_S: return (std::size_t) n / 256 * 82;
    case T_IQ3_XXS: return (std::size_t) n / 256 * 98;
    case T_IQ3_S: return (std::size_t) n / 256 * 110;
    case T_IQ1_S: return (std::size_t) n / 256 * 50;
    case T_IQ4_NL: return (std::size_t) n / 32 * 18;
    case T_IQ4_XS: return (std::size_t) n / 256 * 136;
    case T_IQ1_M: return (std::size_t) n / 256 * 56;
    // Xolotl TQP5/6/7 (Maya commit b21afac): 42/50/58 B per 128.  Same expression the conductor's hy4f.cu hunk used.
    case T_TQP5:
    case T_TQP6:
    case T_TQP7: return (std::size_t) n / 128 * (2 + 8 * (type - 142));
    default: throw std::runtime_error("hy4f: unsupported tensor type " + std::to_string(type));
    }
}

inline int block_elems(int type) {
    switch (type) {
    case T_Q4_0:
    case T_Q8_0:
    case T_IQ4_NL: return 32;
    case T_Q3_K:
    case T_Q4_K:
    case T_Q6_K:
    case T_IQ2_XXS:
    case T_IQ2_XS:
    case T_IQ2_S:
    case T_IQ3_XXS:
    case T_IQ3_S:
    case T_IQ1_S:
    case T_IQ4_XS:
    case T_IQ1_M: return 256;
    case T_TQP5:
    case T_TQP6:
    case T_TQP7: return 128;   // Xolotl TQP5/6/7
    default: return 1;
    }
}

}  // namespace strata::hy4f::types
