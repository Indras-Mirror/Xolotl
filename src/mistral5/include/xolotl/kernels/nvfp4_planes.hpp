// include/xolotl/kernels/nvfp4_planes.hpp - NVFP4 matrices in planes, the pack's tensor type 45 (NVFP4_PLANES): the layout
// the dense stack's prompt and decode products read (TMA tiles in prompt chunks, 16-byte loads in decode windows). It is
// NInfer / Infernix's block_scale_k16_m128x4 layout minus its FP32 word: the matrix's FP32 scale stays a separate
// multiplier (`<name>.scale`, Linear::scale).
//
// For a matrix of `rows` x `K` (rows a multiple of 128, K a multiple of 64), one buffer:
//   codes   [rows][K / 2] bytes at offset 0: byte b of row r holds E2M1 value 2b in its low nibble and 2b + 1 in its high
//           nibble;
//   scales  rows * K / 16 UE4M3 bytes at offset rows * K / 2 (one per 16 values), byte of (row r, group g = k / 16) at
//           scale_index(r, g, K): 512-byte tiles of 128 rows x 4 groups, tiles row-block major, within a tile
//           (r % 32) * 16 + ((r % 128) / 32) * 4 + g % 4.
// The buffer is as long as ggml's NVFP4 blocks (36 bytes per 64 values), so a matrix converts in place through a copy.
// ggml's block: four UE4M3 scales (sub-blocks of 16), then qs[32] where qs[8s + j] holds value 16s + j in its low nibble
// and 16s + j + 8 in its high nibble; the scale bytes move unchanged.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define XOLOTL_NVFP4P_HD __host__ __device__
#else
#define XOLOTL_NVFP4P_HD
#endif

namespace xolotl::kernels::nvfp4p {

XOLOTL_NVFP4P_HD inline constexpr bool fits(int64_t rows, int64_t K) {
    return rows > 0 && K > 0 && rows % 128 == 0 && K % 64 == 0;
}
XOLOTL_NVFP4P_HD inline constexpr std::size_t scale_offset(int64_t rows, int64_t K) {
    return (std::size_t) rows * (std::size_t) K / 2;
}
XOLOTL_NVFP4P_HD inline constexpr std::size_t bytes(int64_t rows, int64_t K) {
    return (std::size_t) rows * (std::size_t) K / 64 * 36;
}

XOLOTL_NVFP4P_HD inline int64_t scale_index(int64_t row, int64_t group, int64_t K) {
    return ((row / 128) * (K / 64) + group / 4) * 512 + (row & 31) * 16 + ((row & 127) >> 5) * 4 + (group & 3);
}

/// The planes of a matrix of ggml NVFP4 blocks (`blocks`, rows x K) into `planes` (distinct buffers, `bytes` each).
void from_blocks(const void* blocks, int64_t rows, int64_t K, void* planes, void* stream);
/// A Q8_0 matrix (ggml's 34-byte blocks, rows x K) rounded to NVFP4 planes in `planes` (distinct, `bytes` long): a global
/// scale gs = the matrix's largest |value| / (6 * 448) written to *scale (device FP32, the product's multiplier), per 16
/// values the UE4M3 scale of their largest |value| / (6 gs), codes value / (scale gs) rounded to E2M1.  For a block
/// drafter, whose products only shape drafts (every draft is verified exactly).
void from_q8(const void* q8_blocks, int64_t rows, int64_t K, void* planes, float* scale, void* stream);

/// The same from an E4M3 matrix (codes [rows][K]) with an FP32 scale per row (row_scales, device), for the MTP drafter's
/// head, whose products only shape drafts.
void from_f8(const void* codes, const float* row_scales, int64_t rows, int64_t K, void* planes, float* scale, void* stream);

/// A plane matrix's values without its FP32 tensor scale (each code times its UE4M3 scale, exact in bf16) as bf16 rows
/// out[rows][K]: a prompt chunk's transient operand for the BF16 tensor cores (the product applies the tensor scale).
void to_bf16(const void* planes, int64_t rows, int64_t K, uint16_t* out, void* stream);

/// The ggml NVFP4 blocks of a plane matrix, for products that read blocks (distinct buffers, `bytes` each).
void to_blocks(const void* planes, int64_t rows, int64_t K, void* blocks, void* stream);

}  // namespace xolotl::kernels::nvfp4p
