// include/basalt/kernels/head_topk.hpp - a draft block's candidates: the 16 likeliest rows of a row-scaled int8 head (the
// pack's head_i8 rows, held as bit planes: kernels/i8p.cuh, then FP32 row scales) for each column of BF16 activations,
// without the logits: producer blocks of 64 rows score a tile of columns on BF16 tensor cores (the codes widened exactly)
// and keep each column's best 16 as score/id keys, merged in rounds of 32 groups.
//
// Adapted from NInfer (Neroued and contributors), Apache-2.0: its fused linear top-k (src/ops/linear/topk/fp8/kernel/mma.cuh,
// merge.cu) on its FP8 row-scaled head. See THIRD_PARTY_LICENSES.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::head_topk {

constexpr int kHidden = 2048, kTop = 16;

/// The device scratch of calls of up to `max_columns` columns over `rows` head rows.
size_t scratch_bytes(int64_t rows, int max_columns);

/// For column c < columns: source row r(c) = (c / per) * block + (block - per) + c % per of `x` (BF16 [..][kHidden]; per =
/// block: every row) gets the head's 16 best rows by score code . x * scale in `out` + r(c) * stride, row_logprobs'
/// layout: [0], [1] zero, [2 + 2j] the j-th row (int bits), [3 + 2j] its score, the best first, the lower row on a tie.
/// `row_ids` (device, `rows` entries; null: every row of the head, `rows` of them): the rows the call scores, position p
/// scoring head row row_ids[p] (a negative entry scores nothing) and naming it by that row. A list whose length is a
/// multiple of 128 takes the few-column producers.
void run(const uint16_t* x, int columns, int block, int per, const uint8_t* planes, const float* row_scales,
         const int32_t* row_ids, int64_t rows, float* out, int stride, void* scratch, void* stream);

}  // namespace basalt::kernels::head_topk
