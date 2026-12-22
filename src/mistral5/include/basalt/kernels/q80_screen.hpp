// include/basalt/kernels/q80_screen.hpp - the argmax of a plain Q8_0 head (ggml's block_q8_0 rows, row r = token r) over one
// q8_1 activation, screened by a 2-bit copy of every row (head_proxy.cuh): the approximate pass over the copy, the rows
// near its best scored exactly with native_mmvq's one-column arithmetic (the same bits as its logits), the exact best
// is the pick.  A draft head: the pick is the full head's whenever its best row is among the rescored ones.  The k
// likeliest rows of several columns likewise (q80_screen_topk): one read of the copy for every column.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Whether rows of `n_in` values have a screen (the widths the kernels are built for).
bool q80_screen_supported(int n_in) noexcept;
/// The 2-bit copy of `n_rows` rows of `n_in` values, and the scratch a call needs.
size_t q80_screen_bytes(int n_in, int64_t n_rows);
size_t q80_screen_scratch_bytes(int64_t n_rows);

/// Packs the copy (q80_screen_bytes) from the head's rows.  `planes` (every call on that head alike): its rows are in
/// q80p.cuh's bit planes (n_in 2048), read back to the same codes, so the same copy and the same exact scores.
void q80_screen_pack(const void* head_q8_0, int n_in, int64_t n_rows, void* screen, void* stream, bool planes = false);

/// out_id = the head's argmax over x_q8_1 (n_in values as q8_1 blocks): the lowest row on a tie.  out_logit, when given:
/// the pick's logit; out_prob, when given: its softmax probability, the copy's approximate terms with the rescored rows'
/// exact ones.
void q80_screen_top1(const void* screen, const void* head_q8_0, const void* x_q8_1, int n_in, int64_t n_rows,
                     void* scratch, int32_t* out_id, void* stream, float* out_logit = nullptr,
                     float* out_prob = nullptr, bool planes = false);

/// Scratch of a q80_screen_topk call of `ncols` columns.
size_t q80_screen_topk_scratch_bytes(int64_t n_rows, int ncols);
/// For each of `ncols` q8_1 columns (contiguous, n_in values each): the head's k likeliest rows (k <= 128), the rows near
/// the column's best approximate score scored exactly as q80_screen_top1 scores them, in row_logprobs' layout at
/// out + c * stride: [2 + 2j] the j-th row (int bits; -1 past the rescored rows), [3 + 2j] its logit (raw, no log-sum-exp;
/// [0] and [1] zero), the best first, the lower row on a tie.  Device pointers; capturable.
void q80_screen_topk(const void* screen, const void* head_q8_0, const void* x_q8_1, int n_in, int64_t n_rows, int ncols,
                     int k, void* scratch, float* out, int stride, void* stream, bool planes = false);

}  // namespace basalt::kernels
