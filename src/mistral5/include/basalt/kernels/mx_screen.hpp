// include/basalt/kernels/mx_screen.hpp - the argmax of an MXFP8 head (block_mxfp8 rows, row r = token r) over one q8_1
// activation, screened by a 2-bit copy of every row (head_proxy.cuh, as q80_screen.hpp screens a Q8_0 head): the
// approximate pass over the copy, the rows near its best scored exactly (native_mxfp8_mmvq_rows: the bits of the head's
// own logits), the exact best is the pick.  A draft head: the pick is the full head's whenever its best row is among the
// rescored ones.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Whether rows of `n_in` values have a screen (the widths the kernels are built for).
bool mx_screen_supported(int n_in) noexcept;
/// The 2-bit copy of `n_rows` rows of `n_in` values, and the scratch a call needs.
size_t mx_screen_bytes(int n_in, int64_t n_rows);
size_t mx_screen_scratch_bytes(int64_t n_rows);
/// Packs the copy (mx_screen_bytes) from the head's rows.
void mx_screen_pack(const void* head_mxfp8, int n_in, int64_t n_rows, void* screen, void* stream);
/// Repacks rows row0 .. row0 + n of a copy of `n_rows` rows (a head's rows rewritten in place). Capturable.
void mx_screen_pack_rows(const void* head_mxfp8, int n_in, int64_t n_rows, int64_t row0, int64_t n, void* screen,
                         void* stream);
/// out_id = the head's argmax over x_q8_1 (n_in values as q8_1 blocks), the lowest row on a tie; `map` (device, may be
/// null): a subset head's rows' tokens, out_id the pick's token.  out_prob / out_logprob, when given: the pick's softmax
/// probability over the head's rows (its log), the copy's approximate terms with the rescored rows' exact ones.
/// Capturable.
void mx_screen_top1(const void* screen, const void* head_mxfp8, const void* x_q8_1, int n_in, int64_t n_rows,
                    const int32_t* map, void* scratch, int32_t* out_id, float* out_prob, float* out_logprob, void* stream);

}  // namespace basalt::kernels
