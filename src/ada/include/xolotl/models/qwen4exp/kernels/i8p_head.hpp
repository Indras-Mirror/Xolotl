// include/xolotl/models/qwen4exp/kernels/i8p_head.hpp - the int8 output head held as bit planes (i8p.cuh), its exact
// kernels and its two-stage verify head.
//
// The head is the pack's row-scaled int8 head (W8A8): a logit is (float) sum_k q[k] x[k] * s_x * s_row, the int32 sum
// exact, with x a column of the window's int8 activations (w8a8_quantize).  Every kernel here forms that sum exactly
// and applies prefill/i8_gemm's epilogue, so a logit is the same bits as the int8 head's.
//
// The two-stage head reads the top six bits of every code.  With u = q + 128 and the low two bits l in [0, 3] unknown,
// sum q x = 4 sum (u >> 2) x + sum l x - 128 sum x, and sum l x lies in [3 sum_{x<0} x, 3 sum_{x>0} x]: an exact
// integer interval for the sum, so (the epilogue being monotone in the sum) an exact interval for the logit.  A lower
// bound of the K-th largest lower edge is the column's threshold; the rows whose upper edge reaches it are scored
// exactly.  Every row of the exact top K is among them, so the K largest entries of the column, their order and their
// values are the exact head's; every other entry holds its upper edge, below the threshold and so below all K of them.
#pragma once

#include <cstddef>
#include <cstdint>

namespace xolotl::kernels {

/// The width the planes are built for (i8p::kIn).
bool i8p_supported(int n_in);
/// The int8 plane of n rows (codes [n][n_in], then the row scales) rewritten as bit planes, in place: the scales stay.
void i8p_pack(void* plane, int n_in, int64_t n, void* stream);
/// Every row exact: y[t * n_out + r] = row r . column t of the activations w8a8_quantize rounded for `x_key`.
void i8p_head(const void* planes, int n_in, int n_out, const void* x_key, int ncols, float* y, void* stream);
/// The rows ids[0, n_rows) of the head (a negative id reads row 0): y[t * n_rows + i] = row ids[i] . column t, the
/// same bits, at most 8 columns.
void i8p_head_rows(const void* planes, int n_in, int n_out, const int32_t* ids, int n_rows, const void* x_key, int ncols,
                   float* y, void* stream);

/// The two-stage head over 1..i8p_vhead_columns() columns.  `k` (device): the exact list's length, 1..kI8pKeepMax; 0
/// scores every row exactly.  `scratch`: i8p_vhead_scratch_bytes(), zeroed once before first use (each call leaves it
/// zeroed).
size_t i8p_vhead_scratch_bytes();
int i8p_vhead_columns();
void i8p_vhead(const void* planes, int n_in, int n_out, const void* x_key, int ncols, float* y, const int* k,
               void* scratch, void* stream);
/// The widest exact list the two-stage head keeps.
constexpr int kI8pKeepMax = 64;

}  // namespace xolotl::kernels
