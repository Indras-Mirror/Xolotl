// src/models/minicpmo/ops.hpp - the small models around MiniCPM-o's text core (hearing, voice) on the card: rows of FP32 values, BF16
// weights as the checkpoint has them, FP32 sums. A second of sound is 50 rows and the voice runs a row at a time, so these are plain kernels.
#pragma once

#include <cstdint>

namespace xolotl::models::minicpmo::ops {

/// An FP16 value. (A bare uint16_t among the weights is BF16.)
struct Half {
    uint16_t bits;
};

/// y[r] = W x[r] + b for n rows: x [n][k], W [m][k] and b [m] (null: none) BF16, y [n][m].
void linear(const float* x, const uint16_t* w, const uint16_t* b, float* y, int n, int k, int m, void* stream);
/// The rows of a convolution over time as `linear` takes them: y[t][c * width + j] = x[stride * t + j - pad][c], zero outside x's rows.
void conv_rows(const float* x, float* y, int rows_in, int rows_out, int channels, int width, int stride, int pad, void* stream);
/// A convolution over time on rows [batches][rows_in][in] to [batches][rows_out][out]: y[t][o] = b[o] + the sum over j and c of w[o][j][c] *
/// x[(stride * t + dilation * j - pad) / up][c], each row standing `up` times. Before the first row stand `prev`'s pad / up rows (null: zeros),
/// behind the last one zeros.
struct Conv {
    int batches, rows_in, rows_out, in, out, width = 1, dilation = 1, stride = 1, up = 1, pad = 0;
};
void conv(const float* x, const float* prev, const Half* w, const Half* b, float* y, const Conv& c, void* stream);
void conv(const float* x, const float* prev, const float* w, const float* b, float* y, const Conv& c, void* stream);
/// y = (x - mean) / sqrt(var + eps) * w + b, a row at a time; y may be x.
void layer_norm(const float* x, const uint16_t* w, const uint16_t* b, float* y, int n, int d, float eps, void* stream);
void layer_norm(const float* x, const Half* w, const Half* b, float* y, int n, int d, float eps, void* stream);
void layer_norm(const float* x, const float* w, const float* b, float* y, int n, int d, float eps, void* stream);
/// y = x / sqrt(mean(x^2) + eps) * w.
void rms_norm(const float* x, const uint16_t* w, float* y, int n, int d, float eps, void* stream);
enum class Act { Gelu, Relu, Silu, GeluTanh, Mish, Elu, Leaky10, Leaky100 };   // (the leaky ones: a slope of 1/10, 1/100)
void activate(float* x, int64_t count, Act a, void* stream);
/// x += y, and x += y for BF16 y.
void add(float* x, const float* y, int64_t count, void* stream);
void add(float* x, const uint16_t* y, int64_t count, void* stream);
/// x *= y
void mul(float* x, const float* y, int64_t count, void* stream);
/// Rotary positions on rows of heads x width values, row r at position `first` + r (the halves of a head paired, as in Llama).
void rope(float* x, int n, int heads, int width, int64_t first, float theta, void* stream);
/// y = x in FP16, as a cache keeps keys and values.
void to_half(const float* x, uint16_t* y, int64_t count, void* stream);
/// Attention of n rows of queries over the keys and values 0 .. past + n - 1 of an FP16 cache [cells][heads * width] that already holds
/// the rows' own: every row sees all of them, or with `causal` those up to its own. y [n][heads * width].
void attend(const float* q, const uint16_t* k, const uint16_t* v, float* y, int n, int past, int heads, int width, bool causal, void* stream);
/// The same for many rows that all look at each other, on the tensor cores. `width` divisible by four; `scores`: room for n x n.
void attend_all(const float* q, const uint16_t* k, const uint16_t* v, float* scores, float* y, int n, int heads, int width, void* stream);
/// y[r] = the mean of rows r * step .. r * step + step - 1.
void pool(const float* x, float* y, int rows_out, int d, int step, void* stream);

}  // namespace xolotl::models::minicpmo::ops
