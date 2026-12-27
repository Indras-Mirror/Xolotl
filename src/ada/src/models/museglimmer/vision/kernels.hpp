// src/models/museglimmer/vision/kernels.hpp - the vision tower's device kernels (launchers on a stream).
//
// The residual stream x is fp32 [n][W] in window order (the 32 x 32-patch windows one after another, raster order inside
// each); `order[i]` is the raster index of window-order row i. q, k, v are fp16 head-major [heads][n][96].
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace xolotl::models::museglimmer::vision {

/// rows[r] (fp32 [n][1176]: frame, channel, row, column) for the patches r of a gw-wide grid in raster order, from the
/// frames `a` and `b` (interleaved u8, gw * 14 pixels wide; b may be a: a picture fills both slots): (v - 127.5) / 127.5.
void launch_patch_rows(const uint8_t* a, const uint8_t* b, int gw, int n, float* rows, cudaStream_t s);

/// x[i] = LayerNorm(e[order[i]] + the position table sampled for patch order[i]) (fp32, w and b fp32 [W]): the table
/// (grid x grid rows of W) read bilinearly (align_corners false, taps outside it weigh 0) at the reference's coordinates of a
/// gh x gw frame, raster index r reading (r / gh, r % gh) of a gw x gh grid.
void launch_embed(const float* e, const int32_t* order, const float* table, int grid, const float* w, const float* b, float* x,
                  int n, int W, int gh, int gw, float eps, cudaStream_t s);

/// LayerNorm of `rows` rows of x (fp32 [rows][W]) rounded into MXFP8 planes `act` of `rows` rows (E4M3 codes
/// [rows][W], then UE8M0 scales [rows][W / 32]: prefill/moe_mxfp8.hpp's layout, its rounding).
void launch_ln_mx8(const float* x, const float* w, const float* b, int rows, int W, float eps, void* act, cudaStream_t s);
/// LayerNorm of `rows` rows of x as bf16 rows of W.
void launch_ln_bf16(const float* x, const float* w, const float* b, int rows, int W, float eps, uint16_t* y, cudaStream_t s);

/// `rows` fp32 rows of `cols` (ld apart) rounded into MXFP8 planes of `rows` rows, optionally after + bias and the erf GELU.
void launch_mx8(const float* x, const float* bias, bool gelu, int rows, int cols, int ld, void* act, cudaStream_t s);

/// g [rows][3W] (q, k, v of window-order rows r0 .. r0 + rows) + bias, q and k turned by the 2D rotary positions of their
/// patches (pair i with i + 48 of each head: i < 24 by (column + 1) inv[i], else by (row + 1) inv[i - 24]), into the fp16
/// head-major q, k, v of n rows.
void launch_qkv(const float* g, const float* bias, const int32_t* order, const float* inv_freq, int gw, int r0, int rows,
                int n, int heads, uint16_t* q, uint16_t* k, uint16_t* v, cudaStream_t s);

/// One entry of the attention's work: query rows [q0, q1) against key rows [k0, k1) (one window or one frame), q1 - q0 <= 64.
struct AttnBlock {
    int q0, q1, k0, k1;
};
/// Bidirectional attention of `blocks` (device AttnBlock [count]) over q, k, v (fp16 [heads][n][96]), scale 96^-1/2; out
/// fp32 [n][heads * 96].
void launch_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, const AttnBlock* blocks, int count, int n,
                      int heads, float* out, cudaStream_t s);

/// x[r0 + t][c] += g[t][c] + bias[c] for `rows` rows of `cols`.
void launch_bias_residual(float* x, const float* g, const float* bias, int rows, int cols, cudaStream_t s);

/// An NVFP4_PLANES matrix [rows][K] (codes, then the tiled UE4M3 scales) as bf16 rows: code x block scale, exact in bf16
/// (the tensor scale is left to the product).
void launch_nvfp4_bf16(const uint8_t* planes, int rows, int K, uint16_t* y, cudaStream_t s);

/// The window-order rows of x LayerNormed (fp32 w, b), each pool x pool square of the gh x gw patch grid averaged in fp32
/// (vLLM's _pool_video_features; pool 1: none), and the pooled grid shuffled 2 x 2: merged row (bi, bj) of its cells,
/// y[(bi * gw/(2 pool) + bj)][c * 4 + dy * 2 + dx] = mean(pooled patch (2 bi + dy, 2 bj + dx))[c], as bf16. `at[r]`: raster
/// patch r's place in the window order.
void launch_post_pool_shuffle(const float* x, const int32_t* at, const float* w, const float* b, int gh, int gw, int pool, int W,
                              float eps, uint16_t* y, cudaStream_t s);

/// y[i] = bf16(gelu_erf(x[i])) for `count` values.
void launch_gelu_bf16(const float* x, uint16_t* y, int64_t count, cudaStream_t s, const float* bias = nullptr, int cols = 0);
/// Each of `rows` rows of `cols` scaled by rsqrt(mean(x^2) + eps), in place.
void launch_rms(float* x, int rows, int cols, float eps, cudaStream_t s);

}  // namespace xolotl::models::museglimmer::vision
