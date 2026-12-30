// src/models/minicpmo/vocoder_ops.hpp - the kernels only the vocoder has. Rows of FP32 values, a row a frame.
#pragma once

#include "models/minicpmo/ops.hpp"

#include <cstdint>

namespace xolotl::models::minicpmo::ops {

/// x[r] += y[r] * gate, a factor for each of d columns.
void gated_add(float* x, const float* y, const float* gate, int n, int d, void* stream);
/// out = x + y
void sum(const float* x, const float* y, float* out, int64_t count, void* stream);
/// x *= factor
void scale(float* x, float factor, int64_t count, void* stream);
/// The flow's input: rows x, mu, speaker, cond beside one another (bins each), and n rows more that have x alone. cond may be null (zeros).
void flow_input(const float* x, const float* mu, const float* speaker, const float* cond, float* y, int n, int bins, void* stream);
/// x += dt * (1.7 v[with the text] - 0.7 v[without]), the two halves of v.
void flow_step(float* x, const float* v, int64_t count, float dt, void* stream);

/// Row r of x [batches][n][d] into cell at[r] of its batch, FP16; `between`: values from one batch's cells to the next one's.
void put_rows(const float* x, const int32_t* at, uint16_t* cells, int batches, int n, int d, int64_t between, void* stream);
/// Keys and values that lie in two places: at[j] >= 0: cell at[j] of the live ones, else cell ~at[j] of the fixed ones.
struct Cells {
    const uint16_t *fixed_k, *fixed_v, *live_k, *live_v;
    int64_t fixed_between, live_between;   // values from one batch's cells to the next one's
    const int32_t* at;
    int keys;
};
/// Positions as distances (Transformer-XL's form): `table` points at distance 0, rows of heads x width; key j is `past` + i - j away from query i.
struct Distance {
    const uint16_t* table = nullptr;       // FP16
    const Half *u = nullptr, *v = nullptr;
    int past = 0;
};
/// Attention of queries [batches][n][heads * width] over all of c's cells.
void attend_cells(const float* q, const Cells& c, const Distance& d, float* y, int batches, int n, int heads, int width, void* stream);
/// The last `keep` rows of each batch of x [batches][n][d] (n >= keep), for the next chunk's convolutions.
void keep_tail(const float* x, float* tail, int batches, int n, int keep, int d, void* stream);

/// x + sin^2(alpha x) / alpha, an alpha for each of d channels.
void snake(const float* x, const float* alpha, float* y, int n, int d, void* stream);
/// The excitation: each of n frames' nine sines (0: a frame without a voice, marked by voiced = 0) over its 480 samples, with noise that depends on
/// a sample's place in the turn alone; mixed by `mix` [9] and `bias`. y [n * 480].
void excite(const float* sines, const float* voiced, const float* mix, const float* bias, int64_t first_frame, float* y, int n, void* stream);
/// A 16-point transform every 4 samples (Hann window, the ends mirrored): y [rows][9 real, 9 imaginary].
void transform(const float* x, float* y, int samples, int rows, void* stream);
/// Its inverse from rows [log magnitude 9][phase 9, before a sine]: 4 * (rows - 1) samples, held inside `limit`.
void inverse(const float* x, float* y, int rows, float limit, void* stream);

/// The noise both kernels and host code draw: place i's value in [0, 1).
#ifdef __CUDACC__
__host__ __device__
#endif
inline double noise(uint64_t i) {
    uint64_t z = i + 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (double) ((z ^ (z >> 31)) >> 40) / 16777216.0;
}

}  // namespace xolotl::models::minicpmo::ops
