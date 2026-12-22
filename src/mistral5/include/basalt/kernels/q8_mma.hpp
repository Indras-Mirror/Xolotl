// include/basalt/kernels/q8_mma.hpp - a Q8 projection (window_gemm.hpp's Q8 planes: int8 codes [rows][K], then FP16
// scales [rows][K / 32]) over many BF16 rows: tiles of weight rows and tokens, the codes staged by cp.async and widened
// to BF16 with their group's scale in shared memory, m16n8k16 BF16 tensor-core products in FP32. y[t][row] = W x_t.
// Inside a PdlScope (pdl.hpp) both kernels start as programmatic dependents: the first weights stage before the wait,
// the activations after it.
//
// Adapted from NInfer (Neroued and contributors), Apache-2.0: its Q8G32 x BF16 GEMM (src/ops/linear/kernels/q8/
// q8_a16_mma.cuh, q8_schedule.cuh) and its RTX 5090 tile tables for these shapes. See THIRD_PARTY_LICENSES.
#pragma once

#include <cstdint>

namespace basalt::kernels::q8mma {

/// Which of NInfer's tile tables picks the tiles: its fused q/k/v split, its gate/up SwiGLU, the projections ahead
/// of a grouped convolution's add (o, down), or the taps' wide fc.
enum class Table { Split, SwiGLU, Projection, Fc };

/// Whether a call of T tokens takes these kernels (a few tokens: ninfer's sliced-K tiles; many: its tensor-core tiles;
/// between them the window gemm's split-K kernels) and K fits them.  A matrix of rows outside whole 16-row tiles takes the
/// tensor-core tiles at any T.
bool takes(Table t, int64_t K, int T);

/// One matrix of a launch: y[t * ld_y + r] = sum_k codes[r][k] * scale[r][k / 32] * x[t][k] for r < rows.
struct Seg {
    const uint8_t* codes;
    const uint8_t* scales;
    int rows;
    float* y;
    int64_t ld_y;
};
constexpr int kMaxSegs = 10;   // a drafter's K and V for each of its five layers

/// Up to kMaxSegs matrices of the same K over the same x (BF16 [T][K]) in one launch, each its own row tiles.
void run(Table t, const Seg* segs, int n, int64_t K, const uint16_t* x, int T, void* stream);

}  // namespace basalt::kernels::q8mma
