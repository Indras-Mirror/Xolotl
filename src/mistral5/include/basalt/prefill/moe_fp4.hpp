// include/basalt/prefill/moe_fp4.hpp - the prompt path's NVFP4 experts on the FP4 block-scaled tensor cores.
// Weights stay in the pack's NVFP4 blocks (read in place from each expert's blob); activations are rounded to FP4
// codes with a UE4M3 scale per 16 values and one FP32 scale per token (W4A4).  A layer's input is rounded once per
// token (token planes: the gate/up product reads each row's token); H is laid out per 64-token tile of one expert
// (each expert's rows padded to whole tiles), so a tile's codes and scales are one contiguous, bank-swizzled run.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::fp4 {

constexpr int kTileTokens = 64;
constexpr int kMaxExperts = 16;   // experts per launch

/// Bytes of the activation planes for `rows` rows of `cols` values (multiple of 64: a last half k-tile is padded) split
/// over up to `experts` segments, each padded to whole tiles.
size_t a4_bytes(int64_t rows, int64_t cols, int experts);
/// Floats of the per-token scale array for the same split.
size_t scale_count(int64_t rows, int experts);

/// tile_off[0..n]: the first tile of each of the n segments of `bounds` (n + 1 row bounds on the device) and the
/// total.  One tiny launch.
void plan(const int32_t* bounds, int n, int32_t* tile_off, void* stream);

/// out[i] = bounds[i] - bounds[0] for i in 0..n: a run of segments' own row bounds.
void rebase(const int32_t* bounds, int n, int32_t* out, void* stream);

/// Rounds rows to FP4: row i of the segments is row ids[i] of x (or i), `ld` floats per row.  `bounds`/`tile_off` as
/// planned; writes the planes `a4` and the token scales `gs`.  With `two`, each row is two FP4 terms under its one token
/// scale, its rounding and the rounding of what that leaves (about 8 bits); the planes then hold 2 * cols values a row
/// (size them as for 2 * cols, cols rounded up to 128), the k-tiles alternating the two terms of the same 128 columns.
void quantize(const float* x, const int32_t* ids, const int32_t* bounds, const int32_t* tile_off, int n, void* a4,
              float* gs, int64_t cols, int64_t ld, int64_t rows, void* stream, bool two = false);
/// Same as quantize(..., two = true) reading fp16 rows (halves intermediate H traffic between gate/up and down).
void quantize_f16(const uint16_t* x, const int32_t* bounds, const int32_t* tile_off, int n, void* a4,
                  float* gs, int64_t cols, int64_t ld, int64_t rows, void* stream);

/// The plan of a layer's experts all at once (n <= 1024, rows grouped by expert, bounds on the device): tile_off as
/// plan() gives it, and blk_off[0..n] the first GEMM block (two tiles, 128 rows) of each expert and the total.
///  With blk_gate (n + 1 entries), also the first gate/up block of each expert in the TMA kernels' wider blocks.
void plan_blocks(const int32_t* bounds, int n, int32_t* tile_off, int32_t* blk_off, void* stream, int32_t* blk_gate = nullptr);
/// The most GEMM blocks plan_blocks can give for `rows` rows over n experts.
inline int64_t max_blocks(int64_t rows, int n) { return (rows + 2 * kTileTokens - 1) / (2 * kTileTokens) + n; }

/// Bytes of the token planes of `tokens` rows of `cols` values: the codes [tokens][cols / 2] (each 16 values' 8 bytes
/// in order), then the UE4M3 scales [tokens][cols / 16].
size_t token_bytes(int64_t tokens, int64_t cols);
/// Rounds each of `tokens` rows of x (`ld` floats apart) to FP4 once, into the token planes `a4` and the token scales
/// gs[tokens]: the same codes and scales quantize() gives every row that reads that token.
void quantize_tokens(const float* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream,
                     bool two = false);
/// quantize_tokens (one term) from FP16 rows (uint16_t bits, `ld` values apart).
void quantize_tokens_f16(const uint16_t* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream);

/// n experts' products: expert j's matrix [w_rows, w_cols] of NVFP4 blocks starts at blob[j] + w_off; its rows
/// [bounds[j], bounds[j+1]) of the planes go to dst rows of the same indices (dst + row * ld_dst).  The result is the
/// plain product (no per-expert tail scale).  `max_rows`: the most rows one segment has.
/// `swiglu` (the gate/up product: gate rows, then as many up rows): row i reads token ids[i] of token planes over
/// `tokens` rows (a4, gs from quantize_tokens; no tile_off), and dst gets [w_rows / 2] values per row, the tail-scaled
/// SwiGLU silu(g s_gate) (u s_up) s_down of the blob's 16-byte tail at tail_off, the same bits as the plain product
/// followed by mmq::swiglu.
struct Product {
    const uint8_t* blob[kMaxExperts] = {};
    size_t w_off = 0;
    int64_t w_rows = 0, w_cols = 0;
    int n = 0;
    const void* a4 = nullptr;
    const float* gs = nullptr;
    const int32_t* bounds = nullptr;
    const int32_t* tile_off = nullptr;
    float* dst = nullptr;
    uint16_t* dst_f16 = nullptr;   ///< optional fp16 output for FLAT (replaces dst)
    int64_t ld_dst = 0, max_rows = 0;
    bool swiglu = false;
    const int32_t* ids = nullptr;
    int64_t tokens = 0;
    size_t tail_off = 0;
    /// A layer's experts in one launch (any n): expert j's blob at base + j * stride (blob[] unused), its GEMM blocks
    /// from blk_off (plan_blocks; the grid covers `blocks`, max_blocks()); output row r goes to dst row dst_ids[r]
    /// (null: r); the SwiGLU, with a softcap > 0, is mmq::swiglu's softcapped form (both 0: the plain tail-scaled SwiGLU).  Its w_cols may end in a half
/// k-tile (a multiple of 64) when the weight rows are 8-byte aligned or the product is `two` with w_rows a multiple of 256.
    const uint8_t* base = nullptr;
    size_t stride = 0;
    /// In place of base + j * stride: expert j's blob at blobs[j] (device [n], blobs where a tier keeps them).
    const unsigned long long* blobs = nullptr;
    const int32_t* blk_off = nullptr;
    int64_t blocks = 0;
    const int32_t* dst_ids = nullptr;
    float gate_softcap = 0.0f, up_softcap = 0.0f;
    float swiglu_limit = 0.0f;   ///< optional clamped SwiGLU limit (> 0: gate <= limit, up in [-limit, limit], IEEE expf)
    bool two = false;   ///< the activations as two FP4 terms (quantize's `two`: planes of 2 * w_cols values a row)
    /// A layer's gate/up product (base set, swiglu): the tail-scaled GELU gate (tanh form) gelu(g s_gate) (u s_up) s_down
    /// in place of the SwiGLU (no softcaps).
    bool gelu = false;
};
void run(const Product& p, void* stream);
/// The 16-byte scale tail at `tail_off` of each of p's n blobs to dst[4 j .. 4 j + 3] (the tail swiglu reads).
void gather_tails(const Product& p, size_t tail_off, float* dst, void* stream);

/// A group of up to kMaxExperts consecutive experts of one layer, as the prompt path runs them: the layer's token
/// planes (already rounded to FP4) and, per run of the group, the gate/up product as the tail-scaled SwiGLU, the FP4
/// rounding of H and the down product.  `h` holds one run's rows only (its row 0 is the run's first row); `dm` is the
/// layer's own output, indexed by absolute row.
struct Group {
    int n = 0;
    const uint8_t* blob[kMaxExperts] = {};
    const int32_t* bounds_host = nullptr;   ///< n + 1 absolute row bounds, on the host
    const int32_t* bounds_dev = nullptr;    ///< the same bounds on the device
    const int32_t* ids = nullptr;           ///< the layer's token of each absolute row
    const void* a4x = nullptr;              ///< the layer's token planes and token scales (quantize_tokens)
    const float* gsx = nullptr;
    int64_t tokens = 0;
    size_t down_off = 0, tail_off = 0;      ///< the down matrix and the 16-byte scale tail inside a blob
    float *h = nullptr, *dm = nullptr;
    void* a4h = nullptr;                    ///< a run's H planes, token scales, tile table and relative bounds
    float* gsh = nullptr;
    int32_t *toh = nullptr, *rel = nullptr; ///< kMaxExperts + 1 entries each
    int n_embd = 0, ff = 0;                 ///< the expert's input and intermediate widths (the caller's)
};
/// Runs consecutive experts [i0, i0 + n) of the group (n >= 1): rows of `bounds_host` rows [i0, i0 + n].
void run_experts(const Group& g, int i0, int n, void* stream);
/// How many experts from i0 form the next run: as many consecutive ones as hold at most `row_cap` rows, and at least
/// one (an expert's rows are never split).
int run_length(const Group& g, int i0, int64_t row_cap);
/// The whole group as runs of at most `row_cap` rows each (H holds a run's rows); returns the number of runs.
int run_group(const Group& g, int64_t row_cap, void* stream);

/// Experts per host-sync-free flat NVFP4 batch (blob pointers travel in kernel params, 1 KB).
constexpr int kMaxBatch = 128;

/// GPU-grouped flat NVFP4 batch of up to kMaxBatch consecutive experts [e0, e0 + n):
/// zero host syncs, zero per-group rebase/plan, packed blk_off grid (zero wasted empty blocks),
/// BF16 intermediate H (full FP32 dynamic range, 2x less H traffic) with single-pass BF16->FP4 quantization.
struct Batch {
    int n = 0;                              ///< experts in this batch (1..kMaxBatch)
    const uint8_t* blob[kMaxBatch] = {};    ///< device blob pointers for experts [e0, e0 + n)
    const int32_t* bounds = nullptr;        ///< device bounds + e0 (n + 1 absolute row offsets)
    const int32_t* tile_off = nullptr;      ///< device tile_off + e0 (n + 1 absolute tile offsets)
    const int32_t* blk_off = nullptr;       ///< device blk_off + e0 (n + 1 absolute block offsets)
    const int32_t* blk_gate = nullptr;      ///< device blk_gate + e0 (plan_blocks' blk_gate; the TMA kernels' gate/up blocks)
    const int32_t* ids = nullptr;           ///< row -> token (for gate/up)
    const void* a4x = nullptr;              ///< layer's token planes (quantize_tokens)
    const float* gsx = nullptr;
    int64_t tokens = 0;                     ///< chunk tokens T
    int64_t total_rows = 0;                 ///< T * K (upper bound for grid sizing)
    size_t down_off = 0, tail_off = 0;
    uint16_t* h_bf16 = nullptr;             ///< [T * K][ff] BF16 intermediate H (absolute rows)
    void* a4h = nullptr;                    ///< H FP4 planes sized for (T * K, ff, E)
    float* gsh = nullptr;                   ///< H token scales sized for (T * K, E)
    float* dm = nullptr;                    ///< [T * K][H] FP32 down output (absolute rows)
    int n_embd = 0, ff = 0;                 ///< the expert's input and intermediate widths (the caller's; ff 512 or 640 for the BF16 H)
    /// Widths the TMA kernels take (tma_fits): the down product leaves BF16 rows in dm16 when set, else FP32 rows
    /// in dm.
    uint16_t* dm16 = nullptr;
};
/// Whether run_batch is supported on this CUDA architecture (sm_100+; sm_89 uses run_group).
bool batch_supported();
/// Whether run_batch takes the TMA kernels for these widths.
bool tma_fits(int n_embd, int ff);
/// Runs gate/up (SwiGLU -> BF16 H), single-pass BF16->FP4 quantize, and down for the batch on GPU.
void run_batch(const Batch& b, void* stream);

/// Loads this file's kernels now (their first launch otherwise loads them, milliseconds, inside the first prompt).
void warm();
}  // namespace basalt::prefill::fp4
