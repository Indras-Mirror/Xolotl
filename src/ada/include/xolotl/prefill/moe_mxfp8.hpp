// include/xolotl/prefill/moe_mxfp8.hpp - the prompt path's native MXFP8 experts on the Blackwell FP8 block-scaled
// tensor cores (mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32).
// Weights stay in the pack's block_mxfp8 blocks (128 values = 4 UE8M0 scales + 128 E4M3 codes = 132 bytes, read in
// place from each expert's blob), or its MXFP4 blocks (32 values = a UE8M0 scale + 16 bytes of E2M1 pairs, fed to the
// tensor cores as E2M1 against E4M3 activations: W4A8); activations are rounded per 32-value block to E4M3 codes + UE8M0
// scales.
#pragma once

#include <cstddef>
#include <cstdint>

namespace xolotl::prefill::mxfp8 {

constexpr int kBlockTokens = 128;

/// Bytes of activation planes for `rows` rows of `cols` values (cols a multiple of 128): E4M3 codes [rows][cols],
/// then UE8M0 block scales [rows][cols / 32] (padded to 16 bytes).
size_t act_bytes(int64_t rows, int64_t cols);

/// Plans 128-row GEMM blocks per expert into blk_off[0..n] (n <= 1024).
void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream);
inline int64_t max_blocks(int64_t rows, int n) { return (rows + kBlockTokens - 1) / kBlockTokens + n; }

/// Quantizes `rows` FP32 rows (`ld` floats apart) into MXFP8 activation planes (E4M3 codes + UE8M0 per-32 scales).
void quantize_tokens(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream);
/// Quantizes `rows` FP16 rows (`ld` halfs apart) into MXFP8 activation planes.
void quantize_f16(const uint16_t* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream);
/// Quantizes `rows` FP32 rows: row r of the planes from row ids[r] of x (`ld` floats apart; ids on the device, or null for
/// row r).
void quantize_rows(const float* x, const int32_t* ids, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream);
/// The clamped SwiGLU h = silu(min(g, limit)) * clamp(u, -limit, limit) (fast exp) of `rows` rows quantized into planes of
/// n_ff values (n_ff a multiple of 128): gate [rows][2 n_ff] (gate, then up) when up is null, else gate and up [rows][n_ff].
void swiglu_clamped_quantize(const float* gate, const float* up, int64_t rows, int64_t n_ff, float limit, void* act,
                             void* stream);
/// Quantizes FP32 rows [*first, *end) of x (`ld` floats apart; first and end on the device, end - first <= max_rows)
/// into the same rows of planes holding `act_rows` rows: the rows a product wrote, where the host does not know them.
void quantize_range(const float* x, int64_t cols, int64_t ld, void* act, int64_t act_rows, const int32_t* first,
                    const int32_t* end, int64_t max_rows, void* stream);

/// Expert blob addresses a write_table launch carries in its arguments.
constexpr int kTableMax = 128;
struct BlobTable {
    int n = 0;
    const uint8_t* blob[kTableMax] = {};
};
/// dst[0, t.n) = t.blob with a one-block kernel on `stream`: the table travels in the launch's arguments, so it never
/// queues behind the copy engine's expert copies (as a host-to-device copy would).
void write_table(const BlobTable& t, unsigned long long* dst, void* stream);

struct Product {
    const uint8_t* base = nullptr;      ///< expert 0's blob; expert j is at base + j * stride
    size_t stride = 0;
    const unsigned long long* blobs = nullptr;   ///< in place of base + j * stride: expert j's blob at blobs[j] (device [n])
    size_t w_off = 0;
    int64_t w_rows = 0, w_cols = 0;     ///< w_rows a multiple of 128, w_cols a multiple of 128
    int n = 0;                          ///< number of experts (<= 1024)
    const void* act = nullptr;          ///< MXFP8 activation planes (act_bytes(act_rows, w_cols))
    int64_t act_rows = 0;               ///< rows in `act` (tokens for GATHER, pairs otherwise)
    const int32_t* bounds = nullptr;    ///< [n + 1] expert row bounds
    const int32_t* blk_off = nullptr;   ///< [n + 1] from plan_blocks (128-row GEMM blocks per expert)
    int64_t blocks = 0;                 ///< max GEMM blocks (max_blocks(pairs, n))
    const int32_t* ids = nullptr;       ///< GATHER: row i reads act row ids[i]; null: row i reads act row i
    const int32_t* dst_ids = nullptr;   ///< optional output scatter: row i writes dst[dst_ids[i] * ld_dst]
    float* dst = nullptr;               ///< FP32 output (when dst_f16 is null)
    uint16_t* dst_f16 = nullptr;        ///< optional FP16 output (replaces dst)
    int64_t ld_dst = 0;
    bool swiglu = false;                ///< fused gate/up + SwiGLU (w_rows = 2 * F, outputs F values per row)
    bool gelu = false;                  ///< with swiglu: the GELU (tanh form) gate, h = gelu(g) u (not with the softcaps)
    float gate_softcap = 0.0f;          ///< > 0: cg * tanh(g / cg) * sigmoid(g) * cu * tanh(u / cu)
    float up_softcap = 0.0f;
    bool w_mxfp4 = false;               ///< the weights in MXFP4 blocks (17 bytes a 32 values), the plain product only
    /// The plain product's rows through the squared ReLU with a tanh soft clamp, h = max(c tanh(y / c), 0)^2 (c =
    /// relu2_cap), rounded into MXFP8 activation planes of `relu2_rows` rows of w_rows values (act_bytes(relu2_rows,
    /// w_rows)) in place of dst: the same planes as the FP32 rows followed by quantize_tokens.
    void* relu2_act = nullptr;
    int64_t relu2_rows = 0;
    float relu2_cap = 0.0f;
};

void run(const Product& p, void* stream);

}  // namespace xolotl::prefill::mxfp8
