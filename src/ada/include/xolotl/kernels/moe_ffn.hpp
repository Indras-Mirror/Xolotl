// include/xolotl/kernels/moe_ffn.hpp - the routed-expert FFN of a dense-stack layer: a softmax router picks `n_used` of
// `n_expert` SwiGLU experts per token, a shared expert (an ordinary FFN the caller runs) is gated by a sigmoid, and the
// layer's output joins the BF16 residual.
//
// An expert is one blob [gate | up | down] of NVFP4 blocks (64 values in 36 bytes: four UE4M3 group scales, then 32 code
// bytes where group s keeps value j in the low nibble of byte 8 s + j and value j + 8 in the high one) and an FP32 tail
// {s_gate, s_up, s_down, 0}; gate and up are [ff][hidden] rows, down [hidden][ff].  Rows are tokens, FP32 unless said.
#pragma once

#include <cstddef>
#include <cstdint>

namespace xolotl::kernels {
struct NativeExpertLayout;
}

namespace xolotl::kernels::moe {

/// The expert tables of one layer: `n_expert` blobs `blob` bytes apart from `base` (device). `type`: the blobs' format,
/// NVFP4 (40, as above) or MXFP8 (46: per 128 values four UE8M0 scales of 32, then 128 E4M3 codes; no tail), gate, up
/// and down alike.
struct Experts {
    const uint8_t* base = nullptr;
    size_t blob = 0;
    int n_expert = 0, hidden = 0, ff = 0;
    int type = 40;
};

/// Where an expert's FP32 tail {s_gate, s_up, s_down, 0} lies in its blob, and the blob's bytes (the tail rounded up to a
/// multiple of 144: MMQ strides experts in whole 36-byte blocks, 16-byte aligned) for these widths (multiples of 64).
size_t tail_offset(int hidden, int ff);
size_t blob_bytes(int hidden, int ff);

/// logits[t][r] = x_t . w_r for the `rows` rows of w (BF16 [rows][hidden]: the router's, then the shared expert's gate), x
/// FP32 [T][hidden]; hidden 2048.  Rows of logits are `ld` floats apart.
void router(const float* x, const uint16_t* w, int T, int hidden, int rows, float* logits, int ld, void* stream);

/// For each of T tokens (rows of `logits`, `ld` floats apart; the router's `n_expert` outputs come first): softmax over the
/// `n_expert` logits, the `n_used` largest (the lower expert first on a tie) as
/// idx[t][k] with their probabilities renormalised to sum 1 (the sum clamped to 6.1e-5 below) as wgt[t][k], k in descending
/// order of probability.
void top_k(const float* logits, int ld, int T, int n_expert, int n_used, int32_t* idx, float* wgt, void* stream);

/// The pairs p = t * n_used + k of T tokens' choices idx [T][n_used] grouped by expert, for the grouped products of a prompt
/// chunk: bounds [n_expert + 1] (the first entry of each expert's run), and for entry i its token row tok[i], its pair
/// dst[i] and its expert exp[i].  The entries of an expert are in no fixed order.  T * n_used at most 32768.
void group(const int32_t* idx, int T, int n_used, int n_expert, int32_t* bounds, int32_t* tok, int32_t* dst, int32_t* exp, void* stream);

/// A decode window's experts on tensor cores (FP32 accumulation; kernels/cuda/expert_tile.cuh), hidden 2048 and width 512:
/// the normed rows x [rows][hidden] (FP32), moe_plan's groups (expert_plan.hpp; blobs: each expert's address), then h
/// [entry][ff] (at xh_pos) and y [pair][hidden] (FP32, the pair p = t * n_used + k). NVFP4 is W4A16 with f16 activations
/// (x rounded to f16 as the kernels read it; a wide window, moe_tile.cu, first writes it to xh [rows][hidden] as f16 at
/// xt::xh_pos) and an f16 h; MXFP8 is W8A16 with bf16 activations (x always first written to xh as bf16 at xh_pos) and
/// a bf16 h. A pair's sums are the same at any pair count, tile shape or company.
struct TilePlan {
    const unsigned long long* ptr = nullptr;
    const int32_t* start = nullptr;
    const int32_t* n_groups = nullptr;
    const int32_t* dst = nullptr;
    const int32_t* tok = nullptr;
    int pairs = 0;
};
void gate_up_tile(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, void* stream);
void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream);


/// The peer tier's tile products: a layer whose layout is NVFP4 or MXFP8 (gate, up and down one type, the SwiGLU as the
/// layout names it) at a width the launcher is built for takes them in place of native_expert_grouped. The activations
/// come as rows_xh's f16 (NVFP4) or bf16 (MXFP8) rows at xt::xh_pos; an entry's bits are those of gate_up_tile /
/// down_tile on the same rows (expert_tile.cuh), whatever the card, the tile shape or the pairs beside it.
bool tile_layout_ok(const NativeExpertLayout& L);
/// Bytes of one activation row (rows_xh's) of n_embd values.
size_t tile_row_bytes(int64_t n_embd);
/// xh [rows][n_embd] from the FP32 rows x (null with rows 0: none), and in the same launch `n_words` 32-bit words from
/// `src` to `dst` (the plan block of a host-planned share; null with 0: none). Every pointer may be mapped host memory.
void rows_xh(const NativeExpertLayout& L, const float* x, int rows, uint16_t* xh, const void* src, void* dst, int n_words,
             void* stream);
/// gate_up_tile / down_tile for a layout `tile_layout_ok` accepts, on rows already in xh: h [entry][n_ff] then y
/// [pair][n_embd] (FP32, at the plan's dst). `n_expert` bounds the groups; p.pairs the entries (the grid's size: a plan
/// whose counts are read on the device may hold fewer).
void gate_up_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h, void* stream);
void down_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y, void* stream);
/// Runs every tile shape the layout's launches can choose once over `p` (a plan holding no group), so a kernel is loaded
/// before the first window needs it.
void warm_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, uint16_t* xh, uint16_t* h, float* y, void* stream);

/// resid[t][c] (BF16) = resid[t][c] + sum_k wgt[t][k] y[t * n_used + k][c] + sigmoid(sgate[t * ld]) shared[t][c], in fp32,
/// rounded once.
void combine(uint16_t* resid, const float* y, const float* wgt, const float* sgate, int ld, const float* shared, int T, int n_used,
             int hidden, void* stream);

// ---- a layer whose experts sit on two cards (dense/helper.hpp). `blobs`: a card's table of its experts' addresses, 0 for one
// that is not there. Every x / idx / wgt / sum pointer may be mapped host memory; hidden is a multiple of 4.

/// The choices and weights of T rows to dst_idx / dst_wgt, and to dst_x the rows of x that chose an expert of the helper's: one
/// this table holds (`held`: the helper's table) or one it lacks (the main card's).
void share_rows(const float* x, const int32_t* idx, const float* wgt, const unsigned long long* blobs, bool held, int T, int n_used, int hidden,
                float* dst_x, int32_t* dst_idx, float* dst_wgt, void* stream);
/// sum[t] = the weighted sum of row t's pairs whose expert `blobs` holds, for the rows that have one.
void share_sum(float* sum, const float* y, const float* wgt, const int32_t* idx, const unsigned long long* blobs, int T, int n_used, int hidden,
               void* stream);
/// Holds the stream until *flag >= value when one of the pairs' experts is not in `blobs`; else goes on at once.
void share_wait(const uint32_t* flag, uint32_t value, const int32_t* idx, const unsigned long long* blobs, int pairs, void* stream);
/// combine over the pairs `blobs` holds, and `sum[t]` for the rows with others.
void combine_share(uint16_t* resid, const float* y, const float* wgt, const int32_t* idx, const unsigned long long* blobs, const float* sum,
                   const float* sgate, int ld, const float* shared, int T, int n_used, int hidden, void* stream);

/// combine with y as FP16 (rows rounded to FP16 by the prompt path's down product).
void combine_f16(uint16_t* resid, const uint16_t* y, const float* wgt, const float* sgate, int ld, const float* shared, int T,
                 int n_used, int hidden, void* stream);

}  // namespace xolotl::kernels::moe
