// include/xolotl/kernels/dense_ops.hpp - the element-wise steps of a dense layer between its products.
//
// Rows are tokens, row-major, fp32 unless said otherwise. `scale` arguments are device pointers to one fp32 value
// (an NVFP4 matrix's tensor scale) or null for 1.
#pragma once

#include "xolotl/kernels/gqa_attn.hpp"
#include "xolotl/kernels/rope_scaling.hpp"
#include "xolotl/kernels/window_segs.hpp"

#include <cstdint>

namespace xolotl::kernels {

/// out[r][c] = x[r][c] * rsqrt(mean_c x[r]^2 + eps) * w[c]  (w holds an offset norm's 1 + w already); out rows
/// `ld_out` floats apart (0: cols).
void rms_norm_rows(const float* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream,
                   int64_t ld_out = 0);
/// x[i] += y[i] * scale  (n values).
void add_scaled(float* x, const float* y, const float* scale, int64_t n, void* stream);
/// The BF16 residual stream: x += y * (*scale) (scale null: 1) in fp32, rounded once; and conversions to and from FP32.
void add_scaled(uint16_t* x, const float* y, const float* scale, int64_t n, void* stream);
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream);
void to_f32(const uint16_t* x, float* y, int64_t n, void* stream);
/// rms_norm_rows of BF16 rows (FP32 math and output).
void rms_norm_rows(const uint16_t* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream);
/// y[i] *= scale  (n values).
void scale_values(float* y, const float* scale, int64_t n, void* stream);
/// h[i] = silu(g[i] * sg) * (u[i] * su)  (n values; g, u and h may each have their own row stride: rows x width).
void swiglu_scaled(const float* g, const float* u, const float* sg, const float* su, float* h, int64_t rows,
                   int64_t width, int64_t ld_gu, void* stream);
/// swiglu_scaled without scales, the rows as bf16 [rows][width] (bitwise swiglu_scaled then wgemm::pack).
void swiglu_bf16(const float* g, const float* u, void* h, int64_t rows, int64_t width, int64_t ld_gu, void* stream);
/// The SwiGLU of the packs that carry a clamp: h[i] = silu(min(g, limit)) * clamp(u, -limit, limit) (rows x width of g and
/// u at the row stride ld_gu, h packed). A pack with no clamp for a layer leaves the model on swiglu_scaled; the clamp
/// follows the same side of each factor as the checkpoint's own gate (the gate above, the rest below).
void swiglu_clamped(const float* g, const float* u, float limit, float* h, int64_t rows, int64_t width, int64_t ld_gu,
                    void* stream);
/// y[t][n] = x[t] . w[n]  for BF16 rows w [N][K]: the small BF16 projections of a prompt chunk. Few outputs over a long K
/// run as 8-output tiles a warp (the same bits); `tiles` false keeps the one-warp form (the parity's reference).
void bf16_rows_dot(const float* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K, void* stream, bool tiles = true);
/// out[i] = the value of q8_1 activation i (32 values a block, fp16 scale): lets a kernel that wants fp32 activations
/// multiply exactly the values the q8_1 path would have used.
void dequant_q8_1_rows(const void* xq, float* out, int64_t n, void* stream);
/// y[t][n] = x[t] . w[n]  for fp32 rows w [N][K] (a router's gate over a prompt chunk), in fp32, each output summed in k order
/// (K a multiple of 16).
void f32_rows_dot(const float* x, const float* w, float* y, int64_t T, int64_t N, int64_t K, void* stream);
/// The GDN a/b projections of a prompt chunk with the gates fused: w_ab BF16 [2 HV][K] (the a rows, then the b rows),
/// gate[t][h] = softplus(a + dt[h]) * ssm_a[h], beta[t][h] = sigmoid(b).  Replaces bf16_rows_dot + gdn_gates (HV = 48, K % 512 == 0).
void gdn_gating_proj(const float* x, const uint16_t* w_ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                     int64_t T, int64_t HV, int64_t K, void* stream);
/// As gdn_gating_proj, of BF16 rows (exact: one BF16 term).
void gdn_gating_proj(const uint16_t* x, const uint16_t* w_ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                     int64_t T, int64_t HV, int64_t K, void* stream);

/// The rotary part of a gated GQA attention layer: `rot` leading dims of each head rotate NeoX-style (pairs i and
/// i + rot/2) with inverse frequency theta^(-2i/rot); pair i takes its position from axis `axis[i]` (0 t, 1 h, 2 w:
/// interleaved M-RoPE; all 0 for plain rope).  `scaling` (rope_scaling.hpp; none by default) blends each pair's
/// frequency between the trained one and the interpolated one by its pair index, whatever its axis, and scales cos and
/// sin by its magnitude correction.
struct RopeSpec {
    int rot = 0;
    float theta = 0.0f;
    int8_t axis[128] = {};     // per rotated pair (up to rot = 256)
    RopeScaling scaling;       // its freq_base is theta's
    float inv_freq[128] = {};  // filled by attn_qk_prepare from theta, rot and scaling (the kernels read the table)
    float mscale = 1.0f;       // likewise: the magnitude correction
};

/// One window's or chunk's query and key heads: q_full [T][n_head][2 hd] (query | gate per head; `gated` false:
/// [T][n_head][hd], queries only), k and v [T][n_kv][hd]. Each q and k head is RMS-normed (q_norm / k_norm, with any
/// offset folded) and rotated at its row's position (pos [T][3]); q goes to q_out [T][n_head][hd], k and v to the fp16
/// cache at cells (cell0 + t) % cap (cap 0: cell0 + t; cache [cell][n_kv][hd]; cell0_dev: cell0 read from the device).
/// hd 128 or 256. `q8`: K and V go to that int8 cache instead (gqa_attn.hpp); `far`: cells from far.at on go there.
void attn_qk_prepare(const float* q_full, const float* k, const float* v, const float* q_norm, const float* k_norm,
                     float eps, const RopeSpec& rope, const int32_t* pos, int64_t T, int n_head, int n_kv,
                     float* q_out, uint16_t* k_cache, uint16_t* v_cache, int64_t cell0, void* stream, int hd = 256,
                     bool gated = true, int64_t cap = 0, const int32_t* cell0_dev = nullptr, KvInt8 q8 = {}, KvFar far_kv = {});
/// attn_qk_prepare for a batch window's segments in one launch (gated, hd 256) reading segment bounds, positions and
/// cache addresses from device memory (`meta`, `kv[k * kv_stride]`); bitwise one call per segment.
void attn_qk_prepare_segs_dev(const float* q_full, const float* k, const float* v, const float* q_norm, const float* k_norm,
                              float eps, const RopeSpec& rope, const int32_t* pos, int rows, int n_head, int n_kv,
                              float* q_out, const AttnBatchMeta* meta, const AttnSegKv* kv, int kv_stride, void* stream);
/// attn_qk_prepare for a batch window's segments in one launch (gated, hd 256): rows row0[k] .. row0[k + 1] are segment k's,
/// written to its caches (kc/vc or q8, far) from cell *cell0[k] on; the same bits as one call a segment.
struct PrepSegs {
    int n = 0;
    int row0[kWindowSegsMax + 1] = {};
    uint16_t* kc[kWindowSegsMax] = {};
    uint16_t* vc[kWindowSegsMax] = {};
    const int32_t* cell0[kWindowSegsMax] = {};
    int64_t cell_host[kWindowSegsMax] = {};   ///< a segment's first cell when it has no cell0 pointer
    KvInt8 q8[kWindowSegsMax] = {};
    KvFar far_kv[kWindowSegsMax] = {};
};
void attn_qk_prepare_segs(const float* q_full, const float* k, const float* v, const float* q_norm, const float* k_norm,
                          float eps, const RopeSpec& rope, const int32_t* pos, int n_head, int n_kv, float* q_out,
                          const PrepSegs& segs, void* stream, int hd = 256, bool gated = true, int64_t cap = 0);
/// The prompt chunk's form: BF16 q_full (gated, hd 256), k and v; BF16 q_out; the cache at cells cell0 + t.
void attn_qk_prepare_bf16(const uint16_t* q_full, const uint16_t* k, const uint16_t* v, const float* q_norm, const float* k_norm,
                          float eps, const RopeSpec& rope, const int32_t* pos, int64_t T, int n_head, int n_kv, uint16_t* q_out,
                          int64_t cell0, void* stream, KvInt8 q8, uint16_t* k_cache, uint16_t* v_cache, KvFar far_kv = {});
/// out[t][h][d] = attn[t][h][d] * sigmoid(q_full[t][h][hd + d])  (hd = 256).
void attn_gate(const float* attn, const float* q_full, float* out, int64_t T, int n_head, void* stream);
/// attn_gate's rows rounded to E4M3 for the out projection: codes [T][n_head * 256], scales[T] = amax / 448 per token
/// (prefill::fp8::quantize of attn_gate's output, bitwise).
void attn_gate_e4m3(const float* attn, const float* q_full, int64_t T, int n_head, uint8_t* codes, float* scales, void* stream);
void attn_gate_e4m3(const float* attn, const uint16_t* q_full, int64_t T, int n_head, uint8_t* codes, float* scales, void* stream);
void attn_gate_e4m3(const uint16_t* attn, const uint16_t* q_full, int64_t T, int n_head, uint8_t* codes, float* scales,
                    void* stream);
/// attn_gate's rows rounded to BF16 (out [T][n_head * 256]) and each token's largest |value| as stored (rowmax[T], for
/// prefill::fp4_dense::quantize_amax).
void attn_gate_bf16(const uint16_t* attn, const uint16_t* q_full, int64_t T, int n_head, uint16_t* out, float* rowmax,
                    void* stream);
void attn_gate_bf16(const float* attn, const uint16_t* q_full, int64_t T, int n_head, uint16_t* out, float* rowmax,
                    void* stream);

/// A block drafter's two-tap grouped dynamic convolution along a block's rows (DFlash 2):
/// out[t][c] = sum over o in {0, 1} of (base[o][c] + dyn[t][o * groups + c / group]) * x[t - o][c], x[-1] = 0.
/// x, out [T][H]; base [2][H]; dyn rows `ld_dyn` floats apart. `segs`: the rows are several sequences' (x[-1] = 0 at each
/// segment's first row), one launch.
void dyn_conv2(const float* x, const float* dyn, int64_t ld_dyn, const float* base, float* out, int64_t T, int64_t H,
               int group, void* stream, const WindowSegs* segs = nullptr);
/// dyn_conv2 added into `out` (bitwise dyn_conv2 then add_scaled without a scale).
void dyn_conv2_add(const float* x, const float* dyn, int64_t ld_dyn, const float* base, float* out, int64_t T, int64_t H,
                   int group, void* stream, const WindowSegs* segs = nullptr);
/// dyn_conv2's rows as bf16 rows [T][H] in `out` (bitwise dyn_conv2 then wgemm::pack).
void dyn_conv2_bf16(const float* x, const float* dyn, int64_t ld_dyn, const float* base, void* out, int64_t T, int64_t H,
                    int group, void* stream, const WindowSegs* segs = nullptr);
/// How candidate_path picks: temperature <= 0 the best score; above 0 a draw from softmax(score / temperature) on
/// Philox's draft stream at (seed, pos0 + position).  q_ids / q_p (optional, device [n][top]): the candidates and the
/// distribution the pick came from (one-hot at the best for an argmax pick), what speculative sampling keeps drafts by.
struct CandidateDraw {
    float temperature = 0.0f;
    uint64_t seed = 0;
    int64_t pos0 = 0;
    int32_t* q_ids = nullptr;
    float* q_p = nullptr;
};
/// A selector's shortlisted codebooks: pred and succ hold the listed tokens' rows only, token id's at row col_of[id]; a token
/// not listed (col_of -1) reads its row from pred_all / succ_all, the whole tables in memory the device reads (mapped host
/// memory).  The rows are the same values either way, so the scores are the same bits.  Null col_of: pred and succ are
/// the whole tables.
struct SelectorRows {
    const int32_t* col_of = nullptr;
    const uint16_t* pred_all = nullptr;
    const uint16_t* succ_all = nullptr;
};
/// A block drafter's candidate path (DFlash 2's selector): for positions 0 .. n-1 in turn, among the row's candidates
/// (rows of row_logprobs output, `top` each: ids and log probabilities) scored
/// logprob + sum_r pred[prev][r] * h[pos][r] * succ[cand][r], prev the pick before it (`anchor` first, device), one is
/// picked as `draw` says.  pred and succ: bf16 [vocab][rank]; h: fp32 [n][rank].  Writes ids[n] and conf[n] (the best
/// score's softmax share at temperature 1, whichever is picked).  `pairs` (device, candidate_path_pair_floats): every
/// predecessor's dots first, all positions at once, then a walk that only reads them - the same bits as the walk
/// alone (null) that computes each position's dots after the pick before it.  More positions than a grid's height: the
/// walk alone.
void candidate_path(const float* lp_rows, int stride, int top, const float* h, const uint16_t* pred, const uint16_t* succ,
                    int rank, const int32_t* anchor, int n, int32_t* ids, float* conf, const CandidateDraw& draw,
                    void* stream, const float* u_scale = nullptr, const float* c_scale = nullptr, float* pairs = nullptr,
                    const SelectorRows& sel = {});
size_t candidate_path_pair_floats(int n, int top);
/// candidate_path for `nslots` blocks in one launch: slot s takes lp_rows + s * lp_slot, h + s * h_slot, anchor + s *
/// anchor_slot and writes ids / conf at s * out_slot; every slot's result is that of its own candidate_path call.
/// When `draws` is non-null, slot s uses device array entry `draws[s]` (else default argmax draw, no q outputs).
void candidate_path_slots(const float* lp_rows, int stride, int top, const float* h, const uint16_t* pred,
                          const uint16_t* succ, int rank, const int32_t* anchor, int n, int32_t* ids, float* conf, int nslots,
                          int64_t lp_slot, int64_t h_slot, int64_t anchor_slot, int64_t out_slot, void* stream,
                          const SelectorRows& sel = {}, const CandidateDraw* draws = nullptr);

/// Compact UBTree proposal (up to 32 nodes, node 0 = anchor) built on the GPU from depth-conditioned bigram scores.
struct DraftTree {
    int32_t tokens[32];   // node 0 = anchor, nodes 1..n_nodes-1 = drafted tree tokens
    int32_t parent[32];   // parent[0] = -1, parent[i] in [0, i-1]
    int32_t depth[32];    // depth[0] = 0, depth[i] = depth[parent[i]] + 1
    uint32_t mask[32];    // bit j set iff j is an ancestor of i (including i)
    float edge_p[32];     // edge_p[0] = 1.0f, edge_p[i] = q(tokens[i] | parent[i])
    int32_t n_nodes;      // total nodes in [1, 32]
};

/// Build a best-first `n_nodes`-node UBTree (<= 32) from `max_depth` candidate rows (top <= 64) and depth scales.
/// `pairs` (device, candidate_path_pair_floats(max_depth, top), or null): scratch for every candidate pair's selector
/// dot, all computed at once; the tree is then built from them in a few microseconds instead of one block computing
/// each node's dots as it expands it. The same tree either way, bit for bit.
void candidate_tree(const float* lp_rows, int stride, int top, const float* h, const uint16_t* pred, const uint16_t* succ,
                    int rank, const int32_t* anchor, int max_depth, int n_nodes, DraftTree* out, void* stream,
                    const float* u_scale = nullptr, const float* c_scale = nullptr, float* pairs = nullptr);

/// Compact accepted tree path rows (`path[k] -> k` for `k = 1..L-1`, `path[k] >= k`) in `dacc` and all GDN `rec_*` buffers
/// in a single kernel launch.
struct TreePath {
    int32_t idx[32];
    int32_t len;
};
void compact_tree_rec(float* dacc, int H, float* rec_h, float* rec_qkv, float* rec_gate, float* rec_beta, int n_gdn,
                      int batch_stride, int C, int HV, TreePath path, void* stream);

/// Compact accepted tree KV cells (`pos0 + path.idx[k] -> pos0 + k`) across all attention layers in a single kernel launch.
struct KvCompactPlan {
    static constexpr int kMaxPlanes = 128;   // up to 32 attention layers x 4 planes (k, v, ks, vs)
    uint8_t* ptr[kMaxPlanes];
    size_t stride[kMaxPlanes];
    uint32_t bytes[kMaxPlanes];
    int n_planes;
};
void compact_tree_kv(const KvCompactPlan& plan, int64_t pos0, TreePath path, void* stream);

/// Output of GPU SpecInfer multi-child tree rejection sampling.
struct TreeVerifyOut {
    int32_t path[32];     // accepted node indices (path[0] = 0, length = len)
    int32_t tokens[32];   // accepted draft tokens + final bonus token (length = len)
    int32_t len;          // 1..T (accepted = len - 1)
};
/// SpecInfer multi-child rejection sampling over a verified DraftTree at temperature > 0.
void tree_verify_sample(const float* logits, int n_vocab, int T, const DraftTree* tree, const int32_t* fallback_picks,
                        float temperature, uint64_t seed, uint64_t counter, TreeVerifyOut* out, void* stream);

}  // namespace xolotl::kernels
