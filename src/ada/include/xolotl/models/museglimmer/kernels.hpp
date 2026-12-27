// include/xolotl/models/museglimmer/kernels.hpp - the Muse Glimmer kernels: the token embedding (an NVFP4 row and its
// weightless norm), the attention's per-head norms, rotary embedding and cache writes, attention over a sliding window's
// ring or a global layer's cells with the output gate, and the glue between the products (the post-sublayer norms and
// residuals, the SwiGLU of the prompt's MLP, the logits' multiplier and softcap).
//
// All activations are fp32 rows ([rows][width], row-major) and every pointer is device memory unless a comment says
// otherwise. A row's result never depends on how many rows share its call or where it sits among them. `stream` may be
// null (the call then synchronises).
#pragma once

#include "xolotl/model/batch_rows.hpp"
#include "xolotl/kernels/window_segs.hpp"

#include <cstddef>
#include <cstdint>

namespace xolotl::models::museglimmer {

constexpr int kRows = 16;          ///< rows of a decode window (one conversation's or a batch's): the products' columns
constexpr int kBatchRows = 64;     ///< the widest batch window
/// Rows of the batch windows of `sessions` sessions (model::batch_window_rows).
constexpr int window_rows(int sessions) { return model::batch_window_rows(sessions, kRows, kBatchRows); }
constexpr int kHeadDim = 128;      ///< every layer's head width
constexpr int kMaxHeads = 32;      ///< query heads a layer may have
constexpr int kMaxGroup = 16;      ///< query heads per key/value head

/// One attention layer's shape as the kernels see it.
struct LayerShape {
    int n_head = 0, n_kv = 0, hd = kHeadDim;
    int rot = 0;                        ///< rotated pairs: dims i and i + hd/2 for i < rot (0: a global layer, no rotation)
    int window = 0;                     ///< a sliding-window layer's window (a position sees the last `window`); 0: global
};

/// A layer kind's rotary angles as two tables of (cos, sin) float pairs, [256][hd / 2] for the position's low 8 bits and
/// [positions / 256][hd / 2] for the rest: the angle of position p and pair i is (p & ~255) f_i + (p & 255) f_i, so its
/// cos and sin are one product of the two entries (rope_tables).
struct RopeTab {
    const float* lo = nullptr;
    const float* hi = nullptr;
};
/// The tables of `positions` positions for head width hd, base `base`, the first `rot` pairs rotated (f_i =
/// base^(-2i / hd), computed in double): host arrays to upload, lo then hi.
void rope_tables(int hd, int rot, double base, int64_t positions, float* lo, float* hi);
inline size_t rope_lo_floats(int hd) { return (size_t) 256 * hd; }
inline size_t rope_hi_floats(int hd, int64_t positions) { return (size_t) ((positions + 255) / 256) * hd; }

/// The cache format. F16: fp16 values. F8: E4M3 values, unit scale (saturating). I8: signed 8-bit codes with an fp16
/// scale per 64 channels (the group's largest |value| / 127, the codes rounded to nearest even against it). N4: NVFP4 as
/// Meta publishes the KV cache: E2M1 codes, an E4M3 scale per 16 channels (the group's largest |value| / 6 rounded to
/// E4M3), no tensor scale; used by the global layers only (layer_kv), the window layers' rings stay fp16.
enum class KvType : int { F16 = 0, F8 = 1, I8 = 2, N4 = 3 };
/// --kv's word for the format.
constexpr const char* kv_name(KvType t) {
    return t == KvType::F8 ? "fp8" : t == KvType::I8 ? "int8" : t == KvType::N4 ? "nvfp4" : "fp16";
}
/// The format a layer's cells take under --kv `t`: N4 is a hybrid (the sliding-window layers keep fp16), the others apply to
/// every layer.
constexpr KvType layer_kv(KvType t, bool window) { return t == KvType::N4 && window ? KvType::F16 : t; }
/// Bytes of one code (I8, F8) or value (F16).
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr int kv_elem_bytes(KvType t) { return t == KvType::F16 ? 2 : 1; }
constexpr int kKvGroup = 64;   ///< I8: channels a scale
constexpr int kKvGroup4 = 16;  ///< N4: channels an E4M3 scale
/// Bytes of a cell (one position's keys, or values, of n_kv heads of hd): the codes [n_kv][hd], then for I8 the scales
/// [n_kv][hd / kKvGroup] (fp16), padded to 16 bytes. N4: the packed codes [n_kv][hd / 2] (channel 2i in byte i's low
/// nibble), then the scales [n_kv][hd / 16] (E4M3 bytes), padded to 16 bytes.
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr int64_t kv_cell_bytes(KvType t, int n_kv, int hd) {
    return t == KvType::I8   ? ((int64_t) n_kv * hd + (int64_t) n_kv * (hd / kKvGroup) * 2 + 15) / 16 * 16
           : t == KvType::N4 ? ((int64_t) n_kv * (hd / 2 + hd / kKvGroup4) + 15) / 16 * 16
                             : (int64_t) n_kv * hd * kv_elem_bytes(t);
}

/// One conversation's caches of a layer: [cap][n_kv][hd] each, position p in cell p % cap (a window layer's ring; a global
/// layer's cap is its context, so the cell is the position).
struct SegKv {
    void* k = nullptr;
    void* v = nullptr;
    int64_t cap = 0;
    /// Bytes from one cell to the next in `k` and in `v`: a conversation's caches in one range, a position's cells side by
    /// side (core::PooledKv::add_cells). 0: [cap][n_kv][hd] alone.
    int64_t cs = 0, vcs = 0;
};
/// Head `h`'s first element (of `eb` bytes) in cell `cell` of a cache of n_kv heads of `hd` elements, cells `cs` bytes apart
/// (0: end to end).
#if defined(__CUDACC__)
__host__ __device__
#endif
inline int64_t kv_elem(int64_t cs, int64_t cell, int n_kv, int h, int hd, int eb) {
    return cs ? cell * (cs / eb) + (int64_t) h * hd : (cell * n_kv + h) * hd;
}
/// The caches of the rows of one call: segment i's rows (at.row0[i]..) take c[i]'s; at.n = 0: every row takes c[0].
struct KvSegs {
    xolotl::kernels::WindowSegs at;
    SegKv c[xolotl::kernels::kWindowSegsMax];
};

/// A tree window's key table (decode only): row r's kTreeSlots entries at tree + r * kTreeSlots are [0] w0, the window's
/// first position, then [1 + j] the cell position holding the row's ancestor at position w0 + j (its own at its own
/// position). A row's keys before w0 sit at their positions as always; with the table a row writes its k and v at the cell
/// position of its own entry and reads the window's keys from its ancestors' cells, at the same positions in the same
/// tiles as a plain window whose rows are its path: a tree's row gets the bits of that window's row. Null: a row's keys
/// sit at their own positions.
constexpr int kTreeSlots = 1 + 64;
/// The cell position of key `key` of a row whose table is `t` (null: the key's own position).
#if defined(__CUDACC__)
__host__ __device__
#endif
inline int64_t tree_cell(const int32_t* t, int64_t key) {
    return t && key >= t[0] ? (int64_t) t[1 + (key - t[0])] : key;
}

/// The attention's preparation: per row and head, q and k normed without a weight (q then times q_scale), both rotated
/// at the row's position, v as projected; k and v written to the row's cache cell.
struct Prep {
    const float* q = nullptr;            ///< projection outputs: row r's heads at q + r * ldq (likewise k, v)
    const float* k = nullptr;
    const float* v = nullptr;
    int64_t ldq = 0, ldk = 0, ldv = 0;
    const int32_t* pos = nullptr;        ///< each row's position [rows]
    float q_scale = 1.f;                 ///< the queries' factor after their norm (the model's and the softmax's scale)
    RopeTab rope;
    float eps = 1e-5f;
    LayerShape sh;
    KvType kv_type = KvType::F16;
    float* q_out = nullptr;              ///< out: [rows][n_head][hd]
    KvSegs kv;
    const int32_t* tree = nullptr;       ///< the rows' key tables [rows][kTreeSlots] (kTreeSlots), or null
    /// decode: the keys a segment's last row reads before its own position (its window's, at most this many, the
    /// latest) are prefetched into L2 before the wait, so the attention after the prep finds them there (0: none)
    int64_t warm_keys = 0;
};
void attn_prep(const Prep& p, int rows, void* stream);

/// Attention of each row over its conversation's cells: a window layer's positions (pos - window, pos], a global
/// layer's [0, pos]; scores q . k (the scale is in q), softmax in fp32; the output times sigmoid(gate). The keys are
/// split in chunks by the row's own key count (so a row's bits do not depend on the other rows), each chunk a block, the
/// chunks merged by a second kernel. `max_keys` bounds every row's key count (the launch's grid; a captured window passes
/// a bound that holds for every replay).
struct Attn {
    const float* q = nullptr;            ///< [rows][n_head][hd], prepared
    const int32_t* pos = nullptr;
    const float* gate = nullptr;         ///< the gate projection: row r's [n_head * hd] at gate + r * ld_gate
    int64_t ld_gate = 0;
    LayerShape sh;
    KvType kv_type = KvType::F16;
    KvSegs kv;
    int64_t max_keys = 0;
    float* scratch = nullptr;            ///< attn_scratch_floats
    void* act = nullptr;                 ///< the gated output as the next product's bf16 rows (window_gemm.hpp)
    const int32_t* tree = nullptr;       ///< the rows' key tables [rows][kTreeSlots] (kTreeSlots), or null
};
/// A tree window's kept path into place: in every layer's caches (`n` layers, k and v), the cell of position w0 + path[k]
/// copied to the cell of w0 + k for k = 1 .. len - 1 in order (path[k] >= k and rising, so no source is overwritten
/// before it is read).
constexpr int kTreeLayers = 64;
struct TreeCompact {
    SegKv c[kTreeLayers];
    int n = 0;
    int32_t cell_bytes[kTreeLayers] = {};   ///< each layer's kv_cell_bytes
    int64_t w0 = 0;
    int32_t path[64];
    int len = 0;
};
void tree_compact(const TreeCompact& t, void* stream);
size_t attn_scratch_floats(int rows, int n_head, int hd);
void attn_decode(const Attn& a, int rows, void* stream);

/// The prompt attention: `rows` consecutive positions pos0.. of one conversation, each over the keys attn_decode gives it,
/// read from the cache (the rows' own keys written by attn_prep first: a window layer's ring holds the window and the
/// rows), flash style on the fp16 tensor cores (q, k, v and the probabilities rounded to fp16; fp32 products and
/// softmax), the output times sigmoid(gate). The key tiles sit on a fixed grid of positions, so a row's result does not
/// depend on the call's other rows.
struct AttnPrompt {
    const float* q = nullptr;            ///< [rows][n_head][hd], prepared
    int64_t pos0 = 0;
    const float* gate = nullptr;         ///< row r's [n_head * hd] at gate + r * ld_gate
    int64_t ld_gate = 0;
    LayerShape sh;
    KvType kv_type = KvType::F16;
    SegKv kv;
    float* out = nullptr;                ///< [rows][n_head][hd]
};
void attn_prompt(const AttnPrompt& a, int rows, void* stream);

// ---- glue -------------------------------------------------------------------------------------------------------------

/// out[r] = rms(row tokens[r] of an NVFP4_PLANES table [n_rows][width]) (no weight): the code times its UE4M3 group scale
/// times *scale (the table's FP32 tensor scale), then the weightless RMS norm (eps).
/// `norm` false: the rows as the table holds them, without the norm (the drafter's anchor and mask rows).
void embed_rows(const uint8_t* table, const float* scale, int64_t n_rows, const int32_t* tokens, int rows, int width, float eps,
                float* out, void* stream, bool norm = true);
/// x[r] += rms(y[r]) * w (the post-sublayer norm and the residual).
void add_norm(float* x, const float* y, const float* w, float eps, int rows, int width, void* stream);
/// add_norm, then rms(x[r]) * w_next (eps_next) as bf16 rows of window_gemm.hpp into `act`: the bits of add_norm followed
/// by wgemm::norm_pack, in one kernel.
void add_norm_pack(float* x, const float* y, const float* w, float eps, const float* w_next, float eps_next, void* act, int rows,
                   int width, void* stream);
/// The feed-forward's end: x = x + rms(mlp) * n_post (eps_post); with `next_w`, then the next step's input
/// rms(x) * next_w (eps): as bf16 rows of window_gemm.hpp into `act`, or as fp32 rows into `xn`.
struct FfnEnd {
    float* x = nullptr;
    const float* mlp = nullptr;
    const float* n_post = nullptr;
    float eps_post = 1e-8f, eps = 1e-5f;
    const float* next_w = nullptr;
    void* act = nullptr;
    float* xn = nullptr;
};
void ffn_end(const FfnEnd& f, int rows, int width, void* stream);
/// out[r][i] = cap * tanh(in[r][i] * mult / cap) for i < n: the head's rows (`ld_in` apart, its padding rows left out)
/// into the logits (`n` apart).
void softcap_rows(const float* in, int64_t ld_in, int rows, int64_t n, float mult, float cap, float* out, void* stream);

}  // namespace xolotl::models::museglimmer
