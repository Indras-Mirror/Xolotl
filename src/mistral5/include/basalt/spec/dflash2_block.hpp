// include/basalt/spec/dflash2_block.hpp - the DFlash 2 block drafter's passes as launch sequences, shared by the models
// that run one; each model keeps its weights, its products and its scratch in its own folder (the Ops below).
//
// The drafter (z-lab's DFlash2DraftModel): sliding-window layers whose attention and SwiGLU MLP each sit inside a
// two-tap grouped dynamic convolution along the block's rows (prepare on the normed input, finish on the sublayer's
// output; without convolutions, the plain DFlash layer). Its context is the target: a few target layers' rows,
// projected (fc) and normed (hidden_norm), keyed (k, k_norm, RoPE) and valued (v) into each drafter layer's ring at
// their positions. A block is the anchor and mask tokens at pos .. pos + B - 1; its queries read the ring's context
// and the block's own keys, written at the block's positions first.
//
// What differs between the models (the products' formats, the norms' kernels, the embedding and the head) comes in
// through `Ops`, a model's own struct with these members (`Kind` says which matrix the activations feed):
//   const void* norm(Kind k, int l, const X* x, const float* w, int rows)  the RMS norm of the residual's rows by w (into
//                                                       Scratch::xn when the model keeps them) readied for products of k
//   const void* act(Kind k, int l, const float* x, int cols, int rows)       x's rows readied for products of k
//   void prod(Kind k, int l, const void* act, float* y, int rows)            y = W_k act (ConvA, ConvF, O, Down)
//   void qkv(int l, const float* x, const void* act, float* q, float* k, float* v, int rows)
//   void swiglu(int l, const float* x, const void* act, float* h, int rows)  h = silu(gate act) * (up act)
//   void kv(int l, const void* act, float* k, float* v, int rows)            the context's keys and values
//   LayerVecs layer(int l)                                                  layer l's fp32 vectors
//   int ff()                                                                the MLP's width
// The kernels between the products are the shared ones (kernels/dense_ops.hpp, kernels/gqa_attn.hpp), so a model gets
// the same launches as any other for the same products.
#pragma once

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/window_segs.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace basalt::spec::dflash2 {

/// The matrix an activation feeds (a model picks its activation form by it).
enum class Kind { ConvA, Q, O, ConvF, Gate, Down, K };

/// The drafter's shape.
struct Shape {
    int H = 0;                 ///< the target's width (the drafter's rows)
    int n_head = 0, n_kv = 0, head_dim = 0;
    int conv_group = 0;        ///< channels per convolution group (0: no convolutions, the DFlash layer)
    int64_t ld_dyn = 0;        ///< floats between rows of the convolutions' kernel projections (4 H / conv_group)
    int window = 0;            ///< the attention's window
    float eps = 1e-6f;
    kernels::RopeSpec rope;    ///< plain positions over the whole head
    int groups() const { return conv_group > 0 ? H / conv_group : 0; }
};

/// The plain positions' rope of a drafter of head width `head_dim` and base `theta`.
inline kernels::RopeSpec block_rope(int head_dim, float theta) {
    kernels::RopeSpec r;
    r.rot = head_dim;
    r.theta = theta;
    return r;
}

/// A layer's fp32 vectors.
struct LayerVecs {
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const float *base_a = nullptr, *base_f = nullptr;   ///< the convolutions' base kernels [2][2][H]
};

/// A block pass's device buffers, R rows each: x the residual [R][H] (fp32, or BF16 rows with every add in fp32 rounded
/// once: X = uint16_t; the block's input embeddings on entry), xn
/// the normed rows, dyn [R][ld_dyn], bh [R][H] the convolutions' output, bq/bqo [R][n_head hd], bk/bv [R][n_kv hd],
/// battn the attention's scratch, bao [R][n_head hd] its output, tmp [R][H], h [R][ff]; bpos [R][3] each row's position.
template <class X>
struct Scratch {
    X* x = nullptr;
    float *xn = nullptr, *dyn = nullptr, *bh = nullptr;
    float *bq = nullptr, *bk = nullptr, *bv = nullptr, *bqo = nullptr, *battn = nullptr, *bao = nullptr;
    float *tmp = nullptr, *h = nullptr;
    const int32_t* bpos = nullptr;
};

/// One session's block in a pass: rows r0 .. r0 + B - 1 at positions pos .. pos + B - 1, its rings (layer l's keys and
/// values, [cap][n_kv][hd] fp16) and the lowest position its context still holds.
struct Seg {
    uint16_t* const* dk = nullptr;
    uint16_t* const* dv = nullptr;
    int64_t pos = 0;
    int B = 0;
    int64_t cap = 0;
    int64_t min_pos = 0;
    const int32_t* pos_dev = nullptr;   ///< a captured pass's position on the device (pos at capture), else null
};

/// The drafter's layers over a pass of S blocks (`segs`, rows r0[k] .. r0[k + 1] - 1 of block k, R rows in all) in
/// b.x, the input embeddings on entry, the last layer's residual on return. `cells`: the attention scratch's cells.
template <class Ops, class X>
void block_layers(Ops& ops, int n_layers, const Shape& sh, const Scratch<X>& b, const Seg* segs, int S, const int* r0, int R,
                  int64_t cells, cudaStream_t s) {
    const int H = sh.H, AQ = sh.n_head * sh.head_dim;
    const bool has_conv = sh.conv_group > 0;
    const int groups = sh.groups();
    // the dynamic convolution runs along each block's own rows into b.bh
    kernels::WindowSegs wsegs;
    wsegs.n = S;
    for (int k = 0; k <= S; ++k) wsegs.row0[k] = r0[k];
    const auto conv = [&](const float* x, const float* dyn, const float* base) {
        kernels::dyn_conv2(x, dyn, sh.ld_dyn, base, b.bh, R, H, sh.conv_group, s, &wsegs);
    };
    for (int l = 0; l < n_layers; ++l) {
        const LayerVecs D = ops.layer(l);
        // attention, optionally through the dynamic convolution (DFlash 2)
        if (has_conv) {
            ops.prod(Kind::ConvA, l, ops.norm(Kind::ConvA, l, b.x, D.attn_norm, R), b.dyn, R);
            conv(b.xn, b.dyn, D.base_a);
            ops.qkv(l, b.bh, ops.act(Kind::Q, l, b.bh, H, R), b.bq, b.bk, b.bv, R);
        } else {
            const void* aq = ops.norm(Kind::Q, l, b.x, D.attn_norm, R);
            ops.qkv(l, b.xn, aq, b.bq, b.bk, b.bv, R);
        }
        kernels::GqaWindowSeg gs[kernels::kWindowSegsMax];
        for (int k = 0; k < S; ++k) {
            const Seg& g = segs[k];
            const size_t q0 = (size_t) r0[k];
            kernels::attn_qk_prepare(b.bq + q0 * AQ, b.bk + q0 * sh.n_kv * sh.head_dim, b.bv + q0 * sh.n_kv * sh.head_dim,
                                     D.q_norm, D.k_norm, sh.eps, sh.rope, b.bpos + q0 * 3, g.B, sh.n_head, sh.n_kv,
                                     b.bqo + q0 * AQ, g.dk[l], g.dv[l], g.pos, s, sh.head_dim, false, g.cap, g.pos_dev);
            gs[k].k_cache = g.dk[l];
            gs[k].v_cache = g.dv[l];
            gs[k].pos0 = g.pos;
            gs[k].T = g.B;
            gs[k].hi = g.pos + g.B;
            gs[k].window = sh.window;
            gs[k].cap = g.cap;
            gs[k].min_pos = std::clamp<int64_t>(g.min_pos, 0, g.pos);   // context below min_pos is gone
            gs[k].pos_dev = g.pos_dev;
        }
        // every block's attention in one launch (a drafter's rows: the launch shape may differ from a lone block's)
        kernels::gqa_window_attn_segs(b.bqo, sh.n_head, sh.n_kv, sh.head_dim, gs, S, b.battn, cells, b.bao, s, true);
        ops.prod(Kind::O, l, ops.act(Kind::O, l, b.bao, AQ, R), b.tmp, R);
        if (has_conv) {
            conv(b.tmp, b.dyn + 2 * groups, D.base_a + 2 * H);
            kernels::add_scaled(b.x, b.bh, nullptr, (int64_t) R * H, s);
        } else {
            kernels::add_scaled(b.x, b.tmp, nullptr, (int64_t) R * H, s);
        }
        // the FFN, likewise
        if (has_conv) {
            ops.prod(Kind::ConvF, l, ops.norm(Kind::ConvF, l, b.x, D.ffn_norm, R), b.dyn, R);
            conv(b.xn, b.dyn, D.base_f);
            ops.swiglu(l, b.bh, ops.act(Kind::Gate, l, b.bh, H, R), b.h, R);
        } else {
            const void* fq = ops.norm(Kind::Gate, l, b.x, D.ffn_norm, R);
            ops.swiglu(l, b.xn, fq, b.h, R);
        }
        ops.prod(Kind::Down, l, ops.act(Kind::Down, l, b.h, ops.ff(), R), b.tmp, R);
        if (has_conv) {
            conv(b.tmp, b.dyn + 2 * groups, D.base_f + 2 * H);
            kernels::add_scaled(b.x, b.bh, nullptr, (int64_t) R * H, s);
        } else {
            kernels::add_scaled(b.x, b.tmp, nullptr, (int64_t) R * H, s);
        }
    }
}

/// The context of `n` rows at positions pos .. pos + n - 1 (bpos [n][3] on the device; pos_dev: a captured pass's
/// first position): `ctx_act`, the projected features normed by hidden_norm and readied for the keys' products (Ops::
/// norm or the model's own), through each layer's k and v into its ring (cap cells).
template <class Ops>
void context_layers(Ops& ops, int n_layers, const Shape& sh, const void* ctx_act, float* bk, float* bv, const int32_t* bpos,
                    int n, uint16_t* const* dk, uint16_t* const* dv, int64_t pos, int64_t cap, cudaStream_t s,
                    const int32_t* pos_dev = nullptr) {
    for (int l = 0; l < n_layers; ++l) {
        ops.kv(l, ctx_act, bk, bv, n);
        kernels::attn_qk_prepare(nullptr, bk, bv, nullptr, ops.layer(l).k_norm, sh.eps, sh.rope, bpos, n, 0, sh.n_kv, nullptr,
                                 dk[l], dv[l], pos, s, sh.head_dim, false, cap, pos_dev);
    }
}

/// One block's drafts from the head's rows: `lp` the log-probability rows of rows 1 .. B - 1 ([B - 1][kLogprobStride],
/// row_logprobs over the head's logits, top `top_k`), `sel` the selector's hidden projection of the same rows ([B - 1]
/// [rank]), the codebooks; the path through the candidates after the anchor (`anchor`, device) into ids / conf.
inline void draft_path(const float* hl, int nv, int B, const int32_t* tok, int top_k, float* lp, float* lp_scratch,
                       const float* sel, const uint16_t* pred, const uint16_t* succ, int rank, const int32_t* anchor,
                       int32_t* ids, float* conf, const kernels::CandidateDraw& draw, cudaStream_t s,
                       const float* u_scale = nullptr, const float* c_scale = nullptr) {
    kernels::row_logprobs(hl, B - 1, nv, tok, top_k, lp, lp_scratch, s);
    kernels::candidate_path(lp, kernels::kLogprobStride, top_k, sel, pred, succ, rank, anchor, B - 1, ids, conf, draw, s,
                            u_scale, c_scale);
}

}  // namespace basalt::spec::dflash2
