// src/models/museglimmer/drafter.hpp - Muse Glimmer's DFlash 2 drafter (the pack's dflash.* tensors, Meta's assistant
// release: tools/convert/checkpoint_museglimmer_drafter.py) on the main card beside the model.
//
// Its context: the residual after each of the model's layers 1, 13, 25, 37 and 49 (the taps), per row, projected by that
// layer's block of the feature projection as the layer ends (fc.J, NVFP4) and summed, then normed (hidden_norm) and, per
// drafter layer, keyed (k, k_norm, RoPE) and valued (v) into the session's ring of that layer at the row's position. Every
// row a window or a prompt chunk reads is committed: a rejected draft's row sits at a position the next block writes
// before it attends.
// A draft: one block of `block` rows at positions pos .. pos + block - 1, the anchor (the token at pos) then the mask
// token, each the model's NVFP4 embedding row without the model's embedding norm (the drafter was trained on the plain
// rows); the five layers (spec/dflash2_block.hpp: the shared passes, the products here on the window gemm, NVFP4 as
// released and the convolutions' BF16 kernel projections); rows 1 .. block - 1 normed (norm) and scored by the model's
// head (its plain rows, before the multiplier and softcap, as the release scores candidates); the selector's walk through
// each row's best candidates picks the drafts, each with its chance. The model checks every draft: drafts change only the speed.
#pragma once

#include "xolotl/kernels/dense_ops.hpp"
#include "xolotl/kernels/gqa_attn.hpp"
#include "xolotl/kernels/logprobs.hpp"
#include "xolotl/kernels/window_gemm.hpp"
#include "xolotl/spec/dflash2_block.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace xolotl::models::museglimmer {

struct DraftLayer {
    Mat q, k, v, o, gate, up, down;                      ///< NVFP4 planes as released
    const uint16_t *conv_a = nullptr, *conv_f = nullptr;  ///< BF16 [4 E / group][E]: the convolutions' kernel projections
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const float *base_a = nullptr, *base_f = nullptr;     ///< the convolutions' base kernels [2][2][E]
};

struct DraftWeights {
    DraftGeometry g;
    Mat fc[kTaps];                                        ///< tap j's block of the feature projection [E][E]
    const float *hidden_norm = nullptr, *norm = nullptr;
    const uint16_t* sel_h = nullptr;                      ///< BF16 [rank][E]
    const uint16_t *pred = nullptr, *succ = nullptr;      ///< BF16 [vocab][rank]
    std::vector<DraftLayer> layers;
    uint64_t bytes = 0;
};

/// A ring's cells: the window and a block past it (a block's own cells never cover a position the window still reads).
inline int64_t draft_ring_cells(const DraftGeometry& d) { return (int64_t) d.window + 64; }
/// One session's rings, in bytes (fp16 keys and values of every drafter layer).
inline uint64_t draft_ring_bytes(const DraftGeometry& d) {
    return (uint64_t) d.layers * 2 * draft_ring_cells(d) * d.n_kv * d.hd * 2;
}

/// The drafter's scratch beside a forward's (Shared's, R rows): the taps' sum and a block's buffers.
struct DraftScratch {
    float* dacc = nullptr;       ///< [R][E] the taps' projected sum of the window's rows
    float* dtmp = nullptr;       ///< [R][E] a tap's product before it is added
    void* dact = nullptr;        ///< bf16 rows [R][E] of a tap, then of the context's normed rows
    float *dk = nullptr, *dv = nullptr;   ///< [R][n_kv hd] the context's keys and values before their prep
    int32_t* cpos = nullptr;     ///< [R][3] the context rows' positions
    // a block (kRows rows)
    float *x = nullptr, *xn = nullptr, *dyn = nullptr, *bh = nullptr, *bq = nullptr, *bk = nullptr, *bv = nullptr;
    float *bqo = nullptr, *battn = nullptr, *bao = nullptr, *tmp = nullptr, *h = nullptr;
    void *act = nullptr, *act_h = nullptr;   ///< bf16 rows of the products' inputs [kRows][max(E, qd, ff)]
    float* hraw = nullptr;                   ///< the head's rows [kRows][vocab rows]
    float *sel = nullptr, *lp = nullptr, *lp_scratch = nullptr;
    float* pairs = nullptr;                  ///< a block's selector dots of every candidate pair (candidate_path_pair_floats)
    float* tree_pairs = nullptr;             ///< the same for the tree beside the path, on the tree's stream
    int32_t *tok = nullptr, *bpos = nullptr;
    int64_t att_cells = 0;
};

/// A session's drafter: its rings, what they hold, and its last block's drafts.
constexpr int kTreeNodes = 32;   ///< a draft tree's nodes at most (kernels::DraftTree)
/// The tree's edge scores are the selector's terms over this temperature: its stated chances run high (an edge stated 0.6
/// is kept about a third of the time), so the softer scores spend the tree's nodes on alternatives near the root more and
/// on long paths less, which keeps more tokens a window. Only which drafts are verified changes.
constexpr float kTreeTemp = 1.0f / 0.6f;

struct DraftState {
    std::vector<uint16_t*> dk, dv;   ///< [layer] fp16 [cells][n_kv][hd], position p in cell p % cells
    int64_t cells = 0;
    int64_t from = 0;                ///< the lowest position the rings hold for this conversation
    int64_t end = 0;                 ///< the position after the last committed row
    int32_t* anchor = nullptr;       ///< device: the block's anchor
    int32_t* ids = nullptr;          ///< device [kRows]: the drafts
    float* conf = nullptr;           ///< device [kRows]: their chances
    int32_t* ids_h = nullptr;        ///< pinned copies
    float* conf_h = nullptr;
    int32_t* tok_h = nullptr;        ///< pinned staging: a block's tokens [kRows], positions [kRows][3], a commit's positions
    int32_t* pos_h = nullptr;
    int32_t* cpos_h = nullptr;       ///< [kBatchRows][3]
    int pending = 0;                 ///< drafts the last draft_begin started
    /// The block's drafts as a best-first tree (kernels::candidate_tree over the same candidates, the anchor its root): a
    /// solo window's drafts are its first nodes (draft_end), verified as a tree (tree_window). Device, then its pinned copy.
    kernels::DraftTree* tree = nullptr;
    kernels::DraftTree* tree_h = nullptr;
    float* tree_scale = nullptr;     ///< device [2][kTreeNodes]: candidate_tree's unary and coupling scales by depth
    bool tree_ready = false;         ///< tree_h holds the last draft_begin's tree
    int tree_offered = 0;            ///< the nodes after the root that draft_end offered
    cudaStream_t tree_stream = nullptr;   ///< the tree's walk beside the path's
    cudaEvent_t tree_go = nullptr, tree_done = nullptr;
    ~DraftState() {
        if (tree_go) cudaEventDestroy(tree_go);
        if (tree_done) cudaEventDestroy(tree_done);
        if (tree_stream) cudaStreamDestroy(tree_stream);
    }
};


inline spec::dflash2::Shape draft_shape(const Geometry& g) {
    const DraftGeometry& d = g.draft;
    spec::dflash2::Shape sh;
    sh.H = g.n_embd;
    sh.n_head = d.n_head;
    sh.n_kv = d.n_kv;
    sh.head_dim = d.hd;
    sh.conv_group = d.conv_group;
    sh.ld_dyn = 4 * (int64_t) g.n_embd / d.conv_group;
    sh.window = d.window;
    sh.eps = d.eps;
    sh.rope = spec::dflash2::block_rope(d.hd, d.rope_base);
    return sh;
}

// The drafter's products on the window gemm (spec/dflash2_block.hpp's Ops): the NVFP4 projections as released against
// bf16 rows, the convolutions' BF16 kernel projections likewise.
struct DraftOps {
    const DraftWeights& w;
    const Geometry& g;
    void* abuf;                 // the products' bf16 rows
    float* xn;                  // the normed fp32 rows (the convolutions read them)
    const kernels::wgemm::Workspace& ws;
    cudaStream_t s;
    PromptPath* tiles = nullptr;   // a lone session's block of a GGUF drafter: its products on the prompt path's tiles

    spec::dflash2::LayerVecs layer(int l) const {
        const DraftLayer& L = w.layers[(size_t) l];
        return {L.attn_norm, L.ffn_norm, L.q_norm, L.k_norm, L.base_a, L.base_f};
    }
    int ff() const { return w.g.n_ff; }
    const void* norm(spec::dflash2::Kind, int, const float* x, const float* nw, int R) {
        kernels::wgemm::norm_pack(x, nw, w.g.eps, g.n_embd, R, abuf, xn, s);
        return abuf;
    }
    const void* act_of(const float* x, int cols, int R) {
        kernels::wgemm::pack(x, cols, cols, R, abuf, s);
        return abuf;
    }
    const void* act(spec::dflash2::Kind, int, const float* x, int cols, int R) { return act_of(x, cols, R); }
    static kernels::wgemm::Matrix mat(const Mat& m, float* y, int64_t ld) { return {m.w, m.rows, m.scale, y, ld}; }
    void run(kernels::wgemm::Call& c, const void* a, int R) { kernels::wgemm::gemm(c, a, R, ws, s); }
    void prod(spec::dflash2::Kind k, int l, const void* a, float* y, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        kernels::wgemm::Call c;
        if (k == spec::dflash2::Kind::ConvA || k == spec::dflash2::Kind::ConvF) {
            const int64_t dyn = 4 * (int64_t) g.n_embd / w.g.conv_group;
            c.fmt = kernels::wgemm::Format::Bf16;
            c.K = g.n_embd;
            c.m[0] = {(const uint8_t*) (k == spec::dflash2::Kind::ConvA ? L.conv_a : L.conv_f), dyn, nullptr, y, dyn};
        } else {
            const Mat& m = k == spec::dflash2::Kind::O ? L.o : L.down;
            if (m.native() && tiles) return tiles->window_product(m, a, y, R, s);
            if (m.native()) return native_product(m, a, y, R, ws, s);
            c.fmt = kernels::wgemm::Format::Nvfp4;
            c.K = m.K;
            c.m[0] = mat(m, y, m.rows);
        }
        run(c, a, R);
    }
    void qkv(int l, const float*, const void* a, float* q, float* k, float* v, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        kernels::wgemm::Call c;
        c.fmt = kernels::wgemm::Format::Nvfp4;
        c.K = g.n_embd;
        if (L.q.native() && tiles) {
            tiles->window_product(L.q, a, q, R, s);
            tiles->window_product(L.k, a, k, R, s);
            return tiles->window_product(L.v, a, v, R, s);
        }
        if (L.q.native()) {
            native_product(L.q, a, q, R, ws, s);
            native_product(L.k, a, k, R, ws, s);
            return native_product(L.v, a, v, R, ws, s);
        }
        c.m[0] = mat(L.q, q, L.q.rows);
        c.m[1] = mat(L.k, k, L.k.rows);
        c.m[2] = mat(L.v, v, L.v.rows);
        c.n = 3;
        run(c, a, R);
    }
    void swiglu(int l, const float*, const void* a, float* h, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        kernels::wgemm::Call c;
        c.fmt = kernels::wgemm::Format::Nvfp4;
        c.K = g.n_embd;
        if (L.gate.native() && tiles) {
            float *gate = ws.partial, *up = gate + L.gate.rows * R;
            tiles->window_product(L.gate, a, gate, R, s);
            tiles->window_product(L.up, a, up, R, s);
            return kernels::swiglu_scaled(gate, up, nullptr, nullptr, h, R, L.gate.rows, L.gate.rows, s);
        }
        if (L.gate.native()) return native_swiglu(L.gate, L.up, a, nullptr, h, R, ws, s);
        c.m[0] = mat(L.gate, h, L.gate.rows);
        c.m[1] = mat(L.up, nullptr, L.up.rows);
        c.n = 2;
        c.epi = kernels::wgemm::Epilogue::SwiGLU;
        run(c, a, R);
    }
    void kv(int l, const void* a, float* k, float* v, int n) {
        const DraftLayer& L = w.layers[(size_t) l];
        kernels::wgemm::Call c;
        c.fmt = kernels::wgemm::Format::Nvfp4;
        c.K = g.n_embd;
        if (L.k.native()) {
            native_product(L.k, a, k, n, ws, s);
            return native_product(L.v, a, v, n, ws, s);
        }
        c.m[0] = mat(L.k, k, L.k.rows);
        c.m[1] = mat(L.v, v, L.v.rows);
        c.n = 2;
        run(c, a, n);
    }
};

// rows' positions pos .. pos + n - 1 as [n][3] (every axis the same) in pinned `h`, then on the device in `d`
inline void upload_positions(int32_t* h, int32_t* d, int n, int64_t pos, cudaStream_t s) {
    for (int t = 0; t < n; ++t) h[t * 3] = h[t * 3 + 1] = h[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(d, h, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s);
}

// What the rings hold once rows pos .. pos + n - 1 are committed: a jump past the last row, a rewind below the first or
// a new conversation leave only these.
inline void note_commit(DraftState& ds, int64_t pos, int n) {
    if (pos == 0 || pos > ds.end || pos < ds.from) ds.from = pos;
    ds.end = pos + n;
}

/// The scratch for a forward of R rows, one allocation each through `a` (bytes -> pointer; a counting `a` sizes it).
template <class A>
void lay_draft(DraftScratch& s, const Geometry& g, int64_t R, A&& a) {
    const DraftGeometry& d = g.draft;
    // a pass's blocks side by side (batch_draft.cpp): R rows; a block's draft path at a time: kRows
    const int64_t E = g.n_embd, B = R, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    auto i = [&](int64_t n) { return (int32_t*) a((size_t) n * 4); };
    s.dacc = f(R * E), s.dtmp = f(R * E);
    s.dact = a((size_t) R * E * 2);
    s.dk = f(R * kd), s.dv = f(R * kd);
    s.cpos = i(R * 3);
    s.x = f(B * E), s.xn = f(B * E), s.dyn = f(B * 4 * E / d.conv_group), s.bh = f(B * E);
    s.bq = f(B * qd), s.bk = f(B * kd), s.bv = f(B * kd), s.bqo = f(B * qd), s.bao = f(B * qd), s.tmp = f(B * E), s.h = f(B * d.n_ff);
    s.att_cells = draft_ring_cells(d);
    s.battn = f((int64_t) kernels::gqa_decode_scratch_floats(s.att_cells, (int) B, d.n_head, d.hd));
    s.act = a((size_t) B * std::max<int64_t>({E, qd, d.n_ff}) * 2);
    s.act_h = a((size_t) B * d.n_ff * 2);
    s.hraw = f(B * g.vocab_rows());
    s.sel = f(B * d.rank);
    s.lp = f(kRows * kernels::kLogprobStride);
    s.lp_scratch = f((int64_t) kernels::row_logprobs_scratch_floats(kRows, g.n_vocab));
    s.pairs = f((int64_t) kernels::candidate_path_pair_floats((int) B, d.top_k));
    s.tree_pairs = f((int64_t) kernels::candidate_path_pair_floats((int) B, d.top_k));
    s.tok = i(B), s.bpos = i(B * 3);
}

}  // namespace xolotl::models::museglimmer
