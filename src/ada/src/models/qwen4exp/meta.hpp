// src/models/qwen4exp/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "xolotl/artifact/gguf_reader.hpp"
#include "xolotl/model/adapter.hpp"
#include "xolotl/models/qwen4exp/decode/layout.hpp"
#include "xolotl/models/qwen4exp/shape.hpp"
#include "xolotl/models/qwen4exp/kernels/ngram.hpp"

#include <string>

namespace xolotl::models::qwen4exp {

/// The index of the shape (Flash-Next's, Qwen4-MoE's, ...) a geometry's widths make, or -1 when they are none of them.
inline int shape_of(const core::ModelGeometry& g) {
    for (int i = 0; i < kShapeCount; ++i) {
        const Shape& s = kShapes[i];
        // a dense model has no experts: its feed-forward width is its own, not the shape's expert width
        if (s.embd == g.n_embd && s.heads == g.n_head && s.gdn_v == g.ssm_v_heads && s.idx_dim == g.idx_key_dim &&
            s.lr == g.hc_lr && (g.dense() || s.ff == g.n_ff))
            return i;
    }
    return -1;
}

/// Makes the geometry's shape the one the kernels and planners run on (after `geometry_from_meta` accepted it).
inline void select_shape(const core::ModelGeometry& g) {
    if (const int i = shape_of(g); i >= 0) active_shape_index_ref() = i;
}

/// The geometry a pack's metadata states.  The layer count, the expert count and the top-k are the pack's own; the widths
/// that make a shape (hidden size, attention heads, GDN value heads, indexer width, expert width, hyper-connection rank)
/// must be one of the built shapes together; every other width is a kernel contract, so a pack whose metadata names another one is refused
/// here with the key and the width the kernels are built for, instead of running a kernel on a shape it does not
/// take.  A key the pack leaves out keeps the model's width (older packs name fewer keys).
template <class Meta>   // a GgufFile, or anything with `const MetaValue* get(const char*) const`
inline std::string geometry_from_meta(const Meta& g, core::ModelGeometry& out) {
    const core::ModelGeometry built;   // what the kernels are built for
    out = built;
    struct Field {
        const char* key;
        int64_t* into;
        int64_t builtin;
        bool free;                     // the pack's own, or part of the shape (checked together below)
    };
    const Field fields[] = {
        {"qwen4exp.block_count", &out.n_layers, built.n_layers, true},
        {"qwen4exp.expert_count", &out.n_expert, built.n_expert, true},
        {"qwen4exp.embedding_length", &out.n_embd, built.n_embd, true},
        {"qwen4exp.attention.head_count", &out.n_head, built.n_head, true},
        {"qwen4exp.attention.head_count_kv", &out.n_head_kv, built.n_head_kv, false},
        {"qwen4exp.attention.key_length", &out.head_dim, built.head_dim, false},
        {"qwen4exp.full_attention_interval", &out.qsa_interval, built.qsa_interval, false},
        {"qwen4exp.ssm.state_size", &out.ssm_state_size, built.ssm_state_size, false},
        {"qwen4exp.ssm.group_count", &out.ssm_k_heads, built.ssm_k_heads, false},
        {"qwen4exp.ssm.time_step_rank", &out.ssm_v_heads, built.ssm_v_heads, true},
        {"qwen4exp.ssm.conv_kernel", &out.ssm_d_conv, built.ssm_d_conv, false},
        {"qwen4exp.attention.indexer.head_count", &out.idx_q_heads, built.idx_q_heads, false},
        {"qwen4exp.attention.indexer.key_length", &out.idx_key_dim, built.idx_key_dim, true},
        {"qwen4exp.attention.indexer.top_k", &out.idx_top_k, built.idx_top_k, true},
        {"qwen4exp.rope.dimension_count", &out.n_rot, built.n_rot, false},
        {"qwen4exp.hyper_connection.count", &out.hc, built.hc, false},
        {"qwen4exp.hyper_connection.low_rank", &out.hc_lr, built.hc_lr, true},
        {"qwen4exp.expert_feed_forward_length", &out.n_ff, built.n_ff, true},
        {"qwen4exp.expert_used_count", &out.n_expert_used, built.n_expert_used, true},
    };
    std::string refused;
    for (const Field& f : fields) {
        const MetaValue* v = g.get(f.key);
        if (!v) continue;
        *f.into = (int64_t) v->u;
        if (!f.free && *f.into != f.builtin)
            refused += std::string(refused.empty() ? "" : "; ") + f.key + " = " + std::to_string(*f.into) +
                       ", the kernels are built for " + std::to_string(f.builtin);
    }
    if (const MetaValue* nn = g.get("qwen4exp.nextn_predict_layers")) {
        const int64_t nextn = (int64_t) nn->u;
        if (nextn > 0 && out.n_layers > nextn && (out.n_layers - nextn) % out.qsa_interval == 0)
            out.n_layers -= nextn;
    }
    // a dense model: no expert_count (llama.cpp writes none), its feed-forward width in feed_forward_length
    if (!g.get("qwen4exp.expert_count")) out.n_expert = 0;
    if (out.n_expert == 0) {
        if (const MetaValue* v = g.get("qwen4exp.feed_forward_length")) out.n_ff = (int64_t) v->u;
        else refused += std::string(refused.empty() ? "" : "; ") + "no qwen4exp.expert_count and no qwen4exp.feed_forward_length";
    }
    if (shape_of(out) < 0) {
        const auto widths = [](int64_t e, int64_t h, int64_t v, int64_t i, int64_t f, int64_t r) {
            return "(" + std::to_string(e) + ", " + std::to_string(h) + ", " + std::to_string(v) + ", " + std::to_string(i) + ", " +
                   std::to_string(f) + ", " + std::to_string(r) + ")";
        };
        std::string built_in;
        for (const Shape& s : kShapes)
            built_in += (built_in.empty() ? "" : ", ") + widths(s.embd, s.heads, s.gdn_v, s.idx_dim, s.ff, s.lr);
        refused += std::string(refused.empty() ? "" : "; ") + "the widths (hidden, heads, GDN value heads, indexer, expert, " +
                   "hyper-connection rank) " + widths(out.n_embd, out.n_head, out.ssm_v_heads, out.idx_key_dim, out.n_ff, out.hc_lr) +
                   " are none of the built shapes: " + built_in;
    }
    if (const MetaValue* v = g.get("qwen4exp.attention.compress_ratios")) {
        for (const MetaValue& r : v->items)
            if (r.u != 0) {
                out.idx_block = (int64_t) r.u;
                break;
            }
        if (out.idx_block != built.idx_block)
            refused += std::string(refused.empty() ? "" : "; ") + "qwen4exp.attention.compress_ratios = " +
                       std::to_string(out.idx_block) + ", the kernels are built for " + std::to_string(built.idx_block);
    }
    // the router and GDN gate knobs (a pack that leaves them out is Flash-Next's: renormalised weights, sigmoid gate)
    if (const MetaValue* v = g.get("qwen4exp.expert_weights_norm")) out.norm_topk = v->u != 0;
    if (const MetaValue* v = g.get("qwen4exp.ssm.output_gate_activation")) {
        if (v->s == "silu") out.gdn_gate_silu = true;
        else if (v->s != "sigmoid")
            refused += std::string(refused.empty() ? "" : "; ") + "qwen4exp.ssm.output_gate_activation = '" + v->s +
                       "', the engine knows sigmoid and silu";
    }
    // the per-layer embeddings: one layer, a row width and an end id, all the pack's own
    if (const MetaValue* v = g.get("qwen4exp.ple.layers")) {
        if (v->items.size() > 1)
            refused += std::string(refused.empty() ? "" : "; ") + "qwen4exp.ple.layers names " +
                       std::to_string(v->items.size()) + " layers, the engine feeds one";
        else if (v->items.size() == 1)
            out.ple_layer = (int64_t) v->items[0].u;
    }
    if (const MetaValue* v = g.get("qwen4exp.embedding_length_per_layer_input")) out.ple_dim = (int64_t) v->u;
    if (const MetaValue* v = g.get("qwen4exp.ple.eos_token_id")) out.ple_eos = (int64_t) v->u;
    if (const MetaValue* v = g.get("qwen4exp.ple.layers"); v && !v->items.empty()) {
        // the per-layer embeddings feed layer 1 (the prompt path and the verify window join them there); a token's sixteen
        // table rows make one hidden-wide vector (the value projection is square), and the block is built for 2560 and 2048
        const bool width_ok = out.ple_dim * kernels::PLE_N_HEADS == out.n_embd && out.ple_dim % 32 == 0 &&
                              out.ple_dim <= kernels::PLE_HEAD_DIM && (out.n_embd == 2560 || out.n_embd == 2048);
        if (out.ple_layer != 1 || !width_ok)
            refused += std::string(refused.empty() ? "" : "; ") + "the per-layer embeddings (layer " +
                       std::to_string(out.ple_layer) + ", rows of " + std::to_string(out.ple_dim) + ", hidden " +
                       std::to_string(out.n_embd) + ") are built for layer 1, sixteen rows of a sixteenth of a 2560 or 2048 hidden size";
    }
    if (out.idx_top_k % out.idx_block != 0)
        refused += std::string(refused.empty() ? "" : "; ") + "qwen4exp.attention.indexer.top_k is not whole blocks";
    out.ssm_conv_channels = 2 * out.ssm_state_size * out.ssm_k_heads + out.ssm_state_size * out.ssm_v_heads;
    out.ssm_value_dim = out.ssm_state_size * out.ssm_v_heads;
    if (const MetaValue* v = g.get("qwen4exp.expert_shared_feed_forward_length"); v && !out.dense())
        if ((int64_t) v->u != out.n_ff)
            refused += std::string(refused.empty() ? "" : "; ") + "qwen4exp.expert_shared_feed_forward_length = " +
                       std::to_string(v->u) + ", it must equal the routed experts' width " + std::to_string(out.n_ff);
    // the engine's per-token expert buffers (the peers' entries, the hit scratch) hold up to 10 picks, Flash-Next's top-k
    if (!out.dense() && (out.n_expert_used < 1 || out.n_expert_used > 10 || out.n_expert_used > out.n_expert))
        refused += std::string(refused.empty() ? "" : "; ") + "qwen4exp.expert_used_count = " + std::to_string(out.n_expert_used) +
                   ", the engine picks 1 to 10 of the layer's " + std::to_string(out.n_expert) + " experts";
    if (out.n_layers % out.qsa_interval != 0)
        refused += std::string(refused.empty() ? "" : "; ") + "the layer count is not whole groups of " +
                   std::to_string(out.qsa_interval);
    return refused;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "qwen4exp") return "architecture is '" + arch->s + "', this adapter requires 'qwen4exp'";
    for (const char* key : {"qwen4exp.block_count", "qwen4exp.embedding_length", "qwen4exp.attention.head_count",
                            "qwen4exp.attention.head_count_kv"})
        if (!g.get(key)) return std::string("missing ") + key;
    core::ModelGeometry geometry;
    return geometry_from_meta(g, geometry);
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    core::ModelGeometry geometry;
    geometry_from_meta(g, geometry);
    model::ModelDesc d;
    d.arch = "qwen4exp";
    d.n_layers = geometry.n_layers;
    d.n_embd = geometry.n_embd;
    d.n_expert = geometry.n_expert;
    d.n_expert_used = geometry.dense() ? 0 : geometry.n_expert_used;
    d.n_ff_exp = geometry.n_ff;
    d.n_vocab = 248320;
    return d;
}

}  // namespace xolotl::models::qwen4exp
