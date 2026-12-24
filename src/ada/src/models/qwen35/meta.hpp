// src/models/qwen35/meta.hpp - what a qwen35 pack's metadata says about the model: free of the runtime, so a CPU test
// can check it without linking the model.
#pragma once

#include "xolotl/artifact/gguf_reader.hpp"
#include "xolotl/dense/model.hpp"
#include "xolotl/kernels/nvfp4_planes.hpp"
#include "xolotl/model/adapter.hpp"

#include <initializer_list>
#include <string>

namespace xolotl::models::qwen35 {

constexpr int kTypeF32 = 0, kTypeQ8_0 = 8, kTypeBf16 = 30, kTypeNvfp4 = 40, kTypeF8 = 44, kTypeNvfp4Planes = 45;

/// Why `<base>.weight`, of tensor type `type` and rows x cols, is not a matrix the dense kernels read; empty when it is.
inline std::string linear_type_error(const std::string& base, uint32_t type, int64_t rows, int64_t cols) {
    if (type == kTypeNvfp4)
        return "qwen35: " + base + ".weight is NVFP4 in ggml blocks, from a pack older than NVFP4_PLANES: re-convert the "
               "pack (tools/convert/convert.py --checkpoint, docs/model-file.md)";
    if (type != kTypeQ8_0 && type != kTypeNvfp4Planes && type != kTypeF8)
        return "qwen35: " + base + ".weight is " + ggml_type_name(type) + "; the dense kernels read Q8_0, NVFP4_PLANES and F8_E4M3";
    if (type == kTypeNvfp4Planes && !kernels::nvfp4p::fits(rows, cols))
        return "qwen35: " + base + ".weight: NVFP4_PLANES of " + std::to_string(rows) + " x " + std::to_string(cols) +
               " (planes need rows in 128s and 64-value groups)";
    if (type == kTypeF8 && cols % 256 != 0)
        return "qwen35: " + base + ".weight: F8_E4M3 rows of " + std::to_string(cols) + " values (the kernels read multiples of 256)";
    return {};
}

/// The routed-expert variant (`qwen35moe`: the same layers with a routed-expert FFN) or the dense `qwen35`.
inline bool is_moe(const GgufFile& g) {
    const MetaValue* a = g.get("general.architecture");
    return a != nullptr && a->s == "qwen35moe";
}
inline const MetaValue* key(const GgufFile& g, const char* suffix) {
    return g.get(std::string(is_moe(g) ? "qwen35moe." : "qwen35.") + suffix);
}
inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = key(g, suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "qwen35" && arch->s != "qwen35moe") return "architecture is '" + arch->s + "', this adapter requires 'qwen35' or 'qwen35moe'";
    static constexpr const char* kMoeKeys[] = {"expert_count", "expert_used_count", "expert_feed_forward_length",
                                               "expert_shared_feed_forward_length"};
    static constexpr const char* kDenseKeys[] = {"feed_forward_length"};
    const bool moe = is_moe(g);
    for (const char* k : kMoeKeys)
        if (moe && key_u(g, k) == 0) return std::string("missing or zero qwen35moe.") + k;
    for (const char* k : kDenseKeys)
        if (!moe && key_u(g, k) == 0) return std::string("missing or zero qwen35.") + k;
    for (const char* k : {"block_count", "embedding_length", "attention.head_count",
                          "attention.head_count_kv", "attention.key_length", "rope.dimension_count", "ssm.state_size",
                          "ssm.group_count", "ssm.time_step_rank", "ssm.conv_kernel", "full_attention_interval"})
        if (key_u(g, k) == 0) return std::string("missing or zero qwen35.") + k;
    if (!g.get("tokenizer.ggml.tokens")) return "missing tokenizer.ggml.tokens";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = is_moe(g) ? "qwen35moe" : "qwen35";
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

/// The dense stack's geometry from the metadata; empty `err` when it is whole.
inline dense::Geometry geometry(const GgufFile& g, std::string& err) {
    dense::Geometry o;
    o.n_layers = (int) key_u(g, "block_count");
    o.n_embd = (int) key_u(g, "embedding_length");
    if (is_moe(g)) {   // the FFN dense kernels run is the shared expert; the routed experts are the layer's own
        o.moe_experts = (int) key_u(g, "expert_count");
        o.moe_used = (int) key_u(g, "expert_used_count");
        o.moe_ff = (int) key_u(g, "expert_feed_forward_length");
        o.n_ff = (int) key_u(g, "expert_shared_feed_forward_length");
    } else {
        o.n_ff = (int) key_u(g, "feed_forward_length");
    }
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) o.n_vocab = (int) t->count;
    o.n_head = (int) key_u(g, "attention.head_count");
    o.n_kv = (int) key_u(g, "attention.head_count_kv");
    o.head_dim = (int) key_u(g, "attention.key_length");
    o.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* e = key(g, "attention.layer_norm_rms_epsilon")) o.eps = (float) e->num();
    o.rope.rot = (int) key_u(g, "rope.dimension_count");
    if (const MetaValue* f = key(g, "rope.freq_base")) o.rope.theta = (float) f->num();
    // interleaved M-RoPE: pair i takes h when i % 3 == 1 and i < 3 sections[1], w when i % 3 == 2 and i < 3 sections[2]
    int sec[3] = {0, 0, 0};
    if (const MetaValue* s = key(g, "rope.dimension_sections"))
        for (size_t i = 0; i < 3 && i < s->items.size(); ++i) sec[i] = (int) s->items[i].u;
    if (sec[0] + sec[1] + sec[2] != o.rope.rot / 2) err = "rope.dimension_sections do not cover the rotary width";
    for (int i = 0; i < o.rope.rot / 2 && i < 64; ++i)
        o.rope.axis[i] = (int8_t) (i % 3 == 1 && i < 3 * sec[1] ? 1 : i % 3 == 2 && i < 3 * sec[2] ? 2 : 0);
    o.gdn_state = (int) key_u(g, "ssm.state_size");
    o.gdn_k_heads = (int) key_u(g, "ssm.group_count");
    o.gdn_v_heads = (int) key_u(g, "ssm.time_step_rank");
    o.gdn_conv = (int) key_u(g, "ssm.conv_kernel");
    o.gdn_gate = kernels::GdnGate::Silu;
    const int interval = (int) key_u(g, "full_attention_interval");
    const MetaValue* rec = key(g, "attention.recurrent_layers");
    if ((!rec || rec->items.size() != (size_t) o.n_layers) && interval <= 0) {
        if (err.empty()) err = "missing or zero full_attention_interval";
        return o;
    }
    for (int il = 0; il < o.n_layers; ++il) {
        const bool recurrent = rec && rec->items.size() == (size_t) o.n_layers ? rec->items[(size_t) il].u != 0
                                                                                : (il + 1) % interval != 0;
        o.kinds.push_back(recurrent ? dense::Mixer::Gdn : dense::Mixer::Attention);
    }
    if (err.empty()) err = o.check();
    return o;
}

}  // namespace xolotl::models::qwen35
