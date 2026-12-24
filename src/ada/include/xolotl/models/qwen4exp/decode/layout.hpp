// include/xolotl/models/qwen4exp/decode/layout.hpp - the model's tensor LAYOUT, resolved by name and checked against the kernels.
//
// `WeightTable` answers "where are the bytes".  This answers "is this the tensor I think it is", and it is
// the layer where the model file and a kernel disagree - which is the failure this project keeps paying for.  Two
// examples, both real:
//
//   * sizing the indexer key store from `indexer.head_count = 4` counts QUERY heads.  The cached key is ONE
//     shared head of 128 (`indexer.k_proj` is [2560, 128]), so that term is 4x too big, and the error is
//     easy to miss because it moves in the direction that TIGHTENS the budget.
//   * the model definition and the tensor manifest agree on every dimension here, but nothing CHECKED that a
//     named tensor had the shape the kernel reading it assumes.
//
// So this header does two things: it names the tensors per layer type, and it asserts every shape the
// kernels depend on.  A mismatch is reported with the tensor name, the shape found and the shape required,
// at LOAD time - not as a wrong number inside a GEMV at token 4000.
#pragma once

#include "xolotl/core/weights.hpp"

#include <cstdint>
#include <string>

namespace xolotl::core {

/// The model's geometry, taken from the model definition and the artifact's own metadata.  Every field here
/// is a number a kernel depends on, so a change is a change to a kernel contract and not a tuning knob.
struct ModelGeometry {
    int64_t n_embd = 2560;
    int64_t n_layers = 48;
    int64_t qsa_interval = 4;      ///< every 4th layer is full attention: layers 3, 7, ... 47

    // GDN (36 layers)
    int64_t ssm_state_size = 128;
    int64_t ssm_k_heads = 16;
    int64_t ssm_v_heads = 48;
    int64_t ssm_d_conv = 4;
    int64_t ssm_conv_channels = 10240;   ///< 2*128*16 + 128*48
    int64_t ssm_value_dim = 6144;        ///< 128 * 48

    // QSA (12 layers)
    int64_t n_head = 24;
    int64_t n_head_kv = 2;
    int64_t head_dim = 256;
    int64_t idx_q_heads = 4;
    int64_t idx_key_dim = 128;
    int64_t idx_top_k = 2048;      ///< the indexer's budget in cells (a whole number of blocks)
    int64_t idx_block = 4;         ///< cells pooled into one indexer key
    int64_t n_rot = 64;            ///< rotated dims of an attention head (and of the indexer head)

    // gated residual, on every layer
    int64_t hc = 4;
    int64_t hc_lr = 320;
    /// The forms the pack's weights are in (its sections and its tensors' types): the prompt path's readers follow them.
    bool native_dense = false;   ///< the dense projections are native GGUF blocks (no int8 copy)
    bool hc_bf16 = false;        ///< the hyper-connection matrices are BF16 (no int8 or FP8 copy)
    bool bf16_dense = false;     ///< a dense projection is a BF16 matrix (the prompt path's BF16 products need their buffer)

    // MoE, on every layer
    int64_t n_expert = 512;   ///< 0: a dense model
    int64_t n_ff = 640;
    int64_t n_expert_used = 10;   ///< experts the router picks per token (`expert_used_count`; a dense model keeps the default, unused)
    /// A dense model has no routed experts (`qwen4exp.expert_count` absent or 0): each layer's feed-forward is a gated MLP, `ffn_gate`,
    /// `ffn_up` and `ffn_down`, of width `n_ff` (`qwen4exp.feed_forward_length`).  A MoE model's `n_ff` is its experts' (and the shared
    /// expert's) width.  Nothing of the expert machinery (tiers, cache, pool, peers, profile, the experts section) exists for a dense one.
    bool dense() const { return n_expert == 0; }
    int64_t ffn_width() const { return n_ff; }   ///< the width of the gated MLP a layer runs besides its routed experts
    bool norm_topk = true;         ///< the router's ten weights are renormalised to sum to one (`expert_weights_norm`)

    bool gdn_gate_silu = false;    ///< the GDN output gate is silu(z); false: sigmoid(z) (`ssm.output_gate_activation`)

    // per-layer embeddings (PLE): the layer it feeds, the table's row width and the id that ends a document
    int64_t ple_layer = 1;
    int64_t ple_dim = 160;
    int64_t ple_eos = 248044;

    int64_t hc_dim() const { return hc * n_embd; }
    /// `layer % qsa_interval == qsa_interval - 1` is full attention.  Derived, not a second list.
    int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
};

/// True for the full-attention layers.  the model definition gives this twice over - `full_attention_interval
/// = 4` and an explicit `attention.compress_ratios` array - and this is the first of the two.
inline bool is_qsa_layer(const ModelGeometry& g, int64_t layer) {
    return layer % g.qsa_interval == g.qsa_interval - 1;
}

/// One layer's tensors, resolved by NAME.  `get("attn_qkv.weight")` looks up `blk.<layer>.attn_qkv.weight`
/// and returns null if the pack does not have it - a null is information, because a GDN layer has no
/// `attn_q` and a QSA layer has no `attn_qkv`.
///
/// Holds a reference to the table; the table must outlive it.
class LayerView {
public:
    LayerView(const WeightTable& table, int64_t layer) : table_(&table), layer_(layer) {}

    int64_t layer() const { return layer_; }
    std::string name(const char* suffix) const;
    const WeightRef* get(const char* suffix) const { return table_->find(name(suffix)); }

private:
    const WeightTable* table_;
    int64_t layer_;
};

/// The shape checks over every layer, plus the cross-layer properties: exactly 12 QSA layers at the right
/// indices, every GDN layer having the GDN set and no QSA tensor, and vice versa.  Returns the first failure.
bool check_all(const WeightTable& table, const ModelGeometry& g, std::string& err);

}  // namespace xolotl::core
