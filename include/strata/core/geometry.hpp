// include/strata/core/geometry.hpp - the model's geometry: one struct for the shape a model file declares and
// the shape the kernels are compiled for.
//
// A model file's geometry is read from its own metadata (`strata::read_geometry`, gguf_reader.hpp), and the
// engine passes that struct everywhere it needs a dimension.  The CUDA/HIP kernels still fix most of these
// numbers at compile time (`constexpr int N = 2560` and the like); `kCompiledGeometry` is that shape, written
// once, and each kernel that pins a number `static_assert`s it against this struct.  So a kernel and this file
// cannot drift apart without the build failing, and a model file of another shape is refused at load with the
// metadata key that differs (`strata::geometry_unsupported`) instead of mis-running.
//
// Dependency-free on purpose: the kernels include it.
#pragma once

#include "strata/artifact/model_family.hpp"

#include <cstdint>

namespace strata::core {

/// Every field is a number a kernel depends on, so a change to the compiled values is a change to a kernel
/// contract and not a tuning knob.  The defaults are Qwen3.8-Flash-Next's (qwen4exp), the shape the kernels
/// are compiled for; the GGUF key each field is read from is named beside it.
// The compiled shape is a BUILD PROFILE (Qwen4 day 0): every field below can be set at configure time with
// -DSTRATA_GEOMETRY_PROFILE=<file.cmake> (cmake/geometry/*.cmake; tools/qwen4/geometry_profile.py writes one from a
// checkpoint's config.json), which defines STRATA_GEOM_<FIELD>.  Unset fields keep Flash-Next's value, so a default
// build is the build it always was.  A kernel that cannot take a profile's value fails its static_assert at build time.
#ifndef STRATA_GEOM_N_EMBD
#define STRATA_GEOM_N_EMBD 2560
#endif
#ifndef STRATA_GEOM_N_LAYERS
#define STRATA_GEOM_N_LAYERS 48
#endif
#ifndef STRATA_GEOM_QSA_INTERVAL
#define STRATA_GEOM_QSA_INTERVAL 4
#endif
#ifndef STRATA_GEOM_SSM_STATE
#define STRATA_GEOM_SSM_STATE 128
#endif
#ifndef STRATA_GEOM_SSM_K_HEADS
#define STRATA_GEOM_SSM_K_HEADS 16
#endif
#ifndef STRATA_GEOM_SSM_V_HEADS
#define STRATA_GEOM_SSM_V_HEADS 48
#endif
#ifndef STRATA_GEOM_N_HEAD
#define STRATA_GEOM_N_HEAD 24
#endif
#ifndef STRATA_GEOM_N_HEAD_KV
#define STRATA_GEOM_N_HEAD_KV 2
#endif
#ifndef STRATA_GEOM_HEAD_DIM
#define STRATA_GEOM_HEAD_DIM 256
#endif
#ifndef STRATA_GEOM_N_ROT
#define STRATA_GEOM_N_ROT 64
#endif
#ifndef STRATA_GEOM_IDX_Q_HEADS
#define STRATA_GEOM_IDX_Q_HEADS 4
#endif
#ifndef STRATA_GEOM_IDX_KEY_DIM
#define STRATA_GEOM_IDX_KEY_DIM 128
#endif
#ifndef STRATA_GEOM_IDX_BLOCK
#define STRATA_GEOM_IDX_BLOCK 4
#endif
#ifndef STRATA_GEOM_HC
#define STRATA_GEOM_HC 4
#endif
#ifndef STRATA_GEOM_HC_LR
#define STRATA_GEOM_HC_LR 320
#endif
#ifndef STRATA_GEOM_N_EXPERT
#define STRATA_GEOM_N_EXPERT 512
#endif
#ifndef STRATA_GEOM_N_EXPERT_USED
#define STRATA_GEOM_N_EXPERT_USED 10
#endif
#ifndef STRATA_GEOM_N_FF
#define STRATA_GEOM_N_FF 640
#endif
#ifndef STRATA_GEOM_N_FF_SHEXP
#define STRATA_GEOM_N_FF_SHEXP STRATA_GEOM_N_FF
#endif

// The struct's defaults ARE the compiled shape (were Flash-Next's literals, so a default-constructed geometry in a
// profile build - generate.cpp's pack check, the rope setup - silently meant 48 layers / 512 experts on a 40 / 256 model).
struct ModelGeometry {
    int64_t n_embd = STRATA_GEOM_N_EMBD;          ///< embedding_length
    int64_t n_layers = STRATA_GEOM_N_LAYERS;          ///< block_count (the trunk; an in-file MTP block is counted in n_mtp_layers)
    int64_t qsa_interval = STRATA_GEOM_QSA_INTERVAL;       ///< full_attention_interval: every 4th layer is full attention, 3, 7, ... 47
    int64_t n_vocab = 248320;       ///< the length of tokenizer.ggml.tokens
    double rms_eps = 1e-6;          ///< attention.layer_norm_rms_epsilon

    // GDN (36 layers)
    int64_t ssm_state_size = STRATA_GEOM_SSM_STATE;        ///< ssm.state_size: the key head width, and the value head width
    int64_t ssm_k_heads = STRATA_GEOM_SSM_K_HEADS;            ///< ssm.group_count
    int64_t ssm_v_heads = STRATA_GEOM_SSM_V_HEADS;            ///< ssm.time_step_rank
    int64_t ssm_d_conv = 4;              ///< ssm.conv_kernel
    int64_t ssm_conv_channels = 2 * STRATA_GEOM_SSM_STATE * STRATA_GEOM_SSM_K_HEADS + STRATA_GEOM_SSM_STATE * STRATA_GEOM_SSM_V_HEADS;   ///< 2*128*16 + 128*48, derived
    int64_t ssm_value_dim = STRATA_GEOM_SSM_STATE * STRATA_GEOM_SSM_V_HEADS;        ///< ssm.inner_size, 128 * 48

    // QSA (12 layers)
    int64_t n_head = STRATA_GEOM_N_HEAD;            ///< attention.head_count
    int64_t n_head_kv = STRATA_GEOM_N_HEAD_KV;          ///< attention.head_count_kv
    int64_t head_dim = STRATA_GEOM_HEAD_DIM;         ///< attention.key_length (= attention.value_length)
    int64_t n_rot = STRATA_GEOM_N_ROT;             ///< rope.dimension_count: the rotated slice of head_dim and of idx_key_dim
    int64_t idx_q_heads = STRATA_GEOM_IDX_Q_HEADS;        ///< attention.indexer.head_count
    int64_t idx_key_dim = STRATA_GEOM_IDX_KEY_DIM;      ///< attention.indexer.key_length
    int64_t idx_block = STRATA_GEOM_IDX_BLOCK;          ///< the non-zero attention.compress_ratios entry: one pooled key per 4 cells
    int64_t idx_top_k = 2048;       ///< attention.indexer.top_k: cells of selection budget

    // gated residual, on every layer
    int64_t hc = STRATA_GEOM_HC;                 ///< hyper_connection.count
    int64_t hc_lr = STRATA_GEOM_HC_LR;            ///< hyper_connection.low_rank

    // MoE, on every layer
    int64_t n_expert = STRATA_GEOM_N_EXPERT;         ///< expert_count; pruned variants (GSQ-RCO Coder) ship fewer
    int64_t n_expert_used = STRATA_GEOM_N_EXPERT_USED;     ///< expert_used_count
    int64_t n_ff = STRATA_GEOM_N_FF;             ///< expert_feed_forward_length (= expert_shared_feed_forward_length)

    // appended for the model families (Qwen3.6 = qwen35moe); the defaults keep Flash-Next's values
    int64_t n_ff_shexp = STRATA_GEOM_N_FF_SHEXP;       ///< the shared expert's FFN width (qwen4exp: equal to n_ff, read_geometry checks)
    ModelFamily family = ModelFamily::Qwen4Exp;
    int64_t n_mtp_layers = 0;       ///< MTP blocks inside the model file, after the trunk (qwen35moe: blk.40)

    constexpr bool has_indexer() const { return idx_q_heads > 0; }              ///< false: dense attention only
    constexpr bool has_hyper_connections() const { return hc > 0; }             ///< false: plain pre-norm residual
    /// False: a dense FFN in place of the MoE block (Route B).  The file carries no expert_count (or a zero one) and
    /// reads its FFN width from `feed_forward_length`; `n_ff_shexp` is 0 because there is no shared expert.
    constexpr bool has_experts() const { return n_expert > 0; }
    constexpr int64_t hc_dim() const { return hc * n_embd; }
    /// `layer % qsa_interval == qsa_interval - 1` is full attention.  Derived, not a second list.
    constexpr int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    constexpr int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
};

constexpr ModelGeometry compiled_geometry() {
    ModelGeometry g;
    g.n_embd = STRATA_GEOM_N_EMBD;
    g.n_layers = STRATA_GEOM_N_LAYERS;
    g.qsa_interval = STRATA_GEOM_QSA_INTERVAL;
    g.ssm_state_size = STRATA_GEOM_SSM_STATE;
    g.ssm_k_heads = STRATA_GEOM_SSM_K_HEADS;
    g.ssm_v_heads = STRATA_GEOM_SSM_V_HEADS;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
    g.n_head = STRATA_GEOM_N_HEAD;
    g.n_head_kv = STRATA_GEOM_N_HEAD_KV;
    g.head_dim = STRATA_GEOM_HEAD_DIM;
    g.n_rot = STRATA_GEOM_N_ROT;
    g.idx_q_heads = STRATA_GEOM_IDX_Q_HEADS;
    g.idx_key_dim = STRATA_GEOM_IDX_KEY_DIM;
    g.idx_block = STRATA_GEOM_IDX_BLOCK;
    g.hc = STRATA_GEOM_HC;
    g.hc_lr = STRATA_GEOM_HC_LR;
    g.n_expert = STRATA_GEOM_N_EXPERT;
    g.n_expert_used = STRATA_GEOM_N_EXPERT_USED;
    g.n_ff = STRATA_GEOM_N_FF;
    g.n_ff_shexp = STRATA_GEOM_N_FF_SHEXP;
    return g;
}

/// The shape the kernels are compiled for.  A kernel that fixes a dimension at compile time asserts it here.
inline constexpr ModelGeometry kCompiledGeometry = compiled_geometry();
/// True for a non-default profile build (the startup banner says which shape the binary is for).
inline constexpr bool kGeometryProfileBuild =
#ifdef STRATA_GEOMETRY_PROFILE_NAME
    true;
#else
    false;
#endif

/// True for the full-attention layers.  `docs/semantics.md` gives this twice over - `full_attention_interval
/// = 4` and an explicit `attention.compress_ratios` array - and `read_geometry` checks that the two agree.
inline bool is_qsa_layer(const ModelGeometry& g, int64_t layer) {
    return layer % g.qsa_interval == g.qsa_interval - 1;
}

/// The query heads per KV head the QSA FAST attention kernels are an explicit instantiation for
/// (`qsa_decode_attn.cu`, `qsa_prompt_attn.cu`, `qsa_pattn.cu`: each holds one KV head's query rows as a 12-row
/// group padded to 16).  It is a property of those kernels, not of the generic `kv_gather` + `qsa_attend` path,
/// which takes `n_head`/`n_head_kv` as arguments.  A model with a different ratio (Qwen4-27B: 24 Q / 4 KV) must
/// take the generic path; the layer loop checks this.  The prompt kernel already returns false for another ratio
/// (its caller falls back), while the verify window has no generic fallback and is therefore still gated by the
/// `attention.head_count_kv` pin in the geometry guard.
inline constexpr int64_t kQsaFastQueryPerKv = kCompiledGeometry.n_head / kCompiledGeometry.n_head_kv;
inline bool qsa_fast_attn_geometry(const ModelGeometry& g) {
    return g.n_head_kv > 0 && g.n_head % g.n_head_kv == 0 && g.head_dim == kCompiledGeometry.head_dim &&
           g.n_head / g.n_head_kv == kQsaFastQueryPerKv;
}

}  // namespace strata::core
