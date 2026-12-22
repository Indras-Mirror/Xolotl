"""The shape of a Qwen4-MoE checkpoint (transformers' `qwen4_moe`, the Qwen4-Exp architecture: Gated DeltaNet and QSA layers,
hyper-connections, PLE layers, routed experts and a shared one) from its config.json text config: validation, derived
widths, the n-gram tables' hashing constants, the `qwen4exp.*` GGUF metadata keys and the checkpoint tensors with their
shapes, under the names transformers saves them with. Pure Python.

The architecture is the one Flash-Next already runs (qwen4_moe subclasses qwen4_exp in transformers), so a pack takes the
`qwen4exp` architecture id and its metadata keys; only the widths differ.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

TEXT_TYPES = ("qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4_text")
DENSE_TYPES = ("qwen4", "qwen4_text")   # the dense architecture: Qwen4-Exp's layers with a gated MLP in place of the routed experts and PLE
LINEAR, QSA = "linear_attention", "indexed_attention"
# the layer type of the QSA layers in a released config ("full_attention") and in transformers' ("indexed_attention")
QSA_NAMES = ("full_attention", "indexed_attention")

# transformers' defaults for the fields a config may leave out (Qwen4MoeTextConfig)
DEFAULTS = {
    "hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
    "rms_norm_eps": 1e-6, "hidden_act": "silu", "max_position_embeddings": 32768, "vocab_size": 248320,
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_num_key_heads": 16,
    "linear_num_value_heads": 32, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
    "num_experts_per_tok": 10, "num_experts": 512, "norm_topk_prob": True, "hc_count": 4, "hc_lowrank": 320,
    "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 20_000_000,
    "make_ngram_vocab_size_divisible_by": 128, "seed": 1234, "split_ngram_parts": 512, "indexer_n_heads": 4,
    "indexer_kv_heads": 1, "indexer_head_dim": 256, "indexer_budget": 2048, "indexer_compress_ratio": 4,
}

# the dense Qwen4TextConfig's own defaults, over the shared ones (it has no experts, no PLE and a 16-head indexer)
DENSE_DEFAULTS = {"intermediate_size": 12288, "indexer_n_heads": 16}

_MASK64 = (1 << 64) - 1
_GAMMA, _M1, _M2, _PRIME_1 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 10007


class SpecError(Exception):
    pass


def _splitmix64(v: int) -> int:
    v = (v + _GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _M1) & _MASK64
    v = ((v ^ (v >> 27)) * _M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def _is_prime(v: int) -> bool:
    if v < 2 or v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def _nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


@dataclass(frozen=True)
class Spec:
    hidden: int
    layers: int
    kinds: tuple          # per layer: LINEAR | QSA
    heads: int
    kv_heads: int
    head_dim: int
    rope_dim: int
    rope_theta: float
    mrope_section: tuple
    mrope_interleaved: bool
    eps: float
    experts: int
    used: int
    norm_topk: bool
    moe_ff: int
    shared_ff: int
    gate_act: str         # activation of the GDN output gate: "silu" | "sigmoid"
    gdn_k_heads: int
    gdn_v_heads: int
    gdn_k_dim: int
    gdn_v_dim: int
    gdn_conv: int
    hc: int
    hc_lowrank: int
    idx_heads: int
    idx_kv_heads: int
    idx_dim: int
    idx_ratio: int
    idx_budget: int
    ple_layers: tuple     # 0-based layer indices holding a PLE module, in the order of their n-gram tables
    ple_embed: int
    ple_ngram: int
    ple_heads_per_ngram: int
    ple_conv: int
    ple_vocab_base: int
    ple_vocab_div: int
    ple_seed: int
    ple_parts: int
    eos_token_id: int
    context: int
    vocab: int
    dense_ff: int = 0     # the dense architecture's MLP width (0: routed experts)

    # ---- derived
    @property
    def hc_dim(self) -> int:
        return self.hc * self.hidden

    @property
    def gdn_key_width(self) -> int:
        return self.gdn_k_heads * self.gdn_k_dim

    @property
    def gdn_value_width(self) -> int:
        return self.gdn_v_heads * self.gdn_v_dim

    @property
    def gdn_conv_channels(self) -> int:
        return 2 * self.gdn_key_width + self.gdn_value_width

    @property
    def ple_heads(self) -> int:
        """Embedding heads of an n-gram table: `heads_per_ngram` for each order above the unigram."""
        return self.ple_heads_per_ngram * (self.ple_ngram - 1)

    @property
    def ple_head_dim(self) -> int:
        return self.ple_embed // self.ple_heads

    @property
    def idx_blocks(self) -> int:
        """Compressed blocks the indexer selects: its token budget over the compression ratio."""
        return self.idx_budget // self.idx_ratio

    @property
    def q_rows(self) -> int:
        """Rows of the attention q projection: each query head's query and its output gate."""
        return self.heads * 2 * self.head_dim

    @property
    def kv_rows(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def idx_rows(self) -> int:
        """Rows of the indexer projection: its query heads, then its key head(s)."""
        return (self.idx_heads + self.idx_kv_heads) * self.idx_dim

    @property
    def dense(self) -> bool:
        return self.dense_ff > 0

    @property
    def arch(self) -> str:
        """The pack's architecture id: llama.cpp's too, converts the dense models to qwen4exp with no experts."""
        return "qwen4exp"

    def is_qsa(self, layer: int) -> bool:
        return self.kinds[layer] == QSA

    @staticmethod
    def from_text_config(tc: dict, vocab: int = 0) -> "Spec":
        if tc.get("model_type") not in TEXT_TYPES:
            raise SpecError(f"config.json: model_type {tc.get('model_type')!r}, expected one of {TEXT_TYPES}")
        dense = tc.get("model_type") in DENSE_TYPES
        c = {**DEFAULTS, **(DENSE_DEFAULTS if dense else {}), **{k: v for k, v in tc.items() if v is not None}}
        rope = c.get("rope_parameters") or {}
        theta = rope.get("rope_theta", c.get("rope_theta"))
        if theta is None:
            raise SpecError("config.json: no rope_theta")
        n, head = int(c["num_hidden_layers"]), int(c["head_dim"])
        kinds = c.get("layer_types")
        if kinds is None:
            step = int(c.get("full_attention_interval", 4))
            kinds = [LINEAR if (i + 1) % step else QSA for i in range(n)]
        kinds = tuple(QSA if k in QSA_NAMES else k for k in kinds)
        eos = c.get("eos_token_id")
        eos = eos[0] if isinstance(eos, list) and eos else eos
        ple_ids = sorted(set(int(i) for i in (c.get("ple_layer_ids") or ())))
        s = Spec(
            hidden=int(c["hidden_size"]), layers=n, kinds=kinds,
            heads=int(c["num_attention_heads"]), kv_heads=int(c["num_key_value_heads"]), head_dim=head,
            rope_dim=int(head * float(rope.get("partial_rotary_factor", c.get("partial_rotary_factor", 1.0)))),
            rope_theta=float(theta), mrope_section=tuple(int(v) for v in rope.get("mrope_section", ())),
            mrope_interleaved=bool(rope.get("mrope_interleaved", False)),
            eps=float(c["rms_norm_eps"]),
            experts=0 if dense else int(c["num_experts"]), used=0 if dense else int(c["num_experts_per_tok"]),
            norm_topk=False if dense else bool(c["norm_topk_prob"]),
            moe_ff=0 if dense else int(c["moe_intermediate_size"]),
            shared_ff=0 if dense else int(c["shared_expert_intermediate_size"]),
            dense_ff=int(c["intermediate_size"]) if dense else 0,
            gate_act=c.get("output_gate_type") or c["hidden_act"],
            gdn_k_heads=int(c["linear_num_key_heads"]), gdn_v_heads=int(c["linear_num_value_heads"]),
            gdn_k_dim=int(c["linear_key_head_dim"]), gdn_v_dim=int(c["linear_value_head_dim"]),
            gdn_conv=int(c["linear_conv_kernel_dim"]),
            hc=int(c["hc_count"]), hc_lowrank=int(c["hc_lowrank"]),
            idx_heads=int(c["indexer_n_heads"]), idx_kv_heads=int(c["indexer_kv_heads"]),
            idx_dim=int(c["indexer_head_dim"]), idx_ratio=int(c["indexer_compress_ratio"]),
            idx_budget=int(c["indexer_budget"]),
            ple_layers=() if dense else tuple(i - 1 for i in ple_ids),
            ple_embed=int(c.get("ple_embed_dim") or c["hidden_size"]), ple_ngram=int(c["ngram_size"]),
            ple_heads_per_ngram=int(c["heads_per_ngram"]), ple_conv=int(c["ple_conv_kernel_size"]),
            ple_vocab_base=int(c["ngram_vocab_size_base"]), ple_vocab_div=int(c["make_ngram_vocab_size_divisible_by"]),
            ple_seed=int(c["seed"]), ple_parts=int(c["split_ngram_parts"]),
            eos_token_id=-1 if eos is None else int(eos),
            context=int(c["max_position_embeddings"]), vocab=int(vocab or c["vocab_size"]),
        )
        s.check()
        return s

    def check(self) -> None:
        """Raise SpecError for a config transformers itself refuses or the pack's layout cannot express."""
        bad = []
        if len(self.kinds) != self.layers:
            bad.append(f"layer_types has {len(self.kinds)} entries for {self.layers} layers")
        if any(k not in (LINEAR, QSA) for k in self.kinds):
            bad.append("layer_types names a layer that is neither linear_attention nor indexed_attention")
        if self.heads % self.kv_heads:
            bad.append("attention heads are not a multiple of the KV heads")
        if self.rope_dim % 2 or self.rope_dim > self.head_dim:
            bad.append(f"rotary width {self.rope_dim} of head {self.head_dim}")
        if self.mrope_section and sum(self.mrope_section) != self.rope_dim // 2:
            bad.append("mrope_section does not cover the rotary pairs")
        if self.dense:
            if self.dense_ff <= 0:
                bad.append("the dense MLP width must be positive")
        elif not 0 < self.used <= self.experts:
            bad.append("experts used must be in [1, experts]")
        if self.gate_act not in ("silu", "sigmoid"):
            bad.append(f"output gate activation {self.gate_act}")
        if self.hc <= 1:
            bad.append("hc_count must be above 1")
        if self.gdn_v_heads % self.gdn_k_heads:
            bad.append("GDN value heads are not a multiple of its key heads")
        if self.idx_kv_heads != 1:
            bad.append("the QSA indexer has one key head")
        if self.idx_budget % self.idx_ratio:
            bad.append("the indexer budget is not whole compressed blocks")
        if self.rope_dim > self.idx_dim:
            bad.append("the attention rotary width does not fit the indexer head")
        if self.ple_layers:
            if self.ple_embed % self.ple_heads:
                bad.append("the PLE embedding does not split over its n-gram heads")
            if any(not 0 <= i < self.layers or self.kinds[i] != LINEAR for i in self.ple_layers):
                bad.append("PLE is only on linear_attention layers in range")
            if self.eos_token_id < 0:
                bad.append("eos_token_id must be set when PLE layers exist")
        if bad:
            raise SpecError("; ".join(bad))

    # ---- the n-gram tables' hashing constants (what the PLE module computes at construction)
    def ple_multipliers(self, table: int) -> list:
        """The n-gram order multipliers of the `table`-th PLE module (its position in `ple_layers`)."""
        half = max(1, ((1 << 63) - 1) // max(self.vocab, 1) // 2)
        base = self.ple_seed + _PRIME_1 * table
        return [2 * (_splitmix64((base + _GAMMA * (i + 1)) & _MASK64) % half) + 1 for i in range(self.ple_ngram)]

    def ple_head_vocab(self, table: int) -> tuple:
        """(sizes, offsets) of the table's heads: the primes after `ngram_vocab_size_base`, one per head, in the order
        the tables take them."""
        sizes, offsets, total = [], [], 0
        for h in range(self.ple_heads):
            size = _nth_prime_after(self.ple_vocab_base - 1, table * self.ple_heads + h + 1)
            sizes.append(size)
            offsets.append(total)
            total += size
        return sizes, offsets

    def ple_rows(self, table: int = 0) -> int:
        """Rows of one n-gram table: the heads' vocabularies, padded to the divisor."""
        sizes, _ = self.ple_head_vocab(table)
        d = self.ple_vocab_div
        return math.ceil(sum(sizes) / d) * d

    # ---- metadata
    def meta(self, arch: str | None = None) -> dict:
        """The architecture's GGUF metadata keys (the names the Flash-Next pack uses), from the config alone."""
        a = (arch or self.arch) + "."
        kv = {
            a + "block_count": self.layers,
            a + "context_length": self.context,
            a + "embedding_length": self.hidden,
            a + "attention.head_count": self.heads,
            a + "attention.head_count_kv": self.kv_heads,
            a + "attention.key_length": self.head_dim,
            a + "attention.value_length": self.head_dim,
            a + "attention.layer_norm_rms_epsilon": self.eps,
            a + "rope.dimension_count": self.rope_dim,
            a + "rope.freq_base": self.rope_theta,
            a + "rope.dimension_sections": (list(self.mrope_section) + [0, 0, 0, 0])[:4],
            a + "ssm.conv_kernel": self.gdn_conv,
            a + "ssm.state_size": self.gdn_k_dim,
            a + "ssm.group_count": self.gdn_k_heads,
            a + "ssm.time_step_rank": self.gdn_v_heads,
            a + "ssm.inner_size": self.gdn_value_width,
            a + "attention.recurrent_layers": [k == LINEAR for k in self.kinds],
            a + "hyper_connection.count": self.hc,
            a + "hyper_connection.low_rank": self.hc_lowrank,
            a + "attention.indexer.head_count": self.idx_heads,
            a + "attention.indexer.key_length": self.idx_dim,
            a + "attention.indexer.top_k": self.idx_budget,
            a + "attention.compress_ratios": [self.idx_ratio if k == QSA else 0 for k in self.kinds],
        }
        if self.dense:
            kv[a + "feed_forward_length"] = self.dense_ff
            return kv
        kv.update({
            a + "expert_count": self.experts,
            a + "expert_used_count": self.used,
            a + "expert_feed_forward_length": self.moe_ff,
            a + "expert_shared_feed_forward_length": self.shared_ff,
            a + "ple.layers": list(self.ple_layers),
            a + "ple.ngram_size": self.ple_ngram,
            a + "ple.heads_per_ngram": self.ple_heads_per_ngram,
            a + "ple.conv_kernel": self.ple_conv,
            a + "ple.eos_token_id": self.eos_token_id,
            a + "embedding_length_per_layer_input": self.ple_head_dim,
        })
        return kv

    # ---- tensors: name -> shape, under the names transformers saves (`model.language_model.` omitted)
    def hc_tensors(self, prefix: str, inject: bool = True) -> dict:
        t = {
            prefix + "hc_norm.weight": (self.hc_dim,),
            prefix + "input_mix_weight_down.weight": (self.hc_lowrank, self.hc_dim),
            prefix + "input_mix_weight_up.weight": (self.hc_dim, self.hc_lowrank),
        }
        if inject:
            t[prefix + "block_inject_weight.weight"] = (self.hc, self.hc_dim)
        return t

    def moe_tensors(self) -> dict:
        H, F, S = self.hidden, self.moe_ff, self.shared_ff
        t = {
            "mlp.gate.weight": (self.experts, H),
            "mlp.shared_expert_gate.weight": (1, H),
            "mlp.shared_expert.gate_proj.weight": (S, H),
            "mlp.shared_expert.up_proj.weight": (S, H),
            "mlp.shared_expert.down_proj.weight": (H, S),
        }
        for e in range(self.experts):
            p = f"mlp.experts.{e}."
            t.update({p + "gate_proj.weight": (F, H), p + "up_proj.weight": (F, H), p + "down_proj.weight": (H, F)})
        return t

    def dense_tensors(self) -> dict:
        H, F = self.hidden, self.dense_ff
        return {"mlp.gate_proj.weight": (F, H), "mlp.up_proj.weight": (F, H), "mlp.down_proj.weight": (H, F)}

    def mixer_tensors(self, kind: str) -> dict:
        H = self.hidden
        if kind == LINEAR:
            return {
                "linear_attn.in_proj_qkv.weight": (self.gdn_conv_channels, H),
                "linear_attn.in_proj_z.weight": (self.gdn_value_width, H),
                "linear_attn.in_proj_b.weight": (self.gdn_v_heads, H),
                "linear_attn.in_proj_a.weight": (self.gdn_v_heads, H),
                "linear_attn.conv1d.weight": (self.gdn_conv_channels, 1, self.gdn_conv),
                "linear_attn.A_log": (self.gdn_v_heads,),
                "linear_attn.dt_bias": (self.gdn_v_heads,),
                "linear_attn.norm.weight": (self.gdn_v_dim,),
                "linear_attn.out_proj.weight": (H, self.gdn_value_width),
            }
        return {
            "self_attn.q_proj.weight": (self.q_rows, H),
            "self_attn.k_proj.weight": (self.kv_rows, H),
            "self_attn.v_proj.weight": (self.kv_rows, H),
            "self_attn.o_proj.weight": (H, self.heads * self.head_dim),
            "self_attn.q_norm.weight": (self.head_dim,),
            "self_attn.k_norm.weight": (self.head_dim,),
            "self_attn.indexer.index_qk_proj.weight": (self.idx_rows, H),
            "self_attn.indexer.q_layernorm.weight": (self.idx_dim,),
            "self_attn.indexer.k_layernorm.weight": (self.idx_dim,),
        }

    def ple_tensors(self, table: int) -> dict:
        D = self.hc_dim
        p = "ple.ple_embedding."
        t = {
            "ple.key_proj.weight": (D, self.ple_embed),
            "ple.value_proj.weight": (self.hidden, self.ple_embed),
            "ple.norm_key.weight": (D,),
            "ple.norm_query.weight": (D,),
            "ple.norm_conv.weight": (D,),
            "ple.conv1d.weight": (D, 1, self.ple_conv),
            p + "layer_multipliers": (self.ple_ngram,),
            p + "ngram_heads_vocab_sizes": (self.ple_heads,),
            p + "ngram_heads_offsets": (self.ple_heads,),
        }
        rows = self.ple_rows(table) // self.ple_parts
        for i in range(self.ple_parts):
            t[p + f"ngram_embedding.shard_{i}.weight"] = (rows, self.ple_head_dim)
        return t

    def layer_tensors(self, layer: int) -> dict:
        t = {}
        t.update(self.hc_tensors("attn_hyper_connection."))
        t.update(self.hc_tensors("mlp_hyper_connection."))
        t.update(self.mixer_tensors(self.kinds[layer]))
        t.update(self.dense_tensors() if self.dense else self.moe_tensors())
        if layer in self.ple_layers:
            t.update(self.ple_tensors(self.ple_layers.index(layer)))
        return t

    def model_tensors(self) -> dict:
        """Tensors outside the layers, with their full names (the head is outside `model.language_model.`)."""
        p = "model.language_model."
        t = {p + "embed_tokens.weight": (self.vocab, self.hidden), "lm_head.weight": (self.vocab, self.hidden)}
        t.update({p + "hyper_connection_mixer." + k: v for k, v in self.hc_tensors("", inject=False).items()})
        return t

    def tensors(self) -> dict:
        """Every language-model tensor of the checkpoint by its full name."""
        t = self.model_tensors()
        for i in range(self.layers):
            t.update({f"model.language_model.layers.{i}." + k: v for k, v in self.layer_tensors(i).items()})
        return t
