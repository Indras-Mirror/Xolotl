"""DeepSeek-V4.1 from DeepSeek's own release (deepseek-ai/DeepSeek-V4.1-Flash-*): the GGUF metadata of the pack, the
Engram hash constants, and the tensor maps of the DSpark drafter and the vision projector, which the pack holds as the
GGUF files of its dspark/gguf and vision/mmproj sections. tools/convert/checkpoint_deepseek41.py writes the pack.

  gguf_kv           the model's keys as `deepseek41.*` from config.json's text_config; the tokenizer (byte-level BPE,
                    the `joyai-llm` pre-tokenizer) from tokenizer.json and tokenizer_config.json; the chat template from
                    chat_template.jinja
  Engram constants  inference/engram.py's: the prime bucket sizes per layer, n-gram order and head (never reused), the
                    odd hash multipliers from numpy's PCG64 stream seeded 10007 x layer, and the compressed token map
                    (tokens whose text normalizes alike share an id), computed here without the Hugging Face libraries
  dspark/gguf       mtp.0..2 as a `dflash` GGUF: stage s is blk.s, mtp.0.main_proj / main_norm are fc / enc.output_norm,
                    mtp.2.norm is output_norm, the Markov head markov_w1 / markov_w2, the confidence head conf_proj
  vision/mmproj     vision.* / aligner.* / image_* as a `clip` GGUF of projector type deepseek41v: the fused SwiGLU w1
                    split into ffn_gate (first half of its rows) and ffn_up, the patch embedding as [1024, 3, 14, 14]
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import unicodedata

import numpy as np

import model_sections as S

P = "deepseek41."
PRE = "joyai-llm"
NORMAL, CONTROL, USER_DEFINED, UNUSED = 1, 3, 4, 5
MTP_RE = re.compile(r"^mtp\.(\d+)\.(.+)$")
VISION_RE = re.compile(r"^(vision\.|aligner\.|image_)")
EXPERT_PART_RE = re.compile(r"^ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$")
ROLES = ("w1", "w3", "w2")           # gate, up, down
ROLE_NAME = {"w1": "gate", "w3": "up", "w2": "down"}

# checkpoint tensor (without `layers.N.`, or `mtp.N.` for a drafter stage) -> GGUF name (without `blk.N.`)
LAYER = {
    "attn.attn_sink": "attn_sinks.weight", "attn.wq_a.weight": "attn_q_a.weight", "attn.wq_b.weight": "attn_q_b.weight",
    "attn.q_norm.weight": "attn_q_a_norm.weight", "attn.wkv.weight": "attn_kv.weight",
    "attn.kv_norm.weight": "attn_kv_a_norm.weight", "attn.wo_a.weight": "attn_output_a.weight",
    "attn.wo_b.weight": "attn_output_b.weight", "attn.compressor.wkv.weight": "attn_compressor_kv.weight",
    "attn.compressor.wgate.weight": "attn_compressor_gate.weight", "attn.compressor.norm.weight": "attn_compressor_norm.weight",
    "attn.indexer.wq_b.weight": "indexer.attn_q_b.weight", "attn.indexer.wk.weight": "indexer.attn_k.weight",
    "attn.indexer.k_norm.weight": "indexer.k_norm.weight", "attn.indexer.weights_proj.weight": "indexer.proj.weight",
    "attn_norm.weight": "attn_norm.weight", "ffn_norm.weight": "ffn_norm.weight", "ffn.gate.weight": "ffn_gate_inp.weight",
    "ffn.gate.bias": "exp_probs_b.bias", "ffn.gate.bias_vl": "exp_probs_b_vl.bias",
    "ffn.shared_experts.w1.weight": "ffn_gate_shexp.weight", "ffn.shared_experts.w3.weight": "ffn_up_shexp.weight",
    "ffn.shared_experts.w2.weight": "ffn_down_shexp.weight", "engram.wkv.weight": "engram_kv.weight",
    "hc_attn_fn": "hc_attn_fn.weight", "hc_attn_base": "hc_attn_base.weight", "hc_attn_scale": "hc_attn_scale.weight",
    "hc_ffn_fn": "hc_ffn_fn.weight", "hc_ffn_base": "hc_ffn_base.weight", "hc_ffn_scale": "hc_ffn_scale.weight",
}
GLOBAL = {"embed.weight": "token_embd.weight", "head.weight": "output.weight", "norm.weight": "output_norm.weight"}
ENGRAM_GATE = ("engram.q_weight", "engram.k_weight")   # their product is the GGUF engram_gate.weight
# a drafter stage's tensors outside LAYER (any stage), and those the drafter leaves out
DSPARK_ROOT = {"main_proj.weight": "fc.weight", "main_norm.weight": "enc.output_norm.weight", "norm.weight": "output_norm.weight",
               "markov_head.embed.weight": "markov_w1.weight", "markov_head.head.weight": "markov_w2.weight",
               "confidence_head.proj.weight": "conf_proj.weight"}
DSPARK_DROPPED = frozenset({"ffn.gate.bias_vl"})
DSPARK_F32 = frozenset({"enc.output_norm.weight", "conf_proj.weight"})   # beside the layer tensors the engine reads as F32
# the vision tower: checkpoint name (blocks as `vision.blocks.N.`) -> mmproj name (`v.blk.N.`)
VISION_BLOCK = {"attn.wo.weight": "attn_out.weight", "attn.wo.bias": "attn_out.bias",
                "attn.wqkv.weight": "attn_qkv.weight", "attn.wqkv.bias": "attn_qkv.bias",
                "mlp.w2.weight": "ffn_down.weight", "norm1.weight": "ln1.weight", "norm2.weight": "ln2.weight"}
VISION_SWIGLU = "mlp.w1.weight"      # [gate rows; up rows] -> ffn_gate.weight, ffn_up.weight
VISION = {"aligner.w1.weight": "mm.1.weight", "aligner.w1.bias": "mm.1.bias", "aligner.w2.weight": "mm.2.weight",
          "aligner.w2.bias": "mm.2.bias", "vision.norm.weight": "v.post_ln.weight",
          "vision.patch_embed.proj.weight": "v.patch_embd.weight", "vision.patch_embed.proj.bias": "v.patch_embd.bias",
          "image_start": "v.token_embd.img_start", "image_end": "v.token_embd.img_end", "image_newline": "v.image_newline"}


# ---------------------------------------------------------------------------------------------------- the tokenizer
def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte <-> printable character table, the alphabet of a byte-level BPE vocabulary."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE_OF = {c: b for b, c in _bytes_to_unicode().items()}


def _looks_special(t: str) -> bool:
    """An added token written like a control token (`<|...|>`, or DeepSeek's full-width `<｜...｜>`)."""
    return (t.startswith("<|") and t.endswith("|>")) or (t.startswith("<｜") and t.endswith("｜>"))


def tokenizer_kv(d: pathlib.Path, n_vocab: int) -> dict:
    """The tokenizer as GGUF metadata, as llama.cpp's gpt2 vocabulary conversion writes it: the ids in order (an id
    with no token `[PADn]`, unused), an added token CONTROL when special or written like a control token, else
    USER_DEFINED; the merges as written; bos / eos / padding from tokenizer_config.json; the chat template."""
    tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    tcfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    model = tj.get("model", {})
    if model.get("type") != "BPE" or (tj.get("decoder") or {}).get("type") != "ByteLevel":
        raise S.ConvertError("tokenizer.json: not a byte-level BPE tokenizer")
    rev = {int(i): t for t, i in model["vocab"].items()}
    added = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    for i, a in added.items():
        rev[i] = a["content"]
    if max(rev) >= n_vocab:
        raise S.ConvertError(f"tokenizer.json: id {max(rev)} is beyond the vocabulary of {n_vocab}")
    tokens, types = [], []
    for i in range(n_vocab):
        t = rev.get(i)
        if t is None:
            tokens.append(f"[PAD{i}]")
            types.append(UNUSED)
            continue
        tokens.append(t)
        if i in added:
            types.append(CONTROL if added[i].get("special") or _looks_special(t) else USER_DEFINED)
        else:
            types.append(NORMAL)
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    ids = {t: i for i, t in enumerate(tokens)}

    def token_id(key):
        v = tcfg.get(key)
        v = v.get("content") if isinstance(v, dict) else v
        return ids.get(v) if v else None

    kv = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": PRE, "tokenizer.ggml.tokens": tokens,
          "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": merges}
    for k, key in (("bos", "bos_token"), ("eos", "eos_token"), ("padding", "pad_token")):
        v = token_id(key)
        if v is not None:
            kv[f"tokenizer.ggml.{k}_token_id"] = int(v)
    kv["tokenizer.ggml.add_bos_token"] = bool(tcfg.get("add_bos_token", False))
    kv["tokenizer.ggml.add_eos_token"] = bool(tcfg.get("add_eos_token", False))
    tpl = d / "chat_template.jinja"
    if tpl.is_file():
        kv["tokenizer.chat_template"] = tpl.read_text(encoding="utf-8")
    return kv


# ---------------------------------------------------------------------------------------------------- Engram constants
def _is_prime(n: int) -> bool:
    if n < 2 or n % 2 == 0:
        return n == 2
    return all(n % k for k in range(3, math.isqrt(n) + 1, 2))


def engram_primes(n_layers: int, max_ngram: int, n_heads: int, vocab_size: int) -> list[list[list[int]]]:
    """[layer][n-gram order 2..max][head] bucket sizes: the next prime above vocab_size - 1 not yet handed out,
    restarting from vocab_size - 1 for each order."""
    seen: set[int] = set()
    out = []
    for _ in range(n_layers):
        per = []
        for _ in range(max_ngram - 1):
            sizes, cur = [], vocab_size - 1
            for _ in range(n_heads):
                cur += 1
                while not _is_prime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                sizes.append(cur)
            per.append(sizes)
        out.append(per)
    return out


def engram_multipliers(layer_ids, max_ngram: int, compressed_vocab: int) -> list[int]:
    """The hash multipliers, layer by layer: max_ngram odd values each, below 2^63 / compressed_vocab."""
    bound = max(1, (np.iinfo(np.int64).max // compressed_vocab) // 2)
    out = []
    for layer in layer_ids:
        v = np.random.default_rng(10007 * int(layer)).integers(0, bound, size=(max_ngram,), dtype=np.int64)
        out += [int(x) * 2 + 1 for x in v]
    return out


# Unicode White_Space, what the normalizer's Strip removes (Python's str.strip also takes U+001C..U+001F)
WHITE_SPACE = frozenset("\t\n\v\f\r \x85\xa0            "
                        "    　")
SENTINEL = ""
RUNS = re.compile(r"[ \t\r\n]+")


def engram_key_text(text: str) -> str:
    """inference/engram.py's normalizer: NFKC, NFD, the combining marks (Mn, Mc, Me) stripped, lowercase, runs of space / tab / CR / LF as one
    space, a text that is one space kept, the rest stripped of white space."""
    t = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", text))
    t = "".join(c for c in t if unicodedata.category(c)[0] != "M").lower()
    t = RUNS.sub(" ", t)
    if t == " ":
        t = SENTINEL
    a, b = 0, len(t)
    while a < b and t[a] in WHITE_SPACE:
        a += 1
    while b > a and t[b - 1] in WHITE_SPACE:
        b -= 1
    return t[a:b].replace(SENTINEL, " ")


def engram_token_map(tokens: list[str], added: set[int]) -> tuple[list[int], int]:
    """build_compressed_token_map: each id's text (an added token as written, a vocabulary token's bytes as UTF-8),
    keyed by its normalized form (by the token itself when the bytes are not whole UTF-8, or by the text when it
    normalizes to nothing); ids numbered by first appearance."""
    key_to_new: dict[str, int] = {}
    out = []
    for i, tok in enumerate(tokens):
        if i in added:
            text = tok
        else:
            text = bytes(BYTE_OF[c] for c in tok).decode("utf-8", errors="replace")
        if "�" in text:
            key = tok
        else:
            n = engram_key_text(text)
            key = n if n else text
        out.append(key_to_new.setdefault(key, len(key_to_new)))
    return out, len(key_to_new)


# ---------------------------------------------------------------------------------------------------- the GGUF metadata
def f32(x) -> float:
    return float(np.float32(x))


def plain(typed: dict) -> dict:
    """Typed GGUF metadata {key: (type, value)} as the values a GGUF reader returns (f32 values rounded to f32)."""
    out = {}
    for k, (t, v) in typed.items():
        out[k] = f32(v) if t == "f32" else [f32(x) for x in v] if t == "array:f32" else v
    return out


def _typed_tokenizer(kv: dict) -> dict:
    t = {"tokenizer.ggml.model": "string", "tokenizer.ggml.pre": "string", "tokenizer.ggml.tokens": "array:string",
         "tokenizer.ggml.token_type": "array:i32", "tokenizer.ggml.merges": "array:string",
         "tokenizer.ggml.add_bos_token": "bool", "tokenizer.ggml.add_eos_token": "bool", "tokenizer.chat_template": "string"}
    return {k: (t.get(k, "u32"), v) for k, v in kv.items()}


def text_config(cfg: dict) -> dict:
    return cfg.get("text_config", cfg)


def engram_kv(tc: dict, tok: dict, added: set[int]) -> dict:
    """The Engram keys of the model's GGUF metadata (typed), checked against config.json's table sizes and compressed
    vocabulary."""
    layers = [int(x) for x in tc.get("engram_layer_ids") or []]
    if not layers:
        raise S.ConvertError("config.json: no engram_layer_ids")
    order, heads = int(tc["engram_max_ngram_size"]), int(tc["engram_n_heads"])
    primes = engram_primes(len(layers), order, heads, int(tc["engram_vocab_size"]))
    for li, lp in enumerate(primes):
        if sum(p for per in lp for p in per) != int(tc["engram_num_embeddings"][li]):
            raise S.ConvertError(f"Engram layer {layers[li]}: its bucket sizes do not add up to engram_num_embeddings")
    token_map, cvocab = engram_token_map(tok["tokenizer.ggml.tokens"], added)
    if cvocab != int(tc["engram_compressed_vocab_size"]):
        raise S.ConvertError(f"the compressed token map has {cvocab} ids, config.json says {tc['engram_compressed_vocab_size']}")
    sizes = [p for lp in primes for per in lp for p in per]
    offsets = [sum(sizes[:i]) for i in range(len(sizes))]
    return {
        P + "ple.layers": ("array:u32", layers), P + "ple.ngram_size": ("u32", order), P + "ple.heads_per_ngram": ("u32", heads),
        P + "embedding_length_per_layer_input": ("u32", int(tc["engram_head_dim"])),
        P + "ple.layer_multipliers": ("array:u64", engram_multipliers(layers, order, cvocab)),
        P + "ple.head_offsets": ("array:u64", offsets), P + "ple.head_vocab_sizes": ("array:u64", sizes),
        P + "engram.vocab_size": ("u32", int(tc["engram_vocab_size"])),
        P + "engram.pad_token_id": ("u32", int(tc["engram_pad_token_id"])),
        P + "engram.compressed_vocab_size": ("u32", cvocab), P + "engram.token_map": ("array:i32", token_map),
    }


def added_ids(d: pathlib.Path) -> set[int]:
    return {int(a["id"]) for a in json.loads((d / "tokenizer.json").read_text(encoding="utf-8")).get("added_tokens", [])}


def model_kv(d: pathlib.Path, cfg: dict, name: str) -> tuple[dict, dict]:
    """(typed tokenizer metadata, the model's GGUF metadata as plain values): what llama.cpp's DeepseekV41Model writes,
    from config.json, tokenizer.json, tokenizer_config.json and chat_template.jinja."""
    tc = text_config(cfg)
    n, rs = int(tc["num_hidden_layers"]), tc.get("rope_scaling") or {}
    tok = tokenizer_kv(d, int(tc["vocab_size"]))
    if tc.get("scoring_func") != "sqrtsoftplus" or tc.get("hidden_act", "silu") != "silu":
        raise S.ConvertError("config.json: the router is not sqrtsoftplus or the activation not silu")
    k = {
        "general.architecture": ("string", "deepseek41"), "general.type": ("string", "model"), "general.name": ("string", name),
        "general.license": ("string", "mit"),
        P + "block_count": ("u32", n), P + "context_length": ("u32", int(tc["max_position_embeddings"])),
        P + "embedding_length": ("u32", int(tc["hidden_size"])),
        P + "attention.head_count": ("u32", int(tc["num_attention_heads"])),
        P + "attention.head_count_kv": ("u32", int(tc["num_key_value_heads"])),
        P + "rope.scaling.type": ("string", rs.get("rope_type", rs.get("type", "yarn"))),
        P + "rope.scaling.factor": ("f32", rs["factor"]),
        P + "rope.scaling.original_context_length": ("u32", int(rs["original_max_position_embeddings"])),
        P + "rope.scaling.yarn_beta_fast": ("f32", rs["beta_fast"]), P + "rope.scaling.yarn_beta_slow": ("f32", rs["beta_slow"]),
        P + "rope.freq_base": ("f32", tc["rope_theta"]), P + "attention.layer_norm_rms_epsilon": ("f32", tc["rms_norm_eps"]),
        P + "expert_count": ("u32", int(tc["n_routed_experts"])), P + "expert_used_count": ("u32", int(tc["num_experts_per_tok"])),
        P + "expert_gating_func": ("u32", 4),     # sqrtsoftplus
        P + "attention.key_length": ("u32", int(tc["head_dim"])), P + "attention.value_length": ("u32", int(tc["head_dim"])),
        P + "rope.dimension_count": ("u32", int(tc["qk_rope_head_dim"])),
        P + "attention.q_lora_rank": ("u32", int(tc["q_lora_rank"])),
        P + "attention.sliding_window": ("u32", int(tc["sliding_window"])),
        P + "expert_feed_forward_length": ("u32", int(tc["moe_intermediate_size"])),
        P + "expert_shared_count": ("u32", int(tc["n_shared_experts"])),
        P + "expert_weights_scale": ("f32", tc["routed_scaling_factor"]),
        P + "expert_weights_norm": ("bool", bool(tc["norm_topk_prob"])),
        P + "swiglu_clamp_exp": ("array:f32", [tc["swiglu_limit"]] * n),
        P + "swiglu_clamp_shexp": ("array:f32", [tc["swiglu_limit"]] * n),
        P + "attention.indexer.head_count": ("u32", int(tc["index_n_heads"])),
        P + "attention.indexer.key_length": ("u32", int(tc["index_head_dim"])),
        P + "attention.indexer.top_k": ("u32", int(tc["index_topk"])),
        P + "attention.output_group_count": ("u32", int(tc["o_groups"])),
        P + "attention.output_lora_rank": ("u32", int(tc["o_lora_rank"])),
        P + "attention.compress_ratios": ("array:i32", [int(x) for x in tc["compress_ratios"]]),
        P + "attention.compress_rope_freq_base": ("f32", tc["compress_rope_theta"]),
        P + "hyper_connection.count": ("u32", int(tc["hc_mult"])),
        P + "hyper_connection.sinkhorn_iterations": ("u32", int(tc["hc_sinkhorn_iters"])),
        P + "hyper_connection.epsilon": ("f32", tc["hc_eps"]),
        P + "embedding_length_out": ("u32", int(tc["hidden_size"]) * int(tc["hc_mult"])),
        P + "attention.kv_source_layers": ("array:u32", [int(x) for x in tc["kv_source_layer_ids"]]),
        P + "attention.indexer.source_layers": ("array:u32", [int(x) for x in tc["index_source_layer_ids"]]),
        P + "hash_layer_count": ("u32", int(tc.get("num_hash_layers", 0))),
        P + "dspark.block_size": ("u32", int(tc["dspark_block_size"])),
        P + "dspark.noise_token_id": ("u32", int(tc["dspark_noise_token_id"])),
        P + "dspark.target_layers": ("array:u32", [int(x) for x in tc["dspark_target_layer_ids"]]),
        P + "dspark.markov_rank": ("u32", int(tc["dspark_markov_rank"])),
        P + "dspark.expert_count": ("u32", int(tc["dspark_n_routed_experts"])),
        P + "dspark.expert_used_count": ("u32", int(tc["dspark_num_experts_per_tok"])),
        "general.sampling.temp": ("f32", 1.0), "general.sampling.top_p": ("f32", 1.0), "general.sampling.top_k": ("i32", 0),
    }
    if int(tc.get("candidate_source_layer_id", -1)) >= 0:
        k[P + "attention.indexer.candidate_source_layer"] = ("i32", int(tc["candidate_source_layer_id"]))
        k[P + "attention.indexer.candidate_top_k_blocks"] = ("u32", int(tc["candidate_topk_blocks"]))
        k[P + "attention.indexer.candidate_block_size"] = ("u32", int(tc["candidate_block_size"]))
    typed_tok = _typed_tokenizer(tok)
    k.update(engram_kv(tc, tok, added_ids(d)))
    k.update(typed_tok)
    return typed_tok, plain(k)


def dspark_kv(cfg: dict, typed_tok: dict, name: str) -> dict:
    """The drafter GGUF's metadata (typed), as llama.cpp's DeepseekV41DSparkModel writes it."""
    tc = text_config(cfg)
    n = int(tc["num_nextn_predict_layers"])
    D = "dflash."
    k = {
        "general.architecture": ("string", "dflash"), "general.type": ("string", "model"), "general.name": ("string", name),
        "general.license": ("string", "mit"),
        D + "block_count": ("u32", n), D + "context_length": ("u32", int(tc["max_position_embeddings"])),
        D + "embedding_length": ("u32", int(tc["hidden_size"])), D + "feed_forward_length": ("u32", int(tc["moe_intermediate_size"])),
        D + "attention.head_count": ("u32", int(tc["num_attention_heads"])), D + "attention.head_count_kv": ("u32", 1),
        D + "attention.key_length": ("u32", int(tc["head_dim"])), D + "attention.value_length": ("u32", int(tc["head_dim"])),
        D + "rope.dimension_count": ("u32", int(tc["qk_rope_head_dim"])), D + "rope.freq_base": ("f32", tc["rope_theta"]),
        D + "attention.layer_norm_rms_epsilon": ("f32", tc["rms_norm_eps"]),
        D + "attention.q_lora_rank": ("u32", int(tc["q_lora_rank"])), D + "attention.sliding_window": ("u32", int(tc["sliding_window"])),
        D + "expert_count": ("u32", int(tc["dspark_n_routed_experts"])),
        D + "expert_used_count": ("u32", int(tc["dspark_num_experts_per_tok"])),
        D + "expert_feed_forward_length": ("u32", int(tc["moe_intermediate_size"])),
        D + "expert_shared_count": ("u32", int(tc["n_shared_experts"])),
        D + "expert_weights_scale": ("f32", tc["routed_scaling_factor"]), D + "expert_weights_norm": ("bool", bool(tc["norm_topk_prob"])),
        D + "expert_gating_func": ("u32", 4),
        D + "swiglu_clamp_exp": ("array:f32", [tc["swiglu_limit"]] * n), D + "swiglu_clamp_shexp": ("array:f32", [tc["swiglu_limit"]] * n),
        D + "attention.output_group_count": ("u32", int(tc["o_groups"])), D + "attention.output_lora_rank": ("u32", int(tc["o_lora_rank"])),
        D + "attention.compress_ratios": ("array:i32", [0] * n),
        D + "hyper_connection.count": ("u32", int(tc["hc_mult"])),
        D + "hyper_connection.sinkhorn_iterations": ("u32", int(tc["hc_sinkhorn_iters"])),
        D + "hyper_connection.epsilon": ("f32", tc["hc_eps"]), D + "hyper_connection.single_pass": ("bool", True),
        D + "block_size": ("u32", int(tc["dspark_block_size"])),
        D + "target_layers": ("array:i32", [int(x) for x in tc["dspark_target_layer_ids"]]),
        D + "sample_from_anchor": ("bool", True), D + "has_confidence_head": ("bool", True),
    }
    k.update(typed_tok)
    k["tokenizer.ggml.mask_token_id"] = ("u32", int(tc["dspark_noise_token_id"]))
    return k


def mmproj_kv(cfg: dict, name: str) -> dict:
    """The projector GGUF's metadata (typed), as llama.cpp's DeepseekV41VisionModel writes it."""
    vc, tc = cfg["vision_config"], text_config(cfg)
    if vc.get("max_image_tokens") != 1024 or vc.get("max_wh_ratio") is not None or vc.get("rope_theta", 10000) != 10000:
        raise S.ConvertError("vision_config: a picture budget, aspect limit or rotation the deepseek41v projector does not have")
    return {
        "general.architecture": ("string", "clip"), "general.type": ("string", "mmproj"), "general.name": ("string", name),
        "general.license": ("string", "mit"), "general.file_type": ("u32", 32),     # BF16 matrices
        "clip.has_vision_encoder": ("bool", True), "clip.vision.projection_dim": ("u32", int(tc["hidden_size"])),
        "clip.vision.image_size": ("u32", int(vc["patch_size"]) * int(vc["downsample_ratio"]) * 16),
        "clip.vision.patch_size": ("u32", int(vc["patch_size"])),
        "clip.vision.embedding_length": ("u32", int(vc["hidden_size"])),
        "clip.vision.feed_forward_length": ("u32", int(vc["intermediate_size"])),
        "clip.vision.block_count": ("u32", int(vc["num_hidden_layers"])),
        "clip.vision.attention.head_count": ("u32", int(vc["num_attention_heads"])),
        "clip.vision.image_mean": ("array:f32", [0.5, 0.5, 0.5]), "clip.vision.image_std": ("array:f32", [0.5, 0.5, 0.5]),
        "clip.projector_type": ("string", "deepseek41v"),
        "clip.vision.attention.layer_norm_epsilon": ("f32", 1e-6), "clip.use_silu": ("bool", True),
        "clip.vision.projector.scale_factor": ("u32", int(vc["downsample_ratio"])),
        "clip.vision.image_min_pixels": ("u32", int(vc["min_pixels"])),
    }


# ---------------------------------------------------------------------------------------------------- the side tensors
def side_items(where: dict, tc: dict) -> dict:
    """The drafter's and the projector's tensors: key (`dspark/NAME` or `vision/NAME`) -> (kind, checkpoint names,
    extra). Kinds: `src` (one tensor), `rows` (half `extra` of the rows of one tensor), `experts` (a stage's routed
    experts of one role, extra (stage, role): weights then scales, expert by expert)."""
    n_stage, n_exp = int(tc["num_nextn_predict_layers"]), int(tc["dspark_n_routed_experts"])
    items: dict[str, tuple] = {}
    unknown = []
    for name in where:
        if name.endswith(".scale") and name[:-6] + ".weight" in where:   # read with its weight
            continue
        m = MTP_RE.match(name)
        if m:
            s, rest = int(m.group(1)), m.group(2)
            if s >= n_stage:
                unknown.append(name)
            elif EXPERT_PART_RE.match(rest) or rest in DSPARK_DROPPED:
                continue
            elif rest in LAYER:
                items[f"dspark/blk.{s}.{LAYER[rest]}"] = ("src", [name], None)
            elif rest in DSPARK_ROOT:
                items[f"dspark/{DSPARK_ROOT[rest]}"] = ("src", [name], None)
            else:
                unknown.append(name)
            continue
        if not VISION_RE.match(name):
            continue
        b = re.match(r"^vision\.blocks\.(\d+)\.(.+)$", name)
        if b and b.group(2) == VISION_SWIGLU:
            items[f"vision/v.blk.{b.group(1)}.ffn_gate.weight"] = ("rows", [name], 0)
            items[f"vision/v.blk.{b.group(1)}.ffn_up.weight"] = ("rows", [name], 1)
        elif b and b.group(2) in VISION_BLOCK:
            items[f"vision/v.blk.{b.group(1)}.{VISION_BLOCK[b.group(2)]}"] = ("src", [name], None)
        elif name in VISION:
            items[f"vision/{VISION[name]}"] = ("src", [name], None)
        else:
            unknown.append(name)
    for s in range(n_stage):
        for r in ROLES:
            srcs = [f"mtp.{s}.ffn.experts.{e}.{r}.{k}" for e in range(n_exp) for k in ("weight", "scale")]
            missing = [x for x in srcs if x not in where]
            if missing:
                raise S.ConvertError(f"the drafter lacks {missing[0]}")
            items[f"dspark/blk.{s}.ffn_{ROLE_NAME[r]}_exps.weight"] = ("experts", srcs, (s, r))
    if unknown:
        raise S.ConvertError("checkpoint tensors with no place in the pack: " + ", ".join(sorted(unknown)[:8]))
    return items


def form(key: str, dt: str, shape: list[int], arch) -> tuple[str, str, list[int]]:
    """(method, stored type, GGUF shape) of a release tensor; `key` a GGUF name, or `dspark/` / `vision/` and one.
    Every form holds the released values exactly: FP8 projections as MXFP8 (or BF16 where the engine reads BF16),
    BF16 kept, or widened to F32 where the engine reads F32."""
    group, name = key.split("/", 1) if "/" in key else ("gguf", key)
    ne = [int(x) for x in reversed(shape)]
    if group == "vision":
        if dt != "BF16":
            raise S.ConvertError(f"{key}: the vision tower's tensors are BF16, this one is {dt}")
        if name == "v.patch_embd.weight":   # a linear map over (3, p, p) patches: the same values as a convolution
            p = math.isqrt(int(shape[1]) // 3)
            if 3 * p * p != int(shape[1]):
                raise S.ConvertError(f"{key}: {shape} is not a patch embedding")
            return "bf16_f32", "F32", [p, p, 3, int(shape[0])]
        return ("bf16", "BF16", ne) if len(shape) == 2 else ("bf16_f32", "F32", ne)
    widen = ("f32" if dt == "F32" else "bf16_f32"), "F32", ne
    if group == "dspark" and name in DSPARK_F32:
        return widen
    m = re.match(r"^blk\.\d+\.(.+)$", name)
    suf = m.group(1) if m else None
    if name in arch.F32_GLOBAL or suf in arch.F32_LAYER or suf in arch.F32_OR_BF16_LAYER:
        if dt == "F8_E4M3":
            raise S.ConvertError(f"{key} is FP8; the engine reads it as F32")
        return widen
    if suf in arch.BF16_LAYER:
        return ("fp8_bf16" if dt == "F8_E4M3" else "bf16"), "BF16", ne
    if dt == "F8_E4M3":
        return "fp8_mxfp8", "MXFP8", ne
    if dt not in ("BF16", "F32"):
        raise S.ConvertError(f"{key} is {dt}")
    return ("bf16", "BF16", ne) if dt == "BF16" else ("f32", "F32", ne)
