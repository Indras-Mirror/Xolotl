"""A .basalt pack's language-model sections read straight from an NVFP4 safetensors checkpoint (NVIDIA Model
Optimizer's layout, as in nvidia/Qwen3.8-Flash-Next-NVFP4, or its FP4-Local layout, as in
nvidia/Qwen3.8-Flash-Next-FP4-Local), for tools/convert/convert.py.

  experts / experts.layout  each routed expert's NVFP4 gate | up | down rows moved into Basalt's blocks (codes and
                            UE4M3 scales unchanged; scales stored as a CSF stream pair are decoded first) with the
                            FP32 tail {s_gate, s_up, s_down, 0} from `weight_scale_2`; a BF16 checkpoint's experts
                            (per-expert matrices or transformers' fused tensors) are quantized to NVFP4 first
  gguf, dense, dense.index  every other language-model tensor in the GGUF names, order and forms the engine reads:
                            BF16 kept, norms as F32 with the "+1" folded in, GDN value heads in the GGUF head order,
                            projections quantized once from their checkpoint values (Q6_K, or Q8_0 where rows are not
                            whole 256-value blocks, or for the 8-bit variant).  A mixed-precision checkpoint (NVIDIA's
                            quantization-aware distillation export) stores its projections in MXFP8 (E4M3 codes, one
                            E8M0 scale per 32), FP8 (E4M3 codes, one FP32 scale) or NVFP4 (E2M1 codes, one E4M3 scale
                            per 16 and one FP32 matrix scale); each is decoded to its values and quantized once.
  gguf_kv, tokenizer        the model metadata and tokenizer from config.json, generation_config.json, README.md and
                            the tokenizer files

The checkpoint's tensors are visited in file order, each file in header order, so the output order follows the
checkpoint. The FP4-Local layout keeps its shards in a `tensors/` folder. Needs numpy.
"""
from __future__ import annotations

import json
import pathlib
import re
import struct

import model_sections as S
import qwen4moe_spec as Q
import tiktoken_tokenizer as TT
from checkpoint_draft import (CheckpointMtp, PleFloat, PleNvfp4, _round_bf16, _ple_nvfp4_job,  # noqa: F401
                              ple_table)
from checkpoint_experts import (MXFP8, STATS_PRIOR, CheckpointExperts, ExpertsMxfp8, _expert_job,  # noqa: F401
                                csf_decode, expert_stats, mxfp8_expert_bytes, mxfp8_matrix, mxfp8_rows,
                                nvfp4_quantize, nvfp4_rows)
from checkpoint_file import (CSF_EXC, CSF_FIXED, E2M1, E4M3, FP8_BLOCK, HCSIDE, NVFP4, SKIP, TYPE_ID,  # noqa: F401
                             VALUES_PER_JOB, Checkpoint, bounded_imap, f32, fp8_block_dequant)
from checkpoint_tensors import (GLOBAL, I8_ALIGN, I8_SCALE_TYPES, INDEXER_QK, LAYER, METHODS,  # noqa: F401
                                QUANT_SIDE, CheckpointDense, DenseInt8, F16_MIN_NORMAL, HcFp8, HeadInt8, Tensor,
                                _index, _mat_job, fp8_row_quantize, i8_quantize)

UNUSED, NORMAL, CONTROL, USER_DEFINED = 5, 1, 3, 4
# The pre-tokenizer split of the qwen35 vocabulary as Hugging Face tokenizers writes it.
QWEN35_HF_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
                   r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


# ------------------------------------------------------------------ metadata and tokenizer
def front_matter(readme: pathlib.Path) -> dict:
    """The simple `key: value` / `key:\\n- item` YAML block at the top of a model card."""
    out, key = {}, None
    if not readme.is_file():
        return out
    lines = readme.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return out
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line.startswith("- ") and key:
            out.setdefault(key, []).append(line[2:].strip())
        elif ":" in line:
            key, v = (s.strip() for s in line.split(":", 1))
            if v:
                out[key] = v
    return out


def tokenizer_kv(ck: Checkpoint, pre_name: str = "qwen35", split: str = QWEN35_HF_SPLIT,
                 n_vocab: int | None = None) -> dict:
    """The tokenizer as GGUF metadata (llama.cpp's gpt2 conversion): ids without a token become `[PADn]` (unused),
    added tokens are control tokens when marked special or written `<|...|>`, other added tokens user-defined.
    `pre_name` is the pre-tokenizer the engine runs, `split` the one regex the checkpoint's tokenizer.json must carry
    for it; `n_vocab` the ids kept (default the config's vocab_size)."""
    d = ck.dir
    n_vocab = int(ck.text["vocab_size"]) if n_vocab is None else int(n_vocab)
    if (d / "tokenizer.json").is_file() or not (d / "tiktoken.model").is_file():
        # Qwen4 checkpoints may keep the Hugging Face tokenizer.json in tokenizer-compat/
        td = d if (d / "tokenizer.json").is_file() or not (d / "tokenizer-compat" / "tokenizer.json").is_file() else d / "tokenizer-compat"
        tj = json.loads((td / "tokenizer.json").read_text(encoding="utf-8"))
    else:   # tiktoken-encoded (Qwen4's root): the vocabulary, merges and special tokens come from tiktoken.model and the config
        td, tj = d, TT.tokenizer_json(d, n_vocab)
    tcfg_path = td / "tokenizer_config.json" if (td / "tokenizer_config.json").is_file() else d / "tokenizer_config.json"
    tcfg = json.loads(tcfg_path.read_text(encoding="utf-8"))
    model = tj.get("model", {})
    # Qwen4 hashes like Qwen3.5 but is tiktoken-encoded: a piece that is a vocabulary entry is that token (ignore_merges)
    if pre_name == "qwen35" and model.get("ignore_merges"):
        pre_name = "qwen4"
    if model.get("type") != "BPE":
        raise S.ConvertError(f"tokenizer.json: a {model.get('type')} model; only byte-level BPE is converted")
    pre = tj.get("pre_tokenizer") or {}
    splits = [p.get("pattern", {}).get("Regex") for p in pre.get("pretokenizers", []) if p.get("type") == "Split"]
    if splits != [split]:
        raise S.ConvertError(f"tokenizer.json: the pre-tokenizer is not the {pre_name} split")
    rev = {int(i): t for t, i in model["vocab"].items()}
    added = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    for i, a in added.items():
        rev[i] = a["content"]
    if max(rev) >= n_vocab:
        raise S.ConvertError(f"tokenizer.json: id {max(rev)} is beyond the vocabulary of {n_vocab}")
    tokens, types = [], []
    for i in range(n_vocab):
        if i not in rev:
            tokens.append(f"[PAD{i}]")
            types.append(UNUSED)
            continue
        t = rev[i]
        tokens.append(t)
        if i in added:
            special = added[i].get("special") or (t.startswith("<|") and t.endswith("|>"))
            types.append(CONTROL if special else USER_DEFINED)
        else:
            types.append(NORMAL)
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    ids = {t: i for i, t in enumerate(tokens)}

    def token_id(key):
        v = tcfg.get(key)
        v = v.get("content") if isinstance(v, dict) else v
        return ids.get(v) if v else None

    gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) if (d / "generation_config.json").is_file() else {}
    kv = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": pre_name, "tokenizer.ggml.tokens": tokens,
          "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": merges}
    eos, pad = token_id("eos_token"), token_id("pad_token")
    bos = token_id("bos_token")
    if bos is None:
        bos = gen.get("bos_token_id", ck.text.get("bos_token_id"))
    for k, v in (("eos", eos), ("padding", pad), ("bos", bos)):
        if v is not None:
            kv[f"tokenizer.ggml.{k}_token_id"] = int(v)
    kv["tokenizer.ggml.add_bos_token"] = bool(tcfg.get("add_bos_token", False))
    tpl = d / "chat_template.jinja"
    template = tpl.read_text(encoding="utf-8") if tpl.is_file() else tcfg.get("chat_template")
    if template:
        kv["tokenizer.chat_template"] = template
    # Qwen4 writes its chat with its own Python encoder (the Jinja template is for compatibility only); serve renders it
    if (d / "encoding_qwen4.py").is_file():
        kv["tokenizer.chat_protocol"] = "qwen4"
    return kv


def inference_kv(ck: Checkpoint) -> dict:
    """The GGUF metadata keys whose values steer inference (the shape of the model, its routing and RoPE, the token ids
    of the config), from config.json: what model_kv stores and what a pack made from another source is compared to."""
    c, tc = ck.config, ck.text
    dense = tc.get("model_type") in Q.DENSE_TYPES
    A = "qwen4exp."
    rope = tc.get("rope_parameters", {})
    head = int(tc["head_dim"])
    kv = {
        A + "block_count": int(tc["num_hidden_layers"]),
        A + "embedding_length": int(tc["hidden_size"]),
        A + "attention.head_count": int(tc["num_attention_heads"]),
        A + "attention.head_count_kv": int(tc["num_key_value_heads"]),
        A + "rope.dimension_sections": (list(rope.get("mrope_section", [])) + [0, 0, 0, 0])[:4],
        A + "rope.freq_base": f32(rope.get("rope_theta", tc.get("rope_theta"))),
        A + "attention.layer_norm_rms_epsilon": f32(tc["rms_norm_eps"]),
        A + "attention.key_length": head,
        A + "attention.value_length": head,
        A + "rope.dimension_count": int(head * float(rope.get("partial_rotary_factor", tc.get("partial_rotary_factor")))),
    }
    if dense:
        if "image_token_id" in c:
            kv[A + "image_token_id"] = int(c["image_token_id"])
        return kv
    kv.update({
        A + "expert_count": int(tc["num_experts"]),
        A + "expert_used_count": int(tc["num_experts_per_tok"]),
        A + "ple.eos_token_id": int(tc["eos_token_id"]),
        A + "ple.image_token_id": int(c["image_token_id"]),
    })
    return kv


def model_kv(ck: Checkpoint, file_type: int, name: str | None) -> dict:
    """The GGUF metadata the engine reads, from config.json, generation_config.json and the model card."""
    tc = ck.text
    try:
        spec = Q.Spec.from_text_config(tc)
    except Q.SpecError as e:
        raise S.ConvertError(f"config.json: {e}") from None
    A = spec.arch + "."
    d = ck.dir
    gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) if (d / "generation_config.json").is_file() else {}
    card = front_matter(d / "README.md")
    kinds = spec.kinds
    ik = inference_kv(ck)
    ple_layers = sorted({int(m.group(1)) for k in ck.t for m in [re.match(r"model\.language_model\.layers\.(\d+)\.ple\.key_proj\.weight$", k)] if m})
    pes = [f"model.language_model.layers.{l}.ple.ple_embedding." for l in ple_layers]   # one n-gram table per PLE layer
    kv = {"general.architecture": spec.arch, "general.type": "model"}
    if "top_k" in gen:
        kv["general.sampling.top_k"] = int(gen["top_k"])
    if "top_p" in gen:
        kv["general.sampling.top_p"] = f32(gen["top_p"])
    if "temperature" in gen:
        kv["general.sampling.temp"] = f32(gen["temperature"])
    if name:
        kv["general.name"] = name
    if "license" in card:
        kv["general.license"] = card["license"]
    if "license_name" in card:
        kv["general.license.name"] = card["license_name"]
    bases = card.get("base_model") or []
    bases = [bases] if isinstance(bases, str) else bases
    if bases:
        kv["general.base_model.count"] = len(bases)
        for i, b in enumerate(bases):
            org, _, repo = b.rpartition("/")
            kv[f"general.base_model.{i}.name"] = repo.replace("-", " ")
            if org:
                kv[f"general.base_model.{i}.organization"] = org
            kv[f"general.base_model.{i}.repo_url"] = f"https://huggingface.co/{b}"
    tags = list(card.get("tags") or [])
    if card.get("pipeline_tag") and card["pipeline_tag"] not in tags:
        tags.append(card["pipeline_tag"])
    if tags:
        kv["general.tags"] = tags
    kv.update({
        A + "block_count": ik[A + "block_count"],
        A + "context_length": int(tc["max_position_embeddings"]),
        A + "embedding_length": ik[A + "embedding_length"],
        A + "attention.head_count": ik[A + "attention.head_count"],
        A + "attention.head_count_kv": ik[A + "attention.head_count_kv"],
        A + "rope.dimension_sections": ik[A + "rope.dimension_sections"],
        A + "rope.freq_base": ik[A + "rope.freq_base"],
        A + "attention.layer_norm_rms_epsilon": ik[A + "attention.layer_norm_rms_epsilon"],
        A + "attention.key_length": ik[A + "attention.key_length"],
        A + "attention.value_length": ik[A + "attention.value_length"],
        "general.file_type": file_type,
        A + "ssm.conv_kernel": int(tc["linear_conv_kernel_dim"]),
        A + "ssm.state_size": int(tc["linear_key_head_dim"]),
        A + "ssm.group_count": int(tc["linear_num_key_heads"]),
        A + "ssm.time_step_rank": int(tc["linear_num_value_heads"]),
        A + "ssm.inner_size": int(tc["linear_num_value_heads"]) * int(tc["linear_value_head_dim"]),
        A + "attention.recurrent_layers": [k == "linear_attention" for k in kinds],
        A + "full_attention_interval": next(i + 1 for i, k in enumerate(spec.kinds) if k == Q.QSA),
        A + "rope.dimension_count": ik[A + "rope.dimension_count"],
        A + "hyper_connection.count": int(tc["hc_count"]),
        A + "hyper_connection.low_rank": int(tc["hc_lowrank"]),
        A + "attention.indexer.head_count": int(tc["indexer_n_heads"]),
        A + "attention.indexer.key_length": int(tc["indexer_head_dim"]),
        A + "attention.indexer.top_k": int(tc["indexer_budget"]),
        A + "attention.compress_ratios": [spec.idx_ratio if k == Q.QSA else 0 for k in spec.kinds],
        A + "ssm.output_gate_activation": spec.gate_act,
        A + "rope.mrope_interleaved": spec.mrope_interleaved,
        "general.quantization_version": 2,
    })
    if spec.dense:
        kv[A + "feed_forward_length"] = spec.dense_ff
        if A + "image_token_id" in ik:
            kv[A + "image_token_id"] = ik[A + "image_token_id"]
    else:
        kv.update({
            A + "expert_count": ik[A + "expert_count"],
            A + "expert_used_count": ik[A + "expert_used_count"],
            A + "expert_feed_forward_length": int(tc["moe_intermediate_size"]),
            A + "expert_shared_feed_forward_length": int(tc["shared_expert_intermediate_size"]),
            A + "expert_weights_norm": spec.norm_topk,
            A + "ple.eos_token_id": ik[A + "ple.eos_token_id"],
            A + "ple.image_token_id": ik[A + "ple.image_token_id"],
        })
    if ple_layers:     # a model without per-layer embeddings names none of these
        kv.update({
            A + "ple.layers": ple_layers,
            A + "ple.ngram_size": int(tc["ngram_size"]),
            A + "ple.heads_per_ngram": int(tc["heads_per_ngram"]),
            A + "ple.conv_kernel": int(tc["ple_conv_kernel_size"]),
            A + "embedding_length_per_layer_input": spec.ple_head_dim,
        })
        # the hash constants of each layer's table: the first table's keys carry no index, the k-th (k >= 1) is `ple.<k>.`
        for k, pe in enumerate(pes):
            q = A + "ple." + (f"{k}." if k else "")
            kv[q + "layer_multipliers"] = [int(v) for v in ck.values(pe + "layer_multipliers")]
            kv[q + "head_offsets"] = [int(v) for v in ck.values(pe + "ngram_heads_offsets")]
            kv[q + "head_vocab_sizes"] = [int(v) for v in ck.values(pe + "ngram_heads_vocab_sizes")]
    kv.update(tokenizer_kv(ck))
    return kv
