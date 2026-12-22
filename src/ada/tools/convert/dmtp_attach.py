"""--dmtp DIR --into PACK.xolotl: the DMTP block drafter joins a qwen4exp pack as the `dmtp` section.

DIR holds the drafter's model.safetensors (a DFlash2DraftModel over hyper-connections, with an attention output gate,
the T1 prefix conditioner and the candidate selector: BF16 tensors) and its config.json.  The file is stored whole;
meta.dmtp records where each tensor lies (offsets from the start of the section) and the settings the engine runs it by:
the block width, the mask token, the target layers whose outputs it reads, the sliding window, the hyper-connection
widths, the conditioner and the selector's rank and candidates.  The embedding and the head are the target's.  It sits
beside the `dflash2` section, no other section moves, and --roll-back restores the pack bit for bit.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from dfly_attach import read_header

SECTION = "dmtp"
ROTARY_FACTOR = 0.25
# the models a published DMTP draft exists for; a pack of any other model does not take one
DMTP_MODELS = ("Qwen4-35B-A3B",)
CONV_KERNEL = 2
CONV_PROJ_ROWS = 512


def die(msg: str):
    raise SystemExit(f"convert: {msg}")


def need(cfg: dict, key: str, where: str):
    if cfg.get(key) is None:
        die(f"{where}.{key} is missing")
    return cfg[key]


def shapes(hidden: int, vocab: int, layers: int, heads: int, kv_heads: int, head_dim: int, ff: int, hc: int, lowrank: int,
           rank: int, targets: int) -> dict[str, list[int]]:
    """The tensors the engine reads, by name and shape."""
    wide = hc * hidden
    mix = {"hc_norm.weight": [wide], "input_mix_weight_down.weight": [lowrank, wide], "input_mix_weight_up.weight": [wide, lowrank]}
    s = {
        "mtp_prefix_conditioner.norm.weight": [hidden],
        "mtp_prefix_conditioner.down_proj.weight": [lowrank, hidden],
        "mtp_prefix_conditioner.proj.weight": [hidden, lowrank],
        "candidate_selector.hidden_projection.weight": [rank, hidden],
        "candidate_selector.predecessor_codebook": [vocab, rank],
        "candidate_selector.successor_codebook": [vocab, rank],
        "fc.weight": [hidden, hidden * targets],
        "hidden_norm.weight": [hidden],
        "hc_mixer.hc_norm.weight": mix["hc_norm.weight"],
        "hc_mixer.input_mix_weight_down.weight": mix["input_mix_weight_down.weight"],
        "hc_mixer.input_mix_weight_up.weight": mix["input_mix_weight_up.weight"],
    }
    for i in range(layers):
        p = f"layers.{i}."
        qkv_wide = heads * head_dim
        for sub in ("attention", "mlp"):
            s |= {f"{p}{sub}_conv.base_kernel": [CONV_KERNEL, CONV_KERNEL, hidden],
                  f"{p}{sub}_conv.kernel_projection.weight": [CONV_PROJ_ROWS, hidden]}
        for sub in ("attn", "mlp"):
            s |= {f"{p}{sub}_hc.{k}": list(v) for k, v in mix.items()}
            s[f"{p}{sub}_hc.block_inject_weight.weight"] = [hc, wide]
        s |= {
            f"{p}self_attn.q_proj.weight": [qkv_wide, hidden],
            f"{p}self_attn.k_proj.weight": [kv_heads * head_dim, hidden],
            f"{p}self_attn.v_proj.weight": [kv_heads * head_dim, hidden],
            f"{p}self_attn.o_proj.weight": [hidden, qkv_wide],
            f"{p}self_attn.output_gate_proj.weight": [qkv_wide, hidden],
            f"{p}self_attn.q_norm.weight": [head_dim],
            f"{p}self_attn.k_norm.weight": [head_dim],
            f"{p}mlp.gate_proj.weight": [ff, hidden],
            f"{p}mlp.up_proj.weight": [ff, hidden],
            f"{p}mlp.down_proj.weight": [hidden, ff],
        }
    return s


def dmtp_record(path: Path, cfg: dict, hidden: int, vocab: int, n_layers: int) -> dict:
    """meta.dmtp for the drafter's file and config, checked against the target's widths."""
    if cfg.get("architectures") != ["DFlash2DraftModel"]:
        die(f"{path.parent}: config.json is not a DFlash2DraftModel's")
    dc = cfg.get("dflash_config")
    if not isinstance(dc, dict):
        die(f"{path.parent}: config.json has no dflash_config")
    layers = int(need(cfg, "num_hidden_layers", "config"))
    H = int(need(cfg, "hidden_size", "config"))
    if H != hidden:
        die(f"the drafter is {H} wide, the target {hidden}")
    if int(cfg.get("vocab_size", 0)) != vocab:
        die(f"the drafter's vocabulary is {cfg.get('vocab_size')} tokens, the target's {vocab}")
    heads = int(need(cfg, "num_attention_heads", "config"))
    kv_heads = int(need(cfg, "num_key_value_heads", "config"))
    head_dim = int(need(cfg, "head_dim", "config"))
    ff = int(need(cfg, "intermediate_size", "config"))
    if heads % kv_heads:
        die(f"{heads} heads over {kv_heads} KV heads is no grouped-query attention")
    if cfg.get("layer_types") != ["sliding_attention"] * (layers - 1) + ["full_attention"]:
        die(f"the engine runs {layers - 1} sliding-window layers then one full-attention layer")
    if [int(x) for x in dc.get("full_attention_layer_ids") or []] != [layers - 1]:
        die(f"dflash_config.full_attention_layer_ids is {dc.get('full_attention_layer_ids')}; the engine runs {[layers - 1]}")
    if cfg.get("is_causal") is not False:
        die("the engine runs the drafter's attention bidirectional over the block (is_causal false)")
    if float(cfg.get("partial_rotary_factor", 1.0)) != ROTARY_FACTOR:
        die(f"config.partial_rotary_factor is {cfg.get('partial_rotary_factor')}; the engine runs {ROTARY_FACTOR}")
    if (cfg.get("rope_scaling") or {}).get("rope_type", "default") != "default":
        die("the engine runs plain partial RoPE")
    for k in ("final_logit_softcapping", "projector_type", "attention_value_scale"):
        if dc.get(k) is not None:
            die(f"dflash_config.{k} is set; the engine runs without it")
    if float(dc.get("output_multiplier", 1.0)) != 1.0:
        die(f"dflash_config.output_multiplier is {dc['output_multiplier']}; the engine runs 1.0")
    if dc.get("attention_sink_bias") or cfg.get("attention_sink_bias") or cfg.get("attention_bias"):
        die("the engine runs the drafter's attention without biases or sinks")
    if dc.get("attention_mode", "gqa") != "gqa" or cfg.get("hidden_act", "silu") != "silu":
        die("the engine runs GQA attention and a SiLU MLP")
    for k, v in (("mask_mode", "consecutive"), ("feature_type", "fuse_hidden"), ("target_hidden_source", "post_next_hc_mix"),
                 ("hc_method", "gated_residual_simple"), ("conv_type", "dflash2"), ("mtp_t1_residual_type", "frozen_t1_lowrank_rmsnorm")):
        if dc.get(k) != v:
            die(f"dflash_config.{k} is {dc.get(k)!r}; the engine runs {v!r}")
    for k in ("use_attn_output_gate", "use_final_hc_mixer", "mtp", "mtp_prefix", "mtp_t1_residual"):
        if dc.get(k) is not True:
            die(f"dflash_config.{k} is {dc.get(k)!r}; the engine runs it")
    if dc.get("has_final_layernorm") is not False or dc.get("mtp_t1_residual_norm_zero_centered_gamma") is not False:
        die("the engine runs no final norm and a plain RMSNorm in the conditioner")
    gamma = dc.get("zero_centered_gamma")
    if not isinstance(gamma, dict) or any(gamma.get(k) is not True for k in ("block_norms", "hidden_norm", "hc_norm")):
        die("dflash_config.zero_centered_gamma must set block_norms, hidden_norm and hc_norm")
    if int(dc.get("conv_kernel_size") or 0) != CONV_KERNEL:
        die("the engine runs two-tap grouped convolutions")
    targets = sorted(int(x) for x in dc.get("target_layer_ids") or [])
    if not targets or len(targets) != len(set(targets)) or any(not 0 <= t < n_layers for t in targets):
        die(f"target layers {dc.get('target_layer_ids')} do not fit the target's {n_layers} layers")
    if int(dc.get("num_target_layers") or 0) != n_layers or int(dc.get("fc_in_features") or 0) != H * len(targets):
        die("dflash_config.num_target_layers or fc_in_features does not match the target_layer_ids")
    t1_slot = int(need(dc, "mtp_t1_input_slot", "dflash_config"))
    scored = [int(x) for x in dc.get("scored_query_slots") or []]
    # each scored row predicts the successor of the row before it, the first one of the T1 slot
    if not scored or scored != list(range(t1_slot, t1_slot + len(scored))):
        die(f"dflash_config.scored_query_slots is {dc.get('scored_query_slots')}; the engine scores the rows from the T1 slot on")
    block = int(dc.get("block_size") or 0)
    mask = int(dc.get("mask_token_id") or 0)
    if scored[-1] >= block:
        die(f"dflash_config.scored_query_slots {scored} do not fit the block of {block}")
    if int(dc.get("mtp_proposal_token_count") or 0) + int(dc.get("dflash_proposal_token_count") or 0) > int(dc.get("total_proposal_token_count") or 0):
        die("dflash_config.total_proposal_token_count is below its mtp and dflash counts")
    if not 0 <= mask < vocab:
        die(f"dflash_config.mask_token_id is {mask}, outside the {vocab}-token vocabulary")
    head, base = read_header(path)
    want = shapes(H, vocab, layers, heads, kv_heads, head_dim, ff, int(need(dc, "hc_count", "dflash_config")), int(need(dc, "hc_lowrank", "dflash_config")),
                  int(need(dc, "selector_rank", "dflash_config")), len(targets))
    tensors = {}
    for name, t in head.items():
        if name not in want:
            die(f"{path}: {name} is not a tensor the engine reads")
        if t["dtype"] != "BF16":
            die(f"{path}: {name} is {t['dtype']}; the engine reads the drafter's BF16 tensors")
        lo, hi = t["data_offsets"]
        if t["shape"] != want[name]:
            die(f"{path}: {name} is {t['shape']}, expected {want[name]}")
        if hi - lo != math.prod(t["shape"]) * 2:
            die(f"{path}: {name} has {hi - lo} bytes, expected {math.prod(t['shape']) * 2} for BF16 {t['shape']}")
        tensors[name] = {"shape": t["shape"], "offset": base + lo, "bytes": hi - lo}
    if missing := sorted(want.keys() - tensors.keys()):
        die(f"{path} lacks drafter tensors: {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}")
    for k in ("swa_window_size", "conv_group_size", "selector_top_k", "clip_mlp_output", "mtp_t1_residual_rank", "mtp_t1_residual_eps"):
        need(dc, k, "dflash_config")
    return {
        "section": SECTION, "format": "safetensors", "bytes": path.stat().st_size, "layers": layers,
        "block": block, "mask_token_id": mask, "mask_mode": dc["mask_mode"], "target_layers": targets,
        "window": int(dc["swa_window_size"]), "causal": False, "full_attention_layers": [layers - 1],
        "heads": heads, "kv_heads": kv_heads, "head_dim": head_dim, "rotary": int(ROTARY_FACTOR * head_dim), "ff": ff,
        "rope_theta": float(need(cfg, "rope_theta", "config")), "eps": float(cfg.get("rms_norm_eps", 1e-6)),
        "conv_group": int(dc["conv_group_size"]), "rank": int(dc["selector_rank"]), "top_k": int(dc["selector_top_k"]),
        "clip_mlp": float(dc["clip_mlp_output"]), "hc": int(dc["hc_count"]), "hc_lowrank": int(dc["hc_lowrank"]),
        "scored_rows": [scored[0], scored[-1]], "t1_slot": t1_slot,
        "conditioner": {"type": dc["mtp_t1_residual_type"], "rank": int(dc["mtp_t1_residual_rank"]),
                        "eps": float(dc["mtp_t1_residual_eps"])},
        "tensors": tensors,
    }


def add_dmtp(a, source_record=None) -> None:
    """--dmtp with --into: the drafter joins a qwen4exp pack that exists, whose other sections stay where and as they are."""
    from model_file import ModelFile, append_section
    pack = Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    d = Path(a.dmtp)
    src, cfg_path = d / "model.safetensors", d / "config.json"
    if not src.is_file() or not cfg_path.is_file():
        die(f"{d}: expected model.safetensors and config.json")
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    kv = meta.get("gguf_kv") or {}
    if kv.get("general.architecture") != "qwen4exp":
        die(f"{pack} is no qwen4exp pack")
    name = kv.get("general.name") or meta.get("name") or ""
    # GGUF metadata spells the model's name with spaces ("Qwen4 35B A3B"); the published draft names it with hyphens
    if name.split(" (")[0].replace(" ", "-") not in DMTP_MODELS:
        die(f"{pack} is {name or 'a pack that does not name its model'}, a model no dmtp draft exists for")
    if SECTION in m.names() or meta.get(SECTION):
        die(f"{pack} has a dmtp drafter already")
    vocab = len(kv["tokenizer.ggml.tokens"]) if isinstance(kv.get("tokenizer.ggml.tokens"), list) else int(kv.get("qwen4exp.vocab_size", 0))
    meta[SECTION] = dmtp_record(src, json.loads(cfg_path.read_text()), int(kv["qwen4exp.embedding_length"]), vocab,
                                int(kv["qwen4exp.block_count"]))
    if source_record is not None:
        meta.setdefault("sources", []).append(source_record(src))
    try:
        append_section(str(pack), SECTION, str(src), json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), a.undo_dir)
    except (ValueError, FileExistsError) as e:
        die(str(e))
    m = ModelFile(str(pack))
    if not m.verify(SECTION) or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections")
