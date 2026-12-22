"""--drafter DIR --into PACK.basalt: a DFlash 2 block drafter joins a qwen4exp pack as the `dflash2` section.

DIR holds the drafter's model.safetensors (a DFlash2DraftModel's BF16 tensors: fc, hidden_norm, norm, five layers with
their two grouped convolutions, the candidate selector) and its config.json.  The section holds the tensors the engine
reads, rounded for its decode windows as NInfer's Qwen4 recipe rounds them: fc, q, k, v, o and the MLP's projections as
NVFP4 planes where their dimensions fit (the matrix's FP32 scale in its record), a layer's q, k and v, and its gate and
up, only together since the engine runs one product's matrices in one format, else Q8_0 (one FP16 scale per 32 values);
the convolutions' kernel projections, the selector's projection and the rest BF16 as stored.  The drafter only shapes
drafts (each is verified exactly), so its rounding changes speed, never output.
meta.dflash2 records each tensor's type, where it lies (offsets from the start of the section), and the settings the engine runs it by: the
block width, the mask token, the target layers whose completed outputs it reads, the sliding window, the attention's
causality and the selector's rank and candidates.  The embedding and the head are the target's.  No other section moves,
and --roll-back restores the pack bit for bit.
"""
from __future__ import annotations

import contextlib
import json
import math
import re
import tempfile
from pathlib import Path

import numpy as np

from dfly_attach import read_header

SECTION = "dflash2"


@contextlib.contextmanager
def staged_file(folder: Path, prefix: str):
    """A temporary file in `folder` for a section's bytes, read back by name once written.  The caller closes it before
    that read: Windows refuses to open a NamedTemporaryFile a second time while it is open with delete on close.  It is
    removed on the way out."""
    f = tempfile.NamedTemporaryFile(dir=folder, prefix=prefix, suffix=".bin", delete=False)
    try:
        yield f
    finally:
        f.close()
        Path(f.name).unlink(missing_ok=True)


def die(msg: str):
    raise SystemExit(f"convert: {msg}")


def rope_theta(cfg: dict) -> float:
    """The drafter's RoPE base. transformers 5 writes rope_theta and rope_type under rope_parameters; older configs
    keep rope_theta at the top level and rope_type under rope_scaling."""
    rope = cfg.get("rope_scaling") or cfg.get("rope_parameters") or {}
    if float(cfg.get("partial_rotary_factor", 1.0)) != 1.0 or rope.get("rope_type", "default") != "default":
        die("the engine runs plain RoPE over the whole head")
    theta = cfg.get("rope_theta") or rope.get("rope_theta")
    if not theta:
        die("config.json gives no rope_theta")
    return float(theta)


def wanted(layers: int) -> set[str]:
    """The tensor names the engine reads."""
    names = {"fc.weight", "hidden_norm.weight", "norm.weight", "candidate_selector.hidden_projection.weight",
             "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"}
    for i in range(layers):
        names |= {f"layers.{i}.{s}" for s in (
            "input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_proj.weight",
            "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.q_norm.weight",
            "self_attn.k_norm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
            "attention_conv.base_kernel", "attention_conv.kernel_projection.weight", "mlp_conv.base_kernel",
            "mlp_conv.kernel_projection.weight")}
    return names


Q8 = ("fc.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
      "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")

# the engine runs one product's matrices in one format (dflash2_load.cpp refuses a mix): a layer's q, k and v share one
# stored type, and its gate and up share one
Q8_GROUPS = (("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"),
             ("mlp.gate_proj.weight", "mlp.up_proj.weight"))


def stored_type(name: str, shape: list[int]) -> str:
    """The type a drafter tensor is stored as: Q8_0 needs columns in 32s."""
    if len(shape) == 2 and name.endswith(Q8) and shape[1] % 32 == 0:
        return "Q8_0"
    return "BF16"


def nvfp4_fits(shape: list[int]) -> bool:
    """A 2-D shape the NVFP4 planes run: rows a multiple of 128, K a multiple of 64 (nvfp4_planes.hpp's fits)."""
    return len(shape) == 2 and min(shape) > 0 and shape[0] % 128 == 0 and shape[1] % 64 == 0


def section_types(tensors: dict) -> dict[str, str]:
    """Each tensor's stored type: the NVFP4 planes where a projection fits, else stored_type's Q8_0 or BF16.  A group
    ({q, k, v} and {gate, up}) takes the planes only when every member fits and falls back as a whole otherwise; fc, o
    and down are decided on their own."""
    def one(name: str, shape: list[int]) -> str:
        kind = stored_type(name, shape)
        return "NVFP4_PLANES" if kind == "Q8_0" and nvfp4_fits(shape) else kind

    types = {name: one(name, t["shape"]) for name, t in tensors.items()}
    groups = {}
    for name in tensors:
        m = re.fullmatch(r"layers\.\d+\.(.+)", name)
        if m is None:
            continue
        for gi, group in enumerate(Q8_GROUPS):
            if m.group(1) in group:
                groups.setdefault((name[:m.start(1)], gi), []).append(name)
    for members in groups.values():
        kinds = {types[n] for n in members}
        kind = "BF16" if "BF16" in kinds else "Q8_0" if "Q8_0" in kinds else "NVFP4_PLANES"
        for n in members:
            types[n] = kind
    return types


def round_tensor(name: str, raw: np.ndarray, shape: list[int], kind: str | None = None) -> tuple[bytes, str, float | None]:
    """A BF16 tensor's bytes as stored in the section and its type; `kind` None asks stored_type.  The NVFP4 planes carry
    the matrix's FP32 scale as the record's scale."""
    import model_sections as S
    kind = stored_type(name, shape) if kind is None else kind
    if kind == "BF16":
        return raw.tobytes(), kind, None
    if kind == "NVFP4_PLANES":
        import checkpoint_experts
        import checkpoint_qwen35 as Q35
        codes, sc, gs = checkpoint_experts.nvfp4_quantize(S._bf16_to_f32(raw).reshape(shape))
        return codes.tobytes() + Q35.nvfp4_scale_tiles(sc).tobytes(), kind, float(np.float32(gs))
    return S.q8_0(S._bf16_to_f32(raw).reshape(shape)), kind, None


def write_section(path: Path, tensors: dict, out) -> None:
    """The section's bytes into `out` (a binary file), each tensor rounded (round_tensor, at the type section_types
    decided) at a 256-byte boundary; fills in each record's type, offset, bytes and scale."""
    data = np.memmap(path, dtype=np.uint8, mode="r")
    types = section_types(tensors)
    at = 0
    for name, t in tensors.items():
        raw = np.asarray(data[t["offset"]:t["offset"] + t["bytes"]]).view(np.uint16)
        blob, kind, scale = round_tensor(name, raw, t["shape"], types[name])
        pad = -at % 256
        out.write(b"\0" * pad)
        at += pad
        t.update({"type": kind, "offset": at, "bytes": len(blob)})
        if scale is not None:
            t["scale"] = scale
        out.write(blob)
        at += len(blob)


def dflash2_record(path: Path, cfg: dict, hidden: int, vocab: int, n_layers: int) -> dict:
    """meta.dflash2 for the drafter's file and config, checked against the target's widths."""
    if cfg.get("architectures") != ["DFlash2DraftModel"]:
        die(f"{path.parent}: config.json is not a DFlash2DraftModel's")
    dc = cfg.get("dflash_config") or {}
    layers = int(cfg["num_hidden_layers"])
    H = int(cfg["hidden_size"])
    if H != hidden:
        die(f"the drafter is {H} wide, the target {hidden}")
    if int(cfg.get("vocab_size", 0)) != vocab:
        die(f"the drafter's vocabulary is {cfg.get('vocab_size')} tokens, the target's {vocab}")
    for k in ("output_multiplier",):
        if float(dc.get(k, 1.0)) != 1.0:
            die(f"dflash_config.{k} is {dc[k]}; the engine runs 1.0")
    for k in ("final_logit_softcapping", "projector_type", "attention_value_scale"):
        if dc.get(k) is not None:
            die(f"dflash_config.{k} is set; the engine runs without it")
    if dc.get("attention_sink_bias") or cfg.get("attention_sink_bias") or cfg.get("attention_bias"):
        die("the engine runs the drafter's attention without biases or sinks")
    if dc.get("attention_mode", "gqa") != "gqa" or cfg.get("hidden_act", "silu") != "silu":
        die("the engine runs GQA attention and a SiLU MLP")
    if int(dc.get("conv_kernel_size") or 0) != 2:
        die("the engine runs two-tap grouped convolutions")
    types = cfg.get("layer_types") or []
    if len(types) != layers or any(t != "sliding_attention" for t in types):
        die("the engine runs sliding-window layers only")
    theta = rope_theta(cfg)
    targets = [int(x) for x in dc["target_layer_ids"]]
    if not targets or any(not 0 <= t < n_layers - 1 for t in targets):
        die(f"target layers {targets} do not fit the target's {n_layers} layers")
    head, base = read_header(path)
    tensors = {}
    for name, t in head.items():
        if t["dtype"] != "BF16":
            die(f"{path}: {name} is {t['dtype']}; the engine reads the drafter's BF16 tensors")
        lo, hi = t["data_offsets"]
        if hi - lo != math.prod(t["shape"]) * 2:
            die(f"{path}: {name} has {hi - lo} bytes, expected {math.prod(t['shape']) * 2} for BF16 {t['shape']}")
        tensors[name] = {"shape": t["shape"], "offset": base + lo, "bytes": hi - lo}
    want = wanted(layers)
    if missing := sorted(want - tensors.keys()):
        die(f"{path} lacks drafter tensors: {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}")
    if tensors["fc.weight"]["shape"] != [H, H * len(targets)]:
        die(f"fc.weight is {tensors['fc.weight']['shape']}, expected [{H}, {H * len(targets)}]")
    return {
        "section": SECTION, "format": "tensors", "layers": layers,
        "block": int(dc.get("block_size") or cfg["block_size"]), "mask_token_id": int(dc["mask_token_id"]),
        "target_layers": targets, "window": int(cfg["sliding_window"]), "causal": bool(cfg.get("is_causal", False)),
        "heads": int(cfg["num_attention_heads"]), "kv_heads": int(cfg["num_key_value_heads"]),
        "head_dim": int(cfg["head_dim"]), "ff": int(cfg["intermediate_size"]),
        "rope_theta": theta, "eps": float(cfg.get("rms_norm_eps", 1e-6)),
        "conv_group": int(dc["conv_group_size"]), "rank": int(dc["selector_rank"]), "top_k": int(dc["selector_top_k"]),
        "tensors": {k: v for k, v in tensors.items() if k in want},
    }


def add_dflash2(a, source_record=None) -> None:
    """--drafter with --into: the drafter joins a qwen4exp pack that exists, whose other sections stay where and as they are."""
    from model_file import ModelFile, append_section
    pack = Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    d = Path(a.drafter)
    src, cfg_path = d / "model.safetensors", d / "config.json"
    if not src.is_file() or not cfg_path.is_file():
        die(f"{d}: expected model.safetensors and config.json")
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    kv = meta.get("gguf_kv") or {}
    if kv.get("general.architecture") != "qwen4exp":
        die(f"{pack} is no qwen4exp pack")
    if SECTION in m.names() or meta.get("dflash2"):
        die(f"{pack} has a block drafter already")
    vocab = len(kv["tokenizer.ggml.tokens"]) if isinstance(kv.get("tokenizer.ggml.tokens"), list) else int(kv.get("qwen4exp.vocab_size", 0))
    rec = dflash2_record(src, json.loads(cfg_path.read_text()), int(kv["qwen4exp.embedding_length"]), vocab,
                         int(kv["qwen4exp.block_count"]))
    if source_record is not None:
        meta.setdefault("sources", []).append(source_record(src))
    with staged_file(pack.parent, ".dflash2-") as tmp:
        write_section(src, rec["tensors"], tmp)
        rec["bytes"] = tmp.tell()
        tmp.close()
        meta["dflash2"] = rec
        try:
            append_section(str(pack), SECTION, tmp.name, json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), a.undo_dir)
        except (ValueError, FileExistsError) as e:
            die(str(e))
    m = ModelFile(str(pack))
    if not m.verify(SECTION) or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections")
