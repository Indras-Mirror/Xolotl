"""The vision tower of a museglimmer pack (Muse Glimmer 1.5's perception encoder: a ViT over 14-pixel patches with window
and full attention layers, a 2 x 2 pixel shuffle, a two-layer adapter and the projection to the text width), straight
from Meta's NVFP4 release, for checkpoint_museglimmer.py; and the byte check of those tensors for verify_museglimmer.py.

  v.patch_embd, v.position_embd, v.ln_pre.*, v.ln_post.*, v.blk.L.ln1.*, v.blk.L.ln2.*, the biases,
  v.adapter_fc1, v.adapter_fc2, v.projection
                        BF16 as stored
  v.blk.L.attn_qkv      the q, k and v projections (MXFP8: E4M3 codes, one UE8M0 scale per 32 values) stacked by rows as
                        one MXFP8 matrix (type 46: per 128 values the 4 scale bytes of its 32-value groups, then the 128
                        codes); v.blk.L.attn_qkv.bias the three biases one after the other
  v.blk.L.attn_out, v.blk.L.ffn_down
                        MXFP8 (type 46), the codes and scales as stored, moved into blocks
  v.blk.L.ffn_up        the MLP's fc1 (W4A16 NVFP4) as NVFP4_PLANES with its tensor scale `.scale`, as the text model's

Every value is the release's bytes; verify_museglimmer.py undoes each move with release_bits() below. Needs numpy.
"""
from __future__ import annotations

import math

import numpy as np

import model_sections as S

ARCH = "museglimmer"
MXFP8 = 46
VIS = "model.vision_tower."
GLOBALS = {   # pack name -> release name, BF16 as stored
    "v.patch_embd": VIS + "patch_embedder.patch_embedding.weight",
    "v.position_embd": VIS + "patch_embedder.position_embedding_table.weight",
    "v.ln_pre.weight": VIS + "ln_pre.weight",
    "v.ln_pre.bias": VIS + "ln_pre.bias",
    "v.ln_post.weight": VIS + "ln_post.weight",
    "v.ln_post.bias": VIS + "ln_post.bias",
    "v.adapter_fc1": "model.vision_adapter.fc1.weight",
    "v.adapter_fc2": "model.vision_adapter.fc2.weight",
    "v.projection": "model.vision_projection.weight",
}
LAYER_BF16 = {   # pack suffix -> release suffix under layers.L.
    "ln1.weight": "norm1.weight", "ln1.bias": "norm1.bias", "ln2.weight": "norm2.weight", "ln2.bias": "norm2.bias",
    "attn_out.bias": "attn.proj.bias", "ffn_up.bias": "mlp.fc1.bias", "ffn_down.bias": "mlp.fc2.bias",
}
QKV = ("attn.q_proj", "attn.k_proj", "attn.v_proj")
ROW_CHUNK = 1024


def present(ck) -> bool:
    """The release carries a vision tower (its config names one)."""
    return bool(ck.config.get("vision_config"))


class VisionGeometry:
    """The tower's shape from config.json, checked against what the engine runs."""

    def __init__(self, ck):
        c, v = ck.config, ck.config["vision_config"]
        if v.get("model_type") != "muse_glimmer_vision":
            raise S.ConvertError(f"config.json: vision model_type {v.get('model_type')!r}, expected muse_glimmer_vision")
        self.w = int(v["hidden_size"])
        self.ff = int(v["intermediate_size"])
        self.layers = int(v["num_hidden_layers"])
        self.heads = int(v["num_attention_heads"])
        self.patch = int(v["patch_size"])
        self.merge = int(v["merge_size"])
        self.temporal = int(v["patch_temporal"])
        self.pos_h, self.pos_w = int(v["pos_emb_height"]), int(v["pos_emb_width"])
        self.eps = float(v["layer_norm_eps"])
        self.theta = float(v.get("rope_parameters", {}).get("rope_theta", 10000.0))
        self.kinds = list(v["layer_types"])
        # a video group's patch grid is averaged over squares of sqrt(ratio) patches before the 2 x 2 merge; vLLM's port
        # reads the ratio from vision_config, else from the video processor's config
        self.video_ratio = v.get("video_compression_ratio")
        self.proj_hidden = int(c["projector_hidden_size"])
        self.out_hidden = int(c["out_hidden_size"])
        self.text_w = int(ck.text["hidden_size"])
        if self.w % self.heads or self.w // self.heads != 96:
            raise S.ConvertError(f"config.json: vision heads of {self.w // max(self.heads, 1)}; the engine runs 96")
        if self.merge != 2 or self.temporal != 2 or self.pos_h != self.pos_w:
            raise S.ConvertError("config.json: the engine runs a 2 x 2 merge, 2-frame patches and a square position table")
        if self.out_hidden != self.w * self.merge ** 2:
            raise S.ConvertError(f"config.json: out_hidden_size {self.out_hidden} is not the merged width {self.w * 4}")
        for k in ("hidden_act",):
            if v.get(k) != "gelu":
                raise S.ConvertError(f"config.json: vision {k} {v.get(k)!r}; the engine runs gelu")
        if c.get("projector_hidden_act") != "gelu":
            raise S.ConvertError(f"config.json: projector_hidden_act {c.get('projector_hidden_act')!r}; the engine runs gelu")
        if len(self.kinds) != self.layers or set(self.kinds) - {"window_attention", "full_attention"}:
            raise S.ConvertError("config.json: vision layer_types do not name window or full attention for every layer")
        if self.w % 128 or self.ff % 128:
            raise S.ConvertError("config.json: vision widths must be whole MXFP8 blocks of 128")
        layers = (c.get("quantization_config") or {}).get("quantized_layers", {})
        for l in range(self.layers):
            P = f"{VIS}layers.{l}."
            for n in QKV + ("attn.proj", "mlp.fc2"):
                if layers.get(P + n, {}).get("quant_algo") != "MXFP8":
                    raise S.ConvertError(f"quantization_config: {P + n} is not MXFP8")
            if layers.get(P + "mlp.fc1", {}).get("quant_algo") != "W4A16_NVFP4":
                raise S.ConvertError(f"quantization_config: {P}mlp.fc1 is not W4A16_NVFP4")


def mxfp8_blocks(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """E4M3 codes [rows][K] and UE8M0 scales [rows][K/32] -> type 46 rows: per 128 values the 4 scales, then the codes."""
    rows, K = codes.shape
    return np.concatenate([scales.reshape(rows, K // 128, 4), codes.reshape(rows, K // 128, 128)], axis=2).reshape(-1)


def blocks_split(b: np.ndarray, rows: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    """mxfp8_blocks undone: type 46 bytes -> codes [rows][K], scales [rows][K/32]."""
    t = b.reshape(rows, K // 128, 132)
    return np.ascontiguousarray(t[:, :, 4:]).reshape(rows, K), np.ascontiguousarray(t[:, :, :4]).reshape(rows, K // 32)


def add(plan) -> None:
    """The tower's tensors appended to `plan` (checkpoint_museglimmer.Plan), after the text model's."""
    ck = plan.ck
    vg = VisionGeometry(ck)
    plan.vg = vg
    W, F = vg.w, vg.ff
    shapes = {"v.patch_embd": [W, vg.temporal * 3 * vg.patch ** 2], "v.position_embd": [vg.pos_h * vg.pos_w, W],
              "v.adapter_fc1": [vg.proj_hidden, vg.out_hidden], "v.adapter_fc2": [vg.proj_hidden, vg.proj_hidden],
              "v.projection": [vg.text_w, vg.proj_hidden]}
    for name, src in GLOBALS.items():
        bf16(plan, name, src, shapes.get(name, [W]))
    for l in range(vg.layers):
        P, b = f"{VIS}layers.{l}.", f"v.blk.{l}."
        for suf, src in LAYER_BF16.items():
            bf16(plan, b + suf, P + src, [F] if suf == "ffn_up.bias" else [W])
        mxfp8(plan, b + "attn_qkv", [P + n for n in QKV], W, [W, W, W])
        stacked_bf16(plan, b + "attn_qkv.bias", [P + n + ".bias" for n in QKV], W)
        mxfp8(plan, b + "attn_out", [P + "attn.proj"], W, [W])
        plan.fp4(b + "ffn_up", [P + "mlp.fc1"], W, rows=[F])
        mxfp8(plan, b + "ffn_down", [P + "mlp.fc2"], F, [W])
    used = {s for it in plan.items for s in it[5]}
    left = [k for k in ck.t if k.startswith((VIS, "model.vision_adapter.", "model.vision_projection.")) and k not in used]
    if left:
        raise S.ConvertError("vision tensors with no pack counterpart: " + ", ".join(left[:8]))


def bf16(plan, name, src, shape):
    """A BF16 tensor as stored; `shape` the release's (rows first), ne the GGUF order (contiguous axis first)."""
    plan.ck.need(src, "BF16", shape)
    ne = list(reversed(shape))
    plan.add(name, "BF16", ne, lambda: plan.ck.raw(src), "as_stored", [src])


def stacked_bf16(plan, name, srcs, n):
    """BF16 vectors of n values each, one after the other."""
    for s in srcs:
        plan.ck.need(s, "BF16", [n])
    plan.add(name, "BF16", [n * len(srcs)], lambda: b"".join(plan.ck.raw(s) for s in srcs), "bf16_stacked", srcs)


def mxfp8(plan, name, bases, K, rows):
    """MXFP8 matrices `bases` (`<base>.weight` F8_E4M3 [r][K], `.weight_scale_inv` U8 [r][K/32]) stacked by rows into
    one type 46 matrix."""
    ck = plan.ck
    for b, r in zip(bases, rows):
        ck.need(b + ".weight", "F8_E4M3", [r, K])
        ck.need(b + ".weight_scale_inv", "U8", [r, K // 32])

    def chunks():
        for b, r in zip(bases, rows):
            for r0 in range(0, r, ROW_CHUNK):
                n = min(ROW_CHUNK, r - r0)
                c = ck.raw_rows(b + ".weight", r0, n, K)
                s = ck.raw_rows(b + ".weight_scale_inv", r0, n, K // 32)
                if ((c & 0x7F) == 0x7F).any() or (s == 0xFF).any():
                    raise S.ConvertError(f"{b}: a NaN E4M3 code or UE8M0 scale")
                yield mxfp8_blocks(c, s).tobytes()
    plan.add(name + ".weight", "MXFP8", [K, sum(rows)], chunks, "mxfp8_blocks",
             [b + s for b in bases for s in (".weight", ".weight_scale_inv")])


def type_bytes(type_name, ne):
    if type_name == "MXFP8":
        return ne[1] * ne[0] // 128 * 132
    return None


def video_ratio(from_config, vid: dict) -> int:
    """video_compression_ratio as vLLM's port takes it: vision_config's, else the video processor's, else 1; a positive
    perfect square."""
    r = from_config if from_config is not None else vid.get("video_compression_ratio", 1)
    r = int(r or 1)
    if r < 1 or math.isqrt(r) ** 2 != r:
        raise S.ConvertError(f"video_compression_ratio {r}: a positive perfect square (1, 4, 16, ...)")
    return r


def kv(ck) -> dict:
    """The tower's GGUF metadata."""
    vg = VisionGeometry(ck)
    A = ARCH + ".vision."
    pp = ck.dir / "processor_config.json"
    import json
    proc = json.loads(pp.read_text(encoding="utf-8")) if pp.is_file() else {}
    img, vid = proc.get("image_processor", {}), proc.get("video_processor", {})
    return {
        A + "block_count": vg.layers,
        A + "embedding_length": vg.w,
        A + "feed_forward_length": vg.ff,
        A + "attention.head_count": vg.heads,
        A + "attention.layer_norm_epsilon": float(np.float32(vg.eps)),
        A + "full_attention_pattern": [k == "full_attention" for k in vg.kinds],
        A + "patch_size": vg.patch,
        A + "merge_size": vg.merge,
        A + "temporal_patch_size": vg.temporal,
        A + "position_grid": vg.pos_h,
        A + "rope.freq_base": float(np.float32(vg.theta)),
        A + "projector_hidden_size": vg.proj_hidden,
        A + "max_image_tokens": int(img.get("max_image_tokens", 4096)),
        A + "max_video_frame_tokens": int(vid.get("max_video_frame_tokens", 256)),
        A + "video_fps": float(np.float32(vid.get("fps", 2.0))),
        A + "video_max_frames": int(vid.get("num_frames", 600)),
        A + "video_compression_ratio": video_ratio(vg.video_ratio, vid),
    }


# ------------------------------------------------------------------ verify

def release_bits(meta: dict, tensor, ck, same, bad, untile) -> set:
    """Each release vision tensor rebuilt from the pack's bytes alone (`tensor(name)` -> (bytes, table entry)) and compared
    with the release's by `same(src, bytes)`; returns the pack names it covered."""
    seen = set()
    for name, t in meta["tensors"].items():
        if not name.startswith("v."):
            continue
        seen.add(name)
        how = t.get("how")
        b, _ = tensor(name)
        if how == "as_stored":
            src = GLOBALS.get(name)
            if src is None:
                l, rest = name[6:].split(".", 1)
                src = f"{VIS}layers.{l}." + LAYER_BF16.get(rest, "?")
            if src not in ck.t:
                bad(f"{name}: no release tensor of that name")
                continue
            same(src, b)
        elif how == "bf16_stacked":
            l = name[6:].split(".", 1)[0]
            at = 0
            for n in QKV:
                src = f"{VIS}layers.{l}.{n}.bias"
                k = ck.t[src][4]
                same(src, b[at:at + k])
                at += k
            if at != b.size:
                bad(f"{name}: {b.size} bytes, the release's biases {at}")
        elif how == "mxfp8_blocks":
            K, R = t["shape"]
            l, rest = name[6:].split(".", 1)
            P = f"{VIS}layers.{l}."
            srcs = {"attn_qkv.weight": [P + n for n in QKV], "attn_out.weight": [P + "attn.proj"],
                    "ffn_down.weight": [P + "mlp.fc2"]}.get(rest)
            if srcs is None or b.size != R * K // 128 * 132:
                bad(f"{name}: not a tower matrix of its size")
                continue
            codes, scales = blocks_split(np.asarray(b), R, K)
            at = 0
            for src in srcs:
                r = ck.t[src + ".weight"][3][0]
                same(src + ".weight", codes[at:at + r])
                same(src + ".weight_scale_inv", scales[at:at + r])
                at += r
            if at != R:
                bad(f"{name}: {R} rows, the release's {at}")
        elif how == "weight_scale_2":
            base = name[:-len(".scale")]
            l = base[6:].split(".", 1)[0]
            src = f"{VIS}layers.{l}.mlp.fc1"
            pb, wt = tensor(base + ".weight")
            K, R = wt["shape"]
            same(src + ".weight_scale_2", b)
            codes, sc = untile(np.asarray(pb), R, K)
            r = ck.t[src + ".weight"][3][0]
            same(src + ".weight", codes[:r])
            same(src + ".weight_scale", sc[:r])
            if codes[r:].any() or sc[r:].any():
                bad(f"{base}: padding rows that are not zero")
        elif how == "nvfp4_as_stored":
            pass                                  # with its .scale above
        else:
            bad(f"{name}: an unknown move {how!r}")
    return seen


def release_names(ck) -> set:
    return {k for k in ck.t if k.startswith((VIS, "model.vision_adapter.", "model.vision_projection."))}
