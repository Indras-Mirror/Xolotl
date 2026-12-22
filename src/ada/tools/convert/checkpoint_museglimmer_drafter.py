"""The DFlash 2 block drafter of a museglimmer pack (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant: a
DFlash2DraftModel of five non-causal sliding-window layers whose attention and MLP sit inside two-tap dynamic
convolutions, a projection of five target layers' outputs, and a low-rank candidate selector; its projections W4A16
NVFP4 from Model Optimizer), for checkpoint_museglimmer.py --drafter DIR; and the byte check of those tensors for
verify_museglimmer.py.

  dflash.blk.L.attn_q / attn_k / attn_v / attn_output / ffn_gate / ffn_up / ffn_down
                        NVFP4_PLANES with the tensor scale as `.scale`, as the text model's (codes as stored, block scales
                        in 128-row tiles)
  dflash.fc.J           the feature projection ([H][T H], the T target layers' outputs side by side) cut by columns into
                        one [H][H] NVFP4_PLANES matrix per target layer J (its codes' and block scales' columns as stored;
                        a cut at whole 64-value groups), each with the one tensor scale as `.scale`: the engine projects
                        a target layer's rows as the layer ends
  dflash.hidden_norm.weight, dflash.norm.weight, dflash.blk.L.attn_norm / post_attention_norm / attn_q_norm /
  attn_k_norm.weight    BF16 as stored (plain RMS norm weights)
  dflash.blk.L.attn_conv.base / ffn_conv.base
                        the convolutions' base kernels [2][2][H], BF16 as stored
  dflash.blk.L.attn_conv.weight / ffn_conv.weight
                        the convolutions' kernel projections [4 H / group][H], BF16 as stored
  dflash.selector.hidden.weight, dflash.selector.pred, dflash.selector.succ
                        the selector's hidden projection [rank][H] and codebooks [vocab][rank], BF16 as stored

The drafter has no embedding or head: it reads the model's. Every value is the release's bytes; release_bits() undoes
each move. Needs numpy.
"""
from __future__ import annotations

import hashlib
import pathlib

import numpy as np

import checkpoint as C
import model_sections as S

ARCH = "museglimmer"
FP4 = {   # pack suffix under dflash.blk.L. -> release name under layers.L.
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
}
LAYER_BF16 = {   # pack suffix -> release suffix under layers.L.
    "attn_norm.weight": "input_layernorm.weight", "post_attention_norm.weight": "post_attention_layernorm.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight", "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_conv.base": "attention_conv.base_kernel", "attn_conv.weight": "attention_conv.kernel_projection.weight",
    "ffn_conv.base": "mlp_conv.base_kernel", "ffn_conv.weight": "mlp_conv.kernel_projection.weight",
}
GLOBAL_BF16 = {
    "dflash.hidden_norm.weight": "hidden_norm.weight", "dflash.norm.weight": "norm.weight",
    "dflash.selector.hidden.weight": "candidate_selector.hidden_projection.weight",
    "dflash.selector.pred": "candidate_selector.predecessor_codebook",
    "dflash.selector.succ": "candidate_selector.successor_codebook",
}


class DrafterGeometry:
    """The drafter's shape from its config.json, checked against the model's and against what the engine runs."""

    def __init__(self, dck, ck):
        c = dck.config
        if c.get("architectures") != ["DFlash2DraftModel"]:
            raise S.ConvertError(f"{dck.dir}: not a DFlash2DraftModel")
        dc = c.get("dflash_config") or {}
        self.layers = int(c["num_hidden_layers"])
        self.h, self.ff, self.vocab = int(c["hidden_size"]), int(c["intermediate_size"]), int(c["vocab_size"])
        self.n_head, self.n_kv, self.hd = int(c["num_attention_heads"]), int(c["num_key_value_heads"]), int(c["head_dim"])
        self.eps = float(c["rms_norm_eps"])
        rope = c.get("rope_parameters") or {}
        if rope.get("rope_type", "default") != "default":
            raise S.ConvertError(f"{dck.dir}: rope_type {rope.get('rope_type')}; the engine runs the default rotation")
        self.theta = float(rope["rope_theta"])
        self.window = int(c["sliding_window"])
        self.block = int(dc["block_size"])
        self.mask = int(dc["mask_token_id"])
        self.targets = [int(t) for t in dc["target_layer_ids"]]
        self.conv_kernel, self.conv_group = int(dc["conv_kernel_size"]), int(dc["conv_group_size"])
        self.rank, self.top_k = int(dc["selector_rank"]), int(dc["selector_top_k"])
        tc = ck.text
        if self.h != int(tc["hidden_size"]) or self.vocab != int(tc["vocab_size"]):
            raise S.ConvertError(f"{dck.dir}: the drafter's width or vocabulary differs from the model's")
        if int(c.get("num_target_layers", tc["num_hidden_layers"])) != int(tc["num_hidden_layers"]):
            raise S.ConvertError(f"{dck.dir}: drafted for a model of {c.get('num_target_layers')} layers")
        if any(t < 0 or t >= int(tc["num_hidden_layers"]) for t in self.targets) or not self.targets:
            raise S.ConvertError(f"{dck.dir}: a target layer past the model's layers")
        if c.get("is_causal") is not False or set(c.get("layer_types", [])) != {"sliding_attention"} \
                or not c.get("use_sliding_window", True):
            raise S.ConvertError(f"{dck.dir}: only the non-causal sliding-window drafter is converted")
        if c.get("hidden_act", "silu") != "silu" or c.get("attention_bias", False):
            raise S.ConvertError(f"{dck.dir}: the engine runs SiLU and no attention bias")
        if self.conv_kernel != 2 or self.h % self.conv_group:
            raise S.ConvertError(f"{dck.dir}: the engine runs two-tap convolutions over whole groups")
        if not 0 <= self.mask < self.vocab or not 2 <= self.block <= 16:
            raise S.ConvertError(f"{dck.dir}: mask token {self.mask} or block {self.block} out of range")
        if not 1 <= self.top_k <= 64 or self.rank % 32 or not 0 < self.rank <= 1024:
            raise S.ConvertError(f"{dck.dir}: selector rank {self.rank} / top-k {self.top_k}")
        q = c.get("quantization_config") or {}
        if q.get("quant_method") != "modelopt" or q.get("quant_algo") != "W4A16_NVFP4" or int(q.get("group_size", 0)) != 16:
            raise S.ConvertError(f"{dck.dir}: not Model Optimizer's W4A16_NVFP4 export")


def present(a) -> bool:
    return bool(getattr(a, "drafter", None))


def add(plan, dck) -> None:
    """The drafter's tensors appended to `plan` (checkpoint_museglimmer.Plan) from the drafter release `dck`."""
    dg = DrafterGeometry(dck, plan.ck)
    plan.dg = dg
    H, FF = dg.h, dg.ff
    qd, kd = dg.n_head * dg.hd, dg.n_kv * dg.hd
    dyn = 2 * dg.conv_kernel * (H // dg.conv_group)   # the pre- and post-convolution taps of every group
    fc_slices(plan, dck, H, len(dg.targets))
    for name, src in GLOBAL_BF16.items():
        shape = {"dflash.selector.hidden.weight": [dg.rank, H], "dflash.selector.pred": [dg.vocab, dg.rank],
                 "dflash.selector.succ": [dg.vocab, dg.rank]}.get(name, [H])
        bf16(plan, dck, name, src, shape)
    for l in range(dg.layers):
        P, b = f"layers.{l}.", f"dflash.blk.{l}."
        for suf, src in LAYER_BF16.items():
            shape = {"attn_q_norm.weight": [dg.hd], "attn_k_norm.weight": [dg.hd],
                     "attn_conv.base": [dg.conv_kernel, 2, H], "ffn_conv.base": [dg.conv_kernel, 2, H],
                     "attn_conv.weight": [dyn, H], "ffn_conv.weight": [dyn, H]}.get(suf, [H])
            bf16(plan, dck, b + suf, P + src, shape)
        for suf, src in FP4.items():
            K, rows = {"attn_q": (H, qd), "attn_k": (H, kd), "attn_v": (H, kd), "attn_output": (qd, H),
                       "ffn_gate": (H, FF), "ffn_up": (H, FF), "ffn_down": (FF, H)}[suf]
            if rows % 128:
                raise S.ConvertError(f"{P + src}: {rows} rows, not whole 128-row tiles")
            plan.fp4(b + suf, [P + src], K, rows=[rows], ck=dck)
    used = {s for it in plan.items for s in it[5] if it[0].startswith("dflash.")}
    left = [k for k in dck.t if k not in used]
    if left:
        raise S.ConvertError("drafter tensors with no pack counterpart: " + ", ".join(left[:8]))


def fc_slices(plan, dck, H, n):
    """fc ([H][n H] NVFP4) as n [H][H] NVFP4_PLANES matrices, slice j the columns j H .. (j + 1) H."""
    import checkpoint_museglimmer as M
    K = H * n
    dck.need("fc.weight", "U8", [H, K // 2])
    dck.need("fc.weight_scale", "F8_E4M3", [H, K // 16])
    s2 = dck.f32("fc.weight_scale_2")
    if H % 128 or H % 64 or not np.isfinite(s2) or s2 <= 0:
        raise S.ConvertError(f"fc: width {H} or tensor scale {s2}")
    for j in range(n):
        def chunks(j=j):
            step = max(1, M.CODE_CHUNK // (K // 2))
            for r0 in range(0, H, step):
                rows = dck.raw_rows("fc.weight", r0, min(step, H - r0), K // 2)
                yield np.ascontiguousarray(rows[:, j * H // 2:(j + 1) * H // 2]).tobytes()
            sc = dck.raw_rows("fc.weight_scale", 0, H, K // 16)
            if (sc & 0x80).any() or (sc == 0x7F).any():
                raise S.ConvertError("fc.weight_scale: a UE4M3 scale with the sign bit set or NaN")
            yield M.scale_tiles(np.ascontiguousarray(sc[:, j * H // 16:(j + 1) * H // 16])).tobytes()
        plan.add(f"dflash.fc.{j}.weight", "NVFP4_PLANES", [H, H], chunks, "nvfp4_columns",
                 ["fc.weight", "fc.weight_scale"])
        plan.add(f"dflash.fc.{j}.scale", "F32", [1], lambda: dck.raw("fc.weight_scale_2"), "weight_scale_2",
                 ["fc.weight_scale_2"])


def bf16(plan, dck, name, src, shape):
    """A BF16 tensor of the drafter as stored; `shape` the release's (rows first), ne the GGUF order."""
    dck.need(src, "BF16", shape)
    plan.add(name, "BF16", list(reversed(shape)), lambda: dck.raw(src), "as_stored", [src])


def kv(dg) -> dict:
    A = ARCH + ".dflash."
    return {A + "block_count": dg.layers, A + "block_size": dg.block, A + "mask_token_id": dg.mask,
            A + "target_layers": dg.targets, A + "conv_kernel": dg.conv_kernel, A + "conv_group": dg.conv_group,
            A + "selector_rank": dg.rank, A + "selector_top_k": dg.top_k, A + "sliding_window": dg.window,
            A + "attention.head_count": dg.n_head, A + "attention.head_count_kv": dg.n_kv,
            A + "attention.key_length": dg.hd, A + "feed_forward_length": dg.ff,
            A + "rope.freq_base": C.f32(dg.theta), A + "attention.layer_norm_rms_epsilon": C.f32(dg.eps)}


def record(dck, fingerprint) -> dict:
    """The meta's account of the drafter release (verify_museglimmer checks it)."""
    return {"dir": dck.dir.name, "config_sha256": hashlib.sha256((dck.dir / "config.json").read_bytes()).hexdigest(),
            "sources": [{"path": p.name, "size": p.stat().st_size,
                         "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in dck.shards],
            "bits": "dflash.*: fc, q, k, v, o and the MLP NVFP4_PLANES as the text model's (codes as stored, block scales "
                    "tiled, weight_scale_2 as <name>.scale); norms, convolutions and the selector BF16 as stored"}


def release_bits(meta: dict, tensor, dck, bad, untile) -> set:
    """Each drafter tensor of the release rebuilt from the pack's dflash.* bytes alone and compared with the release's;
    returns the release names the pack holds."""
    covered = set()

    def same_d(src, got):
        covered.add(src)
        want = np.frombuffer(bytes(dck.raw(src)), np.uint8)
        if want.size != got.size or not np.array_equal(want, np.asarray(got).reshape(-1)):
            bad(f"drafter {src}: the pack's bytes differ from the release's")

    fc = sorted((n for n in meta["tensors"] if n.startswith("dflash.fc.") and n.endswith(".weight")),
                key=lambda n: int(n.split(".")[2]))
    if fc:   # the slices side by side again
        parts = []
        for n in fc:
            b, wt = tensor(n)
            K, R = wt["shape"]
            parts.append(untile(np.asarray(b), R, K))
        same_d("fc.weight", np.concatenate([c for c, _ in parts], axis=1))
        same_d("fc.weight_scale", np.concatenate([sc for _, sc in parts], axis=1))
    for name, t in meta["tensors"].items():
        if not name.startswith("dflash.") or t["type"] == "NVFP4_PLANES":
            continue
        how = t.get("how")
        if how == "as_stored":
            src = GLOBAL_BF16.get(name)
            if src is None:
                l, rest = name[len("dflash.blk."):].split(".", 1)
                src = f"layers.{l}." + LAYER_BF16[rest] if rest in LAYER_BF16 else None
            if src is None:
                bad(f"{name}: no drafter tensor of that name")
                continue
            same_d(src, tensor(name)[0])
        elif how == "weight_scale_2":
            base = name[:-len(".scale")]
            b, wt = tensor(base + ".weight")
            K, R = wt["shape"]
            if base.startswith("dflash.fc."):
                same_d("fc.weight_scale_2", tensor(name)[0])   # every slice's: the one tensor scale
                continue
            l, rest = base[len("dflash.blk."):].split(".", 1)
            src = f"layers.{l}." + FP4[rest]
            same_d(src + ".weight_scale_2", tensor(name)[0])
            codes, scales = untile(np.asarray(b), R, K)
            r = dck.t[src + ".weight"][3][0]
            same_d(src + ".weight", codes[:r])
            same_d(src + ".weight_scale", scales[:r])
            if codes[r:].any() or scales[r:].any():
                bad(f"{base}: padding rows that are not zero")
        else:
            bad(f"{name}: an unknown move {how!r}")
    for k in sorted(set(dck.t) - covered)[:8]:
        bad(f"drafter {k}: a release tensor the pack lacks")
    return covered
