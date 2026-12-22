"""Every other language-model tensor of a checkpoint: dense, int8, head and HC readers."""
from __future__ import annotations

import re

import numpy as np

import model_sections as S
import qwen4moe_spec as Q
from checkpoint_file import (E2M1, E4M3, FP8_BLOCK, SKIP, TYPE_ID, VALUES_PER_JOB, Checkpoint, bounded_imap, f32,
                             fp8_block_dequant)
from fp8_fp4_codecs import _E4M3_CHUNK, _FP8_ROW_CHUNK, _e4m3_f32_into


# ------------------------------------------------------------------ every other language-model tensor
# How each checkpoint tensor becomes a GGUF tensor: (GGUF name, stored type, transform). "MAT" is a projection
# quantized from BF16 (Q6_K when its rows are whole 256-value blocks and Q6_K is asked for, else Q8_0).
#   id     the values as they are             norm   + 1 (the RMSNorm weights are stored as offsets from 1)
#   heads  rows in the GGUF value-head order  negexp -exp, in the GGUF value-head order (A from A_log)
#   conv   [C, 1, K] -> [C, K]                gconv  conv, value-channel rows in the GGUF order
#   vrows  rows after the q and k parts in the GGUF value-head order;  zrows  all rows in it;  vcols  columns in it
LAYER = {
    "attn_hyper_connection.block_inject_weight.weight": ("hc_attn_inject.weight", "BF16", "id"),
    "attn_hyper_connection.hc_norm.weight": ("hc_attn_norm.weight", "F32", "norm"),
    "attn_hyper_connection.input_mix_weight_down.weight": ("hc_attn_down.weight", "BF16", "id"),
    "attn_hyper_connection.input_mix_weight_up.weight": ("hc_attn_up.weight", "BF16", "id"),
    "mlp_hyper_connection.block_inject_weight.weight": ("hc_ffn_inject.weight", "BF16", "id"),
    "mlp_hyper_connection.hc_norm.weight": ("hc_ffn_norm.weight", "F32", "norm"),
    "mlp_hyper_connection.input_mix_weight_down.weight": ("hc_ffn_down.weight", "BF16", "id"),
    "mlp_hyper_connection.input_mix_weight_up.weight": ("hc_ffn_up.weight", "BF16", "id"),
    "linear_attn.A_log": ("ssm_a", "F32", "negexp"),
    "linear_attn.conv1d.weight": ("ssm_conv1d.weight", "F32", "gconv"),
    "linear_attn.dt_bias": ("ssm_dt.bias", "F32", "heads"),
    "linear_attn.in_proj_a.weight": ("ssm_alpha.weight", "BF16", "heads"),
    "linear_attn.in_proj_b.weight": ("ssm_beta.weight", "BF16", "heads"),
    "linear_attn.in_proj_qkv.weight": ("attn_qkv.weight", "MAT", "vrows"),
    "linear_attn.in_proj_z.weight": ("attn_gate.weight", "MAT", "zrows"),
    "linear_attn.norm.weight": ("ssm_norm.weight", "F32", "id"),
    "linear_attn.out_proj.weight": ("ssm_out.weight", "MAT", "vcols"),
    "mlp.gate.weight": ("ffn_gate_inp.weight", "BF16", "id"),
    "mlp.gate_proj.weight": ("ffn_gate.weight", "MAT", "id"),         # the dense architecture's MLP (no experts)
    "mlp.up_proj.weight": ("ffn_up.weight", "MAT", "id"),
    "mlp.down_proj.weight": ("ffn_down.weight", "MAT", "id"),
    "mlp.shared_expert.down_proj.weight": ("ffn_down_shexp.weight", "MAT", "id"),
    "mlp.shared_expert.gate_proj.weight": ("ffn_gate_shexp.weight", "MAT", "id"),
    "mlp.shared_expert.up_proj.weight": ("ffn_up_shexp.weight", "MAT", "id"),
    "mlp.shared_expert_gate.weight": ("ffn_gate_inp_shexp.weight", "BF16", "id"),
    "ple.conv1d.weight": ("ple_conv1d.weight", "F16", "conv"),
    "ple.key_proj.weight": ("ple_key.weight", "BF16", "id"),
    "ple.value_proj.weight": ("ple_value.weight", "BF16", "id"),
    "ple.norm_conv.weight": ("ple_norm_conv.weight", "F32", "norm"),
    "ple.norm_key.weight": ("ple_norm_key.weight", "F32", "norm"),
    "ple.norm_query.weight": ("ple_norm_query.weight", "F32", "norm"),
    "self_attn.indexer.k_layernorm.weight": ("indexer.k_norm.weight", "F32", "norm"),
    "self_attn.indexer.q_layernorm.weight": ("indexer.q_norm.weight", "F32", "norm"),
    "self_attn.k_norm.weight": ("attn_k_norm.weight", "F32", "norm"),
    "self_attn.q_norm.weight": ("attn_q_norm.weight", "F32", "norm"),
    "self_attn.k_proj.weight": ("attn_k.weight", "MAT", "id"),
    "self_attn.o_proj.weight": ("attn_output.weight", "MAT", "id"),
    "self_attn.q_proj.weight": ("attn_q.weight", "MAT", "id"),
    "self_attn.v_proj.weight": ("attn_v.weight", "MAT", "id"),
}
# the indexer's fused projection: its first rows are q (heads x head width), the rest k
INDEXER_QK = "self_attn.indexer.index_qk_proj.weight"
GLOBAL = {
    "lm_head.weight": ("output.weight", "Q8_0", "id"),
    "model.language_model.embed_tokens.weight": ("token_embd.weight", "Q8_0", "id"),
    "model.language_model.hyper_connection_mixer.hc_norm.weight": ("output_hc_norm.weight", "F32", "norm"),
    "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": ("output_hc_down.weight", "BF16", "id"),
    "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": ("output_hc_up.weight", "BF16", "id"),
}
QUANT_SIDE = re.compile(r"\.(weight_scale|weight_scale_2|input_scale|weight_global_scale|input_global_scale)$")
METHODS = {
    "id": "as stored",
    "norm": "bf16 + 1 in f32 (exact)",
    "heads": "value-head rows in the GGUF order",
    "negexp": "-exp(A_log), computed in f64 and rounded once to f32, value heads in the GGUF order",
    "conv": "[C, 1, K] -> [C, K]",
    "gconv": "[C, 1, K] -> [C, K], value channels in the GGUF head order",
    "vrows": "rows after q and k in the GGUF value-head order",
    "zrows": "rows in the GGUF value-head order",
    "vcols": "columns in the GGUF value-head order",
    "split": "the fused indexer projection split into q and k rows",
}


class Tensor:
    """One GGUF tensor made from a checkpoint tensor: `ne` is the GGUF shape (fastest dimension first)."""

    def __init__(self, name, type_name, src, how, ne, rows=None, qsrc=None):
        self.name, self.type_name, self.src, self.how, self.ne, self.rows = name, type_name, src, how, ne, rows
        self.qsrc = qsrc
        self.type_id = TYPE_ID[type_name]
        self.shape = ne

    def expected_bytes(self) -> int:
        n = int(np.prod(self.ne))
        return {"F32": 4 * n, "F16": 2 * n, "BF16": 2 * n, "Q8_0": n // 32 * 34, "Q6_K": n // 256 * 210}[self.type_name]


def _index(how: str, n: int, first: int, v_heads: int = S.GDN_V_HEADS, k_heads: int = S.GDN_K_HEADS,
           head: int = S.GDN_HEAD) -> np.ndarray | None:
    if how in ("heads", "negexp"):
        return S.gdn_block_source(v_heads, k_heads)
    if how in ("vrows", "gconv"):
        return S.gdn_index(n, first, v_heads, k_heads, head)
    if how in ("zrows", "vcols"):
        return S.gdn_index(n, 0, v_heads, k_heads, head)
    return None


class CheckpointDense:
    """Every language-model tensor but the routed experts and the n-gram table, in the checkpoint's order, with
    `bytes(name)` the stored bytes of a float tensor and `chunks(name, pool)` the streamed bytes of a quantized one.
    `where` and `bytes` are what model_sections.Dense reads."""

    def __init__(self, ck: Checkpoint, q6k: bool = True, require_complete: bool = True):
        tc = ck.text
        self.ck, self.q6k = ck, q6k
        self.gdn = (int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"]), int(tc["linear_key_head_dim"]))
        if int(tc["linear_value_head_dim"]) != self.gdn[2] or self.gdn[1] % self.gdn[0]:
            raise S.ConvertError("the GDN heads: key and value heads must share a width, value heads a multiple of key heads")
        self.gdn_first = 2 * self.gdn[0] * self.gdn[2]      # q and k channels ahead of the value channels
        self.qk_rows = int(tc["indexer_n_heads"]) * int(tc["indexer_head_dim"])
        self.tensors: dict[str, Tensor] = {}
        self.sources: dict[str, str] = {}      # GGUF name -> how its checkpoint tensor stores its values
        unknown = []
        for k in ck.order:
            _, _, dt, shape, _ = ck.t[k]
            if SKIP.match(k):
                continue
            if QUANT_SIDE.search(k):     # a quantization sidecar: `_source` reads it with its tensor
                continue
            m = re.fullmatch(r"model\.language_model\.layers\.(\d+)\.(.+)", k)
            if m and m.group(2) == INDEXER_QK:
                rows = shape[0] - self.qk_rows
                qsrc, how = self._source(k, dt, shape)
                for nm, r in (("indexer.q_proj.weight", (0, self.qk_rows)), ("indexer.k_proj.weight", (self.qk_rows, shape[0]))):
                    self._add(f"blk.{m.group(1)}.{nm}", "BF16", k, "split", [shape[1], r[1] - r[0]], r, qsrc, how)
                continue
            rule = LAYER.get(m.group(2)) if m else GLOBAL.get(k)
            if rule is None:
                unknown.append(k)
                continue
            qsrc, how = self._source(k, dt, shape, f32=rule[1] == "F32")
            name = f"blk.{m.group(1)}.{rule[0]}" if m else rule[0]
            ty, transform = rule[1], rule[2]
            if transform in ("conv", "gconv"):
                if len(shape) != 3 or shape[1] != 1:
                    raise S.ConvertError(f"{k}: a conv weight of shape {shape}")
                ne = [shape[2], shape[0]]
            else:
                # an NVFP4 source stores two values per byte: its file shape is [rows, columns / 2]
                ne = [shape[1] * 2, shape[0]] if qsrc is not None and qsrc["kind"] == "nvfp4" \
                    else list(reversed(shape))
            if ty == "MAT":
                ty = self._mat_type(k, ne)
            if ty in ("Q8_0", "Q6_K") and (len(ne) != 2 or ne[0] % 32):
                raise S.ConvertError(f"{k}: rows of {ne[0]} values cannot be {ty}")
            self._add(name, ty, k, transform, ne, None, qsrc, how)
        if unknown:
            raise S.ConvertError("checkpoint tensors with no GGUF counterpart: " + ", ".join(unknown[:8])
                                 + (f" ... and {len(unknown) - 8} more" if len(unknown) > 8 else ""))
        if require_complete:
            self._check_complete(tc)
        self.where = {n: (None, t, ck.t[t.src][0]) for n, t in self.tensors.items()}

    def _mat_type(self, key, ne) -> str:
        """The type a projection `key` of GGUF shape `ne` is stored as."""
        return "Q6_K" if self.q6k and ne[0] % S.Q6K_BLOCK == 0 else "Q8_0"

    def _source(self, name, dt, shape, f32=False):
        """How a checkpoint tensor stores its values, and that in words: (qsrc or None, description). F32 is read only
        for a tensor the pack stores as F32 (`f32`)."""
        if dt == "BF16":
            return None, "bf16"
        if dt == "F32" and f32:
            return None, "f32"
        base = name[:-len(".weight")] if name.endswith(".weight") else name
        scale = base + ".weight_scale"
        if dt == "F8_E4M3" and scale not in self.ck.t and base + ".weight_scale_inv" in self.ck.t:
            # Qwen's FP8 releases: one FP32 scale per 128 x 128 block (`weight_scale_inv`, the factor the codes are multiplied by)
            p, off, sdt, sshape, _ = self.ck.t[base + ".weight_scale_inv"]
            rows, cols = shape[0], int(np.prod(shape[1:]))
            if sdt not in ("F32", "BF16") or sshape != [-(-rows // FP8_BLOCK), -(-cols // FP8_BLOCK)]:
                raise S.ConvertError(f"{name}: a block FP8 scale must be F32 [{-(-rows // FP8_BLOCK)}, {-(-cols // FP8_BLOCK)}], "
                                     f"not {sdt} {sshape}")
            return {"kind": "fp8b", "codes": (self.ck.t[name][0], self.ck.t[name][1]),
                    "scales": np.asarray(self.ck.values(base + ".weight_scale_inv"), np.float32)}, \
                "fp8 (E4M3 codes, one FP32 scale per 128 x 128 block)"
        if dt == "F8_E4M3":
            if scale not in self.ck.t:
                raise S.ConvertError(f"{name} is F8_E4M3 and has no weight_scale")
            p, off, sdt, sshape, _ = self.ck.t[scale]
            rows, cols = shape[0], int(np.prod(shape[1:]))
            if sdt == "U8" and sshape == [rows, cols // 32]:
                return {"kind": "mxfp8", "codes": (self.ck.t[name][0], self.ck.t[name][1]),
                        "scales": (p, off)}, "mxfp8 (E4M3 codes, one E8M0 scale per 32 values)"
            if sdt in ("F32", "BF16") and sshape in ([], [1]):
                return {"kind": "fp8", "codes": (self.ck.t[name][0], self.ck.t[name][1]),
                        "scale": float(np.asarray(self.ck.values(scale)).reshape(-1)[0])}, \
                    f"fp8 (E4M3 codes, one {sdt} scale)"
            if sdt in ("F32", "BF16") and sshape in ([rows, 1], [rows]):      # llm-compressor's per-channel FP8
                return {"kind": "fp8c", "codes": (self.ck.t[name][0], self.ck.t[name][1]),
                        "scales": np.asarray(self.ck.values(scale), np.float32).reshape(rows, 1)}, \
                    f"fp8 (E4M3 codes, one {sdt} scale per output channel)"
            raise S.ConvertError(f"{name} is F8_E4M3 with a {sdt} weight_scale of shape {sshape}")
        if dt == "U8" and len(shape) == 2:
            rows, cols = shape[0], shape[1] * 2
            scale2 = base + ".weight_scale_2"
            if scale not in self.ck.t or scale2 not in self.ck.t:
                raise S.ConvertError(f"{name} is U8 (NVFP4 codes) and has no weight_scale and weight_scale_2")
            sp, soff, sdt, sshape, _ = self.ck.t[scale]
            if sdt != "F8_E4M3" or sshape != [rows, cols // 16]:
                raise S.ConvertError(f"{name}: an NVFP4 scale must be F8_E4M3 [{rows}, {cols // 16}], not {sdt} {sshape}")
            self.ck.need(scale2, "F32", ())
            return {"kind": "nvfp4", "codes": (self.ck.t[name][0], self.ck.t[name][1]),
                    "scales": (sp, soff), "scale": float(np.asarray(self.ck.values(scale2)).reshape(-1)[0])}, \
                "nvfp4 (E2M1 codes, one E4M3 scale per 16, one FP32 matrix scale)"
        raise S.ConvertError(f"{name} is {dt}; the dense tensors are read from BF16, MXFP8, FP8 or NVFP4, "
                             "the F32 ones also from F32")

    def _check_complete(self, tc):
        """Refuses a checkpoint that lacks a tensor the engine reads (each layer's by its type) or has a layer the
        config does not."""
        n_layers, kinds = int(tc["num_hidden_layers"]), tc["layer_types"]
        for name in self.tensors:
            m = re.match(r"blk\.(\d+)\.", name)
            if m and int(m.group(1)) >= n_layers:
                raise S.ConvertError(f"{self.tensors[name].src}: the config has {n_layers} layers")
        need = [rule[0] for rule in GLOBAL.values()]
        dense = tc.get("model_type") in Q.DENSE_TYPES
        ple_layers = {int(m.group(1)) for name in self.tensors for m in [re.match(r"blk\.(\d+)\.ple_", name)] if m}
        for l in range(n_layers):
            if kinds[l] != "linear_attention" and kinds[l] not in Q.QSA_NAMES:
                raise S.ConvertError(f"config.json: layer {l} is {kinds[l]}")
            for key, rule in LAYER.items():
                part = key.split(".")[0]
                routed = key.startswith(("mlp.gate.", "mlp.shared_expert"))   # the routed MLP's tensors; the dense MLP's are the others
                if part == "mlp" and routed == dense:
                    continue
                if part == "linear_attn" and kinds[l] != "linear_attention" \
                        or part == "self_attn" and kinds[l] == "linear_attention" \
                        or part == "ple" and l not in ple_layers:
                    continue
                need.append(f"blk.{l}.{rule[0]}")
            if kinds[l] in Q.QSA_NAMES:
                need += [f"blk.{l}.indexer.q_proj.weight", f"blk.{l}.indexer.k_proj.weight"]
        missing = [n for n in need if n not in self.tensors]
        if missing:
            raise S.ConvertError(f"the checkpoint lacks {len(missing)} tensors the engine reads: " + ", ".join(missing[:8])
                                 + (f" ... and {len(missing) - 8} more" if len(missing) > 8 else ""))

    def _add(self, name, ty, src, how, ne, rows=None, qsrc=None, source_how="bf16"):
        if name in self.tensors:
            raise S.ConvertError(f"two checkpoint tensors map to {name}")
        self.tensors[name] = Tensor(name, ty, src, how, ne, rows, qsrc)
        self.sources[name] = source_how

    def values(self, name) -> np.ndarray:
        """A float tensor's values in the GGUF order, as float32 [ne1, ne0]."""
        t = self.tensors[name]
        if t.qsrc is None:
            x = self.ck.values(t.src)
        else:
            _, _, _, shape, _ = self.ck.t[t.src]
            if len(shape) != 2:
                raise S.ConvertError(f"{t.src} is quantized and has {len(shape)} dimensions; the reader takes 2")
            cols = shape[1] * 2 if t.qsrc["kind"] == "nvfp4" else shape[1]
            x = _source_rows(t.qsrc, cols, shape[0], np.arange(shape[0]))
        if t.how in ("conv", "gconv"):
            x = x[:, 0, :]
        if t.how == "split":
            x = x[t.rows[0]:t.rows[1]]
        if t.how == "norm":
            x = x + np.float32(1)
        if t.how == "negexp":
            x = (-np.exp(x.astype(np.float64))).astype(np.float32)
        idx = _index(t.how, x.shape[0], self.gdn_first, self.gdn[1], self.gdn[0], self.gdn[2])
        if idx is not None:
            x = x[idx]
        return np.ascontiguousarray(x, dtype=np.float32)

    def bytes(self, name) -> np.ndarray:
        t = self.tensors[name]
        if t.type_name not in ("F32", "F16", "BF16"):
            raise S.ConvertError(f"{name} is {t.type_name}; read it with chunks()")
        x = self.values(name)
        if not np.isfinite(x).all():
            raise S.ConvertError(f"{name} has a non-finite value")
        if t.type_name == "F32":
            out = x.astype("<f4")
        elif t.type_name == "F16":
            try:
                out = S.f16_values(x, name).astype("<f2")
            except ValueError as e:
                raise S.ConvertError(str(e)) from None
        else:
            u = x.view(np.uint32)
            if np.count_nonzero(u & 0xFFFF):
                raise S.ConvertError(f"{name}: a value that is not BF16")
            out = (u >> 16).astype("<u2")
        return np.frombuffer(out.tobytes(), dtype=np.uint8)

    def jobs(self, name):
        t = self.tensors[name]
        ne0, ne1 = t.ne
        step = max(1, VALUES_PER_JOB // ne0)
        kind = {"vrows": "rows", "zrows": "rows", "vcols": "cols"}.get(t.how)
        first = self.gdn_first if t.how == "vrows" else 0
        src = t.qsrc if t.qsrc is not None else {"kind": "bf16", "path": str(self.ck.t[t.src][0]),
                                                 "off": self.ck.t[t.src][1]}
        for r in range(0, ne1, step):
            yield (src, ne0, ne1, r, min(step, ne1 - r), kind, first, t.type_name, self.gdn)

    def chunks(self, name, pool, depth: int = 64):
        for b in bounded_imap(pool, _mat_job, self.jobs(name), depth):
            if isinstance(b, str):
                raise S.ConvertError(f"{name}: {b}")
            yield b


I8_ALIGN = 256
F16_MIN_NORMAL = 2.0 ** -14
I8_SCALE_TYPES = {"fp32": np.float32, "fp16": np.float16}


def i8_quantize(x: np.ndarray, scale: str = "fp32") -> tuple[np.ndarray, np.ndarray]:
    """Rows [rows, K] float32 -> (int8 codes [rows, K], one scale per row [rows] as `scale`, fp32 or fp16): symmetric,
    a row scaled by amax / 127 rounded to the scale type, the codes rounded against that stored scale to nearest with
    ties to even and clamped to 127 (a zero scale's codes are 0)."""
    sq = (np.abs(x).max(1) / np.float32(127)).astype(I8_SCALE_TYPES[scale])
    s = sq.astype(np.float32)
    q = np.clip(np.rint(x / np.where(s > 0, s, 1)[:, None]), -127, 127) * (s > 0)[:, None]
    return q.astype(np.int8), sq


def _i8_job(args):
    """Rows [row0, row0 + rows) of a projection in the order the pack stores it -> (int8 codes bytes, scales [rows])."""
    src, ne0, src_rows, row0, rows, kind, first, base, (k_heads, v_heads, head), scale = args
    idx = np.arange(row0, row0 + rows)
    if kind == "rows":
        idx = S.gdn_index(src_rows, first, v_heads, k_heads, head)[idx]
    x = _source_rows(src, ne0, src_rows, idx + base)
    if kind == "cols":
        x = x[:, S.gdn_index(ne0, 0, v_heads, k_heads, head)]
    x = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        return "a non-finite value"
    q, sc = i8_quantize(x, scale)
    return q.tobytes(), sc


class DenseInt8:
    """The `dense_i8` section: the dense projections as int8 for the engine's int8 GEMMs. The layers' projections the
    gguf section stores as Q6_K or Q8_0 and the QSA indexer's q and k (GGUF names, rows in the GGUF order), and the
    draft layer's projections mtp/dense stores as Q8_0 (named `mtp.` + their mtp/dense name, rows as stored), and the
    hyper-connections' down and up matrices (beside their BF16 copies, which stay). Per
    tensor, I8_ALIGN-aligned: the codes [out][in] row-major, then one scale per row [out], FP32 or FP16. `record()` is
    meta.dense_i8; `replaced` names the gguf tensors it stands in for: the layers' Q6_K / Q8_0 projections (the engine
    reads the indexer's BF16 q and k, the draft layer's Q8_0 and the hyper-connections' BF16 from their own copies)."""

    SECTION = "dense_i8"

    def __init__(self, dense: CheckpointDense, scale: str = "fp32"):
        if scale not in I8_SCALE_TYPES:
            raise S.ConvertError(f"an int8 scale is fp32 or fp16, not {scale}")
        self.dense, self.scale = dense, scale
        self.scale_bytes = np.dtype(I8_SCALE_TYPES[scale]).itemsize
        self.plan = []        # (name, in, out, job source)
        self.replaced = []
        for name, t in dense.tensors.items():
            if not name.startswith("blk.") or not (t.type_name in ("Q6_K", "Q8_0")
                                                   or name.endswith(("indexer.q_proj.weight", "indexer.k_proj.weight"))):
                continue      # the token embedding, the head and the small BF16 tensors stay where they are
            self.plan.append((name, int(t.ne[0]), int(t.ne[1]), ("gguf", name)))
            if t.type_name in ("Q6_K", "Q8_0"):
                self.replaced.append(name)
        for name, t in dense.tensors.items():      # the hyper-connections' mixing matrices; their BF16 copies stay (hc8)
            if re.fullmatch(r"blk\.\d+\.hc_(attn|ffn)_(down|up)\.weight", name):
                self.plan.append((name, int(t.ne[0]), int(t.ne[1]), ("gguf", name)))
        ck = dense.ck
        for n in sorted(ck.t):
            short = n[len("mtp."):] if n.startswith("mtp.") else None
            short = short[len("layers.0."):] if short and short.startswith("layers.0.") else short
            if short in S.MTP_Q8:
                shape = ck.t[n][3]
                self.plan.append(("mtp." + short, int(np.prod(shape[1:])), int(shape[0]), ("mtp", n)))
        self.tensors, at = {}, 0
        for name, k, n, _ in self.plan:
            scales = at + k * n + (-(k * n)) % I8_ALIGN
            self.tensors[name] = {"offset": at, "in": k, "out": n, "scales_offset": scales}
            at = scales + self.scale_bytes * n
            at += (-at) % I8_ALIGN
        self.total = at

    def jobs(self, k, n, where):
        d = self.dense
        if where[0] == "mtp":
            p, off, dt, shape, _ = d.ck.t[where[1]]
            if dt == "BF16":
                src = {"kind": "bf16", "path": str(p), "off": off}
            else:
                src, _ = d._source(where[1], dt, shape)
                if src is None:
                    raise S.ConvertError(f"{where[1]} is {dt}; the int8 copy reads BF16 or quantized projections")
            kind, first, base, src_rows = None, 0, 0, n
        else:
            t = d.tensors[where[1]]
            if t.how not in ("id", "vrows", "zrows", "vcols", "split"):
                raise S.ConvertError(f"{where[1]}: the int8 copy does not take the {t.how} transform")
            kind = {"vrows": "rows", "zrows": "rows", "vcols": "cols"}.get(t.how)
            first = d.gdn_first if t.how == "vrows" else 0
            base = t.rows[0] if t.how == "split" else 0
            src_rows = int(d.ck.t[t.src][3][0])
            src = t.qsrc if t.qsrc is not None else {"kind": "bf16", "path": str(d.ck.t[t.src][0]), "off": d.ck.t[t.src][1]}
        step = max(1, VALUES_PER_JOB // k)
        for r in range(0, n, step):
            yield (src, k, src_rows, r, min(step, n - r), kind, first, base, d.gdn, self.scale)

    def chunks(self, pool, depth: int = 64):
        at = 0
        for name, k, n, where in self.plan:
            scales = []
            for b in bounded_imap(pool, _i8_job, self.jobs(k, n, where), depth):
                if isinstance(b, str):
                    raise S.ConvertError(f"{name}: {b}")
                yield b[0]
                scales.append(b[1])
            sq = np.concatenate(scales)
            rec = self.tensors[name]
            rec["scales_zero"] = int((sq == 0).sum())
            if self.scale == "fp16":
                rec["scales_subnormal"] = int(((sq > 0) & (sq < F16_MIN_NORMAL)).sum())
            pad = rec["scales_offset"] - rec["offset"] - k * n
            sc = np.ascontiguousarray(sq, dtype=sq.dtype.newbyteorder("<")).tobytes()      # [out]
            end = rec["scales_offset"] + len(sc)
            yield b"\0" * pad + sc + b"\0" * ((-end) % I8_ALIGN)
            at = end + (-end) % I8_ALIGN
        assert at == self.total

    def record(self, only: bool) -> dict:
        return {"section": self.SECTION, "bytes": self.total, "block": "row", "scale": self.scale,
                "align": I8_ALIGN,
                "codes": "int8 [out][in] row-major; a layer tensor's rows in the GGUF order of its name, a draft "
                         "tensor's (mtp. + its mtp/dense name) as mtp/dense stores them",
                "scales": f"{self.scale} [out]: amax / 127 of each row, rounded to {self.scale}; the codes rounded "
                          "against it to nearest, ties to even, clamped to +-127",
                "only_copy": only, "from": "the checkpoint's projections as stored", "tensors": self.tensors}


class HeadInt8:
    """The `head_i8` section: the output head as int8 rows for the engine's W8A8 head GEMM, rounded once from the
    checkpoint's BF16 lm_head (never from the Q8_0 copy). Codes [vocab][in] row-major, I8_ALIGN-aligned, then one FP32
    scale per row: amax / 127 of the row, the codes rounded against it to nearest, ties to even, clamped to +-127."""

    SECTION = "head_i8"

    def __init__(self, ck: "Checkpoint"):
        if "lm_head.weight" not in ck.t:
            raise S.ConvertError("the checkpoint has no lm_head.weight")
        p, off, dt, shape, _ = ck.t["lm_head.weight"]
        if dt != "BF16" or len(shape) != 2:
            raise S.ConvertError(f"lm_head.weight is {dt} {shape}; the int8 head reads a BF16 matrix")
        self.src = {"kind": "bf16", "path": str(p), "off": off}
        self.n, self.k = int(shape[0]), int(shape[1])
        self.scales_offset = self.k * self.n + (-(self.k * self.n)) % I8_ALIGN
        end = self.scales_offset + 4 * self.n
        self.total = end + (-end) % I8_ALIGN

    def chunks(self, pool, depth: int = 64):
        step = max(1, VALUES_PER_JOB // self.k)
        jobs = ((self.src, self.k, self.n, r, min(step, self.n - r), None, 0, 0, (0, 0, 0), "fp32")
                for r in range(0, self.n, step))
        scales = []
        for b in bounded_imap(pool, _i8_job, jobs, depth):
            if isinstance(b, str):
                raise S.ConvertError(f"lm_head.weight: {b}")
            yield b[0]
            scales.append(b[1])
        sq = np.concatenate(scales).astype("<f4")
        pad = self.scales_offset - self.k * self.n
        sc = sq.tobytes()
        end = self.scales_offset + len(sc)
        yield b"\0" * pad + sc + b"\0" * ((-end) % I8_ALIGN)

    def record(self) -> dict:
        return {"section": self.SECTION, "bytes": self.total, "in": self.k, "out": self.n, "align": I8_ALIGN,
                "scales_offset": self.scales_offset, "scale": "fp32",
                "codes": "int8 [out][in] row-major, the rows of the checkpoint's lm_head.weight",
                "scales": "fp32 [out]: amax / 127 of each row; the codes rounded against it to nearest, ties to even, "
                          "clamped to +-127",
                "from": "the checkpoint's BF16 lm_head.weight, rounded once"}


def fp8_row_quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """NInfer's row-scaled FP8 rounding (tools/convert/quantization/fp8_row.py, Apache-2.0): per row the BF16 scale
    RNE(amax / 448) (the smallest subnormal when that underflows), each value times the scale's FP32 reciprocal, clamped
    to +-448 and rounded to the nearest E4M3FN code, ties to even; an all-zero row is zero codes and a zero scale.
    x float32 [rows, cols] -> (codes uint8 [rows, cols], scales as BF16 words uint16 [rows])."""
    rows, cols = x.shape
    codes = np.empty((rows, cols), dtype=np.uint8)
    words = np.empty((rows,), dtype=np.uint16)
    if rows == 0 or cols == 0:
        words.fill(0)
        return codes, words
    chunk_rows = max(1, min(rows, _FP8_ROW_CHUNK // cols))
    e4m3_step = min(_E4M3_CHUNK, chunk_rows * cols)
    mag_buf = np.empty(e4m3_step, dtype=np.uint32)
    tmp_buf = np.empty(e4m3_step, dtype=np.uint32)
    lsb_buf = np.empty(e4m3_step, dtype=np.uint32)
    sub_buf = np.empty(e4m3_step, dtype=np.bool_)
    v_buf = np.empty((chunk_rows, cols), dtype=np.float32)
    is_f32 = x.dtype == np.float32
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        nr = r1 - r0
        xr = np.ascontiguousarray(x[r0:r1], dtype=np.float32) if is_f32 else x[r0:r1]
        v = v_buf[:nr]
        if is_f32:
            np.abs(xr, out=v)
            amax = v.max(axis=1)
        else:
            amax = np.max(np.abs(xr), axis=1)
        zero = amax == np.float32(0.0)
        raw = (amax.astype(np.float64) / 448.0).astype(np.float32)
        bits = raw.view(np.uint32).astype(np.uint64)
        w = ((bits + np.uint64(0x7FFF) + ((bits >> np.uint64(16)) & np.uint64(1))) >> np.uint64(16)).astype(np.uint16)
        w[(w == 0) & ~zero] = 1
        scale = (w.astype(np.uint32) << np.uint32(16)).view(np.float32)
        recip = np.zeros(scale.shape, dtype=np.float32)
        recip[~zero] = (1.0 / scale[~zero].astype(np.float64)).astype(np.float32)
        if is_f32:
            np.multiply(xr, recip[:, None], out=v)
        else:
            np.copyto(v, (xr.astype(np.float64) * recip[:, None].astype(np.float64)).astype(np.float32))
        c_slice = codes[r0:r1]
        _e4m3_f32_into(v.reshape(-1), c_slice.reshape(-1), mag_buf, tmp_buf, lsb_buf, sub_buf, keep_neg_zero=True)
        if not np.isfinite(recip).all():
            nan = np.isnan(v)
            if nan.any():
                c_slice[nan] = np.uint8(0x7D) | np.where(np.signbit(v[nan]), np.uint8(0x80), np.uint8(0))
        if zero.any():
            c_slice[zero] = 0
            w[zero] = 0
        words[r0:r1] = w
    return codes, words


def _fp8_job(args):
    src, ne0, ne1, row0, rows = args
    x = np.ascontiguousarray(_source_rows(src, ne0, ne1, np.arange(row0, row0 + rows)), dtype=np.float32)
    if not np.isfinite(x).all():
        return "a non-finite value"
    q, w = fp8_row_quantize(x)
    return q.tobytes(), w


class HcFp8:
    """The `hc_fp8` section: the hyper-connections' down and up matrices (every layer's attn and ffn pair and the output
    mixer's, and the draft layer's under their hc8 names) as E4M3 codes with one BF16 scale per row, for the engine's FP8 mix chain (NInfer's), rounded once from the
    checkpoint's BF16 matrices. Per tensor, I8_ALIGN-aligned: codes [rows][cols] row-major, then the scales [rows]."""

    SECTION = "hc_fp8"

    def __init__(self, ck: "Checkpoint", draft_only: bool = False):
        """`draft_only`: the draft layer's matrices alone, the section's last tensors, at offsets from their first byte."""
        n_layers = 0 if draft_only else int(ck.text["num_hidden_layers"])
        pre = "model.language_model."
        names = []
        for l in range(n_layers):
            for half, hf in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
                for part in ("down", "up"):
                    names.append((f"blk.{l}.hc_{half}_{part}.weight", f"{pre}layers.{l}.{hf}.input_mix_weight_{part}.weight"))
        for part in () if draft_only else ("down", "up"):
            names.append((f"output_hc_{part}.weight", f"{pre}hyper_connection_mixer.input_mix_weight_{part}.weight"))
        for hf in ("attn_hyper_connection", "mlp_hyper_connection", "hyper_connection_mixer"):   # the draft layer's
            for part in ("down", "up"):
                n = f"{hf}.input_mix_weight_{part}.weight"
                src = f"mtp.{n}" if hf == "hyper_connection_mixer" else f"mtp.layers.0.{n}"
                if src in ck.t:
                    names.append((f"mtp.{n}", src))
        self.plan, self.entries, off = [], {}, 0
        for gname, cname in names:
            if cname not in ck.t:
                raise S.ConvertError(f"the checkpoint has no {cname}")
            p, o, dt, shape, _ = ck.t[cname]
            if dt != "BF16" or len(shape) != 2:
                raise S.ConvertError(f"{cname} is {dt} {shape}; the FP8 copy reads a BF16 matrix")
            rows, cols = int(shape[0]), int(shape[1])
            codes = rows * cols
            scales = off + codes + (-codes) % I8_ALIGN
            end = scales + 2 * rows
            self.entries[gname] = {"rows": rows, "cols": cols, "codes": off, "scales": scales}
            self.plan.append(({"kind": "bf16", "path": str(p), "off": o}, cols, rows, off, scales, end + (-end) % I8_ALIGN))
            off = end + (-end) % I8_ALIGN
        self.total = off

    def chunks(self, pool, depth: int = 64):
        for src, cols, rows, off, scales_off, end in self.plan:
            step = max(1, VALUES_PER_JOB // cols)
            jobs = ((src, cols, rows, r, min(step, rows - r)) for r in range(0, rows, step))
            words = []
            for b in bounded_imap(pool, _fp8_job, jobs, depth):
                if isinstance(b, str):
                    raise S.ConvertError(f"hc_fp8: {b}")
                yield b[0]
                words.append(b[1])
            sc = np.concatenate(words).astype("<u2").tobytes()
            yield b"\0" * (scales_off - off - rows * cols) + sc + b"\0" * (end - scales_off - len(sc))

    def record(self) -> dict:
        return {"section": self.SECTION, "bytes": self.total, "align": I8_ALIGN, "scale": "bf16",
                "codes": "E4M3FN [rows][cols] row-major", "scales": "BF16 [rows]: RNE(amax / 448) of each row",
                "from": "the checkpoint's BF16 hyper-connection matrices, rounded once (NInfer's fp8_row rounding)",
                "tensors": self.entries}


def _source_rows(src, ne0, ne1, rows: np.ndarray) -> np.ndarray:
    """Rows `rows` of a checkpoint matrix [ne1, ne0] as float32, decoding its MXFP8, FP8 or NVFP4 codes."""
    kind = src["kind"]
    if kind == "bf16":
        mm = np.memmap(src["path"], dtype="<u2", mode="r", offset=src["off"], shape=(ne1, ne0))
        return S._bf16_to_f32(np.ascontiguousarray(mm[rows]))
    cp, co = src["codes"]
    if kind == "fp8":
        codes = np.memmap(cp, np.uint8, "r", offset=co, shape=(ne1, ne0))[rows]
        return E4M3[codes] * np.float32(src["scale"])
    if kind == "fp8c":
        codes = np.memmap(cp, np.uint8, "r", offset=co, shape=(ne1, ne0))[rows]
        return E4M3[codes] * src["scales"][rows]
    if kind == "fp8b":
        codes = np.memmap(cp, np.uint8, "r", offset=co, shape=(ne1, ne0))[rows]
        return fp8_block_dequant(codes, src["scales"], rows, ne0)
    if kind == "mxfp8":
        sp, so = src["scales"]
        codes = np.memmap(cp, np.uint8, "r", offset=co, shape=(ne1, ne0))[rows]
        scales = np.memmap(sp, np.uint8, "r", offset=so, shape=(ne1, ne0 // 32))[rows]
        # E8M0: the byte is the exponent of 2, bias 127 (255 is NaN and never written by the producer)
        return E4M3[codes] * np.repeat(np.exp2(scales.astype(np.float32) - np.float32(127.0)), 32, axis=1)
    if kind == "nvfp4":
        sp, so = src["scales"]
        codes = np.memmap(cp, np.uint8, "r", offset=co, shape=(ne1, ne0 // 2))[rows]
        scales = np.memmap(sp, np.uint8, "r", offset=so, shape=(ne1, ne0 // 16))[rows]
        v = np.empty((codes.shape[0], ne0), np.float32)
        v[:, 0::2] = E2M1[codes & 15]
        v[:, 1::2] = E2M1[codes >> 4]
        return v * np.repeat(E4M3[scales] * np.float32(src["scale"]), 16, axis=1)
    raise S.ConvertError(f"unknown checkpoint form {kind}")


def _mat_job(args):
    """Rows [row0, row0 + rows) of a matrix [ne1, ne0] (rows or columns in the GGUF order) as Q6_K or Q8_0."""
    src, ne0, ne1, row0, rows, kind, first, ty, (k_heads, v_heads, head) = args
    idx = np.arange(row0, row0 + rows)
    if kind == "rows":
        idx = S.gdn_index(ne1, first, v_heads, k_heads, head)[idx]
    x = _source_rows(src, ne0, ne1, idx)
    if kind == "cols":
        x = x[:, S.gdn_index(ne0, 0, v_heads, k_heads, head)]
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    if not np.isfinite(x).all():
        return "a non-finite value"
    return S.q6_k(x) if ty == "Q6_K" else S.q8_0(x)
