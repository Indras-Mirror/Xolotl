"""A mistral5 pack (Mistral 5 Nano: GDP linear attention, SDSA sparse MQA, wide residual, shortcut latent MXFP4 MoE,
an MTP block and a Pixtral vision tower) straight from Mistral's consolidated release (`consolidated-*.safetensors`,
`params.json`, `tekken.json`), for tools/convert/convert.py.

  experts             per MoE layer (and the MTP block's, last), n_expert blobs of [w1 (up) | w2 (down)] packed
                      bit-exact as ggml MXFP4 (type 39) from the release's E2M1 nibbles and UE8M0 scales
  experts.layout      one `layer 39 39 offset blob_bytes` line per expert layer (the MTP block's is layer n_moe)
  gguf                every other tensor under Xolotl's mistral5 names:
                        - projections the release stores with block-32 power-of-two scales (SDSA, shared experts,
                          dense MLP, indexer q, MTP input projection): MXFP8 (type 46) with those scales, one rounding
                          from BF16
                        - GDP projections and the output head: MXFP8 with the smallest power-of-two scale per 32
                          values, one rounding from BF16
                        - routers, latent projections, GDP decay/beta, indexer k and head weights, token embedding,
                          vision tower: BF16 as stored
                        - norms, convolutions, decays, residual logits, router biases: F32
  tokenizer/*, meta   from params.json and tekken.json (tiktoken ranks as byte-level BPE merges)

Needs numpy.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import multiprocessing
import os
import pathlib
import re
import sys
import tempfile
import time

import numpy as np

import checkpoint as C
import model_sections as S
from checkpoint_experts import mxfp4_rows
from fp8_fp4_codecs import _e4m3_f32_into

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

ARCH = "mistral5"
MXFP4, MXFP8 = 39, 46
TYPE_ID = {"F32": 0, "BF16": 30, "MXFP4": 39, "MXFP8": 46}
EXPERTS_PER_JOB = 16
ROWS_PER_JOB = 2048
N_SPECIAL = 1000


def _pread(path: str, off: int, n: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(off)
        b = f.read(n)
    if len(b) != n:
        raise S.ConvertError(f"{path}: short read at {off}")
    return b


def bf16_to_f32(raw: bytes, shape) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << np.uint32(16)
    return u.view(np.float32).reshape(shape)


def mxfp8_scaled(x: np.ndarray, scales: np.ndarray | None) -> bytes:
    """[rows][K] values as MXFP8 (type 46). `scales` [rows][K/32] power-of-two FP32 scales (the release's), or None for
    the smallest power of two that brings each 32 values' largest magnitude within E4M3's 448. Codes round to nearest
    even, saturating at 448."""
    rows, K = x.shape
    if K % 128:
        raise S.ConvertError(f"an MXFP8 matrix has a multiple of 128 columns, not {K}")
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(rows, K // 32, 32)
    if not np.isfinite(b).all():
        raise S.ConvertError("non-finite weight")
    if scales is None:
        amax = np.abs(b).max(axis=2)
        au = amax.view(np.uint32)
        exp = (au >> np.uint32(23)).astype(np.int32)
        mant = au & np.uint32(0x7FFFFF)
        e = np.where(exp > 0, exp - 135 + (mant > np.uint32(0x600000)), -127)
        e = np.clip(e, -127, 127)
    else:
        s = np.ascontiguousarray(scales, dtype=np.float32).reshape(rows, K // 32)
        bits = s.view(np.uint32)
        exp = bits >> np.uint32(23)
        if ((bits & np.uint32(0x807FFFFF)) != 0).any() or (exp == 0).any() or (exp == 255).any():
            raise S.ConvertError("an MXFP8 scale is not a positive power of two")
        e = exp.astype(np.int32) - 127
    work = np.ldexp(b, -e[:, :, None]).astype(np.float32)
    np.clip(work, -448.0, 448.0, out=work)
    flat = work.reshape(-1)
    codes = np.empty(flat.size, dtype=np.uint8)
    step = min(flat.size, 1 << 16)
    _e4m3_f32_into(flat, codes, np.empty(step, np.uint32), np.empty(step, np.uint32), np.empty(step, np.uint32),
                   np.empty(step, np.bool_), keep_neg_zero=False)
    out = np.empty((rows, K // 128, 132), dtype=np.uint8)
    out[:, :, :4] = (e + 127).astype(np.uint8).reshape(rows, K // 128, 4)
    out[:, :, 4:] = codes.reshape(rows, K // 128, 128)
    return out.tobytes()


class Checkpoint:
    """Mistral's consolidated release: consolidated-NNNNN-of-NNNNN.safetensors, params.json, tekken.json."""

    def __init__(self, d, components=None):
        self.dir = pathlib.Path(d)
        for f in ("params.json", "tekken.json"):
            if not (self.dir / f).is_file():
                raise S.ConvertError(f"{self.dir / f} not found")
        self.params = json.loads((self.dir / "params.json").read_text(encoding="utf-8"))
        self.files = sorted(self.dir.glob("consolidated-*.safetensors")) if components is None else components
        if not self.files:
            raise S.ConvertError(f"{self.dir}: no consolidated-*.safetensors")
        self.t: dict[str, tuple[str, int, str, list[int], int]] = {}
        for p in self.files:
            if not p.is_file():
                raise S.ConvertError(f"missing component {p}")
            head, base = S.read_safetensors_header(p)
            for k, v in head.items():
                if k == "__metadata__":
                    continue
                a, b = v["data_offsets"]
                if k in self.t:
                    raise S.ConvertError(f"{p}: duplicate tensor {k}")
                self.t[k] = (str(p), base + a, v["dtype"], list(v["shape"]), b - a)

    def need(self, name: str, dtype, shape=None):
        if name not in self.t:
            raise S.ConvertError(f"missing tensor {name}")
        _, _, dt, sh, _ = self.t[name]
        if dt not in ((dtype,) if isinstance(dtype, str) else dtype):
            raise S.ConvertError(f"{name}: dtype {dt}, expected {dtype}")
        if shape is not None and list(shape) != sh:
            raise S.ConvertError(f"{name}: shape {sh}, expected {list(shape)}")
        return self.t[name]

    def values(self, name: str, rows: tuple[int, int] | None = None) -> np.ndarray:
        p, off, dt, shape, n = self.t[name]
        if dt not in ("BF16", "F32"):
            raise S.ConvertError(f"{name}: {dt} is not a float tensor")
        es = 2 if dt == "BF16" else 4
        if rows is not None:
            r0, r1 = rows
            row = int(np.prod(shape[1:])) * es
            raw = _pread(p, off + r0 * row, (r1 - r0) * row)
            shape = [r1 - r0] + shape[1:]
        else:
            raw = _pread(p, off, n)
        if dt == "BF16":
            return bf16_to_f32(raw, shape)
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()

    def raw(self, name: str) -> bytes:
        p, off, _, _, n = self.t[name]
        return _pread(p, off, n)


class Geometry:
    def __init__(self, prm: dict):
        self.pattern = prm["hybrid_layer_pattern"]
        if len(self.pattern) != int(prm["n_layers"]):
            raise S.ConvertError("params.json: hybrid_layer_pattern does not match n_layers")
        for key, want in (("layer_naming_convention", "megatron"), ("ffn_type", "squared_relu"), ("nope", "nope")):
            if prm.get(key) != want:
                raise S.ConvertError(f"params.json: {key} is {prm.get(key)!r}, expected {want!r}")
        moe, gdp, dsa = prm["moe"], prm["gdp"], prm["dsa"]
        if not moe.get("shortcut_moe_pos1") or not moe.get("expert_latent_rms_norm"):
            raise S.ConvertError("params.json: a shortcut latent MoE is expected")
        if moe.get("renorm_strategy") != "NORMALIZED_SIGMOID" or moe.get("router_bias_space") != "score":
            raise S.ConvertError("params.json: sigmoid routing with a score-space bias is expected")
        if gdp.get("output_gate") != "mamba2" or gdp["n_qk_heads"] != gdp["n_v_heads"]:
            raise S.ConvertError("params.json: GDP with a mamba2 output gate and n_qk_heads == n_v_heads is expected")
        if (gdp.get("decay") or {}).get("activation") != "softplus" or (gdp.get("decay") or {}).get("lower_bound"):
            raise S.ConvertError("params.json: a softplus GDP decay without a lower bound is expected")
        sharing = dsa.get("sharing")
        if sharing and any(s not in ("off", "full") for s in sharing.split(",")):
            raise S.ConvertError("params.json: dsa.sharing other than off/full")
        self.n_embd = int(prm["dim"])
        self.mixers = [i for i, c in enumerate(self.pattern) if c in "M*"]
        self.kinds = {}   # sublayer index -> "gdp" | "sdsa" | "mlp"; a mixer followed by E is MoE
        self.moe = []     # mixer sublayers that carry a shortcut MoE
        for i, c in enumerate(self.pattern):
            if c == "M":
                self.kinds[i] = "gdp"
            elif c == "*":
                self.kinds[i] = "sdsa"
            elif c == "-":
                self.kinds[i] = "mlp"
            elif c == "E":
                if i == 0 or self.pattern[i - 1] not in "M*":
                    raise S.ConvertError("params.json: an MoE sublayer must follow a mixer")
                self.moe.append(i - 1)
            else:
                raise S.ConvertError(f"params.json: unknown sublayer {c!r}")
        self.n_expert = int(moe["num_experts"])
        self.top_k = int(moe["num_experts_per_tok"])
        self.ff_exp = int(moe["expert_hidden_dim"])
        self.latent = int(moe["expert_latent_dim"])
        self.ff = int(prm["hidden_dim"])
        self.n_head = int(prm["n_heads"])
        self.head_dim = int(prm["head_dim"])
        self.gdp_heads = int(gdp["n_v_heads"])
        self.gdp_k = int(gdp["qk_head_dim"])
        self.gdp_v = int(gdp["v_head_dim"])
        self.gdp_n = int(gdp["num_householder"])
        self.gdp_conv = int(gdp["conv_kernel_size"])
        self.idx_heads = int(dsa["n_heads"])
        self.idx_dim = int(dsa["head_dim"])
        self.vocab = int(prm["vocab_size"])
        self.mtp = prm.get("mtp") or {}


def _f32(ck, name):
    return ck.values(name).astype(np.float32).tobytes()


def _bf16_raw(ck, name, shape=None):
    ck.need(name, "BF16", shape)
    return ck.raw(name)


class Plan:
    """The gguf section: (name, type, shape [rows, cols] or [n], byte producer)."""

    def __init__(self, ck: Checkpoint, g: Geometry, vision: bool):
        self.ck, self.g = ck, g
        self.items: list[tuple[str, str, list[int], object, str]] = []
        H = g.n_embd
        conv_q, conv_k, conv_v = g.gdp_heads * g.gdp_k, g.gdp_heads * g.gdp_n * g.gdp_k, g.gdp_heads * g.gdp_n * g.gdp_v
        gdp_out = g.gdp_heads * g.gdp_v
        q_rows = g.n_head * g.head_dim
        for i, kind in g.kinds.items():
            p, b = f"layers.{i}.", f"blk.{i}."
            self.f32(b + "attn_norm" if kind != "mlp" else b + "ffn_norm", p + ("attention_norm" if kind != "mlp" else "ffn_norm") + ".weight", [H])
            conn = "attention_connection" if kind != "mlp" else "ffn_connection"
            self.port(b + ("attn" if kind != "mlp" else "ffn"), p + conn)
            if kind == "gdp":
                self.mx(b + "gdp_in", [p + "attention.wq.weight", p + "attention.wk.weight", p + "attention.wv.weight",
                                       p + "attention.wo_gate.weight"], [conv_q, conv_k, conv_v, gdp_out], H, own=True)
                self.bf16_cat(b + "gdp_ab", [p + "attention.w_decay.weight", p + "attention.w_beta.weight"],
                              [g.gdp_heads, g.gdp_heads * g.gdp_n], H)
                self.conv(b + "gdp_conv", [p + "attention.q_conv1d.weight", p + "attention.k_conv1d.weight",
                                           p + "attention.v_conv1d.weight"], [conv_q, conv_k, conv_v], g.gdp_conv)
                self.f32(b + "gdp_a_log", p + "attention.decay.A_log", [g.gdp_heads])
                self.f32(b + "gdp_dt_bias", p + "attention.decay.dt_bias", [g.gdp_heads])
                self.f32(b + "gdp_norm", p + "attention.o_norm.weight", [gdp_out])
                self.mx(b + "gdp_out", [p + "attention.wo.weight"], [H], gdp_out, own=True)
            elif kind == "sdsa":
                self.sdsa(b, p, H, q_rows, g)
            else:
                self.mx(b + "ffn_up", [p + "ffn.ffn.w1.weight"], [g.ff], H)
                self.mx(b + "ffn_down", [p + "ffn.ffn.w2.weight"], [H], g.ff)
        for i in g.moe:
            p, b = f"layers.{i}.", f"blk.{i}."
            self.moe(b, p, H, g, wide=True)
        self.f32("output_norm", "norm.weight", [H])
        self.f32("readout", "wide_residual_readout.read_logit", [3])
        self.bf16("token_embd", "tok_embeddings.weight", [g.vocab, H])
        self.mx("output", ["output.weight"], [g.vocab], H, own=True)
        if g.mtp:
            p, b = "mtp_layers.0.", "mtp."
            self.f32(b + "enorm", "mtp_norm_e.weight", [H])
            self.f32(b + "hnorm", "mtp_norm_h.weight", [H])
            self.f32(b + "norm", "mtp_norm.weight", [H])
            self.mx(b + "eh_proj", ["mtp_linear.weight"], [H], 2 * H)
            self.f32(b + "attn_norm", p + "attention_norm.weight", [H])
            self.sdsa(b, p, H, q_rows, g)
            self.moe(b, p, H, g, wide=False)
        if vision:
            self.vision()

    # ---- producers
    def add(self, name, type_name, shape, fn, how):
        self.items.append((name, type_name, shape, fn, how))

    def f32(self, name, src, shape):
        self.ck.need(src, ("BF16", "F32"), shape)
        self.add(name, "F32", shape, lambda s=src: _f32(self.ck, s), "f32")

    def port(self, b, p):
        for kind, src in (("read", "reader.read_logit"), ("write", "writer.write_logit"),
                          ("retain", "writer.discount.retention_logit")):
            self.f32(f"{b}_{kind}", f"{p}.{src}", [3])

    def bf16(self, name, src, shape):
        self.ck.need(src, "BF16", shape)
        self.add(name, "BF16", shape, lambda s=src: self.ck.raw(s), "bf16")

    def bf16_cat(self, name, srcs, rows, cols, pad_to=0):
        for s, r in zip(srcs, rows):
            self.ck.need(s, "BF16", [r, cols])
        total = sum(rows)
        padded = (total + pad_to - 1) // pad_to * pad_to if pad_to else total

        def fn():
            parts = [self.ck.raw(s) for s in srcs]
            parts.append(bytes(2 * cols * (padded - total)))
            return b"".join(parts)
        self.add(name, "BF16", [padded, cols], fn, "bf16")

    def conv(self, name, srcs, rows, k):
        for s, r in zip(srcs, rows):
            self.ck.need(s, "BF16", [r, k])
        self.add(name, "F32", [sum(rows), k], lambda: b"".join(_f32(self.ck, s) for s in srcs), "f32")

    def mx(self, name, srcs, rows, cols, own=False):
        """MXFP8 from BF16: the release's qscale_weight when it has one (own=False), else the computed scales."""
        for s, r in zip(srcs, rows):
            self.ck.need(s, "BF16", [r, cols])
            if not own:
                self.ck.need(s.replace(".weight", ".qscale_weight"), "F32", [r, cols // 32])
        self.add(name, "MXFP8", [sum(rows), cols], ("mx", srcs, rows, cols, own),
                 "mxfp8_own" if own else "mxfp8_release")

    def sdsa(self, b, p, H, q_rows, g):
        a = p + "attention."
        self.mx(b + "attn_qkv", [a + "wq.weight", a + "wk.weight", a + "wv.weight"],
                [q_rows, g.head_dim, g.head_dim], H)
        self.mx(b + "attn_out", [a + "wo.weight"], [H], q_rows)
        self.mx(b + "idx_q", [a + "indexer.wq_b.weight"], [g.idx_heads * g.idx_dim], H)
        self.bf16_cat(b + "idx_kw", [a + "indexer.wk.weight", a + "indexer.weights_proj.weight"],
                      [g.idx_dim, g.idx_heads], H, pad_to=16)
        self.f32(b + "idx_q_norm", a + "indexer.q_input_norm.weight", [H])
        self.f32(b + "idx_q_norm_b", a + "indexer.q_input_norm.bias", [H])
        self.f32(b + "idx_k_norm", a + "indexer.k_norm.weight", [g.idx_dim])
        self.f32(b + "idx_k_norm_b", a + "indexer.k_norm.bias", [g.idx_dim])

    def moe(self, b, p, H, g, wide):
        self.f32(b + "ffn_norm", p + "ffn_norm.weight", [H])
        if wide:
            self.port(b + "ffn", p + "ffn_connection")
            self.f32(b + "moe_read", p + "shortcut_moe_reader.read_logit", [3])
        self.f32(b + "moe_norm", p + "shortcut_moe_pre_norm.weight", [H])
        self.bf16(b + "moe_router", p + "gate.weight", [g.n_expert, H])
        self.f32(b + "moe_router_bias", p + "router_biases", [g.n_expert])
        self.bf16(b + "moe_lat_down", p + "routed_expert_down_proj.weight", [g.latent, H])
        self.f32(b + "moe_lat_norm", p + "routed_expert_norm.weight", [g.latent])
        self.bf16(b + "moe_lat_up", p + "routed_expert_up_proj.weight", [H, g.latent])
        self.mx(b + "shexp_up", [p + "shared_experts.w1.weight"], [g.ff_exp], H)
        self.mx(b + "shexp_down", [p + "shared_experts.w2.weight"], [H], g.ff_exp)

    def vision(self):
        ve = self.ck.params["vision_encoder"]
        W, F = int(ve["hidden_size"]), int(ve["intermediate_size"])
        ps = int(ve["patch_size"])
        self.bf16("v.patch_embd", "vision_encoder.patch_conv.weight", [W, 3, ps, ps])
        self.f32("v.ln_pre", "vision_encoder.ln_pre.weight", [W])
        for l in range(int(ve["num_hidden_layers"])):
            p, b = f"vision_encoder.transformer.layers.{l}.", f"v.blk.{l}."
            self.f32(b + "attn_norm", p + "attention_norm.weight", [W])
            self.f32(b + "ffn_norm", p + "ffn_norm.weight", [W])
            self.bf16_cat(b + "attn_qkv", [p + "attention.wq.weight", p + "attention.wk.weight",
                                           p + "attention.wv.weight"], [W, W, W], W)
            self.bf16(b + "attn_out", p + "attention.wo.weight", [W, W])
            self.bf16_cat(b + "ffn_gate_up", [p + "feed_forward.w1.weight", p + "feed_forward.w3.weight"], [F, F], W)
            self.bf16(b + "ffn_down", p + "feed_forward.w2.weight", [W, F])
        m = int(ve["spatial_merge_size"])
        self.f32("v.pre_proj_norm", "pre_mm_projector_norm.weight", [W])
        self.bf16("v.merger", "patch_merger.merging_layer.weight", [W, W * m * m])
        self.bf16("v.adapter_in", "vision_language_adapter.w_in.weight", [self.g.n_embd, W])
        self.bf16("v.adapter_out", "vision_language_adapter.w_out.weight", [self.g.n_embd, self.g.n_embd])

    # ---- bytes
    @staticmethod
    def type_bytes(type_name, shape):
        n = int(np.prod(shape))
        return {"F32": 4 * n, "BF16": 2 * n, "MXFP8": n // 128 * 132}[type_name]

    def mx_jobs(self, spec):
        _, srcs, rows, cols, own = spec
        for s, r in zip(srcs, rows):
            for r0 in range(0, r, ROWS_PER_JOB):
                yield ("mx", self.ck.t[s], self.ck.t.get(s.replace(".weight", ".qscale_weight")) if not own else None,
                       r0, min(r, r0 + ROWS_PER_JOB), cols)


@contextlib.contextmanager
def drain_on_convert_error(pool):
    with pool:
        try:
            yield pool
        except S.ConvertError:
            # A bad chunk can precede other results. Terminating a writer mid-send can lock the result queue.
            pool.close()
            pool.join()
            raise


def _job(args):
    kind = args[0]
    if callable(kind):
        return kind(args[1])
    if kind == "experts":
        out = []
        for label, spec in args[1]:
            for (wp, woff), (sp, soff), rows, cols in spec:
                codes = np.frombuffer(_pread(wp, woff, rows * cols // 2), np.uint8).reshape(rows, cols // 2)
                scales = np.frombuffer(_pread(sp, soff, rows * cols // 32), np.uint8).reshape(rows, cols // 32)
                if (scales == 255).any():
                    return f"{label}: an E8M0 scale is NaN (0xFF)"
                out.append(mxfp4_rows(codes, scales).tobytes())
        return b"".join(out)
    if kind == "mx":
        _, (wp, woff, _, wshape, _), sc, r0, r1, cols = args
        w = bf16_to_f32(_pread(wp, woff + r0 * cols * 2, (r1 - r0) * cols * 2), [r1 - r0, cols])
        s = None
        if sc is not None:
            sp, soff, _, _, _ = sc
            s = np.frombuffer(_pread(sp, soff + r0 * (cols // 32) * 4, (r1 - r0) * (cols // 32) * 4), "<f4")
            s = s.reshape(r1 - r0, cols // 32)
        try:
            return mxfp8_scaled(w, s)
        except S.ConvertError as e:
            return str(e)
    return f"unknown job {kind}"


class Experts:
    """The `experts` section: per MoE layer (the MTP block's last) n_expert blobs of [w1 | w2] in ggml MXFP4."""

    def __init__(self, ck: Checkpoint, g: Geometry, *, mtp_only=False):
        self.ck, self.g = ck, g
        self.up_row = g.latent // 32 * 17
        self.d_row = g.ff_exp // 32 * 17
        self.blob_bytes = g.ff_exp * self.up_row + g.latent * self.d_row
        self.prefixes = [] if mtp_only else [f"layers.{i}." for i in g.moe]
        if g.mtp:
            self.prefixes.append("mtp_layers.0.")
        self.layers = []
        off = 0
        for li, p in enumerate(self.prefixes):
            for e in (0, g.n_expert - 1):
                for role, rows, cols in (("w1", g.ff_exp, g.latent), ("w2", g.latent, g.ff_exp)):
                    ck.need(f"{p}experts.{e}.{role}.weight", "U8", [rows, cols // 2])
                    ck.need(f"{p}experts.{e}.{role}.weight_scale", "U8", [rows, cols // 32])
            self.layers.append((li, MXFP4, MXFP4, off, self.blob_bytes))
            off += self.blob_bytes * g.n_expert
        self.total = off

    def layout_text(self) -> bytes:
        head = (f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {self.g.n_expert}, total {self.total}; "
                f"blob [up | down], no gate)\n")
        return (head + "".join(f"{l} {up} {dn} {o} {b}\n" for l, up, dn, o, b in self.layers)).encode()

    def jobs(self):
        g = self.g
        for p in self.prefixes:
            for e0 in range(0, g.n_expert, EXPERTS_PER_JOB):
                batch = []
                for e in range(e0, min(g.n_expert, e0 + EXPERTS_PER_JOB)):
                    spec = []
                    for role, rows, cols in (("w1", g.ff_exp, g.latent), ("w2", g.latent, g.ff_exp)):
                        wp, woff, _, _, _ = self.ck.t[f"{p}experts.{e}.{role}.weight"]
                        sp, soff, _, _, _ = self.ck.t[f"{p}experts.{e}.{role}.weight_scale"]
                        spec.append(((wp, woff), (sp, soff), rows, cols))
                    batch.append((f"{p}expert {e}", spec))
                yield ("experts", batch)


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def tekken_bpe(tekken: dict) -> tuple[list[bytes], list[tuple[int, int]]]:
    """Tekken's rank-ordered byte tokens and the merges tiktoken's BPE implies: each multi-byte token is the merge of
    the two pieces its bytes reach when BPE runs on them with the lower ranks alone."""
    cfg = tekken["config"]
    n_vocab = int(cfg["default_vocab_size"]) - int(cfg["default_num_special_tokens"])
    toks = [base64.b64decode(v["token_bytes"]) for v in tekken["vocab"][:n_vocab]]
    rank = {t: i for i, t in enumerate(toks)}
    if len(rank) != len(toks):
        raise S.ConvertError("tekken.json: duplicate token bytes")
    merges = []
    for r, t in enumerate(toks):
        if len(t) == 1:
            continue
        parts = [t[i:i + 1] for i in range(len(t))]
        while len(parts) > 2:
            best, at = None, -1
            for i in range(len(parts) - 1):
                m = rank.get(parts[i] + parts[i + 1])
                if m is not None and m < r and (best is None or m < best):
                    best, at = m, i
            if best is None:
                break
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
        if len(parts) != 2 or parts[0] not in rank or parts[1] not in rank:
            continue   # an entry no merge builds (ignore_merges keeps it whole)
        merges.append((rank[parts[0]], rank[parts[1]]))
    return toks, merges


def tokenizer_kv(ck: Checkpoint) -> dict:
    tk = json.loads((ck.dir / "tekken.json").read_text(encoding="utf-8"))
    cfg = tk["config"]
    if cfg.get("version") != "v15" or int(cfg["default_num_special_tokens"]) != N_SPECIAL:
        raise S.ConvertError(f"tekken.json: version {cfg.get('version')!r}, expected v15 with {N_SPECIAL} special tokens")
    toks, merges = tekken_bpe(tk)
    b2u = _bytes_to_unicode()
    spelled = ["".join(b2u[c] for c in t) for t in toks]
    specials = {int(s["rank"]): s for s in tk["special_tokens"]}
    tokens, types = [], []
    for i in range(N_SPECIAL):
        s = specials.get(i)
        tokens.append(s["token_str"] if s else f"<SPECIAL_{i}>")
        types.append(C.CONTROL if (s is None or s.get("is_control", True)) else C.USER_DEFINED)
    tokens += spelled
    types += [C.NORMAL] * len(spelled)
    ids = {t: i for i, t in enumerate(tokens)}
    kv = {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": ARCH,
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": types,
        "tokenizer.ggml.merges": [f"{spelled[a]} {spelled[b]}" for a, b in merges],
        "tokenizer.ggml.bos_token_id": ids["<s>"],
        "tokenizer.ggml.eos_token_id": ids["</s>"],
        "tokenizer.ggml.padding_token_id": ids["<pad>"],
        "tokenizer.ggml.unknown_token_id": ids["<unk>"],
        "tokenizer.ggml.add_bos_token": True,
        ARCH + ".tokenizer.pattern": cfg["pattern"],
        ARCH + ".tokenizer.version": cfg["version"],
    }
    return kv


def model_kv(ck: Checkpoint, g: Geometry, name: str, vision: bool) -> dict:
    prm = ck.params
    A = ARCH + "."
    moe, gdp, dsa = prm["moe"], prm["gdp"], prm["dsa"]
    wr = prm["residual"]["wide_residual"]
    kv = {"general.architecture": ARCH, "general.type": "model", "general.name": name,
          "general.license": "mistral-5-ecosystem-open-weight-license",
          "general.sampling.temp": C.f32(1.0), "general.sampling.top_p": C.f32(1.0), "general.sampling.min_p": C.f32(0.005)}
    kv.update({
        A + "block_count": len(g.pattern),
        A + "layer_pattern": g.pattern,
        A + "context_length": int(prm["max_position_embeddings"]),
        A + "embedding_length": g.n_embd,
        A + "feed_forward_length": g.ff,
        A + "vocab_size": g.vocab,
        A + "attention.layer_norm_rms_epsilon": C.f32(prm["norm_eps"]),
        A + "attention.head_count": g.n_head,
        A + "attention.head_count_kv": int(prm["n_kv_heads"]),
        A + "attention.key_length": g.head_dim,
        A + "attention.indexer.head_count": g.idx_heads,
        A + "attention.indexer.key_length": g.idx_dim,
        A + "attention.indexer.top_k": int(dsa["topk"]),
        A + "attention.indexer.layer_norm_epsilon": C.f32(dsa["norm_eps"]),
        A + "gdp.head_count": g.gdp_heads,
        A + "gdp.key_length": g.gdp_k,
        A + "gdp.value_length": g.gdp_v,
        A + "gdp.householder_count": g.gdp_n,
        A + "gdp.conv_kernel": g.gdp_conv,
        A + "residual.stream_count": int(wr["num_residuals"]),
        A + "residual.max_forget": C.f32(wr["retention"]["max_forget"]),
        A + "expert_count": g.n_expert,
        A + "expert_used_count": g.top_k,
        A + "expert_shared_count": int(moe["num_shared_experts"]),
        A + "expert_feed_forward_length": g.ff_exp,
        A + "expert_latent_length": g.latent,
        A + "expert_weights_scale": C.f32(moe["routed_scale"]),
        A + "expert_layer_count": len(g.moe),
        A + "activation_clamp": C.f32(prm["squared_relu_tanh_clamp_scale"]),
        A + "nextn_predict_layers": int(g.mtp.get("n_layers", 0)) if g.mtp else 0,
        A + "nextn_depth": int(g.mtp.get("depth", 0)) if g.mtp else 0,
        "general.file_type": MXFP4,
        "general.quantization_version": 2,
    })
    if vision:
        ve = prm["vision_encoder"]
        kv.update({
            A + "vision.block_count": int(ve["num_hidden_layers"]),
            A + "vision.embedding_length": int(ve["hidden_size"]),
            A + "vision.feed_forward_length": int(ve["intermediate_size"]),
            A + "vision.head_count": int(ve["num_attention_heads"]),
            A + "vision.patch_size": int(ve["patch_size"]),
            A + "vision.image_size": int(ve["max_image_size"]),
            A + "vision.spatial_merge_size": int(ve["spatial_merge_size"]),
            A + "vision.rope.freq_base": C.f32(ve["rope_theta"]),
            A + "vision.image_token_id": int(ve["image_token_id"]),
            A + "vision.image_break_token_id": int(ve["image_break_token_id"]),
            A + "vision.image_end_token_id": int(ve["image_end_token_id"]),
        })
    kv.update(tokenizer_kv(ck))
    return kv


def build(a, Job, fingerprint, die, gguf_paths=None) -> None:
    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    vision = not a.no_vision
    try:
        if gguf_paths:
            import mistral5_gguf as G
            ck, plan, experts, name, kv = G.prepare(gguf_paths, pathlib.Path(a.hf_dir), vision, a.name)
        else:
            ck = Checkpoint(a.checkpoint)
            g = Geometry(ck.params)
            plan = Plan(ck, g, vision)
            experts = Experts(ck, g)
            name = a.name or "Mistral-5-Nano-Preview MXFP4"
            kv = model_kv(ck, g, name, vision)
    except S.ConvertError as e:
        die(str(e))

    def tensor_chunks(fn, label, size):
        data = fn()
        if len(data) != size:
            raise S.ConvertError(f"{label}: {len(data)} bytes, expected {size}")
        yield data

    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, drain_on_convert_error(multiprocessing.Pool(a.workers)) as pool:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)

            def expert_chunks():
                for blob in S.bounded_imap(pool, _job, experts.jobs(), 8):
                    if isinstance(blob, str):
                        raise S.ConvertError(blob)
                    yield blob
            job.chunks("experts", expert_chunks())
            job.bytes("experts.layout", experts.layout_text())
            t = time.time()
            parts, tens = [], {}
            for name_, type_name, shape, fn, how in plan.items:
                nbytes = Plan.type_bytes(type_name, shape)
                if isinstance(fn, tuple):
                    def mx_chunks(spec=fn, tname=name_):
                        for blob in S.bounded_imap(pool, _job, plan.mx_jobs(spec), 8):
                            if isinstance(blob, str):
                                raise S.ConvertError(f"{tname}: {blob}")
                            yield blob
                    parts.append(Stream(nbytes, mx_chunks()))
                else:
                    parts.append(Stream(nbytes, tensor_chunks(fn, name_, nbytes)))
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            for (name_, type_name, shape, _, how), off in zip(plan.items, offs):
                tens[name_] = {"type": type_name, "type_id": TYPE_ID[type_name], "shape": list(reversed(shape)),
                               "bytes": Plan.type_bytes(type_name, shape), "offset": off, "how": how}
            meta = {
                "format": "xolotl",
                "version": 2,
                "name": name,
                "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.files],
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": "Mistral 5 Ecosystem Open-Weight License"},
                "params": ck.params,
                "checkpoint": {
                    "dir": ck.dir.name,
                    "params_sha256": hashlib.sha256((ck.dir / "params.json").read_bytes()).hexdigest(),
                    "tekken_sha256": hashlib.sha256((ck.dir / "tekken.json").read_bytes()).hexdigest(),
                    **({"gguf": "Native up/down blocks, dense projections converted to MXFP8 or BF16",
                        "mtp": "Released MXFP4 experts"} if gguf_paths else {
                        "experts_mxfp4": "E2M1 nibbles + UE8M0 scales repacked bit-exact to ggml MXFP4 (type 39)",
                        "mxfp8_release": "BF16 rounded once to E4M3 under the release's power-of-two block-32 scales",
                        "mxfp8_own": "BF16 rounded once to E4M3 under the smallest power-of-two block-32 scale",
                    }),
                },
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
