#!/usr/bin/env python3
"""tools/exl3/ember_to_xolotl.py - Kryzern/Ember-4-35B-A3B (EXL3 safetensors) -> Xolotl Qwen4 model files.

Slice exl3-m2 (conductor course correction 11 Dec: do NOT decode the dense EXL3 matrices; every EXL3 linear
stays EXL3).  Output (default OUT=/media/mal/Team CX2/qwen4-35b/ember4-xolotl):

    experts.exl3        routed experts: per (layer, expert) a [gate|up|down] blob.  Each matrix record is
                        16-byte header {char[4] "EXL3", u16 k2=2K, u16 cb=2, u32 k, u32 n} + suh f16[k] +
                        svh f16[n] + trellis u16 (tile-major, copied byte-for-byte from the safetensors),
                        padded to a 256-byte boundary.  The REAL per-projection K is kept.
    exl3_experts.txt    "# xolotl exl3 experts v1: layer expert offset bytes gate_k2 up_k2 down_k2 cb" then
                        one line per (l,e), offsets into experts.exl3.
    dense.exl3          every dense EXL3 linear (attention/GDN, full-attn q/k/v/o, indexer, shared expert,
                        lm_head) as the same 256-B aligned records, in engine tensor-name order.
    exl3_dense.txt      "# xolotl exl3 dense v1: name offset bytes k n k2 cb" then one line per record;
                        `name` is the GGUF-style engine name (blk.N.attn_q.weight, output.weight, ...).
    ember4-dense.gguf   ONLY the non-EXL3 tensors (BF16 embedding, norms, hyper-connection mixes, router,
                        ssm alpha/beta/conv/a/dt, PLE projections/norms, ...) plus the template metadata.
    pack/               tools/iq_pack.py --no-experts (index.txt, dense.bin, tokenizer/).

The GGUF carries no EXL3-held tensor and no ffn_*_exps: the loader-required names that therefore stay outside
index.txt are reported exactly by `validate` (they are the M4 wiring input).

Stages (run in this order; each stage is atomic and can be re-run alone):
    experts   dense   pack   validate   all (default)

Validation gate (`validate`):
    a) 30 random expert matrices, mixed K, re-read from experts.exl3 and compared byte-for-byte with the
       safetensors (suh/svh/trellis); the table's k2 values must match the record headers;
    b) 5 dense records (mixed shapes, including an indexer split slice and lm_head) byte-equal to the
       safetensors' suh/svh/trellis;
    c) the dense GGUF opens with tools/gguf_reader.py and carries every non-EXL3 name/shape the Qwen4 loader
       needs; metadata passes the gguf_reader.hpp geometry values; dense.exl3's index is contiguous and its
       record headers agree; the pack index has every non-EXL3 name, and the names it lacks are listed.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import struct
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TOOLS = HERE.parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(HERE))

import gguf_reader as G  # noqa: E402
import gguf_x  # noqa: E402
from ember_safetensors import RawShards  # noqa: E402
from exl3_py import bf16_bytes, build_oracle, f16_bytes, f32_bytes  # noqa: E402

EMBER = pathlib.Path("/media/mal/NVME1TB/Xolotl/qwen4/ember4")
OUT = pathlib.Path("/media/mal/Team CX2/qwen4-35b/ember4-xolotl")
TEMPLATE = pathlib.Path("/media/mal/NVME1TB/Xolotl/qwen4/xq/out-v4c/Qwen4-35B-A3B-XQ-29GB.gguf")

N_EMBD, N_LAYERS, N_EXPERTS, N_FF, N_SHEXP = 2048, 40, 256, 512, 512
QSA = [l for l in range(N_LAYERS) if (l + 1) % 4 == 0]      # full_attention_interval 4
PLE_LAYER = 1                                                # config ple_layer_ids [2] is 1-based
LM = "model.language_model."
EXP = LM + "layers.{l}.mlp.experts.{e}.{role}_proj"
ROLES = ("gate", "up", "down")
ROLE_N = {"gate": 512, "up": 512, "down": 2048}
ROLE_K = {"gate": 2048, "up": 2048, "down": 512}
CB_MUL1 = 2
PAD = 256

# GDN V-head geometry: linear_num_key_heads=16, linear_num_value_heads=32, key/value head dims 128.
N_K, N_V, DK, DV = 16, 32, 128, 128
R_V = N_V // N_K                                              # 2 V heads per K head

_SHARDS: RawShards | None = None


# ------------------------------------------------------------------ helpers
def log(*a):
    print(*a, flush=True)


def nice() -> None:
    try:
        os.nice(10)
    except OSError:
        pass


def exl3_meta(prefix: str):
    """(k, n, K, suh f16 view, svh f16 view, trellis raw view) with the format rules checked."""
    sh = _SHARDS
    suh = sh.f16(prefix + ".suh")
    svh = sh.f16(prefix + ".svh")
    tr = sh.get(prefix + ".trellis")
    k, n = int(suh.shape[0]), int(svh.shape[0])
    if tr.ndim != 3:
        raise ValueError(f"{prefix}.trellis has shape {tr.shape}, expected 3-D")
    K = tr.shape[2] / 16.0
    expect = (k // 16, n // 16, 16 * int(K) + (8 if K != int(K) else 0))
    if tuple(tr.shape) != expect:
        raise ValueError(f"{prefix}.trellis is {tr.shape}, K={K} implies {expect}")
    # exllamav3 selects the codebook by which marker TENSOR exists, not by its value (`mcg`/`mul1` are scalar
    # flags; 25 Ember tensors carry a 0-valued `mul1`, which is still mul1).  Ember has no `mcg` at all.
    if sh.has(prefix + ".mcg"):
        raise ValueError(f"{prefix} uses mcg, the engine's EXL3 path is mul1 only")
    if not sh.has(prefix + ".mul1"):
        raise ValueError(f"{prefix} has no mul1 marker")
    return k, n, K, suh, svh, tr


def tile_u16(K: float) -> int:
    ka = int(K)
    return 16 * ka if float(ka) == K else 16 * ka + 8


def record_size(k: int, n: int, K: float) -> int:
    return 16 + 2 * k + 2 * n + (k // 16) * (n // 16) * tile_u16(K) * 2


def pad256(n: int) -> int:
    return (n + PAD - 1) // PAD * PAD


def matrix_record(prefix: str, tn0: int = 0, tn1: int | None = None) -> tuple[bytes, int, int, int, int]:
    """One 256-B aligned EXL3 record.  (record bytes, k2, k, n_out, cb).

    A full matrix uses every tile column; an indexer half passes a tile-column range, and the trellis tiles
    for those columns are gathered row-block by row-block (still the safetensors' own bytes)."""
    k, n, K, suh, svh, tr = exl3_meta(prefix)
    tn1 = n // 16 if tn1 is None else tn1
    n_out = (tn1 - tn0) * 16
    k2 = int(round(2 * K))
    head = struct.pack("<4sHHII", b"EXL3", k2, CB_MUL1, k, n_out)
    if (tn0, tn1) == (0, n // 16):
        tre = tr.view("<u2").tobytes()
    else:
        tks, tw = k // 16, tile_u16(K)
        gather = np.empty((tks, tn1 - tn0, tw), dtype="<u2")
        for tk in range(tks):
            gather[tk] = tr[tk, tn0:tn1].view("<u2")
        tre = gather.tobytes()
    body = head + suh.tobytes() + svh[tn0 * 16:tn1 * 16].tobytes() + tre
    body += b"\0" * (pad256(len(body)) - len(body))
    return body, k2, k, n_out, CB_MUL1


# ------------------------------------------------------------------ stage: experts
def stage_experts(out: pathlib.Path) -> dict:
    nice()
    t0 = time.time()
    path = out / "experts.exl3"
    part = out / "experts.exl3.tmp"
    lines = ["# xolotl exl3 experts v1: layer expert offset bytes gate_k2 up_k2 down_k2 cb"]
    off = 0
    counts: dict[int, int] = {}
    with open(part, "wb", buffering=1 << 24) as fo:
        for l in range(N_LAYERS):
            for e in range(N_EXPERTS):
                parts, k2s = [], []
                for role in ROLES:
                    prefix = EXP.format(l=l, e=e, role=role)
                    body, k2, k, n, _ = matrix_record(prefix)
                    if (k, n) != (ROLE_K[role], ROLE_N[role]):
                        raise ValueError(f"{prefix}: k,n = {k},{n}, expected {ROLE_K[role]},{ROLE_N[role]}")
                    counts[k2] = counts.get(k2, 0) + 1
                    parts.append(body)
                    k2s.append(k2)
                blob = b"".join(parts)
                fo.write(blob)
                lines.append("%d %d %d %d %d %d %d %d" % (l, e, off, len(blob), k2s[0], k2s[1], k2s[2], CB_MUL1))
                off += len(blob)
            if l % 8 == 0:
                log("  experts layer %2d  %.2f GiB  %.0fs" % (l, off / 2**30, time.time() - t0))
        fo.flush()
        os.fsync(fo.fileno())
    part.replace(path)
    table = out / "exl3_experts.txt"
    tmp = table.with_suffix(".txt.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(table)
    log("experts.exl3: %d (layer,expert) blobs, %.2f GiB, K counts %s, %.0fs"
        % (N_LAYERS * N_EXPERTS, off / 2**30, counts, time.time() - t0))
    return {"path": str(path), "bytes": off, "records": N_LAYERS * N_EXPERTS}


# ------------------------------------------------------------------ dense spec
def dense_specs() -> tuple[list[dict], list[tuple]]:
    """(EXL3 dense records, direct non-EXL3 tensors).

    A record is {'name': engine name, 'prefix': safetensors tensor prefix, 'tn0', 'tn1'}; None means the full
    matrix.  A direct tensor is (engine name, GGUF type, GGUF shape, safetensors key)."""
    recs: list[dict] = []
    direct: list[tuple] = []

    def rec(name, prefix, tn0=0, tn1=None):
        recs.append({"name": name, "prefix": prefix, "tn0": tn0, "tn1": tn1})

    for l in range(N_LAYERS):
        base = LM + f"layers.{l}."
        ha, hf = base + "attn_hyper_connection.", base + "mlp_hyper_connection."
        direct += [("blk.%d.hc_attn_down.weight" % l, "BF16", (8192, 256), ha + "input_mix_weight_down.weight"),
                   ("blk.%d.hc_attn_up.weight" % l, "BF16", (256, 8192), ha + "input_mix_weight_up.weight"),
                   ("blk.%d.hc_attn_inject.weight" % l, "BF16", (8192, 4), ha + "block_inject_weight.weight"),
                   ("blk.%d.hc_attn_norm.weight" % l, "F32", (8192,), ha + "hc_norm.weight"),
                   ("blk.%d.hc_ffn_down.weight" % l, "BF16", (8192, 256), hf + "input_mix_weight_down.weight"),
                   ("blk.%d.hc_ffn_up.weight" % l, "BF16", (256, 8192), hf + "input_mix_weight_up.weight"),
                   ("blk.%d.hc_ffn_inject.weight" % l, "BF16", (8192, 4), hf + "block_inject_weight.weight"),
                   ("blk.%d.hc_ffn_norm.weight" % l, "F32", (8192,), hf + "hc_norm.weight"),
                   ("blk.%d.ffn_gate_inp.weight" % l, "BF16", (2048, 256), base + "mlp.gate.weight"),
                   ("blk.%d.ffn_gate_inp_shexp.weight" % l, "BF16", (2048,), base + "mlp.shared_expert_gate.weight")]
        rec("blk.%d.ffn_gate_shexp.weight" % l, base + "mlp.shared_expert.gate_proj")
        rec("blk.%d.ffn_up_shexp.weight" % l, base + "mlp.shared_expert.up_proj")
        rec("blk.%d.ffn_down_shexp.weight" % l, base + "mlp.shared_expert.down_proj")

        if l in QSA:
            rec("blk.%d.attn_q.weight" % l, base + "self_attn.q_proj")
            rec("blk.%d.attn_k.weight" % l, base + "self_attn.k_proj")
            rec("blk.%d.attn_v.weight" % l, base + "self_attn.v_proj")
            rec("blk.%d.attn_output.weight" % l, base + "self_attn.o_proj")
            # index_qk_proj is [4x128 query | 128 key] on its 640 outputs (tile columns 0..31 / 32..39)
            rec("blk.%d.indexer.q_proj.weight" % l, base + "self_attn.indexer.index_qk_proj", 0, 32)
            rec("blk.%d.indexer.k_proj.weight" % l, base + "self_attn.indexer.index_qk_proj", 32, 40)
            direct += [("blk.%d.attn_q_norm.weight" % l, "F32", (256,), base + "self_attn.q_norm.weight"),
                       ("blk.%d.attn_k_norm.weight" % l, "F32", (256,), base + "self_attn.k_norm.weight"),
                       ("blk.%d.indexer.q_norm.weight" % l, "F32", (128,), base + "self_attn.indexer.q_layernorm.weight"),
                       ("blk.%d.indexer.k_norm.weight" % l, "F32", (128,), base + "self_attn.indexer.k_layernorm.weight")]
        else:
            rec("blk.%d.attn_qkv.weight" % l, base + "linear_attn.in_proj_qkv")
            rec("blk.%d.attn_gate.weight" % l, base + "linear_attn.in_proj_z")
            rec("blk.%d.ssm_out.weight" % l, base + "linear_attn.out_proj")
            direct += [("blk.%d.ssm_alpha.weight" % l, "BF16", (2048, 32), base + "linear_attn.in_proj_a.weight"),
                       ("blk.%d.ssm_beta.weight" % l, "BF16", (2048, 32), base + "linear_attn.in_proj_b.weight"),
                       ("blk.%d.ssm_a" % l, "F32", (32,), base + "linear_attn.A_log"),
                       ("blk.%d.ssm_dt.bias" % l, "F32", (32,), base + "linear_attn.dt_bias"),
                       ("blk.%d.ssm_conv1d.weight" % l, "F32", (4, 8192), base + "linear_attn.conv1d.weight"),
                       ("blk.%d.ssm_norm.weight" % l, "F32", (128,), base + "linear_attn.norm.weight")]
        if l == PLE_LAYER:
            # Ember's PLE key/value projections are F16, not EXL3 (no suh/svh/trellis): they stay non-EXL3.
            ple = base + "ple."
            direct += [("blk.%d.ple_key.weight" % l, "BF16", (2048, 8192), ple + "key_proj.weight"),
                       ("blk.%d.ple_value.weight" % l, "BF16", (2048, 2048), ple + "value_proj.weight"),
                       ("blk.%d.ple_conv1d.weight" % l, "F16", (4, 8192), ple + "conv1d.weight"),
                       ("blk.%d.ple_norm_conv.weight" % l, "F32", (8192,), ple + "norm_conv.weight"),
                       ("blk.%d.ple_norm_key.weight" % l, "F32", (8192,), ple + "norm_key.weight"),
                       ("blk.%d.ple_norm_query.weight" % l, "F32", (8192,), ple + "norm_query.weight")]

    direct += [("token_embd.weight", "BF16", (2048, 248320), LM + "embed_tokens.weight"),
               ("output_hc_down.weight", "BF16", (8192, 256),
                LM + "hyper_connection_mixer.input_mix_weight_down.weight"),
               ("output_hc_up.weight", "BF16", (256, 8192),
                LM + "hyper_connection_mixer.input_mix_weight_up.weight"),
               ("output_hc_norm.weight", "F32", (8192,), LM + "hyper_connection_mixer.hc_norm.weight")]
    rec("output.weight", "lm_head")
    return recs, direct


# ------------------------------------------------------------------ llama.cpp qwen4exp transforms
def _reorder_v(x: np.ndarray, dim: int, n_k: int, r: int, d: int) -> np.ndarray:
    """llama.cpp `_LinearAttentionVReorderBase._reorder_v_heads`, forward direction.

    HF stores V heads grouped by K head ([G0_v0, G0_v1, G1_v0, ...]); ggml's tiled broadcast wants them
    interleaved ([G0_v0, G1_v0, G0_v1, ...]).  Same reshape/permute as conversion/qwen.py."""
    shape = list(x.shape)
    dim %= len(shape)
    y = x.reshape(*shape[:dim], n_k, r, d, *shape[dim + 1:])
    perm = list(range(y.ndim))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return np.ascontiguousarray(y.transpose(perm)).reshape(shape)


def _is_plus_one_norm(src: str) -> bool:
    """llama.cpp conversion/qwen.py `Qwen3NextModel.modify_tensors`: +1 on every `*norm.weight` except
    `linear_attn.norm.weight` (ssm_norm), plus conversion/qwen4exp.py's explicit +1 on the PLE
    norm_key/norm_query/norm_conv and the indexer layernorms (a Gemma-style zero-centred gamma)."""
    return (src.endswith("norm.weight") and not src.endswith("linear_attn.norm.weight")) or \
        src.endswith((".ple.norm_key.weight", ".ple.norm_query.weight", ".ple.norm_conv.weight",
                      ".indexer.q_layernorm.weight", ".indexer.k_layernorm.weight"))


def _needs_transform(src: str) -> bool:
    return _is_plus_one_norm(src) or src.endswith(
        (".in_proj_a.weight", ".in_proj_b.weight", ".A_log", ".dt_bias", ".linear_attn.conv1d.weight"))


def qwen4exp_dense_transform(name: str, src: str, arr: np.ndarray) -> np.ndarray:
    """Apply llama.cpp's qwen4exp converter transforms (HF checkpoint -> GGUF semantics) to one dense tensor.

    Mirrors conversion/qwen.py:
      * Qwen3NextModel.modify_tensors: +1 on `*norm.weight` except `linear_attn.norm.weight`,
        `A_log -> -exp(A_log)`, conv1d squeeze (the reshape below already drops the singleton axis);
      * _LinearAttentionVReorderBase.modify_tensors (V heads grouped-by-K -> tiled when n_k != n_v):
        in_proj_a/in_proj_b rows (head_dim 1), A_log/dt_bias (head_dim 1), the conv1d V channels
        (rows after the first 2*n_k*dk, head_dim dv).
      * conversion/qwen4exp.py: +1 on the PLE and indexer layernorms.
    EXL3 records never pass through here: the engine permutes their V rows/cols at run time."""
    if _is_plus_one_norm(src):
        arr = arr + np.float32(1.0)
    if src.endswith((".in_proj_a.weight", ".in_proj_b.weight")):
        arr = _reorder_v(arr, 0, N_K, R_V, 1)
    elif src.endswith((".A_log", ".dt_bias")):
        arr = _reorder_v(arr[:, None], 0, N_K, R_V, 1)[:, 0]
    if src.endswith(".A_log"):
        arr = -np.exp(arr)
    if src.endswith(".linear_attn.conv1d.weight"):
        ch = arr.reshape(arr.shape[0], -1)                    # HF (C, 1, kernel) squeezed to (C, kernel)
        qk = 2 * N_K * DK                                     # q and k channels; the rest are the V channels
        arr = np.concatenate([ch[:qk], _reorder_v(ch[qk:], 0, N_K, R_V, DV)], axis=0)
    return arr


# ------------------------------------------------------------------ stage: dense
def _encode(type_name: str, data: np.ndarray) -> bytes:
    if type_name == "BF16":
        return bf16_bytes(data)
    if type_name == "F32":
        return f32_bytes(data)
    if type_name == "F16":
        return f16_bytes(data)
    raise ValueError(type_name)


def stage_dense(out: pathlib.Path) -> dict:
    nice()
    t0 = time.time()
    recs, direct = dense_specs()

    path = out / "dense.exl3"
    part = out / "dense.exl3.tmp"
    lines = ["# xolotl exl3 dense v1: name offset bytes k n k2 cb"]
    off = 0
    with open(part, "wb", buffering=1 << 24) as fo:
        for i, r in enumerate(recs):
            body, k2, k, n, cb = matrix_record(r["prefix"], r["tn0"], r["tn1"])
            fo.write(body)
            lines.append("%s %d %d %d %d %d %d" % (r["name"], off, len(body), k, n, k2, cb))
            off += len(body)
            if i % 40 == 0:
                log("  dense record %3d/%d  %.2f GiB" % (i, len(recs), off / 2**30))
        fo.flush()
        os.fsync(fo.fileno())
    part.replace(path)
    table = out / "exl3_dense.txt"
    tmp = table.with_suffix(".txt.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(table)
    log("dense.exl3: %d EXL3 records, %.2f GiB" % (len(recs), off / 2**30))

    result = {"dense_exl3": str(path), "dense_exl3_bytes": off, "dense_records": len(recs)}
    result.update(stage_gguf(out))
    result["seconds"] = round(time.time() - t0, 1)
    return result


def stage_gguf(out: pathlib.Path) -> dict:
    """The non-EXL3 GGUF only, with llama.cpp's qwen4exp converter transforms applied (qx_weights.py lists the
    inverse).  Separate from `dense` so the file can be rebuilt without touching dense.exl3 / experts.exl3."""
    nice()
    t0 = time.time()
    _recs, direct = dense_specs()
    build = out / ".build"
    build.mkdir(parents=True, exist_ok=True)
    tensors_dir = build / "tensors"
    if tensors_dir.exists():
        import shutil
        shutil.rmtree(tensors_dir)
    tensors_dir.mkdir()

    # ---- the GGUF: non-EXL3 tensors only
    entries = []
    for name, type_name, shape, src in direct:
        dst = tensors_dir / (name.replace(".", "_") + ".bin")
        if type_name == _SHARDS.dtype(src) and not _needs_transform(src):
            # same encoding (the BF16 embedding, the F16 PLE conv): copy the payload, no rounding
            _SHARDS.raw(src).tofile(dst)
        else:
            data_shape = tuple(reversed(shape)) if len(shape) > 1 else (shape[0],)
            arr = _SHARDS.f32(src).reshape(data_shape)
            if _needs_transform(src):
                arr = qwen4exp_dense_transform(name, src, arr)
            with open(dst, "wb") as fo:
                fo.write(_encode(type_name, arr))
        entries.append({"name": name, "type": type_name, "shape": list(shape), "path": str(dst)})

    meta = gguf_x.template_entries(
        TEMPLATE,
        drop={"qwen4exp.nextn_predict_layers"},
        override={
            "general.name": gguf_x.kv_string("general.name", "Ember 4 35B A3B EXL3"),
            "qwen4exp.block_count": gguf_x.kv_u32("qwen4exp.block_count", N_LAYERS),
            "qwen4exp.attention.compress_ratios":
                gguf_x.kv_array_int32("qwen4exp.attention.compress_ratios",
                                      [4 if l in QSA else 0 for l in range(N_LAYERS)]),
            "qwen4exp.attention.recurrent_layers":
                gguf_x.kv_array_bool("qwen4exp.attention.recurrent_layers",
                                     [l not in QSA for l in range(N_LAYERS)]),
        },
    )
    log("gguf: %d non-EXL3 tensors, assembling %s" % (len(entries), out / "ember4-dense.gguf"))
    gguf_x.write_gguf(out / "ember4-dense.gguf", meta, entries)
    import shutil
    shutil.rmtree(tensors_dir, ignore_errors=True)
    try:
        build.rmdir()
    except OSError:
        pass
    log("ember4-dense.gguf: %.2f GiB, gguf stage %.0fs"
        % ((out / "ember4-dense.gguf").stat().st_size / 2**30, time.time() - t0))
    return {"gguf": str(out / "ember4-dense.gguf"), "gguf_bytes": (out / "ember4-dense.gguf").stat().st_size,
            "gguf_tensors": len(entries), "gguf_seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ stage: pack
def stage_pack(out: pathlib.Path) -> int:
    import subprocess
    nice()
    cmd = [sys.executable, str(TOOLS / "iq_pack.py"), "--gguf", str(out / "ember4-dense.gguf"),
           "--out", str(out / "pack"), "--no-experts"]
    log("pack: " + " ".join(cmd))
    rc = subprocess.run(cmd).returncode
    if rc:
        log("pack: iq_pack.py failed rc=%d" % rc)
    return rc


# ------------------------------------------------------------------ stage: validate
def _direct_tensors() -> dict[str, tuple]:
    _, direct = dense_specs()
    return {name: tuple(shape) for name, _type, shape, _src in direct}


def _exl3_names() -> list[str]:
    recs, _ = dense_specs()
    return [r["name"] for r in recs]


def read_index(path: pathlib.Path) -> dict[str, list[str]]:
    rows = {}
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        f = line.split()
        rows[f[0]] = f
    return rows


def _expert_k_table(table: pathlib.Path) -> list[tuple[int, int, int, tuple[int, int, int]]]:
    rows = []
    for line in table.read_text().splitlines():
        if line.startswith("#"):
            continue
        f = line.split()
        rows.append((int(f[0]), int(f[1]), int(f[2]), (int(f[4]), int(f[5]), int(f[6]))))
    return rows


def stage_validate(out: pathlib.Path) -> dict:
    nice()
    summary: dict = {}
    experts = out / "experts.exl3"
    table = out / "exl3_experts.txt"

    # ---- (a) 30 random expert matrices, mixed K, byte-exact vs the safetensors
    rows = _expert_k_table(table)
    byk: dict[int, list] = {}
    for r in rows:
        byk.setdefault(r[3][0], []).append(r)
    rng = random.Random(20261211)
    picked = []
    for k2 in sorted(byk):
        pool = byk[k2]
        picked += rng.sample(pool, min(10, len(pool)))
    mism, checked = 0, 0
    with open(experts, "rb") as f:
        for l, e, off, k2s in picked:
            for role, k2_expect in zip(ROLES, k2s):
                prefix = EXP.format(l=l, e=e, role=role)
                k, n, K, suh, svh, tr = exl3_meta(prefix)
                f.seek(off)
                magic, k2, cb, kh, nh = struct.unpack("<4sHHII", f.read(16))
                size = record_size(k, n, k2 / 2)
                body = f.read(size - 16)
                if magic != b"EXL3" or cb != 2 or (kh, nh) != (k, n) or k2 != k2_expect:
                    mism += 1
                    continue
                want = suh.tobytes() + svh.tobytes() + tr.view("<u2").tobytes()
                mism += int(body[:len(want)] != want)
                checked += 1
                off += pad256(size)
    summary["experts_checked"] = checked
    summary["experts_mismatch"] = mism
    log("validate (a): %d expert matrices from %d (layer,expert) blobs, %d byte mismatches"
        % (checked, len(picked), mism))

    # ---- (b) 5 dense records byte-equal to the safetensors
    dense = out / "dense.exl3"
    dindex = read_index(out / "exl3_dense.txt")
    cases = ["blk.0.attn_qkv.weight", "blk.3.attn_q.weight", "blk.0.ffn_gate_shexp.weight",
             "blk.3.indexer.q_proj.weight", "output.weight"]
    spec = {r["name"]: r for r in dense_specs()[0]}
    dense_bad = 0
    with open(dense, "rb") as f:
        for name in cases:
            row = dindex[name]
            off, nbytes, k, n, k2, cb = (int(row[1]), int(row[2]), int(row[3]), int(row[4]),
                                         int(row[5]), int(row[6]))
            s = spec[name]
            f.seek(off)
            raw = f.read(nbytes)
            magic, hk2, hcb, hk, hn = struct.unpack("<4sHHII", raw[:16])
            prefix, tn0 = s["prefix"], s["tn0"]
            kk, nn, K, suh, svh, tr = exl3_meta(prefix)
            tn1 = nn // 16 if s["tn1"] is None else s["tn1"]
            if (tn0, tn1) == (0, nn // 16):
                tre = tr.view("<u2").tobytes()
            else:
                tks, tw = kk // 16, tile_u16(K)
                g = np.empty((tks, tn1 - tn0, tw), dtype="<u2")
                for tk in range(tks):
                    g[tk] = tr[tk, tn0:tn1].view("<u2")
                tre = g.tobytes()
            want = suh.tobytes() + svh[tn0 * 16:tn1 * 16].tobytes() + tre
            got = raw[16:16 + len(want)]
            ok = (magic == b"EXL3" and hcb == 2 and hk2 == k2 == int(round(2 * K)) and (hk, hn) == (k, n)
                  and got == want and nbytes == pad256(16 + len(want)))
            dense_bad += int(not ok)
            log("validate (b): %-30s k=%d n=%d K=%.1f bytes=%d %s"
                % (name, k, n, K, nbytes, "PASS" if ok else "FAIL"))
    summary["dense_checked"] = len(cases)
    summary["dense_mismatch"] = dense_bad

    # ---- (c) GGUF + index consistency
    gguf = out / "ember4-dense.gguf"
    g = G.GGUFFile(gguf)
    present = {t.name: tuple(t.shape) for t in g.tensors}
    want = _direct_tensors()
    missing = sorted(set(want) - set(present))
    wrong = sorted(n for n in want if n in present and present[n] != want[n])
    extra = sorted(set(present) - set(want))
    meta = g.metadata
    geometry = {
        "general.architecture": meta.get("general.architecture"),
        "block_count": meta.get("qwen4exp.block_count"),
        "embedding_length": meta.get("qwen4exp.embedding_length"),
        "head_count": meta.get("qwen4exp.attention.head_count"),
        "head_count_kv": meta.get("qwen4exp.attention.head_count_kv"),
        "full_attention_interval": meta.get("qwen4exp.full_attention_interval"),
        "ssm.state_size": meta.get("qwen4exp.ssm.state_size"),
        "ssm.group_count": meta.get("qwen4exp.ssm.group_count"),
        "ssm.time_step_rank": meta.get("qwen4exp.ssm.time_step_rank"),
        "ssm.conv_kernel": meta.get("qwen4exp.ssm.conv_kernel"),
        "ssm.inner_size": meta.get("qwen4exp.ssm.inner_size"),
        "key_length": meta.get("qwen4exp.attention.key_length"),
        "value_length": meta.get("qwen4exp.attention.value_length"),
        "rope.dimension_count": meta.get("qwen4exp.rope.dimension_count"),
        "idx.head_count": meta.get("qwen4exp.attention.indexer.head_count"),
        "idx.key_length": meta.get("qwen4exp.attention.indexer.key_length"),
        "idx.top_k": meta.get("qwen4exp.attention.indexer.top_k"),
        "hc.count": meta.get("qwen4exp.hyper_connection.count"),
        "hc.low_rank": meta.get("qwen4exp.hyper_connection.low_rank"),
        "expert_count": meta.get("qwen4exp.expert_count"),
        "expert_used_count": meta.get("qwen4exp.expert_used_count"),
        "expert_ff": meta.get("qwen4exp.expert_feed_forward_length"),
        "expert_shexp_ff": meta.get("qwen4exp.expert_shared_feed_forward_length"),
        "rms_eps": meta.get("qwen4exp.attention.layer_norm_rms_epsilon"),
        "vocab": len(meta.get("tokenizer.ggml.tokens", [])),
        "nextn": meta.get("qwen4exp.nextn_predict_layers"),
        "compress_ratios": meta.get("qwen4exp.attention.compress_ratios"),
        "recurrent_layers": meta.get("qwen4exp.attention.recurrent_layers"),
    }
    want_meta = {"general.architecture": "qwen4exp", "block_count": 40, "embedding_length": 2048,
                 "head_count": 16, "head_count_kv": 2, "full_attention_interval": 4, "ssm.state_size": 128,
                 "ssm.group_count": 16, "ssm.time_step_rank": 32, "ssm.conv_kernel": 4, "ssm.inner_size": 4096,
                 "key_length": 256, "value_length": 256, "rope.dimension_count": 64, "idx.head_count": 4,
                 "idx.key_length": 128, "idx.top_k": 2048, "hc.count": 4, "hc.low_rank": 256,
                 "expert_count": 256, "expert_used_count": 8, "expert_ff": 512, "expert_shexp_ff": 512,
                 "vocab": 248320, "nextn": None}
    meta_bad = {k: (geometry[k], v) for k, v in want_meta.items() if geometry[k] != v}
    rms = geometry["rms_eps"]
    rms_ok = isinstance(rms, float) and abs(rms - 1e-6) <= 1e-6 * 1e-6
    if not rms_ok:
        meta_bad["rms_eps"] = (rms, 1e-6)
    cr_ok = geometry["compress_ratios"] == [4 if l in QSA else 0 for l in range(N_LAYERS)]
    rec_ok = geometry["recurrent_layers"] == [l not in QSA for l in range(N_LAYERS)]

    # dense.exl3 index: contiguous, header agrees, names are exactly the EXL3-held engine names
    dense_off = 0
    dense_names = []
    dense_index_bad = []
    with open(dense, "rb") as f:
        for name, row in dindex.items():
            o, nbytes, k, n, k2, cb = map(int, row[1:7])
            if o != dense_off:
                dense_index_bad.append(f"{name}: offset {o} != {dense_off}")
            if nbytes != pad256(record_size(k, n, k2 / 2)):
                dense_index_bad.append(f"{name}: bytes {nbytes} != padded record size")
            f.seek(o)
            magic, hk2, hcb, hk, hn = struct.unpack("<4sHHII", f.read(16))
            if magic != b"EXL3" or (hk2, hcb, hk, hn) != (k2, cb, k, n):
                dense_index_bad.append(f"{name}: header {magic!r} {hk2},{hcb},{hk},{hn} != {k2},{cb},{k},{n}")
            dense_off += nbytes
            dense_names.append(name)
    dense_off_ok = dense_off == dense.stat().st_size
    exl3_names = _exl3_names()
    exl3_index_ok = sorted(dense_names) == sorted(exl3_names)

    # what the loader needs but index.txt will not have: the dense EXL3 names + the routed experts
    expert_names = [f"blk.{l}.ffn_{r}_exps.weight" for l in range(N_LAYERS) for r in ROLES]
    summary.update({"gguf_tensors": len(present), "missing": missing, "wrong_shape": wrong,
                    "unexpected_in_gguf": extra,
                    "metadata_bad": meta_bad, "compress_ratios_ok": cr_ok, "recurrent_layers_ok": rec_ok,
                    "dense_index_bad": dense_index_bad, "dense_index_contiguous": dense_off_ok,
                    "dense_index_matches_spec": exl3_index_ok,
                    "held_by_exl3_dense": exl3_names, "held_by_experts_exl3": expert_names})
    log("validate (c): GGUF %d tensors; missing %d, wrong shape %d, unexpected %d; metadata bad %s; "
        "compress_ratios %s, recurrent %s"
        % (len(present), len(missing), len(wrong), len(extra), meta_bad, cr_ok, rec_ok))
    log("validate (c): dense.exl3 index %d records, contiguous %s, matches spec %s, header problems %d"
        % (len(dense_names), dense_off_ok, exl3_index_ok, len(dense_index_bad)))

    pack_idx = out / "pack" / "index.txt"
    if pack_idx.exists():
        pack_rows = read_index(pack_idx)
        pack_names = set(pack_rows)
        not_in_pack = sorted(set(want) - pack_names)
        summary["pack_rows"] = len(pack_rows)
        summary["non_exl3_missing_from_pack"] = not_in_pack
        log("validate: pack index.txt %d rows; %d non-EXL3 names missing from the pack" %
            (len(pack_rows), len(not_in_pack)))

    summary["pass"] = (mism == 0 and dense_bad == 0 and not missing and not wrong and not extra
                       and not meta_bad and cr_ok and rec_ok and dense_off_ok and exl3_index_ok
                       and not dense_index_bad)
    log("validate: %s" % ("PASS" if summary["pass"] else "FAIL"))
    return summary


# ------------------------------------------------------------------ main
def main() -> int:
    global _SHARDS, TEMPLATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--ember-dir", default=str(EMBER))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--template-gguf", default=str(TEMPLATE))
    ap.add_argument("--lib", default="/media/mal/NVME1TB/build-exl3/libexl3_ref.so",
                    help="only with --build-so: the ctypes oracle (not used by the converter)")
    ap.add_argument("--stages", default="all",
                    help="comma list of experts,dense,gguf,pack,validate or 'all' "
                         "(dense = dense.exl3 + gguf; gguf = ember4-dense.gguf only)")
    ap.add_argument("--build-so", action="store_true", help="rebuild the M1 ctypes oracle first (unused here)")
    ap.add_argument("--report", default=str(pathlib.Path.home() / ".quetza-data/conductor/reports/exl3-m2.json"))
    a = ap.parse_args()

    TEMPLATE = pathlib.Path(a.template_gguf)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.build_so:
        build_oracle(pathlib.Path(a.lib))
    _SHARDS = RawShards(pathlib.Path(a.ember_dir))
    log("ember: %s  %d tensors in %d shards; out %s" % (a.ember_dir, len(_SHARDS.where), len(_SHARDS.paths), out))

    stages = ["experts", "dense", "pack", "validate"] if a.stages == "all" else a.stages.split(",")
    result: dict = {}
    t0 = time.time()
    if "experts" in stages:
        result["experts"] = stage_experts(out)
    if "dense" in stages:
        result["dense"] = stage_dense(out)
    if "gguf" in stages:
        result["gguf"] = stage_gguf(out)
    if "pack" in stages:
        result["pack_rc"] = stage_pack(out)
    if "validate" in stages:
        result["validate"] = stage_validate(out)
    result["seconds"] = time.time() - t0
    result["out"] = str(out)
    result["template"] = str(TEMPLATE)
    pathlib.Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.report).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    log("wrote %s" % a.report)
    return 0 if (result.get("validate", {}).get("pass", True) and result.get("pack_rc", 0) == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
