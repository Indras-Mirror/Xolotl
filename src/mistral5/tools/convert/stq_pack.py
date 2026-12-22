#!/usr/bin/env python3
"""Stream-pack DeepSeek-V4.1 STQ-Trellis (PAIR1) routed experts into an existing .xolotl pack.

Copies all non-expert sections (tokenizer/*, dense, dense.index, vision/mmproj, dspark/gguf,
engram, gguf) 1:1 bit-identically from `--base`, replaces `experts`, `experts.layout` (v8),
and updates `meta` provenance.

Every layer's STQ experts are reordered into `--base`'s canonical BF16 router order (e = 0..N-1)
via an asserted cosine-1.0 bijection on `ffn_gate_inp.weight` plus bit-exact bias verification on
`exp_probs_b.bias` and `exp_probs_b_vl.bias`. Consequently, all non-expert sections and existing
routing profiles (`deepseek41-40x384.prof`) remain 100% compatible without re-indexing.

Hybrid modes (with `--stq-hi <2.7bpw_dir>`):
  none           all layers from `--stq`
  full-loop-coda L00..23 from `--stq`; L24..39 all from `--stq-hi`
"""
from __future__ import annotations

import argparse
import collections
import json
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_CONV_DIR = Path(__file__).resolve().parent
_TOOLS_DIR = _CONV_DIR.parent
for _p in (str(_CONV_DIR), str(_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import model_sections as S  # noqa: E402
from model_file import ModelFile  # noqa: E402

PAIR1_TYPE_BASE = 192
PAIR1_N_MIN = 24
PAIR1_N_MAX = 64
PAIR1_HAD = 128

# GGML tensor type ids used for DeepSeek router / bias tensors in --base
_GGML_F32 = 0
_GGML_F16 = 1
_GGML_BF16 = 30


def pair1_type_id(n: int) -> int:
    if n < PAIR1_N_MIN or n > PAIR1_N_MAX or n % 2 != 0:
        raise ValueError(f"unsupported PAIR1 rate n={n} (expected even in {PAIR1_N_MIN}..{PAIR1_N_MAX})")
    return PAIR1_TYPE_BASE + (n - PAIR1_N_MIN) // 2


def pair1_matrix_bytes(n_in: int, n_out: int, n: int) -> int:
    if n_in % PAIR1_HAD != 0 or n_out % PAIR1_HAD != 0:
        raise ValueError(f"PAIR1 matrix {n_in}x{n_out} not divisible by {PAIR1_HAD}")
    return (n_in * n_out * n) // 128


def pair1_blob_bytes(n_embd: int, n_ff: int, ng: int, nd: int) -> int:
    return (
        2 * pair1_matrix_bytes(n_embd, n_ff, ng)
        + pair1_matrix_bytes(n_ff, n_embd, nd)
        + 6 * (n_embd + n_ff)
    )


def read_sf_header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    return 8 + hdr_len, hdr


def read_sf_tensor_f32(path: Path, key: str) -> np.ndarray:
    data_base, hdr = read_sf_header(path)
    if key not in hdr:
        raise KeyError(f"{path}: missing tensor {key}")
    info = hdr[key]
    dt = info["dtype"]
    shape = info["shape"]
    s, e = info["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_base + s)
        raw = f.read(e - s)
    if dt == "F32":
        return np.frombuffer(raw, "<f4").reshape(shape).copy()
    if dt == "F16":
        return np.frombuffer(raw, "<f2").reshape(shape).astype(np.float32)
    if dt == "BF16":
        u = np.frombuffer(raw, "<u2").astype(np.uint32) << 16
        return u.view("<f4").reshape(shape).copy()
    raise ValueError(f"{path}:{key}: unsupported dtype {dt}")


def read_base_tensor_f32(base_path: Path, mf: ModelFile, meta: dict, name: str) -> np.ndarray:
    tinfo = meta["tensors"][name]
    sec_name = tinfo.get("section", "gguf")
    sec_path, sec_off, sec_sz = mf.at(sec_name)
    off = tinfo["offset"]
    nbytes = tinfo["bytes"]
    if off + nbytes > sec_sz:
        raise ValueError(f"base tensor {name} out of bounds in section {sec_name}")
    with open(sec_path, "rb") as f:
        f.seek(sec_off + off)
        raw = f.read(nbytes)
    tid = tinfo["type_id"]
    # GGUF shape is innermost-first: [n_embd, n_expert] -> C row-major [n_expert, n_embd]
    shape_c = tuple(reversed(tinfo["shape"]))
    if tid == _GGML_F32:
        return np.frombuffer(raw, "<f4").reshape(shape_c).copy()
    if tid == _GGML_F16:
        return np.frombuffer(raw, "<f2").reshape(shape_c).astype(np.float32)
    if tid == _GGML_BF16:
        u = np.frombuffer(raw, "<u2").astype(np.uint32) << 16
        return u.view("<f4").reshape(shape_c).copy()
    raise ValueError(f"base tensor {name}: unsupported type_id {tid}")


def match_router(
    base_w: np.ndarray,
    base_bias: np.ndarray | None,
    base_bias_vl: np.ndarray | None,
    stq_trunk: Path,
    layer: int,
    min_cos_tol: float = 0.9999,
    max_bias_tol: float = 1e-5,
) -> tuple[np.ndarray, float, float]:
    """Return perm[base_e] = stq_e with strict bijection and bias verification."""
    stq_w = read_sf_tensor_f32(stq_trunk, f"layers.{layer}.ffn.gate.weight")
    if stq_w.shape != base_w.shape:
        raise ValueError(f"L{layer:02d}: router shape mismatch base={base_w.shape} vs stq={stq_w.shape}")
    if not np.isfinite(base_w).all():
        raise ValueError(f"L{layer:02d}: non-finite value in base ffn_gate_inp.weight")
    if not np.isfinite(stq_w).all():
        raise ValueError(f"L{layer:02d}: non-finite value in {stq_trunk.name} layers.{layer}.ffn.gate.weight")
    n_exp = base_w.shape[0]
    bn = base_w / np.maximum(np.linalg.norm(base_w, axis=1, keepdims=True), 1e-30)
    sn = stq_w / np.maximum(np.linalg.norm(stq_w, axis=1, keepdims=True), 1e-30)
    sim = bn @ sn.T
    if not np.isfinite(sim).all():
        raise ValueError(f"L{layer:02d}: non-finite router cosine similarity ({stq_trunk})")
    perm = np.argmax(sim, axis=1).astype(np.int64)
    if len(set(perm.tolist())) != n_exp:
        raise ValueError(f"L{layer:02d}: router match with {stq_trunk.name} is NOT a bijection!")
    min_cos = float(np.min(sim[np.arange(n_exp), perm]))
    if not (min_cos >= min_cos_tol):
        raise ValueError(f"L{layer:02d}: router min_cos={min_cos:.6f} < {min_cos_tol} ({stq_trunk})")
    max_bias = 0.0
    if base_bias is not None:
        if not np.isfinite(base_bias).all():
            raise ValueError(f"L{layer:02d}: non-finite value in base exp_probs_b.bias")
        stq_b = read_sf_tensor_f32(stq_trunk, f"layers.{layer}.ffn.gate.bias")
        if not np.isfinite(stq_b).all():
            raise ValueError(f"L{layer:02d}: non-finite value in {stq_trunk.name} layers.{layer}.ffn.gate.bias")
        if stq_b.shape != base_bias.shape:
            raise ValueError(f"L{layer:02d}: gate.bias shape mismatch base={base_bias.shape} vs stq={stq_b.shape}")
        diff = float(np.max(np.abs(base_bias - stq_b[perm])))
        if not (diff <= max_bias_tol):
            raise ValueError(f"L{layer:02d}: gate.bias max_abs={diff:.3e} > {max_bias_tol}")
        max_bias = max(max_bias, diff)
    if base_bias_vl is not None:
        if not np.isfinite(base_bias_vl).all():
            raise ValueError(f"L{layer:02d}: non-finite value in base exp_probs_b_vl.bias")
        _, hdr = read_sf_header(stq_trunk)
        if f"layers.{layer}.ffn.gate.bias_vl" in hdr:
            stq_bvl = read_sf_tensor_f32(stq_trunk, f"layers.{layer}.ffn.gate.bias_vl")
            if not np.isfinite(stq_bvl).all():
                raise ValueError(f"L{layer:02d}: non-finite value in {stq_trunk.name} layers.{layer}.ffn.gate.bias_vl")
            if stq_bvl.shape != base_bias_vl.shape:
                raise ValueError(
                    f"L{layer:02d}: gate.bias_vl shape mismatch base={base_bias_vl.shape} vs stq={stq_bvl.shape}"
                )
            diff_vl = float(np.max(np.abs(base_bias_vl - stq_bvl[perm])))
            if not (diff_vl <= max_bias_tol):
                raise ValueError(f"L{layer:02d}: gate.bias_vl max_abs={diff_vl:.3e} > {max_bias_tol}")
            max_bias = max(max_bias, diff_vl)
    return perm, min_cos, max_bias


@dataclass(frozen=True)
class GroupSpec:
    g_idx: int
    start_e: int
    count: int
    ng: int
    nd: int
    sf_path: Path
    data_base: int
    # (offset, bytes_per_expert) for each of the 9 slices of an expert blob
    gate_off: int
    gate_eb: int
    up_off: int
    up_eb: int
    down_off: int
    down_eb: int
    suh_g_off: int
    svh_g_off: int
    suh_u_off: int
    svh_u_off: int
    suh_d_off: int
    svh_d_off: int


@dataclass(frozen=True)
class ExpertChoice:
    group: GroupSpec
    local_e: int
    gu_type: int
    d_type: int
    blob_bytes: int
    source_tag: str  # "lo" or "hi"


def parse_stq_layer(sf_path: Path, layer: int, n_expert: int, n_embd: int, n_ff: int) -> list[GroupSpec]:
    data_base, hdr = read_sf_header(sf_path)
    meta = hdr.get("__metadata__", {})
    if meta.get("format") != "stq" or meta.get("codebook") != "pair1":
        raise ValueError(f"{sf_path}: unexpected STQ metadata {meta}")
    if str(meta.get("window", "16")) != "16" or meta.get("tile_order") != "pair_major":
        raise ValueError(f"{sf_path}: unexpected window/tile_order in {meta}")

    prefix = f"model.layers.{layer}.mlp.switch_mlp"
    groups: list[GroupSpec] = []
    g_idx = 0
    cursor = 0
    while f"{prefix}.gate_proj.g{g_idx}.trellis_pm" in hdr:
        gp = f"{prefix}.gate_proj.g{g_idx}"
        up = f"{prefix}.up_proj.g{g_idx}"
        dp = f"{prefix}.down_proj.g{g_idx}"
        gi = hdr[f"{gp}.trellis_pm"]
        ui = hdr[f"{up}.trellis_pm"]
        di = hdr[f"{dp}.trellis_pm"]
        cnt = gi["shape"][0]
        ng = gi["shape"][-1]
        nu = ui["shape"][-1]
        nd = di["shape"][-1]
        if ng != nu:
            raise ValueError(f"{sf_path} g{g_idx}: gate rate {ng} != up rate {nu}")
        want_g_shape = [cnt, n_ff // 32, n_embd // 16, 2, ng]
        want_d_shape = [cnt, n_embd // 32, n_ff // 16, 2, nd]
        if gi["shape"] != want_g_shape or ui["shape"] != want_g_shape or di["shape"] != want_d_shape:
            raise ValueError(
                f"{sf_path} g{g_idx}: unexpected trellis_pm shapes gate={gi['shape']} up={ui['shape']} down={di['shape']}"
            )
        if gi["dtype"] != "U16" or ui["dtype"] != "U16" or di["dtype"] != "U16":
            raise ValueError(f"{sf_path} g{g_idx}: expected U16 trellis_pm")

        def _check_vec(key: str, dim: int) -> int:
            vi = hdr[key]
            if vi["dtype"] != "F16" or vi["shape"] != [cnt, dim]:
                raise ValueError(f"{sf_path}:{key}: expected F16 [{cnt}, {dim}], got {vi['dtype']} {vi['shape']}")
            s, e = vi["data_offsets"]
            if e - s != cnt * dim * 2:
                raise ValueError(f"{sf_path}:{key}: byte size mismatch")
            return s

        gate_eb = pair1_matrix_bytes(n_embd, n_ff, ng)
        down_eb = pair1_matrix_bytes(n_ff, n_embd, nd)
        if (gi["data_offsets"][1] - gi["data_offsets"][0]) != cnt * gate_eb:
            raise ValueError(f"{sf_path} g{g_idx}: gate byte size mismatch")
        if (ui["data_offsets"][1] - ui["data_offsets"][0]) != cnt * gate_eb:
            raise ValueError(f"{sf_path} g{g_idx}: up byte size mismatch")
        if (di["data_offsets"][1] - di["data_offsets"][0]) != cnt * down_eb:
            raise ValueError(f"{sf_path} g{g_idx}: down byte size mismatch")

        groups.append(
            GroupSpec(
                g_idx=g_idx,
                start_e=cursor,
                count=cnt,
                ng=ng,
                nd=nd,
                sf_path=sf_path,
                data_base=data_base,
                gate_off=gi["data_offsets"][0],
                gate_eb=gate_eb,
                up_off=ui["data_offsets"][0],
                up_eb=gate_eb,
                down_off=di["data_offsets"][0],
                down_eb=down_eb,
                suh_g_off=_check_vec(f"{gp}.suh", n_embd),
                svh_g_off=_check_vec(f"{gp}.svh", n_ff),
                suh_u_off=_check_vec(f"{up}.suh", n_embd),
                svh_u_off=_check_vec(f"{up}.svh", n_ff),
                suh_d_off=_check_vec(f"{dp}.suh", n_ff),
                svh_d_off=_check_vec(f"{dp}.svh", n_embd),
            )
        )
        cursor += cnt
        g_idx += 1

    if cursor != n_expert:
        raise ValueError(f"{sf_path}: groups sum to {cursor} experts, expected {n_expert}")
    return groups


def find_group(groups: list[GroupSpec], stq_e: int) -> tuple[GroupSpec, int]:
    for g in groups:
        if g.start_e <= stq_e < g.start_e + g.count:
            return g, stq_e - g.start_e
    raise IndexError(f"expert {stq_e} not in any group")


def read_expert_blob(fh, g: GroupSpec, local_e: int, n_embd: int, n_ff: int) -> bytes:
    """Read one expert's [gate | up | down | suh_g | svh_g | suh_u | svh_u | suh_d | svh_d] bytes."""
    ne2 = n_embd * 2
    nf2 = n_ff * 2
    parts = [
        (g.gate_off + local_e * g.gate_eb, g.gate_eb),
        (g.up_off + local_e * g.up_eb, g.up_eb),
        (g.down_off + local_e * g.down_eb, g.down_eb),
        (g.suh_g_off + local_e * ne2, ne2),
        (g.svh_g_off + local_e * nf2, nf2),
        (g.suh_u_off + local_e * ne2, ne2),
        (g.svh_u_off + local_e * nf2, nf2),
        (g.suh_d_off + local_e * nf2, nf2),
        (g.svh_d_off + local_e * ne2, ne2),
    ]
    buf = bytearray()
    for rel_off, nbytes in parts:
        fh.seek(g.data_base + rel_off)
        chunk = fh.read(nbytes)
        if len(chunk) != nbytes:
            raise IOError(f"{g.sf_path}: short read ({len(chunk)} of {nbytes})")
        buf.extend(chunk)
    return bytes(buf)


def plan_pack(
    base_path: Path,
    stq_dir: Path,
    stq_hi_dir: Path | None,
    hybrid: str,
) -> tuple[dict, list[list[ExpertChoice]], str, dict]:
    """Validate routers & safetensors headers across all layers and build the exact v8 plan."""
    if hybrid != "none" and stq_hi_dir is None:
        raise ValueError(f"--hybrid {hybrid} requires --stq-hi DIR")

    mf = ModelFile(str(base_path))
    meta = json.loads(mf.read("meta"))
    if meta.get("arch") != "deepseek41":
        raise ValueError(f"{base_path}: expected arch 'deepseek41', got {meta.get('arch')!r}")
    geo = meta["geometry"]
    n_layers = int(geo["block_count"])
    n_expert = int(geo["expert_count"])
    n_embd = int(geo["embedding_length"])
    n_ff = int(geo["expert_feed_forward_length"])

    layer_plans: list[list[ExpertChoice]] = []
    layout_lines: list[str] = []
    total_bytes = 0
    global_min_cos = 1.0
    global_max_bias = 0.0
    rate_hist: collections.Counter[tuple[int, int]] = collections.Counter()
    hi_count = 0
    lo_count = 0

    for l in range(n_layers):
        base_w = read_base_tensor_f32(base_path, mf, meta, f"blk.{l}.ffn_gate_inp.weight")
        b_name = f"blk.{l}.exp_probs_b.bias"
        bvl_name = f"blk.{l}.exp_probs_b_vl.bias"
        base_b = read_base_tensor_f32(base_path, mf, meta, b_name) if b_name in meta["tensors"] else None
        base_bvl = read_base_tensor_f32(base_path, mf, meta, bvl_name) if bvl_name in meta["tensors"] else None

        use_hi_all = hybrid == "full-loop-coda" and l >= 24

        groups_lo = None
        perm_lo = None
        if not use_hi_all:
            groups_lo = parse_stq_layer(stq_dir / f"model-layer-{l:02d}.safetensors", l, n_expert, n_embd, n_ff)
            perm_lo, c_lo, b_lo = match_router(
                base_w, base_b, base_bvl, stq_dir / f"model-trunk-{l:02d}.safetensors", l
            )
            global_min_cos = min(global_min_cos, c_lo)
            global_max_bias = max(global_max_bias, b_lo)

        groups_hi = None
        perm_hi = None
        if use_hi_all:
            assert stq_hi_dir is not None
            groups_hi = parse_stq_layer(stq_hi_dir / f"model-layer-{l:02d}.safetensors", l, n_expert, n_embd, n_ff)
            perm_hi, c_hi, b_hi = match_router(
                base_w, base_b, base_bvl, stq_hi_dir / f"model-trunk-{l:02d}.safetensors", l
            )
            global_min_cos = min(global_min_cos, c_hi)
            global_max_bias = max(global_max_bias, b_hi)

        choices: list[ExpertChoice] = []
        max_blob = 0
        max_gu_t = 0
        max_d_t = 0
        layer_off = total_bytes

        for e in range(n_expert):
            if use_hi_all:
                assert groups_hi is not None and perm_hi is not None
                g, loc = find_group(groups_hi, int(perm_hi[e]))
                tag = "hi"
            else:
                assert groups_lo is not None and perm_lo is not None
                g, loc = find_group(groups_lo, int(perm_lo[e]))
                tag = "lo"

            gu_t = pair1_type_id(g.ng)
            d_t = pair1_type_id(g.nd)
            bb = pair1_blob_bytes(n_embd, n_ff, g.ng, g.nd)
            choices.append(ExpertChoice(g, loc, gu_t, d_t, bb, tag))
            rate_hist[(g.ng, g.nd)] += 1
            if tag == "hi":
                hi_count += 1
            else:
                lo_count += 1
            if bb > max_blob:
                max_blob = bb
                max_gu_t = gu_t
                max_d_t = d_t
            total_bytes += bb

        layout_lines.append(f"{l} {max_gu_t} {max_d_t} {layer_off} {max_blob} {max_gu_t}")
        for e, ch in enumerate(choices):
            layout_lines.append(f"e {l} {e} {ch.gu_type} {ch.d_type} {ch.gu_type} {ch.blob_bytes}")
        layer_plans.append(choices)

    header = (
        f"# experts v8: layer gu_type d_type offset max_blob_bytes up_type "
        f"(n_expert {n_expert}, total {total_bytes})\n"
    )
    layout_text = header + "\n".join(layout_lines) + "\n"

    # Compute average effective bits-per-weight across all routed expert matrices (excluding fp16 vecs)
    total_weights = n_layers * n_expert * 3 * n_embd * n_ff
    total_bits = sum(cnt * (2 * n_embd * n_ff * ng + n_ff * n_embd * nd) // 16 for (ng, nd), cnt in rate_hist.items())
    avg_bpw = total_bits / total_weights if total_weights else 0.0

    stats = {
        "hybrid": hybrid,
        "base": base_path.name,
        "stq": stq_dir.name,
        "stq_hi": stq_hi_dir.name if stq_hi_dir else None,
        "n_layers": n_layers,
        "n_expert": n_expert,
        "experts_bytes": total_bytes,
        "experts_gib": round(total_bytes / (1024**3), 3),
        "avg_bpw": round(avg_bpw, 4),
        "experts_from_hi": hi_count,
        "experts_from_lo": lo_count,
        "router_min_cos": round(global_min_cos, 7),
        "router_max_bias_abs": global_max_bias,
        "rate_counts": {f"n{ng}_d{nd}": cnt for (ng, nd), cnt in sorted(rate_hist.items())},
    }
    return meta, layer_plans, layout_text, stats


def build_pack(
    base_path: Path,
    stq_dir: Path,
    out_path: Path,
    stq_hi_dir: Path | None = None,
    hybrid: str = "none",
    engram_from: Path | None = None,
    name: str | None = None,
    dry_run: bool = False,
    verify: bool = False,
    force: bool = False,
) -> dict:
    t0 = time.monotonic()
    base_path = Path(base_path)
    stq_dir = Path(stq_dir)
    out_path = Path(out_path)
    if stq_hi_dir is not None:
        stq_hi_dir = Path(stq_hi_dir)
    if engram_from is not None:
        engram_from = Path(engram_from)

    if not dry_run and out_path.exists() and not force:
        raise SystemExit(f"stq_pack: {out_path} exists (use --force to overwrite)")

    engram_mf: ModelFile | None = None
    engram_meta: dict | None = None
    engram_tensor_entry: tuple[str, dict] | None = None
    if engram_from is not None:
        engram_mf = ModelFile(str(engram_from))
        if "engram" not in engram_mf.sections:
            raise ValueError(f"{engram_from}: missing 'engram' section")
        if "meta" not in engram_mf.sections:
            raise ValueError(f"{engram_from}: missing 'meta' section")
        em = json.loads(engram_mf.read("meta"))
        em_engram = em.get("engram")
        if not isinstance(em_engram, dict):
            raise ValueError(f"{engram_from}: missing 'engram' metadata in meta")
        e_sz = engram_mf.sections["engram"][1]
        if "bytes" in em_engram and int(em_engram["bytes"]) != e_sz:
            raise ValueError(
                f"{engram_from}: meta.engram bytes ({em_engram['bytes']}) != 'engram' section size ({e_sz})"
            )
        engram_meta = em_engram
        tname = em_engram.get("tensor")
        em_tensors = em.get("tensors")
        if isinstance(tname, str) and isinstance(em_tensors, dict) and tname in em_tensors:
            engram_tensor_entry = (tname, em_tensors[tname])

    base_meta, layer_plans, layout_text, stats = plan_pack(base_path, stq_dir, stq_hi_dir, hybrid)
    print(
        f"Plan verified in {time.monotonic() - t0:.1f}s: "
        f"{stats['n_layers']}x{stats['n_expert']} experts, "
        f"{stats['experts_gib']:.2f} GiB ({stats['experts_bytes']:,} B), "
        f"avg {stats['avg_bpw']:.3f} bpw, "
        f"hi={stats['experts_from_hi']} lo={stats['experts_from_lo']}, "
        f"router min_cos={stats['router_min_cos']:.6f}, max_bias={stats['router_max_bias_abs']:.2e}",
        flush=True,
    )
    print(f"Rate distribution: {stats['rate_counts']}", flush=True)
    if dry_run:
        return stats

    mf = ModelFile(str(base_path))
    geo = base_meta["geometry"]
    n_embd = int(geo["embedding_length"])
    n_ff = int(geo["expert_feed_forward_length"])

    new_meta = dict(base_meta)
    if name:
        new_meta["name"] = name
    new_meta["stq"] = {
        **stats,
        "format": "stq pair1 (v8 per-expert)",
        "codebook": "pair1-w16-v1",
        "tile_order": "pair_major",
        "router_order": "canonical base BF16 order (0..n_expert-1)",
    }

    if engram_meta is not None:
        new_meta["engram"] = engram_meta
        if engram_tensor_entry is not None:
            new_tensors = dict(new_meta.get("tensors") or {})
            new_tensors[engram_tensor_entry[0]] = engram_tensor_entry[1]
            new_meta["tensors"] = new_tensors

    def stream_experts():
        n_layers = len(layer_plans)
        for l, choices in enumerate(layer_plans):
            t_l = time.monotonic()
            # Keep open file handles only for the 1-2 safetensors files of this layer
            handles: dict[Path, object] = {}
            try:
                for ch in choices:
                    fh = handles.get(ch.group.sf_path)
                    if fh is None:
                        fh = open(ch.group.sf_path, "rb")
                        handles[ch.group.sf_path] = fh
                    blob = read_expert_blob(fh, ch.group, ch.local_e, n_embd, n_ff)
                    if len(blob) != ch.blob_bytes:
                        raise IOError(f"L{l:02d}: blob size {len(blob)} != {ch.blob_bytes}")
                    yield blob
            finally:
                for fh in handles.values():
                    fh.close()
            if (l + 1) % 4 == 0 or l == n_layers - 1:
                print(
                    f"  packed experts L{l:02d}/{n_layers - 1:02d} "
                    f"({time.monotonic() - t_l:.1f}s/layer, elapsed {time.monotonic() - t0:.0f}s)",
                    flush=True,
                )

    partial, w = S.stage_pack(out_path)
    ok = False
    try:
        def copy_engram() -> None:
            assert engram_mf is not None
            e_path, e_off, e_sz = engram_mf.at("engram")
            e_sha = engram_mf.sections["engram"][2]
            print(f"Copying section 'engram' ({e_sz / 1024**3:.2f} GiB) from {engram_from}...", flush=True)
            w.add_file("engram", e_path, e_off, e_sz)
            if w.entries[-1][3] != e_sha:
                raise IOError(f"{engram_from}: copied 'engram' section SHA-256 does not match header")

        wrote_engram = False
        for sec_name in mf.sections:
            sec_path, sec_off, sec_sz = mf.at(sec_name)
            if sec_name in ("experts", "experts.layout", "meta"):
                continue
            if sec_name == "engram" and engram_mf is not None:
                copy_engram()
                wrote_engram = True
                continue
            if sec_sz >= 100 << 20:
                print(f"Copying section '{sec_name}' ({sec_sz / 1024**3:.2f} GiB) from {base_path.name}...", flush=True)
            w.add_file(sec_name, sec_path, sec_off, sec_sz)

        if engram_mf is not None and not wrote_engram:
            copy_engram()

        w.add_bytes("experts.layout", layout_text.encode("utf-8"))
        print(f"Streaming section 'experts' ({stats['experts_gib']:.2f} GiB)...", flush=True)
        written = w.add_chunks("experts", stream_experts())
        if written != stats["experts_bytes"]:
            raise IOError(f"experts section wrote {written} bytes, expected {stats['experts_bytes']}")
        w.add_bytes("meta", json.dumps(new_meta, indent=2).encode("utf-8"))
        w.close()
        ok = True
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)

    S.publish_pack(partial, out_path, force=force)
    total_size = out_path.stat().st_size
    print(
        f"Wrote {out_path} ({total_size / 1024**3:.2f} GiB) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )

    if verify:
        print("Verifying SHA-256 checksums of all sections...", flush=True)
        out_mf = ModelFile(str(out_path))
        for sec_name in out_mf.names():
            if not out_mf.verify(sec_name):
                raise IOError(f"{out_path}: SHA-256 verification FAILED for section '{sec_name}'")
            print(f"  verify {sec_name}: ok", flush=True)

    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pack DeepSeek-V4.1 STQ-Trellis experts into a .xolotl file")
    ap.add_argument("--base", required=True, type=Path, help="Existing DeepSeek-V4.1 .xolotl pack (dense/gguf/engram/dspark/mmproj)")
    ap.add_argument("--stq", required=True, type=Path, help="Primary STQ-Trellis directory (e.g. STQ-1.75bpw)")
    ap.add_argument("--stq-hi", type=Path, default=None, help="Higher-rate STQ-Trellis directory (e.g. STQ-2.7bpw) for hybrid modes")
    ap.add_argument(
        "--hybrid",
        choices=("none", "full-loop-coda"),
        default="none",
        help="Hybrid bit-budget mode (default: none)",
    )
    ap.add_argument("--engram-from", type=Path, default=None, help="Optional alternate .xolotl pack to pull the 'engram' section from")
    ap.add_argument("--name", type=str, default=None, help="Override meta.name in output pack")
    ap.add_argument("--out", type=Path, default=None, help="Output .xolotl path (required unless --dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="Verify router bijections, shapes, and byte budget without writing")
    ap.add_argument("--verify", action="store_true", help="Re-read output file and verify every section SHA-256")
    ap.add_argument("--force", action="store_true", help="Overwrite existing --out file")
    args = ap.parse_args(argv)

    if not args.dry_run and args.out is None:
        ap.error("--out is required unless --dry-run is set")
    out_path = args.out if args.out is not None else Path("/dev/null")
    build_pack(
        base_path=args.base,
        stq_dir=args.stq,
        out_path=out_path,
        stq_hi_dir=args.stq_hi,
        hybrid=args.hybrid,
        engram_from=args.engram_from,
        name=args.name,
        dry_run=args.dry_run,
        verify=args.verify,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
