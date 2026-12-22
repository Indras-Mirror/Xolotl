"""An inkling2 pack (Inkling 2 Mini) from an inkling2_loop GGUF (`general.architecture = inkling2_loop`): BF16, F16,
Q8_0, or a mixed-type quantization such as ISTA-DASLab's GSQ-RCO builds (IQ/Q2_0 experts, K-quant attention), for
tools/convert/convert.py.

  experts             routed experts per layer, [gate | up | down] (llama.cpp's fused gate_up is gate rows, then up rows):
                        BF16/F16 source:   NVFP4 (type 40) blocks + FP32 scale tail {s_gate, s_up, s_down, 0}
                        quantized source:  the GGUF's blocks as stored, each layer in its own gate_up and down types
                                           (STORED_GATE_UP_TYPES / STORED_DOWN_TYPES), no scale tail
  experts.layout      one `layer gu_type d_type offset blob_bytes` line per layer
  gguf                all other tensors in Xolotl's inkling2 names:
                        attention projections -> Q8_0 (passthrough if Q8_0, else ggml reference rounding of the
                                                 BF16/F16 values or of the dequantized K-quant/IQ4_XS values)
                        token_embd, output    -> BF16 (dequantized if quantized; trimmed to vocab_size_unpadded)
                        loop_*_ctrl_*         -> BF16 (rounded from F32/F16 if needed)
                        norms, convs, clips, router, bias, queries -> F32
  vision/mmproj       copied from --mmproj or --sections-from if supplied
  tokenizer/*, meta   extracted from the source GGUF

Needs numpy.
"""
from __future__ import annotations

import json
import multiprocessing
import pathlib
import re
import sys
import tempfile
import time

import numpy as np

import checkpoint as C
import hy4flash_bf16 as H
import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gguf_rows import (  # noqa: E402
    DEQUANT_TYPES, FLOAT_TYPES, expert_stored_job as _expert_stored_job, f32_to_bf16 as _f32_to_bf16,
    read_f32 as _read_f32, row_bytes as _row_bytes,
)
from gguf_reader import BLOCK_GEOMETRY, GGUFFile, TensorInfo  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile, TENSOR_ALIGN, Stream  # noqa: E402

ARCH = "inkling2"
TYPE_ID = {"F32": 0, "Q8_0": 8, "BF16": 30, "NVFP4": 40}
Q8_0 = 8
NVFP4 = 40
EXPERTS_PER_JOB = 16
# Expert encodings copied as stored: the engine's native expert kernels (CUDA kernels::native_expert_layout and the CPU
# cpu::native_fmt) read them in place, gate/up and down each in its own type. Not Q2_0 gate/up: the CPU's Q2_0 gate/up
# rows (kernels/cpu/pool.cpp native_gu_range) have no softcapped SwiGLU. Down rows are 1152 wide: 32- or 64-value blocks.
STORED_GATE_UP_TYPES = frozenset({"Q8_0", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"})
STORED_DOWN_TYPES = frozenset({"Q8_0", "Q2_0", "IQ4_NL"})

# Attention projection suffixes (after `blk.N.`) that the inkling2 engine requires in Q8_0.
Q8_SUFFIXES = frozenset({
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_rel.weight",
    "attn_gate.weight",
    "attn_sink.weight",
    "attn_output.weight",
    "attn_k_conv_proj.weight",
    "attn_v_conv_proj.weight",
})

# GGUF tensor name rewrites (suffix after `blk.N.`).
RENAME_SUFFIX = {
    "attn_sink_proj.weight": "attn_sink.weight",
}

CTRL_RE = re.compile(r"^loop_(q|k|v|ffn)_ctrl_(down|gain|forget)\.weight$")
EXPERT_RE = re.compile(r"^blk\.(\d+)\.(ffn_gate_up_exps|ffn_down_exps)\.weight$")
# NVFP4 expert tensors carry one FP32 scale per expert in a tensor beside them; the pack folds it into the blob's tail
EXPERT_SCALE_RE = re.compile(r"^blk\.(\d+)\.(ffn_gate_up_exps|ffn_down_exps)\.scale$")


def _read_bf16_bytes(path: str, offset: int, nbytes: int, type_name: str) -> bytes:
    if type_name == "BF16":
        return bytes(H.pread(path, offset, nbytes))
    if type_name == "Q8_0":
        # unsloth's UD GGUFs store a Q8_0 head and embedding; one row is whole 32-value blocks, so a row-count
        # trim keeps the blocks aligned
        raw = np.frombuffer(bytes(H.pread(path, offset, nbytes)), dtype=np.uint8)
        return _f32_to_bf16(S.q8_0_values(raw)).tobytes()
    # whole blocks at a time (a block dequantizes on its own), so a quantized output head never sits in RAM as F32
    step = BLOCK_GEOMETRY[type_name][1] * ((64 << 20) // BLOCK_GEOMETRY[type_name][1])
    return b"".join(_f32_to_bf16(_read_f32(path, offset + o, min(step, nbytes - o), type_name)).tobytes()
                    for o in range(0, nbytes, step))


def _expert_nvfp4_job(args):
    """Quantize experts [e0, e1) of one layer from stacked BF16/F16 [gate; up] and down to NVFP4."""
    gu_path, gu_off, gu_type, dn_path, dn_off, dn_type, inter, hidden, e0, e1 = args
    eb_bps = 2  # BF16 or F16
    gu_eb = 2 * inter * hidden * eb_bps
    dn_eb = hidden * inter * eb_bps
    out = []
    for e in range(e0, e1):
        gu = _read_f32(gu_path, gu_off + e * gu_eb, gu_eb, gu_type).reshape(2 * inter, hidden)
        dn = _read_f32(dn_path, dn_off + e * dn_eb, dn_eb, dn_type).reshape(hidden, inter)
        gate, up = gu[:inter], gu[inter:]
        tail = []
        for mat, ty in ((gate, gu_type), (up, gu_type), (dn, dn_type)):
            if not np.isfinite(mat).all():
                return f"expert {e}: a non-finite value"
            gs = H.Q.fp4q_global(float(np.abs(mat).max()))
            if ty == "BF16":
                codes, sc = H.Q.fp4q_bf16((mat.view(np.uint32) >> 16).astype("<u2"), mat, gs)
            else:
                codes, sc = H.Q.fp4q_rows(mat, gs)
            out.append(C.nvfp4_rows(codes, sc).tobytes())
            tail.append(gs)
        out.append(np.array(tail + [0.0], dtype="<f4").tobytes())
    return b"".join(out)


def _expert_nvfp4_passthrough_job(args):
    """Copy NVFP4 experts [e0, e1) of one layer as [gate | up | down | FP32 tail] blobs, tail from the scale tensor."""
    gu_path, gu_off, dn_path, dn_off, gu_scale, dn_scale, inter, hidden, e0, e1 = args
    gu_eb = 2 * inter * S.nvfp4_row_bytes(hidden)
    dn_eb = hidden * S.nvfp4_row_bytes(inter)
    out = []
    for e in range(e0, e1):
        out.append(bytes(H.pread(gu_path, gu_off + e * gu_eb, gu_eb)))
        out.append(bytes(H.pread(dn_path, dn_off + e * dn_eb, dn_eb)))
        out.append(np.array([gu_scale[e], gu_scale[e], dn_scale[e], 0.0], dtype="<f4").tobytes())
    return b"".join(out)


def _scalar(val):
    if isinstance(val, list):
        if not val:
            raise S.ConvertError("empty per-layer metadata array")
        if len(set(val)) != 1:
            raise S.ConvertError(f"varying per-layer metadata {val[:4]}... is not supported")
        return val[0]
    return val


def _map_kv(src_kv: dict, name: str, expert_type: int) -> dict:
    """Translate `inkling2_loop.*` GGUF metadata to Xolotl's `inkling2.*` metadata."""
    src_arch = src_kv.get("general.architecture", "inkling2_loop")
    P = src_arch + "."
    A = ARCH + "."

    def req(key: str):
        if P + key not in src_kv:
            raise S.ConvertError(f"missing GGUF metadata key {P + key}")
        return src_kv[P + key]

    n_layers = int(req("block_count"))
    n_head = int(_scalar(req("attention.head_count")))
    n_head_kv = int(_scalar(req("attention.head_count_kv")))
    head_dim = int(req("attention.key_length"))
    if P + "attention.key_length_swa" in src_kv and int(src_kv[P + "attention.key_length_swa"]) != head_dim:
        raise S.ConvertError("sliding-window key_length differs from full key_length")
    rel_extent = int(req("attention.relative_extent"))
    swa_window = int(req("attention.sliding_window"))
    if rel_extent != swa_window:
        raise S.ConvertError("attention.relative_extent differs from attention.sliding_window")

    gate_cap = float(src_kv.get(P + "activation.situ_beta", src_kv.get(P + "expert_gate_softcap", 4.0)))
    up_cap = float(src_kv.get(P + "activation.situ_linear_beta", src_kv.get(P + "expert_up_softcap", 25.0)))

    kv: dict = {
        "general.architecture": ARCH,
        "general.type": "model",
        "general.name": name,
        "general.file_type": expert_type,
        "general.quantization_version": 2,
    }
    for k in ("general.sampling.temp", "general.license", "general.license.link"):
        if k in src_kv:
            kv[k] = src_kv[k]

    kv.update({
        A + "block_count": n_layers,
        A + "context_length": int(req("context_length")),
        A + "embedding_length": int(req("embedding_length")),
        A + "vocab_size": int(req("vocab_size")),
        A + "attention.head_count": n_head,
        A + "attention.head_count_kv": n_head_kv,
        A + "attention.key_length": head_dim,
        A + "attention.layer_norm_rms_epsilon": C.f32(req("attention.layer_norm_rms_epsilon")),
        A + "attention.sliding_window": swa_window,
        A + "attention.sliding_window_pattern": [bool(x) for x in req("attention.sliding_window_pattern")],
        A + "attention.relative_length": int(req("attention.relative_length")),
        A + "attention.relative_extent": rel_extent,
        A + "attention.qk_clip": C.f32(req("attention.qk_clip")),
        A + "attention.relative_clip": C.f32(req("attention.relative_clip")),
        A + "attention.log_scale_floor": int(req("attention.log_scale_floor")),
        A + "attention.log_scale_alpha": C.f32(req("attention.log_scale_alpha")),
        A + "shortconv.l_cache": int(req("shortconv.l_cache")),
        A + "attn_res.block_size": int(req("attn_res.block_size")),
        A + "expert_count": int(req("expert_count")),
        A + "expert_used_count": int(req("expert_used_count")),
        A + "expert_feed_forward_length": int(req("expert_feed_forward_length")),
        A + "expert_weights_scale": C.f32(req("expert_weights_scale")),
        A + "expert_gate_softcap": C.f32(gate_cap),
        A + "expert_up_softcap": C.f32(up_cap),
        A + "final_logit_softcapping": C.f32(req("final_logit_softcapping")),
        A + "loop.start": int(req("loop.start")),
        A + "loop.end": int(req("loop.end")),
        A + "loop.count": int(req("loop.count")),
        A + "loop.gate_rank": int(req("loop.gate_rank")),
        A + "image_token_id": int(src_kv.get(P + "image_token_id", 200054)),
    })

    # Copy tokenizer.* keys from source GGUF; normalize llama.cpp's GPT4O pre-tokenizer to Xolotl's `inkling2`.
    for k, v in src_kv.items():
        if k.startswith("tokenizer."):
            kv[k] = v
    pre = kv.get("tokenizer.ggml.pre")
    if pre not in (None, "", ARCH, "gpt-4o"):
        raise S.ConvertError(f"unsupported tokenizer.ggml.pre {pre!r} for inkling2 (expected 'inkling2' or 'gpt-4o')")
    kv["tokenizer.ggml.pre"] = ARCH
    return kv


def _dst_name(src_name: str) -> str:
    m = re.match(r"^(blk\.\d+\.)(.+)$", src_name)
    if not m:
        return src_name
    prefix, suffix = m.group(1), m.group(2)
    return prefix + RENAME_SUFFIX.get(suffix, suffix)


def _target_form(dst_name: str, src_type: str, compat_bf16: bool = False) -> str:
    """Target tensor format inside the pack's `gguf` section."""
    if dst_name in ("token_embd.weight", "output.weight"):
        if src_type == "Q8_0" and not compat_bf16:
            raise S.ConvertError(f"{dst_name} is Q8_0; inkling2 requires BF16/F16/F32 embeddings/head "
                                 f"(pass --compat-bf16 to dequantize a Q8_0 head and embedding to BF16)")
        if src_type not in FLOAT_TYPES and src_type not in DEQUANT_TYPES:
            raise S.ConvertError(f"{dst_name} is {src_type}; inkling2 GGUF conversion supports BF16/F16/F32 or "
                                 f"{'/'.join(sorted(DEQUANT_TYPES))} embeddings/head (rounded to BF16)")
        return "BF16"
    suffix = re.sub(r"^blk\.\d+\.", "", dst_name)
    if suffix in Q8_SUFFIXES:
        if src_type not in FLOAT_TYPES and src_type not in DEQUANT_TYPES:
            raise S.ConvertError(
                f"{dst_name} is {src_type}; inkling2 dense projections are rounded to Q8_0 from BF16/F16/F32 or "
                f"{'/'.join(sorted(DEQUANT_TYPES))}")
        return "Q8_0"
    if CTRL_RE.match(suffix):
        if src_type not in ("BF16", "F16", "F32"):
            raise S.ConvertError(f"{dst_name} is {src_type}; inkling2 loop controllers require BF16/F16/F32")
        return "BF16"
    if src_type not in ("F32", "BF16", "F16"):
        raise S.ConvertError(f"{dst_name} is {src_type}; expected F32/BF16/F16")
    return "F32"


def build(a, Job, source_paths, export_tokenizer, fingerprint, die) -> None:
    if getattr(a, "dry_run", False):
        die("--dry-run is not supported for inkling2 GGUF conversions")
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        paths = source_paths(a.gguf)
    except S.ConvertError as e:
        die(str(e))

    shards = [GGUFFile(p) for p in paths]
    src_kv = shards[0].metadata
    src_arch = src_kv.get("general.architecture", "")
    if src_arch not in ("inkling2_loop", "inkling2"):
        die(f"{paths[0].name}: expected architecture inkling2_loop, got {src_arch!r}")

    name = a.name or src_kv.get("general.name") or paths[0].stem
    P = src_arch + "."
    n_layers = int(src_kv[P + "block_count"])
    n_expert = int(src_kv[P + "expert_count"])
    hidden = int(src_kv[P + "embedding_length"])
    inter = int(src_kv[P + "expert_feed_forward_length"])
    unpadded_vocab = int(src_kv.get(P + "vocab_size_unpadded", src_kv[P + "vocab_size"]))

    # Index all tensors across shards
    experts_gu: dict[int, tuple[str, TensorInfo, int]] = {}
    experts_dn: dict[int, tuple[str, TensorInfo, int]] = {}
    expert_gu_scale: dict[int, tuple[str, TensorInfo, int]] = {}
    expert_dn_scale: dict[int, tuple[str, TensorInfo, int]] = {}
    gguf_items: list[tuple[str, str, TensorInfo, int, str]] = []  # (dst_name, path, ti, file_off, dst_form)

    for sh in shards:
        pstr = str(sh.path)
        for ti in sh.tensors:
            foff = sh.data_start + ti.offset
            sm = EXPERT_SCALE_RE.match(ti.name)
            if sm:
                layer, kind = int(sm.group(1)), sm.group(2)
                (expert_gu_scale if kind == "ffn_gate_up_exps" else expert_dn_scale)[layer] = (pstr, ti, foff)
                continue
            em = EXPERT_RE.match(ti.name)
            if em:
                layer, kind = int(em.group(1)), em.group(2)
                if kind == "ffn_gate_up_exps":
                    experts_gu[layer] = (pstr, ti, foff)
                else:
                    experts_dn[layer] = (pstr, ti, foff)
                continue
            dname = _dst_name(ti.name)
            try:
                form = _target_form(dname, ti.type_name, getattr(a, "compat_bf16", False))
            except S.ConvertError as e:
                die(str(e))
            gguf_items.append((dname, pstr, ti, foff, form))

    # Validate expert layers & determine target expert type
    if len(experts_gu) != n_layers or len(experts_dn) != n_layers:
        die(f"expected {n_layers} expert layers, found {len(experts_gu)} gate_up and {len(experts_dn)} down")
    # The expert type is per layer, not per file: the UD GGUFs upsize a few layers (Q8_0 in UD-Q4_K_XL, BF16 in
    # UD-Q8_K_XL) and keep NVFP4 for the rest, while ISTA GSQ-RCO files mix stored IQ/Q2_0 layers with K-quant dense
    # weights. NVFP4 layers are copied whole (their scale tensor becomes the blob's FP32 tail), Q8_0 and the other
    # stored types are copied as stored, and BF16/F16 layers are quantized to NVFP4.
    nvfp4_blob = (2 * inter * S.nvfp4_row_bytes(hidden)
                  + hidden * S.nvfp4_row_bytes(inter)
                  + S.NVFP4_TAIL)
    layer_types: list[tuple[str, str, int, int, int, int, str]] = []
    for l in range(n_layers):
        gt = experts_gu[l][1].type_name
        dt = experts_dn[l][1].type_name
        if gt in ("BF16", "F16") or dt in ("BF16", "F16"):
            if gt != dt or gt not in ("BF16", "F16"):
                die(f"layer {l}: gate_up is {gt} and down is {dt}; a BF16/F16 layer needs one type for its blob")
            try:
                gu_eb = 2 * inter * _row_bytes(gt, hidden)
                dn_eb = hidden * _row_bytes(dt, inter)
            except S.ConvertError as e:
                die(f"layer {l} experts: {e}")
            for kind, (_, ti, _), eb in (("gate_up", experts_gu[l], gu_eb), ("down", experts_dn[l], dn_eb)):
                if ti.expected_bytes() != n_expert * eb:
                    die(f"layer {l} {kind} experts: {ti.expected_bytes()} bytes, expected {n_expert} x {eb}")
            layer_types.append((gt, dt, NVFP4, NVFP4, 0, 0, "quant"))
        elif gt == "NVFP4" or dt == "NVFP4":
            if gt != "NVFP4" or dt != "NVFP4":
                die(f"layer {l}: gate_up is {gt} and down is {dt}; an NVFP4 layer needs both in NVFP4")
            for tbl, kind in ((expert_gu_scale, "ffn_gate_up_exps"), (expert_dn_scale, "ffn_down_exps")):
                if l not in tbl or tuple(tbl[l][1].shape) != (n_expert,):
                    die(f"blk.{l}.{kind}.scale is missing: an NVFP4 layer needs one FP32 scale per expert")
            layer_types.append((gt, dt, NVFP4, NVFP4, 0, 0, "nvfp4"))
        elif gt == "Q8_0" and dt == "Q8_0":
            gu_eb = 2 * inter * _row_bytes(gt, hidden)
            dn_eb = hidden * _row_bytes(dt, inter)
            for kind, (_, ti, _), eb in (("gate_up", experts_gu[l], gu_eb), ("down", experts_dn[l], dn_eb)):
                if ti.expected_bytes() != n_expert * eb:
                    die(f"layer {l} {kind} experts: {ti.expected_bytes()} bytes, expected {n_expert} x {eb}")
            layer_types.append((gt, dt, Q8_0, Q8_0, gu_eb, dn_eb, "stored"))
        else:
            for kind, t, allowed in (("gate_up", gt, STORED_GATE_UP_TYPES), ("down", dt, STORED_DOWN_TYPES)):
                if t not in allowed:
                    if l == 0 and kind == "gate_up" and t not in STORED_GATE_UP_TYPES:
                        die(f"blk.0.ffn_gate_up_exps.weight is {t}; inkling2 GGUF conversion supports BF16, F16, "
                            f"Q8_0 and NVFP4; supports BF16, F16 (rounded to NVFP4) and "
                            f"{', '.join(sorted(STORED_GATE_UP_TYPES - {'Q8_0'}))} (as stored)")
                    die(f"layer {l} {kind} experts are {t}; quantized inkling2 {kind} experts must be one of "
                        f"{', '.join(sorted(allowed))}")
            try:
                gu_eb = 2 * inter * _row_bytes(gt, hidden)
                dn_eb = hidden * _row_bytes(dt, inter)
            except S.ConvertError as e:
                die(f"layer {l} experts: {e}")
            for kind, (_, ti, _), eb in (("gate_up", experts_gu[l], gu_eb), ("down", experts_dn[l], dn_eb)):
                if ti.expected_bytes() != n_expert * eb:
                    die(f"layer {l} {kind} experts: {ti.expected_bytes()} bytes, expected {n_expert} x {eb}")
            layer_types.append((gt, dt, experts_gu[l][1].type_id, experts_dn[l][1].type_id, gu_eb, dn_eb, "stored"))
    # meta wants one number; the layout below is what the engine reads per layer
    expert_type = NVFP4 if any(out_gt == NVFP4 for _, _, out_gt, _, _, _, _ in layer_types) else experts_gu[0][1].type_id

    try:
        kv = _map_kv(src_kv, name, expert_type)
    except S.ConvertError as e:
        die(str(e))
    base = ModelFile(a.sections_from, one_file=True) if a.sections_from else None
    mmproj = pathlib.Path(a.mmproj) if a.mmproj else None
    if mmproj and not mmproj.is_file():
        die(f"missing --mmproj: {mmproj}")

    t0 = time.monotonic()
    workers = max(1, a.workers)

    with tempfile.TemporaryDirectory(prefix="xolotl_ink_gguf_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        import tokenizer
        tokenizer.extract_metadata(kv, tmp_dir)
        tok_files = sorted(p for p in (tmp_dir / "tokenizer").iterdir() if p.is_file())

        partial, mw = S.stage_pack(out)
        try:
            job = Job(mw)
            for p in tok_files:
                job.file(f"tokenizer/{p.name}", p)

            # 1. experts + experts.layout
            layout_lines = []
            offset = 0
            for l in range(n_layers):
                _, _, out_gt, out_dt, gu_eb, dn_eb, mode = layer_types[l]
                if mode in ("quant", "nvfp4"):
                    layout_lines.append((l, NVFP4, NVFP4, offset, nvfp4_blob))
                    offset += n_expert * nvfp4_blob
                else:
                    layout_lines.append((l, out_gt, out_dt, offset, gu_eb + dn_eb))
                    offset += n_expert * (gu_eb + dn_eb)
            total_exp_bytes = offset

            def _scales(tbl, l):
                path, _, off = tbl[l]
                return np.frombuffer(bytes(H.pread(path, off, n_expert * 4)), dtype="<f4")

            def expert_chunks():
                with multiprocessing.Pool(workers) as pool:
                    for l in range(n_layers):
                        src_gt, src_dt, _, _, gu_eb, dn_eb, mode = layer_types[l]
                        gu_p, _, gu_off = experts_gu[l]
                        dn_p, _, dn_off = experts_dn[l]
                        tasks = []
                        if mode == "nvfp4":
                            gu_sc, dn_sc = _scales(expert_gu_scale, l), _scales(expert_dn_scale, l)
                            fn = _expert_nvfp4_passthrough_job
                            for e0 in range(0, n_expert, EXPERTS_PER_JOB):
                                e1 = min(e0 + EXPERTS_PER_JOB, n_expert)
                                tasks.append((gu_p, gu_off, dn_p, dn_off, gu_sc, dn_sc, inter, hidden, e0, e1))
                        elif mode == "quant":
                            fn = _expert_nvfp4_job
                            for e0 in range(0, n_expert, EXPERTS_PER_JOB):
                                e1 = min(e0 + EXPERTS_PER_JOB, n_expert)
                                tasks.append((gu_p, gu_off, src_gt, dn_p, dn_off, src_dt, inter, hidden, e0, e1))
                        else:
                            fn = _expert_stored_job
                            for e0 in range(0, n_expert, EXPERTS_PER_JOB):
                                e1 = min(e0 + EXPERTS_PER_JOB, n_expert)
                                tasks.append((gu_p, gu_off, gu_eb, dn_p, dn_off, dn_eb, e0, e1))
                        for chunk in pool.imap(fn, tasks):
                            if isinstance(chunk, str):
                                die(f"layer {l}: {chunk}")
                            yield chunk

            job.chunks("experts", expert_chunks(), total_exp_bytes)

            if any(out_gt == NVFP4 for _, _, out_gt, _, _, _, _ in layer_types):
                layout_txt = S.nvfp4_layout_text(n_expert, total_exp_bytes, layout_lines)
            else:
                hdr = f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {n_expert}, total {total_exp_bytes})\n"
                layout_txt = (hdr + "".join(
                    f"{l} {gt} {dt} {off} {nb}\n" for l, gt, dt, off, nb in layout_lines
                )).encode("utf-8")
            job.bytes("experts.layout", layout_txt)

            # 2. gguf section (all non-expert tensors)
            gguf_entries: dict[str, dict] = {}
            gw = GGUFWriter()
            for k, v in kv.items():
                if isinstance(v, list) and not v:
                    gw.add(k, v, "array:string")
                else:
                    gw.add(k, v)

            prepared: list[tuple[str, list[int], str, bytes]] = []
            for dname, pstr, ti, foff, form in gguf_items:
                shape = list(ti.shape)
                nbytes = ti.expected_bytes()
                if dname in ("token_embd.weight", "output.weight") and len(shape) == 2 and shape[1] > unpadded_vocab:
                    # Trim padded vocab rows (GGUF shape is [cols, rows])
                    cols = shape[0]
                    keep_bytes = unpadded_vocab * _row_bytes(ti.type_name, cols)
                    data = _read_bf16_bytes(pstr, foff, keep_bytes, ti.type_name)
                    shape[1] = unpadded_vocab
                elif form == "Q8_0":
                    if ti.type_name == "Q8_0":
                        data = bytes(H.pread(pstr, foff, nbytes))
                    else:
                        arr = _read_f32(pstr, foff, nbytes, ti.type_name).reshape(-1, shape[0])
                        data = S.q8_0(arr)
                elif form == "BF16":
                    data = _read_bf16_bytes(pstr, foff, nbytes, ti.type_name)
                else:  # F32
                    if dname.endswith(".attn_rel_bias.weight") and len(shape) == 2 and shape[0] < shape[1]:
                        # llama.cpp stores [d_rel, rel_extent]; Xolotl expects [rel_extent, d_rel]
                        arr = _read_f32(pstr, foff, nbytes, ti.type_name).reshape(shape[1], shape[0])
                        data = np.ascontiguousarray(arr.T, dtype="<f4").tobytes()
                        shape = [shape[1], shape[0]]
                    elif ti.type_name == "F32":
                        data = bytes(H.pread(pstr, foff, nbytes))
                    else:
                        data = _read_f32(pstr, foff, nbytes, ti.type_name).tobytes()
                prepared.append((dname, shape, form, data))

            # Write gguf section
            gguf_tmp = tmp_dir / "model.gguf"
            for dname, shape, form, data in prepared:
                gw.add_raw(dname, shape, form, data)
            gw.write(gguf_tmp)
            # Record tensor offsets for meta
            g_out = GGUFFile(gguf_tmp)
            for ti in g_out.tensors:
                gguf_entries[ti.name] = {
                    "type": ti.type_name,
                    "type_id": ti.type_id,
                    "shape": list(ti.shape),
                    "bytes": ti.expected_bytes(),
                    "offset": g_out.data_start + ti.offset,
                }
            job.file("gguf", gguf_tmp)

            # 3. Optional vision/mmproj
            vision_meta = None
            if mmproj:
                job.file("vision/mmproj", mmproj)
                vision_meta = {"projector": "inkling2v", "source": mmproj.name}
            elif base and "vision/mmproj" in base.sections:
                off, sz = base.sections["vision/mmproj"][:2]
                def _copy_mmproj():
                    with open(base.path, "rb") as bf:
                        bf.seek(off)
                        rem = sz
                        while rem > 0:
                            chunk = bf.read(min(rem, 64 << 20))
                            if not chunk:
                                break
                            rem -= len(chunk)
                            yield chunk
                job.chunks("vision/mmproj", _copy_mmproj(), sz)
                bmeta = json.loads(base.read("meta"))
                vision_meta = bmeta.get("vision")

            # 4. meta
            meta = {
                "format": "xolotl",
                "version": 2,
                "name": name,
                "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [fingerprint(p) for p in paths],
                "gguf_kv": kv,
                "tensors": gguf_entries,
                "license": {"name": str(kv.get("general.license", "apache-2.0"))},
            }
            if vision_meta:
                meta["vision"] = vision_meta
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            mw.close()
        except BaseException:
            try:
                mw.f.close()
            finally:
                partial.unlink(missing_ok=True)
            raise

        S.publish_pack(partial, out, a.force)
    print(f"done: {out} ({out.stat().st_size / (1 << 30):.2f} GiB) in {time.monotonic() - t0:.1f} s")
