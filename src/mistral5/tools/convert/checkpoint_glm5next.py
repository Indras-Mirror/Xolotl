"""A GLM-5.3-Flash NVFP4 pack from NVIDIA Model Optimizer's checkpoint (nvidia/GLM-5.3-Flash-NVFP4),
for `tools/convert/convert.py --sections-from BASE.xolotl --checkpoint DIR --out MODEL.xolotl`.

  experts / experts.layout  each routed expert's calibrated NVFP4 gate_proj | up_proj | down_proj rows
                            moved bit for bit into Xolotl's GGML_TYPE_NVFP4 (type 40) blocks with the
                            FP32 tail {s_gate, s_up, s_down, 0} from weight_scale_2 (`checkpoint._expert_job`).
  everything else           tokenizer/*, dense, dense.index, gguf, mtp/*, and vision/* (if present) are
                            copied byte for byte from BASE.xolotl.
"""
from __future__ import annotations

import json
import multiprocessing
import os
import pathlib
import struct
import sys

HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import model_sections as S  # noqa: E402
from checkpoint import _expert_job, bounded_imap  # noqa: E402
from model_file import ModelFile  # noqa: E402

NVFP4 = 40
ROLES = ("gate_proj", "up_proj", "down_proj")
EXPERTS_PER_JOB = 16


def _nvfp4_row_bytes(cols: int) -> int:
    if cols % 64 != 0:
        raise S.ConvertError(f"NVFP4 requires cols divisible by 64, got {cols}")
    return (cols // 64) * 36  # 4 UE4M3 scales + 32 packed E2M1 bytes per 64 values


def _index_safetensors(ck_dir: pathlib.Path, needed_shards: set[str]) -> dict[str, tuple[pathlib.Path, int, str, tuple[int, ...]]]:
    """Read only the JSON header of each needed safetensors shard -> {name: (path, abs_data_offset, dtype, shape)}."""
    out: dict[str, tuple[pathlib.Path, int, str, tuple[int, ...]]] = {}
    for fname in sorted(needed_shards):
        p = ck_dir / fname
        if not p.is_file():
            raise S.ConvertError(f"missing checkpoint shard: {p}")
        with open(p, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
        data_base = 8 + hdr_len
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            off0, _ = info["data_offsets"]
            out[name] = (p, data_base + off0, info["dtype"], tuple(info["shape"]))
    return out


def _layer_entries(
    tmap: dict[str, tuple[pathlib.Path, int, str, tuple[int, ...]]],
    layer: int,
    n_expert: int,
    n_embd: int,
    n_ff: int,
) -> list[list[tuple[tuple[pathlib.Path, int, tuple[int, ...]], tuple[pathlib.Path, int, tuple[int, ...]], tuple[pathlib.Path, int]]]]:
    """Build per-expert entries for `_expert_job` for one sparse layer."""
    entries = []
    shapes = ((n_ff, n_embd), (n_ff, n_embd), (n_embd, n_ff))
    for e in range(n_expert):
        pfx = f"model.language_model.layers.{layer}.mlp.experts.{e}"
        ex = []
        for role, (rows, cols) in zip(ROLES, shapes):
            wk = f"{pfx}.{role}.weight"
            sk = f"{pfx}.{role}.weight_scale"
            tk = f"{pfx}.{role}.weight_scale_2"
            for k in (wk, sk, tk):
                if k not in tmap:
                    raise S.ConvertError(f"missing checkpoint tensor: {k}")
            wp, wo, wdt, wsh = tmap[wk]
            sp, so, sdt, ssh = tmap[sk]
            tp, to, tdt, _ = tmap[tk]
            if wdt != "U8" or wsh != (rows, cols // 2):
                raise S.ConvertError(f"{wk}: expected U8 {(rows, cols // 2)}, got {wdt} {wsh}")
            if sdt != "F8_E4M3" or ssh != (rows, cols // 16):
                raise S.ConvertError(f"{sk}: expected F8_E4M3 {(rows, cols // 16)}, got {sdt} {ssh}")
            if tdt != "F32":
                raise S.ConvertError(f"{tk}: expected F32, got {tdt}")
            ex.append(((wp, wo, wsh), (sp, so, ssh), (tp, to)))
        entries.append(ex)
    return entries


def build(a, Job, source_record) -> None:
    """--sections-from BASE.xolotl --checkpoint DIR, for a glm5next BASE.

    `source_record` is convert.py's own record maker (a file's name, size and fingerprint): every routed expert comes
    from the checkpoint, so its shards join BASE's records in `meta["sources"]`.
    """
    out = pathlib.Path(a.out)
    src = pathlib.Path(a.sections_from)
    ck_dir = pathlib.Path(a.checkpoint)
    if out.exists() and not a.force:
        raise SystemExit(f"convert: {out} exists (use --force to overwrite)")
    if not src.is_file():
        raise SystemExit(f"convert: {src} not found")
    idx_path = ck_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise SystemExit(f"convert: {idx_path} not found")

    base = ModelFile(str(src), one_file=True)
    base_meta = json.loads(base.read("meta"))
    if base_meta.get("arch") != "glm5next":
        raise SystemExit(f"convert: {src} has arch {base_meta.get('arch')!r}, expected 'glm5next'")

    geo = base_meta["geometry"]
    n_blocks = int(geo["block_count"])
    n_mtp = int(geo.get("nextn_predict_layers", 0))
    n_dense = int(geo.get("leading_dense_block_count", 0))
    n_expert = int(geo["expert_count"])
    n_embd = int(geo["embedding_length"])
    n_ff = int(geo["expert_feed_forward_length"])
    sparse_layers = list(range(n_dense, n_blocks - n_mtp))

    weight_map = json.loads(idx_path.read_text())["weight_map"]
    needed_shards: set[str] = set()
    for l in sparse_layers:
        pfx = f"model.language_model.layers.{l}.mlp.experts."
        for k, shard in weight_map.items():
            if k.startswith(pfx):
                needed_shards.add(shard)

    print(f"indexing {len(needed_shards)} checkpoint shards for {len(sparse_layers)} sparse layers x {n_expert} experts ...", flush=True)
    tmap = _index_safetensors(ck_dir, needed_shards)

    blob_bytes = 2 * n_ff * _nvfp4_row_bytes(n_embd) + n_embd * _nvfp4_row_bytes(n_ff) + 16
    layer_bytes = n_expert * blob_bytes
    total_bytes = len(sparse_layers) * layer_bytes

    def expert_jobs():
        for l in sparse_layers:
            entries = _layer_entries(tmap, l, n_expert, n_embd, n_ff)
            for s in range(0, n_expert, EXPERTS_PER_JOB):
                chunk = entries[s:s + EXPERTS_PER_JOB]
                yield (chunk, len(chunk))

    workers = a.workers or min(os.cpu_count() or 4, 16)
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        print(f"writing sections ({workers} workers, NVFP4 experts {total_bytes / (1 << 30):.3f} GiB):", flush=True)
        for name in base.names():
            if name in ("experts", "experts.layout", "meta"):
                continue
            job.file(name, str(src), *base.section(name))

        with multiprocessing.Pool(workers) as pool:
            def expert_chunks():
                for res in bounded_imap(pool, _expert_job, expert_jobs(), workers * 2):
                    if isinstance(res, str):
                        raise S.ConvertError(res)
                    yield res
            job.chunks("experts", expert_chunks())

        if w.entries[-1][2] != total_bytes:
            raise S.ConvertError(f"experts: {w.entries[-1][2]} bytes written, {total_bytes} planned")

        layout_lines = [f"# experts v5: layer gu_type d_type offset blob_bytes (n_expert {n_expert}, total {total_bytes})"]
        for i, l in enumerate(sparse_layers):
            layout_lines.append(f"{l} {NVFP4} {NVFP4} {i * layer_bytes} {blob_bytes}")
        job.bytes("experts.layout", ("\n".join(layout_lines) + "\n").encode())

        meta = dict(base_meta)
        if a.name:
            meta["name"] = a.name
        else:
            meta["name"] = "GLM-5.3-Flash NVFP4"
        # BASE's records say where the copied sections came from; the routed experts came from the checkpoint, so its
        # shards are recorded beside them (convert.py's own --checkpoint path appends its records the same way).
        meta["sources"] = list(base_meta.get("sources", [])) + [source_record(ck_dir / n) for n in sorted(needed_shards)]
        job.bytes("meta", json.dumps(meta, indent=2).encode() + b"\n")
        w.close()
        ok = True
    finally:
        if not ok:
            try:
                w.f.close()
            finally:
                partial.unlink(missing_ok=True)

    S.publish_pack(partial, out, a.force)
    print(f"done: {len(w.entries)} sections, {out.stat().st_size / (1 << 30):.3f} GiB -> {out}", flush=True)
