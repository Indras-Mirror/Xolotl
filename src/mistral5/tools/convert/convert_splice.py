"""The splicers: one section of an existing model file replaced or added (dense, head, PLE, experts, MTP, DSpark)."""
from __future__ import annotations

import contextlib
import json
import re
import struct
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # for model_file, gguf_reader, tokenizer
import model_sections as S  # noqa: E402
import qwen4moe_spec as Q4  # noqa: E402
from model_file import TENSOR_ALIGN, ModelFile, Stream, append_section, undo_append  # noqa: E402
from convert_job import Job, die, source_record  # noqa: E402


def check_dspark(path: Path) -> None:
    """Stops on what the engine's drafter cannot read: another architecture, or dense tensors no decode kernel reads."""
    from gguf_reader import GGUFFile
    if not path.is_file():
        die(f"missing input: {path}")
    try:
        g = GGUFFile(path)
    except (ValueError, KeyError, struct.error) as e:
        die(f"{path}: {e}")
    if g.metadata.get("general.architecture") != "dflash":
        die(f"{path} is not a DSpark (dflash) drafter GGUF")
    for t in g.tensors:
        if t.name == "fc.weight" and t.type_name in ("BF16", "F16", "F32"):
            die(f"{path}: {t.name} is {t.type_name}, which no decode kernel reads; take the Q8_0 drafter")


def add_dense_i8(a) -> None:
    """--dense-i8 both with --into: the int8 copy of the dense projections joins a qwen4exp pack built from --checkpoint,
    beside the Q6_K / Q8_0 copies; no other section moves, and --roll-back restores the pack bit for bit."""
    import multiprocessing
    import checkpoint as C
    pack = Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    if C.DenseInt8.SECTION in m.sections:
        die(f"{pack} has an int8 dense copy already")
    try:
        di8 = C.DenseInt8(C.CheckpointDense(C.Checkpoint(a.checkpoint), True), a.dense_i8_scale)
    except S.ConvertError as e:
        die(str(e))
    for name in di8.replaced:
        t, rec = meta.get("tensors", {}).get(name), di8.tensors[name]
        if t is None or [int(d) for d in t["shape"]] != [rec["in"], rec["out"]]:
            die(f"{pack}: {name} is {t and t['shape']} in the pack, [{rec['in']}, {rec['out']}] in {a.checkpoint}")
    with tempfile.TemporaryDirectory(dir=pack.parent) as tmp, multiprocessing.Pool(a.workers) as pool:
        sec = Path(tmp) / "dense_i8.bin"
        with open(sec, "wb") as f:
            for b in di8.chunks(pool):
                f.write(b)
        if sec.stat().st_size != di8.total:
            die(f"the int8 copy is {sec.stat().st_size} bytes, its plan {di8.total}")
        meta["dense_i8"] = di8.record(False)
        try:
            append_section(str(pack), di8.SECTION, str(sec),
                           json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), a.undo_dir)
        except (ValueError, FileExistsError) as e:
            die(str(e))
    m = ModelFile(str(pack))
    if not m.verify(di8.SECTION) or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections")


def splice_dense_i8(a) -> None:
    """--dense-i8 only --splice BASE --checkpoint DIR --out PACK: BASE (a qwen4exp pack built from DIR) with the int8 copy
    as the only copy of the projections it stands in for. Those leave gguf, whose other tensors keep their bytes and are
    packed again; dense_i8 joins; meta.tensors follows the new gguf; every other section is copied byte for byte."""
    import multiprocessing
    import checkpoint as C
    src, out = Path(a.splice), Path(a.out)
    if not src.is_file():
        die(f"missing input: {src}")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    base = ModelFile(str(src), one_file=True)
    meta = json.loads(base.read("meta"))
    if (meta.get("gguf_kv") or {}).get("general.architecture") != "qwen4exp":
        die(f"{src} is no qwen4exp pack")
    if C.DenseInt8.SECTION in base.sections or meta.get("dense_i8"):
        die(f"{src} has an int8 dense copy already; splice the pack without it")
    try:
        di8 = C.DenseInt8(C.CheckpointDense(C.Checkpoint(a.checkpoint), True), a.dense_i8_scale)
    except S.ConvertError as e:
        die(str(e))
    tens = meta["tensors"]
    for name, rec in di8.tensors.items():
        if name.startswith("mtp."):
            continue          # the draft layer's: mtp/dense, which stays
        t = tens.get(name)
        if t is None or [int(d) for d in t["shape"]] != [rec["in"], rec["out"]]:
            die(f"{src}: {name} is {t and t['shape']} in the pack, [{rec['in']}, {rec['out']}] in {a.checkpoint}")
    gone = set(di8.replaced)
    if bad := sorted(n for n in gone if tens[n]["type"] not in ("Q6_K", "Q8_0")):
        die(f"{src}: {bad[0]} is {tens[bad[0]]['type']} in the pack, Q6_K or Q8_0 in {a.checkpoint}")
    g_off, g_size = base.section("gguf")
    if any(t["offset"] + t["bytes"] > g_size for t in tens.values()):
        die(f"{src}: meta.tensors runs past the gguf section")
    keep = sorted((n for n in tens if n not in gone), key=lambda n: tens[n]["offset"])
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            print("writing sections:", flush=True)
            moved = {}
            for name in base.names():
                if name == "meta":
                    continue
                off, size = base.section(name)
                if name != "gguf":
                    job.file(name, src, off, size)
                    if w.entries[-1][3] != base.sections[name][2]:
                        die(f"section {name}: the copy's SHA-256 differs from {src}'s")
                    continue
                t = time.time()
                offs = w.add_parts("gguf", [(str(src), g_off + tens[n]["offset"], tens[n]["bytes"]) for n in keep],
                                   TENSOR_ALIGN)
                job._report("gguf", w.entries[-1][2], time.time() - t)
                moved = dict(zip(keep, offs))
            job.chunks(di8.SECTION, di8.chunks(pool), di8.total)
        meta["tensors"] = {n: {**t, "offset": moved[n]} for n, t in tens.items() if n not in gone}
        meta["dense_i8"] = di8.record(True)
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


def splice_head_i8(a) -> None:
    """See _splice_head_i8; the drafter's staged section file is removed however it ends."""
    with contextlib.ExitStack() as stack:
        _splice_head_i8(a, stack)


def _splice_head_i8(a, stack: contextlib.ExitStack) -> None:
    """--splice BASE --out PACK with any of --head-i8 --checkpoint DIR, --hc-fp8 --checkpoint DIR and
    --drafter DIR: BASE (a qwen4exp pack, built from DIR) with the head_i8 section added (the output head as int8 rows
    rounded once from DIR's BF16 lm_head), the hc_fp8 section added (checkpoint.HcFp8) and the dflash2 section in place of BASE's (dflash2_attach.py's rounding of the
    drafter's BF16 tensors). Every other section is copied byte for byte; BASE is never touched."""
    import multiprocessing
    import checkpoint as C
    src, out = Path(a.splice), Path(a.out)
    if not src.is_file():
        die(f"missing input: {src}")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    base = ModelFile(str(src), one_file=True)
    meta = json.loads(base.read("meta"))
    hd = None
    if a.head_i8:
        if C.HeadInt8.SECTION in base.sections or meta.get("head_i8"):
            die(f"{src} has an int8 head already")
        try:
            hd = C.HeadInt8(C.Checkpoint(a.checkpoint))
        except S.ConvertError as e:
            die(str(e))
    hc = None
    if a.hc_fp8:
        if C.HcFp8.SECTION in base.sections or meta.get("hc_fp8"):
            die(f"{src} has an hc_fp8 section already")
        try:
            hc = C.HcFp8(C.Checkpoint(a.checkpoint))
        except S.ConvertError as e:
            die(str(e))
    drafter = None
    if a.drafter:
        import dflash2_attach as DF
        d = Path(a.drafter)
        dsrc, dcfg = d / "model.safetensors", d / "config.json"
        if not dsrc.is_file() or not dcfg.is_file():
            die(f"{d}: expected model.safetensors and config.json")
        kv = meta.get("gguf_kv") or {}
        vocab = len(kv["tokenizer.ggml.tokens"]) if isinstance(kv.get("tokenizer.ggml.tokens"), list) \
            else int(kv.get("qwen4exp.vocab_size", 0))
        drafter = DF.dflash2_record(dsrc, json.loads(dcfg.read_text()), int(kv["qwen4exp.embedding_length"]), vocab,
                                    int(kv["qwen4exp.block_count"]))
        dtmp = stack.enter_context(DF.staged_file(out.parent, ".dflash2-"))
        DF.write_section(dsrc, drafter["tensors"], dtmp)
        drafter["bytes"] = dtmp.tell()
        dtmp.close()   # the job reads it by name
        meta["dflash2"] = drafter
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            print("writing sections:", flush=True)
            for name in base.names():
                if name == "meta" or (drafter is not None and name == "dflash2"):
                    continue
                off, size = base.section(name)
                job.file(name, src, off, size)
                if w.entries[-1][3] != base.sections[name][2]:
                    die(f"section {name}: the copy's SHA-256 differs from {src}'s")
            if drafter is not None:
                job.file("dflash2", Path(dtmp.name), 0, drafter["bytes"])
            if hd is not None:
                job.chunks(hd.SECTION, hd.chunks(pool), hd.total)
            if hc is not None:
                job.chunks(hc.SECTION, hc.chunks(pool), hc.total)
        if hd is not None:
            meta["head_i8"] = hd.record()
        if hc is not None:
            meta["hc_fp8"] = hc.record()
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


def splice_ple(a) -> None:
    """--splice BASE --ple-q Q --checkpoint DIR --out PACK: BASE (a qwen4exp pack built from DIR) with its n-gram table
    taken from DIR's stored values again: Q rows rounded once, or BF16 rows kept as stored with --ple-q bf16. The other
    tensors of gguf keep their bytes (and, when the table keeps its size, their offsets); meta.tensors and the conversion
    record follow the new table; every other section is copied byte for byte."""
    import multiprocessing
    import checkpoint as C
    src, out = Path(a.splice), Path(a.out)
    if not src.is_file():
        die(f"missing input: {src}")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    base = ModelFile(str(src), one_file=True)
    meta = json.loads(base.read("meta"))
    if (meta.get("gguf_kv") or {}).get("general.architecture") != "qwen4exp":
        die(f"{src} is no qwen4exp pack")
    name = "per_layer_token_embd.weight"
    tens = meta["tensors"]
    t = tens.get(name)
    if t is None:
        die(f"{src} has no n-gram table")
    try:
        ck = C.Checkpoint(a.checkpoint)
        ple = C.ple_table(ck, Q4.Spec.from_text_config(ck.text).ple_head_dim, quant=a.ple_q)
    except (S.ConvertError, Q4.SpecError) as e:
        die(str(e))
    convs = meta.setdefault("conversions", {}).setdefault("tensors", [])
    rec = [c for c in convs if c.get("name") == name]
    if len(rec) > 1:
        die(f"{src}: meta.conversions has {len(rec)} records of {name}")
    g_off, g_size = base.section("gguf")
    order = sorted(tens, key=lambda n: tens[n]["offset"])
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            print("writing sections:", flush=True)
            for sec in base.names():
                if sec == "meta":
                    continue
                off, size = base.section(sec)
                if sec != "gguf":
                    job.file(sec, src, off, size)
                    if w.entries[-1][3] != base.sections[sec][2]:
                        die(f"section {sec}: the copy's SHA-256 differs from {src}'s")
                    continue
                t0 = time.time()
                parts = [Stream(ple.nbytes, ple.chunks(pool)) if n == name
                         else (str(src), g_off + tens[n]["offset"], tens[n]["bytes"]) for n in order]
                offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
                if ple.nbytes == t["bytes"] and (w.entries[-1][2] != g_size
                                                 or any(o != tens[n]["offset"] for n, o in zip(order, offs))):
                    die("the new gguf section does not keep every tensor's offset and the section's size")
                job._report("gguf", w.entries[-1][2], time.time() - t0)
        for n, o in zip(order, offs):
            tens[n]["offset"] = o
        t.update(type=ple.type_name, type_id=ple.type_id, bytes=ple.nbytes)
        if rec:
            rec[0].update(ple.conversion)
        else:
            convs.append({"name": name, **ple.conversion})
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


def base_expert_layout(text: str) -> list[tuple[int, int, int, int, int]]:
    """A v5 / v6 `experts.layout` as (layer, gu_type, d_type, offset, blob_bytes) lines."""
    head = text.splitlines()[0] if text else ""
    m = re.match(r"# experts v(\d+):", head)
    if not m or int(m.group(1)) not in (5, 6):
        die(f"the base pack's expert layout is not v5 or v6: {head!r}")
    out = []
    for line in text.splitlines()[1:]:
        if line.strip():
            out.append(tuple(int(v) for v in line.split()[:5]))
    return out


def splice_experts_mxfp8(a) -> None:
    """--splice BASE --experts-mxfp8 LAYERS --checkpoint DIR --out PACK: BASE (a qwen4exp pack built from DIR, a BF16
    checkpoint) with the routed experts of LAYERS rounded once from DIR's weights to MXFP8. The other layers' experts
    keep BASE's bytes; experts, experts.layout and meta.checkpoint.experts follow; every other section is copied byte
    for byte."""
    import multiprocessing
    import checkpoint as C
    import checkpoint_gemma4 as G4
    src, out = Path(a.splice), Path(a.out)
    if not src.is_file():
        die(f"missing input: {src}")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    base = ModelFile(str(src), one_file=True)
    meta = json.loads(base.read("meta"))
    if (meta.get("gguf_kv") or {}).get("general.architecture") != "qwen4exp":
        die(f"{src} is no qwen4exp pack")
    layers = G4.parse_layers(a.experts_mxfp8)
    if not layers:
        die("--experts-mxfp8 names no layer")
    try:
        ck = C.Checkpoint(a.checkpoint)
        ex = C.ExpertsMxfp8(ck, layers, base_expert_layout(base.read("experts.layout").decode("utf-8")),
                            (str(src), base.section("experts")[0]))
    except S.ConvertError as e:
        die(str(e))
    old = (meta.get("checkpoint") or {}).get("experts")
    rec = {"format": "mxfp8" if len(ex.layers) == ex.n_layers else "nvfp4 + mxfp8", "source": "weight (BF16)",
           "repack": ex.repack_text()}
    if len(ex.layers) < ex.n_layers and old is not None:
        rec["other_layers"] = old
    meta.setdefault("checkpoint", {})["experts"] = rec
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            print("writing sections:", flush=True)
            for sec in base.names():
                if sec == "meta":
                    continue
                if sec == "experts":
                    t0 = time.time()
                    w.add_parts("experts", list(ex.parts(pool)), 16)
                    if w.entries[-1][2] != ex.total:
                        die(f"the experts section is {w.entries[-1][2]} bytes, its layout {ex.total}")
                    job._report("experts", w.entries[-1][2], time.time() - t0)
                elif sec == "experts.layout":
                    job.bytes(sec, ex.layout_text())
                else:
                    off, size = base.section(sec)
                    job.file(sec, src, off, size)
                    if w.entries[-1][3] != base.sections[sec][2]:
                        die(f"section {sec}: the copy's SHA-256 differs from {src}'s")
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


def splice_mtp(a) -> None:
    """--splice BASE --mtp --checkpoint DIR --out PACK: BASE (a qwen4exp --one-copy pack whose draft layer is its
    checkpoint's mtp.* tensors) with that layer converted again from DIR's mtp.* tensors: mtp/dense, mtp/experts and the
    draft layer's matrices in hc_fp8, as a build from DIR followed by --hc-fp8 and --one-copy writes them. DIR holds the
    same tensors at the same shapes (config.json and the shards with mtp.* tensors suffice), so every section keeps its
    place and size. meta.sources follows DIR's shards; every other section, and every other tensor of hc_fp8, is copied
    byte for byte."""
    import multiprocessing
    import checkpoint as C
    src, out = Path(a.splice), Path(a.out)
    if not src.is_file():
        die(f"missing input: {src}")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    base = ModelFile(str(src), one_file=True)
    meta = json.loads(base.read("meta"))
    if (meta.get("gguf_kv") or {}).get("general.architecture") != "qwen4exp":
        die(f"{src} is no qwen4exp pack")
    rec = meta.get("mtp") or {}
    if rec.get("from") != "checkpoint mtp.*" or (rec.get("dense") or {}).get("tuning"):
        die(f"{src}: its draft layer is not its checkpoint's mtp.* tensors as converted; --mtp converts only those")
    fp8 = (meta.get("hc_fp8") or {}).get("tensors") or {}
    if "hc8" in base.sections or not fp8 or any(n.startswith("mtp.") for n in (meta.get("dense_i8") or {}).get("tensors") or {}):
        die(f"{src} holds draft-layer tensors in more than one form; --mtp takes a --one-copy pack")
    draft_fp8 = {n: e for n, e in fp8.items() if n.startswith("mtp.")}
    try:
        ck = C.Checkpoint(a.checkpoint)
        mtp = C.CheckpointMtp(ck, {n[len("mtp."):] for n in draft_fp8})
        hc = C.HcFp8(ck, draft_only=True)
        dense = b"".join(mtp.dense_chunks())
    except S.ConvertError as e:
        die(str(e))
    index = mtp.dense_index()
    if index != base.read("mtp/dense.index"):
        die(f"{a.checkpoint}: its draft layer's tensors or shapes are not {src}'s (mtp/dense.index would change)")
    if mtp.expert_bytes != base.section("mtp/experts")[1]:
        die(f"{a.checkpoint}: its draft experts take {mtp.expert_bytes} bytes, {src}'s {base.section('mtp/experts')[1]}")
    hc_at = base.section("hc_fp8")[1] - hc.total     # the draft layer's matrices are the section's last
    if {n: {**e, "codes": hc_at + e["codes"], "scales": hc_at + e["scales"]} for n, e in hc.entries.items()} != draft_fp8:
        die(f"{src}: hc_fp8 does not end with the draft layer's matrices at {a.checkpoint}'s shapes")
    sources = {r["path"]: r for r in meta.get("sources") or []}
    for path in sorted({ck.t[n][0] for n in ck.t if n.startswith("mtp.")}):
        if path.name not in sources:
            die(f"{src}: meta.sources has no {path.name}; the pack comes from a checkpoint with other shards")
        sources[path.name].update(source_record(path))
    rec["source_sha256"] = mtp.source_sha256()
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            print("writing sections:", flush=True)
            for name in base.names():
                if name == "meta":
                    continue
                off, size = base.section(name)
                if name == "mtp/dense":
                    job.bytes(name, dense)
                elif name == "mtp/dense.index":
                    job.bytes(name, index)
                elif name == "mtp/experts":
                    job.chunks(name, mtp.expert_chunks(pool))
                elif name == "hc_fp8" and hc.total:
                    t = time.time()
                    w.add_parts(name, [(str(src), off, hc_at), Stream(hc.total, hc.chunks(pool))], C.I8_ALIGN)
                    job._report(name, w.entries[-1][2], time.time() - t)
                else:
                    job.file(name, src, off, size)
                    if w.entries[-1][3] != base.sections[name][2]:
                        die(f"section {name}: the copy's SHA-256 differs from {src}'s")
                if w.entries[-1][1:3] != (off, size):
                    die(f"section {name} would not keep its place and size")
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


def splice_one_copy(a) -> None:
    """--one-copy --splice BASE --out PACK: BASE (a qwen4exp pack with an hc_fp8 section) with every tensor in one form.
    The hyper-connection down and up matrices stay only as hc_fp8 (they leave gguf, dense, dense_i8, mtp/dense and the hc8
    section goes); the draft layer's int8 rows leave dense_i8; the dense pool's tensors leave gguf; with a head_i8 section,
    output.weight leaves gguf (its dense index row stays: the head's shape). The sections that lose tensors are packed again
    with their other tensors' bytes as they are; every other section is copied byte for byte; BASE is never touched."""
    src, out = Path(a.splice), Path(a.out)
    if not src.is_file():
        die(f"missing input: {src}")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    base = ModelFile(str(src), one_file=True)
    meta = json.loads(base.read("meta"))
    if (meta.get("gguf_kv") or {}).get("general.architecture") != "qwen4exp":
        die(f"{src} is no qwen4exp pack")
    fp8 = set(((meta.get("hc_fp8") or {}).get("tensors") or {}))
    if not fp8:
        die(f"{src} has no hc_fp8 section: its hyper-connection matrices have no other form to keep")
    tens = meta["tensors"]
    # the dense pool: its rows, without the FP8 matrices
    idx = base.read("dense.index").decode("utf-8").splitlines()
    head = [l for l in idx if l.startswith("#")]
    rows = [l.split() for l in idx if l and not l.startswith("#")]
    align = int(head[1].split()[2]) if len(head) > 1 and head[1].startswith("# align") else 64
    pool_rows = [r for r in rows if r[0] not in fp8]
    pooled = {r[0] for r in rows if int(r[4]) > 0}
    gone_gguf = {n for n in tens if n in pooled or n in fp8}
    if meta.get("head_i8"):   # the head's int8 rows are its only form
        gone_gguf.add("output.weight")
    d_off, _ = base.section("dense")
    g_off, _ = base.section("gguf")
    keep = sorted((n for n in tens if n not in gone_gguf), key=lambda n: tens[n]["offset"])
    # dense_i8 without the FP8 matrices and without the draft layer's rows (the drafter reads its mtp/dense projections)
    di8 = meta.get("dense_i8")
    i8_keep = []
    if di8:
        i8_off, _ = base.section("dense_i8")
        scale_bytes = 4 if di8.get("scale", "fp32") == "fp32" else 2
        i8_keep = sorted((n for n in di8["tensors"] if n not in fp8 and not n.startswith("mtp.")),
                         key=lambda n: di8["tensors"][n]["offset"])
    # mtp/dense without the FP8 matrices (named mtp. + their mtp/dense name in hc_fp8)
    mtp_rows = None
    if "mtp/dense.index" in base.sections:
        mi = base.read("mtp/dense.index").decode("utf-8").splitlines()
        mtp_head = [l for l in mi if l.startswith("#")]
        mtp_rows = [l.split() for l in mi if l and not l.startswith("#") and "mtp." + l.split()[0] not in fp8]
        m_off, _ = base.section("mtp/dense")
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        print("writing sections:", flush=True)
        for name in base.names():
            if name in ("meta", "hc8", "dense.index", "mtp/dense.index"):
                continue
            off, size = base.section(name)
            t = time.time()
            if name == "gguf":
                offs = w.add_parts("gguf", [(str(src), g_off + tens[n]["offset"], tens[n]["bytes"]) for n in keep],
                                   TENSOR_ALIGN)
                moved = dict(zip(keep, offs))
            elif name == "dense":
                byte_rows = [r for r in pool_rows if int(r[4]) > 0]
                offs = w.add_parts("dense", [(str(src), d_off + int(r[3]), int(r[4])) for r in byte_rows], align)
                for r, o in zip(byte_rows, offs):
                    r[3] = str(o)
                at = 0
                for r in pool_rows:
                    r[5] = str(at)
                    at += (int(r[6]) + align - 1) // align * align
                text = ["# dense index v3\n", "# align %d pool %d tensors %d\n" % (align, at, len(pool_rows))]
                text += [" ".join(r) + "\n" for r in pool_rows]
                job._report("dense", w.entries[-1][2], time.time() - t)
                job.bytes("dense.index", "".join(text).encode("utf-8"))
                continue
            elif name == "dense_i8" and di8:
                ts = di8["tensors"]
                parts = []
                for n in i8_keep:
                    r = ts[n]
                    parts += [(str(src), i8_off + r["offset"], r["in"] * r["out"]),
                              (str(src), i8_off + r["scales_offset"], r["out"] * scale_bytes)]
                offs = w.add_parts("dense_i8", parts, int(di8.get("align", 256)))
                di8["tensors"] = {n: {**ts[n], "offset": offs[2 * i], "scales_offset": offs[2 * i + 1]}
                                  for i, n in enumerate(i8_keep)}
                di8["bytes"] = w.entries[-1][2]
            elif name == "mtp/dense" and mtp_rows is not None:
                offs = w.add_parts("mtp/dense", [(str(src), m_off + int(r[4]), int(r[5])) for r in mtp_rows], 256)
                for r, o in zip(mtp_rows, offs):
                    r[4] = str(o)
                job._report(name, w.entries[-1][2], time.time() - t)
                job.bytes("mtp/dense.index", "".join(l + "\n" for l in mtp_head).encode("utf-8") +
                          "".join(" ".join(r) + "\n" for r in mtp_rows).encode("utf-8"))
                continue
            else:
                job.file(name, src, off, size)
                if w.entries[-1][3] != base.sections[name][2]:
                    die(f"section {name}: the copy's SHA-256 differs from {src}'s")
                continue
            job._report(name, w.entries[-1][2], time.time() - t)
        meta["tensors"] = {n: {**tens[n], "offset": moved[n]} for n in keep}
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


def dspark_record(size: int) -> dict:
    return {"section": "dspark/gguf", "bytes": size, "architecture": "dflash"}


def add_dspark(a) -> None:
    """--dspark with --into: the drafter joins a pack that exists, whose other sections stay where and as they are."""
    pack = Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    if a.roll_back:
        try:
            undo_append(str(pack), a.undo_dir)
        except (ValueError, OSError) as e:
            die(str(e))
        print(f"done: {pack} is back to {pack.stat().st_size} bytes")
        return
    dspark = Path(a.dspark)
    check_dspark(dspark)
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    if meta.get("arch") != "deepseek41":
        die(f"{pack} is no deepseek41 pack")
    meta["dspark"] = dspark_record(dspark.stat().st_size)
    meta["sources"].append(source_record(dspark))
    try:
        append_section(str(pack), "dspark/gguf", str(dspark), json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), a.undo_dir)
    except (ValueError, FileExistsError) as e:
        die(str(e))
    m = ModelFile(str(pack))
    if not m.verify("dspark/gguf") or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections")
