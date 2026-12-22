"""Conversions from a checkpoint and from an EXL3 folder, and the dense requantizer."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import struct
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # for model_file, gguf_reader, tokenizer
import arch as A  # noqa: E402
import hc8 as H  # noqa: E402
import model_sections as S  # noqa: E402
import qwen4moe_spec as Q4  # noqa: E402
from model_file import TENSOR_ALIGN, ModelFile, ModelWriter, Stream  # noqa: E402
from convert_job import (Job, MTP_LAYER_SECTIONS, die, fingerprint, mtp_lost_matrices, mtp_lost_note,  # noqa: E402
                         source_record)


QWEN = A.for_architecture("qwen4exp")


def model_license(kv: dict) -> dict:
    """Flash-Next's license, with its full text (the license requires it in every copy)."""
    return QWEN.license(kv)


# how the dense projections are quantized, for the packs' metadata
DENSE_METHODS = {"q6_k_method": "least-squares 16-value group scales, 8-bit group scales, fp16 super-scale",
                 "q8_0_method": "ggml reference rounding"}
QWEN4_DRAFT_VOCAB = HERE.parent.parent / "data" / "draft-vocab" / "qwen4-mtp.txt"


def qwen4_draft_vocab(n_vocab: int) -> bytes | None:
    """The shipped MTP draft vocabulary as int32 ids, for a checkpoint whose vocabulary it was made for; None for others."""
    text = QWEN4_DRAFT_VOCAB.read_text()
    m = re.search(r"n_vocab=(\d+)", text)
    if not m or int(m.group(1)) != n_vocab:
        print(f"no draft vocabulary: {QWEN4_DRAFT_VOCAB.name} is for {m.group(1) if m else '?'} tokens, the model has "
              f"{n_vocab}", flush=True)
        return None
    ids = [int(x) for line in text.splitlines() if not line.startswith("#") for x in line.split()]
    if not ids or min(ids) < 0 or max(ids) >= n_vocab:
        die(f"{QWEN4_DRAFT_VOCAB}: an id lies outside the vocabulary")
    return struct.pack(f"<{len(ids)}i", *ids)


def from_checkpoint(a) -> None:
    """The language model straight from an NVFP4 safetensors checkpoint (routed experts moved into Basalt's layout,
    every other tensor converted once from BF16, the n-gram table from FP8 or NVFP4, metadata and tokenizer from the
    checkpoint's files); drafter and vision are copied from BASE byte for byte."""
    import multiprocessing
    import checkpoint as C
    out = Path(a.out)
    src = Path(a.sections_from) if a.sections_from else None
    if src is not None and src.is_file() and json.loads(ModelFile(str(src)).read("meta")).get("arch") == "glm5next":
        import checkpoint_glm5next as G
        G.build(a, Job, source_record)
        return
    if a.stream_shards:
        die("--stream-shards needs a DeepSeek-V4.1 --checkpoint")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    if src is not None and not src.is_file():
        die(f"missing input: {src}")
    base = ModelFile(str(src), one_file=True) if src is not None else None
    base_meta = json.loads(base.read("meta")) if base is not None else {}
    q6k = not a.dense_q8_0
    try:
        ck = C.Checkpoint(a.checkpoint)
        is_dense = ck.text.get("model_type") in Q4.DENSE_TYPES      # the dense architecture: a gated MLP, no routed experts
        if is_dense and base is not None:
            die("a dense qwen4 checkpoint takes no BASE: it has no drafter or vision sections to copy")
        experts = None if is_dense else C.CheckpointExperts(ck, a.expert_stats, a.expert_device, a.expert_batch)
        mx8 = None       # --experts-mxfp8: every layer's experts rounded once from BF16 to MXFP8, in place of experts' NVFP4
        if a.experts_mxfp8:
            if experts is None:
                die("--experts-mxfp8 goes with a Qwen4 MoE checkpoint")
            import checkpoint_gemma4 as G4
            mx8 = C.ExpertsMxfp8(ck, G4.parse_layers(a.experts_mxfp8))
        head_i8 = C.HeadInt8(ck) if a.head_i8 else None
        dflash2 = None
        if a.drafter:
            import dflash2_attach as DF
            dsrc, dcfg = Path(a.drafter) / "model.safetensors", Path(a.drafter) / "config.json"
            if not dsrc.is_file() or not dcfg.is_file():
                die(f"{a.drafter}: expected model.safetensors and config.json")
        dense_src = C.CheckpointDense(ck, q6k)
        dense_i8 = C.DenseInt8(dense_src, a.dense_i8_scale) if a.dense_i8 else None
        # --dense-i8 only: the int8 copy is the only one; the projections it stands in for leave gguf
        dropped = set(dense_i8.replaced) if a.dense_i8 == "only" else set()
        # a Qwen4-MoE config may have no per-layer embeddings, or several layers with one n-gram table each
        ple_layers = sorted({int(m.group(1)) for k in ck.t for m in [re.match(r"model\.language_model\.layers\.(\d+)\.ple\.key_proj\.weight$", k)] if m})
        ple_dim = Q4.Spec.from_text_config(ck.text).ple_head_dim
        ples = [C.ple_table(ck, ple_dim, quant=a.ple_q or "q8_0", layer=l if len(ple_layers) > 1 else None) for l in ple_layers]
        if len(ples) > 1 and base is not None:
            die("a BASE has one n-gram table")
        kv = C.model_kv(ck, 18 if q6k else 7, a.name)
        dense = S.Dense(dense_src, False)
    except (S.ConvertError, Q4.SpecError) as e:
        die(str(e))
    if base is not None:
        old = base.read("experts.layout").decode("utf-8").splitlines()
        m = re.search(r"\(n_expert (\d+)", old[0])
        n_layers = sum(1 for x in old if x.strip() and not x.startswith("#"))
        if not m or int(m.group(1)) != experts.n_expert or n_layers != experts.n_layers:
            die(f"{src} has {n_layers} layers of {m.group(1) if m else '?'} experts, the checkpoint {experts.n_layers} "
                f"of {experts.n_expert}")
        if base_meta.get("gguf_kv", {}).get("tokenizer.ggml.tokens") != kv["tokenizer.ggml.tokens"]:
            die(f"{src}'s vocabulary differs from the checkpoint's; its drafter and vision sections would not fit")
    # without a BASE the vision tower comes from the checkpoint, when it has one (--no-vision leaves it out)
    vision = base is None and "model.visual.patch_embed.proj.weight" in ck.t and not a.no_vision
    # and the drafter from its mtp.* tensors (the draft layer's sections at the model's widths)
    ck_mtp = None
    if base is None and not is_dense and any(n.startswith("mtp.") for n in ck.t):
        try:
            ck_mtp = C.CheckpointMtp(ck)
        except S.ConvertError as e:
            die(str(e))
    draft_vocab = qwen4_draft_vocab(len(kv["tokenizer.ggml.tokens"])) if ck_mtp is not None else None
    if vision:
        import checkpoint_qwen35 as Q35
        if not (ck.dir / "preprocessor_config.json").is_file():
            die(f"{ck.dir} has a vision tower and no preprocessor_config.json (its image mean and std); --no-vision leaves the tower out")
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool, contextlib.ExitStack() as stack:
            import tokenizer
            tokenizer.extract_metadata(kv, Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            job.chunks("dense", dense.chunks())
            job.bytes("dense.index", dense.index_text())
            if mx8 is not None:
                t0 = time.time()
                w.add_parts("experts", list(mx8.parts(pool)), 16)
                if w.entries[-1][2] != mx8.total:
                    die(f"the experts section is {w.entries[-1][2]} bytes, its layout {mx8.total}")
                job._report("experts", w.entries[-1][2], time.time() - t0)
                job.bytes("experts.layout", mx8.layout_text())
            elif experts is not None:
                job.chunks("experts", experts.chunks(pool))
                job.bytes("experts.layout", experts.layout_text())
            t = time.time()
            parts = []
            for n, info in dense_src.tensors.items():
                if n in dropped:
                    continue
                if info.type_name in ("Q8_0", "Q6_K"):
                    parts.append(Stream(info.expected_bytes(), dense_src.chunks(n, pool)))
                else:
                    parts.append(dense_src.bytes(n).tobytes())
            for ple in ples:
                parts.append(Stream(ple.nbytes, ple.chunks(pool)))
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            if dense_i8 is not None:
                job.chunks(dense_i8.SECTION, dense_i8.chunks(pool), dense_i8.total)
            ple_names = ["per_layer_token_embd.weight"] + [f"per_layer_token_embd.{k}.weight" for k in range(1, len(ples))]
            names = [n for n in dense_src.tensors if n not in dropped] + ple_names[:len(ples)]
            tensor_offsets = dict(zip(names, offs))
            tuned_sha = None
            for name in (base.names() if base is not None else ()):
                if name.startswith(("mtp/", "vision/")):
                    off, size = base.section(name)
                    if name == "mtp/dense" and a.mtp_dense:
                        tuned = Path(a.mtp_dense)
                        if tuned.stat().st_size != size:
                            die(f"{tuned}: {tuned.stat().st_size} bytes, {src}'s mtp/dense is {size}")
                        h = hashlib.sha256()
                        with open(tuned, "rb") as f:
                            for b in iter(lambda: f.read(1 << 24), b""):
                                h.update(b)
                        tuned_sha = h.hexdigest()
                        job.file(name, tuned)
                        continue
                    job.file(name, src, off, size)
            if ck_mtp is not None:
                job.chunks("mtp/dense", ck_mtp.dense_chunks())
                job.bytes("mtp/dense.index", ck_mtp.dense_index())
                job.chunks("mtp/experts", ck_mtp.expert_chunks(pool), ck_mtp.expert_bytes)
                if draft_vocab is not None:
                    job.bytes("mtp/draft_vocab", draft_vocab)
            if vision:   # no BASE: the vision tower from the checkpoint, as the clip GGUF the encoder reads
                mp, tv = Path(tmp) / "mmproj.gguf", Path(tmp) / "text_vocab.gguf"
                Q35.mmproj(ck, mp, a.name or ck.dir.name)
                # (the n-gram hash constants are 64-bit: the vocabulary sidecar has no use for them)
                Q35.text_vocab({k: v for k, v in kv.items() if not k.startswith("qwen4exp.ple.")}, tv)
                job.file("vision/mmproj", mp)
                job.file("vision/text_vocab", tv)
                vision_meta = {"mmproj": "vision/mmproj", "mmproj_bytes": mp.stat().st_size, "extra": ["vision/text_vocab"],
                               "from": "checkpoint model.visual.* (projector qwen3vl_merger)"}
            job.hc8()
            if head_i8 is not None:
                job.chunks(head_i8.SECTION, head_i8.chunks(pool), head_i8.total)
            if a.drafter:
                kvd = kv
                dflash2 = DF.dflash2_record(dsrc, json.loads(dcfg.read_text()), int(kvd["qwen4exp.embedding_length"]),
                                            len(kvd["tokenizer.ggml.tokens"]), int(kvd["qwen4exp.block_count"]))
                dtmp = stack.enter_context(DF.staged_file(out.parent, ".dflash2-"))
                DF.write_section(dsrc, dflash2["tensors"], dtmp)
                dflash2["bytes"] = dtmp.tell()
                dtmp.close()   # the job reads it by name
                job.file("dflash2", Path(dtmp.name), 0, dflash2["bytes"])
            for name, _, _, digest in w.entries:
                if base is not None and name in base.sections and name.startswith(("mtp/", "vision/")) \
                        and not (name == "mtp/dense" and a.mtp_dense) \
                        and digest != base.sections[name][2]:
                    die(f"section {name}: the copy's SHA-256 differs from {src}'s")
            tens = {n: {"type": t.type_name, "type_id": t.type_id, "shape": [int(d) for d in t.ne],
                        "bytes": t.expected_bytes(), "offset": tensor_offsets[n]} for n, t in dense_src.tensors.items()
                    if n not in dropped}
            for pn, ple in zip(ple_names, ples):
                tens[pn] = {"type": ple.type_name, "type_id": ple.type_id, "shape": [ple.dim, ple.rows],
                            "bytes": ple.nbytes, "offset": tensor_offsets[pn]}
            ck_files = (set(ck.shards) | {ck.t[t.src][0] for t in dense_src.tensors.values()}
                        | {p for ple in ples for p in ple.paths})
            if experts is not None or mx8 is not None:
                ck_files |= {v[0] for k, v in ck.t.items() if k.startswith("model.language_model.") and ".mlp.experts." in k}
            if ck_mtp is not None:
                ck_files |= {v[0] for k, v in ck.t.items() if k.startswith("mtp.")}
            if vision:
                ck_files |= {v[0] for k, v in ck.t.items() if k.startswith("model.visual.")}
            ck_files = sorted(ck_files)
            meta = {
                "format": "basalt", "version": 2, "name": a.name or base_meta.get("name") or ck.dir.name,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck_files],
                "gguf_kv": kv,
                "tensors": tens,
                "conversions": {"compat_bf16": False,
                                "tensors": [{"name": pn, **ple.conversion} for pn, ple in zip(ple_names, ples)]},
                "license": model_license(kv),
            }
            for k in ("mtp", "vision"):
                meta[k] = base_meta.get(k)
            if dense_i8 is not None:
                meta["dense_i8"] = dense_i8.record(a.dense_i8 == "only")
            if vision:
                meta["vision"] = vision_meta
            if head_i8 is not None:
                meta["head_i8"] = head_i8.record()
            if dflash2 is not None:
                meta["dflash2"] = dflash2
                meta["sources"].append(source_record(dsrc))
            if ck_mtp is not None:
                meta["mtp"] = {"source_sha256": ck_mtp.source_sha256(), "expert_format": "q2_0",
                               "draft_vocab": draft_vocab is not None,
                               "dense": {"tuning": None}, "from": "checkpoint mtp.*"}
            if tuned_sha:
                meta["mtp"] = {**meta["mtp"], "dense": {"tuning": "self_distilled", "sha256": tuned_sha}}
            used = sorted({t.how for t in dense_src.tensors.values()})
            srcs = list(dense_src.sources.values())
            meta["checkpoint"] = {
                "dir": Path(a.checkpoint).name, "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                "experts": None if experts is None else {"format": "mxfp8", "source": "weight (BF16)", "repack": mx8.repack_text()}
                if mx8 is not None else {
                            "format": "nvfp4",
                            "source": {None: "weight (E2M1 pairs), weight_scale (UE4M3 per 16"
                                       + (", stored as CSF stream pairs and decoded bit for bit" if experts.csf else "")
                                       + "), weight_scale_2 (FP32); input_scale unused",
                                       "bf16": "weight (BF16)",
                                       "fp8": "weight (E4M3 codes), weight_scale_inv (one scale per 128 x 128 block, "
                                              "the factor the codes are multiplied by)"}[experts.source_form],
                            "repack": "codes and scales unchanged, nibbles moved into 64-value blocks"
                            if not experts.quantized else experts.repack_text(),
                            "tail": "fp32 {s_gate, s_up, s_down, 0} per expert"},
                "dense": {"projections": "Q6_K where rows are whole 256-value blocks, else Q8_0" if q6k else "Q8_0",
                          **DENSE_METHODS, "from": {f: srcs.count(f) for f in sorted(set(srcs))},
                          "transforms": {k: C.METHODS[k] for k in used}},
                "sections_from": None if base is None else {
                    "path": src.name, "size": src.stat().st_size,
                    "fingerprint_sha256_first_last_64mib_and_size": fingerprint(src),
                    "copied": [n for n in base.names() if n.startswith(("mtp/", "vision/"))]}}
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


# BASE's other forms of its own projections, head and hyper-connection matrices (--dense-i8, --head-i8, --hc-fp8): not
# the checkpoint's weights, so not in the pack
EXL3_DROPPED_SECTIONS = ("dense_i8", "head_i8", "hc_fp8")
# BASE's records of how its replaced sections were made (an NVFP4 conversion, an earlier EXL3 one, the Q8_0 -> Q6_K
# requantization of its dense tensors, the pack the sections came from) and of the sections left out; none describes an
# EXL3 pack
EXL3_DROPPED_META = ("checkpoint", "exl3", "sections_from", "dense_requant") + EXL3_DROPPED_SECTIONS


def base_shapes(base: ModelFile, base_meta: dict) -> dict:
    """Each tensor's shape wherever BASE keeps it: meta.tensors, else its dense.index row (a --one-copy pack keeps the
    projections' rows there and their bytes only in dense_i8), else hc_fp8 (where a --one-copy pack keeps the
    hyper-connection matrices). meta.tensors comes first: an index row flattens a shape to [ne0, the rest]."""
    shapes = {n: [int(d) for d in t["shape"]] for n, t in base_meta.get("tensors", {}).items()}
    if "dense.index" in base.sections:
        for n, r in H._dense_rows(base.read("dense.index").decode("utf-8")).items():
            shapes.setdefault(n, [int(r[7]), int(r[8])])
    for n, t in ((base_meta.get("hc_fp8") or {}).get("tensors") or {}).items():
        if not n.startswith("mtp."):
            shapes.setdefault(n, [int(t["cols"]), int(t["rows"])])
    return shapes


def exl3_meta(base_meta: dict) -> dict:
    """BASE's metadata less what no longer describes the pack (the replaced sections' provenance, the records of the
    sections left out)."""
    return {k: v for k, v in base_meta.items() if k not in EXL3_DROPPED_META}


def ngram_parts(ngram, base: ModelFile, base_tensors: dict, src: Path) -> tuple[list, list[str]]:
    """The n-gram table's parts of the gguf section and their tensor names, the head bias first: the checkpoint's (`ngram`),
    else BASE's own table and, when BASE has one, its head bias."""
    import exl3_checkpoint as E
    if ngram is not None:
        return [ngram.bias, ngram.part()], [E.NGRAM_BIAS_NAME, E.NGRAM_NAME]
    names = [n for n in (E.NGRAM_BIAS_NAME, E.NGRAM_NAME) if n in base_tensors]
    gguf = base.section("gguf")[0]
    return [(str(src), gguf + int(base_tensors[n]["offset"]), int(base_tensors[n]["bytes"])) for n in names], names


def ngram_tensors(ngram, base_tensors: dict, offs: dict) -> dict:
    """The tensor entries of the n-gram parts, at the offsets `add_parts` gave them."""
    import exl3_checkpoint as E
    if ngram is None:
        return {n: {**base_tensors[n], "offset": offs[n]} for n in (E.NGRAM_BIAS_NAME, E.NGRAM_NAME) if n in base_tensors}
    return {E.NGRAM_BIAS_NAME: {"type": "F16", "type_id": 1, "shape": ngram.bias_shape, "bytes": len(ngram.bias),
                                "offset": offs[E.NGRAM_BIAS_NAME]},
            E.NGRAM_NAME: {"type": ngram.type_name, "type_id": ngram.type_id,
                           "shape": [base_tensors[E.NGRAM_NAME]["shape"][0], ngram.rows],
                           "bytes": ngram.nbytes, "offset": offs[E.NGRAM_NAME]}}


def from_exl3(a) -> None:
    """The language model from an EXL3 checkpoint: the routed experts in EXL3 form, every other tensor converted once
    to the forms the engine reads, the n-gram table's rows byte for byte when the checkpoint has its file (BASE's
    table otherwise); the GGUF metadata, tokenizer, drafter and vision are copied from BASE, but not BASE's dense_i8,
    head_i8 and hc_fp8, nor an MTP layer that cannot run without hc_fp8."""
    import multiprocessing
    import checkpoint as C
    import exl3_checkpoint as E
    out, src = Path(a.out), Path(a.sections_from)
    partial = Path(str(out) + ".partial")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    if src is not None and not src.is_file():
        die(f"missing input: {src}")
    base = ModelFile(str(src), one_file=True) if src is not None else None
    base_meta = json.loads(base.read("meta")) if base is not None else {}
    q6k = not a.dense_q8_0
    try:
        ck = E.Exl3Checkpoint(a.exl3)
        experts = E.Exl3Experts(ck)
        dense_src = E.Exl3Dense(ck, q6k)
        dense = S.Dense(dense_src, False)
    except S.ConvertError as e:
        die(str(e))
    old = base.read("experts.layout").decode("utf-8").splitlines()
    m = re.search(r"\(n_expert (\d+)", old[0])
    n_layers = sum(1 for x in old if x.strip() and not x.startswith("#"))
    if not m or int(m.group(1)) != experts.n_expert or n_layers != experts.n_layers:
        die(f"{src} has {n_layers} layers of {m.group(1) if m else '?'} experts, the checkpoint {experts.n_layers} "
            f"of {experts.n_expert}")
    kv = dict(base_meta.get("gguf_kv", {}))
    # BASE's tokenizer section carries its chat template; a tuned template of the same model replaces it whole, and the
    # metadata's copy with it (serve reads both, the section first)
    template = None
    if a.chat_template:
        template = Path(a.chat_template).read_text(encoding="utf-8")
        kv["tokenizer.chat_template"] = template
    arch = kv.get("general.architecture", "")
    if (kv.get(arch + ".embedding_length"), kv.get(arch + ".expert_feed_forward_length")) != (experts.h, experts.ff):
        die(f"{src}'s experts are not {experts.h} x {experts.ff}")
    base_tensors = base_meta.get("tensors", {})
    if E.NGRAM_NAME not in base_tensors:
        die(f"{src} has no {E.NGRAM_NAME}")
    try:
        E.check_config(ck, kv)           # BASE's metadata (experts per token, RoPE, ...) is what the pack will run with
        E.check_vocabulary(ck.dir, kv)   # BASE's tokenizer, drafter and vision belong to one model
    except S.ConvertError as e:
        die(f"{src}: {e}")
    # BASE's metadata describes this model only if every tensor agrees in shape
    shapes = base_shapes(base, base_meta)
    for n, t in dense_src.tensors.items():
        bt = shapes.get(n)
        if bt is None or [d for d in bt if d > 1] != [int(d) for d in t.ne if int(d) > 1]:
            die(f"{n}: the checkpoint's is {list(t.ne)}, {src}'s {bt or 'missing'}")
    extra = set(shapes) - set(dense_src.tensors) - {E.NGRAM_NAME, E.NGRAM_BIAS_NAME}
    if extra:
        die(f"{src} has tensors the checkpoint does not: " + ", ".join(sorted(extra)[:8]))
    ngram = None
    if (ck.dir / E.NGRAM_FILE).is_file() and not a.ngram_from_base:
        try:
            ngram = E.NgramTable(ck.dir / E.NGRAM_FILE, kv, int(base_tensors[E.NGRAM_NAME]["shape"][1]))
        except S.ConvertError as e:
            die(str(e))
    print(E.ngram_source(ngram, ck.dir, src.name, base_tensors[E.NGRAM_NAME]["type"], a.ngram_from_base), flush=True)
    mtp_lost = mtp_lost_matrices(base, base_meta)
    if mtp_lost:
        print(mtp_lost_note(src.name), flush=True)
    if partial.exists():
        partial.unlink()
    w = ModelWriter(str(partial))
    job = Job(w)
    replaced = ("experts", "experts.layout", "meta", "dense", "dense.index", "gguf", "hc8") + EXL3_DROPPED_SECTIONS
    if mtp_lost:
        replaced += MTP_LAYER_SECTIONS
    if template is not None:
        replaced += ("tokenizer/chat_template.jinja",)
    copied = [n for n in base.names() if n not in replaced]
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            print("writing sections:", flush=True)
            for name in base.names():
                if name == "experts":
                    job.chunks("experts", experts.chunks(pool))
                    job.bytes("experts.layout", experts.layout_text())
                elif name == "dense":
                    job.chunks("dense", dense.chunks())
                    job.bytes("dense.index", dense.index_text())
                elif name == "gguf":
                    t = time.time()
                    parts, names = [], list(dense_src.tensors)
                    for n, info in dense_src.tensors.items():
                        if info.type_name in ("Q8_0", "Q6_K"):
                            parts.append(Stream(info.expected_bytes(), dense_src.chunks(n, pool)))
                        else:
                            parts.append(dense_src.bytes(n).tobytes())
                    ngram_part, ngram_names = ngram_parts(ngram, base, base_tensors, src)
                    parts += ngram_part
                    names += ngram_names
                    offs = dict(zip(names, w.add_parts("gguf", parts, TENSOR_ALIGN)))
                    job._report("gguf", w.entries[-1][2], time.time() - t)
                elif name == "tokenizer/chat_template.jinja" and template is not None:
                    job.bytes(name, template.encode("utf-8"))
                elif name not in replaced:
                    off, size = base.section(name)
                    job.file(name, src, off, size)
            job.hc8()   # from the dense sections written above, whatever order BASE lists them in
            if w.entries[[e[0] for e in w.entries].index("experts")][2] != experts.total:
                die("the experts section is not the size its layout says")
            for name, _, _, digest in w.entries:
                if name in copied and digest != base.sections[name][2]:
                    die(f"section {name}: the copy's SHA-256 differs from {src}'s")
            tensors = {n: {"type": i.type_name, "type_id": i.type_id, "shape": [int(d) for d in i.ne],
                           "bytes": i.expected_bytes(), "offset": offs[n]} for n, i in dense_src.tensors.items()}
            tensors.update(ngram_tensors(ngram, base_tensors, offs))
            kv["general.file_type"] = 18 if any(t.type_name == "Q6_K" for t in dense_src.tensors.values()) else 7
            if a.name:
                kv["general.name"] = a.name
            meta = exl3_meta(base_meta)
            if mtp_lost:
                meta["mtp"] = None   # the MTP layer was left out
            model = kv.get("general.name") or base_meta.get("name") or ck.dir.name   # BASE is a pack of the same model
            meta["name"] = a.name or f"{model} EXL3-{ck.quant.get('bits', '?')}bpw"
            meta["sources"] = [{"path": p.name, "size": p.stat().st_size,
                                "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)}
                               for p in ck.shards + ([ngram.path] if ngram is not None else [])]
            meta["gguf_kv"] = kv
            if template is not None:
                meta["chat_template"] = {"from": Path(a.chat_template).name,
                                         "sha256": hashlib.sha256(template.encode("utf-8")).hexdigest()}
            meta["tensors"] = tensors
            meta["conversions"] = {"compat_bf16": False, "tensors": []}
            meta["exl3"] = {
                "dir": Path(a.exl3).name,
                "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                "quantization_config": {k: v for k, v in ck.quant.items() if not isinstance(v, (dict, list))},
                "experts": {"format": "exl3 mul1", "source": "trellis (int16 tiles), suh, svh (fp16)",
                            "repack": "trellis words unchanged, tiles reordered output-major; vectors unchanged",
                            "bits_per_weight_gate_up/down": experts.bitrates()},
                "dense": {"from": "the EXL3 weight diag(suh) H inner H diag(svh) in double, stored once",
                          "stored <- source": dense_src.source_types(),
                          "projections": ("Q6_K where rows are whole 256-value blocks and the source has at most 6 bits per "
                                          "weight, else Q8_0") if q6k else "Q8_0",
                          **DENSE_METHODS,
                          "rounded_to_bf16": {"tensors": len(dense_src.rounded), "values": sum(dense_src.rounded.values())},
                          "transforms": {k: C.METHODS[k] for k in sorted({t.how for t in dense_src.tensors.values()})}},
                "n_gram_table": (f"{E.NGRAM_FILE}'s rows byte for byte ({ngram.k} bits per value) and head_bias"
                                 if ngram is not None else f"{src.name}'s {base_tensors[E.NGRAM_NAME]['type']} table"),
                "sections_from": {"path": src.name, "size": src.stat().st_size,
                                  "fingerprint_sha256_first_last_64mib_and_size": fingerprint(src),
                                  "copied": copied + ["gguf_kv"]}}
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
    os.replace(partial, out)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def requant_dense(a) -> None:
    """BASE with its Q8_0 dense projections written as Q6_K; every other section and tensor is copied byte for byte."""
    import multiprocessing
    out, src = Path(a.out), Path(a.requant_dense_q6k)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    if not src.is_file():
        die(f"missing input: {src}")
    if a.checkpoint and not Path(a.checkpoint).is_dir():
        die(f"missing input: {a.checkpoint}")
    base = ModelFile(str(src), one_file=True)
    meta = json.loads(base.read("meta"))
    gguf_off, _ = base.section("gguf")
    tensors = meta["tensors"]
    gguf_tensors = {n: info for n, info in tensors.items() if info.get("section", "gguf") == "gguf"}
    try:
        plan = S.DenseQ6K(gguf_tensors, a.checkpoint)
    except S.ConvertError as e:
        die(str(e))
    if not plan.plan:
        die(f"{src} has no Q8_0 dense projection to requantize")
    order = sorted(gguf_tensors, key=lambda n: gguf_tensors[n]["offset"])
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            for name in base.names():
                if name == "meta":
                    continue
                if name != "gguf":
                    off, size = base.section(name)
                    job.file(name, src, off, size)
                    continue
                t = time.time()
                parts, sizes = [], {}
                for n in order:
                    info = tensors[n]
                    if n in plan.plan:
                        sizes[n] = plan.nbytes(info)
                        parts.append(Stream(sizes[n], plan.chunks(n, info, str(src), gguf_off, pool)))
                    else:
                        sizes[n] = info["bytes"]
                        parts.append((str(src), gguf_off + info["offset"], info["bytes"]))
                offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
                job._report("gguf", w.entries[-1][2], time.time() - t)
            new = {n: dict(tensors[n]) for n in tensors}
            for n, o in zip(order, offs):
                new[n]["offset"] = o
                if n in plan.plan:
                    new[n].update({"type": "Q6_K", "type_id": 14, "bytes": sizes[n]})
            meta["tensors"] = new
            meta["converter"] = {"tool": "tools/convert/convert.py"}
            meta["dense_requant"] = {
                "from": {"path": src.name, "size": src.stat().st_size,
                         "fingerprint_sha256_first_last_64mib_and_size": fingerprint(src)},
                "to": "Q6_K", "source": "checkpoint BF16" if a.checkpoint else "pack Q8_0 values (two roundings)",
                "tensors": sorted(plan.plan), "max_bf16_to_q8_0_steps": plan.worst,
                "method": "least-squares 16-value group scales, 8-bit group scales, fp16 super-scale"}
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
    print(f"done: {len(job.rows)} sections, {len(plan.plan)} tensors to Q6_K, {out.stat().st_size / (1 << 30):.3f} GiB,"
          f" max BF16-to-Q8_0 distance {plan.worst:.3f} steps -> {out}")
