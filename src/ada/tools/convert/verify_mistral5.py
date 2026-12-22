"""Read a mistral5 pack built from Mistral's consolidated release back against that release: this file as a command, or
tools/convert/convert.py --verify PACK --checkpoint DIR.

  * every section's SHA-256 (the header's) against its bytes, and the section alignments;
  * the release's files (names, sizes, fingerprints), `params.json` and `tekken.json` against what the meta records;
  * the tensor table against the plan the converter makes of the release (names, types, shapes, sizes, offsets);
  * every tensor of `gguf` and every expert of `experts` against the conversion repeated from the release (the roundings
    are deterministic), the experts layout and the tokenizer sections against theirs.
Writes nothing; returns True when everything agrees. Needs numpy.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import pathlib
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint_mistral5 as M  # noqa: E402
import convert_job  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import SECTION_ALIGN, TENSOR_ALIGN, ModelFile  # noqa: E402


def verify(pack: str, checkpoint: str, workers: int = 16) -> bool:
    import hashlib
    import tokenizer
    t0 = time.time()
    problems: list[str] = []

    def bad(msg):
        problems.append(msg)
        print("  FAIL", msg, flush=True)

    m = ModelFile(pack)
    meta = json.loads(m.read("meta"))
    if meta.get("arch") != M.ARCH:
        raise S.ConvertError(f"{pack}: arch {meta.get('arch')!r}, not {M.ARCH}")
    ck = M.Checkpoint(checkpoint)
    print(f"{pack}: {len(m.names())} sections, {m.total_bytes} bytes; release {len(ck.files)} shards, {len(ck.t)} tensors")
    for n in m.names():
        off, size = m.section(n)
        ok = m.verify(n)
        print(f"  {n:<24} {off:>16} {size:>16}  {'sha256 ok' if ok else 'sha256 MISMATCH'}")
        if not ok or off % SECTION_ALIGN:
            bad(f"section {n}: " + ("checksum differs" if not ok else "not 2 MiB aligned"))

    # the release the pack names
    have = {s["path"]: s for s in meta.get("sources", [])}
    for p in ck.files:
        s = have.pop(p.name, None)
        if s is None:
            bad(f"{p.name}: not a source of the pack")
        elif s["size"] != p.stat().st_size or s["fingerprint_sha256_first_last_64mib_and_size"] != convert_job.fingerprint(p):
            bad(f"{p.name}: differs from the source the pack records")
    for name in have:
        bad(f"{name}: a source of the pack the release lacks")
    for key, f in (("params_sha256", "params.json"), ("tekken_sha256", "tekken.json")):
        if meta["checkpoint"][key] != hashlib.sha256((ck.dir / f).read_bytes()).hexdigest():
            bad(f"{f}: differs from the one the pack was built from")
    if meta.get("params") != ck.params:
        bad("meta.params differs from params.json")

    # the tensor table against the plan
    g = M.Geometry(ck.params)
    vision = any(n.startswith("v.") for n in meta["tensors"])
    plan = M.Plan(ck, g, vision)
    experts = M.Experts(ck, g)
    if [i[0] for i in plan.items] != list(meta["tensors"]):
        bad("the tensor table's names or order differ from the release's plan")
    kv = M.model_kv(ck, g, meta["name"], vision)

    gpath, goff, _ = m.at("gguf")
    epath, eoff, _ = m.at("experts")
    gmap = np.memmap(gpath, dtype=np.uint8, mode="r")
    emap = np.memmap(epath, dtype=np.uint8, mode="r")

    def same(label, got: bytes, at_map, at):
        want = at_map[at:at + len(got)]
        if len(want) != len(got) or not np.array_equal(np.frombuffer(got, np.uint8), want):
            bad(f"{label}: bytes differ from the conversion of the release")
            return False
        return True

    if m.read("experts.layout") != experts.layout_text():
        bad("experts.layout differs from the release's")
    with tempfile.TemporaryDirectory() as tmp, M.drain_on_convert_error(multiprocessing.Pool(max(1, workers))) as pool:
        tokenizer.extract_metadata(kv, pathlib.Path(tmp))   # as the converter does: it adds the tokenizer's keys to kv
        if kv != meta["gguf_kv"]:
            bad("meta.gguf_kv differs from the one the release gives")
        for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
            if m.read(f"tokenizer/{p.name}") != p.read_bytes():
                bad(f"tokenizer/{p.name}: differs from the release's")
        at = eoff
        for blob in S.bounded_imap(pool, M._job, experts.jobs(), 8):
            if isinstance(blob, str):
                raise S.ConvertError(blob)
            same("experts", blob, emap, at) or bad_stop(problems)
            at += len(blob)
        if at - eoff != experts.total:
            bad(f"experts: {at - eoff} bytes verified, the layout has {experts.total}")
        print(f"  experts: {experts.total} bytes repeated from the release", flush=True)
        for name, type_name, shape, fn, how in plan.items:
            t = meta["tensors"].get(name)
            nbytes = M.Plan.type_bytes(type_name, shape)
            if t is None or t["type"] != type_name or t["shape"] != list(reversed(shape)) or t["bytes"] != nbytes:
                bad(f"{name}: type, shape or size differs from the plan")
                continue
            if t["offset"] % TENSOR_ALIGN:
                bad(f"{name}: not aligned")
            if isinstance(fn, tuple):
                at = goff + t["offset"]
                for blob in S.bounded_imap(pool, M._job, plan.mx_jobs(fn), 8):
                    if isinstance(blob, str):
                        raise S.ConvertError(f"{name}: {blob}")
                    if not same(name, blob, gmap, at):
                        break
                    at += len(blob)
            else:
                same(name, fn(), gmap, goff + t["offset"])
        print(f"  gguf: {len(plan.items)} tensors repeated from the release", flush=True)
    print(f"{'OK' if not problems else 'FAILED: %d problems' % len(problems)} ({time.time() - t0:.0f} s)")
    return not problems


def bad_stop(problems):
    """A first mismatch in the experts is enough: the rest would only repeat it."""
    raise S.ConvertError(f"{len(problems)} problem(s); stopped at the first expert that differs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack")
    ap.add_argument("--checkpoint", required=True, help="the release directory the pack was built from")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    try:
        sys.exit(0 if verify(a.pack, a.checkpoint, a.workers) else 1)
    except S.ConvertError as e:
        print("error:", e, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
