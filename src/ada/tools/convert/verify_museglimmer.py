"""Read a museglimmer pack back against Meta's NVFP4 release it was built from: this file as a command, or
tools/convert/convert.py --verify PACK --checkpoint DIR.

  * every section's SHA-256 (the header's) against its bytes, and the section alignments;
  * the release's shards (names, sizes, fingerprints) and config.json against what the meta records;
  * the tensor table against the plan the converter makes of the release (names, types, shapes, sizes, offsets);
  * every tensor of `gguf` against the conversion repeated from the release (bytes moved, never rounded), the metadata and
    the tokenizer sections against theirs;
  * the release's bits, independently of the converter: every pack tensor's moves undone (the stacked matrices split, the
    zero padding rows checked and dropped, the block scales taken back out of their tiles) and compared byte for byte with
    the release's tensors, and every text and vision tensor of the release found in the pack;
  * with --drafter DIR (the pack carries dflash.*), the drafter release likewise: its file and config against the meta,
    every dflash.* tensor repeated from it, and every drafter tensor byte for byte.
Writes nothing; returns True when everything agrees. Needs numpy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint_museglimmer as M  # noqa: E402
import checkpoint_museglimmer_drafter as D  # noqa: E402
import checkpoint_museglimmer_vision as V  # noqa: E402
import convert_job  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import SECTION_ALIGN, TENSOR_ALIGN, ModelFile, Stream  # noqa: E402


def verify(pack: str, checkpoint: str, drafter: str | None = None) -> bool:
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
    print(f"{pack}: {len(m.names())} sections, {m.total_bytes} bytes; release {len(ck.shards)} shards, {len(ck.t)} tensors")
    for n in m.names():
        off, size = m.section(n)
        ok = m.verify(n)
        print(f"  {n:<24} {off:>16} {size:>16}  {'sha256 ok' if ok else 'sha256 MISMATCH'}")
        if not ok or off % SECTION_ALIGN:
            bad(f"section {n}: " + ("checksum differs" if not ok else "not 2 MiB aligned"))

    have = {s["path"]: s for s in meta.get("sources", [])}
    for p in ck.shards:
        s = have.pop(p.name, None)
        if s is None:
            bad(f"{p.name}: not a source of the pack")
        elif s["size"] != p.stat().st_size or s["fingerprint_sha256_first_last_64mib_and_size"] != convert_job.fingerprint(p):
            bad(f"{p.name}: differs from the source the pack records")
    for name in have:
        bad(f"{name}: a source of the pack the release lacks")
    if meta["checkpoint"]["config_sha256"] != hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest():
        bad("config.json: differs from the one the pack was built from")

    dck = None
    if ("drafter" in meta) != bool(drafter):
        bad("the pack carries a drafter: give --drafter DIR" if drafter is None else "the pack carries no drafter")
    elif drafter:
        dck = M.Checkpoint(drafter, single=True)
        rec = meta["drafter"]
        if rec["config_sha256"] != hashlib.sha256((dck.dir / "config.json").read_bytes()).hexdigest():
            bad("drafter config.json: differs from the one the pack was built from")
        dh = {s["path"]: s for s in rec.get("sources", [])}
        for p in dck.shards:
            s = dh.pop(p.name, None)
            if s is None or s["size"] != p.stat().st_size or \
                    s["fingerprint_sha256_first_last_64mib_and_size"] != convert_job.fingerprint(p):
                bad(f"drafter {p.name}: differs from the source the pack records")
        for name in dh:
            bad(f"drafter {name}: a source of the pack the drafter release lacks")
    g = M.Geometry(ck)
    plan = M.Plan(ck, g, dck)
    if [it[0] for it in plan.items] != list(meta["tensors"]):
        bad("the tensor table's names or order differ from the release's plan")
    kv = M.model_kv(ck, g, meta["name"], plan.dg)
    gpath, goff, _ = m.at("gguf")
    gmap = np.memmap(gpath, dtype=np.uint8, mode="r")
    with tempfile.TemporaryDirectory() as tmp:
        tokenizer.extract_metadata(kv, pathlib.Path(tmp))   # as the converter does: it adds the tokenizer's keys to kv
        if kv != meta["gguf_kv"]:
            bad("meta.gguf_kv differs from the one the release gives")
        for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
            if m.read(f"tokenizer/{p.name}") != p.read_bytes():
                bad(f"tokenizer/{p.name}: differs from the release's")
    for it in plan.items:
        name, type_name, ne = it[0], it[1], it[2]
        t = meta["tensors"].get(name)
        nbytes = M.Plan.type_bytes(type_name, ne)
        if t is None or t["type"] != type_name or t["shape"] != list(ne) or t["bytes"] != nbytes:
            bad(f"{name}: type, shape or size differs from the plan")
            continue
        if t["offset"] % TENSOR_ALIGN:
            bad(f"{name}: not aligned")
        got = plan.tensor_bytes(it)
        at = goff + t["offset"]
        for blob in (got.chunks if isinstance(got, Stream) else [got]):
            if not np.array_equal(np.frombuffer(blob, np.uint8), gmap[at:at + len(blob)]):
                bad(f"{name}: bytes differ from the release's")
                break
            at += len(blob)
        else:
            if at - goff - t["offset"] != nbytes:
                bad(f"{name}: {at - goff - t['offset']} bytes repeated, the table has {nbytes}")
    print(f"  gguf: {len(plan.items)} tensors repeated from the release", flush=True)
    n_src = release_bits(meta, gmap, goff, ck, bad, dck)
    print(f"  bits: {n_src} release tensors byte-identical in the pack", flush=True)
    print(f"{'OK' if not problems else 'FAILED: %d problems' % len(problems)} ({time.time() - t0:.0f} s)")
    return not problems


def untile(planes: np.ndarray, R: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    """An NVFP4_PLANES matrix's bytes -> its code rows [R][K/2] and its block scales [R][K/16], the tiles undone."""
    codes = planes[:R * K // 2].reshape(R, K // 2)
    t = planes[R * K // 2:].reshape(R // 128, K // 64, 32, 4, 4)       # [row block][group block][r % 32][(r % 128) / 32][g % 4]
    return codes, np.ascontiguousarray(t.transpose(0, 3, 2, 1, 4)).reshape(R, K // 16)


def release_bits(meta: dict, gmap, goff: int, ck, bad, dck=None) -> int:
    """Each release tensor a pack tensor holds, rebuilt from the pack's bytes alone and compared with the release's."""
    covered = set()

    def tensor(name):
        t = meta["tensors"][name]
        return gmap[goff + t["offset"]:goff + t["offset"] + t["bytes"]], t

    def same(src, got: np.ndarray):
        covered.add(src)
        want = np.frombuffer(ck.raw(src), np.uint8)
        if want.size != got.size or not np.array_equal(want, got.reshape(-1)):
            bad(f"{src}: the pack's bytes differ from the release's")

    for name, t in meta["tensors"].items():
        how = t.get("how")
        if name.startswith("dflash."):
            continue                                  # the drafter's, below
        if name.startswith("v."):
            continue                                  # the vision tower's, below
        if t["type"] == "NVFP4_PLANES":
            continue                                  # with its .scale below
        if how == "as_stored":
            src = {"output_norm.weight": M.TEXT + "norm.weight"}.get(name)
            if src is None:
                l, rest = name[4:].split(".", 1)
                L = f"{M.TEXT}layers.{l}."
                src = {"attn_norm.weight": L + "input_layernorm.weight",
                       "post_attention_norm.weight": L + "post_attention_layernorm.weight",
                       "ffn_norm.weight": L + "pre_feedforward_layernorm.weight",
                       "post_ffw_norm.weight": L + "post_feedforward_layernorm.weight",
                       "ffn_gate.input_scale": L + "mlp.gate_proj.input_scale",
                       "ffn_up.input_scale": L + "mlp.up_proj.input_scale",
                       "ffn_down.input_scale": L + "mlp.down_proj.input_scale"}.get(rest)
            if src is None:
                bad(f"{name}: no release tensor of that name")
                continue
            same(src, tensor(name)[0])
        elif how == "weight_scale_2":
            base = name[:-len(".scale")]
            b, wt = tensor(base + ".weight")
            K, R = wt["shape"]
            if base == "token_embd":
                srcs = [M.TEXT + "embed_tokens"]
            elif base == "output":
                srcs = ["lm_head"]
            else:
                l, rest = base[4:].split(".", 1)
                L = f"{M.TEXT}layers.{l}."
                srcs = {"attn_qgkv": [L + "self_attn." + n for n in M.QGKV], "attn_output": [L + "self_attn.o_proj"],
                        "ffn_gate": [L + "mlp.gate_proj"], "ffn_up": [L + "mlp.up_proj"],
                        "ffn_down": [L + "mlp.down_proj"]}[rest]
            s2 = tensor(name)[0]
            for src in srcs:
                same(src + ".weight_scale_2", s2)     # one tensor scale, every stacked matrix's
            codes, scales = untile(np.asarray(b), R, K)
            at = 0
            for src in srcs:
                r = ck.t[src + ".weight"][3][0]
                same(src + ".weight", codes[at:at + r])
                same(src + ".weight_scale", scales[at:at + r])
                at += r
            if codes[at:].any() or scales[at:].any():
                bad(f"{base}: padding rows that are not zero")
        else:
            bad(f"{name}: an unknown move {how!r}")
    text = {k for k in ck.t if k.startswith((M.TEXT, "lm_head"))}
    for k in sorted(text - covered)[:8]:
        bad(f"{k}: a release text tensor the pack lacks")
    V.release_bits(meta, tensor, ck, same, bad, untile)
    vision = V.release_names(ck)
    for k in sorted(vision - covered)[:8]:
        bad(f"{k}: a release vision tensor the pack lacks")
    n = len(covered)
    if dck is not None:
        n += len(D.release_bits(meta, tensor, dck, bad, untile))
    elif any(k.startswith("dflash.") for k in meta["tensors"]):
        bad("dflash.* tensors without a drafter release to compare them with")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack")
    ap.add_argument("--checkpoint", required=True, help="the release directory the pack was built from")
    ap.add_argument("--drafter", help="the drafter release directory the pack's dflash.* tensors were built from")
    a = ap.parse_args()
    try:
        sys.exit(0 if verify(a.pack, a.checkpoint, a.drafter) else 1)
    except S.ConvertError as e:
        print("error:", e, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
