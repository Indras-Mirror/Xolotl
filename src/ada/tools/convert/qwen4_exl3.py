#!/usr/bin/env python3
"""Qwen4-Exp or Qwen3.5 MoE (MiniCPM-o) with EXL3 experts of mixed bitrates: a base pack's other sections + an EXL3 sidecar -> a .xolotl pack.

    python3 tools/convert/qwen4_exl3.py --base Qwen4-35B-A3B.xolotl --exl3 DIR --out OUT.xolotl [--name NAME] [--check N]

--base      a qwen4exp or qwen35moe pack (Basalt's too); everything but its experts is copied byte for byte
--exl3      experts.exl3 and exl3_experts.txt ("layer expert offset bytes gate_k2 up_k2 down_k2 cb"), records as in mistral5_exl3.py

experts.layout v8: every expert has its own line, its blob [gate | up | down] with output-major tiles, then fp16 suh_g svh_g suh_u
svh_u suh_d svh_d. A layer's own line carries its widest expert's types.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import exl3 as X  # noqa: E402
from mistral5_exl3 import record  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

EXL3 = 160
RATES = (3, 4, 5, 6, 7, 8, 10, 12)   # the kernels' (EXL3_GATELESS_RATES), in half bits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--exl3", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--name", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--check", type=int, default=16, help="experts decoded and compared with their records (default 16)")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("--out: a new file")
    t0, base = time.time(), ModelFile(a.base)
    meta = json.loads(base.read("meta"))
    kv = meta["gguf_kv"]
    arch = kv.get("general.architecture")
    if arch not in ("qwen4exp", "qwen35moe"):
        raise SystemExit(f"{a.base} is a {arch} pack")
    if arch == "qwen35moe" and "mtp/experts" in base.names():
        raise SystemExit(f"{a.base}: a qwen35moe pack with a drafter layer, whose experts would stay NVFP4")
    n_layers, n_expert, n, ff = (int(kv[f"{arch}.{k}"]) for k in
                                 ("block_count", "expert_count", "embedding_length", "expert_feed_forward_length"))
    x3, table = np.memmap(a.exl3 / "experts.exl3", np.uint8, "r"), {}
    for ln in (a.exl3 / "exl3_experts.txt").read_text().splitlines():
        if ln and ln[0] != "#":
            l, e, off, by, kg, ku, kd, _cb = (int(v) for v in ln.split())
            if kg != ku or kg not in RATES or kd not in RATES:
                raise SystemExit(f"expert {l}/{e}: bitrates {kg}/{ku}/{kd} (half bits)")
            table[l, e] = (off, by, kg, kd)
    if set(table) != {(l, e) for l in range(n_layers) for e in range(n_expert)}:
        raise SystemExit(f"{a.exl3}: not {n_layers} layers of {n_expert} experts")
    size = {k: n * ff * (2 * v[2] + v[3]) // 16 + 6 * (n + ff) for k, v in table.items()}
    lines, at = [], 0
    for l in range(n_layers):
        w = max(range(n_expert), key=lambda e: size[l, e])
        lines.append(f"{l} {EXL3 + table[l, w][2]} {EXL3 + table[l, w][3]} {at} {size[l, w]} {EXL3 + table[l, w][2]}\n")
        for e in range(n_expert):
            _, _, kg, kd = table[l, e]
            lines.append(f"e {l} {e} {EXL3 + kg} {EXL3 + kd} {EXL3 + kg} {size[l, e]}\n")
            at += size[l, e]
    layout = (f"# experts v8: layer gu_type d_type offset max_blob_bytes up_type; e layer expert gu_type d_type up_type blob_bytes "
              f"(n_expert {n_expert}, total {at}); EXL3 mul1 is 160 + 2 K\n" + "".join(lines)).encode()

    def matrices(key):
        off, by, kg, kd = table[key]
        p = off
        for k, m, k2 in ((n, ff, kg), (n, ff, kg), (ff, n, kd)):
            su, sv, t, used = record(x3, p, k, m, k2)
            yield su, sv, t
            p += used
        if p - off != by:
            raise SystemExit(f"expert {key}: {p - off} record bytes, the table says {by}")

    def blob(key) -> bytes:
        mats, vecs = [], []
        for su, sv, t in matrices(key):
            mats.append(np.ascontiguousarray(t.transpose(1, 0, 2)))
            vecs += [su, sv]
        out = b"".join(q.tobytes() for q in mats + vecs)
        if len(out) != size[key]:
            raise SystemExit(f"expert {key}: {len(out)} bytes, planned {size[key]}")
        return out

    keys = [(l, e) for l in range(n_layers) for e in range(n_expert)]
    for i in np.random.default_rng(0).choice(len(keys), min(a.check, len(keys)), replace=False):
        key, pos = keys[int(i)], 0
        b = np.frombuffer(blob(key), np.uint8)
        for _, _, t in matrices(key):
            got = b[pos:pos + t.nbytes].view("<u2").reshape(t.shape[1], t.shape[0], -1).transpose(1, 0, 2)
            if not np.array_equal(X.reconstruct(np.ascontiguousarray(got[:32])), X.reconstruct(np.ascontiguousarray(t[:32]))):
                raise SystemExit(f"expert {key}: the blob does not decode to its record")
            pos += t.nbytes
    mix = Counter((v[2] / 2, v[3] / 2) for v in table.values())
    print(f"{at / 2**30:.2f} GiB of experts,", ", ".join(f"{g:g}/{d:g} bits {c}" for (g, d), c in mix.most_common()), flush=True)
    partial = a.out.with_name("." + a.out.name + ".partial")
    w = ModelWriter(str(partial))
    with ThreadPoolExecutor(a.workers) as pool:
        for s in base.names():
            if s == "experts":
                if w.add_chunks(s, (b"".join(pool.map(blob, keys[i:i + 64])) for i in range(0, len(keys), 64))) != at:
                    raise SystemExit("experts: not the planned bytes")
            elif s == "experts.layout":
                w.add_bytes(s, layout)
            elif s == "meta":
                meta.update(format="xolotl", name=a.name or a.out.stem, converter={"tool": "tools/convert/qwen4_exl3.py"},
                            base={"name": meta.get("name"), "sources": meta.get("sources")},
                            sources=[{"file": p.name, "bytes": p.stat().st_size} for p in (pathlib.Path(a.base), a.exl3 / "experts.exl3")],
                            experts_exl3={"experts": len(keys), "codebook": "mul1"})
                w.add_bytes(s, json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
            else:
                p, off, nb = base.at(s)
                w.add_file(s, p, off, nb)
    w.close()
    partial.rename(a.out)
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e9:.2f} GB), {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
