#!/usr/bin/env python3
"""tools/v41/parent_index.py - the STRATA_SHADOW_PARENT index for `ds41_generate --build-shadow`.

One line per routed-expert matrix of the parent DeepSeek-V4.1 checkpoint (FP4 E2M1 codes + E8M0 scales):

    layer expert role rows cols weight_file weight_offset scale_file scale_offset

role 0 = gate (w1), 1 = up (w3), 2 = down (w2); rows x cols are the LOGICAL matrix (cols = 2 x the packed int8 width);
offsets are absolute byte offsets in the safetensors files.  The engine repacks each matrix losslessly to ggml MXFP4.

    python3 tools/v41/parent_index.py --src DIR[:DIR...] --out parent.idx [--layers 0-11,20]

--src: the checkpoint folders (shards may be split over several, as in V41_SRC); --layers: only those layers
(their shards must be present; the others are not opened).
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

ROLES = (("w1", 0), ("w3", 1), ("w2", 2))


def parse_layers(spec: str | None, n: int) -> list[int]:
    if not spec:
        return list(range(n))
    out: set[int] = set()
    for tok in spec.split(","):
        a, _, b = tok.partition("-")
        lo, hi = int(a), int(b or a)
        out.update(range(lo, hi + 1))
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="checkpoint folder(s), ':'-separated")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default=None)
    ap.add_argument("--n-layers", type=int, default=40)
    ap.add_argument("--n-experts", type=int, default=384)
    a = ap.parse_args()
    dirs = [d for d in a.src.split(":") if d]
    wmap = None
    for d in dirs:
        p = os.path.join(d, "model.safetensors.index.json")
        if os.path.exists(p):
            wmap = json.load(open(p))["weight_map"]
            break
    if wmap is None:
        sys.exit("no model.safetensors.index.json in --src")

    def locate(fname: str) -> str:
        for d in dirs:
            p = os.path.join(d, fname)
            if os.path.exists(p):
                return p
        sys.exit(f"shard {fname} not found in --src")

    hdr: dict[str, tuple[int, dict]] = {}

    def header(path: str) -> tuple[int, dict]:
        if path not in hdr:
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr[path] = (8 + n, json.loads(f.read(n)))
        return hdr[path]

    lines = []
    for l in parse_layers(a.layers, a.n_layers):
        for e in range(a.n_experts):
            for w, r in ROLES:
                wn, sn = f"layers.{l}.ffn.experts.{e}.{w}.weight", f"layers.{l}.ffn.experts.{e}.{w}.scale"
                wp, sp = locate(wmap[wn]), locate(wmap[sn])
                wb, wh = header(wp)
                sb, sh = header(sp)
                wt, st = wh[wn], sh[sn]
                if wt["dtype"] != "I8" or st["dtype"] != "F8_E8M0":
                    sys.exit(f"{wn}: unexpected dtypes {wt['dtype']} / {st['dtype']}")
                rows, half = wt["shape"]
                cols = 2 * half
                if st["shape"] != [rows, cols // 32]:
                    sys.exit(f"{sn}: scale shape {st['shape']} != [{rows}, {cols // 32}]")
                lines.append(f"{l} {e} {r} {rows} {cols} {wp} {wb + wt['data_offsets'][0]} {sp} {sb + st['data_offsets'][0]}")
    if any(" " in d for d in dirs):
        # the engine's fscanf reads whitespace-free paths: link shards from a space-free folder instead
        sys.exit("a --src path has a space; symlink the shards into a folder without spaces")
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{a.out}: {len(lines)} matrices, {len(hdr)} shards")
    return 0


if __name__ == "__main__":
    sys.exit(main())
