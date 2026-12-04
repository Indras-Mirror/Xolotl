"""tools/mtp_local.py - the MTP block's `mtp.*` tensors from a LOCAL safetensors checkpoint, in tools/mtp_fetch.py's layout.

    python tools/mtp_local.py --model <checkpoint dir with model.safetensors.index.json> --out DIR
    python tools/mtp_pack.py --src DIR --experts q2_0 --out DIR/mtp-q2_0.gguf
    python tools/mtp_rt.py --gguf DIR/mtp-q2_0.gguf --out DIR/rt          -> strata --mtp DIR/rt

For a checkpoint already on disk (e.g. Qwen/Qwen4-35B-A3B) instead of HTTP range reads: one raw little-endian file per
tensor plus `mtp-manifest.json` (name, dtype, shape, file, source shard, sha256), the same files mtp_fetch.py writes.
BF16 tensors only (what mtp_pack.py reads).  Nothing here runs a model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="mtp.")
    a = ap.parse_args()
    model, out = Path(a.model), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wmap = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted({v for k, v in wmap.items() if k.startswith(a.prefix)})
    if not shards:
        print(f"no {a.prefix}* tensors in {model}", file=sys.stderr)
        return 2
    manifest = []
    for s in shards:
        with open(model / s, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
            base = 8 + n
            for name, v in sorted(hdr.items()):
                if not name.startswith(a.prefix):
                    continue
                if v["dtype"] != "BF16":
                    print(f"{name}: dtype {v['dtype']}, mtp_pack.py reads BF16 only", file=sys.stderr)
                    return 3
                b0, b1 = v["data_offsets"]
                f.seek(base + b0)
                raw = f.read(b1 - b0)
                fn = name.replace("/", "_") + ".bf16"
                (out / fn).write_bytes(raw)
                manifest.append({"name": name, "dtype": "BF16", "shape": v["shape"], "file": fn, "shard": s,
                                 "sha256": hashlib.sha256(raw).hexdigest()})
                print(f"{name} {v['shape']} {len(raw) / 1e6:.1f} MB", flush=True)
    (out / "mtp-manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(manifest)} tensors -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
