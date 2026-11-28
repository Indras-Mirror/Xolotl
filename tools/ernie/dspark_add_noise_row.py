#!/usr/bin/env python3
"""dspark_add_noise_row.py - add `dspark.noise_embd.weight` (F32 [n_embd]) to an existing ERNIE DSpark sidecar.

The DSpark block is [anchor, noise x (B-1)].  The checkpoint embeds the noise token (config dspark_noise_token_id,
1024) to a row of norm ~3e-5; the stages' norms rescale it into a learned direction.  A quantized trunk token_embd
(Q8_0: the fp16 block scale underflows) decodes that row to zeros, which leaves every noise slot empty: the drafts
past slot 0 fall back to the Markov head alone (29 Nov: tools/ernie/dspark_ref.py reproduced the engine's drafts
exactly once the reference zeroed the row).  New conversions (ernie_gguf.py --dspark-out) write the row; this adds it
to sidecars made before that, without re-converting: the header is rewritten with one more tensor and the tensor
data is copied verbatim (offsets are relative to the data start, so they stay valid).

    python3 tools/ernie/dspark_add_noise_row.py SRC_FP8_DIR IN.gguf OUT.gguf
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ernie_gguf import Store  # noqa: E402

NAME = "dspark.noise_embd.weight"
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class R:
    def __init__(self, f):
        self.f = f

    def u32(self):
        return struct.unpack("<I", self.f.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.f.read(8))[0]

    def s(self):
        return self.f.read(self.u64()).decode()

    def value(self, t):
        if t in SCALAR:
            b = self.f.read(SCALAR[t])
            return struct.unpack({1: "<B", 2: "<H", 4: "<I", 8: "<Q"}[len(b)], b)[0] if t not in (6, 12) else \
                struct.unpack("<f" if t == 6 else "<d", b)[0]
        if t == 8:
            return self.s()
        if t == 9:
            et, n = self.u32(), self.u64()
            return [self.value(et) for _ in range(n)]
        raise ValueError(f"GGUF value type {t}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="FP8 masters dir (config.json + safetensors)")
    ap.add_argument("inp")
    ap.add_argument("out")
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    noise = int(cfg.get("dspark_noise_token_id", 1024))

    with open(a.inp, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit("not a GGUF")
        r = R(f)
        ver = r.u32()
        nt, nkv = r.u64(), r.u64()
        kv0 = f.tell()
        meta = {}
        for _ in range(nkv):
            k = r.s()
            meta[k] = r.value(r.u32())
        kv1 = f.tell()
        infos = []
        for _ in range(nt):
            name = r.s()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            infos.append((name, dims, r.u32(), r.u64()))
        ti1 = f.tell()
        f.seek(kv0)
        kv_raw = f.read(kv1 - kv0)
        ti_raw = f.read(ti1 - kv1)
    if any(n == NAME for n, *_ in infos):
        raise SystemExit(f"{a.inp} already has {NAME}")
    align = int(meta.get("general.alignment", 32))
    D = None
    for n, dims, _t, _o in infos:
        if n == "dspark.main_norm.weight":
            D = int(dims[0])
    if D is None:
        raise SystemExit("no dspark.main_norm.weight: not an ERNIE DSpark sidecar")
    old_start = (ti1 + align - 1) // align * align
    old_data = os.path.getsize(a.inp) - old_start

    row = Store(a.src).f32("model.embed_tokens.weight", noise, noise + 1).reshape(-1).astype("<f4")
    if row.size != D:
        raise SystemExit(f"embedding row {row.size} != n_embd {D}")
    print(f"noise token {noise}: row norm {np.linalg.norm(row):.3e}, max |x| {np.abs(row).max():.3e}")

    new_off = (old_data + align - 1) // align * align
    nb = NAME.encode()
    info = struct.pack("<Q", len(nb)) + nb + struct.pack("<I", 1) + struct.pack("<Q", D) + struct.pack("<I", 0) + \
        struct.pack("<Q", new_off)
    hdr = b"GGUF" + struct.pack("<IQQ", ver, nt + 1, nkv) + kv_raw + ti_raw + info
    hdr += b"\0" * ((-len(hdr)) % align)
    tmp = a.out + ".partial"
    with open(a.inp, "rb") as fi, open(tmp, "wb") as fo:
        fo.write(hdr)
        fi.seek(old_start)
        left = old_data
        while left:
            b = fi.read(min(left, 64 << 20))
            if not b:
                raise SystemExit("short read")
            fo.write(b)
            left -= len(b)
        fo.write(b"\0" * (new_off - old_data))
        fo.write(row.tobytes())
        fo.flush()
        os.fsync(fo.fileno())
    os.rename(tmp, a.out)
    print(f"wrote {a.out}: {nt + 1} tensors (+{NAME})")


if __name__ == "__main__":
    main()
