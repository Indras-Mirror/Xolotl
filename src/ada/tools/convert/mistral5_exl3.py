#!/usr/bin/env python3
"""A Mistral 5 Nano pack with per-expert EXL3: the routed experts an XQ-EXL3 sidecar lists take its records, the others
keep the base pack's MXFP4 blobs. Every other section is copied from the base pack byte for byte.

    python3 tools/convert/mistral5_exl3.py --base Nano-MXFP4.xolotl --exl3 DIR --out Nano-XQ-EXL3.xolotl [--check 24]

DIR holds experts.exl3 and exl3_experts.txt ("moe expert offset bytes w1_k2 w2_k2 cb"; an unlisted expert stays MXFP4).
A record is a 16-byte header {"EXL3", u16 2K, u16 codebook, u32 k, u32 n}, suh fp16 [k], svh fp16 [n], the trellis u16
[k/16][n/16][16 K], padded to 256 bytes; w1 (latent -> hidden) then w2 (hidden -> latent).

The gateless blob the engine reads is [up | down | suh_u svh_u suh_d svh_d], each matrix output-major (tile (kt, nt) at
nt * k/16 + kt): the tiles move, no bit of them changes. Type id 160 + 2 K. experts.layout is version 8: a layer line, then
one `e` line per expert.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import exl3 as X  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

TYPE_MXFP4, TYPE_EXL3 = 39, 160


def record(buf: np.ndarray, at: int, want_k: int, want_n: int, want_k2: int):
    """(suh, svh, trellis [k/16, n/16, words], record bytes) of the record at `at`."""
    h = buf[at:at + 16]
    k2, cb = (int(v) for v in h[4:8].view("<u2"))
    k, n = (int(v) for v in h[8:16].view("<u4"))
    if h[:4].tobytes() != b"EXL3" or (k, n, k2) != (want_k, want_n, want_k2) or cb != 2 or k2 not in X.K2_VALID:
        raise SystemExit(f"a record at {at}: k {k} n {n} 2K {k2} codebook {cb}, expected {want_k} {want_n} {want_k2} mul1")
    p = at + 16
    suh = buf[p:p + 2 * k]
    svh = buf[p + 2 * k:p + 2 * (k + n)]
    t0, tb = p + 2 * (k + n), k * n * k2 // 16
    if not (np.isfinite(suh.view("<f2")).all() and np.isfinite(svh.view("<f2")).all()):
        raise SystemExit(f"a record at {at}: a scale is not finite")
    return suh, svh, buf[t0:t0 + tb].view("<u2").reshape(k // 16, n // 16, 8 * k2), (16 + 2 * (k + n) + tb + 255) // 256 * 256


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--exl3", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--name", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--check", type=int, default=24, help="experts decoded from both files and compared")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    base = ModelFile(a.base)
    meta = json.loads(base.read("meta"))
    kv = meta["gguf_kv"]
    E, LT, F = (int(kv["mistral5." + k]) for k in ("expert_count", "expert_latent_length", "expert_feed_forward_length"))
    layers = [[int(v) for v in ln.split()[:5]] for ln in base.read("experts.layout").decode().splitlines() if ln and ln[0] != "#"]
    src, src_off, _ = base.at("experts")
    table = {}
    for ln in (a.exl3 / "exl3_experts.txt").read_text().splitlines():
        if ln and ln[0] != "#":
            l, e, off, by, k1, k2, _cb = (int(v) for v in ln.split())
            table[l, e] = (off, by, k1, k2)
    vec = 4 * (LT + F)
    lines, plan, at, n_x3 = [], [], 0, 0
    for l, gu, dt, off, blob in layers:
        if (gu, dt) != (TYPE_MXFP4, TYPE_MXFP4):
            raise SystemExit(f"layer {l}: the base pack's experts are not MXFP4")
        rows, big, start = [], 0, at
        for e in range(E):
            x = table.get((l, e))
            size, t1, t2 = (blob, gu, dt) if x is None else (LT * F * (x[2] + x[3]) // 16 + vec, TYPE_EXL3 + x[2], TYPE_EXL3 + x[3])
            n_x3 += x is not None
            rows.append(f"e {l} {e} {t1} {t2} {t1} {size}\n")
            plan.append((l, e, off + e * blob, blob, x, size))
            big = max(big, size)
            at += size
        lines.append(f"{l} {gu} {dt} {start} {big} {gu}\n" + "".join(rows))
    if n_x3 != len(table):
        raise SystemExit(f"{len(table) - n_x3} sidecar experts are not in the pack")
    head = (f"# experts v8: layer gu_type d_type offset max_blob_bytes up_type; e layer expert gu_type d_type up_type blob_bytes "
            f"(n_expert {E}, total {at}); gateless EXL3 mul1 (160 + 2 K) blobs end in fp16 suh_u svh_u suh_d svh_d\n")
    x3, bs = np.memmap(a.exl3 / "experts.exl3", np.uint8, "r"), np.memmap(src, np.uint8, "r")

    def blob_of(p) -> bytes:
        _l, _e, off, blob, x, size = p
        if x is None:
            return bs[src_off + off:src_off + off + blob].tobytes()
        su, sv, tu, n1 = record(x3, x[0], LT, F, x[2])
        du, dv, td, n2 = record(x3, x[0] + n1, F, LT, x[3])
        if n1 + n2 != x[1]:
            raise SystemExit(f"expert {_l}/{_e}: {n1 + n2} record bytes, the table says {x[1]}")
        out = b"".join([np.ascontiguousarray(tu.transpose(1, 0, 2)).tobytes(), np.ascontiguousarray(td.transpose(1, 0, 2)).tobytes(),
                        su.tobytes(), sv.tobytes(), du.tobytes(), dv.tobytes()])
        if len(out) != size:
            raise SystemExit(f"expert {_l}/{_e}: {len(out)} bytes, planned {size}")
        return out

    rng = np.random.default_rng(0)
    exl3s = [p for p in plan if p[4] is not None]
    for i in rng.choice(len(exl3s), min(a.check, len(exl3s)), replace=False):
        p = exl3s[int(i)]
        b = np.frombuffer(blob_of(p), np.uint8)
        _, _, tu, n1 = record(x3, p[4][0], LT, F, p[4][2])
        _, _, td, _ = record(x3, p[4][0] + n1, F, LT, p[4][3])
        cut = LT * F * p[4][2] // 16
        ours = (b[:cut].view("<u2").reshape(F // 16, LT // 16, -1), b[cut:cut + LT * F * p[4][3] // 16].view("<u2").reshape(LT // 16, F // 16, -1))
        for got, want in zip(ours, (tu, td)):
            if not np.array_equal(X.reconstruct(np.ascontiguousarray(got.transpose(1, 0, 2))), X.reconstruct(want)):
                raise SystemExit(f"expert {p[0]}/{p[1]}: the blob does not decode to its record")
    print(f"{n_x3} EXL3 + {len(plan) - n_x3} MXFP4 experts, {at / 2**30:.2f} GiB; {min(a.check, len(exl3s))} blobs decode to their records", flush=True)

    partial = a.out.with_name("." + a.out.name + ".partial")
    w = ModelWriter(str(partial))
    if a.name:
        meta["name"] = a.name
    meta["experts_exl3"] = {"experts": n_x3, "codebook": "mul1"}
    with ThreadPoolExecutor(a.workers) as pool:
        for s in base.names():
            if s == "experts":
                def chunks():
                    for i in range(0, len(plan), 64):
                        yield b"".join(pool.map(blob_of, plan[i:i + 64]))
                n = w.add_chunks("experts", chunks())
                if n != at:
                    raise SystemExit(f"experts: {n} bytes, planned {at}")
            elif s == "experts.layout":
                w.add_bytes(s, (head + "".join(lines)).encode())
            elif s == "meta":
                w.add_bytes(s, json.dumps(meta, ensure_ascii=False).encode())
            else:
                f, off, n = base.at(s)
                w.add_file(s, f, off, n)
    w.close()
    partial.rename(a.out)
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
