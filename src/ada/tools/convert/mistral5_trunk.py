#!/usr/bin/env python3
"""A trunk overlay for a Mistral 5 Nano pack: the matrices a fine-tune or a LoRA changes, in the pack's own formats, for XOLOTL_TRUNK. The
pack is not touched and its experts stay as they are, so one file of a few MB to 3 GB stands in for a second pack.

    mistral5_trunk.py --pack NANO.xolotl --tune REPO_OR_DIR --out concise.trunk                    a full fine-tune (Mistral's file layout)
    mistral5_trunk.py --pack NANO.xolotl --lora adapter.safetensors[:SCALE] --out halfwit.trunk    a PEFT LoRA on shared_experts.w1 / w2
    ... --tune REPO_OR_DIR --lora FILE --only-lora --out both.trunk     the LoRA's matrices on top of the tune (load after the tune's file)

--base (the release, a Hugging Face repo or a folder) gives the BF16 weights a LoRA is added to and the release's FP8 scales. Only the
needed byte ranges are read from a repo. --check N rounds N of the release's own matrices the same way and compares them with the pack's.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import struct
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from checkpoint_mistral5 import TYPE_ID, bf16_to_f32, mxfp8_scaled  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

RELEASE = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
PART = 16 << 20
ALIGN = 4096


class Source:
    """A consolidated checkpoint's tensors, from a folder or straight from a Hugging Face repo (range reads)."""

    def __init__(self, where: str, pool: ThreadPoolExecutor):
        self.where, self.pool, self.t = where, pool, {}
        if os.path.isdir(where):
            files = sorted(str(p) for p in pathlib.Path(where).glob("consolidated-*.safetensors"))
        else:
            idx = json.loads(self._get(f"https://huggingface.co/{where}/resolve/main/consolidated.safetensors.index.json", None, None))
            files = [f"https://huggingface.co/{where}/resolve/main/{f}" for f in sorted(set(idx["weight_map"].values()))]
        if not files:
            raise SystemExit(f"{where}: no consolidated-*.safetensors")
        for f, (at, h) in zip(files, pool.map(self._header, files)):
            for name, v in h.items():
                if name != "__metadata__":
                    a, b = v["data_offsets"]
                    self.t[name] = (f, at + a, b - a, v["dtype"], v["shape"])

    @staticmethod
    def _get(f: str, off, n) -> bytes:
        if not f.startswith("https://"):
            with open(f, "rb") as s:
                s.seek(off)
                b = s.read(n)
        else:
            for k in range(6):
                try:
                    h = {"User-Agent": "python"}
                    if off is not None:
                        h["Range"] = f"bytes={off}-{off + n - 1}"
                    with urllib.request.urlopen(urllib.request.Request(f, headers=h), timeout=60) as r:
                        b = r.read()
                    break
                except OSError:
                    if k == 5:
                        raise
                    time.sleep(1 + k)
        if n is not None and len(b) != n:
            raise SystemExit(f"{f}: short read at {off}")
        return b

    def _header(self, f: str):
        n = struct.unpack("<Q", self._get(f, 0, 8))[0]
        return 8 + n, json.loads(self._get(f, 8, n))

    def raw(self, name: str) -> bytes:
        f, off, size, _, _ = self.t[name]
        return b"".join(self.pool.map(lambda a: self._get(f, off + a, min(PART, size - a)), range(0, size, PART)))

    def bf16(self, name: str, shape) -> np.ndarray:
        _, _, _, dt, sh = self.t[name]
        if dt != "BF16" or list(sh) != list(shape):
            raise SystemExit(f"{self.where}: {name} is {dt} {sh}, expected BF16 {list(shape)}")
        return bf16_to_f32(self.raw(name), shape)

    def scales(self, name: str, rows: int, cols: int) -> np.ndarray:
        _, _, _, dt, sh = self.t[name]
        if dt != "F32" or list(sh) != [rows, cols // 32]:
            raise SystemExit(f"{self.where}: {name} is {dt} {sh}")
        return np.frombuffer(self.raw(name), "<f4").reshape(rows, cols // 32)


def matrices(kv: dict) -> tuple[dict, list]:
    """{pack tensor: (release tensors, their rows, columns, own scales)} of the matrices a tune may change, and the mixers' sublayers."""
    g = {k[len("mistral5."):]: v for k, v in kv.items() if k.startswith("mistral5.")}
    H, ff, fx, lt = (int(g[k]) for k in ("embedding_length", "feed_forward_length", "expert_feed_forward_length", "expert_latent_length"))
    heads, n, gk, gv = (int(g["gdp." + k]) for k in ("head_count", "householder_count", "key_length", "value_length"))
    q = int(g["attention.head_count"]) * int(g["attention.key_length"])
    hd, pat, out, mixers = int(g["attention.key_length"]), g["layer_pattern"], {}, []
    for i, c in enumerate(pat):
        p, b, a = f"layers.{i}.", f"blk.{i}.", f"layers.{i}.attention."
        if c == "M":
            out[b + "gdp_in"] = ([a + "wq", a + "wk", a + "wv", a + "wo_gate"], [heads * gk, heads * n * gk, heads * n * gv, heads * gv], H, True)
            out[b + "gdp_out"] = ([a + "wo"], [H], heads * gv, True)
        elif c == "*":
            out[b + "attn_qkv"] = ([a + "wq", a + "wk", a + "wv"], [q, hd, hd], H, False)
            out[b + "attn_out"] = ([a + "wo"], [H], q, False)
        elif c == "-":
            out[b + "ffn_up"] = ([p + "ffn.ffn.w1"], [ff], H, False)
            out[b + "ffn_down"] = ([p + "ffn.ffn.w2"], [H], ff, False)
        if c in "M*":
            mixers.append(i)
            if pat[i + 1:i + 2] == "E":
                out[b + "shexp_up"] = ([p + "shared_experts.w1"], [fx], H, False)
                out[b + "shexp_down"] = ([p + "shared_experts.w2"], [H], fx, False)
                out[b + "moe_lat_down"] = ([p + "routed_expert_down_proj"], [lt], H, None)   # None: BF16 in the pack
                out[b + "moe_lat_up"] = ([p + "routed_expert_up_proj"], [H], lt, None)
    return out, mixers


def read_lora(spec: str, mixers: list) -> dict:
    """{release tensor: its update} of a PEFT file whose layers count the mixers (Hugging Face's numbering)."""
    path, _, s = spec.rpartition(":")
    path, scale = (path, float(s)) if path else (spec, 1.0)
    b = open(path, "rb").read()
    n = struct.unpack("<Q", b[:8])[0]
    h = json.loads(b[8:8 + n])
    cfg = json.loads((pathlib.Path(path).parent / "adapter_config.json").read_text())
    scale *= cfg["lora_alpha"] / cfg["r"]

    def val(k):
        v = h[k]
        raw = b[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]]
        return bf16_to_f32(raw, v["shape"]) if v["dtype"] == "BF16" else np.frombuffer(raw, {"F32": "<f4", "F16": "<f2"}[v["dtype"]]).reshape(v["shape"]).astype(np.float32)
    out = {}
    for k in h:
        if not k.endswith(".lora_A.weight"):
            continue
        parts = k.split(".")
        at = parts.index("layers")
        layer, mod = int(parts[at + 1]), ".".join(parts[at + 2:-2])
        if mod not in ("mlp.shared_experts.w1", "mlp.shared_experts.w2"):
            raise SystemExit(f"{path}: {k}: only the shared expert's w1 and w2 are read")
        out[f"layers.{mixers[layer]}.{mod[4:]}"] = scale * (val(k.replace("lora_A", "lora_B")) @ val(k))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--base", default=RELEASE)
    ap.add_argument("--tune")
    ap.add_argument("--lora", action="append", default=[])
    ap.add_argument("--only-lora", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--check", type=int, default=7)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    if not a.tune and not a.lora or a.only_lora and not a.lora:
        raise SystemExit("nothing to do: --tune, --lora or both")
    pack = ModelFile(a.pack)
    meta = json.loads(pack.read("meta"))
    mats, mixers = matrices(meta["gguf_kv"])
    gpath, goff, _ = pack.at("gguf")
    net = ThreadPoolExecutor(24)
    base = Source(a.base, net)
    tune = Source(a.tune, net) if a.tune else None
    lora: dict = {}
    for spec in a.lora:
        for k, d in read_lora(spec, mixers).items():
            lora[k] = lora[k] + d if k in lora else d

    def build(name: str, src: Source, edits: dict) -> tuple[bytes, float]:
        srcs, rows, cols, own = mats[name]
        out, change = [], 0.0
        for s, r in zip(srcs, rows):
            w = src.bf16(s + ".weight", [r, cols])
            if s in edits:
                change = max(change, float(np.linalg.norm(edits[s]) / np.linalg.norm(w)))
                w = w + edits[s]
            if own is None:
                u = np.ascontiguousarray(w, np.float32).view(np.uint32)
                out.append(((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes())
            else:
                out.append(mxfp8_scaled(w, None if own else base.scales(s + ".qscale_weight", r, cols)))
        data = b"".join(out)
        if len(data) != meta["tensors"][name]["bytes"]:
            raise SystemExit(f"{name}: {len(data)} bytes, the pack has {meta['tensors'][name]['bytes']}")
        return data, change

    def in_pack(name: str) -> bytes:
        t = meta["tensors"][name]
        with open(gpath, "rb") as f:
            f.seek(goff + t["offset"])
            return f.read(t["bytes"])

    names = [n for n in mats if (tune and not a.only_lora) or any(s in lora for s in mats[n][0])]
    # the release's own matrices, one of each kind, through the same rounding: they must be the pack's bytes
    kinds: dict = {}
    for n in mats:
        kinds.setdefault(n.split(".")[-1], n)
    with ThreadPoolExecutor(a.workers) as jobs:
        probe = list(kinds.values())[:a.check]
        for n, (d, _) in zip(probe, jobs.map(lambda n: build(n, base, {}), probe)):
            if d != in_pack(n):
                raise SystemExit(f"{n}: the release rounded here is not what {a.pack} holds")
        print(f"[trunk] {len(probe)} of the release's matrices round to the pack's own bytes", flush=True)
        t0, at, same, table = time.time(), 0, 0, {}
        gate = threading.Semaphore(a.workers * 2)   # the built matrices waiting for the disk

        def one(n):
            gate.acquire()
            return build(n, tune or base, lora)
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(os.path.abspath(a.out)), suffix=".part") as tmp:
            for k, (n, (d, change)) in enumerate(zip(names, jobs.map(one, names))):
                gate.release()
                same += d == in_pack(n)
                t = meta["tensors"][n]
                tmp.write(bytes(-at % ALIGN))
                at += -at % ALIGN
                table[n] = {"type": t["type"], "type_id": TYPE_ID[t["type"]], "shape": t["shape"], "bytes": len(d), "offset": at}
                tmp.write(d)
                at += len(d)
                if change:
                    print(f"[trunk] {n}: the LoRA moves it by {100 * change:.2f} %", flush=True)
                if (k + 1) % 40 == 0:
                    print(f"[trunk] {k + 1}/{len(names)}, {at / 2**30:.2f} GiB, {time.time() - t0:.0f} s", flush=True)
            tmp.flush()
            w = ModelWriter(a.out, exclusive=True)
            w.add_bytes("meta", json.dumps({"format": "xolotl", "version": 2, "arch": "mistral5-trunk", "name": a.name or pathlib.Path(a.out).stem,
                                            "base": a.base, "tune": a.tune, "lora": [os.path.basename(x) for x in a.lora], "only_lora": a.only_lora,
                                            "sources": meta["sources"], "tensors": table}).encode())
            w.add_file("gguf", tmp.name)
            w.close()
    print(f"[trunk] {a.out}: {len(names)} matrices ({same} equal to the pack's), {at / 2**30:.2f} GiB, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
