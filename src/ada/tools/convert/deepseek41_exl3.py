#!/usr/bin/env python3
"""DeepSeek V4.1 with XQ-EXL3 experts: Xolotl's GGUF (dense tensors, native experts) + EXL3 sidecar -> a .xolotl pack.

    python3 tools/convert/deepseek41_exl3.py --gguf V41-XQ-EXL3.gguf --exl3 DIR --release DIR --engram L1.gguf --engram L14.gguf \
        --out V41-XQ-EXL3.xolotl [--copy-engram] [--check N] [--plan]

--gguf      the experts of a layer stacked by type (blk.N.ffn_{gate,up,down}_exps.<type>.weight) with the I32 maps
            blk.N.ffn_exps_{gu,down}_type; type 254 = the expert is in the sidecar
--exl3      experts.exl3 and exl3_experts.txt ("layer expert offset bytes gate_k2 up_k2 down_k2 cb"), records as in mistral5_exl3.py
--release   DeepSeek's config.json, tokenizer.json, tokenizer_config.json (no weights)
--engram    one IQ4_NL table per Engram layer, in layer order; read where they are unless --copy-engram puts them in the pack

An expert's blob is [gate | up | down] in its own formats (experts.layout v8); EXL3 blobs end in fp16 suh_g svh_g suh_u svh_u suh_d
svh_d, their tiles output-major. PTQ1_0 (ternary, a scale per 128 values) becomes Q2_0 with the same values. F16 tensors become
BF16 or F32, whichever the engine reads. The DSpark drafter and the vision projector come after: convert.py --dspark --into.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import arch as A  # noqa: E402
import deepseek41_release as R  # noqa: E402
import exl3 as X  # noqa: E402
import tokenizer  # noqa: E402
from arch.deepseek41 import ENGRAM_ROW_VALUES, ENGRAM_TENSOR, engram_row_bytes  # noqa: E402
from gguf_reader import TensorInfo  # noqa: E402
from mistral5_exl3 import record  # noqa: E402
from model_file import TENSOR_ALIGN, ModelWriter, Stream  # noqa: E402

F32, F16, Q8_0, Q3_K, IQ4_NL, BF16, MXFP4, Q2_0, PTQ1_0, SIDE, EXL3 = 0, 1, 8, 11, 20, 30, 39, 42, 143, 254, 160
BLOCK = {F32: (1, 4), F16: (1, 2), Q8_0: (32, 34), Q3_K: (256, 110), IQ4_NL: (32, 18), BF16: (1, 2), 26: (1, 4), MXFP4: (32, 17),
         Q2_0: (64, 18), PTQ1_0: (128, 28)}
NAME = {F32: "F32", Q8_0: "Q8_0", BF16: "BF16", Q3_K: "q3_k", MXFP4: "mxfp4", Q2_0: "q2_0", PTQ1_0: "ptq1_0"}
SCALARS = {0: "u1", 1: "i1", 2: "<u2", 3: "<i2", 4: "<u4", 5: "<i4", 6: "<f4", 7: "u1", 10: "<u8", 11: "<i8", 12: "<f8"}


def nbytes(ty: int, n: int) -> int:
    v, b = BLOCK[ty]
    return n // v * b


class Gguf:
    """The tensors and metadata of a GGUF whose type ids gguf_reader.py does not know."""

    def __init__(self, path):
        self.path, self.m = str(path), np.memmap(path, np.uint8, "r")
        self.at = 4
        ver, nt, nk = int(self._n("<u4")), int(self._n("<u8")), int(self._n("<u8"))
        if self.m[:4].tobytes() != b"GGUF" or ver != 3:
            raise SystemExit(f"{path}: not a GGUF v3 file")
        self.kv = {}
        for _ in range(nk):
            k = self._s()
            self.kv[k] = self._v(int(self._n("<u4")))
        self.t = {}
        for _ in range(nt):
            name = self._s()
            shape = [int(self._n("<u8")) for _ in range(int(self._n("<u4")))]
            ty = int(self._n("<u4"))
            self.t[name] = (ty, shape, int(self._n("<u8")))
        al = int(self.kv.get("general.alignment", 32))
        self.base = (self.at + al - 1) // al * al

    def _n(self, d):
        n = np.dtype(d).itemsize
        self.at += n
        return self.m[self.at - n:self.at].view(d)[0]

    def _s(self):
        n = int(self._n("<u8"))
        self.at += n
        return self.m[self.at - n:self.at].tobytes().decode("utf-8")

    def _v(self, ty):
        if ty == 8:
            return self._s()
        if ty == 9:
            et, n = int(self._n("<u4")), int(self._n("<u8"))
            if et == 8:
                return [self._s() for _ in range(n)]
            b = n * np.dtype(SCALARS[et]).itemsize
            self.at += b
            return self.m[self.at - b:self.at].view(SCALARS[et]).tolist()
        return self._n(SCALARS[ty]).item()

    def raw(self, name) -> np.ndarray:
        ty, shape, off = self.t[name]
        return self.m[self.base + off:self.base + off + nbytes(ty, int(np.prod(shape)))]


# ---- PTQ1_0 -> Q2_0: qs[m] (m < 16) holds values m + 16 n (n = 0..4), qs[16 + m] (m < 8) 80 + m + 8 n, qh[h] 120 + h + 2 n (n = 0..3)
_TRIT = np.zeros((256, 5), np.uint8)
for _b in range(256):
    _x = _b
    for _i in range(5):
        _x *= 3
        _TRIT[_b, _i] = _x >> 8
        _x &= 255


def ptq1_codes(b: np.ndarray) -> np.ndarray:
    """The codes 0..2 (weight = (code - 1) d) of PTQ1_0 blocks [n, 28] as [n, 128]."""
    t = _TRIT[b[:, :26]]
    n = len(b)
    return np.concatenate([t[:, :16].transpose(0, 2, 1).reshape(n, 80), t[:, 16:24].transpose(0, 2, 1).reshape(n, 40),
                           t[:, 24:26, :4].transpose(0, 2, 1).reshape(n, 8)], 1)


def ptq1_to_q2(raw: np.ndarray) -> np.ndarray:
    b = raw.reshape(-1, 28)
    out = np.empty(len(b) * 36, np.uint8)
    for i in range(0, len(b), 1 << 16):
        p = b[i:i + (1 << 16)]
        c = ptq1_codes(p).reshape(len(p), 2, 16, 4)
        o = np.empty((len(p), 2, 18), np.uint8)
        o[:, :, :2] = p[:, None, 26:28]
        o[:, :, 2:] = c[..., 0] | c[..., 1] << 2 | c[..., 2] << 4 | c[..., 3] << 6
        out[i * 36:(i + len(p)) * 36] = o.reshape(-1)
    return out


def as_q2(ty: int, raw: np.ndarray):
    return (Q2_0, ptq1_to_q2(raw)) if ty == PTQ1_0 else (ty, raw)


class Experts:
    def __init__(self, g: Gguf, side: pathlib.Path, n_layers: int, n_expert: int, n: int, ff: int):
        self.g, self.x3, self.E, self.n, self.ff = g, np.memmap(side / "experts.exl3", np.uint8, "r"), n_expert, n, ff
        table = {}
        for ln in (side / "exl3_experts.txt").read_text().splitlines():
            if ln and ln[0] != "#":
                l, e, off, by, kg, ku, kd, _cb = (int(v) for v in ln.split())
                if kg != ku:
                    raise SystemExit(f"expert {l}/{e}: gate and up differ in bitrate")
                table[l, e] = (off, by, kg, kd)
        vec, self.plan, self.lines, at = 6 * (n + ff), [], [], 0
        self.count = Counter()
        for l in range(n_layers):
            gu, dn = (g.raw(f"blk.{l}.ffn_exps_{r}_type").view("<i4") for r in ("gu", "down"))
            slot_g, slot_d, rows, big, start = Counter(), Counter(), [], 0, at
            for e in range(n_expert):
                tg, td = int(gu[e]), int(dn[e])
                if (tg == SIDE) != ((l, e) in table) or (tg == SIDE) != (td == SIDE):
                    raise SystemExit(f"expert {l}/{e}: the GGUF and the sidecar disagree on where it is")
                if tg == SIDE:
                    x = table[l, e]
                    og, od, size = EXL3 + x[2], EXL3 + x[3], n * ff * (2 * x[2] + x[3]) // 16 + vec
                    self.plan.append((l, e, size, x, None))
                else:
                    og, od = (Q2_0 if t == PTQ1_0 else t for t in (tg, td))
                    size = 2 * nbytes(og, n * ff) + nbytes(od, n * ff)
                    self.plan.append((l, e, size, None, (tg, slot_g[tg], td, slot_d[td])))
                    slot_g[tg] += 1
                    slot_d[td] += 1
                self.count[og, od] += 1
                rows.append(f"e {l} {e} {og} {od} {og} {size}\n")
                big, at = max(big, size), at + size
            self.lines.append(f"{l} {EXL3 + 3} {EXL3 + 3} {start} {big} {EXL3 + 3}\n" + "".join(rows))
        self.bytes = at

    def native(self, l, role, ty, slot) -> np.ndarray:
        one = nbytes(ty, self.n * self.ff)
        return self.g.raw(f"blk.{l}.ffn_{role}_exps.{NAME[ty]}.weight")[slot * one:(slot + 1) * one]

    def blob(self, p) -> bytes:
        l, e, size, x, nat = p
        if nat is not None:
            tg, sg, td, sd = nat
            parts = [as_q2(tg, self.native(l, "gate", tg, sg))[1], as_q2(tg, self.native(l, "up", tg, sg))[1],
                     as_q2(td, self.native(l, "down", td, sd))[1]]
        else:
            at, mats, vecs = x[0], [], []
            for k, m, k2 in ((self.n, self.ff, x[2]), (self.n, self.ff, x[2]), (self.ff, self.n, x[3])):
                su, sv, t, used = record(self.x3, at, k, m, k2)
                mats.append(np.ascontiguousarray(t.transpose(1, 0, 2)))
                vecs += [su, sv]
                at += used
            if at - x[0] != x[1]:
                raise SystemExit(f"expert {l}/{e}: {at - x[0]} record bytes, the table says {x[1]}")
            parts = mats + vecs
        out = b"".join(q.tobytes() for q in parts)
        if len(out) != size:
            raise SystemExit(f"expert {l}/{e}: {len(out)} bytes, planned {size}")
        return out

    def check(self, p):
        """The blob's tiles and codes against the source's."""
        l, e, _, x, nat = p
        b = np.frombuffer(self.blob(p), np.uint8)
        n, ff = self.n, self.ff
        if nat is None:
            at, pos = x[0], 0
            for k, m, k2 in ((n, ff, x[2]), (n, ff, x[2]), (ff, n, x[3])):
                _, _, t, used = record(self.x3, at, k, m, k2)
                tb = k * m * k2 // 16
                got = b[pos:pos + tb].view("<u2").reshape(m // 16, k // 16, -1).transpose(1, 0, 2)
                if not np.array_equal(X.reconstruct(np.ascontiguousarray(got[:32])), X.reconstruct(np.ascontiguousarray(t[:32]))):
                    raise SystemExit(f"expert {l}/{e}: the blob does not decode to its record")
                at, pos = at + used, pos + tb
        elif nat[0] == PTQ1_0:
            src = self.native(l, "gate", PTQ1_0, nat[1]).reshape(-1, 28)
            q = b[:nbytes(Q2_0, n * ff)].reshape(-1, 18)
            codes = (q[:, 2:, None] >> np.array([0, 2, 4, 6], np.uint8) & 3).reshape(-1, 128)
            if not np.array_equal(codes, ptq1_codes(src)) or codes.max() > 2 or not np.array_equal(q[::2, :2], src[:, 26:]):
                raise SystemExit(f"expert {l}/{e}: the Q2_0 codes are not the PTQ1_0 ones")


def bf16_of_f16(raw: np.ndarray, name: str, lossy: list) -> bytes:
    x = raw.view("<f2").astype("<f4")
    u = x.view("<u4")
    if np.count_nonzero(u & 0xFFFF):
        r = np.minimum(u + 0x7FFF + (u >> 16 & 1), 0xFFFFFFFF).astype("<u4") >> 16
        back = (r << 16).astype("<u4").view("<f4")
        lossy.append((name, float(np.count_nonzero(back != x) / x.size), float(np.abs(back - x).max() / np.abs(x).max())))
        return r.astype("<u2").tobytes()
    return (u >> 16).astype("<u2").tobytes()


def dense(g: Gguf, arch, lossy: list):
    """(name, type, shape, bytes) of the pack's `gguf` section."""
    for name, (ty, shape, _) in sorted(g.t.items()):
        suf = name.split(".", 2)[2] if name.startswith("blk.") else name
        if "_exps" in name or suf == "engram_k_norm.weight":
            continue
        raw = g.raw(name)
        if suf == "engram_q_norm.weight":
            k = g.raw(name.replace("_q_norm", "_k_norm")).view("<f4")
            yield name.replace("engram_q_norm", "engram_gate"), F32, shape, (raw.view("<f4") * k).astype("<f4").tobytes()
        elif ty == F16:
            if suf in arch.F32_LAYER or suf in arch.F32_GLOBAL:
                yield name, F32, shape, raw.view("<f2").astype("<f4").tobytes()
            else:
                yield name, BF16, shape, bf16_of_f16(raw, name, lossy)
        else:
            yield name, ty, shape, raw


def check_sample(exl3, ptq, count):
    """Split checks evenly, giving EXL3 the odd check and either source any shortfall in the other."""
    reserved = min(count // 2, len(ptq))
    n_exl3 = min(count - reserved, len(exl3))
    n_ptq = min(count - n_exl3, len(ptq))
    rng = np.random.default_rng(0)
    return [group[int(i)] for group, n in ((exl3, n_exl3), (ptq, n_ptq)) for i in rng.choice(len(group), n, replace=False)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("--gguf", "--exl3", "--release"):
        ap.add_argument(f, required=True, type=pathlib.Path)
    ap.add_argument("--engram", action="append", type=pathlib.Path, required=True)
    ap.add_argument("--copy-engram", action="store_true")
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--name", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--check", type=int, default=24, help="total EXL3 and PTQ1_0 experts to check (default: 24, 0 to skip)")
    ap.add_argument("--plan", action="store_true", help="check and print the plan, write nothing")
    a = ap.parse_args()
    if a.check < 0:
        ap.error("--check must be non-negative")
    if not a.plan and (a.out is None or a.out.exists()):
        raise SystemExit("--out: a new file")
    g, arch, t0 = Gguf(a.gguf), A.for_architecture("deepseek41"), time.time()
    cfg = json.loads((a.release / "config.json").read_text())
    if {k: v for k, v in json.loads(g.kv["deepseek41.config"]).items() if k == "text_config"} != {"text_config": cfg["text_config"]}:
        raise SystemExit("the GGUF was made from another config.json")
    name = a.name or a.gguf.stem
    _, kv = R.model_kv(a.release, cfg, name)
    if kv["deepseek41.engram.token_map"] != g.kv["deepseek41.engram.token_map"] or kv["tokenizer.ggml.tokens"] != g.kv["tokenizer.ggml.tokens"]:
        raise SystemExit("the GGUF's tokenizer or Engram token map is not the release's")
    fp8 = int(g.kv.get("deepseek41.attention.output_fp8", 0))
    L, E, n, ff = (int(kv["deepseek41." + k]) for k in ("block_count", "expert_count", "embedding_length", "expert_feed_forward_length"))
    ex = Experts(g, a.exl3, L, E, n, ff)
    print(f"{ex.bytes / 2**30:.2f} GiB of experts:", ", ".join(f"{k[0]}/{k[1]} {v}" for k, v in ex.count.most_common()), flush=True)
    exl3 = [p for p in ex.plan if p[3] is not None]
    ptq = [p for p in ex.plan if p[4] is not None and p[4][0] == PTQ1_0]
    picks = check_sample(exl3, ptq, a.check)
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(ex.check, picks))
    print(f"{len(picks)} blobs decode to their source, {time.time() - t0:.0f} s", flush=True)
    tables = []
    for f in a.engram:
        t = Gguf(f)
        (tn, (ty, shape, off)), = t.t.items()
        rb = engram_row_bytes(ty, ENGRAM_ROW_VALUES)
        if rb == 0 or shape[0] != ENGRAM_ROW_VALUES:
            raise SystemExit(f"{f}: {tn} is type {ty} {shape}")
        tables.append({"path": str(f.resolve()), "offset": t.base + off, "rows": shape[1], "type_id": ty, "row_bytes": rb})
    if [t["rows"] for t in tables] != cfg["text_config"]["engram_num_embeddings"] or len({t["type_id"] for t in tables}) != 1:
        raise SystemExit("--engram: one table per Engram layer, in layer order, all of one type")
    lossy: list = []
    tens = {k: (ty, shape, b) for k, ty, shape, b in dense(g, arch, lossy)}
    for x in lossy:
        print("  %s: %.2f %% of its values round in BF16, by at most %.1e of its largest" % (x[0], 100 * x[1], x[2]))
    info = {k: TensorInfo(k, s, ty, NAME[ty], 0) for k, (ty, s, _) in tens.items()}
    arch.check_tensors(info)
    rows = sum(t["rows"] for t in tables)
    et = TensorInfo(ENGRAM_TENSOR, [ENGRAM_ROW_VALUES, rows], tables[0]["type_id"], "IQ4_NL", 0)
    arch.check(kv, {et.name: et})
    print(f"{len(tens)} dense tensors, {sum(len(b) for _, _, b in tens.values()) / 2**30:.2f} GiB; Engram {rows} rows", flush=True)
    if a.plan:
        return
    partial = a.out.with_name("." + a.out.name + ".partial")
    w = ModelWriter(str(partial))
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(a.workers) as pool:
        tokenizer.extract_metadata(kv, pathlib.Path(tmp))
        for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
            w.add_file(f"tokenizer/{p.name}", str(p))
        offs = w.add_parts("gguf", [Stream(len(b), iter((b if isinstance(b, bytes) else b.tobytes(),))) for _, _, b in tens.values()], TENSOR_ALIGN)
        entries = {k: {"type": NAME[ty], "type_id": ty, "shape": s, "bytes": len(b), "offset": o} for (k, (ty, s, b)), o in zip(tens.items(), offs)}

        def chunks():
            for i in range(0, len(ex.plan), 64):
                yield b"".join(pool.map(ex.blob, ex.plan[i:i + 64]))
                if i % (64 * E // 8) == 0:
                    print(f"  layer {ex.plan[i][0]}, {time.time() - t0:.0f} s", flush=True)
        if w.add_chunks("experts", chunks()) != ex.bytes:
            raise SystemExit("experts: not the planned bytes")
        w.add_bytes("experts.layout", (f"# experts v8: layer gu_type d_type offset max_blob_bytes up_type; e layer expert gu_type d_type up_type "
                                       f"blob_bytes (n_expert {E}, total {ex.bytes}); EXL3 mul1 is 160 + 2 K\n" + "".join(ex.lines)).encode())
        extra = arch.meta_extra(kv, info, {et.name: et})
        extra["geometry"]["attention.output_fp8"] = fp8
        if a.copy_engram:
            w.add_parts("engram", [(t["path"], t["offset"], t["rows"] * t["row_bytes"]) for t in tables], 1)
            entries[et.name] = {"type": et.type_name, "type_id": et.type_id, "shape": et.shape, "bytes": rows * tables[0]["row_bytes"],
                                "offset": 0, "section": "engram"}
        else:
            extra["engram"].pop("section")
            here = pathlib.Path(a.out).resolve().parent   # beside or below the pack: a relative path, so the folder can move
            for t in tables:
                p = pathlib.Path(t["path"])
                t["path"] = p.relative_to(here).as_posix() if p.is_relative_to(here) else str(p)
            extra["engram"]["files"] = [{k: t[k] for k in ("path", "offset", "rows")} for t in tables]
        meta = {"format": "xolotl", "version": 2, "name": name, "converter": {"tool": "tools/convert/deepseek41_exl3.py"},
                "sources": [{"file": p.name, "bytes": p.stat().st_size} for p in (a.gguf, a.exl3 / "experts.exl3", *a.engram)],
                "gguf_kv": kv, "tensors": entries, "license": arch.license(kv), **extra, "mtp": None, "vision": None, "dspark": None,
                "experts_exl3": {"experts": len(exl3), "codebook": "mul1"}}
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
    w.close()
    partial.rename(a.out)
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e9:.2f} GB), {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
