"""A DeepSeek-V4.1 pack from DeepSeek's release (deepseek-ai/DeepSeek-V4.1-Flash-*), for tools/convert/convert.py
--checkpoint DIR: every section comes from DIR, and every tensor holds the released values exactly (the metadata, the drafter's and the projector's maps:
tools/convert/deepseek41_release.py).
  experts / experts.layout  each routed expert's MXFP4 w1 (gate) | w3 (up) | w2 (down) as ggml MXFP4 rows (E2M1 codes
                            and E8M0 scales per 32 unchanged, the nibbles moved into ggml's blocks)
  gguf                      the FP8 projections (E4M3 codes, a UE8M0 scale per 32 x 32 block) as MXFP8 (type 46): the
                            codes as stored, each block's scale repeated on its 32 rows; BF16 where the engine reads BF16
                            (exact); BF16 and F32 tensors kept, or widened to F32 where the engine reads F32; the token
                            embedding and the output head BF16; the Engram gate the product of its query and key weights
  engram                    the Engram tables (E4M3 codes, an E8M0 scale per 32) as type 43 rows (per 32 values the scale,
                            then the codes), the layers' tables back to back
  dspark/gguf               the DSpark drafter (mtp.*) as a dflash GGUF, its tensors in the same forms; experts MXFP4
  vision/mmproj             the vision tower and aligner as a deepseek41v clip GGUF: BF16 matrices, F32 vectors
  tokenizer/*, meta         from config.json, tokenizer.json, tokenizer_config.json and chat_template.jinja

The checkpoint's shards are read in file order. With --stream-shards they may arrive while the conversion runs (another
process downloads them in that order; a shard appears whole, as `hf download` writes it) and each is deleted once its
tensors are in the pack, so the disk holds the pack and a shard or two rather than the whole checkpoint. Tensors other
than the routed experts and the Engram tables are spooled under the temporary directory until the pack's last sections
are written. Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import pathlib
import re
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import model_sections as S  # noqa: E402
from checkpoint import bounded_imap  # noqa: E402
from checkpoint_experts import mxfp4_experts_job, mxfp8_rows  # noqa: E402
from deepseek41_release import ENGRAM_GATE, GLOBAL, LAYER, ROLES  # noqa: E402
from model_file import TENSOR_ALIGN  # noqa: E402

MXFP4, F8_ROWS, MXFP8 = 39, 43, 46
ENGRAM_ROW = 256
EXPERT_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$")
ENGRAM_RE = re.compile(r"^layers\.(\d+)\.engram\.embed\.(weight|scale)$")
SIDE = re.compile(r"^(mtp\.|vision\.|aligner\.|image_)")   # the drafter and the vision encoder
TYPE_ID = {"F32": 0, "BF16": 30, "MXFP4": MXFP4, "MXFP8": MXFP8}
ROWS_PER_JOB = 1 << 13
ENGRAM_ROWS_PER_JOB = 1 << 20
EXPERTS_PER_JOB = 16
METHODS = {
    "fp8_bf16": "E4M3 code x 2^(E8M0 - 127) per 32 x 32 block, exact in BF16",
    "fp8_mxfp8": "E4M3 codes as stored, the E8M0 scale of each 32 x 32 block on each of its rows' 32 values (exact)",
    "bf16": "as stored", "f32": "as stored", "bf16_f32": "BF16 widened to F32 (exact)",
    "gate_product": "q_weight x k_weight, exact in F32",
    "mxfp4": "E2M1 codes and E8M0 scales as stored, the nibbles moved into ggml MXFP4 blocks",
}


def _e4m3_table() -> np.ndarray:
    t = np.zeros(256, np.float32)
    for b in range(256):
        e, m = (b >> 3) & 15, b & 7
        v = m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        t[b] = -v if b >> 7 else v
    t[0x7F] = t[0xFF] = np.nan
    return t


E4M3 = _e4m3_table()


def fp8_values(codes: np.ndarray, scales: np.ndarray, skip: int = 0) -> np.ndarray:
    """E4M3 codes [n, C] times 2^(E8M0 - 127) of their 32 x 32 block, in f32 (exact). `scales` holds the block rows from
    the one the codes' first row is in, `skip` rows into it."""
    v = E4M3[codes]
    if np.isnan(v).any() or (scales == 255).any():
        raise S.ConvertError("a NaN E4M3 weight or E8M0 block scale")
    n, c = codes.shape
    s = np.ldexp(np.float32(1), scales.astype(np.int32) - 127).astype(np.float32)
    return v * np.repeat(np.repeat(s, 32, 0)[skip:skip + n], 32, 1)[:, :c]


def fp8_mxfp8(codes: np.ndarray, scales: np.ndarray, skip: int = 0) -> bytes:
    """E4M3 codes [n, C] with their 32 x 32 block scales (as fp8_values takes them) as MXFP8 rows (type 46): the codes
    unchanged, each value's block scale as its 32-value sub-block's scale. C is a multiple of 128."""
    if ((codes & 0x7F) == 0x7F).any() or (scales == 255).any():
        raise S.ConvertError("a NaN E4M3 weight or E8M0 block scale")
    n, c = codes.shape
    if c % 128:
        raise S.ConvertError(f"rows of {c} values are not whole MXFP8 blocks of 128")
    return mxfp8_rows(codes, np.ascontiguousarray(np.repeat(scales, 32, 0)[skip:skip + n, :c // 32])).tobytes()


def e4m3_scaled_values(raw: np.ndarray) -> np.ndarray:
    """ggml type 43 as the Engram table stores it (33 bytes a 32-value block: one E8M0 scale, then 32 E4M3 codes) as f32
    values, decoded as engram_rows.hpp reads them (the reserved E4M3 patterns and an E8M0 0xFF scale are 0, not NaN)."""
    b = raw.reshape(-1, 33)
    with np.errstate(over="ignore"):
        d = np.ldexp(np.float32(1), b[:, 0].astype(np.int32) - 127).astype(np.float32)
    d[b[:, 0] == 255] = 0.0
    return (np.nan_to_num(E4M3[b[:, 1:]], nan=0.0) * d[:, None]).reshape(-1)


def mxfp8_values(raw: np.ndarray) -> np.ndarray:
    """MXFP8 (type 46: 132 bytes a 128-value block, 4 UE8M0 scales then 128 E4M3 codes) as f32 values; a 0xFF scale
    is 0, as in the engine's blocks."""
    b = raw.reshape(-1, 132)
    s = b[:, :4].astype(np.int32)
    with np.errstate(over="ignore"):
        d = np.where(s == 255, np.float32(0), np.ldexp(np.float32(1), s - 127).astype(np.float32))
    return (E4M3[b[:, 4:]].reshape(-1, 4, 32) * d[:, :, None]).reshape(-1)


def engram_rows(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """A checkpoint's Engram rows (E4M3 codes [rows, 256]) as the pack's type 43 rows: per 32 values the E8M0 scale,
    then the 32 codes; `scales` [rows, 8] E8M0."""
    rows = codes.shape[0]
    out = np.empty((rows, ENGRAM_ROW // 32, 33), np.uint8)
    out[..., 0] = scales
    out[..., 1:] = codes.reshape(rows, ENGRAM_ROW // 32, 32)
    return out.reshape(-1)


def _engram_job(args):
    w_path, w_off, s_path, s_off, r0, n = args
    codes = np.fromfile(w_path, np.uint8, n * ENGRAM_ROW, offset=w_off + r0 * ENGRAM_ROW).reshape(n, ENGRAM_ROW)
    scales = np.fromfile(s_path, np.uint8, n * 8, offset=s_off + r0 * 8).reshape(n, 8)
    if (scales == 255).any():
        return f"{pathlib.Path(s_path).name}: an Engram scale is NaN"
    return engram_rows(codes, scales).tobytes()


def _dense_job(args):
    """Rows [r0, r0 + n) of a 2-D BF16 or FP8 tensor [R, C] as `how` makes them."""
    w_path, w_off, dt, c, s_path, s_off, how, r0, n = args
    try:
        if dt == "F8_E4M3":
            codes = np.fromfile(w_path, np.uint8, n * c, offset=w_off + r0 * c).reshape(n, c)
            sc_cols = (c + 31) // 32
            b0, b1 = r0 // 32, (r0 + n + 31) // 32
            sc = np.fromfile(s_path, np.uint8, (b1 - b0) * sc_cols, offset=s_off + b0 * sc_cols).reshape(b1 - b0, sc_cols)
            if how == "fp8_mxfp8":
                return fp8_mxfp8(codes, sc, r0 - b0 * 32)
            x = fp8_values(codes, sc, r0 - b0 * 32)
        else:
            x = S._bf16_to_f32(np.fromfile(w_path, "<u2", n * c, offset=w_off + r0 * c * 2)).reshape(n, c)
    except S.ConvertError as e:
        return str(e)
    if not np.isfinite(x).all():
        return "a non-finite value"
    u = np.ascontiguousarray(x).view(np.uint32)
    if np.count_nonzero(u & 0xFFFF):
        return "a value that is not BF16"
    return (u >> 16).astype("<u2").tobytes()


class Shards:
    """The checkpoint's shards by `model.safetensors.index.json`; a shard's header is read when it is first used (with
    `stream`, once the shard is there), and `release` deletes it (with `stream`)."""

    def __init__(self, d, stream: bool, record):
        self.dir, self.stream, self.record = pathlib.Path(d), stream, record
        for f in ("config.json", "model.safetensors.index.json"):
            if not (self.dir / f).is_file():
                raise S.ConvertError(f"{self.dir / f} not found")
        self.config = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        self.where = json.loads((self.dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        self.heads: dict[str, tuple[dict, int]] = {}
        self.records: list[dict] = []

    def header(self, f: str):
        if f not in self.heads:
            p = self.dir / f
            if self.stream and not p.is_file():
                print(f"  waiting for {f} ...", flush=True)
                while not p.is_file():
                    time.sleep(5)
            if not p.is_file():
                raise S.ConvertError(f"{p} not found")
            self.heads[f] = S.read_safetensors_header(p)
            self.records.append(self.record(p))
        return self.heads[f]

    def t(self, name: str):
        """(path, absolute offset, dtype, shape, bytes) of a tensor, its shard's header read."""
        f = self.where[name]
        head, base = self.header(f)
        v = head[name]
        a, b = v["data_offsets"]
        return str(self.dir / f), base + a, v["dtype"], list(v["shape"]), b - a

    def need(self, name, dtype, shape=None):
        _, _, dt, sh, _ = self.t(name)
        if dt != dtype or (shape is not None and sh != list(shape)):
            raise S.ConvertError(f"{name} is {dt} {sh}, expected {dtype} {list(shape) if shape is not None else ''}")

    def release(self, f: str):
        if self.stream:
            (self.dir / f).unlink(missing_ok=True)


class Plan:
    """What the pack takes from which shard: the routed experts by layer, the Engram tables, and every other tensor
    (`items`: key -> (kind, checkpoint names, extra), the drafter's and the projector's too) with the shard whose
    arrival completes it."""

    def __init__(self, ck: Shards):
        tc = ck.config.get("text_config", ck.config)
        self.n_layers, self.n_expert = int(tc["num_hidden_layers"]), int(tc["n_routed_experts"])
        self.h, self.ff = int(tc["hidden_size"]), int(tc["moe_intermediate_size"])
        self.blob = (2 * self.ff * self.h + self.h * self.ff) // 32 * 17
        self.layer_file = {}
        for name, f in ck.where.items():
            m = EXPERT_RE.match(name)
            if not m:
                continue
            l, e = int(m.group(1)), int(m.group(2))
            if l >= self.n_layers or e >= self.n_expert:
                raise S.ConvertError(f"unexpected expert tensor {name}")
            if self.layer_file.setdefault(l, f) != f:
                raise S.ConvertError(f"layer {l}'s experts span two shards ({self.layer_file[l]}, {f})")
        if sorted(self.layer_file) != list(range(self.n_layers)):
            raise S.ConvertError("the checkpoint lacks the experts of some layers")
        files = [self.layer_file[l] for l in range(self.n_layers)]
        if files != sorted(files) or len(set(files)) != len(files):
            raise S.ConvertError("each layer's experts are read from a shard of their own, in file order")
        self.items: dict[str, tuple] = {}
        engram_w: dict[int, str] = {}
        engram_s: dict[int, str] = {}
        unknown = []
        gate: dict[int, list[str]] = {}
        for name in ck.where:
            if SIDE.match(name) or EXPERT_RE.match(name):
                continue
            m = ENGRAM_RE.match(name)
            if m:
                (engram_w if m.group(2) == "weight" else engram_s)[int(m.group(1))] = ck.where[name]
                continue
            if name.endswith(".scale") and name[:-6] + ".weight" in ck.where:
                continue
            m = re.match(r"^layers\.(\d+)\.(.+)$", name)
            if m and m.group(2) in ENGRAM_GATE:
                gate.setdefault(int(m.group(1)), []).append(name)
                continue
            gname = (f"blk.{m.group(1)}.{LAYER[m.group(2)]}" if m and m.group(2) in LAYER else
                     GLOBAL.get(name) if not m else None)
            if gname is None:
                unknown.append(name)
                continue
            self.items[gname] = ("src", [name], None)
        for l, names in gate.items():
            if len(names) != 2:
                raise S.ConvertError(f"layer {l}: incomplete engram gate weights {names}")
            self.items[f"blk.{l}.engram_gate.weight"] = ("gate_product", sorted(names, key=lambda n: n.endswith("k_weight")), None)
        if unknown:
            raise S.ConvertError("checkpoint tensors with no GGUF counterpart: " + ", ".join(sorted(unknown)[:8]))
        import deepseek41_release as R
        self.items.update(R.side_items(ck.where, tc))
        if set(engram_w) != set(engram_s):
            raise S.ConvertError("an Engram layer lacks its weight or scale tensor")
        self.engram: list[tuple[int, str]] = sorted((l, max(engram_w[l], engram_s[l])) for l in engram_w)
        # every shard read, the one each item waits for (the last of its tensors and their scales), and when each
        # shard is no longer needed
        deps = {k: {ck.where[n] for n in srcs} | {ck.where[n[:-7] + ".scale"] for n in srcs
                                                 if n.endswith(".weight") and n[:-7] + ".scale" in ck.where}
                for k, (_, srcs, _) in self.items.items()}
        self.files = sorted(set(files) | {f for d in deps.values() for f in d} | set(engram_w.values()) | set(engram_s.values()))
        last = self.files.index(files[-1])
        self.before, self.after = self.files[:last + 1], self.files[last + 1:]
        if any(f in self.before for _, f in self.engram):
            raise S.ConvertError("an Engram table comes before the last layer's experts in file order")
        order = {f: i for i, f in enumerate(self.files)}
        last_use = dict(order)
        self.trigger = {k: max(d, key=order.get) for k, d in deps.items()}
        for k, d in deps.items():
            for f in d:
                last_use[f] = max(last_use[f], order[self.trigger[k]])
        for l, trig in self.engram:
            for shard in (engram_w[l], engram_s[l]):
                last_use[shard] = max(last_use[shard], order[trig])
        self.release_at: dict[str, list[str]] = {}
        for u, idx in last_use.items():
            self.release_at.setdefault(self.files[idx], []).append(u)

    def layout(self):
        return [(l, MXFP4, MXFP4, l * self.blob * self.n_expert, self.blob) for l in range(self.n_layers)]


class Converter:
    def __init__(self, ck: Shards, pool):
        import arch as A
        self.pool = pool
        self.ck = ck
        self.plan = Plan(self.ck)
        self.arch = A.for_architecture("deepseek41")
        self.spool = pathlib.Path(tempfile.mkdtemp(prefix="ds41-spool-"))
        self.out: dict[str, tuple[str, int, str, list[int]]] = {}   # key -> (spool file, bytes, stored type, GGUF shape)
        self.records: list[dict] = []

    def form(self, key, dt, shape) -> tuple[str, str, list[int]]:
        import deepseek41_release as R
        return R.form(key, dt, shape, self.arch)

    # ---------------------------------------------------------------- the other tensors
    def spool_shard(self, f: str, prefix: str = ""):
        """Every item whose last shard is `f`, converted into the spool."""
        for key, (kind, srcs, extra) in self.plan.items.items():
            if self.plan.trigger[key] != f or key in self.out or not key.startswith(prefix):
                continue
            if kind == "gate_product":
                q, k = (self.ck_values(n) for n in srcs)
                self.put(key, (q * k).astype("<f4").tobytes(), "F32", "gate_product", srcs, list(reversed(q.shape)))
            elif kind == "experts":
                self.spool_experts(key, srcs)
            else:
                self.spool_tensor(key, srcs[0], extra if kind == "rows" else None)

    def spool_tensor(self, key, src, half):
        path, off, dt, shape, _ = self.ck.t(src)
        method, ty, ne = self.form(key, dt, shape)
        r0, n = 0, shape[0]
        if half is not None:             # one half of the rows, as a matrix of its own
            n = shape[0] // 2
            r0, ne = half * n, [ne[0], n]
        if len(shape) != 2 or method in ("f32", "bf16_f32"):
            x = self.ck_values(src)
            if ty != "F32":
                raise S.ConvertError(f"{src}: a {len(shape)}-D tensor kept as {ty}")
            self.put(key, x.astype("<f4").tobytes(), ty, method, [src], ne)
            return
        if dt == "F8_E4M3":
            s_name = src[:-7] + ".scale"
            if s_name not in self.ck.where:
                raise S.ConvertError(f"{src} is F8_E4M3 and has no {s_name}")
            self.ck.need(s_name, "F8_E8M0", [(shape[0] + 31) // 32, (shape[1] + 31) // 32])
            s_path, s_off = self.ck.t(s_name)[:2]
        elif dt == "BF16":
            s_path, s_off = "", 0
        else:
            raise S.ConvertError(f"{src} is {dt}")
        jobs = [(path, off, dt, shape[1], s_path, s_off, method, r, min(ROWS_PER_JOB, r0 + n - r))
                for r in range(r0, r0 + n, ROWS_PER_JOB)]
        self.spool_jobs(key, _dense_job, jobs, src, ty, ne, {"from": [src], "src_type": dt, "dst_type": ty, "method": method})
        if method in ("fp8_mxfp8", "fp8_bf16"):
            self.check_exact(key, path, off, shape, s_path, s_off)

    def spool_experts(self, key, srcs):
        """A drafter stage's routed experts of one role: [cols, rows, experts] MXFP4."""
        spec = []
        for i in range(0, len(srcs), 2):
            w, s = self.ck.t(srcs[i]), self.ck.t(srcs[i + 1])
            rows, cols = w[3][0], w[3][1] * 2
            self.ck.need(srcs[i], "I8", (rows, cols // 2))
            self.ck.need(srcs[i + 1], "F8_E8M0", (rows, cols // 32))
            spec.append((srcs[i], [(w[0], w[1], s[0], s[1], rows, cols)]))
        jobs = [spec[e:e + EXPERTS_PER_JOB] for e in range(0, len(spec), EXPERTS_PER_JOB)]
        self.spool_jobs(key, mxfp4_experts_job, jobs, key, "MXFP4", [cols, rows, len(spec)],
                        {"from": [srcs[0], "..."], "src_type": "I8 + F8_E8M0", "dst_type": "MXFP4", "method": "mxfp4"})

    def spool_jobs(self, key, fn, jobs, what, ty, ne, record):
        p = self.spool / f"{len(self.out):05d}"
        n = 0
        with open(p, "wb") as fo:
            for b in bounded_imap(self.pool, fn, jobs, 32):
                if isinstance(b, str):
                    raise S.ConvertError(f"{what}: {b}")
                fo.write(b)
                n += len(b)
        self.out[key] = (str(p), n, ty, ne)
        self.records.append({"name": key, **record})

    def ck_values(self, name) -> np.ndarray:
        path, off, dt, shape, n = self.ck.t(name)
        raw = np.fromfile(path, np.uint8, n, offset=off)
        if dt == "BF16":
            return S._bf16_to_f32(raw.view("<u2")).reshape(shape)
        if dt == "F32":
            return raw.view("<f4").reshape(shape)
        raise S.ConvertError(f"{name} is {dt}")

    def put(self, key, data: bytes, ty, method, srcs, ne):
        if ty == "F32" and not np.isfinite(np.frombuffer(data, "<f4")).all():
            raise S.ConvertError(f"{key}: a non-finite value")
        p = self.spool / f"{len(self.out):05d}"
        p.write_bytes(data)
        self.out[key] = (str(p), len(data), ty, ne)
        self.records.append({"name": key, "from": srcs, "dst_type": ty, "method": method})

    def check_exact(self, key, path, off, shape, s_path, s_off):
        """The first and last rows of a converted FP8 tensor decoded again: their values are the checkpoint's."""
        p, n, ty, ne = self.out[key]
        rows, cols = shape
        row_bytes = n // rows
        for r0 in sorted({0, max(0, rows - 32)}):
            k = min(32, rows - r0)
            codes = np.fromfile(path, np.uint8, k * cols, offset=off + r0 * cols).reshape(k, cols)
            sc_cols, nb = (cols + 31) // 32, (r0 % 32 + k + 31) // 32
            sc = np.fromfile(s_path, np.uint8, nb * sc_cols, offset=s_off + r0 // 32 * sc_cols).reshape(nb, sc_cols)
            want = fp8_values(codes, sc, r0 % 32)
            raw = np.fromfile(p, np.uint8, k * row_bytes, offset=r0 * row_bytes)
            got = mxfp8_values(raw) if ty == "MXFP8" else S._bf16_to_f32(raw.view("<u2"))
            if not np.array_equal(got.reshape(k, cols), want):
                raise S.ConvertError(f"{key}: the stored values are not the checkpoint's")
        self.records[-1]["exact"] = True

    # ---------------------------------------------------------------- experts and Engram
    def expert_chunks(self):
        P, ck = self.plan, self.ck
        for f in P.before:
            ck.header(f)
            self.spool_shard(f)
            for l in [l for l, lf in P.layer_file.items() if lf == f]:
                jobs = self.expert_jobs(l)
                for b in bounded_imap(self.pool, mxfp4_experts_job, jobs, 32):
                    if isinstance(b, str):
                        raise S.ConvertError(f"layer {l}: {b}")
                    yield b
                print(f"  layer {l} experts written", flush=True)
            for u in P.release_at.get(f, ()):
                ck.release(u)

    def expert_jobs(self, l):
        P, ck = self.plan, self.ck
        entries = []
        for e in range(P.n_expert):
            ex = []
            for r in ROLES:
                p = f"layers.{l}.ffn.experts.{e}.{r}."
                rows, cols = (P.ff, P.h) if r != "w2" else (P.h, P.ff)
                ck.need(p + "weight", "I8", (rows, cols // 2))
                ck.need(p + "scale", "F8_E8M0", (rows, cols // 32))
                w, s = ck.t(p + "weight"), ck.t(p + "scale")
                ex.append((w[0], w[1], s[0], s[1], rows, cols))
            entries.append((f"layer {l} expert {e}", ex))
        return (entries[s:s + EXPERTS_PER_JOB] for s in range(0, P.n_expert, EXPERTS_PER_JOB))

    def engram_chunks(self):
        P, ck = self.plan, self.ck
        sizes = []
        for f in P.after:
            ck.header(f)
            self.spool_shard(f)
            for l in [l for l, lf in P.engram if lf == f]:
                w, s = f"layers.{l}.engram.embed.weight", f"layers.{l}.engram.embed.scale"
                w_path, w_off, dt, shape, _ = ck.t(w)
                rows = shape[0]
                ck.need(w, "F8_E4M3", (rows, ENGRAM_ROW))
                ck.need(s, "F8_E8M0", (rows, ENGRAM_ROW // 32))
                s_path, s_off = ck.t(s)[:2]
                jobs = ((w_path, w_off, s_path, s_off, r, min(ENGRAM_ROWS_PER_JOB, rows - r))
                        for r in range(0, rows, ENGRAM_ROWS_PER_JOB))
                for b in bounded_imap(self.pool, _engram_job, jobs, 8):
                    if isinstance(b, str):
                        raise S.ConvertError(b)
                    yield b
                sizes.append(rows)
                print(f"  layer {l} Engram table written ({rows} rows)", flush=True)
            for u in P.release_at.get(f, ()):
                ck.release(u)
        self.engram_rows = sizes

    def close(self):
        for p in self.spool.iterdir():
            p.unlink()
        self.spool.rmdir()


def write_experts(job, c: Converter):
    """The experts section and its layout."""
    P, w = c.plan, job.w
    job.chunks("experts", c.expert_chunks())
    if w.entries[-1][2] != P.n_layers * P.n_expert * P.blob:
        raise S.ConvertError(f"experts: {w.entries[-1][2]} bytes written, {P.n_layers * P.n_expert * P.blob} planned")
    total = P.n_layers * P.n_expert * P.blob
    head = f"# experts v5: layer gu_type d_type offset blob_bytes (n_expert {P.n_expert}, total {total})\n"
    job.bytes("experts.layout", (head + "".join("%d %d %d %d %d\n" % x for x in P.layout())).encode("utf-8"))


def write_gguf(job, c: Converter, order) -> dict:
    """The gguf section from the spooled tensors `order`: their meta.tensors entries (offset, bytes, type)."""
    t = time.time()
    offs = job.w.add_parts("gguf", [(c.out[n][0], 0, c.out[n][1]) for n in order], TENSOR_ALIGN)
    job._report("gguf", job.w.entries[-1][2], time.time() - t)
    return {n: {"type": c.out[n][2], "type_id": TYPE_ID[c.out[n][2]], "bytes": c.out[n][1], "offset": o} for n, o in zip(order, offs)}


def side_gguf(c: Converter, prefix: str, kv: dict):
    """A GGUF file of the spooled `prefix/` tensors (the drafter's or the projector's), with typed metadata `kv`."""
    from gguf_writer import GGUFWriter
    g = GGUFWriter()
    for k, (t, v) in kv.items():
        g.add(k, v, t)
    for key in sorted((k for k in c.out if k.startswith(prefix)), key=lambda k: (not k.endswith("_exps.weight"), k)):
        p, _, ty, ne = c.out[key]
        g.add_file(key[len(prefix):], ne, ty, p)
    return g


def write_dspark(job, directory, kv, name, workers, source_record):
    """Supply a GGUF pack's drafter from the release index and only the shards that hold mtp.*."""
    import deepseek41_release as R
    ck = Shards(directory, False, source_record)
    if ck.config.get("model_type") != "deepseek_v41":
        raise S.ConvertError("--dspark needs a DeepSeek-V4.1 release")
    for f in ("tokenizer.json", "tokenizer_config.json"):
        if not (directory / f).is_file():
            raise S.ConvertError(f"{directory / f} not found")
    typed_tok, release = R.model_kv(directory, ck.config, name)
    keys = ["deepseek41.embedding_length", "deepseek41.block_count", "tokenizer.ggml.tokens"]
    keys.extend(k for k in release if k.startswith("deepseek41.dspark."))
    for key in keys:
        if kv.get(key) != release[key]:
            raise S.ConvertError(f"--dspark: {key} differs between the checkpoint and GGUF")
    with multiprocessing.Pool(workers) as pool:
        c = Converter(ck, pool)
        try:
            for f in c.plan.files:
                c.spool_shard(f, "dspark/")
            g = side_gguf(c, "dspark/", R.dspark_kv(c.ck.config, typed_tok, name))
            job.chunks("dspark/gguf", g.chunks())
            files = ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
            return [source_record(directory / f) for f in files if (directory / f).is_file()] + ck.records
        finally:
            c.close()


def build(a, Job, source_record) -> None:
    """--checkpoint DIR of DeepSeek's release: the whole pack from DIR."""
    import arch as A
    import deepseek41_release as R
    import tokenizer
    from arch.deepseek41 import ENGRAM_TENSOR
    from gguf_reader import TensorInfo
    out, d = pathlib.Path(a.out), pathlib.Path(a.checkpoint)
    if out.exists() and not a.force:
        raise SystemExit(f"convert: {out} exists (use --force to overwrite)")
    arch = A.for_architecture("deepseek41")
    with multiprocessing.Pool(a.workers) as pool:
        try:
            for f in ("tokenizer.json", "tokenizer_config.json"):
                if not (d / f).is_file():
                    raise S.ConvertError(f"{d / f} not found")
            c = Converter(Shards(a.checkpoint, a.stream_shards, source_record), pool)
            name = a.name or d.name
            typed_tok, kv = R.model_kv(d, c.ck.config, name)
        except S.ConvertError as e:
            raise SystemExit(f"convert: {e}")
        partial, w = S.stage_pack(out)
        job = Job(w)
        ok = False
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tokenizer.extract_metadata(kv, pathlib.Path(tmp))
                print("writing sections:", flush=True)
                for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                    job.file(f"tokenizer/{p.name}", p)
            write_experts(job, c)
            job.chunks("engram", c.engram_chunks())
            missing = sorted(set(c.plan.items) - set(c.out))
            if missing:
                raise S.ConvertError(f"tensors never converted: {missing[:8]}")
            order = [k for k in c.plan.items if "/" not in k]
            tens = write_gguf(job, c, order)
            for n in order:
                tens[n]["shape"] = c.out[n][3]
            rows = sum(c.engram_rows)
            et = TensorInfo(ENGRAM_TENSOR, [ENGRAM_ROW, rows], F8_ROWS, "F8_E4M3_RAW", 0)
            info = {n: TensorInfo(n, t["shape"], t["type_id"], t["type"], 0) for n, t in tens.items()}
            arch.check(kv, {et.name: et})
            arch.check_tensors(info)
            engram_bytes = arch.own_section_bytes(et.name, et)
            tens[et.name] = {"type": et.type_name, "type_id": F8_ROWS, "shape": et.shape, "bytes": engram_bytes,
                             "offset": 0, "section": "engram"}
            dspark = side_gguf(c, "dspark/", R.dspark_kv(c.ck.config, typed_tok, name))
            job.chunks("dspark/gguf", dspark.chunks())
            mmproj = side_gguf(c, "vision/", R.mmproj_kv(c.ck.config, name))
            job.chunks("vision/mmproj", mmproj.chunks())
            sizes = {e[0]: e[2] for e in w.entries}
            meta = {
                "format": "xolotl", "version": 2, "name": name,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": c.ck.records,
                "gguf_kv": kv,
                "tensors": tens,
                "conversions": {"compat_bf16": False, "tensors": c.records},
                "license": arch.license(kv),
                **arch.meta_extra(kv, info, {et.name: et}),
                "mtp": None,
                "vision": {"mmproj": "vision/mmproj", "mmproj_bytes": sizes["vision/mmproj"], "extra": []},
                "dspark": {"section": "dspark/gguf", "bytes": sizes["dspark/gguf"], "architecture": "dflash"},
                "checkpoint": {
                    "dir": d.name,
                    "config_sha256": hashlib.sha256((d / "config.json").read_bytes()).hexdigest(),
                    "tokenizer_sha256": hashlib.sha256((d / "tokenizer.json").read_bytes()).hexdigest(),
                    "experts": {"format": "mxfp4", "source": "w1 (gate), w3 (up), w2 (down): weight (E2M1 pairs), "
                                "scale (E8M0 per 32)", "repack": METHODS["mxfp4"]},
                    "transforms": {k: METHODS[k] for k in sorted({r["method"] for r in c.records})},
                    "engram": {"format": "type 43 rows (E8M0 scale, 32 E4M3 codes)",
                               "source": "embed.weight (E4M3), embed.scale (E8M0 per 32)", "repack": "codes and scales unchanged"},
                },
            }
            if sizes["engram"] != engram_bytes:
                raise S.ConvertError(f"engram: {sizes['engram']} bytes written, {engram_bytes} planned")
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            w.close()
            ok = True
        except S.ConvertError as e:
            raise SystemExit(f"convert: {e}")
        finally:
            c.close()
            if not ok:
                try:
                    w.f.close()
                except OSError:
                    pass
                partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
