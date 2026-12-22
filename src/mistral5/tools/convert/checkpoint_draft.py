"""The n-gram table classes and the MTP drafter read from a checkpoint."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re

import numpy as np

import model_sections as S
from checkpoint_file import E2M1, E4M3, Checkpoint, bounded_imap, fp8_block_dequant
from quant_codecs import round_bf16 as _round_bf16  # noqa: F401  (re-exported through checkpoint.py)


class _PleView:
    """A checkpoint's tensors without the n-gram tables of the PLE layers other than `layer` (the readers below take the one
    table in view)."""

    def __init__(self, ck: Checkpoint, layer: int):
        mine = f".layers.{layer}.ple."
        self.dir, self.shards = ck.dir, ck.shards
        self.t = {k: v for k, v in ck.t.items() if ".ple.ple_embedding." not in k or mine in k}
        self._ck = ck

    def need(self, *a, **k):
        return self._ck.need(*a, **k)

    def values(self, name):
        return self._ck.values(name)


def ple_table(ck: Checkpoint, dim: int, quant: str = "q8_0", layer: int | None = None):
    """The n-gram table's reader (of PLE layer `layer`, when the checkpoint has several): NVFP4 shards with one FP32 weight_scale_2 (PleNvfp4), FP8 shards with one BF16
    weight_scale (model_sections.PleFp8, given the files that hold them; a release that consolidated its files may
    spread them over several), or BF16 / F32 shards (PleFloat). `dim` is one n-gram head's width (Spec.ple_head_dim)."""
    if layer is not None:
        ck = _PleView(ck, layer)
        if ck.t and any("ngram_embedding.weight_scale" in k and not k.endswith("weight_scale_2") for k in ck.t) \
                and not any(k.endswith("ngram_embedding.weight_scale_2") for k in ck.t):
            raise S.ConvertError("several PLE layers with FP8 n-gram tables are not supported")
    if any(k.endswith("ngram_embedding.weight_scale_2") for k in ck.t):
        return PleNvfp4(ck, dim=dim)
    if not any(k.endswith("ngram_embedding.weight_scale") for k in ck.t) \
            and any(re.search(r"ngram_embedding\.(shard_\d+\.)?weight$", k) for k in ck.t):
        return PleFloat(ck, dim, quant=quant)
    hits = sorted({ck.t[k][0] for k in ck.t
                   if "ngram_embedding.shard_" in k or k.endswith("ngram_embedding.weight_scale")})
    if not any(k.endswith("ngram_embedding.weight_scale") for k in ck.t):
        raise S.ConvertError(f"{ck.dir}: no ngram_embedding.weight_scale")
    if not hits:
        raise S.ConvertError(f"{ck.dir}: no ngram_embedding shards")
    return S.PleFp8([str(p) for p in hits], quant=quant, dim=dim)


class PleNvfp4:
    """The n-gram table of a checkpoint that stores it as NVFP4 shards (`...ngram_embedding.shard_K.weight`, E2M1 pairs,
    with `.weight_scale`, UE4M3 per 16 values) and one FP32 `...ngram_embedding.weight_scale_2`, as Q8_0 rows: values
    are code x block scale x weight_scale_2, re-blocked per 32 values. The shards may sit in several files."""

    def __init__(self, ck: Checkpoint, chunk_rows: int = 65536, *, dim: int):
        self.chunk_rows, self.dim = chunk_rows, dim
        g = [k for k in ck.t if k.endswith("ngram_embedding.weight_scale_2")]
        if len(g) != 1:
            raise S.ConvertError(f"{ck.dir}: {len(g)} ngram_embedding.weight_scale_2 tensors")
        stem = g[0][:-len("weight_scale_2")]
        ck.need(g[0], "F32", (1,))
        self.scale = float(ck.values(g[0])[0])
        found = {int(m.group(1)) for k in ck.t for m in [re.fullmatch(re.escape(stem) + r"shard_(\d+)\.weight", k)] if m}
        if not found:
            raise S.ConvertError(f"{ck.dir}: no n-gram table shards beside {g[0]}")
        missing = sorted(set(range(max(found) + 1)) - found)
        if missing:
            raise S.ConvertError(f"the PLE table lacks shards {missing[:8]} of {max(found) + 1}")
        self.shards = []
        for i in range(max(found) + 1):
            k = f"{stem}shard_{i}."
            shape = ck.t[k + "weight"][3]
            rows = shape[0] if shape else 0
            ck.need(k + "weight", "U8", (rows, dim // 2))
            ck.need(k + "weight_scale", "F8_E4M3", (rows, dim // 16))
            w, s = ck.t[k + "weight"], ck.t[k + "weight_scale"]
            self.shards.append((w[0], w[1], s[0], s[1], rows))
        self.paths = sorted({x for w, _, s, _, _ in self.shards for x in (w, s)} | {ck.t[g[0]][0]})
        self.rows = sum(sh[4] for sh in self.shards)
        self.nbytes = self.rows * (dim // 32 * 34)
        self.type_name, self.type_id = S.PLE_TYPES["q8_0"]
        self.conversion = {"src_type": "NVFP4", "dst_type": "Q8_0",
                           "method": "e2m1 code x ue4m3 scale per 16 x fp32 weight_scale_2, Q8_0 blocks of 32 "
                                     "(ggml reference rounding)", "scale": self.scale}

    def jobs(self):
        for wp, wo, sp, so, rows in self.shards:
            for r in range(0, rows, self.chunk_rows):
                n = min(self.chunk_rows, rows - r)
                yield (str(wp), wo + r * self.dim // 2, str(sp), so + r * self.dim // 16, n, self.scale, self.dim)

    def chunks(self, pool, depth: int = 16):
        """The Q8_0 rows in order, made on `pool` with at most `depth` chunks in flight."""
        yield from bounded_imap(pool, _ple_nvfp4_job, self.jobs(), depth)


class PleFloat:
    """The n-gram table of a checkpoint that stores it as BF16 or F32 shards (`...ngram_embedding.shard_K.weight`, rows
    of one head's width) or as one `...ngram_embedding.weight`, as rows of `quant` (Q8_0 or IQ4_NL) rounded once from
    the values, or as BF16 rows kept as stored (an F32 value rounded once to BF16)."""

    def __init__(self, ck: Checkpoint, dim: int, chunk_rows: int = 65536, quant: str = "q8_0"):
        if quant not in S.PLE_QUANTS:
            raise S.ConvertError(f"{quant}: the PLE is iq4_nl, q8_0 or bf16")
        if dim % 32:
            raise S.ConvertError(f"PLE rows of {dim} values are not whole blocks of 32")
        self.chunk_rows, self.dim, self.quant = chunk_rows, dim, quant
        found = {int(m.group(1)): k for k in ck.t for m in [re.search(r"ngram_embedding\.shard_(\d+)\.weight$", k)] if m}
        whole = [k for k in ck.t if k.endswith("ngram_embedding.weight")]
        if whole and not found:   # one tensor: the table as the model holds it (padded rows included)
            found = {0: whole[0]}
        missing = sorted(set(range(max(found) + 1)) - set(found))
        if missing:
            raise S.ConvertError(f"the PLE table lacks shards {missing[:8]} of {max(found) + 1}")
        self.shards = []
        for i in range(max(found) + 1):
            _, _, dt, shape, _ = ck.t[found[i]]
            if dt not in ("BF16", "F32") or len(shape) != 2 or shape[1] != dim:
                raise S.ConvertError(f"{found[i]} is {dt} {shape}, expected BF16 or F32 rows of {dim}")
            self.shards.append((ck.t[found[i]][0], ck.t[found[i]][1], dt, shape[0]))
        self.paths = sorted({sh[0] for sh in self.shards})
        self.rows = sum(sh[3] for sh in self.shards)
        self.nbytes = self.rows * S.ple_row_bytes(quant, dim)
        self.type_name, self.type_id = S.PLE_TYPES[quant]
        self.conversion = {"src_type": "BF16/F32", "dst_type": self.type_name,
                           "method": (("BF16 rows kept as stored (two bytes a value)"
                                       if not any(sh[2] == "F32" for sh in self.shards) else
                                       "BF16 rows; the F32 values rounded once (nearest even)")
                                      if quant == "bf16" else
                                      f"{self.type_name} {S.PLE_FP8_METHOD[quant]} from the stored values")}

    def jobs(self):
        for path, off, dt, rows in self.shards:
            w = 2 if dt == "BF16" else 4
            for r in range(0, rows, self.chunk_rows):
                yield (str(path), off + r * self.dim * w, dt, min(self.chunk_rows, rows - r), self.dim, self.quant)

    def chunks(self, pool, depth: int = 16):
        yield from bounded_imap(pool, _ple_float_job, self.jobs(), depth)


def _ple_float_job(args):
    path, off, dt, rows, dim, quant = args
    n = rows * dim
    if dt == "BF16":
        raw = np.fromfile(path, dtype="<u2", count=n, offset=off)
        x = S._bf16_to_f32(raw)
    else:
        raw = None
        x = np.fromfile(path, dtype="<f4", count=n, offset=off)
    if not np.isfinite(x).all():
        raise S.ConvertError("the n-gram table holds a non-finite value")
    if quant == "iq4_nl":
        return S.iq4_nl(x)
    if quant == "q8_0":
        return S.q8_0(x)
    if raw is not None:
        return raw.tobytes()
    bits = _round_bf16(x)
    if ((bits & 0x7FFF) == 0x7F80).any():
        raise S.ConvertError("the F32 table overflows BF16")
    return bits.tobytes()


def _ple_nvfp4_job(args):
    """Rows of an NVFP4 table shard as Q8_0. Code x block scale is exact in f32, so weight_scale_2 rounds each value
    once."""
    wp, wo, sp, so, rows, scale, dim = args
    codes = np.fromfile(wp, dtype=np.uint8, count=rows * dim // 2, offset=wo).reshape(rows, -1)
    sc = np.fromfile(sp, dtype=np.uint8, count=rows * dim // 16, offset=so).reshape(rows, -1)
    if (sc & 0x80).any() or (sc == 0x7F).any():
        raise S.ConvertError(f"a UE4M3 scale with the sign bit set or NaN at {pathlib.Path(sp).name}+{so}")
    v = np.empty((rows, dim), np.uint8)
    v[:, 0::2], v[:, 1::2] = codes & 15, codes >> 4
    x = E2M1[v] * np.repeat(E4M3[sc], 16, axis=1) * np.float32(scale)
    if not np.isfinite(x).all():
        raise S.ConvertError("the NVFP4 table holds a non-finite value")
    return S.q8_0(x)


# ------------------------------------------------------------------ the drafter (MTP layer) from the checkpoint
class CheckpointMtp:
    """The draft layer's sections (`mtp/dense`, its index, `mtp/experts`) from the checkpoint's own `mtp.*` tensors, in the
    layout model_sections.Mtp writes from a fetched directory: every tensor but the experts by name, each at a multiple of
    256 (norms F32 with the "+1" folded in, the projections MTP_Q8 names as Q8_0, the rest BF16), then one Q2_0 blob per
    expert at the model's widths.  BF16 or block-FP8 tensors (the latter are dequantized and rounded to BF16 once)."""

    tuned = None
    tuned_sha256 = None

    def __init__(self, ck: Checkpoint, held_elsewhere=frozenset()):
        """`held_elsewhere`: the mtp/dense names of tensors the pack keeps in another section alone (a --one-copy pack's
        hyper-connection matrices, in hc_fp8); they stay out of mtp/dense."""
        tc = ck.text
        self.ck = ck
        self.h, self.ff, self.ne = int(tc["hidden_size"]), int(tc["moe_intermediate_size"]), int(tc["num_experts"])
        self.names = sorted(n for n in ck.t if n.startswith("mtp.") and not n.endswith("weight_scale_inv")
                            and not re.match(r"mtp\.layers\.0\.mlp\.experts\.", n)
                            and self.dense_name(n) not in held_elsewhere)
        if not self.names:
            raise S.ConvertError("the checkpoint has no mtp.* tensors")
        p = "mtp.layers.0.mlp.experts."
        self.fused = p + "gate_up_proj" in ck.t
        if not self.fused and p + "0.gate_proj.weight" not in ck.t:
            raise S.ConvertError(f"the checkpoint's drafter has neither {p}gate_up_proj nor {p}<e>.gate_proj.weight")
        if self.fused:
            for n, shp in ((p + "gate_up_proj", [self.ne, 2 * self.ff, self.h]), (p + "down_proj", [self.ne, self.h, self.ff])):
                ck.need(n, "BF16", shp)
        self.dense_lines: list[str] = []
        self.dense_bytes = 0

    def source_sha256(self) -> str:
        """Hash the raw MTP tensors with the same digest format as the fetched manifest."""
        digests = {}
        for name, (path, offset, _, _, size) in self.ck.t.items():
            if not name.startswith("mtp."):
                continue
            if offset < 0 or size < 0:
                raise S.ConvertError(f"{path.name}: invalid byte range for draft tensor {name}")
            digest = hashlib.sha256()
            with path.open("rb") as f:
                f.seek(offset)
                remaining = size
                while remaining:
                    chunk = f.read(min(1 << 24, remaining))
                    if not chunk:
                        raise S.ConvertError(f"{path.name}: short read of draft tensor {name}")
                    digest.update(chunk)
                    remaining -= len(chunk)
            digests[name] = digest.hexdigest()
        return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()

    def _bf16(self, name) -> np.ndarray:
        """A tensor's values as BF16 bits (uint16), shaped."""
        p, off, dt, shape, nb = self.ck.t[name]
        if dt == "BF16":
            return np.fromfile(p, dtype="<u2", count=nb // 2, offset=off).reshape(shape)
        base = name[:-len(".weight")] if name.endswith(".weight") else name
        if dt == "F8_E4M3" and base + ".weight_scale_inv" in self.ck.t and len(shape) == 2:
            sc = np.asarray(self.ck.values(base + ".weight_scale_inv"), np.float32)
            codes = np.fromfile(p, dtype=np.uint8, count=nb, offset=off).reshape(shape)
            x = fp8_block_dequant(codes, sc, np.arange(shape[0]), shape[1])
            return _round_bf16(x)
        if dt == "F32":
            return _round_bf16(np.fromfile(p, dtype="<f4", count=nb // 4, offset=off).reshape(shape))
        raise S.ConvertError(f"{name} is {dt}; the drafter's tensors are read from BF16, F32 or block FP8")

    @staticmethod
    def dense_name(name: str) -> str:
        """A checkpoint tensor's name in mtp/dense.index: without `mtp.` and the layer's `layers.0.`."""
        short = name[len("mtp."):]
        return short[len("layers.0."):] if short.startswith("layers.0.") else short

    def dense_chunks(self):
        off = 0
        for name in self.names:
            short = self.dense_name(name)
            u16 = self._bf16(name)
            if u16.ndim == 1:      # norm weights: the Gemma RMSNorm "+1"
                arr = S._bf16_to_f32(u16) + 1.0
                raw, kind, rows, cols = arr.astype(np.float32).tobytes(), "f32", 1, arr.size
            else:
                u16 = u16.reshape(u16.shape[0], -1)
                rows, cols = u16.shape
                if short in S.MTP_Q8:
                    raw, kind = S.q8_0(S._bf16_to_f32(u16)), "q8_0"
                else:
                    raw, kind = u16.tobytes(), "bf16"
            pad = (-off) % 256
            if pad:
                yield b"\0" * pad
                off += pad
            yield raw
            self.dense_lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
        self.dense_bytes = off

    def dense_index(self) -> bytes:
        return ("\n".join(self.dense_lines) + "\n").encode("utf-8")

    @property
    def expert_bytes(self) -> int:
        return self.ne * 3 * (self.h * self.ff * 18 // 64)

    def expert_chunks(self, pool=None, depth: int = 16):
        """One Q2_0 blob per expert, each quantized on its own."""
        p = "mtp.layers.0.mlp.experts."
        if self.fused:
            gu, dn = self.ck.t[p + "gate_up_proj"], self.ck.t[p + "down_proj"]
            jobs = (("fused", (gu[0], gu[1]), (dn[0], dn[1]), self.h, self.ff, e) for e in range(self.ne))
        else:
            def mats(e):
                return tuple(self._where(f"{p}{e}.{r}.weight") for r in ("gate_proj", "up_proj", "down_proj"))
            jobs = (("per", mats(e), None, self.h, self.ff, e) for e in range(self.ne))
        if pool is not None:
            yield from bounded_imap(pool, _ck_mtp_expert_job, jobs, depth)
            return
        for j in jobs:
            yield _ck_mtp_expert_job(j)

    def _where(self, name):
        p, off, dt, shape, nb = self.ck.t[name]
        base = name[:-len(".weight")]
        si = self.ck.t.get(base + ".weight_scale_inv")
        return (p, off, dt, tuple(shape), None if si is None else (si[0], si[1], si[2], tuple(si[3])))


def _ck_mat(ent) -> np.ndarray:
    """One drafter expert matrix (BF16 or block FP8) as float32."""
    p, off, dt, shape, si = ent
    n = int(np.prod(shape))
    if dt == "BF16":
        return S._bf16_to_f32(np.fromfile(p, dtype="<u2", count=n, offset=off)).reshape(shape)
    if dt == "F8_E4M3" and si is not None:
        sp, so, sdt, sshape = si
        ns = int(np.prod(sshape))
        sc = (np.fromfile(sp, dtype="<f4", count=ns, offset=so) if sdt == "F32"
              else S._bf16_to_f32(np.fromfile(sp, dtype="<u2", count=ns, offset=so))).reshape(sshape)
        codes = np.fromfile(p, dtype=np.uint8, count=n, offset=off).reshape(shape)
        return fp8_block_dequant(codes, sc, np.arange(shape[0]), shape[1])
    raise ValueError(f"a drafter expert matrix is {dt}")


def _ck_mtp_expert_job(args):
    how, a, b, h, ff, e = args
    if how == "fused":
        (gp, go), (dp, do) = a, b
        g = S._bf16_to_f32(np.fromfile(gp, dtype="<u2", count=2 * ff * h, offset=go + e * 2 * ff * h * 2))
        d = S._bf16_to_f32(np.fromfile(dp, dtype="<u2", count=h * ff, offset=do + e * h * ff * 2))
    else:
        gate, up, down = (_ck_mat(m) for m in a)
        g, d = np.concatenate([gate, up]), down
    g = S.q2_0(g).reshape(2 * ff, h // 64, 18)
    d = S.q2_0(d).reshape(h, ff // 64, 18)
    return S.mtp_blob(g, d)
