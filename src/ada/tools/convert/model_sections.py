"""Sections of a .xolotl file built from the source weights, for tools/convert/convert.py.

  dense / dense.index       float tensors in the form the engine reads, and the table of every non-expert tensor
  experts / experts.layout  per layer, n_expert blobs of [gate | up | down] rows, and where each layer starts
  mtp/dense, mtp/dense.index, mtp/experts  the draft layer from the BF16 `mtp.*` tensors (tools/convert/mtp_fetch.py)

Sections are produced as byte-chunk iterators for ModelWriter.add_chunks. Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
import struct
import sys
import time
import warnings
from collections import deque
from uuid import uuid4

import numpy as np
import os

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import ggufq  # noqa: E402
from arch import REGISTRY, for_architecture  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import ModelWriter  # noqa: E402
from quant_codecs import (IQ4_NL_TABLE, Q6K_BLOCK, Q6K_BYTES, _FP8_E4M3_TABLE, _IQ4_NL_LANES,  # noqa: F401
                         _IQ4_NL_MID, _bf16_to_f32, fp8_e4m3_table, iq4_nl, q2_0, q6_k, q8_0, round_bf16_f64)


class ConvertError(Exception):
    """An input that cannot be converted; the message says why."""


def stage_pack(out: pathlib.Path) -> tuple[pathlib.Path, ModelWriter]:
    """Give each converter its own staging file on the output filesystem."""
    partial = out.with_name(f".{out.name}.{uuid4().hex}.partial")
    try:
        return partial, ModelWriter(str(partial), exclusive=True)
    except FileExistsError:
        raise                                  # this file belongs to someone else
    except OSError:
        partial.unlink(missing_ok=True)
        raise


def publish_pack(partial: pathlib.Path, out: pathlib.Path, force: bool) -> None:
    """Publish a complete pack atomically and respect --force even when another writer finished first."""
    try:
        if os.name == "nt":
            # Windows scanners can keep a completed multi-GiB pack open without FILE_SHARE_DELETE.
            move = os.replace if force else os.rename
            for attempt in range(121):
                try:
                    move(partial, out)
                    break
                except OSError as e:
                    if getattr(e, "winerror", None) != 32 or attempt == 120:
                        raise
                    time.sleep(0.5)
        elif force:
            os.replace(partial, out)
        else:
            os.link(partial, out)               # create the destination name only if it is still absent
    except FileExistsError:
        raise SystemExit(f"convert: {out} exists (use --force to overwrite)") from None
    finally:
        partial.unlink(missing_ok=True)


FLOAT = {"BF16", "F32", "F16"}
ROLES = ("gate", "up", "down")
ALIGN = 64                      # between the tensors of `dense`
EXPERT_RE = re.compile(r"^blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.(weight|scale|input_scale)$")
EXPERT_ANY_RE = re.compile(r"^blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.")
STANDARD_META_PREFIXES = frozenset({"general", "tokenizer", "split", "quantize", "imatrix"})
UNSUPPORTED_META_PREFIXES = frozenset({"macaq"})
KIND = {"BF16": "4", "F16": "5", "F32": "2"}
QWEN = for_architecture("qwen4exp")


def form_of(name: str, arch=QWEN):
    return arch.form_of(name)


# ------------------------------------------------------------------ the source model
def expand_shards(first: pathlib.Path) -> list[pathlib.Path]:
    """`<name>-00001-of-0000N.gguf` -> all N shards (a missing one is an error); any other name -> itself."""
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first.name)
    if not m:
        return [first]
    total = int(m.group(2))
    paths = [first.with_name(first.name[:m.start()] + "-%05d-of-%05d.gguf" % (i, total)) for i in range(1, total + 1)]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise ConvertError("missing model shards: " + ", ".join(missing))
    return paths


def check_split(files) -> None:
    """The split keys as the engine checks them: shard 1 carries the metadata and every shard declares split.count / split.no consistently."""
    n = len(files)
    meta0 = files[0].metadata
    if n == 1:
        if int(meta0.get("split.count", 1)) > 1:
            raise ConvertError(f"{files[0].path.name} is shard 1 of {meta0['split.count']}, but its name has no "
                               "-00001-of-0000N.gguf to find the others by")
        return
    if "general.architecture" not in meta0:
        raise ConvertError(f"{files[0].path.name} has no general.architecture; the first shard of a split model "
                           "carries the metadata")
    total = meta0.get("split.tensors.count")
    for i, g in enumerate(files):
        md = g.metadata
        if md.get("split.count") != n or md.get("split.no") != i or \
                (total is not None and md.get("split.tensors.count") != total):
            raise ConvertError(f"{g.path.name} does not declare itself shard {i + 1} of {n} of this model "
                               "(split.count / split.no / split.tensors.count)")
    if total is not None and sum(len(g.tensors) for g in files) != total:
        raise ConvertError(f"the {n} shards hold {sum(len(g.tensors) for g in files)} tensors, but "
                           f"split.tensors.count is {total}")


class SourceModel:
    """All shards of one model: name -> (GGUFFile, TensorInfo, shard path), in file order."""

    def __init__(self, paths, described=frozenset(), size_of=None, ignore_meta=()):
        """`described`: tensors whose shard may stop after its header; their names land in `short`.
            `size_of(name, tensor)`: the bytes the tensor occupies (default: the GGUF block geometry), which for an
            Engram table of type 43 (264 bytes a 256-value row) is not what the geometry says.
            `ignore_meta`: metadata key prefixes (e.g. 'wisp') to skip with a warning instead of refusing."""
        self.paths = [pathlib.Path(p) for p in paths]
        self.files = [GGUFFile(p) for p in self.paths]
        self.sizes = [p.stat().st_size for p in self.paths]
        check_split(self.files)
        arch_name = self.files[0].metadata.get("general.architecture")
        ignored_prefixes = {
            part.strip().rstrip(".")
            for raw in (ignore_meta or ())
            for part in str(raw).split(",")
            if part.strip().rstrip(".")
        }
        arch = for_architecture(arch_name)
        allowed_prefixes = STANDARD_META_PREFIXES | {arch.name} | \
            ({name for name, registered in REGISTRY.items() if registered is arch}) | \
            ({arch_name} if isinstance(arch_name, str) and arch_name else set())
        foreign_arch_prefixes = set(REGISTRY) - allowed_prefixes
        warned_meta_prefixes = set()
        for p, g in zip(self.paths, self.files):
            unknown_keys = []
            unknown_prefixes = set()
            for key in g.metadata:
                prefix = key.split(".", 1)[0]
                if prefix in allowed_prefixes or prefix in ignored_prefixes:
                    continue
                if prefix in foreign_arch_prefixes or prefix in UNSUPPORTED_META_PREFIXES:
                    unknown_keys.append(key)
                else:
                    unknown_prefixes.add(prefix)
            if unknown_keys:
                unknown_keys.sort()
                shown = ", ".join(unknown_keys[:4]) + (f", and {len(unknown_keys) - 4} more" if len(unknown_keys) > 4 else "")
                raise ConvertError(f"{p.name}: unsupported GGUF metadata ({shown})")
            for prefix in sorted(unknown_prefixes - warned_meta_prefixes):
                warnings.warn(f"{p.name}: unrecognized GGUF metadata prefix {prefix!r} is preserved in gguf_kv "
                              "but is not interpreted by the converter", UserWarning, stacklevel=2)
                warned_meta_prefixes.add(prefix)
            ignored_keys = sorted(k for k in g.metadata if k.split(".", 1)[0] in ignored_prefixes and k.split(".", 1)[0] not in allowed_prefixes)
            if ignored_keys:
                shown = ", ".join(ignored_keys[:4]) + (f", and {len(ignored_keys) - 4} more" if len(ignored_keys) > 4 else "")
                print(f"warning: {p.name}: ignoring GGUF metadata ({shown})", flush=True)
        self.size_of = size_of or (lambda name, t: t.expected_bytes())
        self._maps: dict[pathlib.Path, np.ndarray] = {}
        self.where: dict[str, tuple] = {}
        self.short: set[str] = set()
        for p, g, size in zip(self.paths, self.files, self.sizes):
            for t in g.tensors:
                if EXPERT_ANY_RE.match(t.name) and not EXPERT_RE.match(t.name):
                    raise ConvertError(f"{p.name}: unsupported expert tensor {t.name}")
                n = self.size_of(t.name, t)
                if n is not None and g.data_start + t.offset + n > size and t.name in described:
                    self.short.add(t.name)
                elif n is None or g.data_start + t.offset + n > size:
                    raise ConvertError(f"{p.name}: unsupported or truncated tensor {t.name}")
                if t.name in self.where:
                    raise ConvertError(f"{p.name}: duplicate tensor {t.name}")
                self.where[t.name] = (g, t, p)

    def bytes(self, name: str) -> np.ndarray:
        return self.bytes_len(name, self.size_of(name, self.where[name][1]))

    def bytes_len(self, name: str, n: int) -> np.ndarray:
        """The tensor's raw bytes, the first `n` of them (a row type larger than the GGUF's block geometry)."""
        g, t, p = self.where[name]
        if p not in self._maps:
            self._maps[p] = np.memmap(p, dtype=np.uint8, mode="r")
        a = g.data_start + t.offset
        return self._maps[p][a:a + n]

    def abs_range(self, name: str):
        """(shard path, absolute offset, size) of a tensor's bytes."""
        g, t, p = self.where[name]
        return p, g.data_start + t.offset, self.size_of(name, t)


def is_expert(name: str) -> bool:
    return bool(EXPERT_RE.match(name))


# ------------------------------------------------------------------ dense
def _dequantize(raw: np.ndarray, type_name: str) -> np.ndarray:
    """The tensor's values as float32 (floats exactly, quantized types through tools/ggufq.py)."""
    if type_name == "F32":
        return raw.view(np.float32)
    if type_name == "F16":
        return raw.view(np.float16).astype(np.float32)
    if type_name == "BF16":
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return ggufq.dequantize(raw, ggufq.GGMLQuantizationType[type_name]).astype(np.float32).reshape(-1)


def bf16_bytes(raw: np.ndarray, type_name: str) -> bytes:
    """Round-to-nearest-even BF16 of the tensor's values (ggml's conversion, halfway cases included)."""
    values = ggufq.dequantize(raw, ggufq.GGMLQuantizationType[type_name])
    if not np.isfinite(values).all():
        raise ValueError("cannot convert non-finite weights to BF16")
    return ggufq.quantize(values, ggufq.GGMLQuantizationType.BF16).tobytes()


def f16_values(values: np.ndarray, name: str) -> np.ndarray:
    """values -> F16, nearest-even; refuses a value that is not finite or overflows F16."""
    if not np.isfinite(values).all():
        raise ValueError(f"{name}: cannot convert non-finite weights to F16")
    with np.errstate(over="ignore"):
        h = values.astype(np.float16)
    if not np.isfinite(h).all():
        raise ValueError(f"{name}: a value is beyond F16's range, which the engine reads it as")
    return h


def convert_tensor(name: str, type_name: str, raw: np.ndarray, compat_bf16: bool, arch=QWEN):
    """The dense form of one tensor: (index kind, stored bytes, destination bytes, record or None), or an error string.
        `record` describes a conversion for meta.conversions."""
    form = arch.form_of(name)
    if form is None or form == type_name:
        return KIND[type_name], raw.tobytes(), raw.nbytes, None
    values = _dequantize(raw, type_name)
    rec = {"src_type": type_name, "dst_type": form}
    if form == "BF16":
        u = values.view(np.uint32) if type_name == "F32" else None
        if u is not None and not np.count_nonzero(u & 0xFFFF):
            if not np.isfinite(values).all():
                return f"{name} is F32 with non-finite values; refused rather than converted"
            data = (u >> 16).astype("<u2").tobytes()       # exact BF16 values
            rec.update(method="f32->bf16: the values are BF16's (low 16 bits zero)", exact=True, max_abs_err=0.0)
            return "4", data, len(data), rec
        if not compat_bf16:
            what = "F32 with values that are not BF16" if type_name == "F32" else type_name
            return f"{name} is {what}, but the engine requires BF16; use --compat-bf16 (rounds to nearest-even)"
        data = bf16_bytes(raw, type_name)
        got = (np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        rec.update(method="dequantize->bf16 round-to-nearest-even (--compat-bf16)" if type_name not in FLOAT else
                   "%s->bf16 round-to-nearest-even (--compat-bf16)" % type_name.lower())
        rec.update(exact=bool(np.array_equal(got, values)),
                   max_abs_err=float(np.max(np.abs(got.astype(np.float64) - values))) if values.size else 0.0)
        return "4", data, len(data), rec
    if form == "F16":
        if type_name not in ("F32", "BF16") and not compat_bf16:
            return f"{name} is {type_name}, but the engine reads F16; use --compat-bf16 (rounds to nearest-even)"
        h = f16_values(values, name)
        err = float(np.max(np.abs(h.astype(np.float64) - values))) if values.size else 0.0
        rec.update(exact=bool(np.array_equal(h.astype(np.float32), values)), max_abs_err=err)
        if type_name == "BF16" and not compat_bf16 and not rec["exact"]:
            return f"{name} is BF16 with values F16 cannot hold exactly; use --compat-bf16 (rounds to nearest-even)"
        if type_name == "F32":
            # stored as F32 (index kind 3); the loader narrows to F16
            rec.update(method="f32->f16 by the loader (index kind 3, round-to-nearest-even)")
            return "3", raw.tobytes(), raw.nbytes // 2, rec
        rec.update(method=("%s->f16, every value exact (a BF16 conv weight)" if rec["exact"] and not compat_bf16
                           else "%s->f16 round-to-nearest-even (--compat-bf16)") % type_name.lower())
        data = h.astype("<f2").tobytes()
        return "5", data, len(data), rec
    # form == "F32"
    if type_name not in ("F16", "BF16") and not compat_bf16:
        return f"{name} is {type_name}, but the engine reads F32; use --compat-bf16"
    data = values.astype("<f4").tobytes()
    rec.update(method="%s->f32 widening" % type_name.lower(), exact=True, max_abs_err=0.0)
    return "2", data, len(data), rec


def _sha256_array(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    chunk = 64 << 20
    for i in range(0, arr.size, chunk):
        h.update(arr[i:i + chunk])
    return h.hexdigest()


def q8_0_tensor(raw: np.ndarray, type_name: str) -> tuple[bytes, dict]:
    """Round a float dense projection tensor to GGUF Q8_0 blocks (blocks of 32, fp16 d = amax / 127)."""
    values = _dequantize(raw, type_name)
    if not np.isfinite(values).all():
        raise ValueError("cannot convert non-finite weights to Q8_0")
    data = q8_0(values)
    rec = {
        "src_type": type_name,
        "dst_type": "Q8_0",
        "method": f"{type_name.lower()}->q8_0 (--compat-bf16)",
        "exact": False,
        "source_sha256": _sha256_array(raw),
    }
    return data, rec


class Dense:
    """The `dense` section: `plan` validates every tensor first, `chunks` streams the pool and fills `rows` and `records`,
        `index_text` is the `dense.index`."""

    def __init__(self, model: SourceModel, compat_bf16: bool = False, arch=QWEN, only=None):
        """`only`: a predicate on tensor names; the tensors it rejects are not in this pool."""
        self.model = model
        self.arch = arch
        self.compat_bf16 = compat_bf16
        self.todo = []
        self.rows: list[list[str]] = []
        self.records: list[dict] = []
        self.pool_bytes = 0
        problems = []
        for name, (g, t, p) in model.where.items():
            if is_expert(name) or name in arch.not_in_dense or (only is not None and not only(name)):
                continue
            form = arch.form_of(name)
            # quantized tensors are served from the source unless the pool needs them dequantized (--compat-bf16);
            # float dense projections on architectures that only read quantized projections are rounded to Q8_0 under --compat-bf16
            native = (t.type_name not in FLOAT and arch.native(name, t.type_name)) or (
                compat_bf16 and arch.needs_q8_proj(name, t.type_name, t.shape)
            )
            # a row gives the first dimension and the rest flattened; meta.tensors has a served tensor's own shape
            if t.type_name not in FLOAT and not native and not compat_bf16:
                problems.append(f"{name} is {t.type_name}, but the engine requires {form}; use --compat-bf16")
            self.todo.append((name, t, p, native))
        if problems:
            more = f"\n... and {len(problems) - 8} more" if len(problems) > 8 else ""
            raise ConvertError("\n".join(problems[:8]) + more)

    def chunks(self):
        at = 0
        for name, t, p, native in self.todo:
            ne0 = int(t.shape[0])
            ne1 = math.prod(int(d) for d in t.shape[1:]) if len(t.shape) > 1 else 0
            if native:
                self.rows.append([name, "0", "0", "0", "0", "0", "0", str(ne0), str(ne1), "8", "0", "32"] + ["0"] * 7)
                continue
            raw = self.model.bytes(name)
            try:
                got = convert_tensor(name, t.type_name, raw, self.compat_bf16, self.arch)
            except ValueError as e:
                got = str(e)
            if isinstance(got, str):
                raise ConvertError(got)
            kind, data, dst_bytes, rec = got
            if rec is not None:
                self.records.append({"name": name, "shard": p.name, **rec,
                                     "source_sha256": _sha256_array(raw)})
            self.rows.append([name, "0", kind, str(at), str(len(data)), "0", str(dst_bytes), str(ne0), str(ne1),
                              "0", "0", "1"] + ["0"] * 7)
            yield data
            pad = (-len(data)) % ALIGN
            if pad:
                yield b"\0" * pad
            at += len(data) + pad

    def index_text(self) -> bytes:
        at = 0
        for r in self.rows:
            r[5] = str(at)
            at += (int(r[6]) + ALIGN - 1) // ALIGN * ALIGN
        self.pool_bytes = at
        out = ["# dense index v3\n", "# align %d pool %d tensors %d\n" % (ALIGN, at, len(self.rows))]
        out += [" ".join(r) + "\n" for r in self.rows]
        return "".join(out).encode("utf-8")


# ------------------------------------------------------------------ experts
class Experts:
    """The `experts` section and its `experts.layout`; each role is resolved by name in the shard that holds it."""

    def __init__(self, model: SourceModel, layers=None):
        """`layers`: the layer ids that hold routed experts (default 0 .. the last layer with expert tensors); the
            layout lists exactly these, by layer id."""
        T = {n: w[1] for n, w in model.where.items()}
        exps = [n for n in T if n.startswith("blk.") and n.endswith("_exps.weight")]
        if not exps:
            raise ConvertError("the model has no expert tensors (blk.N.ffn_{gate,up,down}_exps.weight)")
        self.model = model
        self.layers = list(layers) if layers is not None else list(range(1 + max(int(n.split(".")[1]) for n in exps)))
        if not self.layers:
            raise ConvertError("no layer holds routed experts")
        self.n_layers = len(self.layers)
        # router rows = experts kept (a pruned model has fewer)
        self.n_expert = int(T["blk.%d.ffn_gate_inp.weight" % self.layers[0]].shape[1])
        if any(int(T["blk.%d.ffn_gate_inp.weight" % l].shape[1]) != self.n_expert for l in self.layers):
            raise ConvertError("the routers disagree on the expert count; a per-layer pruned model cannot be converted")
        self.layout = []
        offset = 0
        for l in self.layers:
            names = ["blk.%d.ffn_%s_exps.weight" % (l, r) for r in ROLES]
            if any(n not in T for n in names):
                raise ConvertError("layer %d: missing %s" % (l, ", ".join(n for n in names if n not in T)))
            ts = [T[n] for n in names]
            if any(t.expected_bytes() is None or len(t.shape) != 3 or int(t.shape[2]) != self.n_expert for t in ts):
                raise ConvertError("layer %d: an expert tensor is not [*, *, %d] of whole blocks" % (l, self.n_expert))
            per = [t.expected_bytes() // self.n_expert for t in ts]
            blob = sum(per)
            self.layout.append((l, ts[0].type_id, ts[2].type_id, offset, blob, names, ts[1].type_id))
            offset += blob * self.n_expert
        self.total = offset

    def layout_text(self) -> bytes:
        """v5; v7 (a sixth column, the up rows' type) only when a layer's gate and up differ in type, so every other
            model stays readable by engines from before v7."""
        mixed = any(gt != ut for _, gt, _, _, _, _, ut in self.layout)
        if not mixed:
            head = ("# experts v5: layer gu_type d_type offset blob_bytes (n_expert %d, total %d)\n"
                    % (self.n_expert, self.total))
            return (head + "".join("%d %d %d %d %d\n" % (l, gt, dt, off, blob)
                                   for l, gt, dt, off, blob, _, _ in self.layout)).encode("utf-8")
        head = ("# experts v7: layer gu_type d_type offset blob_bytes up_type (n_expert %d, total %d)\n"
                % (self.n_expert, self.total))
        return (head + "".join("%d %d %d %d %d %d\n" % (l, gt, dt, off, blob, ut)
                               for l, gt, dt, off, blob, _, ut in self.layout)).encode("utf-8")

    def chunks(self, group: int = 32):
        """The blobs layer by layer, `group` experts at a time: each expert is [gate | up | down] of its slices."""
        for l, gt, dt, off, blob, names, _ in self.layout:
            arrays = [self.model.bytes(n).reshape(self.n_expert, -1) for n in names]
            for s in range(0, self.n_expert, group):
                yield np.concatenate([a[s:s + group] for a in arrays], axis=1).tobytes()


NVFP4 = 40
NVFP4_TAIL = 16          # per expert, after down: FP32 {s_gate, s_up, s_down, 0}


def nvfp4_row_bytes(n: int) -> int:
    """Bytes of one NVFP4 row of n values (blocks of 64 in 36 bytes)."""
    if n % 64:
        raise ConvertError(f"an NVFP4 row of {n} values is not whole blocks")
    return n // 64 * 36


def nvfp4_layout_text(n_expert: int, total: int, layout) -> bytes:
    """The v6 `experts.layout`: one `layer gu_type d_type offset blob_bytes` line per layer."""
    head = ("# experts v6: layer gu_type d_type offset blob_bytes (n_expert %d, total %d); "
            "an NVFP4 blob ends in FP32 {s_gate, s_up, s_down, 0}\n" % (n_expert, total))
    return (head + "".join("%d %d %d %d %d\n" % x for x in layout)).encode("utf-8")


# ------------------------------------------------------------------ the drafter
MTP_H, MTP_FF, MTP_NE = 2560, 640, 512
MTP_EXPERTS = ("mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj")
MTP_Q8 = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
          "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.indexer.index_qk_proj.weight",
          "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight",
          "mlp.shared_expert.down_proj.weight"}


def mtp_blob(gu: np.ndarray, dn: np.ndarray) -> bytes:
    """One expert in the engine's blob layout: gu is its (2*ff, h/64, 18) Q2_0 rows (gate 0..ff-1, up ff..2*ff-1),
        dn its (h, ff/64, 18). Gate/up rows interleave (2r = gate r, 2r+1 = up r), then the down rows; codes of all
        rows in one plane, fp16 scales in another."""
    ff, h = gu.shape[0] // 2, dn.shape[0]
    inter = np.empty_like(gu)
    inter[0::2] = gu[:ff]
    inter[1::2] = gu[ff:]
    out = b"".join([inter[:, :, 2:].tobytes(), dn[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(),
                    dn[:, :, :2].tobytes()])
    assert len(out) == 3 * (h * ff * 18 // 64), len(out)
    return out


def _mtp_expert_job(args):
    gu_path, dn_path, h, ff, e = args
    gu_elems = 2 * ff * h
    dn_elems = h * ff
    g_u16 = np.fromfile(gu_path, dtype="<u2", count=gu_elems, offset=e * gu_elems * 2)
    d_u16 = np.fromfile(dn_path, dtype="<u2", count=dn_elems, offset=e * dn_elems * 2)
    g = q2_0(_bf16_to_f32(g_u16)).reshape(2 * ff, h // 64, 18)
    d = q2_0(_bf16_to_f32(d_u16)).reshape(h, ff // 64, 18)
    return mtp_blob(g, d)


class Mtp:
    """The draft layer's sections, from a directory written by `mtp_fetch.py fetch`."""

    def __init__(self, src, tuned_dense=None):
        self.src = pathlib.Path(src)
        self.tuned = pathlib.Path(tuned_dense) if tuned_dense else None
        self.tuned_sha256 = None
        if self.tuned is not None:
            if not self.tuned.is_file():
                raise ConvertError(f"missing input: {self.tuned}")
            h = hashlib.sha256()
            with open(self.tuned, "rb") as f:
                for b in iter(lambda: f.read(1 << 24), b""):
                    h.update(b)
            self.tuned_sha256 = h.hexdigest()
        mf = self.src / "mtp-manifest.json"
        if not mf.is_file():
            raise ConvertError(f"{mf} not found (run tools/convert/mtp_fetch.py fetch --out {self.src})")
        self.manifest = {t["name"]: t for t in json.loads(mf.read_text())}
        for n in MTP_EXPERTS:
            if n not in self.manifest:
                raise ConvertError(f"{mf}: tensor {n} is missing")
        # the draft layer's geometry (experts, ff, hidden) is the source's, read from its gate_up shape
        self.ne, self.ff, self.h = MTP_NE, MTP_FF, MTP_H
        gu_shape = self.manifest[MTP_EXPERTS[0]].get("shape") or []
        if (len(gu_shape) == 3 and gu_shape[0] > 0 and gu_shape[1] > 0 and gu_shape[2] > 0
                and gu_shape[1] % 2 == 0 and gu_shape[2] % 64 == 0 and (gu_shape[1] // 2) % 64 == 0):
            self.ne, self.ff, self.h = int(gu_shape[0]), int(gu_shape[1]) // 2, int(gu_shape[2])
        self.dense_lines: list[str] = []
        self.dense_bytes = 0

    def source_sha256(self) -> str:
        return hashlib.sha256(json.dumps({n: t["sha256"] for n, t in self.manifest.items()},
                                         sort_keys=True).encode()).hexdigest()

    def dense_chunks(self):
        """The dense section: the tuned file when given (its size must match the source layout), else the source."""
        if self.tuned is None:
            yield from self._source_dense_chunks()
            return
        for _ in self._source_dense_chunks():     # fills the index and the expected size
            pass
        size = self.tuned.stat().st_size
        if size != self.dense_bytes:
            raise ConvertError(f"{self.tuned}: {size} bytes, the source layout is {self.dense_bytes}")
        with open(self.tuned, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                yield b

    def _source_dense_chunks(self):
        """Every tensor but the experts, by name, each starting at a multiple of 256; fills `dense_lines`."""
        off = 0
        for name in sorted(self.manifest):
            if name in MTP_EXPERTS:
                continue
            t = self.manifest[name]
            shape = t["shape"]
            short = name[len("mtp."):] if name.startswith("mtp.") else name
            short = short[len("layers.0."):] if short.startswith("layers.0.") else short
            raw16 = np.fromfile(self.src / t["file"], dtype="<u2")
            if raw16.size != int(np.prod(shape)):
                raise ConvertError(f"{t['file']}: {raw16.size} values, expected shape {shape}")
            if len(shape) == 1:      # norm weights: apply the Gemma RMSNorm "+1"
                arr = _bf16_to_f32(raw16) + 1.0
                raw, kind, rows, cols = arr.astype(np.float32).tobytes(), "f32", 1, arr.size
            else:
                u16 = raw16.reshape(shape[0], -1)
                rows, cols = u16.shape
                if short in MTP_Q8:
                    raw, kind = q8_0(_bf16_to_f32(u16)), "q8_0"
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
        """One blob per expert; each expert is quantized to Q2_0 on its own, so the memory stays small."""
        gu_t, dn_t = (self.manifest[n] for n in MTP_EXPERTS)
        if gu_t["shape"] != [self.ne, 2 * self.ff, self.h] or dn_t["shape"] != [self.ne, self.h, self.ff]:
            raise ConvertError(f"unexpected drafter expert shapes {gu_t['shape']} {dn_t['shape']}")
        gu_path, dn_path = str(self.src / gu_t["file"]), str(self.src / dn_t["file"])
        jobs = ((gu_path, dn_path, self.h, self.ff, e) for e in range(self.ne))
        if pool is not None:
            yield from bounded_imap(pool, _mtp_expert_job, jobs, depth)
            return
        for j in jobs:
            yield _mtp_expert_job(j)


def draft_vocab_bytes(path, n_vocab: int | None = None) -> bytes:
    """A draft vocabulary file: int32 token ids, none outside the vocabulary."""
    data = pathlib.Path(path).read_bytes()
    if len(data) % 4:
        raise ConvertError(f"{path}: not a list of int32 ids ({len(data)} bytes)")
    ids = np.frombuffer(data, dtype="<i4")
    if ids.size == 0 or (ids < 0).any() or (n_vocab is not None and (ids >= n_vocab).any()):
        raise ConvertError(f"{path}: an id lies outside the vocabulary" if ids.size else f"{path}: empty")
    return data


# ------------------------------------------------------------------ the n-gram table from a per-tensor FP8 checkpoint
PLE_DIM = 160


PLE_ROW_BLOCK_BYTES = {"iq4_nl": 18, "q8_0": 34}    # a row of `dim` values is dim / 32 of these (90 and 170 at 160)
PLE_TYPES = {"iq4_nl": ("IQ4_NL", 20), "q8_0": ("Q8_0", 8), "bf16": ("BF16", 30)}
PLE_QUANTS = ("iq4_nl", "q8_0", "bf16")             # the --ple-q choices: the two block quants, and BF16 (two bytes a value)
# how each PLE row format is reached from a checkpoint's FP8 codes, as the pack's conversion record states it
PLE_FP8_METHOD = {"q8_0": "blocks of 32 (ggml reference rounding)",
                  "iq4_nl": "blocks of 32 (signed scale, best of 16 by weighted least squares, ggml quantize_iq4_nl)"}


def ple_row_bytes(quant: str, dim: int) -> int:
    """One row of `dim` values as `quant`: two bytes a value for BF16, dim / 32 blocks of 18 or 34 bytes otherwise."""
    return dim * 2 if quant == "bf16" else dim // 32 * PLE_ROW_BLOCK_BYTES[quant]


def fp8_rows_to_iq4_nl(raw: np.ndarray, scale: float) -> bytes:
    """Rows of PLE_DIM FP8 codes times the tensor's scale -> IQ4_NL rows (5 blocks of 18 bytes each)."""
    with np.errstate(invalid="ignore", over="ignore"):
        lut = _FP8_E4M3_TABLE * np.float32(scale)
    flat = raw.reshape(-1)
    if (~np.isfinite(lut))[flat].any():
        raise ConvertError("the FP8 table holds a non-finite value")
    return iq4_nl(lut[flat])


def fp8_rows_to_q8_0(raw: np.ndarray, scale: float) -> bytes:
    """Rows of PLE_DIM FP8 codes times the tensor's scale -> Q8_0 rows (5 blocks of 34 bytes each)."""
    with np.errstate(invalid="ignore", over="ignore"):
        lut = _FP8_E4M3_TABLE * np.float32(scale)
    flat = raw.reshape(-1)
    if (~np.isfinite(lut))[flat].any():
        raise ConvertError("the FP8 table holds a non-finite value")
    return q8_0(lut[flat])


def fp8_rows_to_bf16(raw: np.ndarray, scale: float) -> bytes:
    """Rows of PLE_DIM FP8 codes times the tensor's scale -> BF16 rows (two bytes a value, rounded once)."""
    with np.errstate(invalid="ignore", over="ignore"):
        lut = _FP8_E4M3_TABLE.astype(np.float64) * np.float64(scale)
        flat = raw.reshape(-1)
        if (~np.isfinite(lut))[flat].any():
            raise ConvertError("the FP8 table holds a non-finite value")
        bits = round_bf16_f64(lut)[flat]   # over is ignored: a product past the BF16 max is caught below
    if ((bits & 0x7FFF) == 0x7F80).any():   # a finite product can still round past the BF16 max to Inf
        raise ConvertError("the FP8 table overflows BF16")
    return bits.tobytes()


def _ple_job(args):
    path, off, rows, scale, quant, dim = args
    raw = np.fromfile(path, dtype=np.uint8, count=rows * dim, offset=off)
    if quant == "iq4_nl":
        return fp8_rows_to_iq4_nl(raw, scale)
    if quant == "q8_0":
        return fp8_rows_to_q8_0(raw, scale)
    return fp8_rows_to_bf16(raw, scale)


def read_safetensors_header(path):
    """(header, offset of the data) of a safetensors file; refuses a file shorter than its header says."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise ConvertError(f"{path}: too short for a safetensors header")
        n = struct.unpack("<Q", raw)[0]
        if 8 + n > size:
            raise ConvertError(f"{path}: truncated, the header alone ({n} bytes) is past the end of the file")
        head = json.loads(f.read(n))
    end = 0
    for k, v in head.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        if not 0 <= a <= b:
            raise ConvertError(f"{path}: {k} has bad data offsets {a}..{b}")
        end = max(end, b)
    if 8 + n + end > size:
        raise ConvertError(f"{path}: truncated, its header covers {8 + n + end} bytes but the file has {size}")
    return head, 8 + n


def bounded_imap(pool, fn, jobs, depth: int):
    """pool.imap with at most `depth` results waiting, so a slow writer never piles them up in memory."""
    q = deque()
    for j in jobs:
        q.append(pool.apply_async(fn, (j,)))
        if len(q) >= depth:
            yield q.popleft().get()
    while q:
        yield q.popleft().get()


class PleFp8:
    """The PLE n-gram table of a checkpoint that stores it as FP8 shards (`...ngram_embedding.shard_K.weight`) with one
    BF16 or F32 `...ngram_embedding.weight_scale`, as rows of `quant` (Q8_0 by default, IQ4_NL as the engine's own PLE rows
    are, BF16 rounded once from the values): code x scale, re-blocked per 32 values, or two bytes a value for BF16.
    A release that consolidates its weight files spreads the shards over several of them; they are gathered by their
    index."""

    def __init__(self, paths, chunk_rows: int = 65536, quant: str = "q8_0", *, dim: int):
        if quant not in PLE_QUANTS:
            raise ConvertError(f"{quant}: the PLE is iq4_nl, q8_0 or bf16")
        if dim % 32:
            raise ConvertError(f"PLE rows of {dim} values are not whole blocks of 32")
        self.dim = dim
        if isinstance(paths, (str, pathlib.Path)):
            paths = [paths]
        self.paths, self.chunk_rows, self.quant = [pathlib.Path(p) for p in paths], chunk_rows, quant
        stem, scale, scale_dtype, found = None, None, None, {}
        for path in self.paths:
            head, base = read_safetensors_header(path)
            scales = [k for k in head if k.endswith("ngram_embedding.weight_scale")]
            for k in scales:
                if scale is not None:
                    raise ConvertError(f"{path}: a second ngram_embedding.weight_scale")
                sc = head[k]
                if sc["dtype"] not in ("BF16", "F32") or sc["shape"] not in ([1], []):   # [] is a 0-d scalar
                    raise ConvertError(f"{path}: the PLE scale is not one BF16 or F32 value")
                scale_dtype = sc["dtype"]
                with open(path, "rb") as f:
                    f.seek(base + sc["data_offsets"][0])
                    if sc["dtype"] == "F32":   # Model Optimizer's exports
                        scale = float(np.frombuffer(f.read(4), dtype="<f4")[0])
                    else:
                        u = np.frombuffer(f.read(2), dtype="<u2").astype(np.uint32) << 16
                        scale = float(u.view(np.float32)[0])
                stem = k[:-len("weight_scale")]
            if stem is None:      # a file with shards but the scale in another file: its own prefix
                heads = [k for k in head if "ngram_embedding.shard_" in k]
                stem = heads[0][:heads[0].index("shard_")] if heads else None
            for k, t in head.items():
                if stem is None or not k.startswith(stem + "shard_") or not k.endswith(".weight"):
                    continue
                i = int(k[len(stem) + len("shard_"):-len(".weight")])
                if i in found:
                    raise ConvertError(f"{path}: PLE shard {i} is in two files")
                if t["dtype"] != "F8_E4M3" or len(t["shape"]) != 2 or t["shape"][1] != dim:
                    raise ConvertError(f"{path}: shard {i} is not FP8 rows of {dim}")
                found[i] = (path, base + t["data_offsets"][0], t["shape"][0])
        if scale is None:
            raise ConvertError("no ngram_embedding.weight_scale in " + ", ".join(str(p) for p in self.paths))
        if not found:
            raise ConvertError("no PLE shards in " + ", ".join(str(p) for p in self.paths))
        missing = sorted(set(range(max(found) + 1)) - set(found))
        if missing:
            raise ConvertError(f"the PLE table lacks shards {missing[:8]} of {max(found) + 1}")
        self.scale = scale
        self.scale_dtype = scale_dtype
        self.shards = [found[i] for i in range(max(found) + 1)]
        self.rows = sum(r for _, _, r in self.shards)
        self.row_bytes = ple_row_bytes(quant, dim)
        self.type_name, self.type_id = PLE_TYPES[quant]
        self.nbytes = self.rows * self.row_bytes
        self.conversion = {"src_type": "F8_E4M3", "dst_type": self.type_name, "scale_dtype": self.scale_dtype,
                           "method": (f"fp8 code x per-tensor {self.scale_dtype} scale, rounded once to BF16 "
                                      "(nearest even)" if quant == "bf16" else
                                      f"fp8 code x per-tensor {self.scale_dtype} scale, {self.type_name} "
                                      f"{PLE_FP8_METHOD[quant]}"),
                           "scale": self.scale}

    def jobs(self):
        for path, off, rows in self.shards:
            for r in range(0, rows, self.chunk_rows):
                n = min(self.chunk_rows, rows - r)
                yield (str(path), off + r * self.dim, n, self.scale, self.quant, self.dim)

    def chunks(self, pool, depth: int = 16):
        """The rows in order, made on `pool` with at most `depth` chunks in flight."""
        yield from bounded_imap(pool, _ple_job, self.jobs(), depth)


# ------------------------------------------------------------------ Q6_K requantization of the dense projections
# Q8_0 dense tensors of a pack that move to Q6_K: GGUF name pattern -> checkpoint name under `layers.N.`.
Q6K_TARGETS = [
    (re.compile(r"blk\.(\d+)\.attn_qkv\.weight"), "linear_attn.in_proj_qkv"),
    (re.compile(r"blk\.(\d+)\.attn_gate\.weight"), "linear_attn.in_proj_z"),
    (re.compile(r"blk\.(\d+)\.ssm_out\.weight"), "linear_attn.out_proj"),
    (re.compile(r"blk\.(\d+)\.ffn_gate_shexp\.weight"), "mlp.shared_expert.gate_proj"),
    (re.compile(r"blk\.(\d+)\.ffn_up_shexp\.weight"), "mlp.shared_expert.up_proj"),
    (re.compile(r"blk\.(\d+)\.ffn_down_shexp\.weight"), "mlp.shared_expert.down_proj"),
    (re.compile(r"blk\.(\d+)\.attn_q\.weight"), "self_attn.q_proj"),
    (re.compile(r"blk\.(\d+)\.attn_k\.weight"), "self_attn.k_proj"),
    (re.compile(r"blk\.(\d+)\.attn_v\.weight"), "self_attn.v_proj"),
    (re.compile(r"blk\.(\d+)\.attn_output\.weight"), "self_attn.o_proj"),
]
Q6K_VALUES_PER_JOB = 1 << 22
# The GGUF lists the 48 value heads (128 wide) as (ratio r, key head k) = r * 16 + k, the checkpoint as k * 3 + r.
# The GGUF's GDN qkv rows after the q and k parts (4096), its z rows and its out-projection columns follow that order.
GDN_HEAD, GDN_V_HEADS, GDN_K_HEADS = 128, 48, 16
GDN_QK_ROWS = 4096
Q6K_LAYOUT = {"attn_qkv": "rows", "attn_gate": "rows", "ssm_out": "cols"}


def gdn_block_source(v_heads: int = GDN_V_HEADS, k_heads: int = GDN_K_HEADS) -> np.ndarray:
    j = np.arange(v_heads)
    return (j % k_heads) * (v_heads // k_heads) + j // k_heads


def gdn_index(n: int, first: int, v_heads: int = GDN_V_HEADS, k_heads: int = GDN_K_HEADS, head: int = GDN_HEAD) -> np.ndarray:
    """Checkpoint index of each of the GGUF's n positions: identity below `first`, head-block reordered above."""
    idx = np.arange(n)
    blocks = (n - first) // head
    idx[first:] = first + (gdn_block_source(v_heads, k_heads)[:blocks, None] * head + np.arange(head)).reshape(-1)
    return idx


def q6k_target(name: str, info: dict):
    """The checkpoint tensor name for a Q8_0 dense tensor that can move to Q6_K, else None (rows must be whole blocks)."""
    if info["type"] != "Q8_0" or info["shape"][0] % Q6K_BLOCK:
        return None
    for rx, hf in Q6K_TARGETS:
        m = rx.fullmatch(name)
        if m:
            return f"model.language_model.layers.{m.group(1)}.{hf}.weight"
    return None


def q8_0_values(raw: np.ndarray) -> np.ndarray:
    b = raw.reshape(-1, 34)
    return b[:, :2].copy().view(np.float16).astype(np.float32) * b[:, 2:].view(np.int8).astype(np.float32)


def _q6k_job(args):
    """One row range: its Q6_K bytes, and the largest distance between the Q8_0 values and the BF16 source in Q8_0 steps."""
    pack, off, ne0, row0, rows, st_path, st_off, layout = args
    raw = np.fromfile(pack, dtype=np.uint8, count=rows * ne0 // 32 * 34, offset=off + row0 * ne0 // 32 * 34)
    q8 = q8_0_values(raw).reshape(rows, ne0)
    if not np.isfinite(q8).all():
        raise ConvertError("a non-finite value in pack Q8_0 tensor")
    if st_path is None:
        return q6_k(q8), 0.0
    if layout is None:
        u = np.fromfile(st_path, dtype="<u2", count=rows * ne0, offset=st_off + 2 * row0 * ne0)
    else:
        kind, ne1 = layout
        mm = np.memmap(st_path, dtype="<u2", mode="r", offset=st_off, shape=(ne1, ne0))
        if kind == "rows":
            u = mm[gdn_index(ne1, GDN_QK_ROWS if ne1 > GDN_V_HEADS * GDN_HEAD else 0)[row0:row0 + rows]]
        else:
            u = mm[row0:row0 + rows][:, gdn_index(ne0, 0)]
    src = _bf16_to_f32(np.ascontiguousarray(u)).reshape(rows, ne0)
    if not np.isfinite(src).all():
        raise ConvertError("a non-finite value in BF16 source")
    step = np.abs(src).reshape(-1, 32).max(axis=1) / 127.0
    err = np.abs(q8 - src).reshape(-1, 32).max(axis=1)
    worst = float((err / np.maximum(step, 2e-5)).max())
    if not math.isfinite(worst):
        raise ConvertError("a non-finite distance from pack Q8_0")
    return q6_k(src), worst


class DenseQ6K:
    """Q6_K stand-ins for the Q8_0 dense projections of a pack, quantized from the checkpoint's BF16 tensors when
    `checkpoint` (a directory of safetensors shards) is given, else from the pack's own Q8_0 values. Each BF16
    tensor is checked against the pack's Q8_0 copy: a name or layout mismatch shows as a distance above one step."""

    def __init__(self, tensors: dict, checkpoint=None):
        hf = {}
        if checkpoint:
            for p in sorted(pathlib.Path(checkpoint).glob("model-0*.safetensors")):
                head, base = read_safetensors_header(p)
                for k, t in head.items():
                    if k != "__metadata__":
                        hf[k] = (str(p), base + t["data_offsets"][0], t["dtype"], t["shape"])
        self.plan, self.layout = {}, {}
        for n, info in tensors.items():
            want = q6k_target(n, info)
            if want is None:
                continue
            src = hf.get(want)
            if checkpoint and (src is None or src[2] != "BF16" or list(reversed(info["shape"])) != src[3]):
                raise ConvertError(f"{n}: no matching BF16 tensor {want} in {checkpoint}")
            self.plan[n] = src
            kind = Q6K_LAYOUT.get(n.split(".", 2)[2].rsplit(".weight", 1)[0])
            if kind:
                self.layout[n] = (kind, info["shape"][1])
        self.worst = 0.0

    @staticmethod
    def nbytes(info: dict) -> int:
        return info["shape"][0] // Q6K_BLOCK * Q6K_BYTES * info["shape"][1]

    def jobs(self, name, info, pack, gguf_off):
        ne0, ne1 = info["shape"]
        step = max(1, Q6K_VALUES_PER_JOB // ne0)
        src = self.plan[name]
        for r in range(0, ne1, step):
            yield (pack, gguf_off + info["offset"], ne0, r, min(step, ne1 - r),
                   src[0] if src else None, src[1] if src else 0, self.layout.get(name))

    def chunks(self, name, info, pack, gguf_off, pool):
        for blob, worst in pool.imap(_q6k_job, self.jobs(name, info, pack, gguf_off), chunksize=1):
            if not (worst <= 1.05):
                raise ConvertError(f"{name}: the BF16 source is {worst:.2f} Q8_0 steps from the pack's copy")
            self.worst = max(self.worst, worst)
            yield blob
