"""Read a .xolotl file built from a GGUF back and check it against the GGUF: this file as a command, or
tools/convert/convert.py --verify.

  * every section's SHA-256 (the header's) against its bytes;
  * every source tensor found exactly once, where the pack says: the dense index (`dense`, `mtp/dense`), the expert
    layouts (`experts`, `mtp/experts`: each expert's slice of the role), or meta.tensors (`gguf` and the own sections);
  * its type, shape and size as the pack records them, and its bytes against the source's;
  * nothing in the pack's indexes that the source lacks; the section and tensor alignments;
  * the tokenizer and metadata the engine reads (vocabulary size, chat template, license, tensor table).
Writes nothing; returns True when everything agrees. Needs numpy.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import arch as A  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import SECTION_ALIGN, TENSOR_ALIGN, ModelFile  # noqa: E402

CHUNK = 64 << 20
CMP_CHUNK = 8 << 20
ROLES = ("gate", "up", "down")
EXPERT = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")


def sha(view: np.ndarray) -> str:
    h = hashlib.sha256()
    for i in range(0, view.size, CHUNK):
        h.update(view[i:i + CHUNK])
    return h.hexdigest()


def _bytes_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Compare two 1D uint8 views in CMP_CHUNK slices, short-circuiting on the first mismatch."""
    n = a.size
    if b.size != n:
        return False
    use_u64 = a.dtype == np.uint8 and b.dtype == np.uint8 and a.flags.c_contiguous and b.flags.c_contiguous
    for i in range(0, n, CMP_CHUNK):
        sa = a[i:i + CMP_CHUNK]
        sb = b[i:i + CMP_CHUNK]
        m = sa.size
        m8 = (m & ~7) if use_u64 else 0
        if m8 and not np.array_equal(sa[:m8].view(np.uint64), sb[:m8].view(np.uint64)):
            return False
        if m8 < m and not np.array_equal(sa[m8:], sb[m8:]):
            return False
    return True


def _bytes_equal_2d(a: np.ndarray, b: np.ndarray) -> bool:
    """Compare two 2D uint8 views row-wise in CMP_CHUNK-sized batches, short-circuiting on mismatch."""
    n_rows, cols = a.shape
    if b.shape != (n_rows, cols):
        return False
    if n_rows == 0 or cols == 0:
        return True
    if cols > CMP_CHUNK:
        for r in range(n_rows):
            if not _bytes_equal(a[r], b[r]):
                return False
        return True
    c8 = (cols & ~7) if (a.dtype == np.uint8 and b.dtype == np.uint8 and a.strides[1] == 1 and b.strides[1] == 1) else 0
    step = max(1, CMP_CHUNK // cols)
    a64 = a[:, :c8].view(np.uint64) if c8 else None
    b64 = b[:, :c8].view(np.uint64) if c8 else None
    for r in range(0, n_rows, step):
        if c8 and not np.array_equal(a64[r:r + step], b64[r:r + step]):
            return False
        if c8 < cols and not np.array_equal(a[r:r + step, c8:], b[r:r + step, c8:]):
            return False
    return True


def parse_size(text: str) -> int:
    """'8G', '512M', '4096K' or a plain byte count -> bytes (binary units)."""
    t = str(text).strip().upper().removesuffix("IB").removesuffix("B")
    mult = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}.get(t[-1:], 1)
    n = float(t[:-1] if mult > 1 else t)
    if not math.isfinite(n) or n <= 0 or not math.isfinite(n * mult):
        raise ValueError(f"not a positive size: {text!r}")
    size = int(n * mult)
    if not 1 <= size <= sys.maxsize:
        raise ValueError(f"size out of range: {text!r}")
    return size


# The memory budget covers worker buffers and conversion temporaries. Interpreter, metadata and OS cache are extra.
RAM_PER_WORKER = 64 << 20
CONVERT_VALUES = 1 << 18


class _Reader:
    """Byte ranges read with plain file reads (no mapping), one handle per thread and file. The OS cache keeps the
    pages, as reclaimable cache rather than process memory, so the process holds only the buffers it is using."""

    def __init__(self):
        self._local = threading.local()
        self._all = []
        self._lock = threading.Lock()

    def read(self, path, off: int, n: int) -> np.ndarray:
        files = getattr(self._local, "files", None)
        if files is None:
            files = self._local.files = {}
        f = files.get(path)
        if f is None:
            f = files[path] = open(path, "rb", buffering=0)  # noqa: SIM115 (kept open for the run; close())
            with self._lock:
                self._all.append(f)
        buf = bytearray(n)
        f.seek(off)
        got = 0
        view = memoryview(buf)
        while got < n:
            count = f.readinto(view[got:])
            if not count:
                break
            got += count
        return np.frombuffer(buf, dtype=np.uint8)[:got]

    def equal(self, a, b, n: int) -> bool:
        """a, b: (path, offset) of a file range or a 1D uint8 array; compares n bytes in CMP_CHUNK slices."""
        for i in range(0, n, CMP_CHUNK):
            k = min(CMP_CHUNK, n - i)
            sa = a[i:i + k] if isinstance(a, np.ndarray) else self.read(a[0], a[1] + i, k)
            sb = b[i:i + k] if isinstance(b, np.ndarray) else self.read(b[0], b[1] + i, k)
            if sa.size != k or sb.size != k or not _bytes_equal(sa, sb):
                return False
        return True

    def close(self):
        for f in self._all:
            f.close()


@contextlib.contextmanager
def _working_set_cap(max_bytes):
    """On Windows, a hard maximum on the process working set (pages over it go to the standby list, which stays
    available memory); restored on exit. Elsewhere, and when no cap is asked for, nothing."""
    if max_bytes is None or sys.platform != "win32":
        yield
        return
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    size_t = ctypes.c_size_t
    k32.GetProcessWorkingSetSizeEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(size_t), ctypes.POINTER(size_t),
                                               ctypes.POINTER(wintypes.DWORD)]
    k32.SetProcessWorkingSetSizeEx.argtypes = [wintypes.HANDLE, size_t, size_t, wintypes.DWORD]
    h = k32.GetCurrentProcess()
    lo, hi, flags = size_t(), size_t(), wintypes.DWORD()
    if not k32.GetProcessWorkingSetSizeEx(h, ctypes.byref(lo), ctypes.byref(hi), ctypes.byref(flags)):
        raise S.ConvertError(f"could not read the current Windows working-set limits (error {ctypes.get_last_error()})")
    MIN_ENABLE, MIN_DISABLE, MAX_ENABLE, MAX_DISABLE = 0x1, 0x2, 0x4, 0x8
    restore = (MIN_ENABLE if flags.value & MIN_ENABLE else MIN_DISABLE) | \
              (MAX_ENABLE if flags.value & MAX_ENABLE else MAX_DISABLE)
    if not k32.SetProcessWorkingSetSizeEx(h, min(16 << 20, max_bytes // 2), max_bytes, MIN_DISABLE | MAX_ENABLE):
        raise S.ConvertError(f"could not cap the Windows working set (error {ctypes.get_last_error()})")
    try:
        yield
    finally:
        if not k32.SetProcessWorkingSetSizeEx(h, lo.value, hi.value, restore):
            raise S.ConvertError(f"could not restore the Windows working-set limits (error {ctypes.get_last_error()})")


def parse_layout(text: bytes):
    """-> {layer: (gate_type, up_type, down_type, offset, blob)}, n_expert, total"""
    lines = text.decode("utf-8").splitlines()
    m = re.search(r"\(n_expert (\d+), total (\d+)\)", lines[0])
    layers = {}
    for line in lines[1:]:
        if line.strip() and not line.startswith("#"):
            f = [int(x) for x in line.split()]
            ut = f[5] if len(f) >= 6 else f[1]
            layers[f[0]] = (f[1], ut, f[2], f[3], f[4])
    return layers, int(m.group(1)), int(m.group(2))


def parse_index(text: bytes) -> dict:
    """dense.index -> {name: row} for the tensors the pool holds (the others are served from `gguf`)."""
    out = {}
    for line in text.decode("utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        r = line.split()
        out[r[0]] = r
    return out


def verify(pack: str, first_gguf, workers: int = 16, max_ram: int | None = None) -> bool:
    """Verify pack sections and tensor bytes in bounded windows without mapping whole files.
    `max_ram` (bytes): budget worker buffers (RAM_PER_WORKER each), lowering worker count to fit; on Windows the
    process working set also gets that hard maximum."""
    if max_ram is not None and max_ram < RAM_PER_WORKER:
        raise S.ConvertError("--max-ram must be at least 64 MiB (64M)")
    m = ModelFile(pack)
    meta = json.loads(m.read("meta"))
    if "quantized_from" in meta:
        if max_ram is not None:
            raise S.ConvertError("--max-ram is not supported by the BF16-source quantized-pack verifier; omit it to verify this pack")
        import hy4flash_bf16
        return hy4flash_bf16.verify(pack, first_gguf, workers)
    with _working_set_cap(max_ram):
        return _verify(pack, first_gguf, workers, max_ram, m, meta)


def _verify(pack: str, first_gguf, workers: int, max_ram: int | None, m, meta) -> bool:
    t0 = time.time()
    w = max(1, int(workers))
    if max_ram is not None:
        w = min(w, int(max_ram) // RAM_PER_WORKER)
    problems: list[str] = []

    def bad(msg):
        problems.append(msg)
        print("  FAIL", msg, flush=True)

    if isinstance(first_gguf, (str, Path)):
        paths = S.expand_shards(Path(first_gguf))
    else:
        ggufs = [Path(p) for p in first_gguf]
        paths = S.expand_shards(ggufs[0]) if len(ggufs) == 1 else ggufs
    # The arch read from the first shard's own metadata ahead of the SourceModel: the own-section row geometry below
    # sizes its tensors, so this cannot wait for src.
    arch = A.for_architecture(S.GGUFFile(paths[0]).metadata.get("general.architecture"))
    # A pack built with --sections-from may carry an own-section tensor whose source shard stops after its header;
    # that absence is described, and those tensors' bytes are reported rather than compared. Only the sections the
    # build recorded as copied may be short: without that record (a build that did not use --sections-from) a short
    # own section is truncation.
    copied = frozenset(meta.get("sections_from", {}).get("copied", ()))
    own = frozenset(name for name, section in arch.own_sections.items() if section in copied)
    src = S.SourceModel(paths, own, size_of=lambda name, t: arch.own_section_bytes(name, t))
    # The pack names tensors as the converter saw them, after the arch split any the GGUF writes fused.
    arch.split_source(src, {k: v for g in src.files for k, v in g.metadata.items()})
    conv = meta.get("conversions") or {}
    compat_bf16 = bool(conv.get("compat_bf16", False))
    converted = {r["name"]: r for r in conv.get("tensors", []) if isinstance(r, dict) and "name" in r}
    print(f"{pack}: {len(m.names())} sections in {len(m.parts)} file(s), {m.total_bytes} bytes; source {len(paths)} GGUFs, {len(src.where)} tensors")

    # sections: alignment and checksums
    print("sections:")
    with ThreadPoolExecutor(max(1, min(len(m.names()), w))) as ex:
        sums = dict(zip(m.names(), ex.map(lambda n: m.verify(n, CMP_CHUNK), m.names())))
    for name in m.names():
        off, size = m.section(name)
        ok = sums[name] and off % SECTION_ALIGN == 0
        print(f"  {name:<24} {off:>16} {size:>16}  {'sha256 ok' if sums[name] else 'sha256 MISMATCH'}")
        if not ok:
            bad(f"section {name}: " + ("checksum differs" if not sums[name] else "not 2 MiB aligned"))

    # where each source tensor is: name -> (kind, args)
    # (the `gguf` section holds every tensor outside the experts and the own sections, so a float tensor is there and
    # in the dense pool; any other second place is an error)
    where: dict[str, list] = {}

    def place(name, loc):
        if name not in src.where:
            bad(f"{loc[0]} holds {name}, which the source does not have")
            return
        have = where.setdefault(name, [])
        if have and {have[0][0], loc[0]} not in ({"dense", "gguf"}, {"mtp/dense", "gguf"}):
            bad(f"{name} is stored twice ({have[0][0]} and {loc[0]})")
        else:
            have.append(loc)

    for pre in ("", "mtp/"):
        if pre + "experts.layout" in m.sections:
            layers, n_exp, total = parse_layout(m.read(pre + "experts.layout"))
            if total != m.section(pre + "experts")[1]:
                bad(f"{pre}experts.layout totals {total} bytes, the section is {m.section(pre + 'experts')[1]}")
            for l, (gt, ut, dt, off, blob) in layers.items():
                names = [f"blk.{l}.ffn_{r}_exps.weight" for r in ROLES]
                if any(n not in src.where for n in names):
                    bad(f"{pre}experts layer {l}: the source lacks {names}")
                    continue
                ts = [src.where[n][1] for n in names]
                per = [t.expected_bytes() // n_exp for t in ts]
                if sum(per) != blob or (ts[0].type_id, ts[1].type_id, ts[2].type_id) != (gt, ut, dt) \
                        or off < 0 or off + blob * n_exp > total:
                    bad(f"{pre}experts layer {l}: layout {gt}/{ut}/{dt}/{blob} does not match the source tensors")
                role_off = [0, per[0], per[0] + per[1]]
                for n, ro, p in zip(names, role_off, per):
                    place(n, (pre + "experts", off, blob, n_exp, ro, p))
            n_in = sum(1 for n in src.where if EXPERT.match(n) and int(EXPERT.match(n).group(1)) in
                       {l for l in layers})
            if n_in != 3 * len(layers):
                bad(f"{pre}experts: {len(layers)} layers listed, {n_in} source expert tensors of those layers")
    for pre in ("", "mtp/"):
        if pre + "dense.index" in m.sections:
            raw_idx = m.read(pre + "dense.index")
            if pre == "mtp/" and not raw_idx.startswith(b"# dense index "):
                # 6-column external MTP drafter index (`short kind rows cols off len`), not sourced from --gguf
                sec_size = m.section("mtp/dense")[1] if "mtp/dense" in m.sections else -1
                for line in raw_idx.decode("utf-8").splitlines():
                    if not line.strip() or line.startswith("#"):
                        continue
                    r = line.split()
                    if len(r) != 6:
                        bad(f"mtp/dense.index: malformed row {line!r}")
                        continue
                    off, ln = int(r[4]), int(r[5])
                    if off < 0 or ln < 0 or off + ln > sec_size:
                        bad(f"mtp/dense.index: {r[0]} ({off}+{ln}) lies outside mtp/dense ({sec_size} bytes)")
                continue
            for name, r in parse_index(raw_idx).items():
                if r[2] == "0" and r[4] == "0":
                    continue           # served from `gguf`; meta.tensors places it
                place(name, (pre + "dense", int(r[3]), int(r[4]), r[2]))
    for name, e in meta["tensors"].items():
        place(name, (e.get("section", "gguf"), e["offset"], e["bytes"], e))
    missing = [n for n in src.where if n not in where]
    if missing:
        bad(f"{len(missing)} source tensors are nowhere in the pack: {missing[:6]}")

    # type, shape, size against the source
    kind = {v: k for k, v in S.KIND.items()}
    kind["3"] = "F32"                  # stored as F32 in dense; the loader narrows to F16
    for name, loc in ((n, l) for n, ls in where.items() for l in ls):
        g, t, p = src.where[name]
        nb = arch.own_section_bytes(name, t)
        if loc[0] in ("dense", "mtp/dense"):
            _, off, ln, k = loc
            if name in converted:
                rec = converted[name]
                dst = rec.get("dst_type")
                exp_k = "3" if (dst == "F16" and t.type_name == "F32") else S.KIND.get(dst)
                elem_bytes = {"F32": 4, "F16": 2, "BF16": 2}.get(kind.get(exp_k, ""))
                if rec.get("src_type") not in (None, t.type_name) or k != exp_k \
                        or elem_bytes is None or ln != t.elements * elem_bytes:
                    bad(f"{name}: converted dense entry kind {k} of {ln} bytes disagrees with {rec}")
            elif ln != nb or kind.get(k) != t.type_name:
                bad(f"{name}: the dense index has kind {k} of {ln} bytes, the source {t.type_name} of {nb}")
        elif loc[0] in ("experts", "mtp/experts"):
            pass
        else:
            e = loc[3]
            if loc[0] == "gguf" and name in converted and converted[name].get("dst_type") == "Q8_0":
                q8_nb = (t.elements // 32) * 34
                if e["type"] != "Q8_0" or e["type_id"] != 8 or [int(x) for x in e["shape"]] != [int(x) for x in t.shape] or e["bytes"] != q8_nb:
                    bad(f"{name}: meta.tensors says {e['type']} {e['shape']} {e['bytes']} bytes, expected Q8_0 {list(t.shape)} {q8_nb}")
            elif e["bytes"] != nb or e["type_id"] != t.type_id or [int(x) for x in e["shape"]] != [int(x) for x in t.shape]:
                bad(f"{name}: meta.tensors says {e['type']} {e['shape']} {e['bytes']} bytes, the source {t.type_name} {list(t.shape)} {nb}")
            if loc[0] == "gguf" and loc[1] % TENSOR_ALIGN:
                bad(f"{name}: offset {loc[1]} in gguf is not 4096 aligned")

    # Read native tensor bytes in bounded windows rather than retaining mappings of both files.
    reader = _Reader()
    file_size = dict(zip(src.paths, src.sizes))

    def source_range(name):
        """(shard, offset, the bytes the shard really holds) for a source tensor."""
        p, a, n = src.abs_range(name)
        if p not in file_size:
            file_size[p] = Path(p).stat().st_size
        return p, a, max(0, min(n, file_size[p] - a))

    def pack_range_equal(raw, loc) -> bool:
        """Compare the source's (shard, offset, size) with the corresponding pack range."""
        q, sec_off, sec_size = m.at(loc[0])
        raw_size = raw[2]
        if loc[0] in ("experts", "mtp/experts"):
            _, off, blob, n_exp, ro, per = loc
            if off < 0 or blob < 0 or n_exp < 0 or ro < 0 or per < 0 or raw_size != n_exp * per:
                return False
            if n_exp == 0 or per == 0:
                return True
            if ro + per <= blob and off + n_exp * blob <= sec_size and blob <= CMP_CHUNK:
                step = max(1, CMP_CHUNK // blob)
                for e0 in range(0, n_exp, step):
                    k = min(step, n_exp - e0)
                    pk = reader.read(q, sec_off + off + e0 * blob, k * blob)
                    sk = reader.read(raw[0], raw[1] + e0 * per, k * per)
                    if pk.size != k * blob or sk.size != k * per or \
                            not _bytes_equal_2d(sk.reshape(k, per), pk.reshape(k, blob)[:, ro:ro + per]):
                        return False
                return True
            for e in range(n_exp):
                a = off + e * blob + ro
                src_e = (raw[0], raw[1] + e * per)
                if a + per > sec_size or not reader.equal(src_e, (q, sec_off + a), per):
                    return False
            return True
        off, n = loc[1], loc[2]
        if off < 0 or n < 0 or raw_size != n or off + n > sec_size:
            return False
        return reader.equal((raw[0], raw[1]), (q, sec_off + off), n)

    def one(name):
        if name in src.short:    # the shard stops after its header: the section was copied from --sections-from
            return name, None
        rng = source_range(name)
        t = src.where[name][1]
        q8 = name in converted and converted[name].get("dst_type") == "Q8_0"
        converted_locs = []
        for loc in where[name]:
            if (loc[0] in ("dense", "mtp/dense") and name in converted) or (loc[0] == "gguf" and q8):
                q, sec_off, sec_size = m.at(loc[0])
                if loc[1] < 0 or loc[2] < 0 or loc[1] + loc[2] > sec_size:
                    return name, False
                converted_locs.append((q, sec_off + loc[1], loc[2], loc[3]["type"] if q8 else loc[3]))
            elif not pack_range_equal(rng, loc):
                return name, False
        if converted_locs:
            # Dense conversions operate on independent values/quantization blocks. Bound the dequantized value
            # count as well as input bytes, since quantized sources expand substantially in the existing converter.
            block_values, block_bytes = S.ggufq.GGML_QUANT_SIZES[S.ggufq.GGMLQuantizationType[t.type_name]]
            chunk = max(1, CONVERT_VALUES // block_values) * block_bytes
            path, offset, size = rng
            if size % block_bytes:
                return name, False
            src_sha = converted[name].get("source_sha256")
            single_chunk = size <= chunk
            source_hash = hashlib.sha256() if (src_sha is not None and not single_chunk) else None
            got_sha = None
            out_at = 0
            for i in range(0, max(1, size), chunk):
                n = min(chunk, size - i)
                raw = reader.read(path, offset + i, n)
                if raw.size != n:
                    return name, False
                if source_hash is not None:
                    source_hash.update(raw)
                elif src_sha is not None and single_chunk:
                    got_sha = sha(raw)
                got = ("Q8_0", S.q8_0_tensor(raw, t.type_name)[0]) if q8 else S.convert_tensor(
                    name, t.type_name, raw, compat_bf16, arch)
                if isinstance(got, str):
                    return name, False
                exp_k, exp_bytes = got[0], np.frombuffer(got[1], dtype=np.uint8)
                for q, at, length, kind in converted_locs:
                    if kind != exp_k or out_at + exp_bytes.size > length or \
                            not reader.equal(exp_bytes, (q, at + out_at), exp_bytes.size):
                        return name, False
                out_at += exp_bytes.size
            if any(out_at != length for _, _, length, _ in converted_locs):
                return name, False
            if src_sha is not None:
                if source_hash is not None:
                    got_sha = source_hash.hexdigest()
                if src_sha != got_sha:
                    return name, False
        return name, True

    todo = [n for n in where if n in src.where]
    done = 0
    mism, skipped = [], []
    try:
        with ThreadPoolExecutor(w) as ex:
            for name, ok in ex.map(one, todo):
                done += 1
                if ok is None:
                    skipped.append(name)
                    print(f"  {name}: copied from --sections-from; bytes not compared", flush=True)
                elif not ok:
                    mism.append(name)
                    bad(f"{name}: bytes differ from the source")
                if done % 200 == 0:
                    print(f"  {done}/{len(todo)} tensors checked", flush=True)
    finally:
        reader.close()
    print(f"tensors: {len(todo)} checked, {len(mism)} differ, {len(skipped)} copied from --sections-from")

    # summary by role
    role = defaultdict(lambda: [0, 0])
    for name, locs in where.items():
        t = src.where[name][1]
        for loc in locs:
            key = loc[0] + (" (bf16/f32 pool)" if loc[0].endswith("dense") else "")
            if loc[0] == "gguf":
                key = "gguf (" + loc[3]["type"] + ")"
                role[key][0] += 1
                role[key][1] += loc[3]["bytes"]
            else:
                role[key][0] += 1
                role[key][1] += arch.own_section_bytes(name, t)
    print("by section:")
    for k, (n, b) in sorted(role.items()):
        print(f"  {k:<28} {n:>5} tensors {b / (1 << 30):>10.3f} GiB")
    print(f"  source: {len(src.where)} tensors, "
          f"{sum(arch.own_section_bytes(name, t) for name, (_, t, _) in src.where.items()) / (1 << 30):.3f} GiB;"
          f" located {len(where)} (float tensors are in the dense pool and in gguf)")

    # what the engine reads from the metadata and the tokenizer
    kv = meta.get("gguf_kv", {})
    toks = kv.get("tokenizer.ggml.tokens") or []
    if len(toks) != int(kv.get("hy_v4_flash.vocab_size", len(toks))):
        bad(f"vocabulary of {len(toks)} tokens, vocab_size {kv.get('hy_v4_flash.vocab_size')}")
    for f in ("tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json", "tokenizer/tokenizer.json",
              "tokenizer/chat_template.jinja", "meta"):
        if f not in m.sections:
            bad(f"no {f} section")
    if "tokenizer/vocab.json" in m.sections:
        vocab = json.loads(m.read("tokenizer/vocab.json"))
        if len(vocab) != len(toks):
            bad(f"tokenizer/vocab.json has {len(vocab)} entries, the GGUF {len(toks)}")
    if "tokenizer/chat_template.jinja" in m.sections and \
            m.read("tokenizer/chat_template.jinja").decode("utf-8") != kv.get("tokenizer.chat_template"):
        bad("tokenizer/chat_template.jinja differs from the GGUF's template")
    if not meta.get("license", {}).get("text"):
        bad("meta.license has no text")
    eng = meta.get("engram")
    if eng and eng["bytes"] != m.section(eng["section"])[1]:
        bad(f"meta.engram says {eng['bytes']} bytes, section {eng['section']} is {m.section(eng['section'])[1]}")

    print(f"verify: {'OK' if not problems else str(len(problems)) + ' problems'} in {time.time() - t0:.0f} s")
    return not problems


def _main(argv=None) -> int:
    """The command the module's name promises: the same work as tools/convert/convert.py --verify, on its own."""
    ap = argparse.ArgumentParser(
        prog="verify_pack.py",
        description="Read a .xolotl file back and check it against the GGUF it was converted from: every "
                    "section's SHA-256 and every source tensor's bytes. Writes nothing.")
    ap.add_argument("pack", help="the .xolotl file")
    ap.add_argument("--gguf", action="append", metavar="FILE", required=True,
                    help="the source GGUF file(s), in shard order (repeat per shard)")
    ap.add_argument("--workers", type=int, default=16,
                    help="threads that checksum the sections and compare the tensors (default 16; each compares one "
                         "tensor at a time in bounded slices)")
    ap.add_argument("--max-ram", type=parse_size, metavar="SIZE",
                    help="comparison-buffer budget, e.g. 4G (minimum 64M): read tensors in slices, with at most "
                         "one worker per 64 MiB. Metadata and interpreter overhead are additional; on Windows "
                         "also cap the process working set. Not supported for BF16-source quantized packs")
    a = ap.parse_args(argv)
    try:
        ok = verify(a.pack, a.gguf, a.workers, a.max_ram)
    except S.ConvertError as e:                     # a broken source is an error of the command, not a traceback
        print(f"verify_pack: {e}", file=sys.stderr)
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_main())
