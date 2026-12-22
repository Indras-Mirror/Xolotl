"""What every conversion path shares: the output job and its dry-run writer, a source's fingerprint, die()."""
from __future__ import annotations

import hashlib
import os
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # for model_file, gguf_reader, tokenizer
import hc8 as H  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import SECTION_ALIGN, TENSOR_ALIGN, ModelFile, ModelWriter, Stream  # noqa: E402


FINGERPRINT_BYTES = 64 << 20
MTP_LAYER_SECTIONS = ("mtp/dense", "mtp/dense.index", "mtp/experts", "mtp/experts.layout")


def die(msg: str):
    raise SystemExit(f"convert: {msg}")


# ------------------------------------------------------------------ helpers
def fingerprint(path: Path) -> str:
    """sha256 over the first and last 64 MiB and the size: fast, and enough to tell two files apart."""
    size = path.stat().st_size
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(FINGERPRINT_BYTES))
        f.seek(max(0, size - FINGERPRINT_BYTES))
        h.update(f.read(FINGERPRINT_BYTES))
    h.update(struct.pack("<Q", size))
    return h.hexdigest()


def source_record(path: Path) -> dict:
    return {"path": path.name, "size": path.stat().st_size, "fingerprint_sha256_first_last_64mib_and_size": fingerprint(path)}


# ------------------------------------------------------------------ the conversion
class DryWriter:
    """ModelWriter's interface without writing: sections get the offsets and sizes a real build would give them."""

    def __init__(self):
        self.pos = 64 << 10
        self.entries: list[tuple[str, int, int, bytes]] = []

    def _start(self, name):
        if any(e[0] == name for e in self.entries):
            raise ValueError(f"duplicate section: {name}")
        self.pos = (self.pos + SECTION_ALIGN - 1) // SECTION_ALIGN * SECTION_ALIGN
        return self.pos

    def add_size(self, name, size):
        off = self._start(name)
        self.pos = off + size
        self.entries.append((name, off, size, b""))
        return size

    def add_bytes(self, name, data):
        self.add_size(name, len(data))

    def add_file(self, name, src, offset=0, size=None):
        self.add_size(name, os.path.getsize(src) - offset if size is None else size)

    def add_chunks(self, name, chunks):
        return self.add_size(name, sum(len(b) for b in chunks))

    def add_parts(self, name, parts, align=TENSOR_ALIGN):
        pos, offsets = 0, []
        for part in parts:
            pos += (-pos) % align
            offsets.append(pos)
            pos += len(part) if isinstance(part, (bytes, bytearray)) else part.size if isinstance(part, Stream) else part[2]
        self.add_size(name, pos)
        return offsets

    def close(self):
        pass


class Job:
    def __init__(self, writer: ModelWriter):
        self.w = writer
        self.rows: list[tuple[str, int]] = []
        self.t0 = time.time()
        self.dry = isinstance(writer, DryWriter)
        self.index: dict[str, bytes] = {}        # a dry run's dense indexes: the hc8 section's size comes from them

    def _report(self, name, nbytes, secs):
        mbs = nbytes / (1 << 20) / secs if secs > 0 else float("inf")
        print(f"  {name:<44} {nbytes / (1 << 30):9.3f} GiB {mbs:9.0f} MB/s", flush=True)
        self.rows.append((name, nbytes))

    def bytes(self, name, data: bytes):
        t = time.time()
        self.w.add_bytes(name, data)
        if self.dry and name in ("dense.index", "mtp/dense.index"):
            self.index[name] = data
        self._report(name, len(data), time.time() - t)

    def file(self, name, src, offset=0, size=None):
        t = time.time()
        self.w.add_file(name, str(src), offset, size)
        if self.dry and name in ("dense.index", "mtp/dense.index"):
            with open(src, "rb") as f:
                f.seek(offset)
                self.index[name] = f.read() if size is None else f.read(size)
        self._report(name, self.w.entries[-1][2], time.time() - t)

    def chunks(self, name, chunks, size=None):
        t = time.time()
        n = self.w.add_size(name, size) if size is not None and self.dry else self.w.add_chunks(name, chunks)
        self._report(name, n, time.time() - t)

    def hc8(self):
        """The `hc8` section, from the `dense` and `mtp/dense` sections already written."""
        t = time.time()
        if self.dry:
            try:
                n = self.w.add_size("hc8", H.size(self.index["dense.index"], self.index.get("mtp/dense.index")))
            except H.Hc8Error as e:
                raise S.ConvertError(f"hc8: {e}")
            self._report("hc8", n, time.time() - t)
            return
        self.w.f.flush()
        at = {e[0]: (e[1], e[2]) for e in self.w.entries}
        with open(self.w.path, "rb") as f:
            def read(name, off, size):
                f.seek(at[name][0] + off)
                return f.read(size)
            whole = lambda n: read(n, 0, at[n][1]) if n in at else None
            try:
                data = H.section(read, whole("dense.index"), whole("mtp/dense.index"))
            except H.Hc8Error as e:
                raise S.ConvertError(f"hc8: {e}")
        self.w.add_bytes("hc8", data)
        self._report("hc8", len(data), time.time() - t)


def mtp_lost_matrices(base: ModelFile, base_meta: dict) -> list[str]:
    """The MTP layer's hyper-connection matrices BASE holds only in hc_fp8 (a --one-copy pack strips them from mtp/dense),
    which --sections-from does not copy: without them the MTP layer cannot run."""
    fp8 = (base_meta.get("hc_fp8") or {}).get("tensors") or {}
    if not fp8 or "mtp/dense.index" not in base.sections:
        return []
    have = {"mtp." + n for n in H._dense_rows(base.read("mtp/dense.index").decode("utf-8"))}
    return sorted(n for n in fp8 if n.startswith("mtp.") and n not in have)


def mtp_lost_note(pack) -> str:
    """The note printed when mtp_lost_matrices is not empty."""
    return (f"note: {pack}'s MTP layer keeps its hyper-connection matrices only in hc_fp8 (a --one-copy pack), which is "
            "not copied: left out; mtp/draft_vocab is copied")
