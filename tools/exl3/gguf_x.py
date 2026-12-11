"""tools/exl3/gguf_x.py - a small GGUF v3 writer for the Ember dense file.

Why not tools/gguf_writer.py: that writer knows only F32 / F16 / Q2_0.  The Qwen4 loader needs Q8_0 (native
matrices, embedding, head) and BF16 / F32 / F16 for the pack-form tensors.  This writer handles those four and
can copy the template GGUF's metadata entries verbatim (the 248320-token tokenizer, the PLE n-gram keys), which
is how the dense file gets the same metadata key set as the existing Qwen4 pack.

GGUF on-disk order: tensor dims are serialized ne0 first.  `add_tensor(..., shape=[k, n])` therefore means
"n rows of k contiguous values", which is the engine's orientation (`y[o] = sum_i x[i] * W[i][o]`).
"""
from __future__ import annotations

import pathlib
import struct

TYPE_IDS = {"F32": 0, "F16": 1, "Q8_0": 8, "BF16": 30}
METADATA_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
DEFAULT_ALIGN = 32


def _read_scalar(f, type_id: int) -> bytes:
    n = METADATA_SCALAR[type_id]
    b = f.read(n)
    if len(b) != n:
        raise ValueError("template GGUF: truncated metadata value")
    return b


def _skip_value(f, type_id: int) -> None:
    if type_id in METADATA_SCALAR:
        _read_scalar(f, type_id)
    elif type_id == 8:                                   # string
        (n,) = struct.unpack("<Q", f.read(8))
        f.seek(n, 1)
    elif type_id == 9:                                   # array
        (elem,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        if elem == 8:
            for _ in range(n):
                (s,) = struct.unpack("<Q", f.read(8))
                f.seek(s, 1)
        elif elem in METADATA_SCALAR:
            f.seek(n * METADATA_SCALAR[elem], 1)
        else:
            raise ValueError(f"template GGUF: unsupported array element type {elem}")
    else:
        raise ValueError(f"template GGUF: unsupported metadata type {type_id}")


def template_entries(path: pathlib.Path, drop=(), override: dict[str, bytes] | None = None):
    """The template's metadata key/value entries as raw bytes, with `drop` removed and `override` substituting a
    whole entry.  Raw bytes keep every scalar's exact type (u32 vs i32) and the tokenizer arrays byte-identical."""
    override = override or {}
    out, seen = [], set()
    with open(path, "rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<IIQQ", f.read(24))
        if magic != 0x46554747 or version != 3:
            raise ValueError(f"{path}: not a GGUF v3 file")
        for _ in range(n_kv):
            start = f.tell()
            (klen,) = struct.unpack("<Q", f.read(8))
            key = f.read(klen).decode("utf-8")
            (type_id,) = struct.unpack("<I", f.read(4))
            _skip_value(f, type_id)
            end = f.tell()
            if key in drop:
                continue
            if key in override:
                out.append(override[key])
            else:
                f.seek(start)
                out.append(f.read(end - start))
            seen.add(key)
    missing = (set(override) - seen) - set(drop)
    if missing:
        raise ValueError(f"{path}: override key(s) not in the template: {sorted(missing)}")
    return out


# ------------------------------------------------------------------ entry builders
def kv_u32(key: str, value: int) -> bytes:
    return _pack_kv(key, 4, struct.pack("<I", value))


def kv_string(key: str, value: str) -> bytes:
    b = value.encode("utf-8")
    return _pack_kv(key, 8, struct.pack("<Q", len(b)) + b)


def kv_array_int32(key: str, values) -> bytes:
    body = struct.pack("<IQ", 5, len(values)) + b"".join(struct.pack("<i", int(v)) for v in values)
    return _pack_kv(key, 9, body)


def kv_array_bool(key: str, values) -> bytes:
    body = struct.pack("<IQ", 7, len(values)) + b"".join(struct.pack("<?", bool(v)) for v in values)
    return _pack_kv(key, 9, body)


def _pack_kv(key: str, type_id: int, payload: bytes) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", type_id) + payload


# ------------------------------------------------------------------ writer
def write_gguf(path: pathlib.Path, metadata: list[bytes], tensors: list[dict], align: int = DEFAULT_ALIGN):
    """tensors: [{'name','type','shape','path'}] where `path` holds the tensor's raw bytes in GGUF order."""
    names = [t["name"] for t in tensors]
    if len(set(names)) != len(names):
        raise ValueError("duplicate tensor name")
    offset, infos = 0, bytearray()
    for t in tensors:
        size = pathlib.Path(t["path"]).stat().st_size
        nb = name_bytes(t["name"])
        infos += nb + struct.pack("<I", len(t["shape"])) + \
            struct.pack(f"<{len(t['shape'])}Q", *[int(d) for d in t["shape"]])
        infos += struct.pack("<I", TYPE_IDS[t["type"]])
        infos += struct.pack("<Q", offset)
        t["_size"] = size
        offset += (size + align - 1) // align * align

    body = bytearray()
    body += struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(metadata))
    for e in metadata:
        body += e
    body += infos
    body += b"\0" * ((-len(body)) % align)

    tmp = pathlib.Path(str(path) + ".tmp")
    with open(tmp, "wb") as fo:
        fo.write(body)
        for t in tensors:
            src = pathlib.Path(t["path"])
            with open(src, "rb") as fi:
                while True:
                    chunk = fi.read(1 << 24)
                    if not chunk:
                        break
                    fo.write(chunk)
            fo.write(b"\0" * ((-t["_size"]) % align))
    tmp.replace(path)
    return path


def name_bytes(name: str) -> bytes:
    b = name.encode("utf-8")
    return struct.pack("<Q", len(b)) + b
