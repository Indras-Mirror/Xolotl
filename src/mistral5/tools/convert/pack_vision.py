"""The sections the vision sidecar reads from a .basalt file:

    vision/mmproj       the projector GGUF, whole
    vision/text_vocab   a vocab-only GGUF of the text model (metadata without tensors or split keys), used for the
                        image-marker tokenizer

vision_sections(mmproj_path, native_paths) -> [(section_name, bytes_or_None, src_path_or_None, offset, size)]"""
from __future__ import annotations

import os
import pathlib
import re
import struct

GGUF_MAGIC = b"GGUF"

# The vision encoder reads the projector's tensors with an exact type check per tensor
# (src/vision/encoder_cuda.cu: `b16` wants BF16, `f32` wants F32). llama.cpp writes the whole projector as F16, so
# every 2-D matrix has to be rewritten before the pack can serve an image. `hy_v4_flash` is the one projector whose
# merge products the encoder reads as F32 (hy4::merge_matrix).
_HY4_PROJECTOR = "hy_v4_flash"
_BLOCK_MATRIX = re.compile(r"v\.blk\.\d+\.(attn_qkv|attn_out|ffn_up|ffn_down)\.weight$")


def projector_target_type(name: str, projector: str) -> str:
    """The type the encoder reads this projector tensor in."""
    if name.startswith("mm.") and name.endswith(".weight"):
        return "F32" if projector == _HY4_PROJECTOR else "BF16"
    if _BLOCK_MATRIX.match(name):
        return "BF16"
    return "F32"


def _f16_to(raw: bytes, dst: str) -> bytes:
    import numpy as np
    f32 = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if dst == "F32":
        return np.ascontiguousarray(f32, dtype="<f4").tobytes()
    bits = f32.view(np.uint32)   # round to nearest, ties to even, on the 16 discarded mantissa bits
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2").tobytes()


def projector_needs_fix(path) -> bool:
    """True when the projector carries F16 tensors, which the encoder cannot read. Header only.

    A file the reader cannot parse is left alone: the converter has never validated the projector, and the engine
    refuses an unreadable one at load with its own message."""
    from gguf_reader import GGUFFile
    try:
        return any(t.type_name == "F16" for t in GGUFFile(path).tensors)
    except (ValueError, struct.error, OSError):
        return False


def rewrite_projector_types(path) -> bytes:
    """The projector with its F16 tensors in the types the encoder reads; every other tensor and all metadata as
    they are, so a projector already in those types comes back byte for byte when nothing is F16."""
    from gguf_reader import GGUFFile
    from gguf_writer import GGUFWriter
    src = GGUFFile(path)
    projector = str(src.metadata.get("clip.projector_type") or src.metadata.get("clip.vision.projector_type") or "")
    blob = pathlib.Path(path).read_bytes()
    w = GGUFWriter(alignment=src.alignment)
    for key, value in src.metadata.items():
        if key == "general.file_type" and value == 1 and any(t.type_name == "F16" for t in src.tensors):
            value = 32   # MOSTLY_BF16: the file no longer holds an F16 tensor it claims
        w.add(key, value, src.meta_types.get(key))
    for t in src.tensors:
        size = t.expected_bytes()
        if size is None:
            raise ValueError(f"{t.name}: {t.type_name} has no known block geometry")
        at = src.data_start + t.offset
        data, type_name = blob[at:at + size], t.type_name
        if type_name == "F16":
            type_name = projector_target_type(t.name, projector)
            data = _f16_to(data, type_name)
        w.add_raw(t.name, t.shape, type_name, data)
    return w.to_bytes()

ALIGNMENT = 32
_INITIAL_READ = 8 << 20
# value type id -> fixed size; strings and arrays are walked
_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _check_bounds(buf: bytes, end: int) -> int:
    if end > len(buf):
        raise struct.error("truncated GGUF metadata")
    return end


def _skip_value(buf: bytes, pos: int, vtype: int) -> int:
    if vtype in _FIXED:
        return _check_bounds(buf, pos + _FIXED[vtype])
    if vtype == 8:
        (n,) = struct.unpack_from("<Q", buf, pos)
        return _check_bounds(buf, pos + 8 + n)
    if vtype == 9:
        etype, count = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        if etype in _FIXED:
            return _check_bounds(buf, pos + _FIXED[etype] * count)
        for _ in range(count):
            pos = _skip_value(buf, pos, etype)
        return pos
    raise ValueError(f"unknown GGUF value type {vtype}")


def _kv_entries(buf: bytes):
    """(key, raw bytes of the whole entry) for each metadata entry of a GGUF v3 header in `buf`."""
    if buf[:4] != GGUF_MAGIC:
        raise ValueError("not a GGUF file")
    version, _n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    if version != 3:
        raise ValueError(f"GGUF v{version}: only v3 is handled")
    pos = 24
    for _ in range(n_kv):
        start = pos
        (klen,) = struct.unpack_from("<Q", buf, pos)
        key_end = _check_bounds(buf, pos + 8 + klen)
        key = buf[pos + 8:key_end].decode("utf-8", "replace")
        pos = key_end
        (vtype,) = struct.unpack_from("<I", buf, pos)
        pos = _skip_value(buf, pos + 4, vtype)
        yield key, buf[start:pos]


def _read_header_prefix(path: str) -> bytes:
    """The start of a GGUF up to the end of its metadata; tensor info and data follow and are not read."""
    size = _INITIAL_READ
    with open(path, "rb") as f:
        while True:
            f.seek(0)
            buf = f.read(size)
            try:
                list(_kv_entries(buf))
                return buf
            except struct.error:
                if len(buf) < size:
                    raise
                size *= 4


def vocab_only_gguf(path: str) -> bytes | None:
    """The GGUF at `path` with its metadata only (no tensors, no split.* keys), or None when it has no tokenizer."""
    buf = _read_header_prefix(path)
    entries = list(_kv_entries(buf))
    if not any(k == "tokenizer.ggml.tokens" for k, _ in entries):
        return None
    kept = [raw for key, raw in entries if not key.startswith("split.")]
    head = GGUF_MAGIC + struct.pack("<IQQ", 3, 0, len(kept))
    body = head + b"".join(kept)
    return body + b"\0" * (-len(body) % ALIGNMENT)


def vision_sections(mmproj_path, native_paths, fix_types=False):
    """`fix_types`: rewrite the projector's F16 tensors into the types the encoder reads (only when the arch asks for
    it, since another model's projector may hold different tensors under the same names)."""
    mmproj_types = None
    if fix_types and projector_needs_fix(mmproj_path):
        mmproj_types = rewrite_projector_types(mmproj_path)
    out = [("vision/mmproj", mmproj_types, str(mmproj_path), 0, os.path.getsize(mmproj_path))]
    if mmproj_types is not None:
        out[0] = ("vision/mmproj", mmproj_types, None, 0, len(mmproj_types))
    for p in native_paths:
        data = vocab_only_gguf(str(p))
        if data is not None:
            out.append(("vision/text_vocab", data, None, 0, len(data)))
            return out
    raise ValueError("none of the source GGUF files carries the tokenizer metadata the vision sidecar needs")
