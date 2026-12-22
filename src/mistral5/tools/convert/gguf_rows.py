"""Read dense GGUF rows and interleave native expert matrices for Basalt packs."""
import numpy as np

import ggufq
import hy4flash_bf16 as H
import model_sections as S
from gguf_reader import BLOCK_GEOMETRY

FLOAT_TYPES = ("F32", "BF16", "F16")
DEQUANT_TYPES = frozenset(t.name for t in ggufq.GGMLQuantizationType if t.name not in FLOAT_TYPES)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    """Round float32 array to BF16 (uint16) using round-to-nearest-even."""
    u = np.ascontiguousarray(x, dtype="<f4").view("<u4")
    # Preserve NaN payloads; round-to-nearest-even for finite/inf
    lsb = (u >> 16) & 1
    rounded = u + np.uint32(0x7FFF) + lsb
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    out = (rounded >> 16).astype("<u2")
    if is_nan.any():
        out = np.where(is_nan, ((u >> 16) | np.uint32(0x0040)).astype("<u2"), out)
    return out


def read_f32(path: str, offset: int, nbytes: int, type_name: str) -> np.ndarray:
    buf = H.pread(path, offset, nbytes)
    if type_name == "F32":
        return np.frombuffer(buf, dtype="<f4").copy()
    if type_name == "BF16":
        return H.bf16_values(buf)
    if type_name == "F16":
        return np.frombuffer(buf, dtype="<f2").astype(np.float32)
    if type_name in DEQUANT_TYPES:
        raw = np.frombuffer(buf, dtype=np.uint8)
        return ggufq.dequantize(raw, ggufq.GGMLQuantizationType[type_name]).astype(np.float32).reshape(-1)
    raise S.ConvertError(f"unsupported tensor type {type_name} for float read")


def row_bytes(type_name: str, cols: int) -> int:
    """Bytes of one row of `cols` values in a ggml type."""
    block_elems, block_bytes = BLOCK_GEOMETRY[type_name]
    if cols % block_elems:
        raise S.ConvertError(f"{type_name} width {cols} is not a multiple of {block_elems}")
    return cols // block_elems * block_bytes


def expert_stored_job(args):
    """Interleave two expert matrices in expert order without decoding the blocks."""
    gu_path, gu_off, gu_eb, dn_path, dn_off, dn_eb, e0, e1 = args
    out = []
    for e in range(e0, e1):
        out.append(bytes(H.pread(gu_path, gu_off + e * gu_eb, gu_eb)))
        out.append(bytes(H.pread(dn_path, dn_off + e * dn_eb, dn_eb)))
    return b"".join(out)
