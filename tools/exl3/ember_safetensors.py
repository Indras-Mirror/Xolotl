"""tools/exl3/ember_safetensors.py - read Ember's safetensors shards without a bf16 framework.

`safetensors.safe_open(..., 'np')` refuses BF16 ("data type 'bfloat16' not understood"), and the converter needs
BF16 for the embedding and several spine tensors.  So parse the header here: an 8-byte little-endian header
length, a JSON map name -> {dtype, shape, data_offsets}, then the payload.  Tensors are returned as read-only
views on a memmap: no copy, and the views survive fork into the worker pool.
"""
from __future__ import annotations

import json
import pathlib
import struct

import numpy as np

# safetensors dtype -> numpy (little-endian).  BF16 is kept as its raw u16 bits.
DTYPES = {
    "F64": "<f8", "F32": "<f4", "F16": "<f2", "BF16": "<u2",
    "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "i1",
    "U8": "u1", "BOOL": "?",
}


class RawShards:
    def __init__(self, directory: pathlib.Path, pattern: str = "model-*.safetensors"):
        self.dir = pathlib.Path(directory)
        self.paths = sorted(self.dir.glob(pattern))
        if not self.paths:
            raise FileNotFoundError(f"no {pattern} in {self.dir}")
        self.where: dict[str, tuple[np.memmap, int, int, str, tuple[int, ...]]] = {}
        self._mmaps: dict[pathlib.Path, np.memmap] = {}
        for path in self.paths:
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            self._mmaps[path] = mm
            with open(path, "rb") as f:
                (hlen,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(hlen))
            data_start = 8 + hlen
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                begin, end = info["data_offsets"]
                if name in self.where:
                    raise ValueError(f"{name} appears in two shards")
                self.where[name] = (mm, data_start + begin, end - begin, info["dtype"], tuple(info["shape"]))
        if not self.where:
            raise ValueError(f"{self.dir}: no tensors")

    def has(self, name: str) -> bool:
        return name in self.where

    def shape(self, name: str) -> tuple[int, ...]:
        return self.where[name][4]

    def dtype(self, name: str) -> str:
        return self.where[name][3]

    def raw(self, name: str) -> np.ndarray:
        mm, off, nbytes, _, _ = self.where[name]
        return mm[off:off + nbytes]

    def get(self, name: str) -> np.ndarray:
        mm, off, nbytes, dtype, shape = self.where[name]
        if dtype not in DTYPES:
            raise ValueError(f"{name}: unsupported safetensors dtype {dtype}")
        return mm[off:off + nbytes].view(DTYPES[dtype]).reshape(shape)

    def f32(self, name: str, chunk: int | None = None) -> np.ndarray:
        """The tensor as float32 (BF16 decoded by shifting).  `chunk` limits a BF16/F16 read's first axis."""
        t = self.get(name)
        if chunk is not None:
            t = t[:chunk]
        return to_f32(t, self.dtype(name))

    def f16(self, name: str) -> np.ndarray:
        t = self.get(name)
        dt = self.dtype(name)
        if dt == "F16":
            return t.view("<f2")
        return to_f32(t, dt).astype("<f2")

    def i16(self, name: str) -> np.ndarray:
        t = self.get(name)
        if t.dtype not in (np.dtype("<i2"), np.dtype("<u2")):
            raise ValueError(f"{name}: expected 16-bit, got {self.dtype(name)}")
        return t


def to_f32(t: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        return (t.astype(np.uint32) << 16).view(np.float32)
    if dtype == "F16":
        return t.astype(np.float32)
    if dtype in ("F32",):
        return t.astype(np.float32, copy=False)
    raise ValueError(f"not a float dtype: {dtype}")
