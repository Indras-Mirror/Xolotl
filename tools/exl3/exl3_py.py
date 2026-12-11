"""tools/exl3/exl3_py.py - ctypes binding to the M1 host EXL3 oracle (src/core/exl3_ref.cpp) and the
GGML Q8_0 / BF16 encoders the converter writes.

The oracle is built as a shared object, no CUDA and no ggml:

    g++ -O3 -std=c++17 -shared -fPIC -I include tools/exl3/exl3_ref_py.cpp src/core/exl3_ref.cpp \\
        -o /media/mal/NVME1TB/build-exl3/libexl3_ref.so

`build_oracle()` runs that command.  The encoder functions are bit-compatible with ggml:
  * Q8_0: 32 values per block, fp16 d = amax/127, q = roundf(v/d) (half away from zero), block = d | int8 q[32].
  * BF16: round-to-nearest-even from fp32.
"""
from __future__ import annotations

import ctypes
import pathlib
import subprocess

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
DEFAULT_LIB = pathlib.Path("/media/mal/NVME1TB/build-exl3/libexl3_ref.so")

CB_MUL1 = 2


def build_oracle(out: pathlib.Path = DEFAULT_LIB) -> pathlib.Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I", str(REPO / "include"),
         str(HERE / "exl3_ref_py.cpp"), str(REPO / "src/core/exl3_ref.cpp"), "-o", str(out)],
        check=True,
    )
    return out


class Oracle:
    def __init__(self, lib_path: pathlib.Path | str = DEFAULT_LIB):
        self.lib = ctypes.CDLL(str(lib_path))
        p = ctypes.c_void_p
        self.lib.exl3_decode_tile.argtypes = [p, ctypes.c_double, ctypes.c_int, p]
        self.lib.exl3_decode_matrix.argtypes = [p, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, p]
        self.lib.exl3_reconstruct_full.argtypes = [p, p, p, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                                                   ctypes.c_int, p]
        self.lib.exl3_linear_forward.argtypes = [p, p, p, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int,
                                                 p, ctypes.c_int, p]
        for name in ("exl3_decode_tile", "exl3_decode_matrix", "exl3_reconstruct_full", "exl3_linear_forward"):
            getattr(self.lib, name).restype = ctypes.c_int

    @staticmethod
    def _u16(a: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(a, dtype="<u2")

    def decode_matrix(self, trellis: np.ndarray, k: int, n: int, K: float) -> np.ndarray:
        tr = self._u16(trellis)
        out = np.empty(k * n, dtype="<u2")
        rc = self.lib.exl3_decode_matrix(tr.ctypes.data, k, n, float(K), CB_MUL1, out.ctypes.data)
        if rc:
            raise RuntimeError(f"exl3_decode_matrix({k},{n},K={K}) failed rc={rc}")
        return out.reshape(k, n)

    def reconstruct(self, trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray,
                    k: int, n: int, K: float) -> np.ndarray:
        tr, sh, sv = self._u16(trellis), self._u16(suh), self._u16(svh)
        out = np.empty(k * n, dtype="<u2")
        rc = self.lib.exl3_reconstruct_full(tr.ctypes.data, sh.ctypes.data, sv.ctypes.data, k, n, float(K),
                                            CB_MUL1, out.ctypes.data)
        if rc:
            raise RuntimeError(f"exl3_reconstruct_full({k},{n},K={K}) failed rc={rc}")
        return out.reshape(k, n)

    def linear_forward(self, trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray,
                       k: int, n: int, K: float, x: np.ndarray) -> np.ndarray:
        x = self._u16(x)
        rows = x.size // k
        y = np.empty(rows * n, dtype="<u2")
        rc = self.lib.exl3_linear_forward(self._u16(trellis).ctypes.data, self._u16(suh).ctypes.data,
                                          self._u16(svh).ctypes.data, k, n, float(K), CB_MUL1,
                                          x.ctypes.data, rows, y.ctypes.data)
        if rc:
            raise RuntimeError("exl3_linear_forward failed rc=%d" % rc)
        return y.reshape(rows, n)


# ------------------------------------------------------------------ ggml-compatible encoders

def _roundf(a: np.ndarray) -> np.ndarray:
    """ggml's roundf: half away from zero (gguf.quants.np_roundf)."""
    b = np.abs(a)
    floored = np.floor(b)
    b = floored + np.floor(2.0 * (b - floored))
    return np.sign(a) * b


def q8_0_bytes(x: np.ndarray) -> bytes:
    """x: (rows, k) float32/float16, k % 32 == 0 -> raw Q8_0 bytes, rows of k//32 blocks."""
    a = np.ascontiguousarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] % 32:
        raise ValueError(f"Q8_0 needs (rows, k%32==0), got {a.shape}")
    rows, k = a.shape
    xb = a.reshape(rows, k // 32, 32)
    d = np.abs(xb).max(axis=2) / 127.0
    with np.errstate(divide="ignore"):
        inv = np.where(d == 0.0, 0.0, 1.0 / np.where(d == 0.0, 1.0, d))
    q = _roundf(xb * inv[:, :, None]).astype(np.int8)
    d16 = np.ascontiguousarray(d.astype("<f2")).view(np.uint8).reshape(rows, k // 32, 2)
    qb = q.view(np.uint8)                                      # (rows, blocks, 32)
    blocks = np.concatenate([d16, qb], axis=2)                 # d first, then 32 int8
    return blocks.reshape(rows, k // 32 * 34).tobytes()


def q8_0_dequant(raw: bytes | np.ndarray, rows: int, k: int) -> np.ndarray:
    """Inverse of q8_0_bytes; returns (rows, k) float32."""
    b = np.frombuffer(raw, dtype=np.uint8) if not isinstance(raw, np.ndarray) else raw
    blocks = b.reshape(rows, k // 32, 34)
    d = np.ascontiguousarray(blocks[:, :, :2]).view("<f2").astype(np.float32)   # (rows, blocks, 1)
    q = blocks[:, :, 2:].view(np.int8).astype(np.float32)                       # (rows, blocks, 32)
    return (q * d).reshape(rows, k)


def bf16_bytes(x: np.ndarray) -> bytes:
    """fp32/fp16 -> BF16, round-to-nearest-even."""
    a = np.ascontiguousarray(x, dtype=np.float32)
    u = a.view(np.uint32).copy()
    u = u + (0x7FFF + ((u >> 16) & 1))
    return (u >> 16).astype("<u2").tobytes()


def bf16_dequant(raw: bytes | np.ndarray) -> np.ndarray:
    b = np.frombuffer(raw, dtype="<u2") if not isinstance(raw, np.ndarray) else raw
    return (b.astype(np.uint32) << 16).view(np.float32)


def f16_bytes(x: np.ndarray) -> bytes:
    return np.ascontiguousarray(x, dtype="<f2").tobytes()


def f32_bytes(x: np.ndarray) -> bytes:
    return np.ascontiguousarray(x, dtype="<f4").tobytes()
