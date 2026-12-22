"""STQ-Trellis codebooks (PAIR1, SPEC1, STD1) in numpy: the reference the converter decodes with and the engine's
kernels are checked against.

A routed expert of an STQ pack is an EXL3 bank (Hadamard-128 on both sides, fp16 suh / svh, 16 x 16 tail-biting
trellis tiles) whose codebook is a named table:

  pair1   two weights from one codeword: weight 2j and 2j+1 both read the 16-bit window that ends at weight 2j+1's
          last bit.  product = cw * mult (uint32 wrap); w0 = halfSumScaled(product & mask0), w1 =
          halfSumScaled(rotl(product, rot) & mask1).  Window 16 only.
  spec1   one weight per codeword: halfSumScaled((cw * mult) & mask), per-rate rows, window 15 or 16.
  std1    the same with one pair at every rate.

halfSumScaled(h) is f16(f16(lo) + f16(hi)) then * 4096 and one more f16 rounding, the halves read little-endian.

A PAIR1 tile is 2 n bytes (16 n bits) of 256 steps of n / 16 bits; the pack stores an expert's tiles pair-major,
[OT/2][IT][2][n], so an output tile pair's whole K range is one run.  The tables are Sushi's
(src/exl3/codebook_tables.zig, MIT), pinned by the digests the packs name.
"""
from __future__ import annotations

import hashlib

import numpy as np

HAD = 128
SCALE = 4096.0
TILE_VALUES = 256
PAIR_N_LO, PAIR_N_HI = 24, 64

# PAIR1_ROWS, verbatim from Sushi's src/exl3/expert_exl3.zig: (mult, rot, mask0, mask1) per even n = 24 .. 64
PAIR_ROWS = (
    (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),   # 24
    (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),   # 26
    (0x7AA2BE15, 3, 0x8ED78C13, 0x8ECE8C03),   # 28
    (0x7B229E11, 3, 0x8ED78C13, 0x8ECE8C03),   # 30
    (0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03),   # 32
    (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # 34
    (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # 36
    (0x46C63E17, 19, 0x8E6E8F9A, 0x8E258FFE),  # 38
    (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # 40
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # 42
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # 44
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # 46
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # 48
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # 50
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # 52
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # 54
    (0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE),  # 56
    (0xE2C7FC0D, 19, 0x8F408FB0, 0x8F918F89),  # 58
    (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # 60
    (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # 62
    (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # 64
)

# spec1-w15 / spec1-w16, n = 16 .. 128, one (mult, mask) per even n (Sushi's w15Pairs / w16Pairs)
_SPEC1_W15 = (
    (0x84d1cf89, 0x8fe08947), (0x84c1cf49, 0x8fe48a47), (0x84d1cfe9, 0x8fe08a47),
    (0x84d1cfc9, 0x8ff08b67), (0x84c1cf49, 0x8fe08b47), (0x84c1cf99, 0x8fa08b66),
    (0x862c1d37, 0x8ff28c50), (0x84641fb7, 0x8fa08c40), (0x846c1fa7, 0x8fe08c80),
    (0x844c1fd7, 0x8ffe8c98), (0x846c1fa7, 0x8ffe8d10), (0x845c1f77, 0x8ffa8e10),
    (0x843c1fa7, 0x8ffe8e40), (0x843c1fa7, 0x8ffe8e40), (0x842c1fc7, 0x8fff8f00),
    (0x843c1fb7, 0x8ffe8f10), (0x84181fb5, 0x8fe08f80), (0x84081f75, 0x8ffa8f72),
    (0x84081f75, 0x8fd68fd0), (0x84241f27, 0x8ffc8fc0), (0x84081f73, 0x8fe08f80),
    (0x84081f75, 0x8fbe8ff0), (0x3fed4cef, 0x8fe08fe0), (0x3fed4cef, 0x8fc18ff2),
    (0x3fed4cef, 0x8ff08ff0), (0x3fed4cef, 0x8fe28ff0), (0x3fed4cef, 0x8fe08fe0),
    (0x80081b7b, 0x8ff08fc8), (0x80081b7b, 0x8ff48fc0), (0x400036cb, 0x8f448fff),
    (0x400036cb, 0x8fe48fff), (0x400036cb, 0x8f448ff9), (0x8000387b, 0x8fe08ff7),
    (0x8000387b, 0x8fc08fee), (0x80003779, 0x8fe88ffe), (0x80003779, 0x8fc88ffc),
    (0x80003779, 0x8fca8ffc), (0x80003779, 0x8fcc8ffe), (0x80003879, 0x8ffc8fef),
    (0x50003851, 0x8ff98fff), (0xd0003751, 0x8ff98fff), (0x50003851, 0x8ff98ff6),
    (0xd0003931, 0x8ff98fff), (0xd0003931, 0x8ff98ffa), (0xd0003931, 0x8ff48ffa),
    (0x300031b1, 0x8ffb8ffc), (0x300031b1, 0x8ffa8ffe), (0x300031b1, 0x8ffb8ffc),
    (0xc00031f1, 0x8ffe8ffa), (0x400031f1, 0x8ffe8ffe), (0x400031f1, 0x8ffe8ffe),
    (0x40003931, 0x8ffc8ffc), (0x40003931, 0x8ffc8ffc), (0x40003931, 0x8ff88ffe),
    (0x40003931, 0x8ff88ffc), (0x80003811, 0x8ffc8ffc), (0x80003811, 0x8ffc8ffc),
)
_SPEC1_W16 = (
    (0x84851707, 0x8ffe8ad0), (0x7b7f1635, 0x8ffe8bd0), (0x79a0e3c5, 0x8ffe8ac0),
    (0x899d2319, 0x8ffe8bd8), (0x862d1c19, 0x8fee8c30), (0x862d1d37, 0x8fee8c30),
    (0x862d1d37, 0x8ffe8c10), (0x842f1f37, 0x8ffc8d10), (0x840f1f67, 0x8ffc8d10),
    (0x844f1f77, 0x8ffe8d40), (0x840d1f37, 0x8ffe8e10), (0x84091f33, 0x8fe88e00),
    (0x844d1f77, 0x8fe08e00), (0x843c1fa7, 0x8ffe8e40), (0x844c1f7f, 0x8ffc8f02),
    (0x841c1fb9, 0x8fe88f04), (0x842c1fc7, 0x8ffe8fd0), (0x83fc1fa3, 0x8ffe8fd0),
    (0x83fc1fa3, 0x8ffe8fc1), (0x83fc1fa3, 0x8ffe8fd0), (0x83fc1fa3, 0x8fee8fc0),
    (0x84061f77, 0x8fd08f80), (0x84081f6f, 0x8ffe8fc0), (0x84081f25, 0x8ffe8fe0),
    (0x83f81f6f, 0x8ff48fc0), (0x83f81f6f, 0x8ff68fe0), (0x83f81f6f, 0x8fee8fe0),
    (0x7e2beff9, 0x8fe18fe6), (0x84081f91, 0x8ffe8fd4), (0x80081e93, 0x8fea8ff0),
    (0x84081fb7, 0x8ff28ffd), (0x84069f27, 0x8fe48fd0), (0x80040719, 0x8ff08ff8),
    (0xd0001bcf, 0x8ffa8ffc), (0xd0001bcf, 0x8ff68ffc), (0xb0001bef, 0x8fde8ff6),
    (0x80001b61, 0x8ffe8ffd), (0x80001b9f, 0x8ffe8ff0), (0x80001bcf, 0x8fde8ffc),
    (0x8000189f, 0x8fee8fe0), (0xc0001b27, 0x8ff88ff4), (0xd0001a91, 0x8ffe8ff0),
    (0xb0001bef, 0x8ffe8fe4), (0xd0001871, 0x8fdc8ff8), (0xd0001871, 0x8ffe8ff8),
    (0xd0001871, 0x8ffc8fff), (0xd0001871, 0x8ffc8fff), (0xb00018ef, 0x8ff48ffc),
    (0x30001867, 0x8ffe8ffe), (0xb00018ef, 0x8ffa8ff8), (0xb00018ef, 0x8ffe8ff8),
    (0xb00018ef, 0x8ffe8ff9), (0xb00018ef, 0x8ffc8ff8), (0xb00018ef, 0x8ffe8ff8),
    (0x40001809, 0x8ffe8ffc), (0xb00018bf, 0x8ffe8ffc), (0x80001871, 0x8ffc8ffa),
)
STD1_PAIR = (0x840C1F37, 0x8FFE8FD0)

# table name -> (codebook, window, first n, rows, digest)
TABLES = {
    "pair1-w16-v1": ("pair1", 16, PAIR_N_LO, PAIR_ROWS, "c089b4eb"),
    "spec1-w15": ("spec1", 15, 16, _SPEC1_W15, "37f72431"),
    "spec1-w16": ("spec1", 16, 16, _SPEC1_W16, "a8acacfc"),
    "std1": ("std1", 15, PAIR_N_LO, (STD1_PAIR,) * len(PAIR_ROWS), "c5dba171"),
}


class StqError(Exception):
    pass


def table(name: str):
    """(codebook, window, first n, rows, digest) of a shipped table."""
    try:
        return TABLES[name]
    except KeyError:
        raise StqError(f"codebook table {name!r} is not one this converter holds ({', '.join(sorted(TABLES))})") from None


def digest_of(codebook: str, n_lo: int, rows) -> str:
    """The digest a pack stamps: sha256 over one text line per row, `<n>,<constants as 8 hex digits>`."""
    text = "".join("%d,%s\n" % (n_lo + 2 * i, ",".join("%08x" % c for c in r)) for i, r in enumerate(rows))
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:8]


def half_sum_scaled(h: np.ndarray) -> np.ndarray:
    """halfSumScaled of uint32 words, as fp16 bits (uint16): f16(f16(lo) + f16(hi)) then * 4096, one rounding each."""
    h = np.ascontiguousarray(h, dtype=np.uint32)
    lo = (h & np.uint32(0xFFFF)).astype("<u2").view("<f2").astype(np.float32)
    hi = (h >> np.uint32(16)).astype("<u2").view("<f2").astype(np.float32)
    s = (lo + hi).astype(np.float16).astype(np.float32) * np.float32(SCALE)
    return s.astype(np.float16).view("<u2")


def pair_decode(cw: np.ndarray, n: int) -> np.ndarray:
    """The two fp16 bits of every PAIR1 codeword of rate n, uint16 [..., 2] (w0, w1)."""
    mult, rot, mask0, mask1 = PAIR_ROWS[(n - PAIR_N_LO) // 2]
    product = (np.ascontiguousarray(cw, dtype=np.uint32) * np.uint32(mult)).astype(np.uint32)
    rotl = ((product << np.uint32(rot)) | (product >> np.uint32(32 - rot))).astype(np.uint32)
    return np.stack([half_sum_scaled(product & np.uint32(mask0)), half_sum_scaled(rotl & np.uint32(mask1))], axis=-1)


def spec1_decode(cw: np.ndarray, n: int, window: int) -> np.ndarray:
    """The fp16 bits of every SPEC1 codeword of rate n at `window` (a codeword is masked to the window)."""
    name = "spec1-w15" if window == 15 else "spec1-w16"
    _, _, n_lo, rows, _ = table(name)
    mult, mask = rows[(n - n_lo) // 2]
    cw = np.ascontiguousarray(cw, dtype=np.uint32) & np.uint32((1 << window) - 1)
    return half_sum_scaled((cw * np.uint32(mult)) & np.uint32(mask))


def step_ends(n: int) -> np.ndarray:
    """The bit just past step t's last bit in a PAIR1 tile: ((t + 1) n) >> 4."""
    return ((np.arange(TILE_VALUES, dtype=np.int64) + 1) * n) >> 4


def tile_codewords(tiles: np.ndarray, n: int) -> np.ndarray:
    """uint16 [T, n] PAIR1 tiles -> the 16-bit codeword of every pair, uint16 [T, 128]: pair j's window ends at
    bit ((2j + 2) n) >> 4, read most significant bit first from little-endian uint32 words, tail-biting."""
    tiles = np.ascontiguousarray(tiles, dtype="<u2")
    if tiles.shape[-1] != n:
        raise StqError(f"a PAIR1 tile of {tiles.shape[-1]} uint16 is not rate {n}")
    w = tiles.reshape(-1, n).view("<u4").astype(np.uint64)
    nw = w.shape[1]
    e = ((2 * np.arange(TILE_VALUES // 2, dtype=np.int64) + 2) * n) >> 4
    hi = (e - 1) // 32
    lo = (hi - 1) % nw
    v = (w[:, lo] << np.uint64(32)) | w[:, hi]
    sh = ((hi + 1) * 32 - e).astype(np.uint64)
    return ((v >> sh[None, :]) & np.uint64(0xFFFF)).astype(np.uint16)


def tensor_core_perm() -> np.ndarray:
    """Sushi's tensorCorePerm: the tile element of each weight (row * 16 + column), from the MMA fragment order."""
    p = np.empty(TILE_VALUES, np.int64)
    for t in range(32):
        r0, c0 = (t % 4) * 2, t // 4
        for j, (r, c) in enumerate(((r0, c0), (r0 + 1, c0), (r0 + 8, c0), (r0 + 9, c0),
                                    (r0, c0 + 8), (r0 + 1, c0 + 8), (r0 + 8, c0 + 8), (r0 + 9, c0 + 8))):
            p[t * 8 + j] = r * 16 + c
    return p


def tile_weights(tiles: np.ndarray, n: int) -> np.ndarray:
    """The 256 weights of every PAIR1 tile, fp16 bits uint16 [T, 256] in tile order (row * 16 + column)."""
    cw = tile_codewords(tiles, n)
    w = pair_decode(cw, n)                     # [T, 128, 2]
    out = np.empty((cw.shape[0], TILE_VALUES), np.uint16)
    perm = tensor_core_perm()
    out[:, perm[0::2]] = w[:, :, 0]
    out[:, perm[1::2]] = w[:, :, 1]
    return out


def pair_major_to_pack(tiles: np.ndarray, it: int, ot: int, n: int) -> np.ndarray:
    """An expert's pair-major tiles [OT/2][IT][2][n] back to the pack order [IT][OT][n] (Sushi's tileMajorInverse)."""
    src = np.ascontiguousarray(tiles).reshape(ot // 2, it, 2, n)
    dst = np.empty((it, ot, n), dtype=src.dtype)
    for pair in range(ot // 2):
        for tk in range(it):
            for o in range(2):
                dst[tk, pair * 2 + o] = src[pair, tk, o]
    return dst


def weight(trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray, n: int, codebook: str = "pair1",
           window: int = 16) -> np.ndarray:
    """W = diag(suh) Hk inner Hn diag(svh), float64 [k, n], of a trellis [k/16, n/16, words] (pack order)."""
    from exl3 import hadamard
    kt, nt, words = trellis.shape
    if words != n:
        raise StqError(f"a trellis tile of {words} uint16 is not rate {n}")
    if codebook == "pair1":
        inner = tile_weights(trellis.reshape(-1, words), n).view("<f2").astype(np.float64)
    elif codebook in ("spec1", "std1"):
        raise StqError(f"{codebook} dense banks are not read here")
    else:
        raise StqError(f"codebook {codebook!r}")
    k, m = kt * 16, nt * 16
    inner = inner.reshape(kt, nt, 16, 16).transpose(0, 2, 1, 3).reshape(k, m)
    if suh.shape != (k,) or svh.shape != (m,) or k % HAD or m % HAD:
        raise StqError(f"a matrix of {k} x {m} with vectors {suh.shape} and {svh.shape}")
    h = hadamard()
    w = (h @ inner.reshape(k // HAD, HAD, m)).reshape(k, m)
    w *= suh.astype(np.float64)[:, None]
    w = (w.reshape(k, m // HAD, HAD) @ h).reshape(k, m)
    w *= svh.astype(np.float64)[None, :]
    return w
