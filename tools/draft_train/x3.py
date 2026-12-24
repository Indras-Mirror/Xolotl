"""EXL3 matrices (mul1 codebook) decoded on any device, for the squeezed experts: the arithmetic of src/ada/tools/convert/exl3.py, which test_x3.py
checks it against."""
import functools
import torch

DIM, FF, HAD = 5120, 2304, 128


@functools.lru_cache(maxsize=None)
def tables(k2, dev):
    """Where in a tile (uint32 words, 4 * k2 of them) each of its 256 values' 16-bit state lies, in row * 16 + column order; the values of the states; H."""
    perm = []
    for t in range(32):
        r, c = t % 4 * 2, t // 4; perm += [y * 16 + x for y, x in ((r, c), (r + 1, c), (r + 8, c), (r + 9, c), (r, c + 8), (r + 1, c + 8), (r + 8, c + 8), (r + 9, c + 8))]
    back = torch.empty(256, dtype=torch.long); back[torch.tensor(perm)] = torch.arange(256); t = torch.arange(256); end = ((t + 1) * (k2 // 2) if k2 % 2 == 0 else (t + 1) // 2 * k2 + torch.where(t % 2 == 0, k2 // 2, 0))[back]
    hi = (end - 1) // 32; sh = (hi + 1) * 32 - end; s = torch.arange(65536, dtype=torch.long) * 0x83DCD12D & 0xffffffff; total = sum(s >> b & 255 for b in (0, 8, 16, 24)); value = ((1024.0 + total.double()) * 0.00676727294921875 - 10.3828125).half()
    h = torch.ones(1, 1)
    while len(h) < HAD: h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    return tuple(x.to(dev) for x in (hi, sh, (hi - 1) % (4 * k2), value, h / HAD ** 0.5))


def matrix(tiles, su, sv, k2):
    """tiles int32 [out / 16, in / 16, 4 * k2], su [in], sv [out] -> W [out, in], fp32."""
    hi, sh, low, value, h = tables(k2, tiles.device); no, ni, _ = tiles.shape; rows = []
    for part in tiles.split(16):                                                                      # a 16th of a big matrix at a time: the states are 8 bytes each
        w = part.long() & 0xffffffff; state = ((w[..., low] << 32 | w[..., hi]) >> sh) & 65535; rows.append(value[state].view(len(part), ni, 16, 16).permute(0, 3, 1, 2).reshape(len(part) * 16, ni * 16))
    w = torch.cat(rows).float(); w = (w.view(no * 16, -1, HAD) @ h).view(no * 16, -1) * su.float(); return (h @ w.view(-1, HAD, ni * 16)).view(no * 16, -1) * sv.float()[:, None]


def decoded(blob, bits, dev, dim=DIM, ff=FF):
    """An expert's bytes -> gate [ff, dim], up [ff, dim], down [dim, ff]."""
    k2 = round(2 * bits); n = dim * ff * k2 // 16; b = blob.to(dev); v = b[3 * n:].view(torch.half).split([dim, ff, dim, ff, ff, dim]); t = [b[i * n:(i + 1) * n].contiguous().view(torch.int32) for i in range(3)]
    return matrix(t[0].view(ff // 16, dim // 16, -1), v[0], v[1], k2), matrix(t[1].view(ff // 16, dim // 16, -1), v[2], v[3], k2), matrix(t[2].view(dim // 16, ff // 16, -1), v[4], v[5], k2)
