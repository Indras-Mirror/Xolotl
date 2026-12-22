"""checkpoint_qwen35.fp4q_rows and fp4q_gptq on a CUDA GPU with torch, batched over experts: the routed experts of a
layer are rounded together, a batch of them at a time, with the same rule and order of operations as the numpy path.
Float sums (the Hessian's inverse and the error feedback) may differ from it in the last bits, so a few codes may too.
convert.py --expert-device cuda uses it; it needs torch with CUDA."""
import numpy as np
import torch

import checkpoint_qwen35 as Q

DEV = "cuda"
_UE = _E2 = None
STEPS = sorted(Q.FP4Q_STEPS, key=abs)


def _tables():
    global _UE, _E2
    if _UE is None:
        _UE = torch.tensor(Q.UE4M3, dtype=torch.float32, device=DEV)
        _E2 = torch.tensor(Q.E2M1.astype(np.float32), dtype=torch.float32, device=DEV)
    return _UE, _E2


def ue4m3_round(x):
    """Non-negative float -> the nearest finite UE4M3 code (ties to the even code), as checkpoint_qwen35 rounds it."""
    ue, _ = _tables()
    x = torch.clamp(x, max=448.0)
    i = torch.clamp(torch.searchsorted(ue, x.contiguous()), 1, 126)
    lo, hi = ue[i - 1], ue[i]
    up = (x - lo > hi - x) | ((x - lo == hi - x) & (i % 2 == 0))
    return torch.where(up, i, i - 1)


def e2m1_round(x):
    """Float -> the nearest E2M1 code (sign in bit 3), as checkpoint_qwen35.e2m1_round."""
    a = x.abs()
    c = ((a > 0.25).to(torch.uint8) + (a >= 0.75) + (a > 1.25) + (a >= 1.75) + (a > 2.5) + (a >= 3.5) + (a > 5.0)).to(torch.uint8)
    return c | torch.where((x < 0) & (c > 0), 8, 0).to(torch.uint8)


def _inverse(sd):
    return torch.where(sd > 0, 1.0 / torch.where(sd > 0, sd, torch.ones_like(sd)), torch.zeros_like(sd))


def scale_codes(g, gs, cw):
    """g [E, rows, G, 16], gs [E], cw [E, G, 16] or None -> each group's UE4M3 code of least (weighted) squared error
    among fp4q_rows' candidates, [E, rows, G]."""
    ue, e2 = _tables()
    gsb = gs[:, None, None]
    c0 = ue4m3_round(g.abs().amax(-1) / (6.0 * gsb))
    best_err = best = None
    for d in STEPS:
        c = torch.clamp(c0 + d, 0, 126)
        sd = ue[c] * gsb
        q = e2m1_round(g * _inverse(sd)[..., None])
        e2v = (e2[q.long()] * sd[..., None] - g) ** 2
        err = (e2v if cw is None else e2v * cw[:, None]).sum(-1)
        if best_err is None:
            best_err, best = err, c
        else:
            better = err < best_err
            best_err, best = torch.where(better, err, best_err), torch.where(better, c, best)
    return best


def global_scale(w):
    """w [E, rows, K] -> each matrix's FP32 scale amax / (6 x 448) (1 for an all-zero matrix)."""
    amax = w.abs().amax(dim=(1, 2))
    return torch.where(amax > 0, amax / 2688.0, torch.ones_like(amax))


def rows(w, gs, cw=None):
    """fp4q_rows batched: w [E, rows, K], cw [E, K] or None -> (codes [E, rows, K] uint8, scale codes [E, rows, K/16])."""
    e, r, k = w.shape
    g = w.reshape(e, r, k // 16, 16)
    sc = scale_codes(g, gs, None if cw is None else cw.reshape(e, k // 16, 16))
    ue, _ = _tables()
    return e2m1_round(g * _inverse(ue[sc] * gs[:, None, None])[..., None]).reshape(e, r, k), sc


def gptq(w, h, gs, damp=0.01, block=128):
    """fp4q_gptq batched: w [E, rows, K] float32, h [E, K, K] float64 (each matrix's input second moment), gs [E] ->
    (codes [E, rows, K] uint8, scale codes [E, rows, K/16])."""
    ue, e2 = _tables()
    e, r, k = w.shape
    w = w.clone()
    h = h.clone()
    dg0 = torch.diagonal(h, dim1=1, dim2=2)
    dg0[dg0 <= 0] = 1                                       # fp4q_gptq's h[dead, dead] = 1
    h += damp * dg0.mean(-1)[:, None, None] * torch.eye(k, dtype=h.dtype, device=DEV)
    hinv = torch.linalg.cholesky(torch.linalg.inv(h)).mT.to(torch.float32).contiguous()      # upper triangular
    dg = torch.diagonal(h, dim1=1, dim2=2).to(torch.float32)
    del h
    codes = torch.empty((e, r, k), dtype=torch.uint8, device=DEV)
    scales = torch.empty((e, r, k // 16), dtype=torch.long, device=DEV)
    gsb = gs[:, None]
    for i1 in range(0, k, block):
        i2 = min(i1 + block, k)
        w1 = w[:, :, i1:i2].clone()
        e1 = torch.zeros_like(w1)
        hi = hinv[:, i1:i2, i1:i2]
        for i in range(i2 - i1):
            c = i1 + i
            if c % 16 == 0:
                sc = scale_codes(w1[:, :, i:i + 16][:, :, None, :], gs, dg[:, None, c:c + 16])[:, :, 0]
                scales[:, :, c // 16] = sc
                sd = ue[sc] * gsb
                inv = _inverse(sd)
            q = e2m1_round(w1[:, :, i] * inv)
            codes[:, :, c] = q
            err = (w1[:, :, i] - e2[q.long()] * sd) / hi[:, i, i][:, None]
            w1[:, :, i:] -= err[:, :, None] * hi[:, None, i, i:]
            e1[:, :, i] = err
        if i2 < k:
            w[:, :, i2:] -= torch.bmm(e1, hinv[:, i1:i2, i2:])
    return codes, scales


def quantize(w, cw=None, h=None, corr=None):
    """checkpoint.nvfp4_quantize for a batch: w [E, rows, K] float32, cw [E, K] or None, h [E, K, K] or None, or corr
    [K, K] (each matrix's second moment then sqrt(cw) corr sqrt(cw)) -> per matrix (codes U8 [rows, K/2] with value 2i
    in the low nibble, UE4M3 scales U8 [rows, K/16], FP32 scale)."""
    wt = torch.from_numpy(np.ascontiguousarray(w, np.float32)).to(DEV)
    gs = global_scale(wt)
    if corr is not None:
        sq = torch.from_numpy(np.asarray(cw, np.float64)).to(DEV).sqrt()
        h = sq[:, :, None] * torch.from_numpy(np.asarray(corr, np.float64)).to(DEV)[None] * sq[:, None, :]
    elif h is not None:
        h = torch.from_numpy(np.asarray(h)).to(DEV, torch.float64)
    if h is not None:
        codes, sc = gptq(wt, h, gs)
    else:
        codes, sc = rows(wt, gs, None if cw is None else torch.from_numpy(np.asarray(cw, np.float32)).to(DEV))
    del h
    c = codes.cpu().numpy()
    packed = (c[:, :, 0::2] | (c[:, :, 1::2] << 4)).astype(np.uint8)
    sc = sc.to(torch.uint8).cpu().numpy()
    s2 = gs.cpu().numpy().astype(np.float32)
    return [(packed[i], sc[i], s2[i]) for i in range(len(s2))]
