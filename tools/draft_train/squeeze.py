#!/usr/bin/env python3
"""The routed experts of a drafter at about 2 bits: EXL3 (ExLlamaV3's quantizer, mul1 codebook), each matrix fitted to the inputs its expert sees on
recorded prompts. Needs exllamav3 on PYTHONPATH.

    squeeze.py --data RECORDS=TEXTDIR [--data ...] --keep 96,64,32 --ranking FILE [--bits 2] [--start TRAINED.pt] [--stages 0] --out FILE.x3
    squeeze.py --join OUT.x3 FILE.x3 FILE.x3 ...

FILE.x3 (torch): kept [stage][experts], bits, blobs [stage] uint8 [experts, bytes] as the engine reads them (gate, up, down, then the six sign-and-scale
vectors); train.py --experts takes it."""
import argparse, sys, time
from pathlib import Path
import numpy as np
import torch
from records import marked
from train import Data
from dspark import mxfp4
from x3 import decoded

NAMES = ("w1", "w3", "w2")     # gate, up, down


class Seen:
    """Up to `cap` inputs of every expert, with the weight its output had; and how often it was used."""
    def __init__(self, experts, dim, cap): self.x = [[] for _ in range(experts)]; self.w = [[] for _ in range(experts)]; self.have = [0] * experts; self.used = [0] * experts; self.cap = cap
    def add(self, x, idx, w):
        for e in idx.unique().tolist():
            r, k = torch.where(idx == e); self.used[e] += len(r); take = min(len(r), self.cap - self.have[e])
            if take > 0: self.x[e].append(x[r[:take]].to(torch.bfloat16).cpu()); self.w[e].append(w[r[:take], k[:take]].float().cpu()); self.have[e] += take


def watch(stage, seen):
    """The stage's own forward, its experts' inputs kept on the way."""
    import torch.nn.functional as F
    whole = stage.moe
    def moe(x):
        s = stage.s; score = F.softplus(F.linear(x.float(), stage.router)).sqrt(); idx = (score + stage.router_bias).topk(s.used, -1)[1]; w = score.gather(1, idx); seen.add(x, idx, w / (w.sum(-1, keepdim=True) + 1e-20) * s.scale); return whole(x)
    stage.moe = moe


def blob(parts):
    """[(suh, svh, trellis [in / 16, out / 16, words])] of gate, up, down -> the engine's bytes: the trellises output-major, then the vectors."""
    n = lambda t, k: t.detach().cpu().contiguous().numpy().astype(k); return np.frombuffer(b"".join([np.ascontiguousarray(n(t, "<i2").transpose(1, 0, 2)).tobytes() for _, _, t in parts] + [n(v, "<f2").tobytes() for su, sv, _ in parts for v in (su, sv)]), np.uint8)


def second(x, w, whole, share=0.05):
    """The inputs' second moment, weighted by what the output counts, with a little of the whole stage's: a rare expert has seen too few."""
    v = x.float() * w[:, None]; h = v.T @ v / len(v); return h if whole is None else h * (1 - share) + whole * (share * h.diagonal().mean() / whole.diagonal().mean())


def join(out, *files):
    """Files with some stages each -> one with all."""
    parts = [torch.load(f, map_location="cpu") for f in files]; first = parts[0]
    if any((p["kept"], p["bits"]) != (first["kept"], first["bits"]) for p in parts): raise SystemExit("the files are not of one choice of experts and bits")
    n = len(first["kept"]); blobs = [next((p["blobs"][l] for p in parts if l < len(p["blobs"]) and p["blobs"][l] is not None), None) for l in range(n)]
    if any(b is None or len(b) != len(k) for b, k in zip(blobs, first["kept"])): raise SystemExit("a stage is missing")
    torch.save(dict(kept=first["kept"], bits=first["bits"], blobs=blobs), out); print(f"{sum(b.numel() for b in blobs) / 2 ** 30:.2f} GiB, experts a stage {[len(b) for b in blobs]}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--join": return join(*sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A = ap.add_argument
    A("--data", action="append", required=True); A("--keep", default="96,64,32"); A("--ranking"); A("--bits", type=float, default=2.0); A("--start"); A("--out", required=True); A("--batches", type=int, default=500); A("--batch", type=int, default=128); A("--cap", type=int, default=6144); A("--device", default="cuda"); A("--stages", type=lambda s: [int(x) for x in s.split(",")], default=[0, 1, 2], help="only these: a card each; --join puts the files together")
    A("--checkpoint", action="append"); A("--gguf", default="/media/Crucial1TB/ds41-1214-mtp/dspark-1214.gguf"); a = ap.parse_args()
    from weights import load, Checkpoint, embed_rows
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3_batch
    dev = torch.device(a.device if ":" in a.device else a.device + ":0"); ck = Checkpoint(*(a.checkpoint or [str(Path.home() / "v41-work/ds41-ada/rel1214"), "/media/Crucial1TB/models/DeepSeek-V4.1-Flash-1214"]))
    m, kept = load(ck, a.gguf, a.device, [int(k) for k in a.keep.split(",")], packed=True, rank=a.ranking)
    if a.start: m.load_state_dict(torch.load(a.start, map_location=a.device)["model"], strict=False)
    sets = [d.rsplit("=", 1) for d in a.data]; d = Data([p for rec, text in sets for p in marked(rec, text + "/train.npz")[0]], lambda t: embed_rows(ck, t), a.device); rng = np.random.default_rng(3); t0 = time.time()
    seen = [Seen(len(k), m.s.dim, a.cap) for k in kept]
    for st, s in zip(m.stage, seen): watch(st, s)
    with torch.no_grad():
        for j, i in enumerate(rng.permutation(np.resize(np.arange(len(d.at)), a.batches))):
            x, _, _ = d.batch(i, np.sort(rng.choice(d.at[i], min(a.batch, len(d.at[i])), replace=False))); m(**x)
    print(f"{time.time() - t0:.0f} s, inputs an expert:", " | ".join(f"least {min(s.used)}, middle {int(np.median(s.used))}, most {max(s.used)}" for s in seen), flush=True)
    raw = [{n: getattr(st, n).cpu() for n in NAMES} for st in m.stage]; expert = type(m.stage[0]).expert; shape = m.s; d.held.clear(); del m, d; torch.cuda.empty_cache(); out = []; K = int(a.bits) if a.bits == int(a.bits) else a.bits

    for l, s in enumerate(seen):
        if l not in a.stages: out.append(None); continue
        blobs, errs = [], []; every = torch.cat([v[0][:32] for v in s.x if v]).to(dev).float(); whole = every.T @ every / len(every)
        for e in range(len(kept[l])):
            w1, w3, w2 = (mxfp4(raw[l][n][e].to(dev), *((shape.dim, shape.ff) if n == "w2" else (shape.ff, shape.dim))).float() for n in NAMES)
            x, w = (torch.cat(s.x[e]).to(dev).float(), torch.cat(s.w[e]).to(dev)) if s.x[e] else (every, torch.ones(len(every), device=dev)); mid = lambda g, u: torch.nn.functional.silu((x @ g.T).clamp(max=shape.limit)) * (x @ u.T).clamp(-shape.limit, shape.limit); h = mid(w1, w3)
            args = lambda k: dict(K=K, devices=[str(dev)], seed=1000 * l + e, sigma_reg=0.025, scaled_hessian=True, mul1=True, apply_out_scales=None); data = lambda H: dict(H=H, count=1, packed=False, finalized=False, q_fallback=False, device=dev)
            gu = data(second(x, w, whole)); r = quantize_exl3_batch([w1.T.contiguous(), w3.T.contiguous()], [gu, gu], [args(0), args(1)]); hh = second(h, w, None); r += quantize_exl3_batch([w2.T.contiguous()], [data(hh + torch.eye(len(hh), device=dev) * hh.diagonal().mean() * 0.01)], [args(2)])
            parts = [(t["suh"], t["svh"], t["trellis"]) for _, t in r]; blobs.append(torch.from_numpy(blob(parts).copy())); q1, q3, q2 = (decoded(blobs[-1], K, dev)); y = (h @ w2.T) * w[:, None]; z = (mid(q1, q3) @ q2.T) * w[:, None]
            errs.append(((y - z).square().sum() / y.square().sum()).sqrt().item())
            if e % 8 == 7 or e + 1 == len(kept[l]): print(f"{time.time() - t0:.0f} s, stage {l}, {e + 1} of {len(kept[l])}: error of an expert's output, middle {np.median(errs):.3f}, most {max(errs):.3f}", flush=True)
        out.append(torch.stack(blobs)); torch.save(dict(kept=kept, bits=a.bits, blobs=out, error=errs), a.out)
    print(f"{sum(b.numel() for b in out if b is not None) / 2 ** 30:.2f} GiB, {time.time() - t0:.0f} s")


if __name__ == "__main__": main()
