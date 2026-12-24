#!/usr/bin/env python3
"""Ranks the drafter's experts by what they are worth on recorded prompts (the sum of their routing weights) and writes the engine's ranking file.
    rank.py --data RECORDS=TEXT [--data ...] --out FILE.prof"""
import argparse, struct
from pathlib import Path
import numpy as np
import torch
import train
from records import marked
from weights import load, Checkpoint, embed_rows, ranking, ROOT
ap = argparse.ArgumentParser(); ap.add_argument("--data", action="append", required=True); ap.add_argument("--out", required=True); ap.add_argument("--gguf", default="/media/Crucial1TB/ds41-1214-mtp/dspark-1214.gguf"); ap.add_argument("--prompts", type=int, default=30, help="of each kind"); a = ap.parse_args()
ck = Checkpoint(str(Path.home() / "v41-work/ds41-ada/rel1214"), "/media/Crucial1TB/models/DeepSeek-V4.1-Flash-1214"); m, kept = load(ck, a.gguf, "cuda", 128, packed=True); worth = {}; kind = None
def wrap(l, st):
    def moe(x):
        score = torch.nn.functional.softplus(torch.nn.functional.linear(x.float(), st.router)).sqrt(); i = (score + st.router_bias).topk(3, -1)[1]; w = score.gather(1, i); w = w / w.sum(-1, keepdim=True)
        worth.setdefault(kind, torch.zeros(3, 128, device="cuda"))[l].index_add_(0, i.view(-1), w.view(-1)); return old[l](x)
    return moe
old = [st.moe for st in m.stage]
for l, st in enumerate(m.stage): st.moe = wrap(l, st)
with torch.no_grad():
    for d in a.data:
        rec, text = d.rsplit("=", 1); z = np.load(text + "/train.npz"); names = z["kind"] if "kind" in z else None
        by = {}
        from records import piece_kinds
        k = piece_kinds(text + "/train.npz")
        for p in marked(rec, text + "/train.npz")[0]: by.setdefault(k.get(p.key, "agent"), []).append(p)
        for kind, ps in by.items():
            data = train.Data(ps[:: max(1, len(ps) // a.prompts)][:a.prompts], lambda t: embed_rows(ck, t), "cuda")
            for i, at in enumerate(data.at): at = at[::24]; [train.run(m, data, i, at[j:j + 96], 1.0) for j in range(0, len(at), 96)]
total = sum(w / w.sum(1, keepdim=True) for w in worth.values()).cpu().numpy(); ids = np.array(kept); old_rank = ranking(); out = []
for l in range(3):
    order = [int(ids[l][i]) for i in np.argsort(-total[l], kind="stable")]; out.append(order); at = {int(e): total[l][i] / total[l].sum() for i, e in enumerate(ids[l])}
    print(f"stage {l}: worth in the first 16 / 32 / 48 / 64: general ranking", " / ".join(f"{sum(at[e] for e in old_rank[l][:n]):.0%}" for n in (16, 32, 48, 64)), "| this one", " / ".join(f"{sum(at[e] for e in order[:n]):.0%}" for n in (16, 32, 48, 64)), "| same in 32:", len(set(order[:32]) & set(old_rank[l][:32])))
src = open(ROOT / "src/ada/data/profiles/deepseek41-dspark-3x128.prof", "rb").read(); h = bytearray(src[:20]); struct.pack_into("<I", h, 16, 3 * 128); pairs = [(l, out[l][i]) for i in range(128) for l in range(3)]
open(a.out, "wb").write(bytes(h) + struct.pack(f"<{2 * len(pairs)}H", *[x for p in pairs for x in p])); print("written", a.out)
