#!/usr/bin/env python3
"""How a drafter with all its experts uses them: the share of picks among the N most routed ones, and how many distinct others a pass needs (what would have
to come from RAM if only N stayed on the card).    picks.py --data RECORDS=TEXT [--data ...]"""
import argparse
from pathlib import Path
import numpy as np
import torch
import train
from records import marked, anchors, piece_kinds
from weights import load, Checkpoint, embed_rows, ranking

ap = argparse.ArgumentParser(); ap.add_argument("--data", action="append", required=True); ap.add_argument("--gguf", default="/media/Crucial1TB/ds41-1214-mtp/dspark-1214.gguf"); ap.add_argument("--start"); a = ap.parse_args()
ck = Checkpoint(str(Path.home() / "v41-work/ds41-ada/rel1214"), "/media/Crucial1TB/models/DeepSeek-V4.1-Flash-1214"); m, kept = load(ck, a.gguf, "cuda", 128, packed=True); rank = [np.argsort(r) for r in ranking()]   # expert -> its place in the ranking
if a.start: m.load_state_dict(torch.load(a.start, map_location="cuda")["model"], strict=False)
tests = {}
for d in a.data:
    rec, text = d.rsplit("=", 1); kinds = piece_kinds(text + "/test.npz")
    for p in marked(rec, text + "/test.npz")[0]: tests.setdefault(kinds.get(p.key, "agent"), []).append(p)
seen = []
for l, st in enumerate(m.stage):
    def wrap(st=st, l=l, old=st.moe):
        def moe(x): y, i = old(x); seen.append((l, i.view(-1, 5, 3).cpu().numpy())); return y, i
        return moe
    st.moe = wrap()
print("untrained" if not a.start else a.start)


def misses(p, slots, moving):
    """p [passes, 5, 3] places in one stage, in the order of the text: (distinct, picks) a pass that are not on the card. `moving`: an expert a pass had to fetch
    takes the slot of the one unused for longest."""
    held = {e: -1 for e in range(slots)}; n = m = 0
    for t, row in enumerate(p):
        need = set(row.ravel().tolist()); gone = [e for e in need if e not in held]; n += len(gone); m += int(np.isin(row, gone).sum())
        if moving:
            for e in need & held.keys(): held[e] = t
            for e in gone: del held[min(held, key=held.get)]; held[e] = t
    return n, m


for k, ps in tests.items():
    d = train.Data(ps, lambda t: embed_rows(ck, t), "cuda"); r = train.measure(m, d, 0.95, most=1500); seen.clear(); tot = {}; passes = 0; share = []
    with torch.no_grad():
        for i, at in enumerate(d.at):          # a pass every four tokens, as in a reply
            seen.clear(); at = at[::4]; passes += len(at)
            for j in range(0, len(at), 96): train.run(m, d, i, at[j:j + 96], 0.95)
            for l in range(3):
                p = np.concatenate([rank[l][x] for s, x in seen if s == l]); share.append([(p < n).mean() for n in (16, 32, 64)])
                for c in (16, 24, 32, 48, 64):
                    for mv in (0, 1): t = tot.setdefault((c, mv), [0, 0]); a_, b_ = misses(p, c, mv); t[0] += a_; t[1] += b_
    print(k, r["tokens_a_pass"], "| share of picks in the top 16 / 32 / 64:", " / ".join(f"{x:.0%}" for x in np.mean(share, 0)), "| fetched a pass (experts, picks):", " | ".join(f"{c} {'moving' if mv else 'fixed'} {x / passes:.1f}, {y / passes:.1f}" for (c, mv), (x, y) in tot.items()), flush=True)
