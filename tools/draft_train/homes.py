#!/usr/bin/env python3
"""Which of the main model's experts should live on the cards: the share of look-ups on held-out prompts that find their expert there, for the engine's
ranking and for one made from recorded prompts; with the places fixed, and with experts moving in as they are used (as the engine does).
    homes.py --data RECORDS=TEXT [--data ...] [--cards 24,24] [--ram 249] [--out FILE.prof]"""
import argparse, struct
import numpy as np
from records import marked, piece_kinds
from weights import ROOT

L, E = 40, 384; BUILT = ROOT / f"src/ada/data/profiles/deepseek41-{L}x{E}.prof"


def ranked(path):
    b = open(path, "rb").read(); n = struct.unpack_from("<5I", b)[4]; p = np.frombuffer(b, "<u2", 2 * n, 20).reshape(-1, 2); out = []
    for l in range(L): r = p[p[:, 0] == l, 1].tolist(); out.append(r + [e for e in range(E) if e not in set(r)])
    return np.array(out)


def moving(ids, order, slots, again=2):
    """ids [T, k] of one layer: the share found among `slots` places that start as order[:slots]; an expert used `again` times lately takes the place unused for longest."""
    held = {int(e): -1 for e in order[:slots]}; uses = np.zeros(E, np.int32); hit = 0
    for t, row in enumerate(ids):
        if t % 256 == 255: uses >>= 1
        for e in row.tolist():
            if e in held: hit += 1; held[e] = t; continue
            uses[e] += 1
            if uses[e] >= again: del held[min(held, key=held.get)]; held[e] = t; uses[e] = 0
    return hit / ids.size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A = ap.add_argument; A("--data", action="append", required=True); A("--cards", default="24,24"); A("--ram", type=int, default=249); A("--out"); a = ap.parse_args()
    count, tests = {}, {}
    for d in a.data:
        rec, text = d.rsplit("=", 1)
        for part in ("train", "test"):
            kinds = piece_kinds(f"{text}/{part}.npz")
            for p in marked(rec, f"{text}/{part}.npz")[0]:
                x = p.experts(); x = x[:, p.loss > 0]; k = kinds.get(p.key, "his" if text.rstrip("/").endswith("text") else "agent")      # what the model wrote
                if part == "test": tests.setdefault(k, []).append(np.asarray(x)); continue
                c = count.setdefault(k, np.zeros((L, E))); np.add.at(c, (np.arange(L)[:, None, None], x), 1)
    print("recorded, tokens the model wrote:", {k: int(c[0].sum() / 6) for k, c in count.items()}, "| held out:", {k: sum(x.shape[1] for x in v) for k, v in tests.items()})
    mix = sum(c / c.sum(1, keepdims=True) for c in count.values()); own = np.argsort(-mix, 1, kind="stable"); base = ranked(BUILT); cards = [int(x) for x in a.cards.split(",")]; ends = [("main card", cards[0]), ("both cards", sum(cards)), ("cards + RAM", sum(cards) + a.ram)]
    print("the same experts in the first", sum(cards), "of a layer:", f"{np.mean([len(set(base[l][:sum(cards)]) & set(own[l][:sum(cards)])) for l in range(L)]) / sum(cards):.0%}")
    for k, xs in tests.items():
        for name, order in (("engine's ranking", base), ("from recordings", own)):
            place = np.argsort(order, 1); f = [np.mean([(place[l][x[l]] < n).mean() for x in xs for l in range(L)]) for _, n in ends]; ls = range(0, L, 5)
            mv = [np.mean([moving(x[l][:1500], order[l], n) for x in xs[:6] for l in ls]) for n in (cards[0], sum(cards))]
            print(f"{k:6} {name:17} fixed:", ", ".join(f"{t} {v:.1%}" for (t, _), v in zip(ends, f)), "| moving: main card", f"{mv[0]:.1%}, both cards {mv[1]:.1%}", flush=True)
    if a.out:
        h = bytearray(open(BUILT, "rb").read(20)); n = L * E; struct.pack_into("<I", h, 16, n); open(a.out, "wb").write(bytes(h) + struct.pack(f"<{2 * n}H", *[int(v) for r in range(E) for l in range(L) for v in (l, own[l][r])])); assert np.array_equal(ranked(a.out), own); print("written", a.out)


if __name__ == "__main__": main()
