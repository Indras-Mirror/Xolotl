#!/usr/bin/env python3
"""Is an expert-aware drafter worth it? From recorded prompts: what each further guess of a window needs beyond the rows before it (experts no card
holds, experts on the drive), how much that differs between guesses, how well the drafter's own input foretells it, and the speed a drafter that knew it
would gain by checking fewer or more guesses. No model runs: numbers only.

    cold.py --rec DIR --text FILE.npz [--card-hit 0.82] [--drive 4520] [--pass-ms 60] [--row-ms 8]"""
import argparse, struct
from pathlib import Path
import numpy as np
from records import marked, anchors
ROOT = Path(__file__).resolve().parents[2]


def places(p, hit, drive, counts):
    """[layer, expert] -> 0 on a card, 1 in RAM, 2 on the drive: the engine places by this ranking; the cards' part is set by the hit rate it reports."""
    b = open(p, "rb").read(); _, nl, ne, _, n = struct.unpack_from("<5I", b); a = np.frombuffer(b, "<u2", 2 * n, 20).reshape(-1, 2).astype(int); seen = np.zeros((nl, ne), bool); seen[a[:, 0], a[:, 1]] = True
    a = np.concatenate([a, np.argwhere(~seen)]); c = counts[a[:, 0], a[:, 1]]; k = int(np.searchsorted(c.cumsum() / c.sum(), hit)); w = np.ones((nl, ne), np.int8); w[a[:k, 0], a[:k, 1]] = 0; w[a[len(a) - drive:, 0], a[len(a) - drive:, 1]] = 2; return w, k


def new_needs(e, w, at, rows):
    """e [layers, T, k]; -> [anchors, rows, 2]: experts in RAM / on the drive that row needs and no row before it in the window did."""
    L = np.arange(e.shape[0])[:, None]; out = np.zeros((len(at), rows, 2), np.int32)
    for i, p in enumerate(at):
        seen = np.zeros(w.shape, bool)
        for r in range(rows): ids = e[:, p + r]; new = ~seen[L, ids]; pl = w[L, ids]; out[i, r] = (new & (pl == 1)).sum(), (new & (pl == 2)).sum(); seen[L, ids] = True
    return out


def best(cost, q, base):
    """Tokens per ms when the number of guesses is the best one for `cost` [n, rows] as given; q [rows] the chance that guess is kept if those before it were."""
    tok = 1 + np.concatenate([[0], np.cumprod(q)]).cumsum(); ms = base + np.concatenate([np.zeros((len(cost), 1)), cost.cumsum(1)], 1); return tok, ms


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A = ap.add_argument; A("--rec", required=True); A("--text", required=True); A("--card-hit", type=float, default=0.82); A("--drive", type=int, default=4520)
    A("--pass-ms", type=float, default=60); A("--row-ms", type=float, default=8); A("--prompts", type=int, default=12); A("--step", type=int, default=9); a = ap.parse_args(); ps, _ = marked(a.rec, a.text); ps = ps[:a.prompts]; counts = np.zeros((40, 384))
    ex = [p.experts() for p in ps]
    for e in ex:
        for l in range(40): counts[l] += np.bincount(e[l].ravel(), minlength=384)
    w, k = places(ROOT / "src/ada/data/profiles/deepseek41-40x384.prof", a.card_hit, a.drive, counts); print(f"{len(ps)} prompts; the cards hold the first {k} experts for a hit rate of {a.card_hit:.0%}; {counts[w == 2].sum() / counts.sum():.2%} of picks are on the drive")
    need, feat, who = [], [], []
    for i, (p, e) in enumerate(zip(ps, ex)):
        at = anchors(p)[::a.step]; need.append(new_needs(e, w, at, 6)); s = p.state(2)[at - 1]; feat.append((s.astype(np.uint32) << 16).view(np.float32)); who += [i] * len(at)
    n = np.concatenate(need).astype(float); x = np.concatenate(feat); who = np.array(who); print("new experts from RAM, the known token then each guess: mean", n[..., 0].mean(0).round(1), "spread", n[..., 0].std(0).round(1)); print("new experts from the drive: mean", n[..., 1].mean(0).round(2), "spread", n[..., 1].std(0).round(2))
    y = n[:, 1:, 0].sum(1); x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9); tr = who % 3 != 0; mu, ym = x[tr].mean(0), y[tr].mean(); K = (x[tr] - mu) @ (x[tr] - mu).T
    for lam in (1e-3, 1e-2, 1e-1): pr = (x[~tr] - mu) @ (x[tr] - mu).T @ np.linalg.solve(K + lam * np.trace(K) / len(K) * np.eye(len(K)), y[tr] - ym) + ym; print(f"foretold from the drafter's input (unseen prompts, ridge {lam}): R2 {1 - ((y[~tr] - pr) ** 2).sum() / ((y[~tr] - y[~tr].mean()) ** 2).sum():.3f}")
    rng = np.random.default_rng(0); cost = n[:, 1:, 0] + 4 * n[:, 1:, 1]; cost = cost / cost.mean() * a.row_ms          # a drive expert counted as four from RAM
    for name, q in (("code", [.86, .84, .76, .64, .69]), ("prose", [.62, .55, .5, .5, .5])):
        q = np.clip(np.array(q) + rng.normal(0, 0.2, (len(cost), 5)), 0.02, 0.98); tok = 1 + np.concatenate([np.zeros((len(q), 1)), np.cumprod(q, 1).cumsum(1)], 1); real = a.pass_ms + np.concatenate([np.zeros((len(cost), 1)), cost.cumsum(1)], 1); mean = a.pass_ms + a.row_ms * np.arange(6)
        def rate(ms):
            r = 0.05
            for _ in range(20): t = (tok - r * ms).argmax(1); i = np.arange(len(t)); r = tok[i, t].sum() / real[i, t].sum()   # the best stopping rule for the long run
            return r
        now, known = rate(np.broadcast_to(mean, real.shape)), rate(real); print(f"{name}: the number of guesses chosen by confidence {1000 * now:.1f} tok/s; with each guess's true cost known {1000 * known:.1f} tok/s ({known / now - 1:+.1%}: the ceiling)")


if __name__ == "__main__": main()
