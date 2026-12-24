#!/usr/bin/env python3
"""More text for the drafter, from .jsonl files with a `text` field: chat transcripts (only what the assistant wrote counts) and plain prose (all of it
counts). Same output as build_text.py, plus `kind`. No text is printed.

    build_more.py --out DIR --tokenizer FILE --set code:300000:ocr.jsonl --set prose:200000:gutenberg.jsonl,pile.jsonl ..."""
import argparse, json, os, random, sys
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A = ap.add_argument; A("--out", required=True); A("--tokenizer", required=True); A("--set", action="append", required=True)
A("--length", type=int, default=4096); A("--test", type=int, default=16000, help="held-out tokens of each kind"); A("--per-text", type=int, default=2); a = ap.parse_args()
from tokenizers import Tokenizer
tok = Tokenizer.from_file(a.tokenizer); bos = tok.encode("a").ids[0] if len(tok.encode("a").ids) > 1 else tok.token_to_id("<｜begin▁of▁sentence｜>"); begin, end = tok.token_to_id("<｜Assistant｜>"), tok.token_to_id("<｜end▁of▁sentence｜>"); assert None not in (bos, begin, end)
sets = {k: dict(tokens=[], loss=[], start=[], n=0, kind=[]) for k in ("train", "test")}; rng = random.Random(11)
def lines(path, n):
    """n random lines of a big file without reading all of it."""
    size = os.path.getsize(path); f = open(path, "rb"); seen = set()
    for _ in range(n * 4):
        f.seek(rng.randrange(size)); f.readline(); at = f.tell(); l = f.readline()
        if l and at not in seen and len(l) < 4_000_000: seen.add(at); yield l
for spec in a.set:
    kind, want, files = spec.split(":", 2); files = files.split(","); want = int(want); got = dict(train=0, test=0); goal = dict(train=want, test=a.test); its = [lines(f, 4000) for f in files]; i = 0; texts = 0
    while its and got["train"] < goal["train"]:
        it = its[i % len(its)]; i += 1
        try: j = json.loads(next(it))
        except StopIteration: its.remove(it); continue
        except ValueError: continue
        name = "test" if got["test"] < goal["test"] else "train"; ids = np.array(tok.encode(j.get("text") or "", add_special_tokens=False).ids, np.int32)     # whole texts are held out, the first ones
        if len(ids) < 1024: continue
        loss = np.ones(len(ids), np.uint8)
        if (ids == begin).any(): loss = np.zeros(len(ids), np.uint8); d = np.zeros(len(ids) + 1, np.int32); d[1:][ids == begin] = 1; d[1:][ids == end] = -1; on = 0; idx = np.nonzero((ids == begin) | (ids == end))[0]; b = np.append(idx, len(ids) - 1); [loss.__setitem__(slice(p + 1, q + 1), 1) for p, q in zip(b[:-1], b[1:]) if ids[p] == begin]
        if ids[0] == bos: ids, loss = ids[1:], loss[1:]
        starts = list(range(0, max(1, len(ids) - 1024), a.length - 1)); rng.shuffle(starts); used = 0
        for s0 in starts:
            p, m = ids[s0:s0 + a.length - 1], loss[s0:s0 + a.length - 1]
            if len(p) < 1024 or m.mean() < 0.25 or used >= a.per_text: continue
            s = sets[name]; s["start"].append(s["n"]); s["tokens"].append(np.append(bos, p).astype(np.int32)); s["loss"].append(np.append(0, m).astype(np.uint8)); s["n"] += len(p) + 1; s["kind"].append(kind); got[name] += len(p) + 1; used += 1
        texts += 1
    print(kind, got, "tokens from", texts, "texts", flush=True)
os.makedirs(a.out, exist_ok=True)
for k, s in sets.items(): np.savez(f"{a.out}/{k}.npz", tokens=np.concatenate(s["tokens"]), loss=np.concatenate(s["loss"]), start=np.array(s["start"], np.int64), kind=np.array(s["kind"])); print(f"{k}: {s['n']:,} tokens, {len(s['start'])} pieces, {np.concatenate(s['loss']).mean():.0%} counts")
