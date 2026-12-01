#!/usr/bin/env python3
"""make_capture_inkling.py TRACES.jsonl OUTDIR [PRE=48] [OTHER=256] - per trace: OUTDIR/NNN.ids (comma list),
NNN.rows (tap rows: up to OTHER random other-think rows + the last PRE think rows), NNN.cat (one cat per listed row:
1 other think, 2 pre-end-of-thinking). Inkling turn = <|message_model|><|content_thinking|>COT<|end_message|>
<|message_model|><|content_text|>ANSWER<|end_message|><|content_model_end_sampling|>. Run with ~/AI/Xolotl/.venv/bin/python."""
import json, os, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3])); sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import strata_tokenizer as ST
from serve import inkling as INK
src, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
PRE = int(sys.argv[3]) if len(sys.argv) > 3 else 48
OTHER = int(sys.argv[4]) if len(sys.argv) > 4 else 256
tdir = Path(os.environ["INKLING_TOKENIZER"])   # the pack tokenizer folder (vocab.json, merges.txt, token_type.json)
vocab = json.loads((tdir / "vocab.json").read_text(encoding="utf-8"))
tokens = [None] * len(vocab)
for t, i in vocab.items(): tokens[i] = t
tcfg = json.loads((tdir / "tokenizer.json").read_text(encoding="utf-8"))
tok = ST.Tokenizer(tokens, (tdir / "merges.txt").read_text(encoding="utf-8").split("\n"),
                   json.loads((tdir / "token_type.json").read_text()), tcfg.get("pre") or "inkling2", tcfg.get("special_ids") or None)
rng = random.Random(11); n = 0; npre = nother = 0
for l in open(src):
    r = json.loads(l)
    if not r["reasoning"].strip() or r["finish"] != "stop": continue
    head = tok.encode(INK.render([{"role": "user", "content": r["q"] + "\n\nPut the final answer in \\boxed{}."}]) + INK.HEADER + INK.THINK, parse_special=True)
    think = tok.encode(r["reasoning"].strip("\n"))
    tail = tok.encode(INK.END + INK.HEADER + INK.TEXT + r["content"].strip() + INK.END + INK.EOS, parse_special=True)
    ids = head + think + tail
    h, T = len(head), len(think)
    pre = list(range(h + max(0, T - PRE), h + T))
    other = list(range(h, h + max(0, T - PRE)))
    other = sorted(rng.sample(other, min(OTHER, len(other))))
    rows = other + pre
    (out / f"{n:03d}.ids").write_text(",".join(map(str, ids)))
    (out / f"{n:03d}.rows").write_text(",".join(map(str, rows)))
    (out / f"{n:03d}.cat").write_text(",".join(["1"] * len(other) + ["2"] * len(pre)))
    n += 1; npre += len(pre); nother += len(other)
print(f"{n} traces, {nother} other-think rows, {npre} pre rows -> {out}")
