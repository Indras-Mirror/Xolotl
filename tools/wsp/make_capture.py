#!/usr/bin/env python3
"""make_capture.py TRACES.jsonl TOKDIR OUT.txt [PRE=48] - tokenises traces into `id:cat` lines for xolotl-dense --wsp-capture.
cat 1 = think token, 2 = one of the last PRE think tokens before </think> (closed traces only), 0 = prompt/answer.
Run with ~/AI/Xolotl/.venv/bin/python (strata_tokenizer)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import strata_tokenizer as ST
src, tdir, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
PRE = int(sys.argv[4]) if len(sys.argv) > 4 else 48
vocab = json.loads((tdir / "vocab.json").read_text(encoding="utf-8"))
tokens = [None] * len(vocab)
for t, i in vocab.items(): tokens[i] = t
merges = (tdir / "merges.txt").read_text(encoding="utf-8").split("\n")
types = json.loads((tdir / "token_type.json").read_text())
try: tcfg = json.loads((tdir / "tokenizer.json").read_text(encoding="utf-8"))
except Exception: tcfg = {}
tok = ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)
n_tr = n_closed = n_think = n_pre = 0
with open(out, "w") as f:
    for l in open(src):
        r = json.loads(l)
        if not r["reasoning"].strip(): continue
        head = tok.encode("<|im_start|>user\n" + r["q"] + "\n\nPut the final answer in \\boxed{}.<|im_end|>\n<|im_start|>assistant\n<think>\n", parse_special=True)
        think = tok.encode(r["reasoning"].strip("\n"))
        closed = r["finish"] == "stop"
        tail = tok.encode("\n</think>\n\n" + r["content"].strip() + "<|im_end|>", parse_special=True) if closed else []
        cats = [0] * len(head) + [1] * len(think) + [0] * len(tail)
        if closed:
            for k in range(max(0, len(think) - PRE), len(think)): cats[len(head) + k] = 2
            n_closed += 1; n_pre += min(PRE, len(think))
        n_tr += 1; n_think += len(think)
        ids = head + think + tail
        f.write(" ".join(f"{a}:{c}" for a, c in zip(ids, cats)) + "\n")
print(f"{n_tr} traces ({n_closed} closed), {n_think} think tokens, {n_pre} pre-</think> tokens -> {out}")
