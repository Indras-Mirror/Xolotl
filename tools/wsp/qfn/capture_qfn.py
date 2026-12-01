#!/usr/bin/env python3
"""capture_qfn.py TRACES.jsonl OUT.npz [K=6] - QFN (strata, qwen4exp, 48 layers, hc 4, n_embd 2560) residual capture
for the WSP cc direction. K traces per strata run as one multi-turn chat (a model load per run, not per trace);
strata --dump-layers writes R after every layer per position ((48+1) x 4 x 2560 f32 = 2 MB) into a FIFO that this
script reduces on the fly: per layer, the mean over the 4 streams, summed over cat 1 (other think) and cat 2 (last
48 think tokens before </think>). Run with ~/AI/Xolotl/.venv/bin/python (strata_tokenizer). Restartable."""
import json, os, subprocess, sys, time, threading
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import strata_tokenizer as ST
src, out = sys.argv[1], sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 6
PRE, L, HC, E = 48, 48, 4, 2560
cfg = json.load(open(os.environ["WSP_QFN_CONFIG"]))   # the serve config of the QFN pack (its "args" give --pack/--native/...)
A = cfg["args"]; arg = lambda k: A[A.index(k) + 1]
exe = os.environ.get("WSP_STRATA", "build/strata")   # a strata built from this tree (STRATA_WSP_CAPTURE)
base = [exe, "--pack", arg("--pack"), "--native", arg("--native"), "--ple-gguf", arg("--ple-gguf"), "--ple-io", "direct",
        "--expert-profile", arg("--expert-profile"), "--expert-cache", "auto", "--kv", "int8", "--gpu", "1", "--max-new", "1", "--max-context", "131072", "--spec", "4", "--prefill", "256"]
env = dict(os.environ, **cfg.get("env", {}))
tdir = Path(arg("--pack")) / "tokenizer"
vocab = json.loads((tdir / "vocab.json").read_text(encoding="utf-8"))
toks = [None] * len(vocab)
for t, i in vocab.items(): toks[i] = t
try: tcfg = json.loads((tdir / "tokenizer.json").read_text(encoding="utf-8"))
except Exception: tcfg = {}
tok = ST.Tokenizer(toks, (tdir / "merges.txt").read_text(encoding="utf-8").split("\n"),
                   json.loads((tdir / "token_type.json").read_text()), tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)
rs = [json.loads(l) for l in open(src)]
rs = [r for r in rs if r["finish"] == "stop" and r["reasoning"].strip()]
groups = [rs[i:i + K] for i in range(0, len(rs), K)]
part = out.replace(".npz", ".partial.npz")
s1 = np.zeros((L + 1, E)); s2 = np.zeros((L + 1, E)); n1 = n2 = 0; done = 0
if os.path.exists(part):
    z = np.load(part); s1, s2, n1, n2, done = z["s1"], z["s2"], int(z["n1"]), int(z["n2"]), int(z["done"])
wd = Path(out).parent / "cap-tmp"; wd.mkdir(exist_ok=True)
for gi, g in enumerate(groups):
    if gi < done: continue
    ids, cats = [], []
    for r in g:
        head = tok.encode("<|im_start|>user\n" + r["q"] + "\n\nPut the final answer in \\boxed{}.<|im_end|>\n<|im_start|>assistant\n<think>\n", parse_special=True)
        th = tok.encode(r["reasoning"].strip("\n"))
        tail = tok.encode("\n</think>\n\n" + r["content"].strip() + "<|im_end|>\n", parse_special=True)
        c = [0] * len(head) + [1] * len(th) + [0] * len(tail)
        for k in range(max(0, len(th) - PRE), len(th)): c[len(head) + k] = 2
        ids += head + th + tail; cats += c
    (wd / "ids.txt").write_text(",".join(map(str, ids)))
    (wd / "cats.txt").write_text(",".join(map(str, cats)))
    binf = wd / "wsp.bin"
    if binf.exists(): binf.unlink()
    t0 = time.time()
    e2 = dict(env, STRATA_WSP_CAPTURE=str(binf), STRATA_WSP_CATS=str(wd / "cats.txt"))
    rc = subprocess.run(base + ["--tokens-file", str(wd / "ids.txt")], env=e2, stdout=open(wd / "strata.out", "w"),
                        stderr=subprocess.STDOUT, cwd=cfg.get("cwd")).returncode
    if rc != 0 or not binf.exists():
        print(f"group {gi}: strata rc {rc}; tail:\n" + (wd / "strata.out").read_text()[-1500:], flush=True); sys.exit(1)
    with open(binf, "rb") as f:
        Ly, Ee, a1, a2 = np.frombuffer(f.read(32), np.int64)
        x1 = np.frombuffer(f.read(Ly * Ee * 8), np.float64).reshape(Ly, Ee)
        x2 = np.frombuffer(f.read(Ly * Ee * 8), np.float64).reshape(Ly, Ee)
    want1, want2 = cats.count(1), cats.count(2)
    if (a1, a2) != (want1, want2): print(f"group {gi}: WARNING rows {a1}/{want1} think, {a2}/{want2} pre", flush=True)
    s1[1:] += x1; s2[1:] += x2; n1 += int(a1); n2 += int(a2)   # index l+1 = after layer l (the fit's convention)
    np.savez(part, s1=s1, s2=s2, n1=n1, n2=n2, done=gi + 1)
    print(f"group {gi}: {len(g)} traces, {len(ids)} positions in {time.time()-t0:.0f}s (n1 {n1}, n2 {n2})", flush=True)
np.savez(out, s1=s1, s2=s2, n1=n1, n2=n2)
print("wrote", out)
