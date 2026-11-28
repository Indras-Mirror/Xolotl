#!/usr/bin/env python3
"""xol-nomic CLI vs the f32 reference: cos per text. Usage: cmp_cli.py MODEL_DIR XOL_NOMIC GGUF WTYPE texts.jsonl [N] [THREADS]"""
import json, subprocess, sys, time, torch
sys.path.insert(0, __import__('os').path.dirname(__file__))
from nomic_ref import NomicRef
d, exe, gguf, wtype, tf = sys.argv[1:6]
n = int(sys.argv[6]) if len(sys.argv) > 6 else 10**9
th = sys.argv[7] if len(sys.argv) > 7 else '2'
texts = [json.loads(l)['text'] for l in open(tf)]
texts = (texts[:n // 2] + texts[150:150 + n // 2]) if n < len(texts) else texts
t0 = time.time()
out = subprocess.run([exe, 'embed', '-m', gguf, '--wtype', wtype, '-t', th] + texts, capture_output=True, text=True)
if out.returncode: print(out.stderr); sys.exit(1)
dt = time.time() - t0
vecs = [json.loads(l) for l in out.stdout.splitlines()]
torch.set_num_threads(2)
ref = NomicRef(d).embed(texts)
c = (torch.tensor(vecs) * ref).sum(-1).sort().values
print(f'{wtype:22s} n={len(c)} cos mean {c.mean():.6f} p1 {c[len(c)//100]:.6f} min {c[0]:.6f}  (cli {dt:.1f}s incl load)')
