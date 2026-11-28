#!/usr/bin/env python3
"""Per-tensor sensitivity: quantise ONE tensor kind (or one layer) to Q8_0 (activations f32), cos vs f32 ref."""
import json, sys, torch
sys.path.insert(0, '.')
from nomic_ref import NomicRef
from quant_study import q_block
torch.set_num_threads(2)
d, tf, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
texts = [json.loads(l)['text'] for l in open(tf)]
texts = texts[:n // 2] + texts[150:150 + n // 2]     # half queries, half documents
ref = NomicRef(d); base = ref.embed(texts)
def run(sel, tag):
    wq = {k: (q_block(v) if sel(k) else v) for k, v in ref.w.items() if v.dim() == 2 and 'embeddings' not in k}
    ref.lin = lambda x, k: x @ wq[k].T
    c = (ref.embed(texts) * base).sum(-1); del ref.lin
    print(f'{tag:14s} mean {c.mean():.6f} min {c.min():.6f}', flush=True)
for kind in ['Wqkv', 'out_proj', 'fc11', 'fc12', 'fc2']: run(lambda k, kind=kind: kind in k, kind)
for l in range(12): run(lambda k, l=l: f'layers.{l}.' in k, f'layer {l}')
