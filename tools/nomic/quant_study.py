#!/usr/bin/env python3
"""Fake-quant study: cos of quantised forward vs f32 reference on real Odin texts.
Schemes: weights Q8_0 (block 32 on K, ggml) / per-channel int8; activations Q8_0 (block 32) / per-token int8 / f32."""
import json, sys, torch
sys.path.insert(0, '.')
from nomic_ref import NomicRef

def q_block(x, b=32, bits=8):  # symmetric absmax per contiguous block along last dim
    qm = 2 ** (bits - 1) - 1
    s = x.shape; x = x.reshape(-1, b)
    d = x.abs().amax(-1, keepdim=True) / qm
    d = torch.where(d == 0, torch.ones_like(d), d)
    d = d.half().float()  # ggml stores block scales as fp16
    return ((x / d).round().clamp(-qm, qm) * d).reshape(s)

def q_row(x, bits=8):
    qm = 2 ** (bits - 1) - 1
    d = x.abs().amax(-1, keepdim=True) / qm
    d = torch.where(d == 0, torch.ones_like(d), d)
    return (x / d).round().clamp(-qm, qm) * d

SCHEMES = {
    'w:q8_0 a:q8_0': (lambda w: q_block(w), lambda a: q_block(a)),
    'w:q8_0 a:f32':  (lambda w: q_block(w), lambda a: a),
    'w:row8 a:tok8': (lambda w: q_row(w), lambda a: q_row(a)),
    'w:row8 a:f32':  (lambda w: q_row(w), lambda a: a),
    'w:q4_0 a:q8_0': (lambda w: q_block(w, 32, 4), lambda a: q_block(a)),
}

if __name__ == '__main__':
    torch.set_num_threads(2)
    d, tf = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
    texts = [json.loads(l)['text'] for l in open(tf)][:n] if n < 10**9 else [json.loads(l)['text'] for l in open(tf)]
    ref = NomicRef(d)
    base = ref.embed(texts)
    for name, (fw, fa) in SCHEMES.items():
        wq = {k: fw(v) for k, v in ref.w.items() if k.endswith('.weight') and v.dim() == 2 and 'embeddings' not in k}
        ref.lin = lambda x, k, wq=wq, fa=fa: fa(x) @ wq[k].T
        e = ref.embed(texts)
        c = (e * base).sum(-1).sort().values
        print(f'{name:16s} mean {c.mean():.6f}  p1 {c[len(c)//100]:.6f}  min {c[0]:.6f}', flush=True)
        del ref.lin
