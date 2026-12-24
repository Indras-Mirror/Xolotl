"""CPU: a made-up recording goes through the reader and a small drafter learns from it."""
import sys, tempfile, struct
from pathlib import Path
import numpy as np
import torch
from dspark import DSpark, Shape
import records, train

torch.manual_seed(0); rng = np.random.default_rng(0); V, D = 64, 32
S = Shape(dim=D, ff=32, heads=2, head=32, rope=8, q_rank=32, groups=2, o_rank=16, window=16, vocab=V, markov=8, sinkhorn=4)
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp); head = torch.randn(V, D) * 1.5; emb = torch.randn(V, D); toks, loss, start = [], [], []; n = 0
    for p in range(4):
        t = np.zeros(300, np.int32); t[0] = 1; t[1] = rng.integers(2, V)
        for i in range(2, 300): t[i] = (t[i - 1] * 5 + 3) % V if i % 50 else rng.integers(0, V)
        toks.append(t); loss.append((np.arange(300) > 40).astype(np.uint8)); start.append(300 * p); nxt = np.append(t[1:], 0); last = torch.linalg.lstsq(head, 12 * torch.nn.functional.one_hot(torch.tensor(nxt).long(), V).float().T).solution.T
        st = torch.stack([emb[torch.tensor(t).long()] + 0.05 * torch.randn(300, D) for _ in range(3)] + [last]).to(torch.bfloat16)
        for a, b in ((0, 200), (200, 300)):   # two chunks a prompt
            with open(tmp / f"{n:06d}.rec", "wb") as f: f.write(struct.pack("<8s6iq", b"XOLPREC1", b - a, D, 3, 2, 6, 0, a)); f.write(t[a:b].tobytes()); f.write(st[:, a:b].contiguous().view(torch.int16).numpy().tobytes()); f.write(rng.integers(0, 9, (2, b - a, 6)).astype(np.int16).tobytes())
            n += 1
    np.savez(tmp / "x.npz", tokens=np.concatenate(toks), loss=np.concatenate(loss), start=np.array(start)); ps, bad = records.marked(tmp, tmp / "x.npz")
    assert len(ps) == 4 and bad == 0 and all(len(p.tokens) == 300 for p in ps) and ps[0].experts().shape == (2, 300, 6); at = records.anchors(ps[0]); assert ps[0].loss[at.min() + 1:at.max() + 6].all() and at.max() + 5 <= 299
    m = DSpark(S, experts=4)
    with torch.no_grad():
        for k, p in m.named_parameters(): p.copy_(torch.randn_like(p) * (0.1 if p.dim() > 1 else 0.0)); 1 if "norm" not in k else p.fill_(1)
        for st in m.stage:
            for w in ("w1", "w3", "w2"): getattr(st, w).copy_(torch.randn_like(getattr(st, w).float()) * 0.05)
        m.mask_row.copy_(torch.randn(D)); m.head.copy_(head)
    e = lambda t: emb[t]; tr, te = train.Data(ps[:3], e, "cpu"), train.Data(ps[3:], e, "cpu"); a = train.measure(m, te, 0.95); kept = []
    train.fit(m, tr, 300, 5e-3, 32, 0.95, lambda s: None, dict(x=te), 150, lambda m, r: kept.append(r)); b = train.measure(m, te, 0.95); train.as_stored(m); assert train.measure(m, te, 0.95) == b, "the trained drafter is not what its file holds"; print("before", a["tokens_a_pass"], "after", b["tokens_a_pass"], b["kept_in_a_row"], "confidence", a["confidence_error"], "->", b["confidence_error"])
    assert b["tokens_a_pass"] > a["tokens_a_pass"] + 1 and kept; q = train.top_p(torch.tensor([[0.5, 0.3, 0.16, 0.04]]), 0.95); assert q[0, 3] == 0 and abs(q.sum().item() - 1) < 1e-6
print("ok")
