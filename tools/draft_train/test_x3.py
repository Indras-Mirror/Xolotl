"""CPU: the torch decoder against the engine's reference, on random bits (any bits are a valid matrix)."""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/ada/tools/convert"))
import exl3, x3

rng = np.random.default_rng(0)
for bits in (1.5, 2, 2.5, 3, 4):
    dim, ff, k2 = 256, 128, round(2 * bits); parts, vecs, want = [], [], []
    for k, n in ((dim, ff), (dim, ff), (ff, dim)):
        t = rng.integers(-32768, 32768, (k // 16, n // 16, 8 * k2)).astype("<i2"); su, sv = (rng.normal(size=s).astype("<f2") for s in (k, n)); want.append(exl3.weight(t, su, sv).T); parts.append(np.ascontiguousarray(t.transpose(1, 0, 2)).tobytes()); vecs += [su.tobytes(), sv.tobytes()]
    b = torch.from_numpy(np.frombuffer(b"".join(parts + vecs), np.uint8).copy())
    for got, w in zip(x3.decoded(b, bits, "cpu", dim, ff), want): e = np.abs(got.numpy() - w).max() / np.abs(w).max(); assert got.shape == w.shape and e < 1e-5, (bits, e)
print("ok")
# experts held at 8 bits: close to their own values, and a backward pass that unpacks them again gives the gradients of one that keeps them
from dspark import Stage, Shape
torch.manual_seed(0); st = Stage(Shape(dim=128, ff=128, heads=2, head=32, rope=8, q_rank=32, groups=2, o_rank=16), 6); x = torch.randn(20, 128)
with torch.no_grad():
    for p in st.parameters(): p.copy_(torch.randn_like(p) * 0.1)
    own = {n: torch.randn(6, 128, 128) * 0.05 for n in ("w1", "w3", "w2")}
    for n, w in own.items():
        for i in range(6): st.eighth(n, i, w[i])
    back = {n: torch.stack([st.expert(n, i) for i in range(6)]) for n in own}
for n in own: assert (back[n].float() - own[n]).norm() / own[n].norm() < 0.01
def grads(): v = x.clone().requires_grad_(); st.zero_grad(); y, _ = st.moe(v); y.square().sum().backward(); return y.detach(), v.grad, st.router.grad.clone()
a = grads()
for n in own: delattr(st, n); st.register_buffer(n, back[n], persistent=False)
for p, q in zip(a, grads()): assert torch.allclose(p, q, rtol=1e-4, atol=1e-6)
print("8-bit experts ok")
