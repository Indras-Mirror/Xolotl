"""python test_dspark.py: a tiny drafter on the CPU against a plain loop written from DeepSeek's reference, one anchor at a time, and its gradients."""
import math, torch
import torch.nn.functional as F
from dspark import DSpark, Shape, objective

S = Shape(dim=64, ff=48, heads=4, head=32, rope=16, q_rank=24, groups=2, o_rank=16, window=8, vocab=97, markov=12)


def cplx(x, pos, inv=False):
    d = x.shape[-1]; f = 1.0 / S.theta ** (torch.arange(0, d, 2).float() / d); c = torch.polar(torch.ones(d // 2), pos * f); c = c.conj() if inv else c
    return torch.view_as_real(torch.view_as_complex(x.float().contiguous().view(-1, 2)) * c).reshape(-1)


def rot(x, pos, inv=False): return torch.cat([x[:-S.rope], cplx(x[-S.rope:], pos, inv)])
def norm(x, w): return w * x / math.sqrt(float((x * x).mean().detach()) + S.eps)


def hc(x, fn, sc, b):
    m = fn @ x.flatten() / math.sqrt(float((x * x).mean().detach()) + S.eps); h = S.hc; pre = torch.sigmoid(m[:h] * sc[0] + b[:h]) + 1e-6; post = 2 * torch.sigmoid(m[h:2 * h] * sc[1] + b[h:2 * h])
    c = torch.softmax((m[2 * h:] * sc[2] + b[2 * h:]).view(h, h), -1) + 1e-6; c = c / (c.sum(0, keepdim=True) + 1e-6)
    for _ in range(S.sinkhorn - 1): c = c / (c.sum(1, keepdim=True) + 1e-6); c = c / (c.sum(0, keepdim=True) + 1e-6)
    return pre, post, c


def plain(m, feats, first, p, emb):
    main = [norm(m.fc @ feats[i], m.enc_norm) for i in range(len(feats))]; x = [torch.stack([(emb if t == 0 else m.mask_row)] * S.hc) for t in range(S.block)]; pre = [torch.tensor([1.0, 0, 0, 0])] * S.block
    ff = lambda v, a, b, c: c.float() @ (F.silu((a.float() @ v).clamp(max=S.limit)) * (b.float() @ v).clamp(-S.limit, S.limit))
    for st in m.stage:
        key = lambda v, pos: rot(norm(st.wkv @ v, st.kv_norm), pos); win = [key(main[j - first], j) for j in range(max(first, p - S.window), p)]; co = [hc(x[t], st.hc_attn_fn, st.hc_attn_scale, st.hc_attn_base) for t in range(S.block)]
        inp = [norm((pre[t][:, None] * x[t]).sum(0), st.attn_norm) for t in range(S.block)]; kv = torch.stack(win + [key(inp[t], p + t) for t in range(S.block)]); nx = []; np_ = []
        for t in range(S.block):
            q = (st.wq_b @ norm(st.wq_a @ inp[t], st.q_norm)).view(S.heads, S.head); o = []
            for h in range(S.heads):
                a = kv @ rot(q[h], p + t) / math.sqrt(S.head); e = torch.exp(a); o.append(rot((e[:, None] * kv).sum(0) / (e.sum() + torch.exp(st.sink[h])), p + t, True))
            o = torch.cat(o).view(S.groups, -1); y = st.wo_b @ torch.cat([st.wo_a[g] @ o[g] for g in range(S.groups)]); h = co[t][1][:, None] * y + co[t][2] @ x[t]
            f = hc(h, st.hc_ffn_fn, st.hc_ffn_scale, st.hc_ffn_base); v = norm((co[t][0][:, None] * h).sum(0), st.ffn_norm); sc = torch.sqrt(F.softplus(st.router @ v)); top = (sc + st.router_bias).topk(S.used)[1]; w = sc[top] / sc[top].sum() * S.scale
            y = ff(v, st.sh_w1, st.sh_w3, st.sh_w2) + sum(w[k] * ff(v, st.w1[e], st.w3[e], st.w2[e]) for k, e in enumerate(top.tolist())); nx.append(f[1][:, None] * y + f[2] @ h); np_.append(f[0])
        x, pre = nx, np_
    return torch.stack([(pre[t][:, None] * x[t]).sum(0) for t in range(S.block)])


torch.manual_seed(1); m = DSpark(S, experts=10)
with torch.no_grad():
    for n, v in list(m.named_parameters()) + list(m.named_buffers()): v.copy_(torch.randn(v.shape) * (0.3 if v.dim() > 1 else 0.1) + (1.0 if "norm" in n else 0.0))
    for st in m.stage:
        for n in ("w1", "w3", "w2"): setattr(st, n, getattr(st, n).float())
    m.head = m.head.float()
T, first = 20, 100; feats, anchors, emb = torch.randn(T, S.dim * S.targets), torch.tensor([103, 108, 113, 120]), torch.randn(4, S.dim)
out = m(feats, first, anchors, emb)
for b, p in enumerate(anchors.tolist()):   # near the start of the record, a full window, the last row
    with torch.no_grad(): want = plain(m, feats, first, p, emb[b])
    err = float((out[b].detach() - want).norm() / want.norm()); print(f"anchor {p}: difference {err:.2e}"); assert err < 1e-4
before = torch.randint(0, S.vocab, (4, S.block)); target = torch.randn(4, S.block, S.vocab).softmax(-1)
loss = lambda remat=False: objective(m.base(m(feats, first, anchors, emb, remat)) + m.bias(before), target)[0]
L = loss(True); L.backward(); g = {n: v.grad for n, v in m.named_parameters() if v.requires_grad}; missing = [n for n, v in g.items() if v is None or not v.abs().sum() > 0]; assert missing == ["conf"], missing
# the gradient against a tiny step in double precision, where no top-k flips (the drafter's own .float() casts are lifted for it)
single, torch.Tensor.float = torch.Tensor.float, torch.Tensor.double; m.double(); feats, emb, target = feats.double(), emb.double(), target.double()
for st in m.stage:
    for n in ("w1", "w3", "w2"): setattr(st, n, getattr(st, n).double())
def soft(): lq = (m.base(m(feats, first, anchors, emb)) + m.bias(before)).log_softmax(-1); return -(target * lq).sum(-1).mean()
m.zero_grad(); soft().backward(); gen = torch.Generator().manual_seed(3)
for n in ("fc", "enc_norm", "stage.0.wq_a", "stage.0.wq_b", "stage.0.wkv", "stage.0.sink", "stage.1.wo_a", "stage.1.wo_b", "stage.1.hc_attn_fn", "stage.1.hc_ffn_base", "stage.1.router", "stage.2.sh_w2", "out_norm", "w1", "w2"):
    v = dict(m.named_parameters())[n]; d = torch.randn(v.shape, generator=gen, dtype=torch.float64); d *= 1e-6 / d.norm()
    with torch.no_grad(): v += d; up = float(soft()); v -= 2 * d; down = float(soft()); v += d
    got, want = float((v.grad * d).sum()), (up - down) / 2; print(f"{n:22s} gradient {got:+.4e}  by a step {want:+.4e}"); assert abs(got - want) < 0.01 * abs(want) + 1e-12
torch.Tensor.float = single; m.float(); feats, emb = feats.float(), emb.float()
kept = lambda: float(objective(m.base(m(feats, first, anchors, emb)) + m.bias(before), target)[1].cumprod(1).sum(1).mean().detach())
target = F.one_hot(torch.randint(0, S.vocab, (4, S.block)), S.vocab).float() * 0.9 + 0.1 / S.vocab; opt = torch.optim.Adam([v for v in m.parameters() if v.requires_grad], 1e-3); a = kept()
for _ in range(60): opt.zero_grad(); loss().backward(); opt.step()
b = kept(); print(f"drafts kept in a row: {a:.2f} -> {b:.2f}"); assert b > a + 1; print("ok")
