"""DeepSeek V4.1's DSpark drafter in PyTorch, to train: the same arithmetic as the engine's (src/ada/src/models/deepseek41/dspark_run.cpp) and
DeepSeek's inference/model.py (DSparkBlock), over many anchors of a recorded prompt at once.

An anchor is a position p whose token is known and not yet run by the main model. The window is the main model's features of up to 128
positions before p; the block is the anchor's row and four mask rows at p .. p + 4; row i proposes the token at p + 1 + i, biased by the
token before it (the Markov head). Activation quantization is left out (it is noise of a fraction of a percent)."""
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class Shape:
    dim: int = 5120; ff: int = 2304; heads: int = 64; head: int = 512; rope: int = 64; q_rank: int = 1280; groups: int = 8; o_rank: int = 1024
    window: int = 128; block: int = 5; stages: int = 3; targets: int = 3; used: int = 3; vocab: int = 129280; markov: int = 256; hc: int = 4
    sinkhorn: int = 20; limit: float = 10.0; scale: float = 1.5; theta: float = 10000.0; eps: float = 1e-20; hc_eps: float = 1e-6


def rms(x, w, eps):
    x = x.float(); return w * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def rotate(x, pos, theta, inverse=False):
    """x [..., d] with pos broadcastable to x's leading axes; adjacent pairs are complex numbers."""
    d = x.shape[-1]; f = 1.0 / theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d); a = pos[..., None].float() * f
    c, s = a.cos(), a.sin() * (-1 if inverse else 1); r, i = x.float()[..., 0::2], x.float()[..., 1::2]
    return torch.stack([r * c - i * s, r * s + i * c], -1).flatten(-2)


def rope_tail(x, pos, s, inverse=False):
    return torch.cat([x[..., :-s.rope].float(), rotate(x[..., -s.rope:], pos, s.theta, inverse)], -1)


def mixes(x, fn, scale, base, s):
    """x [N, hc, dim] -> pre [N, hc], post [N, hc], comb [N, hc, hc]."""
    h = s.hc; f = x.flatten(1).float(); m = F.linear(f, fn) * torch.rsqrt(f.square().mean(-1, keepdim=True) + s.eps)
    pre = torch.sigmoid(m[:, :h] * scale[0] + base[:h]) + s.hc_eps; post = 2 * torch.sigmoid(m[:, h:2 * h] * scale[1] + base[h:2 * h])
    c = (m[:, 2 * h:] * scale[2] + base[2 * h:]).view(-1, h, h).softmax(-1) + s.hc_eps; c = c / (c.sum(-2, keepdim=True) + s.hc_eps)
    for _ in range(s.sinkhorn - 1): c = c / (c.sum(-1, keepdim=True) + s.hc_eps); c = c / (c.sum(-2, keepdim=True) + s.hc_eps)
    return pre, post, c


def swiglu(x, w1, w3, w2, limit):
    return F.linear((F.silu(F.linear(x, w1).float().clamp(max=limit)) * F.linear(x, w3).float().clamp(-limit, limit)).to(w2.dtype), w2)


def mxfp4(raw, rows, cols):
    """MXFP4 bytes (a scale, then 32 values in 16) -> bf16 [rows, cols]; exact: a value has two significant bits, a scale is a power of two."""
    b = raw.view(-1, 17); v = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=torch.bfloat16, device=raw.device); q = b[:, 1:].int()
    scale = torch.ldexp(torch.ones(256, device=raw.device), torch.arange(256, device=raw.device) - 128).bfloat16()[b[:, 0].int()]
    return (torch.cat([v[q & 15], v[q >> 4]], 1) * scale[:, None]).view(rows, cols)


class Stage(nn.Module):
    def __init__(self, s, experts):
        super().__init__(); self.s = s; p = lambda *n: nn.Parameter(torch.empty(*n))
        self.wq_a, self.wq_b = p(s.q_rank, s.dim), p(s.heads * s.head, s.q_rank); self.wkv = p(s.head, s.dim)
        self.wo_a, self.wo_b = p(s.groups, s.o_rank, s.heads * s.head // s.groups), p(s.dim, s.groups * s.o_rank)
        self.q_norm, self.kv_norm, self.sink = p(s.q_rank), p(s.head), p(s.heads); self.attn_norm, self.ffn_norm = p(s.dim), p(s.dim); m = (2 + s.hc) * s.hc
        self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base = p(m, s.hc * s.dim), p(3), p(m); self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base = p(m, s.hc * s.dim), p(3), p(m)
        self.router, self.router_bias = p(experts, s.dim), nn.Parameter(torch.empty(experts), requires_grad=False); self.sh_w1, self.sh_w3, self.sh_w2 = p(s.ff, s.dim), p(s.ff, s.dim), p(s.dim, s.ff)
        for n in ("w1", "w3", "w2"): self.register_buffer(n, torch.empty(experts, *((s.dim, s.ff) if n == "w2" else (s.ff, s.dim)), dtype=torch.bfloat16), persistent=False)   # the routed experts stay as they are

    noise = 0.0      # a guess at a coarser form of the experts: random error of this size against each one's own

    def pack(self, raw):
        """The routed experts as the file has them (MXFP4 bytes, a quarter of the room), decoded when used: `raw` {name: [experts, bytes]}."""
        for n, r in raw.items(): self.register_buffer(n, r, persistent=False)

    def eighth(self, n, i, w):
        """Expert i's matrix at 8 bits, a scale per 128 values of a row: half of bf16's room, 1 % off. For experts whose own form is far coarser (squeeze.py)."""
        v = w.unflatten(-1, (-1, 128)); s = (v.abs().amax(-1, keepdim=True) / 127).clamp(min=1e-30).bfloat16()
        if i == 0 and getattr(self, n).dtype != torch.int8: k = len(self.router); self.register_buffer(n, torch.empty(k, *w.shape, dtype=torch.int8, device=w.device), persistent=False); self.register_buffer(n + "_scale", torch.empty(k, *s.shape, dtype=torch.bfloat16, device=w.device), persistent=False)
        getattr(self, n)[i] = (v / s.float()).round().clamp(-127, 127).flatten(-2).to(torch.int8); getattr(self, n + "_scale")[i] = s

    def expert(self, n, e):
        w = getattr(self, n)
        if w.dtype == torch.int8: return (w[e].bfloat16().unflatten(-1, (-1, 128)) * getattr(self, n + "_scale")[e]).flatten(-2)
        if w.dtype != torch.uint8: return w[e]
        w = mxfp4(w[e], *((self.s.dim, self.s.ff) if n == "w2" else (self.s.ff, self.s.dim)))
        if self.noise == 0: return w
        g = torch.Generator(w.device).manual_seed(1000 * e + ("w1", "w3", "w2").index(n)); return w + torch.randn(w.shape, generator=g, device=w.device, dtype=w.dtype) * (w.float().square().mean().sqrt() * self.noise).bfloat16()

    def kv(self, x, pos): return rope_tail(rms(F.linear(x, self.wkv), self.kv_norm, self.s.eps), pos, self.s)

    def attend(self, x, pos, win, seen):
        """x [B, t, dim] at pos [B, t]; win [B, W, head] rotated keys (= values), seen [B, W] which of them exist."""
        s = self.s; B, t, _ = x.shape; q = F.linear(rms(F.linear(x, self.wq_a), self.q_norm, s.eps), self.wq_b).view(B, t, s.heads, s.head); q = rope_tail(q, pos[:, :, None], s)
        kv = torch.cat([win.float(), self.kv(x, pos)], 1); a = torch.einsum("bthd,bnd->bthn", q, kv) * s.head ** -0.5
        a = a.masked_fill(~torch.cat([seen, seen.new_ones(B, t)], 1)[:, None, None], -torch.inf); a = torch.cat([a, self.sink[None, None, :, None].expand(B, t, -1, 1)], -1).softmax(-1)[..., :-1]
        o = rope_tail(torch.einsum("bthn,bnd->bthd", a, kv), pos[:, :, None], s, inverse=True).view(B, t, s.groups, -1); return F.linear(torch.einsum("btgd,grd->btgr", o, self.wo_a).flatten(2), self.wo_b)

    def moe(self, x):
        s = self.s; score = F.softplus(F.linear(x.float(), self.router)).sqrt(); idx = (score + self.router_bias).topk(s.used, -1)[1]; w = score.gather(1, idx); w = w / (w.sum(-1, keepdim=True) + 1e-20) * s.scale
        y = swiglu(x, self.sh_w1, self.sh_w3, self.sh_w2, s.limit).float(); xb = x.to(self.w1.dtype) if self.w1.is_floating_point() else x.bfloat16()
        for e in idx.unique().tolist():
            r, k = torch.where(idx == e); one = lambda v, e=e: swiglu(v, self.expert("w1", e), self.expert("w3", e), self.expert("w2", e), s.limit)
            z = checkpoint(one, xb[r], use_reentrant=False) if torch.is_grad_enabled() and not self.w1.is_floating_point() else one(xb[r])      # unpacked again on the way back, not kept: 70 MB an expert
            y = y.index_add(0, r, z.float() * w[r, k, None])
        return y, idx

    def forward(self, x, pre, pos, win, seen):
        s = self.s; B, t = x.shape[:2]; a_pre, a_post, a_comb = mixes(x.flatten(0, 1), self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, s)
        post = lambda y, res, po, co: po[..., None] * y[:, None] + torch.einsum("nij,njd->nid", co, res)
        h = x.flatten(0, 1); y = self.attend(rms((pre[..., None] * h).sum(1), self.attn_norm, s.eps).view(B, t, -1), pos, win, seen).flatten(0, 1); h = post(y, h, a_post, a_comb)
        f_pre, f_post, f_comb = mixes(h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, s); y, _ = self.moe(rms((a_pre[..., None] * h).sum(1), self.ffn_norm, s.eps)); return post(y, h, f_post, f_comb).view(B, t, s.hc, -1), f_pre


class DSpark(nn.Module):
    def __init__(self, s, experts=32):
        super().__init__(); self.s = s; p = lambda *n: nn.Parameter(torch.empty(*n)); self.stage = nn.ModuleList(Stage(s, n) for n in ([experts] * s.stages if isinstance(experts, int) else experts))
        self.fc, self.enc_norm, self.out_norm = p(s.dim, s.dim * s.targets), p(s.dim), p(s.dim); self.w1, self.w2, self.conf = p(s.vocab, s.markov), p(s.vocab, s.markov), p(s.dim + s.markov)
        self.register_buffer("mask_row", torch.empty(s.dim), persistent=False); self.register_buffer("head", torch.empty(s.vocab, s.dim, dtype=torch.bfloat16), persistent=False)   # the main model's

    def forward(self, feats, first, anchors, anchor_rows, remat=False):
        """feats [T, targets * dim] of positions first .. first + T - 1; anchors [B] positions; anchor_rows [B, dim] their tokens' embeddings.
        -> hidden [B, block, dim] before the last norm (what the confidence head reads)."""
        s = self.s; at = torch.arange(first, first + len(feats), device=feats.device); main = rms(F.linear(feats.to(self.fc.dtype), self.fc), self.enc_norm, s.eps); B = len(anchors)
        rows = anchors[:, None] - first + torch.arange(-s.window, 0, device=feats.device); seen = (rows >= 0) & (rows < len(feats)); rows = rows.clamp(0, len(feats) - 1)
        x = torch.cat([anchor_rows[:, None], self.mask_row.expand(B, s.block - 1, -1)], 1).float()[:, :, None].expand(-1, -1, s.hc, -1); pos = anchors[:, None] + torch.arange(s.block, device=feats.device)
        pre = x.new_zeros(B * s.block, s.hc); pre[:, 0] = 1
        for st in self.stage:
            win = st.kv(main, at)[rows]; x, pre = checkpoint(st, x, pre, pos, win, seen, use_reentrant=False) if remat else st(x, pre, pos, win, seen)
        return (pre[..., None] * x.flatten(0, 1)).sum(1).view(B, s.block, -1)

    def base(self, hidden): return F.linear(rms(hidden, self.out_norm, self.s.eps).to(self.head.dtype), self.head).float()
    def bias(self, before): return F.linear(self.w1[before], self.w2)
    def confidence(self, hidden, before): return hidden.float() @ self.conf[:self.s.dim] + self.w1[before] @ self.conf[self.s.dim:]   # logit


def accepted(p, q):
    """p, q [B, block, V] probabilities -> the chance each draft is kept when it is drawn from q and checked against p."""
    return torch.minimum(p, q).sum(-1)


def objective(logits, p, weight_floor=0.1):
    """What the speed depends on: the drafts kept in a row. Draft i counts as much as the drafts before it are likely to be kept."""
    lq = logits.log_softmax(-1); a = accepted(p, lq.exp()); before = torch.cat([torch.ones_like(a[:, :1]), a.detach().cumprod(1)[:, :-1]], 1).clamp(min=weight_floor)
    return ((-(p * lq).sum(-1) * 0.5 + (1 - a)) * before).mean(), a
