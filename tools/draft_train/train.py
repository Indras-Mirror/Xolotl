#!/usr/bin/env python3
"""Trains the drafter on recorded prompts of this very model: guesses kept in a row, measured on sessions it never saw.

    train.py --data RECORDS=TEXTDIR [--data ...] [--keep 32] [--steps 3000] [--lr 2e-5] [--out FILE.pt]        --steps 0: only the measurement (--out: the untrained weights)

The routed experts stay as they are; everything else is trained in fp32, the optimizer's two moments are kept in bf16."""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from dspark import objective, accepted
from records import marked, anchors, piece_kinds


def bf16(x, dev): return torch.from_numpy(np.ascontiguousarray(x).view(np.int16)).to(dev).view(torch.bfloat16)


def top_p(p, limit):
    """Probabilities cut to the smallest set that holds `limit`, as the server samples."""
    if p.dim() == 3 and len(p) > 8: return torch.cat([top_p(x, limit) for x in p.split(8)])      # a sort's indices are 8 bytes each
    s, i = p.sort(-1, descending=True); s = s * (s.cumsum(-1) - s < limit); return torch.zeros_like(p).scatter_(-1, i, s / s.sum(-1, keepdim=True))


def e4m3(x):
    """fp32 [.., C] as the engine stores a projection (MXFP8: a power-of-two scale per 32 values, 4-bit significands), to the nearest."""
    v = x.unflatten(-1, (-1, 32)); e = torch.ceil(torch.log2(v.abs().amax(-1, keepdim=True).clamp(min=1e-38) / 448)).clamp(-126, 127); y = torch.ldexp(v, -e)
    step = torch.ldexp(torch.ones_like(y), torch.frexp(y)[1].clamp(min=-5) - 4); return torch.ldexp((y / step).round() * step, e).flatten(-2)


STORED8 = ("fc", "wq_a", "wq_b", "wkv", "wo_a", "wo_b", "sh_w1", "sh_w2", "sh_w3")


@torch.no_grad()
def as_stored(m):
    """The weights rounded to the drafter file's forms, in place."""
    for n, p in m.named_parameters(): p.copy_(e4m3(p) if n.split(".")[-1] in STORED8 else p)


class Data:
    def __init__(self, prompts, embed, dev): self.p, self.dev, self.embed, self.at = prompts, dev, embed, [anchors(p) for p in prompts]; self.n = sum(map(len, self.at)); self.held = {}; self.hold = 1
    def rows(self, i):
        if i not in self.held:
            while len(self.held) >= self.hold: self.held.pop(next(iter(self.held)))
            p = self.p[i]; self.held[i] = (torch.cat([bf16(p.state(j), self.dev) for j in range(3)], -1), bf16(p.state(3), self.dev))
        return self.held[i]
    def batch(self, i, a):
        """The model's inputs and the targets of anchors `a` (row numbers) of prompt i."""
        p = self.p[i]; feats, last = self.rows(i); a = torch.as_tensor(a); k = torch.arange(5); tok = torch.from_numpy(p.tokens.astype(np.int64))
        return dict(feats=feats, first=p.first, anchors=(a + p.first).to(self.dev), anchor_rows=self.embed(tok[a]).to(self.dev)), last[(a[:, None] + k).to(self.dev)], tok[a[:, None] + k].to(self.dev)


def run(m, d, i, a, cut, remat=False):
    x, last, before = d.batch(i, a)
    with torch.no_grad(): p = torch.nn.functional.linear(last, m.head).float().softmax(-1); p = top_p(p, cut) if cut < 1 else p
    h = m(**x, remat=remat); return h, m.base(h) + m.bias(before), p, before


@torch.no_grad()
def measure(m, d, cut, batch=48, most=6000):
    """Tokens a pass with all five guesses checked, sampled as the server does and greedy; how often each guess is kept when the ones before it were; the
    confidence head's mean error."""
    step = max(1, d.n // most); s = torch.zeros(5, device=d.dev); g = s.clone(); sc = s.clone(); n = 0; e = 0.0
    for i, at in enumerate(d.at):
        for j in range(0, len(at[::step]), batch):
            h, l, p, before = run(m, d, i, at[::step][j:j + batch], cut); q = l.softmax(-1); a = accepted(p, top_p(q, cut) if cut < 1 else q); hit = (l.argmax(-1) == p.argmax(-1)).float()
            s += a.cumprod(1).sum(0); g += hit.cumprod(1).sum(0); n += len(a); e += (m.confidence(h, before).sigmoid() - a).abs().mean(1).sum().item(); sc += a.sum(0)
    c = (s / n).tolist(); return dict(anchors=n, tokens_a_pass=round(1 + sum(c), 3), greedy=round(1 + (g / n).sum().item(), 3), kept_in_a_row=[round(x, 3) for x in c], each=[round(x, 3) for x in (sc / n).tolist()], confidence_error=round(e / n, 3))


def measure_all(m, tests, cut):
    """Each kind of text by itself; tokens_a_pass is their mean, every kind counted the same."""
    r = {k: measure(m, d, cut, most=2500) for k, d in tests.items()}; return dict(tokens_a_pass=round(sum(x["tokens_a_pass"] for x in r.values()) / len(r), 3), **{k: dict(tokens=x["tokens_a_pass"], row=x["kept_in_a_row"], confidence_error=x["confidence_error"]) for k, x in r.items()})


class Adam:
    """AdamW without decay. `rounded` [bool per parameter]: that one always holds the values its file can hold, what the rounding took away is kept beside it
    (bf16) and added back before the next update, so small updates add up instead of being lost when the drafter is stored."""
    def __init__(self, ps, rounded=None):
        self.rest = [torch.zeros_like(p, dtype=torch.bfloat16) if q else None for p, q in zip(ps, rounded or [False] * len(ps))]; self.ps = ps; self.m = [torch.zeros_like(p, dtype=torch.bfloat16) for p in ps]; self.v = [torch.zeros_like(p, dtype=torch.bfloat16) for p in ps]; self.t = 0
    @torch.no_grad()
    def step(self, lr, clip=1.0, b1=0.9, b2=0.999):
        self.t += 1; norm = torch.stack([p.grad.norm() for p in self.ps]).norm(); k = (clip / (norm + 1e-6)).clamp(max=1); c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        if not norm.isfinite():
            for p in self.ps: p.grad = None
            return float("nan")
        for whole in zip(self.ps, self.m, self.v, self.rest):
            grad = whole[0].grad; rows = max(1, (1 << 23) // max(1, grad[0].numel())) if grad.dim() > 1 else len(grad)      # in slices: the working copies stay small
            for at in range(0, len(grad), rows):
                p, m, v, rest = (None if x is None else x.data[at:at + rows] for x in whole); g = grad[at:at + rows] * k; mf = m.float().lerp_(g, 1 - b1); vf = v.float().mul_(b2).addcmul_(g, g, value=1 - b2); m.copy_(mf); v.copy_(vf)
                up = mf.div_(c1).div_(vf.div_(c2).sqrt_().add_(1e-10))
                if rest is None: p.sub_(up, alpha=lr); continue
                true = up.mul_(-lr).add_(rest).add_(p); p.copy_(e4m3(true)); rest.copy_(true.sub_(p))
            whole[0].grad = None
        return norm.item()


def fit(m, d, steps, lr, batch, cut, say=print, test=None, every=500, best=None, remat=False, rounded=True, turn=2, mix=1):
    named = [(n, p) for n, p in m.named_parameters() if p.requires_grad]; ps = [p for _, p in named]; o = Adam(ps, [rounded and n.split(".")[-1] in STORED8 for n, _ in named]); rng = np.random.default_rng(7); w = np.array([len(a) for a in d.at], float); w /= w.sum(); t0 = time.time(); loss_, top = 0.0, -1.0
    for s in range(steps):
        if s % turn == 0: now = rng.choice(len(w), mix, p=w)          # a step's batches come from `mix` prompts, used for `turn` steps: their rows are on the card then, but steps on one text pull one way
        for i in map(int, now):
            a = np.sort(rng.choice(d.at[i], min(batch, len(d.at[i])), replace=False)); h, l, p, before = run(m, d, i, a, cut, remat); loss, acc = objective(l, p)
            conf = torch.nn.functional.binary_cross_entropy_with_logits(m.confidence(h.detach(), before), acc.detach().clamp(0, 1)); ((loss + 0.1 * conf) / mix).backward(); loss_ += loss.item() / mix
        up = min(1, (s + 1) / max(1, min(200, steps // 10))); o.step(lr * up * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * s / steps))))
        if (s + 1) % every == 0 or s + 1 == steps:
            r = measure_all(m, test, cut) if test else {}; say(json.dumps(dict(step=s + 1, loss=round(loss_ / ((s % every) + 1), 4), s=round(time.time() - t0), **r))); loss_ = 0.0
            if best and r.get("tokens_a_pass", 0) > top: top = r["tokens_a_pass"]; best(m, r)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A = ap.add_argument
    A("--data", action="append", required=True, metavar="RECORDS=TEXT", help="a folder of records and the text set they came from (its train and test pieces)"); A("--keep", type=lambda s: [int(x) for x in s.split(",")] if "," in s else int(s), default=32, help="experts a stage keeps, or a number for each stage: 48,32,16"); A("--steps", type=int, default=3000); A("--lr", type=float, default=2e-5); A("--batch", type=int, default=64)
    A("--top-p", type=float, default=0.95); A("--out"); A("--every", type=int, default=500); A("--turn", type=int, default=2, help="steps in a row on the same prompts"); A("--mix", type=int, default=1, help="prompts a step learns from, a batch each"); A("--start"); A("--noise", type=float, default=0.0, help="with --packed: random error on the experts, of this relative size (a rotated 2-bit form: about 0.28, 3-bit 0.14)"); A("--experts", help="routed experts squeezed by squeeze.py (its file says which)"); A("--ranking", help="which experts stay: a ranking file (rank.py), else the engine's"); A("--packed", action="store_true", help="routed experts stay 4 bit on the card: room for 64 or 128 of them, slower"); A("--stored", action="store_true", help="measure with the weights rounded as the file holds them"); A("--device", default="cuda"); A("--leave", type=float, default=1.5, help="GiB of the card that are never taken: a card that draws the screen needs them"); A("--remat", action="store_true"); A("--unrounded", action="store_true", help="train free fp32 weights: most of what they learn is lost when they are stored")
    A("--checkpoint", action="append"); A("--gguf", default="/media/Crucial1TB/ds41-1214-mtp/dspark-1214.gguf"); a = ap.parse_args()
    from weights import load, Checkpoint, embed_rows
    if a.device.startswith("cuda"): free, whole = torch.cuda.mem_get_info(); torch.cuda.set_per_process_memory_fraction(max(0.1, (free - a.leave * 2 ** 30) / whole))
    ck = Checkpoint(*(a.checkpoint or [str(Path.home() / "v41-work/ds41-ada/rel1214"), "/media/Crucial1TB/models/DeepSeek-V4.1-Flash-1214"])); m, kept = load(ck, a.gguf, a.device, a.keep, packed=a.packed, rank=a.ranking, squeezed=a.experts)
    for st in m.stage: st.noise = a.noise
    if a.start: m.load_state_dict(torch.load(a.start, map_location=a.device)["model"], strict=False)
    embed = lambda t: embed_rows(ck, t); sets = [d.rsplit("=", 1) for d in a.data]; tests = {}
    for rec, text in sets:
        found, _ = marked(rec, text + "/test.npz"); kinds = piece_kinds(text + "/test.npz")
        for p in found: tests.setdefault(kinds.get(p.key, "agent"), []).append(p)
    tests = {k: Data(v, embed, a.device) for k, v in tests.items()}; print("test:", {k: f"{len(d.p)} prompts, {d.n} anchors" for k, d in tests.items()}, flush=True)
    if a.stored:
        old = {n: p.detach().clone() for n, p in m.named_parameters() if n.split(".")[-1] in STORED8}; as_stored(m); print("rounding", {n: f"{((p - old[n]).norm() / p.norm()).item():.2%}" for n, p in m.named_parameters() if n in old and ("stage.0" in n or n == "fc")}); del old
    print("before", json.dumps(measure_all(m, tests, a.top_p)), flush=True)
    keep = lambda m, r: a.out and torch.save(dict(model={k: v.detach().cpu() for k, v in m.named_parameters()}, kept=kept, result=r, experts=a.experts), a.out)
    if not a.steps: return keep(m, {})
    train = [p for rec, text in sets for p in marked(rec, text + "/train.npz")[0]]; d = Data(train, embed, a.device); print(f"train: {len(train)} prompts, {d.n:,} anchors, {a.steps * a.batch / d.n:.1f} rounds", flush=True)
    fit(m, d, a.steps, a.lr, a.batch, a.top_p, lambda s: print(s, flush=True), tests, a.every, keep, a.remat, not a.unrounded, a.turn, a.mix)


if __name__ == "__main__": main()
