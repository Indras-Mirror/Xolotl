"""The real drafter's weights into dspark.DSpark: DeepSeek's checkpoint for the trained parts (FP8 with a scale per 32 x 32 block), the drafter's GGUF for
the routed experts (MXFP4), the engine's ranking for which of them stay. Tensors go to the device one at a time: little RAM."""
import json, struct, sys
from pathlib import Path
import torch
from safetensors import safe_open
from dspark import DSpark, Shape, mxfp4
from x3 import decoded

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src/ada/tools"))
STAGE = {"attn.wq_a.weight": "wq_a", "attn.wq_b.weight": "wq_b", "attn.wkv.weight": "wkv", "attn.wo_a.weight": "wo_a", "attn.wo_b.weight": "wo_b", "attn.q_norm.weight": "q_norm", "attn.kv_norm.weight": "kv_norm",
         "attn.attn_sink": "sink", "attn_norm.weight": "attn_norm", "ffn_norm.weight": "ffn_norm", "ffn.shared_experts.w1.weight": "sh_w1", "ffn.shared_experts.w2.weight": "sh_w2", "ffn.shared_experts.w3.weight": "sh_w3",
         **{k: k for k in ("hc_attn_fn", "hc_attn_scale", "hc_attn_base", "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base")}}
WHOLE = {"mtp.0.main_proj.weight": "fc", "mtp.0.main_norm.weight": "enc_norm", "mtp.2.norm.weight": "out_norm", "mtp.2.markov_head.embed.weight": "w1", "mtp.2.markov_head.head.weight": "w2", "mtp.2.confidence_head.proj.weight": "conf"}
MASK = 128799


class Checkpoint:
    def __init__(self, *folders): self.at = [Path(f) for f in folders]; self.map = json.load(open(next(f for f in self.at if (f / "model.safetensors.index.json").exists()) / "model.safetensors.index.json"))["weight_map"]; self.open = {}
    def file(self, name):
        f = self.map[name]
        if f not in self.open: self.open[f] = safe_open(next(p / f for p in self.at if (p / f).exists()), "pt")
        return self.open[f]
    def raw(self, name): return self.file(name).get_tensor(name)
    def get(self, name, device):
        w = self.raw(name).to(device); base = name.removesuffix(".weight"); s = self.raw(base + ".scale").to(device).float() if base + ".scale" in self.map else None
        w = w.float()
        if s is None: return w
        by = [a // b if a % b == 0 else 32 for a, b in zip(w.shape, s.shape)]; return w * s.repeat_interleave(by[0], 0)[:w.shape[0]].repeat_interleave(by[1], 1)[:, :w.shape[1]]


RANKING = ROOT / "src/ada/data/profiles/deepseek41-dspark-3x128.prof"


def ranking(path=None):
    """[stage] -> its experts, most routed first."""
    b = open(path or RANKING, "rb").read(); _, nl, ne, _, n = struct.unpack_from("<5I", b); p = struct.unpack_from(f"<{2 * n}H", b, 20); out = [[] for _ in range(nl)]
    for s, e in zip(p[::2], p[1::2]): out[s].append(e)
    return [r + [e for e in range(ne) if e not in r] for r in out]


def load(ckpt, gguf, device="cuda", keep=32, shape=Shape(), packed=False, rank=None, squeezed=None):
    """`squeezed`: a file of squeeze.py, whose experts are taken (and its choice of them), held at 8 bits. `packed`: the routed experts stay MXFP4 on the card, decoded at each use: a quarter of the room, slower."""
    from gguf_reader import GGUFFile
    x3 = torch.load(squeezed, map_location="cpu", mmap=True) if squeezed else None; packed = packed or bool(x3)
    g = GGUFFile(gguf); by_name = {t.name: t for t in g.tensors}; keep = [keep] * shape.stages if isinstance(keep, int) else list(keep); kept = [sorted(r[:n]) for r, n in zip(ranking(rank), keep)]
    if x3: kept = x3["kept"]; keep = [len(k) for k in kept]
    with torch.device("meta"): m = DSpark(shape, keep if not packed else 1)
    if packed:
        with torch.device("meta"):
            for st, n in zip(m.stage, keep): st.router = torch.nn.Parameter(torch.empty(n, shape.dim)); st.router_bias = torch.nn.Parameter(torch.empty(n), requires_grad=False)
    m = m.to_empty(device=device)
    with torch.no_grad(), open(gguf, "rb") as f:
        for k, n in WHOLE.items(): getattr(m, n).copy_(ckpt.get(k, device).view(getattr(m, n).shape))
        m.head.copy_(ckpt.get("head.weight", device)); m.mask_row.copy_(ckpt.file("embed.weight").get_slice("embed.weight")[MASK].float())
        for l, st in enumerate(m.stage):
            for k, n in STAGE.items(): getattr(st, n).copy_(ckpt.get(f"mtp.{l}.{k}", device).view(getattr(st, n).shape))
            st.router.copy_(ckpt.get(f"mtp.{l}.ffn.gate.weight", device)[kept[l]]); st.router_bias.copy_(ckpt.get(f"mtp.{l}.ffn.gate.bias", device)[kept[l]])
            if x3:
                for i, b in enumerate(x3["blobs"][l]):
                    for n, w in zip(("w1", "w3", "w2"), decoded(b, x3["bits"], device)): st.eighth(n, i, w)
                continue
            for n, name in (("w1", "gate"), ("w3", "up"), ("w2", "down")):
                t = by_name[f"blk.{l}.ffn_{name}_exps.weight"]; cols, rows, _ = t.shape; size = rows * cols // 32 * 17; raw = torch.empty(keep[l], size, dtype=torch.uint8, device=device) if packed else None
                for i, e in enumerate(kept[l]):
                    f.seek(g.data_start + t.offset + e * size); one = torch.frombuffer(bytearray(f.read(size)), dtype=torch.uint8).to(device)
                    if packed: raw[i] = one
                    else: getattr(st, n)[i].copy_(mxfp4(one, rows, cols))
                if packed: st.pack({n: raw})
    return m, kept


def embed_rows(ckpt, tokens):
    """The embedding rows of `tokens` (a 1-D int tensor), on the CPU, reading only those."""
    u, back = tokens.unique(return_inverse=True); s = ckpt.file("embed.weight").get_slice("embed.weight"); return torch.stack([s[int(t)] for t in u]).float()[back]
