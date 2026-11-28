#!/usr/bin/env python3
"""Reference nomic-embed-text-v1.5 forward (f32, torch CPU) straight from the HF safetensors.

nomic-bert: word + token_type(0) embeddings -> LayerNorm; 12 post-norm layers of
  x = LN1(x + out_proj(attn(rope(Wqkv x))));  x = LN2(x + fc2(fc11(x) * silu(fc12(x))))
rotary on the full head dim (NeoX halves, base 1000), bidirectional, no biases; mean pool + L2 normalise.
Usage: nomic_ref.py MODEL_DIR "text" ...   (prints first dims + norms); importable: NomicRef(dir).embed(texts)
"""
import json, sys, math
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

class NomicRef:
    def __init__(self, d, max_len=2048):
        self.w = load_file(f"{d}/model.safetensors")
        self.cfg = json.load(open(f"{d}/config.json"))
        self.tok = Tokenizer.from_file(f"{d}/tokenizer.json")
        self.tok.no_padding(); self.tok.enable_truncation(max_len)
        self.H, self.nh, self.L = 768, 12, 12
        self.base = float(self.cfg.get("rotary_emb_base", 1000))

    def lin(self, x, name):  # override to simulate quantised matmuls
        return x @ self.w[name].T

    def tokenize(self, text):
        return self.tok.encode(text).ids

    def rope(self, x):  # x: [T, nh, hd]
        T, nh, hd = x.shape
        inv = 1.0 / (self.base ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
        ang = torch.arange(T, dtype=torch.float64)[:, None] * inv[None, :]
        cos, sin = ang.cos().float()[:, None, :], ang.sin().float()[:, None, :]
        x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    @torch.no_grad()
    def hidden(self, ids):
        w, H, nh = self.w, self.H, self.nh
        hd = H // nh
        ln = lambda x, p: torch.nn.functional.layer_norm(x, (H,), w[p + ".weight"], w[p + ".bias"], 1e-12)
        x = w["embeddings.word_embeddings.weight"][ids] + w["embeddings.token_type_embeddings.weight"][0]
        x = ln(x, "emb_ln")
        T = len(ids)
        for l in range(self.L):
            p = f"encoder.layers.{l}."
            qkv = self.lin(x, p + "attn.Wqkv.weight")
            q, k, v = qkv.split(H, dim=-1)
            q = self.rope(q.view(T, nh, hd)); k = self.rope(k.view(T, nh, hd)); v = v.view(T, nh, hd)
            s = torch.einsum("thd,shd->hts", q, k) / math.sqrt(hd)
            a = torch.einsum("hts,shd->thd", s.softmax(-1), v).reshape(T, H)
            x = ln(x + self.lin(a, p + "attn.out_proj.weight"), p + "norm1")
            up = self.lin(x, p + "mlp.fc11.weight")
            gate = self.lin(x, p + "mlp.fc12.weight")
            x = ln(x + self.lin(up * torch.nn.functional.silu(gate), p + "mlp.fc2.weight"), p + "norm2")
        return x

    def embed(self, texts):
        out = []
        for t in texts:
            e = self.hidden(self.tokenize(t)).mean(0)
            out.append(e / e.norm())
        return torch.stack(out)

if __name__ == "__main__":
    torch.set_num_threads(2)
    r = NomicRef(sys.argv[1])
    for t in sys.argv[2:]:
        e = r.embed([t])[0]
        print(len(r.tokenize(t)), [round(v, 5) for v in e[:6].tolist()])
