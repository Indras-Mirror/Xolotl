"""PyTorch (CPU, float32) reference forward of Mistral 5 Nano: the parity oracle for the engine's mistral5 port.

The formulas are those of Mistral's reference implementation (github.com/mistral/Mistral5-NemoChonk-Preview, Apache-2.0 code; the weights have their own license,
vllm/models/mistral/mistral_large5 and vllm/model_executor/models/pixtral.py), written as plain torch ops: wide
residual streams, gated DeltaProduct mixers, sparse MQA with its FP8 indexer and FP8 KV rows, the shortcut latent MoE, the MTP
block and the Pixtral encoder. The streams and every activation stay float32.

Weights come from a .basalt pack (`--pack`: the engine's own weights, MXFP8 dequantized) or from the release itself
(`--checkpoint`: BF16 dense weights, the projections with block scales rounded to MXFP8 under them as the reference
implementation does on load). The routed experts are the release's MXFP4 in both.

    python tools/mistral5_reference.py --pack M.basalt --tokens 1,2,3 --generate 32           # greedy tokens
    python tools/mistral5_reference.py --pack M.basalt --cases cases.json --out ref.json       # prompts -> greedy ids
    python tools/mistral5_reference.py --pack M.basalt --tokens ... --logits-out L.npy         # every row's logits
    python tools/mistral5_reference.py --pack M.basalt --tokens ... --dump DIR                 # per-sublayer streams
    python tools/mistral5_reference.py --pack M.basalt --image IMG.npy --embeds-out E.npy      # vision rows

Needs torch and numpy.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import struct
import sys
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "convert"))

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


def _e4m3_table() -> torch.Tensor:
    t = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)
    return torch.nan_to_num(t, nan=0.0)


E4M3 = _e4m3_table()


def mxfp8_dequant(raw: np.ndarray, rows: int, cols: int) -> torch.Tensor:
    b = torch.from_numpy(raw.reshape(rows, cols // 128, 132).copy())
    sc = b[:, :, :4].to(torch.int32) - 127
    codes = E4M3[b[:, :, 4:].to(torch.int64)].reshape(rows, cols // 128, 4, 32)
    return (codes * torch.pow(2.0, sc.to(torch.float32))[..., None]).reshape(rows, cols)


def mxfp4_dequant(raw: np.ndarray, rows: int, cols: int) -> torch.Tensor:
    b = torch.from_numpy(raw.reshape(rows, cols // 32, 17).copy())
    s = torch.pow(2.0, b[:, :, 0].to(torch.float32) - 127)
    q = b[:, :, 1:].to(torch.int64)
    v = torch.cat([E2M1[q & 15], E2M1[q >> 4]], dim=-1)
    return (v * s[..., None]).reshape(rows, cols)


def fp8_round(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-448, 448).to(torch.float8_e4m3fn).to(torch.float32)


def pow2_scale(amax: torch.Tensor) -> torch.Tensor:
    """The smallest power of two >= amax / 448 (zero stays zero), as the release's FP8 rows round it."""
    s = (amax / 448.0).to(torch.float32)
    bits = s.view(torch.int32)
    up = ((bits + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    return torch.where(s == 0, torch.zeros_like(s), up)


def fp8_rows(x: torch.Tensor, group: int) -> torch.Tensor:
    """x [..., n] rounded to E4M3 per `group` values under a power-of-two scale (the release's FP8 KV and indexer)."""
    shp = x.shape
    g = x.reshape(*shp[:-1], shp[-1] // group, group)
    s = pow2_scale(g.abs().amax(-1, keepdim=True))
    inv = torch.where(s == 0, torch.zeros_like(s), 1.0 / s)
    return (fp8_round(g * inv) * s).reshape(shp)


def rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def layer_norm(x, w, b, eps):
    m = x.mean(-1, keepdim=True)
    v = (x - m).pow(2).mean(-1, keepdim=True)
    return (x - m) * torch.rsqrt(v + eps) * w + b


def relu2(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.relu(cap * torch.tanh(x / cap)).square()


# ---------------------------------------------------------------------------------------------------- weights


class PackWeights:
    """Tensors of a .basalt pack by Basalt name, as float32 (MXFP8 and BF16 widened)."""

    def __init__(self, path: str):
        from model_file import ModelFile
        self.mf = ModelFile(path)
        self.meta = json.loads(self.mf.read("meta"))
        self.kv = self.meta["gguf_kv"]
        self.tens = self.meta["tensors"]
        self.gpath, self.goff, _ = self.mf.at("gguf")
        self.epath, self.eoff, self.esize = self.mf.at("experts")
        lay = self.mf.read("experts.layout").decode().splitlines()
        self.elayers = {}
        for line in lay:
            if line.startswith("#") or not line.strip():
                continue
            l, gu, d, off, blob = (int(x) for x in line.split())
            self.elayers[l] = (off, blob)
        self.emap = np.memmap(self.epath, dtype=np.uint8, mode="r", offset=self.eoff, shape=(self.esize,))
        self.gmap = np.memmap(self.gpath, dtype=np.uint8, mode="r")

    def has(self, name):
        return name in self.tens

    def get(self, name: str) -> torch.Tensor:
        t = self.tens[name]
        shape = list(reversed(t["shape"]))
        raw = np.asarray(self.gmap[self.goff + t["offset"]:self.goff + t["offset"] + t["bytes"]])
        if t["type"] == "F32":
            return torch.from_numpy(raw.view("<f4").copy()).reshape(shape)
        if t["type"] == "BF16":
            u = torch.from_numpy(raw.view("<u2").astype(np.int32) << 16)
            return u.view(torch.float32).reshape(shape)
        if t["type"] == "MXFP8":
            return mxfp8_dequant(raw, shape[0], int(np.prod(shape[1:])))
        raise ValueError(f"{name}: type {t['type']}")

    def embed_rows(self, ids) -> torch.Tensor:
        t = self.tens["token_embd"]
        H = t["shape"][0]
        out = []
        for i in ids:
            o = self.goff + t["offset"] + int(i) * H * 2
            u = torch.from_numpy(np.asarray(self.gmap[o:o + 2 * H]).view("<u2").astype(np.int32) << 16)
            out.append(u.view(torch.float32))
        return torch.stack(out)

    def expert(self, layer: int, e: int, latent: int, ff: int):
        off, blob = self.elayers[layer]
        b = np.asarray(self.emap[off + e * blob: off + (e + 1) * blob])
        up_bytes = ff * (latent // 32 * 17)
        return mxfp4_dequant(b[:up_bytes], ff, latent), mxfp4_dequant(b[up_bytes:], latent, ff)


class CheckpointWeights(PackWeights):
    """The same names read from the release: BF16 as stored, the projections with block scales rounded to MXFP8 under
    them (as the reference implementation's loader does), the experts from a pack (identical bytes)."""

    def __init__(self, ckdir: str, pack: str):
        super().__init__(pack)
        import checkpoint_mistral5 as M
        self.M = M
        self.ck = M.Checkpoint(ckdir)
        g = M.Geometry(self.ck.params)
        self.plan = {n: (ty, shp, fn) for n, ty, shp, fn, _ in M.Plan(self.ck, g, vision=True).items}

    def get(self, name):
        ty, shp, fn = self.plan[name]
        if ty != "MXFP8":
            return super().get(name)
        _, srcs, rows, cols, own = fn
        parts = []
        for s in srcs:
            w = torch.from_numpy(self.ck.values(s))
            if own:
                parts.append(w)
                continue
            sc = torch.from_numpy(self.ck.values(s.replace(".weight", ".qscale_weight")))
            q = fp8_round((w.reshape(w.shape[0], -1, 32) / sc[..., None]).reshape(w.shape))
            parts.append((q.reshape(w.shape[0], -1, 32) * sc[..., None]).reshape(w.shape))
        return torch.cat(parts, 0)


# ---------------------------------------------------------------------------------------------------- model


class Config:
    def __init__(self, kv: dict):
        A = "mistral5."
        self.pattern = kv[A + "layer_pattern"]
        self.H = kv[A + "embedding_length"]
        self.eps = kv[A + "attention.layer_norm_rms_epsilon"]
        self.n_head = kv[A + "attention.head_count"]
        self.head_dim = kv[A + "attention.key_length"]
        self.idx_heads = kv[A + "attention.indexer.head_count"]
        self.idx_dim = kv[A + "attention.indexer.key_length"]
        self.topk = kv[A + "attention.indexer.top_k"]
        self.idx_eps = kv[A + "attention.indexer.layer_norm_epsilon"]
        self.gh = kv[A + "gdp.head_count"]
        self.gk = kv[A + "gdp.key_length"]
        self.gv = kv[A + "gdp.value_length"]
        self.gn = kv[A + "gdp.householder_count"]
        self.gconv = kv[A + "gdp.conv_kernel"]
        self.streams = kv[A + "residual.stream_count"]
        self.max_forget = kv[A + "residual.max_forget"]
        self.n_expert = kv[A + "expert_count"]
        self.top_k = kv[A + "expert_used_count"]
        self.ff_exp = kv[A + "expert_feed_forward_length"]
        self.latent = kv[A + "expert_latent_length"]
        self.routed_scale = kv[A + "expert_weights_scale"]
        self.cap = kv[A + "activation_clamp"]
        self.vocab = kv[A + "vocab_size"]
        self.mtp_depth = kv.get(A + "nextn_depth", 0)
        self.blocks = []   # (mixer sublayer, kind, moe layer index or -1)
        moe_i = 0
        i = 0
        while i < len(self.pattern):
            c = self.pattern[i]
            kind = {"M": "gdp", "*": "sdsa", "-": "mlp"}[c]
            moe = -1
            if c in "M*" and i + 1 < len(self.pattern) and self.pattern[i + 1] == "E":
                moe = moe_i
                moe_i += 1
            self.blocks.append((i, kind, moe))
            i += 2 if moe >= 0 else 1
        self.n_moe = moe_i


class Cache:
    def __init__(self, cfg: Config):
        self.pos = 0
        self.conv = {}    # sublayer -> [K-1, channels]
        self.state = {}   # sublayer -> [heads, v, k]
        self.k, self.v, self.ik = {}, {}, {}   # sublayer -> list of rows


class Reference:
    def __init__(self, w: PackWeights, fp8_kv: bool = True, cache_mb: int = 6000):
        self.w = w
        self.c = Config(w.kv)
        self.fp8_kv = fp8_kv
        self._t = {}
        self._experts = OrderedDict()
        self._cache_cap = max(16, cache_mb * (1 << 20) // (2 * 4 * self.c.latent * self.c.ff_exp))
        self.dump = None

    def t(self, name):
        if name not in self._t:
            self._t[name] = self.w.get(name)
        return self._t[name]

    def expert(self, layer, e):
        key = (layer, e)
        if key in self._experts:
            self._experts.move_to_end(key)
            return self._experts[key]
        v = self.w.expert(layer, e, self.c.latent, self.c.ff_exp)
        self._experts[key] = v
        if len(self._experts) > self._cache_cap:
            self._experts.popitem(last=False)
        return v

    # ---- residual ports
    def read(self, streams, logit):
        f = torch.sigmoid(self.t(logit))
        return torch.einsum("s,tsh->th", f, streams)

    def write(self, streams, update, b):
        wr = 2.0 * torch.sigmoid(self.t(b + "_write"))
        ret = 1.0 - self.c.max_forget * torch.sigmoid(-self.t(b + "_retain"))
        return streams * ret[None, :, None] + update[:, None, :] * wr[None, :, None]

    # ---- mixers
    def gdp(self, b, x, cache: Cache, L):
        c = self.c
        T = x.shape[0]
        proj = x @ self.t(b + "gdp_in").T
        nq, nk, nv = c.gh * c.gk, c.gh * c.gn * c.gk, c.gh * c.gn * c.gv
        conv_in, gate = proj[:, :nq + nk + nv], proj[:, nq + nk + nv:]
        ab = x @ self.t(b + "gdp_ab").T
        a, beta = ab[:, :c.gh], ab[:, c.gh:c.gh + c.gh * c.gn]
        hist = cache.conv.get(L)
        if hist is None:
            hist = torch.zeros(c.gconv - 1, conv_in.shape[1])
        full = torch.cat([hist, conv_in], 0)
        cw = self.t(b + "gdp_conv")   # [channels, K]
        conv = torch.zeros_like(conv_in)
        for j in range(c.gconv):
            conv += full[j:j + T] * cw[:, j]
        cache.conv[L] = full[-(c.gconv - 1):].clone()
        conv = F.silu(conv)
        q = conv[:, :nq].reshape(T, c.gh, c.gk)
        k = conv[:, nq:nq + nk].reshape(T, c.gh, c.gn, c.gk)
        v = conv[:, nq + nk:].reshape(T, c.gh, c.gn, c.gv)
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        g = -torch.exp(self.t(b + "gdp_a_log")) * F.softplus(a + self.t(b + "gdp_dt_bias"))
        bs = torch.sigmoid(beta.reshape(T, c.gh, c.gn))
        S = cache.state.get(L)
        if S is None:
            S = torch.zeros(c.gh, c.gv, c.gk)
        out = torch.empty(T, c.gh, c.gv)
        for t in range(T):
            S = S * torch.exp(g[t])[:, None, None]
            for j in range(c.gn):
                kk = k[t, :, j]
                r = v[t, :, j] - torch.einsum("hvk,hk->hv", S, kk)
                S = S + bs[t, :, j, None, None] * r[:, :, None] * kk[:, None, :]
            out[t] = torch.einsum("hvk,hk->hv", S, q[t]) / math.sqrt(c.gk)
        cache.state[L] = S
        y = out * F.silu(gate.reshape(T, c.gh, c.gv))
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + c.eps)
        y = y.reshape(T, -1) * self.t(b + "gdp_norm")
        return y @ self.t(b + "gdp_out").T

    def sdsa(self, b, x, cache: Cache, L, kv_fp8=None):
        c = self.c
        T = x.shape[0]
        kv_fp8 = self.fp8_kv if kv_fp8 is None else kv_fp8
        qkv = x @ self.t(b + "attn_qkv").T
        qd = c.n_head * c.head_dim
        q = qkv[:, :qd].reshape(T, c.n_head, c.head_dim)
        k, v = qkv[:, qd:qd + c.head_dim], qkv[:, qd + c.head_dim:]
        if kv_fp8:
            k, v = fp8_rows(k, 128), fp8_rows(v, 128)
        # indexer
        qi = layer_norm(x, self.t(b + "idx_q_norm"), self.t(b + "idx_q_norm_b"), c.idx_eps) @ self.t(b + "idx_q").T
        kw = x @ self.t(b + "idx_kw").T
        ki = layer_norm(kw[:, :c.idx_dim], self.t(b + "idx_k_norm"), self.t(b + "idx_k_norm_b"), c.idx_eps)
        wts = kw[:, c.idx_dim:c.idx_dim + c.idx_heads]
        qi = qi.reshape(T, c.idx_heads, c.idx_dim)
        qs = pow2_scale(qi.abs().amax(-1))
        qf = fp8_round(qi * torch.where(qs == 0, torch.zeros_like(qs), 1.0 / qs)[..., None])
        ks = pow2_scale(ki.abs().amax(-1))
        kf = fp8_round(ki * torch.where(ks == 0, torch.zeros_like(ks), 1.0 / ks)[..., None])
        wts = wts * qs * (c.idx_dim ** -0.5) * (c.idx_heads ** -0.5)
        K = torch.cat(cache.k.get(L, []) + [k], 0) if L in cache.k else k
        V = torch.cat(cache.v.get(L, []) + [v], 0) if L in cache.v else v
        KF = torch.cat([cache.ik[L][0], kf], 0) if L in cache.ik else kf
        KS = torch.cat([cache.ik[L][1], ks], 0) if L in cache.ik else ks
        cache.k[L], cache.v[L], cache.ik[L] = [K], [V], (KF, KS)
        n0 = K.shape[0] - T
        out = torch.empty(T, c.n_head, c.head_dim)
        for t in range(T):
            n = n0 + t + 1
            if n > c.topk:
                sc = torch.relu(torch.einsum("hd,sd->hs", qf[t], KF[:n])) * KS[:n]
                score = (wts[t][:, None] * sc).sum(0)
                sel = torch.topk(score, c.topk).indices
            else:
                sel = torch.arange(n)
            att = torch.einsum("hd,sd->hs", q[t], K[sel]) / math.sqrt(c.head_dim)
            out[t] = torch.softmax(att, -1) @ V[sel]
        return out.reshape(T, -1) @ self.t(b + "attn_out").T

    # ---- feed-forward
    def mlp(self, x, up, down):
        return relu2(x @ self.t(up).T, c := self.c.cap) @ self.t(down).T

    def routed(self, b, layer, x_in):
        c = self.c
        logits = x_in @ self.t(b + "moe_router").T
        scores = torch.sigmoid(logits)
        ids = torch.topk(scores + self.t(b + "moe_router_bias"), c.top_k, dim=-1).indices
        wts = scores.gather(1, ids)
        wts = wts / wts.sum(-1, keepdim=True) * c.routed_scale
        lat = x_in @ self.t(b + "moe_lat_down").T
        out = torch.zeros_like(lat)
        for t in range(x_in.shape[0]):
            for j in range(c.top_k):
                up, dn = self.expert(layer, int(ids[t, j]))
                out[t] += wts[t, j] * (relu2(up @ lat[t], c.cap) @ dn.T)
        out = rms(out, self.t(b + "moe_lat_norm"), c.eps)
        return out @ self.t(b + "moe_lat_up").T, ids

    # ---- forward
    def forward(self, ids, cache: Cache, embeds=None, return_hidden=False):
        """Rows of `ids` (or `embeds` rows where given: a dict row -> [H] tensor) through the model: logits [T, vocab]."""
        c = self.c
        x0 = self.w.embed_rows(ids)
        if embeds:
            for r, e in embeds.items():
                x0[r] = e
        T = x0.shape[0]
        streams = x0[:, None, :].repeat(1, c.streams, 1)
        for (L, kind, moe) in c.blocks:
            b = f"blk.{L}."
            if kind == "mlp":
                x = rms(self.read(streams, b + "ffn_read"), self.t(b + "ffn_norm"), c.eps)
                streams = self.write(streams, self.mlp(x, b + "ffn_up", b + "ffn_down"), b + "ffn")
                self._dump(L, streams)
                continue
            if moe >= 0:
                routed_in = rms(self.read(streams, b + "moe_read"), self.t(b + "moe_norm"), c.eps)
            x = rms(self.read(streams, b + "attn_read"), self.t(b + "attn_norm"), c.eps)
            y = self.gdp(b, x, cache, L) if kind == "gdp" else self.sdsa(b, x, cache, L)
            streams = self.write(streams, y, b + "attn")
            self._dump(L, streams)
            if moe >= 0:
                shared_in = rms(self.read(streams, b + "ffn_read"), self.t(b + "ffn_norm"), c.eps)
                routed, _ = self.routed(b, moe, routed_in)
                shared = self.mlp(shared_in, b + "shexp_up", b + "shexp_down")
                streams = self.write(streams, routed + shared, b + "ffn")
                self._dump(L + 1, streams)
        h = rms(self.read(streams, "readout"), self.t("output_norm"), c.eps)
        cache.pos += T
        logits = h @ self.t("output").T
        return (logits, h) if return_hidden else logits

    def _dump(self, L, streams):
        if self.dump is not None:
            self.dump[f"s{L}"] = streams.clone()

    # ---- MTP
    def mtp_step(self, tok_ids, hidden, cache: Cache):
        """One MTP block pass: rows of (token after position p, target hidden at p) -> (logits, hidden)."""
        c = self.c
        b = "mtp."
        e = rms(self.w.embed_rows(tok_ids), self.t(b + "enorm"), c.eps)
        h = rms(hidden, self.t(b + "hnorm"), c.eps)
        x = torch.cat([e, h], -1) @ self.t(b + "eh_proj").T
        routed_in = rms(x, self.t(b + "moe_norm"), c.eps)
        a = self.sdsa(b, rms(x, self.t(b + "attn_norm"), c.eps), cache, "mtp", kv_fp8=False)
        res = x + a
        shared = self.mlp(rms(res, self.t(b + "ffn_norm"), c.eps), b + "shexp_up", b + "shexp_down")
        routed, _ = self.routed(b, c.n_moe, routed_in)
        h2 = rms(routed + shared + res, self.t(b + "norm"), c.eps)
        return h2 @ self.t("output").T, h2

    # ---- vision
    def vision(self, img: torch.Tensor) -> torch.Tensor:
        """A preprocessed image [3, H, W] (H, W multiples of patch * merge) -> its merged rows [n, H_model]."""
        kv = self.w.kv
        A = "mistral5.vision."
        W, heads, ps = kv[A + "embedding_length"], kv[A + "head_count"], kv[A + "patch_size"]
        m, theta, nl = kv[A + "spatial_merge_size"], kv[A + "rope.freq_base"], kv[A + "block_count"]
        F_ = kv[A + "feed_forward_length"]
        hp, wp = img.shape[1] // ps, img.shape[2] // ps
        x = F.conv2d(img[None], self.t("v.patch_embd"), stride=ps)[0]   # [W, hp, wp]
        x = x.reshape(W, -1).T
        x = rms(x, self.t("v.ln_pre"), 1e-5)
        hd = W // heads
        freqs = 1.0 / (theta ** (torch.arange(0, hd, 2).float() / hd))
        fh = torch.outer(torch.arange(hp).float(), freqs[::2])
        fw = torch.outer(torch.arange(wp).float(), freqs[1::2])
        ang = torch.cat([fh[:, None, :].repeat(1, wp, 1), fw[None, :, :].repeat(hp, 1, 1)], -1).reshape(hp * wp, hd // 2)
        cos, sin = torch.cos(ang), torch.sin(ang)

        def rope(t):
            t = t.reshape(t.shape[0], heads, hd // 2, 2)
            a, b_ = t[..., 0], t[..., 1]
            return torch.stack([a * cos[:, None] - b_ * sin[:, None], a * sin[:, None] + b_ * cos[:, None]], -1).reshape(
                t.shape[0], heads, hd)
        for l in range(nl):
            b = f"v.blk.{l}."
            h = rms(x, self.t(b + "attn_norm"), 1e-5)
            qkv = h @ self.t(b + "attn_qkv").T
            q, k, v = qkv[:, :W], qkv[:, W:2 * W], qkv[:, 2 * W:]
            q, k = rope(q), rope(k)
            v = v.reshape(-1, heads, hd)
            att = torch.softmax(torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(hd), -1)
            o = torch.einsum("hqk,khd->qhd", att, v).reshape(-1, W)
            x = x + o @ self.t(b + "attn_out").T
            h = rms(x, self.t(b + "ffn_norm"), 1e-5)
            gu = h @ self.t(b + "ffn_gate_up").T
            x = x + (F.silu(gu[:, :F_]) * gu[:, F_:]) @ self.t(b + "ffn_down").T
        x = rms(x, self.t("v.pre_proj_norm"), self.c.eps)
        grid = x.reshape(hp, wp, W).permute(2, 0, 1)[None]
        u = F.unfold(grid, kernel_size=m, stride=m).reshape(W * m * m, -1).T
        x = u @ self.t("v.merger").T
        x = F.gelu(x @ self.t("v.adapter_in").T, approximate="tanh")
        return x @ self.t("v.adapter_out").T


def greedy(ref: Reference, prompt, n, embeds=None, logits_out=None, margins=None):
    """`n` greedy ids after the prompt; `margins` (a list) takes each step's top-1 minus top-2 logit."""
    cache = Cache(ref.c)
    lg = ref.forward(prompt, cache, embeds=embeds)
    rows = [lg[-1]]
    out = [int(torch.argmax(lg[-1]))]
    for _ in range(n - 1):
        lg = ref.forward([out[-1]], cache)
        rows.append(lg[-1])
        out.append(int(torch.argmax(lg[-1])))
    if margins is not None:
        for r in rows:
            t = torch.topk(r, 2).values
            margins.append(float(t[0] - t[1]))
    if logits_out:
        np.save(logits_out, torch.stack(rows).numpy())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--checkpoint", help="the release directory: dense weights from it instead of the pack")
    ap.add_argument("--tokens", help="comma-separated prompt ids")
    ap.add_argument("--cases", help="JSON list of {name, ids} prompts")
    ap.add_argument("--generate", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--logits-out", help="the prompt's rows' logits (with --tokens), or the generated rows' (with --generate)")
    ap.add_argument("--dump", help="directory: per-sublayer streams of the prompt (npz)")
    ap.add_argument("--image", help="a preprocessed image [3, H, W] float32 .npy")
    ap.add_argument("--embeds-out")
    ap.add_argument("--bf16-kv", action="store_true", help="keep K/V float instead of the release's FP8 rows")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    w = CheckpointWeights(a.checkpoint, a.pack) if a.checkpoint else PackWeights(a.pack)
    ref = Reference(w, fp8_kv=not a.bf16_kv)
    if a.image:
        e = ref.vision(torch.from_numpy(np.load(a.image)).float())
        np.save(a.embeds_out, e.numpy())
        print(f"vision rows {tuple(e.shape)}")
        return
    if a.cases:
        cases = json.loads(pathlib.Path(a.cases).read_text())
        res = []
        for cs in cases:
            margins = []
            ids = greedy(ref, cs["ids"], a.generate, margins=margins)
            res.append({"name": cs.get("name", ""), "ids": ids, "margins": margins})
            print(cs.get("name", ""), ids[:16], flush=True)
            if a.out:
                pathlib.Path(a.out).write_text(json.dumps(res))
        return
    ids = [int(x) for x in a.tokens.split(",")]
    if a.dump:
        ref.dump = {}
    if a.generate:
        out = greedy(ref, ids, a.generate, logits_out=a.logits_out)
        print(",".join(map(str, out)))
        if a.out:
            pathlib.Path(a.out).write_text(json.dumps(out))
    else:
        lg = ref.forward(ids, Cache(ref.c))
        if a.logits_out:
            np.save(a.logits_out, lg.numpy())
        print("argmax", torch.argmax(lg, -1).tolist())
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)
        np.savez(os.path.join(a.dump, "streams.npz"), **{k: v.numpy() for k, v in ref.dump.items()})


if __name__ == "__main__":
    main()
