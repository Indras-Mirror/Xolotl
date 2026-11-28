#!/usr/bin/env python3
"""dspark_ref.py - numpy reference of ONE ERNIE-5.5 DSpark draft block, from an engine dump.

The engine (ernie_generate, ERNIE_DSPARK_DUMP=DIR) writes the committed main-hidden window (the trunk's layer 40/41/42
outputs, mHC-mean, [3*D] per row), its positions, the block (P, anchor, ids, drafts) and the per-stage taps of that
draft step.  This script rebuilds the same block from the FP8 masters, following SGLang's ernie55_dspark.py:

    main_x       = rms(feature_projection(mh), feature_norm)                      (context rows < P)
    ctx kv (s)   = rope_hca(rms(wkv_s(main_x), kv_norm_s), pos)                     last <= 128 committed rows
    x            = embed(block ids) x HC                                            block rows at P..P+B-1
    stage s      = ERNIE decoder layer, HCA attention WITHOUT the compressor; keys = [ctx kv | block kv], no mask
                   (the block is bidirectional), attention sinks
    head         = hc_head(mhc_contract) -> rms(norm) -> lm_head -> MultiMax; then the Markov chain from the anchor:
                   tok_t = argmax(base_t + w2 @ w1[tok_{t-1}]),  tok_{-1} = anchor

    python3 tools/ernie/dspark_ref.py SRC DUMPDIR [--out ref.npz]

It prints the reference drafts next to the engine's and, for every tap the engine dumped whose name it knows, the
relative error, so the first divergence shows.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ernie_ref as R  # noqa: E402
from ernie_ref import (D, HC, HEAD_DIM, N_HEAD, O_GROUPS, O_LORA, SWA, EPS, ErnieRef, hc_pre, hc_post,  # noqa: E402
                       rmsnorm, rope_apply, sigmoid, log)


def load_dump(d):
    man = json.load(open(os.path.join(d, "manifest.json")))["tensors"]
    out = {}
    for t in man:
        a = np.fromfile(os.path.join(d, t["file"]), np.float32)
        ne = [n for n in t["ne"]]
        shape = [n for n in reversed(ne)]
        while len(shape) > 1 and shape[0] == 1:
            shape = shape[1:]
        out[t["name"]] = a.reshape(shape)
    return out


class DSparkRef(ErnieRef):
    def __init__(self, src):
        super().__init__(src, n_layers=0)
        self.stage = None

    def layer_weights(self, s):
        p = f"model.mtp.{s}."
        T = {}
        T["attn_norm"] = self.g1(p + "input_layernorm.weight")
        T["ffn_norm"] = self.g1(p + "post_attention_layernorm.weight")
        T["hc_attn"] = self._hc(p, "self_attention")
        T["hc_ffn"] = self._hc(p, "mlp")
        a = p + "self_attn."
        T["sinks"] = self.g1(a + "core_attention.attn_sink")
        T["vha_u"] = self.g(a + "vha_postmix_U")
        T["vha_v"] = self.g(a + "vha_postmix_V")
        T["q_a"] = self.g(a + "linear_q_down_proj.weight")
        T["q_a_norm"] = self.g1(a + "q_layernorm.weight")
        T["q_b"] = self.g(a + "linear_q_up_proj.weight")
        T["kv_w"] = self.g(a + "linear_kv_proj.weight")
        T["kv_norm"] = self.g1(a + "kv_layernorm.weight")
        T["wo_a"] = self.g(a + "linear_o_group_proj").reshape(O_GROUPS, O_LORA, -1)
        T["wo_b"] = self.g(a + "o_proj.weight")
        T["o_gate"] = self.g(a + "gate_proj.weight")
        b = p + "block_sparse_moe."
        T["router0"] = self.g(b + "gate.weight")
        T["router1"] = self.g(b + "gate.weight_1")
        T["exp_bias"] = self.g1(b + "e_score_correction_bias")
        T["exp_scale"] = self.g1(b + "gate.routed_scaling_factor_param")
        T["fc1"] = self.g(b + "fc1_latent_proj.weight")
        T["fc2"] = self.g(b + "fc2_latent_proj.weight")
        T["latent_norm"] = self.g1(b + "latent_norm.weight")
        T["sh_gate"] = self.g(b + "shared_experts.w1.weight")
        T["sh_down"] = self.g(b + "shared_experts.w2.weight")
        T["sh_up"] = self.g(b + "shared_experts.w3.weight")
        return T

    def _hc(self, p, kind):
        q = p + f"{kind}_hyper_connection."
        fn = self.g(q + "mapping_proj.weight").T.astype(np.float32)
        base = self.g1(q + "bias")
        scale = np.array([self.g1(q + "alpha_pre")[0], self.g1(q + "alpha_post")[0], self.g1(q + "alpha_res")[0]],
                         np.float32)
        return fn, scale, base

    def expert(self, il, e, role):
        return self.g(f"model.mtp.{il}.block_sparse_moe.experts.{e}.{role}.weight")

    # draft attention: [ctx kv | block kv], no causal mask inside the block, sinks, no compressor
    def draft_attention(self, s, cur, T, positions, ctx_kv, cap):
        nt = cur.shape[0]
        q_a = cur @ T["q_a"].T
        q_c = rmsnorm(q_a, T["q_a_norm"])
        gate = sigmoid(q_c @ T["o_gate"].T)
        q = (q_c @ T["q_b"].T).reshape(nt, N_HEAD, HEAD_DIM)
        q = q * (1.0 / np.sqrt(np.mean(q * q, axis=-1, keepdims=True) + EPS))
        q = rope_apply(q, positions, self.inv_hca)
        cap[f"q-{s}"] = q
        kv = rmsnorm(cur @ T["kv_w"].T, T["kv_norm"])
        kv = rope_apply(kv[:, None, :], positions, self.inv_hca)[:, 0, :]
        cap[f"kv-{s}"] = kv
        allk = np.concatenate([ctx_kv, kv], axis=0)
        S = np.einsum("thd,jd->thj", q, allk, optimize=True) * (1.0 / math.sqrt(HEAD_DIM))
        sink = T["sinks"].astype(np.float32)
        m = np.maximum(np.max(S, axis=-1), sink[None, :])
        E = np.exp(S - m[..., None])
        den = np.sum(E, axis=-1) + np.exp(sink[None, :] - m)
        out = (np.einsum("thj,jd->thd", E, allk, optimize=True) / den[..., None]).astype(np.float32)
        cap[f"attn_hca-{s}"] = out
        out = rope_apply(out, positions, self.inv_hca, inverse=True)
        m_vha = np.eye(N_HEAD, dtype=np.float32) + T["vha_v"] @ T["vha_u"].T
        mixed = np.einsum("hg,tgd->thd", m_vha, out, optimize=True).astype(np.float32)
        grouped = mixed.reshape(nt, O_GROUPS, (N_HEAD // O_GROUPS) * HEAD_DIM)
        oa = np.einsum("tgi,goi->tgo", grouped, T["wo_a"], optimize=True).astype(np.float32).reshape(nt, -1)
        cap[f"attn_wo_a-{s}"] = oa
        o = (oa * gate) @ T["wo_b"].T
        cap[f"attn_out-{s}"] = o
        return o.astype(np.float32)

    def draft_block(self, mh, mh_pos, P, block_ids, anchor, cap, n_stages=3):
        keep = (mh_pos < P) & (mh_pos >= P - SWA)
        mh, cpos = mh[keep], mh_pos[keep].astype(np.int64)
        log(f"context rows {len(cpos)}: positions {cpos.min() if len(cpos) else '-'}..{cpos.max() if len(cpos) else '-'}, P={P}")
        fp = self.g("model.mtp.feature_projection.weight")
        main_x = rmsnorm(mh @ fp.T, self.g1("model.mtp.feature_norm.weight"))
        cap["main_x"] = main_x
        del fp
        B = len(block_ids)
        positions = np.arange(P, P + B, dtype=np.int64)
        emb = np.stack([self.store.f32("model.embed_tokens.weight", int(t), int(t) + 1).reshape(D) for t in block_ids])
        if os.environ.get("DSPARK_REF_ZERO_NOISE") == "1":   # what a quantized token_embd gives the noise token (norm 3e-5 -> 0)
            emb[np.asarray(block_ids) != block_ids[0]] = 0.0
        x = np.repeat(emb[:, None, :], HC, axis=1).astype(np.float32)
        for s in range(n_stages):
            T = self.layer_weights(s)
            ctx_kv = rmsnorm(main_x @ T["kv_w"].T, T["kv_norm"])
            ctx_kv = rope_apply(ctx_kv[:, None, :], cpos, self.inv_hca)[:, 0, :]
            cap[f"ctx_kv-{s}"] = ctx_kv
            residual = x
            cur, post, comb = hc_pre(x, *T["hc_attn"])
            cap[f"hc_attn_pre-{s}"] = cur
            cur = rmsnorm(cur, T["attn_norm"])
            cap[f"attn_norm-{s}"] = cur
            cur = self.draft_attention(s, cur, T, positions, ctx_kv, cap)
            x = hc_post(cur, residual, post, comb)
            residual = x
            cur, post, comb = hc_pre(x, *T["hc_ffn"])
            cap[f"hc_ffn_pre-{s}"] = cur
            cur = rmsnorm(cur, T["ffn_norm"])
            cap[f"ffn_norm-{s}"] = cur
            cur = self.latent_moe(s, cur, T, cap)
            x = hc_post(cur, residual, post, comb)
            cap[f"l_last-{s}"] = x
            log(f"stage {s} done")
        # head
        fn = self.g("model.mtp.mhc_contract.hc_head_fn")      # stored [HC*D, HC]
        if fn.shape[0] == HC * D:
            fn = fn.T
        base = self.g1("model.mtp.mhc_contract.hc_head_base")
        scale = self.g1("model.mtp.mhc_contract.hc_head_scale")[0]
        flat = x.reshape(B, HC * D)
        rms = np.sqrt(np.mean(flat * flat, axis=-1)) + EPS
        mixes = (flat @ fn.T) / rms[:, None]
        pre = sigmoid(mixes * scale + base) + float(self.cfg.get("hc_eps", 1e-6))
        h = np.einsum("th,thd->td", pre, x).astype(np.float32)
        cap["hc_head"] = h
        h = rmsnorm(h, self.g1("model.mtp.norm.weight"))
        log("lm_head ...")
        lm = self.store.f32("lm_head.weight")
        logits = h @ lm.T
        del lm
        r = self.g1("model.lm_head.multimax_ranges")
        t = self.g1("model.lm_head.multimax_ts")
        relu = lambda z: np.maximum(z, 0)
        mm = (logits + t[0] * relu(r[0] - logits) + t[1] * relu(logits - r[1])
              + t[2] * relu(r[2] - logits) ** 2 + t[3] * relu(logits - r[3]) ** 2)
        cap["base_logits"] = mm.astype(np.float32)
        w1 = self.g("model.mtp.markov_head.markov_w1.weight")   # [rank, V]
        w2 = self.g("model.mtp.markov_head.markov_w2.weight")   # [V, rank]
        prev, drafts, nomk = anchor, [], []
        for k in range(B):
            lt = mm[k] + w2 @ w1[:, prev]
            prev = int(np.argmax(lt))
            drafts.append(prev)
            nomk.append(int(np.argmax(mm[k])))
        return drafts, nomk


def rel(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    if a.size != b.size:
        return f"size {a.size} vs {b.size}"
    return f"rel {np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30):.4g}  cos {a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30):.6f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dump")
    ap.add_argument("--out")
    a = ap.parse_args()
    dm = load_dump(a.dump)
    blk = dm["dspark_block"].astype(np.int64)
    P, anchor = int(blk[0]), int(blk[1])
    B = (len(blk) - 2) // 2
    ids, eng = blk[2:2 + B], blk[2 + B:]
    mh = dm["dspark_mh_window"].reshape(-1, 3 * D)
    pos = dm["dspark_mh_pos"].astype(np.int64).ravel()
    log(f"P={P} anchor={anchor} block={ids.tolist()} engine drafts={eng.tolist()} window rows={len(pos)}")
    ref = DSparkRef(a.src)
    cap = {}
    drafts, nomk = ref.draft_block(mh, pos, P, ids, anchor, cap)
    print("engine drafts   ", eng.tolist())
    print("reference drafts", drafts)
    print("ref no-Markov   ", nomk)
    for name in sorted(dm):
        if name.startswith("dspark_"):
            continue
        if name in cap:
            print(f"  {name:28s} {rel(cap[name], dm[name])}")
        else:
            print(f"  {name:28s} (no ref) shape {dm[name].shape}")
    if a.out:
        np.savez(a.out, **cap)


if __name__ == "__main__":
    main()
