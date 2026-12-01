#!/usr/bin/env python3
"""Looped-Qwen3.8-27B adapter (safetensors, sliderforthewin/Looped-Qwen3.8-27B, MIT) -> xolotl-dense `--looped` GGUF.

The engine runs the layer plan [0, cs) + T x [cs, ce) + [ce, n) (dense_loop_plan, one KV/GDN state per execution) and
this file supplies, for ONE fixed T (everything pass-dependent is folded here, so the engine does no gate math):
  loop.ws.{norm_s,norm_a}            [E]           WorkspaceEntry RMSNorms (plain weight, eps 1e-5)
  loop.ws.entry_a [R, 2E], loop.ws.entry_b [E, R]
  loop.ws.p{p}.tg  = tanh(g_state_base + g_state_pass[pi] + g_state_rem[ri])        [E]   p = 1..T-1
  loop.ws.p{p}.gm  =       g_mix_base  + g_mix_pass[pi]   + g_mix_rem[ri]          [E]
  loop.mix.{i}.{norm, mix_a [R,E], mix_b [E,R]},  loop.mix.{i}.p{p}.{g, dk}         i = 0..ce-cs-1
  blk.{L}.{proj}.weight.lora_a [r, n_in]                          (core: shared by passes; coda: its own)
  blk.{L}.{proj}.weight.p{p}.lora_b [n_out, r]  = B * scale * (1 + pass_delta[pi] + rem_delta[ri])   core, pass p
  blk.{L}.{proj}.weight.coda.lora_b [n_out, r]  = B * scale                                           coda layers
pi = min(p-1, max_slot), ri = min(T-1-p, max_slot), max_slot = T_max - 2 (looped_qwen38.py _clamp_slot).
GGUF layout: GDN value heads are TILED in qwen35 GGUFs (llama.cpp _reorder_v_heads; checked on Swift-1.5-27B:
ssm_alpha == tiled(HF in_proj_a), max diff 6e-5), so the V rows of in_proj_qkv's B, the rows of in_proj_a/b's B and
the columns of out_proj's A are permuted the same way here.
"""
import argparse, json, math, sys
import numpy as np
from safetensors.numpy import load_file

import os as _os, pathlib as _pl; sys.path.insert(0, _os.environ.get("GGUF_PY", str(_pl.Path(__file__).resolve().parents[2] / "third_party/llama.cpp/gguf-py")))
import gguf  # noqa: E402

PROJ = {  # HF name -> GGUF base name
    "linear_attn.in_proj_qkv": "attn_qkv", "linear_attn.in_proj_a": "ssm_alpha", "linear_attn.in_proj_b": "ssm_beta",
    "linear_attn.out_proj": "ssm_out", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
}
NK, NV, HK, HV = 16, 48, 128, 128          # Qwen3.8-27B linear attention geometry


def tiled(t, dim, head_dim):
    """llama.cpp _reorder_v_heads: grouped-by-K-head -> tiled, along `dim`."""
    shape = list(t.shape)
    ns = shape[:dim] + [NK, NV // NK, head_dim] + shape[dim + 1:]
    p = list(range(len(ns)))
    p[dim], p[dim + 1] = p[dim + 1], p[dim]
    return np.ascontiguousarray(t.reshape(ns).transpose(p).reshape(shape))


def fix_layout(hf, a, b):
    if hf == "linear_attn.in_proj_qkv":
        q = 2 * NK * HK
        b = np.concatenate([b[:q], tiled(b[q:], 0, HV)], 0)
    elif hf in ("linear_attn.in_proj_a", "linear_attn.in_proj_b"):
        b = tiled(b, 0, 1)
    elif hf == "linear_attn.out_proj":
        a = tiled(a, 1, HV)
    return a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("meta"); ap.add_argument("out")
    ap.add_argument("--T", type=int, required=True)
    ap.add_argument("--omega", type=float, default=0.0, help="LoopCD-Hidden strength (0 = off; vLLM default 0.15 at T>=3)")
    ap.add_argument("--cd-ref", choices=["prev", "first"], default="prev")
    ap.add_argument("--zero", action="store_true", help="identity test: all gates + LoRA B zero -> T passes == stock logits")
    a = ap.parse_args()
    W = load_file(a.ckpt)
    lc = json.load(open(a.meta))["loop_config"]
    tmax = json.load(open(a.meta)).get("T_max", lc["num_passes"])
    cs, ce, T = lc["core_start"], lc["core_end"], a.T
    scale = lc["lora_alpha"] / lc["lora_rank"]
    max_slot = max(0, tmax - 2)
    assert lc["mode"] == "gated_workspace" and 2 <= T <= 8
    w = gguf.GGUFWriter(a.out, "qwen35")
    w.add_type("adapter"); w.add_string("adapter.type", "looped")
    for k, v in (("loop.core_start", cs), ("loop.core_end", ce), ("loop.passes", T), ("loop.t_max", tmax)):
        w.add_uint32(k, v)
    w.add_float32("loop.omega", a.omega); w.add_string("loop.cd_ref", a.cd_ref)
    w.add_string("general.name", f"Looped-Qwen3.8-27B adapter T={T} ({a.ckpt.split('/')[-1]})")
    f32 = lambda x: np.ascontiguousarray(x, dtype=np.float32)
    ZERO_OK = (".norm", "norm_s", "norm_a", "entry_a", "entry_b", "mix_a", "mix_b", "lora_a")
    put = lambda n, x: w.add_tensor(n, f32(x) * (0.0 if a.zero and not n.endswith(ZERO_OK) else 1.0))
    sl = lambda p: (min(p - 1, max_slot), min(T - 1 - p, max_slot))
    ws = "workspace_entry."
    put("loop.ws.norm_s", W[ws + "norm_s.weight"]); put("loop.ws.norm_a", W[ws + "norm_a.weight"])
    put("loop.ws.entry_a", W[ws + "entry_a"]); put("loop.ws.entry_b", W[ws + "entry_b"])
    for p in range(1, T):
        pi, ri = sl(p)
        put(f"loop.ws.p{p}.tg", np.tanh(W[ws + "g_state_base"] + W[ws + "g_state_pass"][pi] + W[ws + "g_state_rem"][ri]))
        put(f"loop.ws.p{p}.gm", W[ws + "g_mix_base"] + W[ws + "g_mix_pass"][pi] + W[ws + "g_mix_rem"][ri])
    n = 0
    for i in range(ce - cs):
        m = f"core_steps.{i}.mixer."
        put(f"loop.mix.{i}.norm", W[m + "norm.weight"]); put(f"loop.mix.{i}.mix_a", W[m + "mix_a"])
        put(f"loop.mix.{i}.mix_b", W[m + "mix_b"])
        for p in range(1, T):
            pi, ri = sl(p)
            put(f"loop.mix.{i}.p{p}.g", W[m + "gamma"] + W[m + "gamma_pass"][pi] + W[m + "gamma_rem"][ri])
            put(f"loop.mix.{i}.p{p}.dk", W[m + "delta_kappa"] + W[m + "dkappa_pass"][pi] + W[m + "dkappa_rem"][ri])
        for hf, gn in PROJ.items():
            k = f"core_steps.{i}.layer.{hf}."
            if k + "lora_a" not in W:
                continue
            A, B = fix_layout(hf, W[k + "lora_a"], W[k + "lora_b"])
            base = f"blk.{cs + i}.{gn}.weight"
            put(base + ".lora_a", A)
            for p in range(1, T):
                pi, ri = sl(p)
                gate = 1.0 + W[k + "pass_delta"][pi] + W[k + "rem_delta"][ri]
                put(f"{base}.p{p}.lora_b", B * (scale * gate)[None, :])
            n += 1
    nc = 0
    for j in range(lc["coda_lora_layers"]):
        for hf, gn in PROJ.items():
            k = f"coda.{j}.{hf}."
            if k + "lora_a" not in W:
                continue
            A, B = fix_layout(hf, W[k + "lora_a"], W[k + "lora_b"])
            base = f"blk.{ce + j}.{gn}.weight"
            put(base + ".lora_a", A); put(base + ".coda.lora_b", B * scale)
            nc += 1
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print(f"{a.out}: T={T} core [{cs},{ce}) {n} core + {nc} coda projections, scale {scale}, max_slot {max_slot}, "
          f"omega {a.omega} ref {a.cd_ref}")


if __name__ == "__main__":
    main()
