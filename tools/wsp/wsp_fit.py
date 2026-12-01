#!/usr/bin/env python3
"""wsp_fit.py CAPTURE.bin OUT_PREFIX [--layers 32,34,...] [--alpha 0.1] [--ref DIR] [--arch qwen35] [--slot-map ...]
Concept Country's additive `cc` edit from an xolotl --wsp-capture: per layer L
  d = unit(mean resid[pre-</think>] - mean resid[other think])      (residual after layer L; also reports L-1)
  u = mean down_proj input over think tokens,  n_w = mean |down_proj output| over think tokens
  W_down += alpha * n_w * d u^T / |u|^2      -> rank-1 LoRA GGUF  B = alpha*n_w*d [E,1], A = u^T/|u|^2 [1,F]
--ref: Concept's delta-L*.safetensors: prints cos(d, U0), cos(u, Vh0), |delta| ratio."""
import argparse, json, struct, sys, glob, re
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("cap"); ap.add_argument("out")
ap.add_argument("--layers", default="32,34,36,38,40,42,44,46,48")
ap.add_argument("--alpha", type=float, default=0.1)
ap.add_argument("--ref", default="")
ap.add_argument("--arch", default="qwen35")
ap.add_argument("--resid", choices=["out", "in"], default="out")
ap.add_argument("--name", default="wsp cc edit")
a = ap.parse_args()
with open(a.cap, "rb") as f:
    S, E, F, _ = struct.unpack("4i", f.read(16))
    n_think, n_pre = struct.unpack("2d", f.read(16))
    rt = np.frombuffer(f.read(S * E * 4), np.float32).reshape(S, E).astype(np.float64)
    rp = np.frombuffer(f.read(S * E * 4), np.float32).reshape(S, E).astype(np.float64)
    fi = np.frombuffer(f.read(S * F * 4), np.float32).reshape(S, F).astype(np.float64)
    fn = np.frombuffer(f.read(S * 4), np.float32).astype(np.float64)
print(f"capture: {S} slots, E {E}, F {F}, think {n_think:.0f}, pre {n_pre:.0f}")
mp = rp / n_pre
mo = (rt - rp) / (n_think - n_pre)
dirs = mp - mo
layers = [int(x) for x in a.layers.split(",")]
ref = {}
if a.ref:
    import torch
    from safetensors.torch import load_file
    for p in glob.glob(f"{a.ref}/delta-L*.safetensors"):
        t = load_file(p); ref[int(re.search(r"L(\d+)", p)[1])] = (t["U"][:, 0].float().numpy(), t["Vh"][0].float().numpy())
rep, AB = {}, {}
def unit(v): return v / np.linalg.norm(v)
for L in layers:
    dv = dirs[L] if a.resid == "out" else dirs[L - 1]
    d = unit(dv)
    u = fi[L] / n_think
    nw = fn[L] / n_think
    B = (a.alpha * nw * d).astype(np.float32)[:, None]            # [E,1]
    A = (u / np.dot(u, u)).astype(np.float32)[None, :]            # [1,F]
    r = dict(n_w=nw, u_norm=float(np.linalg.norm(u)), delta_fro=float(a.alpha * nw / np.linalg.norm(u)),
             dir_norm=float(np.linalg.norm(dv)))
    if L in ref:
        U0, V0 = ref[L]
        r["ref_delta_fro"] = float(np.linalg.norm(U0))
        r["cos_d_U0_out"] = float(abs(np.dot(unit(dirs[L]), unit(U0))))
        r["cos_d_U0_in"] = float(abs(np.dot(unit(dirs[L - 1]), unit(U0))))
        r["sign"] = float(np.sign(np.dot(d, U0)))
        r["cos_u_V0"] = float(abs(np.dot(unit(u), unit(V0))))
    rep[L] = r
    AB[L] = (A, B)
    print(f"L{L}: " + " ".join(f"{k}={v:.4f}" for k, v in r.items()))
json.dump(rep, open(a.out + ".json", "w"), indent=1)
import os as _os, pathlib as _pl; sys.path.insert(0, _os.environ.get("GGUF_PY", str(_pl.Path(__file__).resolve().parents[2] / "third_party/llama.cpp/gguf-py")))
import gguf
w = gguf.GGUFWriter(a.out + ".gguf", a.arch)
w.add_type("adapter"); w.add_string("adapter.type", "lora"); w.add_float32("adapter.lora.alpha", 1.0)
w.add_string("general.name", a.name)
for L, (A, B) in AB.items():
    w.add_tensor(f"blk.{L}.ffn_down.weight.lora_a", A)
    w.add_tensor(f"blk.{L}.ffn_down.weight.lora_b", B)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
np.savez(a.out + "-dirs.npz", dirs=dirs.astype(np.float32), u=(fi / n_think).astype(np.float32), nw=(fn / n_think).astype(np.float32))
print("wrote", a.out + ".gguf")
