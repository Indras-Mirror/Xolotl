#!/usr/bin/env python3
"""fit_inkling.py CAP.npz OUT.gguf --layers 10,12,14,16 --beta 0.14 - Inkling WSP edit as attn_output.bias steering
vectors (XOLOTL_INKLING_OVERRIDE side file; added after the post-conv on every visit of the layer).
Direction per slot = mean l_out(pre end-of-thinking) - mean l_out(other think).  For a physical layer, the bias is
beta * diff averaged over the slots that visit it, divided by the number of visits (so the summed write over all
passes equals one beta-sized write).  beta 0.14 = Concept's alpha*n_w/|diff| measured on our 27B capture (0.13-0.15)."""
import argparse, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("cap"); ap.add_argument("out")
ap.add_argument("--layers", default="10,12,14,16"); ap.add_argument("--beta", type=float, default=0.14)
ap.add_argument("--n-phys", type=int, default=24); ap.add_argument("--loop", default="6,18"); ap.add_argument("--passes", type=int, default=3)
ap.add_argument("--per-visit", action="store_true", help="do not divide by the visit count")
a = ap.parse_args()
z = np.load(a.cap); diff = z["s2"] / z["n2"] - z["s1"] / z["n1"]
S = diff.shape[0]; ls, le = map(int, a.loop.split(","))
def phys(s): return s if s < a.n_phys else ls + (s - a.n_phys) % (le - ls)
import os as _os, pathlib as _pl; sys.path.insert(0, _os.environ.get("GGUF_PY", str(_pl.Path(__file__).resolve().parents[3] / "third_party/llama.cpp/gguf-py"))); import gguf
w = gguf.GGUFWriter(a.out, "inkling2_loop")
for L in map(int, a.layers.split(",")):
    vis = [s for s in range(S) if phys(s) == L]
    dv = np.mean([diff[s] for s in vis], 0)
    cos = [float(np.dot(diff[s], dv) / np.linalg.norm(diff[s]) / np.linalg.norm(dv)) for s in vis]
    b = a.beta * dv / (1 if a.per_visit else len(vis))
    print(f"L{L}: visits {vis} |diff| {[round(float(np.linalg.norm(diff[s])),2) for s in vis]} cos-to-mean {[round(c,3) for c in cos]} |bias| {np.linalg.norm(b):.3f}")
    w.add_tensor(f"blk.{L}.attn_output.bias", b.astype(np.float32))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close(); print("wrote", a.out)
