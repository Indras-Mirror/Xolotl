#!/usr/bin/env python3
"""fit_qfn.py CAP.npz OUT.gguf --layers 24,26,...,36 --beta 0.14 - QFN WSP edit as a llama.cpp control vector
(add mode): direction.<l> = beta * (mean R_pre - mean R_other) after layer l (stream mean), added to each hc stream
after layer l's FFN write. Serve: --control-vector-scaled OUT.gguf:1.0 --control-vector-layer-range A B --cvec-mode add."""
import argparse, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("cap"); ap.add_argument("out")
ap.add_argument("--layers", default="24,26,28,30,32,34,36"); ap.add_argument("--beta", type=float, default=0.14)
a = ap.parse_args()
z = np.load(a.cap); diff = z["s2"] / z["n2"] - z["s1"] / z["n1"]   # [49, E]: index l+1 = after layer l
import os as _os, pathlib as _pl; sys.path.insert(0, _os.environ.get("GGUF_PY", str(_pl.Path(__file__).resolve().parents[3] / "third_party/llama.cpp/gguf-py"))); import gguf
w = gguf.GGUFWriter(a.out, "controlvector")
w.add_string("controlvector.model_hint", "qwen4exp"); w.add_uint32("controlvector.layer_count", len(a.layers.split(",")))
prev = None
for l in map(int, a.layers.split(",")):
    d = diff[l + 1]
    c = "" if prev is None else f" cos-prev {np.dot(d, prev)/np.linalg.norm(d)/np.linalg.norm(prev):.3f}"
    print(f"L{l}: |diff| {np.linalg.norm(d):.3f} |dir| {a.beta*np.linalg.norm(d):.3f}{c}"); prev = d
    w.add_tensor(f"direction.{l}", (a.beta * d).astype(np.float32))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close(); print("wrote", a.out, "n1", int(z["n1"]), "n2", int(z["n2"]))
