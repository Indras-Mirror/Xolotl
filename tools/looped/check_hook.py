#!/usr/bin/env python3
"""Recompute WorkspaceEntry + CrossPassMixer 0 for pass 1 in numpy from an XOLOTL_LOOPED_DUMP dir and the adapter GGUF,
and compare with the engine's x_out.  Formulas copied from looped_qwen38.py (WorkspaceEntry / CrossPassMixer).
usage: check_hook.py <dump dir> <adapter.gguf> [E]"""
import sys
import numpy as np
import os as _os, pathlib as _pl; sys.path.insert(0, _os.environ.get("GGUF_PY", str(_pl.Path(__file__).resolve().parents[2] / "third_party/llama.cpp/gguf-py")))
import gguf  # noqa: E402

d, f = sys.argv[1], sys.argv[2]
E = int(sys.argv[3]) if len(sys.argv) > 3 else 5120
r = gguf.GGUFReader(f)
T = {t.name: np.array(t.data, dtype=np.float64) for t in r.tensors if t.name.startswith("loop.")}
ld = lambda n: np.fromfile(f"{d}/{n}.f32", dtype=np.float32).astype(np.float64).reshape(-1, E)
a, m, xo = ld("anchor"), ld("mprev"), ld("x_out")


def rms(x, w, eps=1e-5):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def rms_match(src, ref, eps=1e-6):
    return src * (np.sqrt((ref * ref).mean(-1, keepdims=True) + eps) / np.sqrt((src * src).mean(-1, keepdims=True) + eps))


ea = T["loop.ws.entry_a"].reshape(-1, 2 * E); eb = T["loop.ws.entry_b"].reshape(E, -1)
ns, na = rms(m, T["loop.ws.norm_s"]), rms(a, T["loop.ws.norm_a"])
delta = (np.concatenate([ns, na], -1) @ ea.T) @ eb.T
x0 = a + T["loop.ws.p1.tg"] * (rms_match(ns, a) - a) + T["loop.ws.p1.gm"] * delta
u = rms(m, T["loop.mix.0.norm"])
md = (u @ T["loop.mix.0.mix_a"].reshape(-1, E).T) @ T["loop.mix.0.mix_b"].reshape(E, -1).T
ref = x0 + T["loop.mix.0.p1.dk"] * x0 + T["loop.mix.0.p1.g"] * md
err = np.abs(ref - xo).max() / max(np.abs(ref).max(), 1e-30)
print(f"cols {a.shape[0]}  |ref| max {np.abs(ref).max():.4g}  |x_out - ref| max rel {err:.3e}  "
      f"(x_out vs anchor rel change {np.abs(xo - a).max() / np.abs(a).max():.3e})")
print("PASS" if err < 1e-4 else "FAIL")
