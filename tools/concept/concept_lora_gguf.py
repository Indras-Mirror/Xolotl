#!/usr/bin/env python3
"""Build the Qwen-Concept edit as a rank-1 llama.cpp LoRA GGUF (alpha 1, r 1 -> scale 1): for each edited layer,
W_down += B @ A with B = U[:,0]*S0 [5120,1], A = Vh[0] [1,17408]. Load with `--lora concept-r1.gguf` on any
Qwen3.8-27B GGUF (arch qwen35) in xolotl-dense or llama.cpp; `--lora-scale` sweeps strength (1.0 = the release)."""
import glob, json, re, sys, numpy as np
import os as _os, pathlib as _pl; sys.path.insert(0, _os.environ.get("GGUF_PY", str(_pl.Path(__file__).resolve().parents[2] / "third_party/llama.cpp/gguf-py")))
import gguf
from safetensors.numpy import load_file
src, out = sys.argv[1], sys.argv[2]
w = gguf.GGUFWriter(out, "qwen35")
w.add_type("adapter"); w.add_string("adapter.type", "lora"); w.add_float32("adapter.lora.alpha", 1.0)
w.add_string("general.name", "qwen-concept-27b rank-1 down_proj edit (ConceptCountry, extracted)")
rep = {}
for f in sorted(glob.glob(f"{src}/delta-L*.safetensors"), key=lambda p: int(re.search(r"L(\d+)", p)[1])):
    L = int(re.search(r"L(\d+)", f)[1])
    import torch
    from safetensors.torch import load_file as tload
    t = tload(f)
    U, Vh, D = t["U"].float(), t["Vh"].float(), t["delta"].float()
    B = U[:, :1].numpy().astype(np.float32)            # [5120,1]  (S folded in)
    A = Vh[:1, :].numpy().astype(np.float32)           # [1,17408]
    r1 = torch.from_numpy(B) @ torch.from_numpy(A)
    rel = float((D - r1).norm() / D.norm())
    rep[L] = rel
    w.add_tensor(f"blk.{L}.ffn_down.weight.lora_a", A)   # ne [17408, 1] = [n_in, r]
    w.add_tensor(f"blk.{L}.ffn_down.weight.lora_b", B)   # ne [1, 5120]  = [r, n_out]
    print(f"L{L}: rank-1 residual {rel:.3f} of |delta| (rest = bf16 rounding noise)")
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote", out, json.dumps(rep))
