"""sky_checkpoint.py SKY.pt OUT.gguf [f16|f32] - the encoder of a Sky-JEPA checkpoint (its "eye") -> the file xolotl-sky reads.  Needs torch and gguf."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../third_party/llama.cpp/gguf-py")); import gguf
S, O = sys.argv[1:3]; half = (sys.argv[3:] or ["f16"])[0] == "f16"; w = {k: v.float().numpy() for k, v in torch.load(S, map_location="cpu", weights_only=False)["eye"].items() if k != "mask"}
d = w["n.weight"].shape[0]; n = 1 + max(int(k.split(".")[1]) for k in w if k.startswith("bl.")); g = gguf.GGUFWriter(O, "sky-jepa")
for k, v in dict(embedding_length=d, block_count=n, head_count=d // w["bl.0.qn.weight"].shape[0], patch_size=w["p.weight"].shape[-1]).items(): g.add_uint32("sky-jepa." + k, v)
g.add_float32("sky-jepa.rope_base", 100.0); w["p.weight"] = w["p.weight"].reshape(d, -1)      # the patch layer as a plain matrix: colour, row, column
for k, v in w.items(): g.add_tensor(k, np.ascontiguousarray(v.astype(np.float16) if half and v.ndim == 2 else v))
g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close(); print(f"{len(w)} tensors, {n} blocks of {d}, {os.path.getsize(O) / 1e6:.0f} MB")
