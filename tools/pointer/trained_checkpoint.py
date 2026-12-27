"""trained_checkpoint.py HF POINT.pt OUT - a pointer trained on Dexter-1's first layers (its folded weights and our small head) -> OUT/hf, a Qwen3.5
folder of just those layers for llama.cpp's convert_hf_to_gguf.py, and OUT/head.safetensors.  HF = the folder split_checkpoint.py made.

The head reads the rows after the last kept layer WITHOUT a final norm.  xolotl-pointer always applies one, so its weight is written as ones here:
what is left is a scaling of each row, and the head begins with a LayerNorm, which takes any scaling out again.  Needs torch.  docs/POINTER.md"""
import json, os, re, shutil, sys, torch
from safetensors import safe_open
from safetensors.torch import save_file

S, C, B = sys.argv[1:4]; c = torch.load(C, map_location="cpu", weights_only=True); N = c["layer"]; new = dict(c.get("m") or {}); out = {}; os.makedirs(B + "/hf", exist_ok=True)
if c.get("head") != "plain": sys.exit("only the plain head is supported")
with safe_open(S + "/model.safetensors", "pt") as f:
    for k in f.keys():
        n = re.search(r"language_model\.layers\.(\d+)\.", k)
        if n and int(n[1]) >= N: continue
        t = f.get_tensor(k); ours = new.pop(k.removeprefix("model."), None)
        if ours is not None:
            if ours.shape != t.shape: sys.exit(f"{k}: {tuple(ours.shape)} is not {tuple(t.shape)}")
            t = ours.to(torch.bfloat16)
        if k.endswith("language_model.norm.weight"): t = torch.ones_like(t)
        out[k] = t.contiguous()
if new: sys.exit(f"{len(new)} trained tensors have no place in {S}: {list(new)[:3]}")
save_file(out, B + "/hf/model.safetensors", {"format": "pt"}); save_file({k: v.float().contiguous() for k, v in c["h"].items()}, B + "/head.safetensors")
for n in os.listdir(S):
    if n not in ("model.safetensors", "config.json"): shutil.copyfile(f"{S}/{n}", f"{B}/hf/{n}")
g = json.load(open(S + "/config.json")); t = g["text_config"]; t["num_hidden_layers"] = N; t["layer_types"] = t["layer_types"][:N]; json.dump(g, open(B + "/hf/config.json", "w"), indent=1)
shutil.copyfile(S + "/tokenizer.json", B + "/tokenizer.json")
print(f"{N} layers, {len(out)} tensors, {len(c.get('m') or {})} of them trained (step {c.get('s')}), head {sum(v.numel() for v in c['h'].values()) / 1e6:.2f} M")
