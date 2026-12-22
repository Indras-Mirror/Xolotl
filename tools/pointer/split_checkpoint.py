"""split_checkpoint.py SNAPSHOT OUT - Dexter-1's checkpoint (the Hugging Face snapshot folder) -> OUT/hf, an ordinary Qwen3.5 folder for llama.cpp's
convert_hf_to_gguf.py (BF16, without the unused output table), and OUT/heads.safetensors, its small extra layers (F32).  Needs torch.  docs/POINTER.md"""
import json, os, shutil, sys, torch
from safetensors import safe_open
from safetensors.torch import save_file

S, B = sys.argv[1:3]; P = "model.vlm_with_expert.vlm."; text, heads = {}, {}; os.makedirs(B + "/hf", exist_ok=True)
with safe_open(S + "/pretrained_model/model.safetensors", "pt") as f:
    for k in f.keys():
        if k == P + "lm_head.weight": continue
        t = f.get_tensor(k)
        if k.startswith(P): text[k[len(P):]] = t.to(torch.bfloat16).contiguous()
        else: heads[k[len("model."):]] = t.contiguous()
save_file(text, B + "/hf/model.safetensors", {"format": "pt"}); save_file(heads, B + "/heads.safetensors")
for n in os.listdir(S + "/processor"): shutil.copyfile(f"{S}/processor/{n}", f"{B}/hf/{n}")
c = json.load(open(B + "/hf/config.json")); c["tie_word_embeddings"] = c["text_config"]["tie_word_embeddings"] = True; json.dump(c, open(B + "/hf/config.json", "w"), indent=1)
shutil.copyfile(B + "/hf/tokenizer.json", B + "/tokenizer.json")
for n in ("LICENSE", "model_settings.json"): shutil.copyfile(f"{S}/{n}", f"{B}/{n}")
print(f"{len(text)} text and picture tensors, {len(heads)} head tensors")
