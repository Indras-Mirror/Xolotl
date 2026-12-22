"""The routed experts' input statistics of a Qwen4-MoE checkpoint, for convert.py --expert-stats.
  qwen4_expert_stats.py --model FP8_OR_BF16_DIR --data DATA_DIR --out STATS.npz [--chat N] [--multi N] [--code N]

Runs the model in vLLM (in-process, eager) over calibration conversations and hooks every routed MoE block. Per layer l:
  x2_l [experts, hidden]  sum of x^2 over the tokens routed to each expert (its gate and up input)
  h2_l [experts, ff]      sum of h^2, h = silu(x Wg^T) * (x Wu^T) (its down input; Wg, Wu read from the checkpoint,
                          block-FP8 dequantized when the checkpoint is Qwen's FP8 release)
  n_l [experts]           the tokens routed to each expert
  cx_l [hidden, hidden]   sum of x x^T over every routed (token, expert) pair
  ch_l [ff, ff]           sum of h h^T over the same pairs
  hh_l [experts, ff, ff]  each expert's own sum of h h^T
Routing is the router's top-k of its logits. DATA_DIR holds the calibration sets, none of them the quality suite's:
smoltalk/data/all/test-*.parquet (HuggingFaceTB/smoltalk, chat), aya/data/train-*.parquet (CohereForAI/aya_dataset,
its non-English rows) and sc2/data/train-*.parquet (bigcode/self-oss-instruct-sc2-exec-filter-50k, code). Each
conversation is rendered with the checkpoint's chat template (reasoning off) and cut at 4096 tokens. Needs vLLM with
the Qwen4 model, torch, pandas, safetensors and transformers; one GPU with room for the model and the experts' gate and
up weights.
"""
import argparse
import glob
import json
import os
import re
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"     # the hooks run in this process

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

MAXLEN = 4096
BLOCK = 128          # Qwen's FP8 release: one weight_scale_inv per 128 x 128 block


def conversations(data, n_chat, n_multi, n_code):
    out = []
    df = pd.read_parquet(glob.glob(f"{data}/smoltalk/data/all/test-*.parquet")[0]).sample(frac=1, random_state=1)
    for m in df["messages"][:n_chat]:
        out.append([{"role": x["role"], "content": x["content"]} for x in m if x["role"] in ("user", "assistant", "system")])
    df = pd.read_parquet(glob.glob(f"{data}/aya/data/train-*.parquet")[0])
    df = df[(df["language_code"] != "eng") & (df["targets"].str.len() >= 200)].sample(frac=1, random_state=2)
    for r in df.head(n_multi).itertuples():
        out.append([{"role": "user", "content": r.inputs}, {"role": "assistant", "content": r.targets}])
    df = pd.read_parquet(glob.glob(f"{data}/sc2/data/train-*.parquet")[0]).sample(frac=1, random_state=3)
    for r in df.head(n_code).itertuples():
        out.append([{"role": "user", "content": r.instruction}, {"role": "assistant", "content": r.response}])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chat", type=int, default=1200)
    ap.add_argument("--multi", type=int, default=800)
    ap.add_argument("--code", type=int, default=600)
    a = ap.parse_args()
    cfg = json.load(open(f"{a.model}/config.json"))
    tc = cfg.get("text_config", cfg)
    E, H, FF, K = tc["num_experts"], tc["hidden_size"], tc["moe_intermediate_size"], tc["num_experts_per_tok"]
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    prompts = []
    for c in conversations(a.data, a.chat, a.multi, a.code):
        ids = tok.apply_chat_template(c, tokenize=True, add_generation_prompt=False, reasoning_effort="off")
        ids = list(ids["input_ids"] if isinstance(ids, dict) else ids)[:MAXLEN]
        prompts.append({"prompt_token_ids": ids})
    print(f"{len(prompts)} conversations, {sum(len(p['prompt_token_ids']) for p in prompts)} tokens", flush=True)

    idx = json.load(open(f"{a.model}/model.safetensors.index.json"))["weight_map"]

    def layer_weights(l):
        """Each expert's gate and up matrices on the GPU, as stored (FP8 codes with their block scales, or BF16)."""
        files, out = {}, ([], [])

        def opened(f):
            if f not in files:
                files[f] = safe_open(f"{a.model}/{f}", "pt", device="cuda")
            return files[f]
        for e in range(E):
            for role, dst in (("gate_proj", out[0]), ("up_proj", out[1])):
                p = f"model.language_model.layers.{l}.mlp.experts.{e}.{role}."
                if p + "weight" in idx:
                    sc = p + "weight_scale_inv"
                    dst.append((opened(idx[p + "weight"]).get_tensor(p + "weight"),
                                opened(idx[sc]).get_tensor(sc) if sc in idx else None))
                else:     # transformers' fused tensor [experts, 2 ff, hidden], gate rows first
                    n = f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"
                    t = opened(idx[n]).get_slice(n)
                    dst.append((t[e, :FF] if role == "gate_proj" else t[e, FF:], None))
        return out

    def deq(w, s):
        if s is None:
            return w.float()
        s = s.float().repeat_interleave(BLOCK, 0)[:w.shape[0]].repeat_interleave(BLOCK, 1)[:, :w.shape[1]]
        return w.float() * s

    from vllm import LLM, SamplingParams
    llm = LLM(a.model, dtype="bfloat16", trust_remote_code=True, enforce_eager=True, max_model_len=MAXLEN + 8,
              max_num_seqs=64, max_num_batched_tokens=4096, gpu_memory_utilization=0.5, enable_prefix_caching=False,
              seed=0)
    acc, weights = {}, {}

    def install(model):
        found = []
        for name, m in model.named_modules():
            if type(m).__name__ == "Qwen4ExpSparseMoeBlock" and "mtp" not in name:
                l = int(re.search(r"layers\.(\d+)\.", name).group(1))
                weights[l] = layer_weights(l)
                acc[l] = [torch.zeros(E, H, dtype=torch.float64, device="cuda"),
                          torch.zeros(E, FF, dtype=torch.float64, device="cuda"),
                          torch.zeros(E, dtype=torch.float64, device="cuda"),
                          torch.zeros(H, H, dtype=torch.float32, device="cuda"),
                          torch.zeros(FF, FF, dtype=torch.float32, device="cuda"),
                          torch.zeros(E, FF, FF, dtype=torch.float32, device="cuda")]

                def hook(mod, args, kwargs, l=l, gw=m.gate.weight):
                    x = (args[0] if args else kwargs["hidden_states"]).reshape(-1, H).float()
                    fid = torch.topk(x @ gw.float().t(), K, dim=-1).indices.reshape(-1)
                    xr = x.repeat_interleave(K, 0)
                    s = acc[l]
                    s[0].index_add_(0, fid, (xr * xr).double())
                    s[2].index_add_(0, fid, torch.ones_like(fid, dtype=torch.float64))
                    s[3] += K * (x.t() @ x)
                    order = torch.argsort(fid)
                    xs, cnt, pos = xr[order], torch.bincount(fid, minlength=E).tolist(), 0
                    for e in range(E):
                        if cnt[e] == 0:
                            continue
                        xe = xs[pos:pos + cnt[e]]
                        pos += cnt[e]
                        g, u = weights[l][0][e], weights[l][1][e]
                        h = torch.nn.functional.silu(xe @ deq(*g).t()) * (xe @ deq(*u).t())
                        s[1][e] += (h * h).sum(0).double()
                        hh = h.t() @ h
                        s[4] += hh
                        s[5][e] += hh
                m.register_forward_pre_hook(hook, with_kwargs=True)
                found.append(l)
        return found

    print("hooked layers:", llm.apply_model(install)[0], flush=True)
    t = time.time()
    llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0), use_tqdm=False)
    print(f"prefill and statistics {time.time() - t:.0f}s", flush=True)
    out = {}
    for l, s in acc.items():
        for k, v in zip(("x2", "h2", "n", "cx", "ch", "hh"), s):
            out[f"{k}_{l}"] = v.cpu().numpy()
    np.savez(a.out, **out)
    n = np.stack([out[f"n_{l}"] for l in sorted(acc)])
    print(f"routed tokens per expert: min {n.min():.0f}, median {np.median(n):.0f}, max {n.max():.0f}")


if __name__ == "__main__":
    main()
