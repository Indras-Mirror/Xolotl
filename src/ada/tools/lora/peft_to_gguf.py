#!/usr/bin/env python3
"""peft_to_gguf.py ADAPTER_DIR OUT.gguf - a PEFT LoRA of DeepSeek-V4.1 as the adapter GGUF that XOLOTL_LORA=FILE[:SCALE] takes.

ADAPTER_DIR holds adapter_config.json and adapter_model.safetensors.  Taken: attn.wq_a, wq_b, wkv, wo_a, wo_b and
ffn.shared_experts.w1, w2, w3 of the main layers; anything else stops the conversion (a part left out would be another adapter).
Values keep their type (BF16, F16 or F32)."""
import json, os, re, struct, sys

SITES = {"attn.wq_a": "attn_q_a", "attn.wq_b": "attn_q_b", "attn.wkv": "attn_kv", "attn.wo_a": "attn_output_a", "attn.wo_b": "attn_output_b",
         "ffn.shared_experts.w1": "ffn_gate_shexp", "ffn.shared_experts.w3": "ffn_up_shexp", "ffn.shared_experts.w2": "ffn_down_shexp"}
TYPE = {"F32": 0, "F16": 1, "BF16": 30}
NAME = re.compile(r"(?:base_model\.model\.)?(?:model\.)?layers\.(\d+)\.(.+)\.lora_([AB])(?:\.default)?\.weight")


def text(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out = sys.argv[1:]
    cfg = json.load(open(os.path.join(src, "adapter_config.json")))
    if cfg.get("use_dora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern") or cfg.get("bias", "none") != "none":
        sys.exit("DoRA, trained biases and ranks or alphas that differ by layer are not supported")
    alpha = float(cfg["lora_alpha"]) * (float(cfg["r"]) ** 0.5 if cfg.get("use_rslora") else 1.0)
    f = open(os.path.join(src, "adapter_model.safetensors"), "rb")
    head = struct.unpack("<Q", f.read(8))[0]
    index = json.loads(f.read(head))
    index.pop("__metadata__", None)
    tensors = []
    for key, v in index.items():
        m = NAME.fullmatch(key)
        if not m or m[2] not in SITES or v["dtype"] not in TYPE or len(v["shape"]) != 2:
            sys.exit(f"{key} {v['dtype']} {v['shape']}: no place for it")
        # rows x columns in the file is columns, rows in a GGUF: A [rank, in] and B [out, rank] keep their bytes
        tensors.append((f"blk.{m[1]}.{SITES[m[2]]}.weight.lora_{m[3].lower()}", v["shape"][::-1], TYPE[v["dtype"]], v["data_offsets"]))
    meta = [("general.architecture", 8, text("deepseek41")), ("general.type", 8, text("adapter")), ("adapter.type", 8, text("lora")),
            ("adapter.lora.alpha", 6, struct.pack("<f", alpha))]
    h = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, t, v in meta:
        h += text(k) + struct.pack("<I", t) + v
    at = 0
    for n, shape, t, (a, b) in tensors:
        h += text(n) + struct.pack("<I", 2) + struct.pack("<2Q", *shape) + struct.pack("<IQ", t, at)
        at += (b - a + 31) // 32 * 32
    with open(out + ".new", "wb") as o:
        o.write(h + bytes(-len(h) % 32))
        for *_, (a, b) in tensors:
            f.seek(8 + head + a)
            d = f.read(b - a)
            if len(d) != b - a:
                sys.exit("adapter_model.safetensors is cut short")
            o.write(d + bytes(-len(d) % 32))
    os.replace(out + ".new", out)
    print(f"{out}: {len(tensors) // 2} products, rank {cfg['r']}, alpha {alpha:g}")


if __name__ == "__main__":
    main()
