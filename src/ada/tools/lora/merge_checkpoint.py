#!/usr/bin/env python3
"""merge_checkpoint.py CHECKPOINT ADAPTER[:SCALE] [ADAPTER[:SCALE] ..] OUT_DIR - PEFT LoRAs merged into a BF16 checkpoint, W + scale x alpha / r x B A.

OUT_DIR is a checkpoint folder of its own that takes no room but for the changed matrices: links to the original's files, one new shard with
the merged matrices, and an index that names it for them.  tools/convert/convert.py --checkpoint OUT_DIR makes the pack.  An adapter's module
is looked up by the end of its name (an adapter trained on the text core alone fits a model that has it under `llm.`).  A part with no place, or
one trained on something other than a plain matrix (routed experts stored fused), stops the merge: an adapter without it would be another one.
Needs numpy."""
import json, os, re, struct, sys

import numpy as np

NAME = re.compile(r"(?:base_model\.model\.)?(.+)\.lora_([AB])(?:\.default)?\.weight")
SHARD = "model-99999-of-99999.safetensors"


class File:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.head = json.loads(f.read(n))
        self.head.pop("__metadata__", None)
        self.base = 8 + n

    def values(self, name):
        v = self.head[name]
        a, b = v["data_offsets"]
        raw = np.fromfile(self.path, np.uint8, b - a, offset=self.base + a)
        if v["dtype"] == "BF16":
            x = (raw.view("<u2").astype("<u4") << 16).view("<f4")
        elif v["dtype"] in ("F16", "F32"):
            x = raw.view("<f2" if v["dtype"] == "F16" else "<f4").astype(np.float32)
        else:
            sys.exit(f"{name} is {v['dtype']}")
        return x.reshape(v["shape"])


def bf16(x):   # to nearest, ties to even
    b = np.ascontiguousarray(x, "<f4").view("<u4")
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype("<u2")


def adapter(spec):
    path, _, s = spec.rpartition(":")
    try:
        scale = float(s) if path else 1.0
    except ValueError:
        path, scale = "", 1.0
    path = path or spec
    cfg = json.load(open(os.path.join(path, "adapter_config.json")))
    if cfg.get("use_dora") or cfg.get("bias", "none") != "none" or cfg.get("modules_to_save") or cfg.get("fan_in_fan_out"):
        sys.exit(f"{path}: DoRA, trained biases, whole saved modules and transposed layers are not supported")
    f, parts = File(os.path.join(path, "adapter_model.safetensors")), {}
    for k in f.head:
        m = NAME.fullmatch(k)
        if not m:
            sys.exit(f"{path}: {k}: no place for it")
        parts.setdefault(m[1], {})[m[2]] = k

    def by_module(pattern, module, default):   # PEFT's rank_pattern / alpha_pattern: a key is the end of a module's name
        return next((v for k, v in (cfg.get(pattern) or {}).items() if re.fullmatch(rf"(.*\.)?({k})", module)), cfg[default])
    for module, p in parts.items():
        if set(p) != {"A", "B"}:
            sys.exit(f"{path}: {module} has only one half")
        a, b = f.values(p["A"]), f.values(p["B"])
        r = by_module("rank_pattern", module, "r")
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != r or b.shape[1] != r:
            sys.exit(f"{path}: {module}: {b.shape} x {a.shape}, rank {r}")
        alpha = by_module("alpha_pattern", module, "lora_alpha")
        yield module, a, b, scale * float(alpha) / (r ** 0.5 if cfg.get("use_rslora") else r)


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    src, specs, out = os.path.abspath(sys.argv[1]), sys.argv[2:-1], sys.argv[-1]
    files = {n: File(os.path.join(src, n)) for n in sorted(os.listdir(src)) if n.endswith(".safetensors")}
    where = {k: n for n, f in files.items() for k in f.head}
    if os.path.exists(os.path.join(src, "model.safetensors.index.json")):
        where.update(json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"])
    change = {}
    for spec in specs:
        for module, a, b, s in adapter(spec):
            hit = [k for k in where if k == module + ".weight" or k.endswith("." + module + ".weight")]
            if len(hit) != 1:
                sys.exit(f"{spec}: {module}: {len(hit)} matrices of that name in the checkpoint")
            shape = files[where[hit[0]]].head[hit[0]]["shape"]
            if shape != [b.shape[0], a.shape[1]]:
                sys.exit(f"{spec}: {module}: {b.shape[0]} x {a.shape[1]} on a matrix of {shape}")
            change.setdefault(hit[0], []).append((a, b, s))
    os.makedirs(out)   # (a folder that exists is not touched)
    for n in os.listdir(src):
        if n != "model.safetensors.index.json" and not n.startswith("."):
            os.symlink(os.path.join(src, n), os.path.join(out, n))
    head, at, moved = {}, 0, []
    for k in change:
        shape = files[where[k]].head[k]["shape"]
        head[k] = {"dtype": "BF16", "shape": shape, "data_offsets": [at, at + shape[0] * shape[1] * 2]}
        at += shape[0] * shape[1] * 2
    text = json.dumps(head).encode()
    text += b" " * (-len(text) % 8)
    with open(os.path.join(out, SHARD), "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        for k, parts in change.items():
            w = files[where[k]].values(k)
            new = bf16(w + sum(s * (b @ a) for a, b, s in parts))
            f.write(new.tobytes())
            d = (new.astype("<u4") << 16).view("<f4").reshape(w.shape) - w
            moved.append(float(np.linalg.norm(d) / np.linalg.norm(w)))
    where.update({k: SHARD for k in change})
    json.dump({"metadata": {"merged": specs}, "weight_map": where}, open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1)
    print(f"{out}: {len(change)} matrices changed, by {np.mean(moved):.2%} of their size on average, {max(moved):.2%} at most")


if __name__ == "__main__":
    main()
