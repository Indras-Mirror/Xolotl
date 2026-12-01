#!/usr/bin/env python3
"""merge_loras.py: stack several llama.cpp LoRA adapter GGUFs into ONE adapter file.

    python tools/lora/merge_loras.py out.gguf a.gguf@1.25 b.gguf [c.gguf@0.5 ...]

Each adapter's effective factor (its scale times alpha / rank, or just the scale when it has no alpha) is baked into
its lora_b, and the adapters' ranks are concatenated on projections more than one of them adapts:

    A = [A_1; A_2; ...]          (rank_1 + rank_2 + ...) x n_in
    B = [c_1 B_1, c_2 B_2, ...]  n_out x (rank_1 + rank_2 + ...)

so B (A x) = sum_i c_i B_i (A_i x), exactly what `xolotl-dense --lora a.gguf --lora-scale 1.25 --lora b.gguf` computes.
The output has no adapter.lora_alpha (factor 1); load it with scale 1.0.  Use it for engines that take one adapter,
and as the reference that xolotl-dense's stacked adapters are checked against.  All adapters must share
general.architecture.  Output tensors are F32.
"""
import sys

import numpy as np
import gguf


def load(path):
    r = gguf.GGUFReader(path)
    meta = {}
    for k, f in r.fields.items():
        if k in ("general.architecture", "adapter.type"):
            meta[k] = bytes(f.parts[f.data[0]]).decode()
        elif k == "adapter.lora_alpha":
            meta[k] = float(f.parts[f.data[0]][0])
    if meta.get("adapter.type") != "lora":
        sys.exit(f"{path}: not a LoRA adapter GGUF")
    t = {}
    for ten in r.tensors:
        a = np.asarray(ten.data)
        if ten.tensor_type == gguf.GGMLQuantizationType.BF16:
            a = (a.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif ten.tensor_type not in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            sys.exit(f"{path}: {ten.name} is {ten.tensor_type.name}, need F32/F16/BF16")
        shape = tuple(int(x) for x in reversed(ten.shape.tolist()))   # numpy order = reversed ggml ne
        t[ten.name] = a.astype(np.float32).reshape(shape)
    return meta, t


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    out = sys.argv[1]
    specs = []
    for s in sys.argv[2:]:
        p, sc = (s.rsplit("@", 1) + ["1"])[:2] if "@" in s else (s, "1")
        specs.append((p, float(sc)))
    sites, arch = {}, None
    for path, scale in specs:
        meta, ts = load(path)
        if arch is None:
            arch = meta["general.architecture"]
        elif meta["general.architecture"] != arch:
            sys.exit(f"{path} is for {meta['general.architecture']}, the first adapter for {arch}")
        alpha = meta.get("adapter.lora_alpha", 0.0)
        for name, a in ts.items():
            if not name.endswith(".lora_a"):
                continue
            w = name[: -len(".lora_a")]
            b = ts.get(w + ".lora_b")
            if b is None:
                sys.exit(f"{path}: {w} has lora_a but no lora_b")
            r = a.shape[0]                         # A: (rank, n_in), B: (n_out, rank)
            c = scale * (alpha / r if alpha > 0 else 1.0)
            sites.setdefault(w, []).append((a, b * c))
        print(f"{path}: scale {scale}, alpha {alpha}, {sum(n.endswith('.lora_a') for n in ts)} sites")
    wr = gguf.GGUFWriter(out, arch)
    wr.add_string("adapter.type", "lora")
    nmax = 0
    for w in sorted(sites):
        As, Bs = zip(*sites[w])
        A = np.ascontiguousarray(np.concatenate(As, axis=0), dtype=np.float32)
        B = np.ascontiguousarray(np.concatenate(Bs, axis=1), dtype=np.float32)
        nmax = max(nmax, A.shape[0])
        wr.add_tensor(w + ".lora_a", A)
        wr.add_tensor(w + ".lora_b", B)
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    print(f"{out}: {len(sites)} projections, max rank {nmax} (xolotl-dense takes rank <= 16)")


if __name__ == "__main__":
    main()
