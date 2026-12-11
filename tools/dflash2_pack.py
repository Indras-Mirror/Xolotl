#!/usr/bin/env python3
"""Pack a DFlash2 drafter (incoai's for Qwen3.8-Flash-Next, z-lab's for Qwen3.8-27B; safetensors) into the engine's runtime file.

    python tools/dflash2_pack.py model.safetensors config.json out.pack [--q4 [GROUPS]] [--draft-vocab draft_vocab.bin]

--q4 [GROUPS] (small drafter, 12 GB cards): the matrices of GROUPS (comma list of mlp, attn, fc, conv; default mlp,attn,fc) as "q4_0"
(ggml Q4_0 blocks, 18 bytes per 32 values, each block's scale searched for the least squared error) instead of Q8_0.
--draft-vocab FILE (int32 token ids, the MTP directory's draft_vocab.bin): the two selector codebooks keep only those tokens' rows, as
"i8row" (int8 rows then one float scale per row), plus "candidate_selector.vocab" ("i32", the ids): the selector only ever scores
candidates from the draft head, which covers exactly those ids (the anchor token outside them scores on its unary term).

Format (little endian): "DF2P", u32 version (1), u32 index_len, a text index (padded with spaces so the data starts on a 4096 multiple), then
the tensors, each 256-byte aligned at its offset (from the end of the index).  Index lines: "cfg <key> <value>", "t <name> <dtype> <rows>
<cols> <offset> <bytes>" (a matrix [out][in] is rows x cols; a vector or codebook row set is the leading dims folded into rows), "end".
dtypes: "q8_0" (ggml Q8_0 blocks, 34 bytes per 32 values, rows of the weight matrix [out][in] one after the other: what the engine's
multi-column MMVQ reads), "f32" (norms, the two conv base kernels), "bf16" (the selector's two codebooks: only gathered rows are read).
The matrices' quantization matches ggml's quantize_row_q8_0 (d = amax / 127, q = round(x / d), d stored as fp16); the research harness
(tools/dflash2/q8test.py) measured no acceptance loss from it.
"""
import json
import os
import struct
import sys

import numpy as np


class SafeTensors:
    """A .safetensors file read with numpy alone (no torch, no safetensors package: this runs on the person's PC, where neither is
    installed). The format is a little-endian u64 header length, a JSON header {name: {dtype, shape, data_offsets}}, then the raw data."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            if n > (64 << 20):
                raise ValueError("not a safetensors file (header too large)")
            self.header = json.loads(fh.read(n))
        self.base = 8 + n
        self.header.pop("__metadata__", None)

    def raw(self, name):
        """-> (dtype string, shape, uint8 memmap of the tensor's bytes)"""
        info = self.header[name]
        lo, hi = info["data_offsets"]
        return info["dtype"], info["shape"], np.memmap(self.path, dtype=np.uint8, mode="r", offset=self.base + lo, shape=(hi - lo,))

    def get_float32(self, name):
        """-> float32 ndarray (bf16 and f16 tensors are widened exactly)"""
        dtype, shape, data = self.raw(name)
        if dtype == "BF16":
            return (np.frombuffer(data, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dtype == "F16":
            return np.frombuffer(data, dtype=np.float16).astype(np.float32).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(data, dtype=np.float32).reshape(shape).copy()
        raise ValueError("%s: unsupported dtype %s" % (name, dtype))

    def get_bf16_bits(self, name):
        dtype, shape, data = self.raw(name)
        if dtype != "BF16":
            raise ValueError("%s: expected BF16, found %s" % (name, dtype))
        return np.frombuffer(data, dtype=np.uint16).reshape(shape).copy()


def load_tensor(f, name):
    """-> float32 ndarray (bf16 tensors are widened exactly)"""
    return f.get_float32(name)


def raw_bf16(f, name):
    return np.ascontiguousarray(f.get_bf16_bits(name))


def quant_q8_0(w):
    """w: float32 [rows, cols], cols % 32 == 0 -> bytes of rows * cols/32 blocks (fp16 d, 32 int8)"""
    rows, cols = w.shape
    assert cols % 32 == 0
    b = w.reshape(rows, cols // 32, 32)
    amax = np.abs(b).max(axis=-1)
    d = amax / 127.0
    inv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0)
    q = np.rint(b * inv[..., None]).astype(np.int8)       # round half to even; ggml uses roundf (ties are measure-zero for these weights)
    out = np.empty((rows, cols // 32, 34), np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = q.view(np.uint8)
    return out.tobytes()


def quant_q4_0(w, search=True):
    """w: float32 [rows, cols], cols % 32 == 0 -> bytes of ggml Q4_0 blocks (fp16 d, 16 bytes: byte j = q[j] | q[j + 16] << 4, value = (q - 8) * d).
    ggml's reference picks d = max / -8 (max = the value of largest magnitude); search=True also tries 0.80..1.20 x that scale per block and keeps
    the one with the least squared error (same format, same decode)."""
    rows, cols = w.shape
    assert cols % 32 == 0
    out = np.empty((rows, cols // 32, 18), np.uint8)
    step = max(1, (1 << 22) // cols)   # rows per chunk: ~16 MB of float32 temporaries
    for r0 in range(0, rows, step):
        b = w[r0:r0 + step].reshape(-1, cols // 32, 32).astype(np.float32)
        idx = np.abs(b).argmax(axis=-1)
        mx = np.take_along_axis(b, idx[..., None], axis=-1)[..., 0]
        d0 = mx / -8.0
        best_d, best_q, best_e = None, None, None
        for s in (np.linspace(0.80, 1.20, 21) if search else [1.0]):
            d = (d0 * s).astype(np.float16).astype(np.float32)   # the scale as stored
            inv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0)
            q = np.clip(np.floor(b * inv[..., None] + 8.5), 0, 15)
            e = ((q - 8.0) * d[..., None] - b) ** 2
            e = e.sum(axis=-1)
            if best_e is None:
                best_d, best_q, best_e = d, q, e
            else:
                m = e < best_e
                best_d = np.where(m, d, best_d); best_q = np.where(m[..., None], q, best_q); best_e = np.where(m, e, best_e)
        q = best_q.astype(np.uint8)
        o = out[r0:r0 + step]
        o[..., :2] = best_d.astype(np.float16).view(np.uint8).reshape(o.shape[0], cols // 32, 2)
        o[..., 2:] = q[..., :16] | (q[..., 16:] << 4)
    return out.tobytes()


def i8_rows(bits, ids):
    """bf16 codebook rows (uint16 [n][rank]) of the token ids -> int8 rows (round(x / s), s = amax / 127 per row) then the float32 scales"""
    x = (bits[ids].astype(np.uint32) << 16).view(np.float32)
    amax = np.abs(x).max(axis=-1)
    sc = (amax / 127.0).astype(np.float32)
    inv = np.where(sc != 0, 1.0 / np.where(sc == 0, 1, sc), 0.0)
    q = np.clip(np.rint(x * inv[:, None]), -127, 127).astype(np.int8)
    return q.tobytes() + sc.tobytes()


def pack(st_path, cfg_path, out_path, say=print, q4=None, draft_vocab=None):
    """Write the engine's runtime file for the drafter in `st_path` (+ its config.json). Returns the number of bytes written."""
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    dc = cfg["dflash_config"]
    f = SafeTensors(st_path)
    tensors = []
    blobs = []

    def add(name, dtype, shape, data):
        tensors.append({"name": name, "dtype": dtype, "shape": list(shape), "bytes": len(data)})
        blobs.append(data)

    q4 = set(q4 or ())

    def group(name):
        if name == "fc.weight": return "fc"
        if ".mlp." in name: return "mlp"
        if ".self_attn." in name: return "attn"
        if "_conv." in name: return "conv"
        return "other"

    def mat(name, new=None):
        w = load_tensor(f, name)
        assert w.ndim == 2
        if group(name) in q4:
            add(new or name, "q4_0", w.shape, quant_q4_0(w))
        else:
            add(new or name, "q8_0", w.shape, quant_q8_0(w))

    def vec(name, new=None):
        w = load_tensor(f, name)
        add(new or name, "f32", w.shape, np.ascontiguousarray(w, np.float32).tobytes())

    L = cfg["num_hidden_layers"]
    mat("fc.weight")
    vec("hidden_norm.weight")
    vec("norm.weight")
    for l in range(L):
        p = "layers.%d." % l
        for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                  "mlp.down_proj", "attention_conv.kernel_projection", "mlp_conv.kernel_projection"):
            mat(p + n + ".weight")
        for n in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
            vec(p + n + ".weight")
        vec(p + "attention_conv.base_kernel")
        vec(p + "mlp_conv.base_kernel")
    mat("candidate_selector.hidden_projection.weight")
    if draft_vocab:
        ids = np.fromfile(draft_vocab, dtype=np.int32)
        assert ids.size > 0 and ids.min() >= 0 and ids.max() < cfg["vocab_size"], "--draft-vocab: ids outside the vocabulary"
        for n in ("predecessor_codebook", "successor_codebook"):
            a = raw_bf16(f, "candidate_selector." + n)
            add("candidate_selector." + n, "i8row", (ids.size, a.shape[1]), i8_rows(a, ids))
        add("candidate_selector.vocab", "i32", (ids.size, 1), ids.astype(np.int32).tobytes())
    else:
        for n in ("predecessor_codebook", "successor_codebook"):
            a = raw_bf16(f, "candidate_selector." + n)
            add("candidate_selector." + n, "bf16", a.shape, a.tobytes())

    meta = {
        "hidden": cfg["hidden_size"], "layers": L, "heads": cfg["num_attention_heads"], "kv_heads": cfg["num_key_value_heads"],
        "head_dim": cfg["head_dim"], "inter": cfg["intermediate_size"], "window": cfg["sliding_window"], "rope_theta": cfg["rope_parameters"]["rope_theta"],
        "eps": cfg["rms_norm_eps"], "block": dc["block_size"], "conv_group": dc["conv_group_size"], "conv_kernel": dc["conv_kernel_size"],
        "mask_token": dc["mask_token_id"], "rank": dc["selector_rank"], "top_k": dc["selector_top_k"], "taps": dc["target_layer_ids"],
        "vocab": cfg["vocab_size"], "source": os.environ.get("DF2_SOURCE", "incoai/Qwen3.8-Flash-Next-DFlash2 a22a1744"),
    }
    # offsets: relative to the end of the (padded) index; 256-byte aligned
    off = 0
    for t in tensors:
        off = (off + 255) & ~255
        t["offset"] = off
        off += t["bytes"]
    lines = []
    for k, v in meta.items():
        if k == "taps":
            v = ",".join(str(x) for x in v)
        lines.append("cfg %s %s" % (k, str(v).replace(" ", "_")))
    for t in tensors:
        sh = t["shape"] + [1] * (2 - len(t["shape"])) if len(t["shape"]) < 2 else t["shape"]
        lines.append("t %s %s %d %d %d %d" % (t["name"], t["dtype"], int(np.prod(sh[:-1])), sh[-1], t["offset"], t["bytes"]))
    lines.append("end")
    js = ("\n".join(lines) + "\n").encode()
    js += b" " * ((-(len(js) + 12)) % 4096)
    with open(out_path, "wb") as o:
        o.write(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
        base = o.tell()
        for t, b in zip(tensors, blobs):
            o.seek(base + t["offset"])
            o.write(b)
    say("wrote %s: %d tensors, %.1f MB" % (out_path, len(tensors), (base + off) / 1e6))
    return base + off


def main():
    a = sys.argv[1:]
    q4, dv = None, None
    if "--q4" in a:
        i = a.index("--q4")
        q4 = "mlp,attn,fc"
        if i + 1 < len(a) and not a[i + 1].startswith("--"):
            q4 = a.pop(i + 1)
        a.pop(i)
        q4 = q4.split(",")
    if "--draft-vocab" in a:
        i = a.index("--draft-vocab")
        dv = a[i + 1]
        del a[i:i + 2]
    if len(a) < 3:
        sys.exit(__doc__)
    pack(a[0], a[1], a[2], q4=q4, draft_vocab=dv)


if __name__ == "__main__":
    main()
