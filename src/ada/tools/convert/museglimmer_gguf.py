"""Pack Muse Glimmer 1.5 GGUFs. Keep the text and draft projections in their source block formats."""
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

import checkpoint_museglimmer as MG
import ggufq
import model_sections as S
from gguf_reader import GGUFFile
from model_file import ModelFile, Stream

TEXT = {6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 40}
DRAFT = {2, 8, 10, 11, 12, 13, 14, 30}
EXL3 = 160   # an EXL3 record's type id: EXL3 + 2 K
A = "museglimmer."


def check(ok, message):
    if not ok:
        raise S.ConvertError(message)


def neox(x, hd):
    """ggml interleaves rotary pairs. Restore the two halves per head, moving whole rows."""
    return x.reshape(-1, hd // 2, 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)


class Exl3:
    """An XQ/EXL3 build's projections: <model>.exl3/dense.exl3 and its table beside the GGUF, which lacks those tensors."""
    def __init__(self, folder):
        self.path = folder / "dense.exl3"
        self.recs = {}
        size = self.path.stat().st_size
        with open(self.path, "rb") as f:
            for line in open(folder / "dense_exl3.txt"):
                if line.startswith("#") or not line.strip():
                    continue
                name, off, n, groups = line.split()
                off, n = int(off), int(n)
                f.seek(off)
                magic, k2, cb, cols, rows = struct.unpack("<4sHHII", f.read(16))
                want = (16 + 2*cols + 2*rows + cols*rows*k2//16 + 255) & ~255
                check(magic == b"EXL3" and cb == 2 and 2 <= k2 <= 13 and groups == "1" and n == want and off + n <= size,
                      f"{self.path}: {name}: an EXL3 record this engine does not run")
                self.recs[name] = (off, n, k2, cols, rows)


class Source:
    def __init__(self, path, arch):
        g = GGUFFile(Path(path))
        self.path, self.kv, self.start = g.path, g.metadata, g.data_start
        self.ts = {t.name: t for t in g.tensors}
        side = self.path.with_suffix(".exl3")
        self.exl3 = Exl3(side) if (side / "dense_exl3.txt").exists() else None
        check(self.kv.get("general.architecture") == arch and len(self.ts) == len(g.tensors),
              f"{path}: expected {arch} with unique tensor names")
        size = self.path.stat().st_size
        for t in g.tensors:
            n = t.expected_bytes()
            check(n and self.start + t.offset + n <= size, f"{path}: unsupported or truncated {t.name}")

    def need(self, name, *shape):
        t = self.ts.get(name)
        check(t is not None and t.shape[:len(shape)] == list(shape) and all(i == 1 for i in t.shape[len(shape):]),
              f"{self.path}: expected {name} {shape}, got {t.shape if t else 'no tensor'}")
        return t

    def raw(self, t):
        return np.memmap(self.path, 'u1', 'r', offset=self.start + t.offset, shape=(t.expected_bytes(),))

    def values(self, t):
        x = self.raw(t)
        if t.type_id == 0:
            return x.view('<f4')
        if t.type_id == 1:
            return x.view('<f2').astype('<f4')
        if t.type_id == 30:
            return (x.view('<u2').astype('<u4') << 16).view('<f4')
        check(t.type_id in DRAFT | {3}, f"{t.name}: cannot widen {t.type_name}")
        return ggufq.dequantize(x.reshape(-1, t.expected_bytes() // (t.elements // t.shape[0])),
                                ggufq.GGMLQuantizationType(t.type_id)).reshape(-1)


def bf16(x):
    u = np.ascontiguousarray(x, dtype='<f4').view('<u4')
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype('<u2').tobytes()


class Plan:
    def __init__(self, src, name):
        self.items = []
        self.sources = [src]
        kv = self.kv = {k.replace("muse-glimmer.", A, 1): v for k, v in src.kv.items()}
        tokens = kv["tokenizer.ggml.tokens"]
        E, F, V = kv[A+"embedding_length"], kv[A+"feed_forward_length"], len(tokens)
        check(kv[A+"attention.sliding_window"] == 2048, "expected 2048 sliding window")
        check((E, F, V, kv[A+"block_count"], kv[A+"attention.head_count"], kv[A+"attention.head_count_kv"],
               kv[A+"attention.key_length"], kv[A+"attention.value_length"]) == (6656, 19968, 202048, 52, 32, 2, 128, 128),
              "expected Muse Glimmer 1.5 30B geometry")
        kv.update({"general.architecture": "museglimmer", "general.name": name, "tokenizer.ggml.pre": "museglimmer",
                   A+"vocab_size": V, A+"output_multiplier": kv[A+"logit_scale"], A+"attention.post_norm_epsilon": 1e-8,
                   A+"image_token_id": tokens.index("<|patch|>"), A+"video_token_id": tokens.index("<|video|>"),
                   A+"native_gguf": True})
        for key in ("token_embd", "output"):
            self.matrix(src, key+".weight", E, V)
        self.norm(src, "output_norm.weight", E)
        if src.exl3:
            kv[A+"exl3"] = True
        for i in range(52):
            b = f"blk.{i}."
            for k in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
                self.norm(src, b+k+".weight", E)
            for k, cols, rows in (("attn_q", E, 4096), ("attn_gate", E, 4096), ("attn_k", E, 256),
                                  ("attn_v", E, 256), ("attn_output", 4096, E), ("ffn_gate", E, F),
                                  ("ffn_up", E, F), ("ffn_down", F, E)):
                self.matrix(src, b+k+".weight", cols, rows, rotary=k in ("attn_q", "attn_k"))
            for k in ("q", "k"):
                t = src.need(b+"attn_"+k+"_norm.weight", 128)
                x = src.values(t)
                scale = kv.setdefault(A+"attention.q_scale", float(x[0])) if k == "q" else 1.
                check(scale > 0 and np.isfinite(scale) and np.all(x == scale), f"{t.name}: expected uniform Q/K scales")
        if src.exl3:
            self.check_exl3(src)

    def check_exl3(self, src):
        lost = set(src.exl3.recs) - {i[0] for i in self.items}
        check(not lost, f"{src.exl3.path}: records of no known tensor: {sorted(lost)[:3]}")

    def add(self, name, ty, tid, shape, size, read, how):
        def chunks():
            yield read()
        self.items.append((name, ty, tid, shape, size, lambda: Stream(size, chunks()), how))

    def norm(self, src, key, width):
        t = src.need(key, width)
        check(t.type_id == 0, f"{key}: expected folded F32 norm")
        self.add(key, "F32", 0, [width], width*4, lambda: src.raw(t).tobytes(), "as_stored")

    def matrix(self, src, key, cols, rows, rotary=False, draft=False, part=None):
        if src.exl3 and key in src.exl3.recs:
            off, n, k2, c, r = src.exl3.recs[key]
            check((c, r) == (cols, rows) and not draft and key.startswith("blk."), f"{key}: EXL3 record of [{r}][{c}]")
            # a trellis cannot be reordered: the engine puts the rotary rows in its order as it writes a product
            self.add(key, f"EXL3_{k2/2:g}", EXL3 + k2, [cols, rows], n,
                     lambda: np.memmap(src.exl3.path, 'u1', 'r', offset=off, shape=(n,)).tobytes(), "exl3_record")
            return
        t = src.need(key, cols if part is None else cols*5, rows)
        check(t.type_id in (DRAFT if draft else TEXT), f"{key}: unsupported {t.type_name}")
        n = t.expected_bytes() // (5 if part is not None else 1)

        def read():
            x = src.raw(t).reshape(rows, -1)
            if part is not None:
                x = x.reshape(rows, 5, -1)[:, part]
            return (neox(x, 128) if rotary else x).tobytes()
        dst = f"fc.{part}.weight" if part is not None else key
        self.add(("dflash." if draft else "")+dst, t.type_name, t.type_id, [cols, rows], n, read,
                 "rotary_rows" if rotary else "fc_slice" if part is not None else "as_stored")
        if t.type_id == 40:
            # GGUF stores an extra multiplier per NVFP4 projection. Activations here are Q8_1.
            scale = key.removesuffix(".weight") + ".scale"
            factor = src.need(scale, 1)
            check(factor.type_id == 0, f"{scale}: expected F32")
            value = src.values(factor)[0]
            check(np.isfinite(value) and value > 0, f"{scale}: expected a positive finite multiplier")
            self.add(scale, "F32", 0, [1], 4, lambda: value.tobytes(), "as_stored")

    def small(self, src, key, dst, *shape):
        t = src.need(key, *shape)
        self.add(dst, "BF16", 30, list(shape), t.elements*2, lambda: bf16(src.values(t)), "to_bf16")

    def drafter(self, src):
        k = src.kv
        self.sources.append(src)
        E, F, V = 6656, 19968, 202048
        check(k.get("tokenizer.ggml.tokens") == self.kv["tokenizer.ggml.tokens"] and
              k["dflash.block_count"] == 5 and k["dflash.attention.sliding_window"] == 2048 and
              k["dflash.target_layers"] == [2, 14, 26, 38, 50] and k["dflash.embedding_length"] == E and
              k["dflash.attention.head_count"] == 32 and k["dflash.attention.head_count_kv"] == 8 and
              k["dflash.attention.key_length"] == 128 and k["dflash.feed_forward_length"] == F and
              k["dflash.conv_group_size"] == 16 and k["dflash.selector_rank"] == 256,
              "expected the matching Glimmer DFlash drafter and vocabulary")
        prefix = A+"dflash."
        self.kv.update({A+key: val for key, val in k.items() if key.startswith("dflash.")})
        # GGUF numbers tapped hidden states including the embedding. Xolotl numbers completed layers.
        self.kv.update({prefix+"target_layers": [i-1 for i in k["dflash.target_layers"]],
                        prefix+"mask_token_id": k["tokenizer.ggml.mask_token_id"],
                        prefix+"sliding_window": k["dflash.attention.sliding_window"],
                        prefix+"conv_kernel": k["dflash.conv_kernel_size"], prefix+"conv_group": 16})
        for j in range(5):
            self.matrix(src, "fc.weight", E, E, draft=True, part=j)
        for key, dst, shape in (("enc.output_norm.weight", "hidden_norm.weight", (E,)),
                                ("output_norm.weight", "norm.weight", (E,)),
                                ("selector_hidden.weight", "selector.hidden.weight", (E, 256)),
                                ("selector_predecessor.weight", "selector.pred", (256, V)),
                                ("selector_successor.weight", "selector.succ", (256, V))):
            self.small(src, key, "dflash."+dst, *shape)
        for i in range(k["dflash.block_count"]):
            b = f"blk.{i}."
            for key, cols, rows in (("attn_q", E, 4096), ("attn_k", E, 1024), ("attn_v", E, 1024),
                                    ("attn_output", 4096, E), ("ffn_gate", E, F), ("ffn_up", E, F), ("ffn_down", F, E)):
                self.matrix(src, b+key+".weight", cols, rows, draft=True)
            for key in ("attn", "ffn"):
                p = b+key
                self.small(src, p+"_conv_proj.weight", "dflash."+p+"_conv.weight", E, 1664)
                self.small(src, p+"_conv_base", "dflash."+p+"_conv.base", E, 2, 2)
                self.small(src, p+"_norm.weight", "dflash."+b+("attn" if key == "attn" else "post_attention")+"_norm.weight", E)
            for key in ("attn_q_norm.weight", "attn_k_norm.weight"):
                self.small(src, b+key, "dflash."+b+key, 128)


    def vision(self, src):
        k = src.kv
        self.sources.append(src)
        W, F = 1536, 8960
        check(k["clip.vision.projector_type"] == "muse-glimmer-1.5" and
              [k["clip.vision."+n] for n in ("embedding_length", "feed_forward_length", "attention.head_count",
               "block_count", "patch_size", "spatial_merge_size", "projection_dim")] == [W, F, 16, 50, 14, 2, 6656],
              "expected the Muse Glimmer 1.5 vision tower")
        v = {"block_count": 50, "embedding_length": W, "feed_forward_length": F, "attention.head_count": 16,
             "attention.layer_norm_epsilon": k["clip.vision.attention.layer_norm_epsilon"],
             "full_attention_pattern": [(i+1) % 4 == 0 or i == 49 for i in range(50)], "patch_size": 14,
             "merge_size": 2, "temporal_patch_size": 2, "position_grid": 32, "rope.freq_base": 10000.,
             "projector_hidden_size": 4096, "max_image_tokens": 4096, "max_video_frame_tokens": 256,
             "video_fps": 2., "video_max_frames": 600, "video_compression_ratio": 4, "bf16": True}
        self.kv.update({A+"vision."+key: val for key, val in v.items()})
        patches = [src.need("v.patch_embd.weight"+suffix, 14, 14, 3, W) for suffix in ("", ".1")]
        self.add("v.patch_embd", "BF16", 30, [1176, W], 1176*W*2,
                 lambda: bf16(np.stack([src.values(t).reshape(W, -1) for t in patches], axis=1)), "temporal_slabs")
        self.small(src, "v.position_embd.weight", "v.position_embd", W, 1024)
        for i, (key, cols, rows) in enumerate((("adapter_fc1", 6144, 4096), ("adapter_fc2", 4096, 4096),
                                              ("projection", 4096, 6656))):
            self.small(src, f"mm.{i}.weight", "v."+key, cols, rows)
        for p in ("pre", "post"):
            for s in ("weight", "bias"):
                self.small(src, f"v.{p}_ln.{s}", f"v.ln_{p}.{s}", W)

        def qkv(tensors):
            q, k, v = [src.values(t).reshape(W, -1) for t in tensors]
            return bf16(np.concatenate([neox(q, 96), neox(k, 96), v]))

        for i in range(50):
            b = f"v.blk.{i}."
            for s in ("weight", "bias"):
                for n in ("ln1.", "ln2."):
                    self.small(src, b+n+s, b+n+s, W)
                shape = [W, W] if s == "weight" else [W]
                ts = [src.need(b+"attn_"+n+"."+s, *shape) for n in "qkv"]
                self.add(b+"attn_qkv."+s, "BF16", 30, shape[:-1]+[3*W], 6*ts[0].elements,
                         lambda ts=ts: qkv(ts), "rotary_rows")
            for n, cols, rows in (("attn_out", W, W), ("ffn_up", W, F), ("ffn_down", F, W)):
                self.small(src, b+n+".weight", b+n+".weight", cols, rows)
                self.small(src, b+n+".bias", b+n+".bias", rows)


def verify(path, plan):
    """Regenerate every planned tensor from its sources, including optional companions."""
    m = ModelFile(path)
    for section in m.names():
        check(m.verify(section), f"{section}: section checksum mismatch")
    meta = json.loads(m.read("meta"))
    kv = meta["gguf_kv"]
    check(meta["arch"] == "museglimmer" and dict(kv, **{"general.name": plan.kv["general.name"]}) == plan.kv,
          "metadata differs from source GGUF")
    tensors = meta["tensors"]
    check(set(tensors) == {item[0] for item in plan.items}, "tensor set differs from source GGUF")
    file, base, length = m.at("gguf")
    with open(file, "rb") as f:
        for name, ty, tid, shape, size, fn, _ in plan.items:
            t = tensors[name]
            check((t["type"], t["type_id"], t["shape"], t["bytes"]) == (ty, tid, shape, size)
                  and 0 <= t["offset"] <= length - size, f"{name}: invalid tensor descriptor")
            f.seek(base+t["offset"])
            h = hashlib.sha256()
            for chunk in fn().chunks:
                h.update(chunk)
            check(hashlib.sha256(f.read(size)).digest() == h.digest(), f"{name}: differs from source GGUF")
    print(f"verified {len(tensors)} tensors and {len(m.names())} section checksums")


def build(a, Job, fingerprint, die):
    if a.out and Path(a.out).exists() and not a.force:
        die(f"{a.out} exists (use --force to overwrite)")
    try:
        src = Source(a.gguf[0], "muse-glimmer")
        name = a.name or src.path.stem
        plan = Plan(src, name)
        if a.drafter:
            plan.drafter(Source(a.drafter, "dflash"))
        if a.mmproj:
            plan.vision(Source(a.mmproj, "clip"))
        sources = [{"path": s.path.name, "size": s.path.stat().st_size,
                    "fingerprint_sha256_first_last_64mib_and_size": fingerprint(s.path)}
                   for s in [x for p in plan.sources for x in (p, p.exl3) if x]]
        meta = {"format": "xolotl", "version": 2, "name": name, "arch": "museglimmer",
                "converter": {"tool": "tools/convert/convert.py"}, "sources": sources, "gguf_kv": plan.kv}
        if a.verify:
            verify(a.verify, plan)
        else:
            MG.write_pack(a, Job, die, plan.kv, plan.items, lambda tens: dict(meta, tensors=tens))
    except (S.ConvertError, OSError, ValueError, KeyError) as e:
        die(f"Muse Glimmer GGUF: {e}")
