#!/usr/bin/env python3
"""A trained drafter (train.py --out) back into the drafter's GGUF: a copy of the original with the trained tensors written over it, in the forms they
had (MXFP8 projections, bf16 tables, fp32 norms and router rows). The engine reads it with XOLOTL_DRAFTER=<file>.

    export.py TRAINED.pt OUT.gguf [--gguf ORIGINAL]            only the experts it kept, 2.4 GB
    export.py TRAINED.pt OUT.gguf --experts FILE.x3            the experts as squeeze.py made them, about 2 bits
    export.py TRAINED.pt OUT.gguf --whole                      all 128 a stage, for --draft-experts with the ranking it was trained with"""
import argparse, shutil, sys
from pathlib import Path
import numpy as np
import torch
from weights import ROOT
from gguf_reader import GGUFFile

OF_STAGE = dict(wq_a="attn_q_a.weight", wq_b="attn_q_b.weight", wkv="attn_kv.weight", wo_a="attn_output_a.weight", wo_b="attn_output_b.weight", q_norm="attn_q_a_norm.weight", kv_norm="attn_kv_a_norm.weight", sink="attn_sinks.weight",
                attn_norm="attn_norm.weight", ffn_norm="ffn_norm.weight", sh_w1="ffn_gate_shexp.weight", sh_w3="ffn_up_shexp.weight", sh_w2="ffn_down_shexp.weight", hc_attn_fn="hc_attn_fn.weight", hc_attn_scale="hc_attn_scale.weight",
                hc_attn_base="hc_attn_base.weight", hc_ffn_fn="hc_ffn_fn.weight", hc_ffn_scale="hc_ffn_scale.weight", hc_ffn_base="hc_ffn_base.weight")
WHOLE = dict(fc="fc.weight", enc_norm="enc.output_norm.weight", out_norm="output_norm.weight", w1="markov_w1.weight", w2="markov_w2.weight", conf="conf_proj.weight")
E4M3 = np.array([(-1.0 if c & 128 else 1.0) * ((c & 7) / 8 * 2.0 ** -6 if not c >> 3 & 15 else (1 + (c & 7) / 8) * 2.0 ** ((c >> 3 & 15) - 7)) for c in range(256)], np.float32); E4M3[[127, 255]] = np.nan


def mxfp8(v):
    """fp32 values (a multiple of 128) -> 132 bytes a 128: four UE8M0 scales, then the E4M3 codes, each to the nearest."""
    x = np.asarray(v, np.float32).reshape(-1, 4, 32); top = np.abs(x).max(-1); e = np.where(top > 0, np.ceil(np.log2(np.maximum(top, 1e-38) / 448)), 0).clip(-126, 127).astype(np.int32)
    y = np.ldexp(x, -e[..., None]); grid = E4M3[:127]; mid = (grid[1:] + grid[:-1]) / 2; a = np.abs(y); c = np.searchsorted(mid, a, "left").astype(np.uint8); tie = (c < 126) & (a == mid[np.minimum(c, 125)]) & (c & 1 == 1); c = c + tie
    out = np.empty((len(x), 132), np.uint8); out[:, :4] = e + 127; out[:, 4:] = (c | (np.signbit(y) << 7).astype(np.uint8)).reshape(-1, 128); return out.reshape(-1)


def mxfp8_values(b): b = b.reshape(-1, 132); return (E4M3[b[:, 4:]].reshape(-1, 4, 32) * np.ldexp(np.float32(1), b[:, :4].astype(np.int32) - 127)[..., None]).reshape(-1)


def bf16(v): u = np.asarray(v, np.float32).view(np.uint32); return ((u + 0x7fff + (u >> 16 & 1)) >> 16).astype(np.uint16)


def plan(model, kept):
    """(tensor name, first element, values) of everything trained."""
    for k, n in WHOLE.items(): yield n, 0, model[k]
    for l, ids in enumerate(kept):
        for k, n in OF_STAGE.items(): yield f"blk.{l}.{n}", 0, model[f"stage.{l}.{k}"]
        r = model[f"stage.{l}.router"]
        for i, e in enumerate(ids): yield f"blk.{l}.ffn_gate_inp.weight", e * r.shape[1], r[i]


def form_of(size, n): return next(k for k, b in (("f32", 4 * n), ("bf16", 2 * n), ("mxfp8", n // 128 * 132), ("mxfp4", n // 32 * 17)) if b <= size < b + 32)


def trimmed(t, g, by, ends, a):
    """The drafter with the experts it kept only: the engine takes the number of each stage from the tensors' shapes."""
    from gguf_writer import GGUFWriter
    names = {n: k for k, n in WHOLE.items()} | {f"blk.{l}.{n}": f"stage.{l}.{k}" for l in range(len(t["kept"])) for k, n in OF_STAGE.items()}; w = GGUFWriter()
    for k, v in g.metadata.items(): w.add(k, v, g.meta_types[k])
    w.add("dflash.kept_experts", ",".join(map(str, sum(t["kept"], []))), "string"); worst = 0.0; x3 = torch.load(a.experts, map_location="cpu", mmap=True) if a.experts else None
    if x3:
        if x3["kept"] != t["kept"]: raise SystemExit("the squeezed experts are not the ones the drafter was trained with")
        w.add("dflash.squeezed_half_bits", round(2 * x3["bits"]), "u32")
        for l, b in enumerate(x3["blobs"]): w.add_raw(f"blk.{l}.ffn_squeezed_exps", [b.shape[1], b.shape[0]], "I8", b.numpy().tobytes())
    with open(a.gguf, "rb") as f:
        for x in g.tensors:
            if x3 and x.name.endswith("_exps.weight"): continue
            size = ends[ends.index(x.offset) + 1] - x.offset; n = int(np.prod(x.shape)); form = form_of(size, n); shape = list(x.shape); base = g.data_start + x.offset
            if x.name in names:
                v = t["model"][names[x.name]].float().numpy().reshape(-1); raw = v.astype("<f4") if form == "f32" else bf16(v) if form == "bf16" else mxfp8(v)
                if form == "mxfp8": worst = max(worst, float(np.linalg.norm(mxfp8_values(raw) - v) / np.linalg.norm(v)))
            elif x.name.endswith(("_exps.weight", "ffn_gate_inp.weight", "exp_probs_b.bias")):
                l = int(x.name.split(".")[1]); ids = t["kept"][l]; shape[-1] = len(ids); one = n // x.shape[-1]
                if x.name.endswith("ffn_gate_inp.weight"): raw = t["model"][f"stage.{l}.router"].float().numpy().astype("<f4").reshape(-1)
                else: each = one * 4 if form == "f32" else one // 32 * 17; raw = np.concatenate([np.fromfile(f, np.uint8, each) for e in ids if f.seek(base + e * each) >= 0])
            else: f.seek(base); raw = np.fromfile(f, np.uint8, {"f32": 4 * n, "bf16": 2 * n, "mxfp8": n // 128 * 132, "mxfp4": n // 32 * 17}[form])
            w.add_raw(x.name, shape, {"f32": "F32", "bf16": "BF16", "mxfp8": "MXFP8", "mxfp4": "MXFP4"}[form], raw.tobytes())
    w.write(a.out); print(f"{Path(a.out).stat().st_size / 2 ** 30:.2f} GiB, experts a stage {[len(k) for k in t['kept']]}, largest rounding error {worst:.2%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("trained"); ap.add_argument("out"); ap.add_argument("--gguf", default="/media/Crucial1TB/ds41-1214-mtp/dspark-1214.gguf"); ap.add_argument("--whole", action="store_true"); ap.add_argument("--experts", help="FILE.x3 of squeeze.py"); ap.add_argument("--check", action="store_true", help="write nothing: the original's own values against TRAINED"); a = ap.parse_args()
    t = torch.load(a.trained, map_location="cpu"); g = GGUFFile(a.gguf); by = {x.name: x for x in g.tensors}; ends = sorted([x.offset for x in g.tensors] + [Path(a.gguf).stat().st_size - g.data_start]); worst = 0.0
    if not a.check and not a.whole: return trimmed(t, g, by, ends, a)
    if not a.check: shutil.copyfile(a.gguf, a.out)
    with open(a.gguf if a.check else a.out, "rb" if a.check else "r+b") as f:
        for name, first, v in plan(t["model"], t["kept"]):
            x = by[name]; v = v.float().numpy().reshape(-1); n = int(np.prod(x.shape)); size = ends[ends.index(x.offset) + 1] - x.offset
            form = next(k for k, b in (("f32", 4 * n), ("bf16", 2 * n), ("mxfp8", n // 128 * 132)) if b <= size < b + 32); at = g.data_start + x.offset + first * (4 if form == "f32" else 2)
            if form == "mxfp8": at = g.data_start + x.offset
            raw = v.astype("<f4") if form == "f32" else bf16(v) if form == "bf16" else mxfp8(v); back = v if form == "f32" else (raw.astype(np.uint32) << 16).view(np.float32) if form == "bf16" else mxfp8_values(raw); worst = max(worst, float(np.linalg.norm(back - v) / (np.linalg.norm(v) + 1e-30)))
            f.seek(at)
            if a.check: old = np.frombuffer(f.read(raw.nbytes), raw.dtype); old = old if form == "f32" else (old.astype(np.uint32) << 16).view(np.float32) if form == "bf16" else mxfp8_values(old); print(f"{name} {form} differs by {np.linalg.norm(old - v) / (np.linalg.norm(v) + 1e-30):.2e}") if first == 0 else None
            else: f.write(raw.tobytes())
    print(f"largest rounding error of a tensor: {worst:.2%}" + ("" if a.check else f"; written {a.out}"))


if __name__ == "__main__": main()
