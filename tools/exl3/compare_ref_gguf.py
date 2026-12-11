#!/usr/bin/env python3
"""tools/exl3/compare_ref_gguf.py - gate that ember4-dense.gguf matches llama.cpp's qwen4exp GGUF semantics.

For every tensor name present in BOTH ember4-dense.gguf and the 29 GB reference GGUF (same base model, converted by
llama.cpp-qwen4exp), dequantize both with gguf-py and print the relative L1 distance and Pearson correlation.  PASS
requires every common tensor to have rel L1 <= 0.03: the reference is Q8_0 for some tensors (embedding), so a few
tenths of a percent of quantisation noise is expected; a missing converter transform shows up as rel L1 ~ 0.5-1.5.

Names only in one file are listed.  The EXL3 records (attention/GDN projections, shared expert, lm_head) and the
routed experts exist only in the reference and are listed there (the engine takes them from dense.exl3/experts.exl3);
the reference merges ssm_beta_alpha and hc_*_down_inject, so those source-side names are listed as one-sided too.

The pack is checked as well: one norm row is read back from pack/dense.bin and compared with the GGUF tensor and with
the HF safetensor it came from, so a pack that missed the llama.cpp +1 fails even if the GGUF is right.

Run with the gguf-py venv:  /home/mal/.venvs/qwen4x/bin/python tools/exl3/compare_ref_gguf.py
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TOOLS = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import gguf  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

import ember_to_xolotl as conv  # noqa: E402
from ember_safetensors import RawShards  # noqa: E402

OURS = pathlib.Path("/media/mal/Team CX2/qwen4-35b/ember4-xolotl/ember4-dense.gguf")
REF = pathlib.Path("/media/mal/NVME1TB/Xolotl/qwen4/xq/out-v4c/Qwen4-35B-A3B-XQ-29GB.gguf")
REL_L1_MAX = 0.03
CHUNK = 1 << 22                                                # elements per float64 metric chunk


def load_tensors(path: pathlib.Path) -> dict[str, "gguf.TensorInfo"]:
    reader = gguf.GGUFReader(str(path))
    return {t.name: t for t in reader.tensors}


def f32(t) -> np.ndarray:
    """The tensor dequantised to float32, GGUF dimension order (ne0 first)."""
    a = np.asarray(t.data)
    if t.tensor_type == gguf.GGMLQuantizationType.F32:
        return a.view(np.float32).reshape(tuple(t.shape))
    return dequantize(a, t.tensor_type).reshape(tuple(t.shape))


def metrics(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(relative L1 distance sum|a-b|/sum|b|, Pearson correlation), chunked to bound memory."""
    a = np.ascontiguousarray(a, dtype=np.float32).reshape(-1)
    b = np.ascontiguousarray(b, dtype=np.float32).reshape(-1)
    n = 0
    sa = sb = sab = saa = sbb = sl1 = sabs = 0.0
    for i in range(0, a.size, CHUNK):
        x = a[i:i + CHUNK].astype(np.float64)
        y = b[i:i + CHUNK].astype(np.float64)
        n += x.size
        sa += x.sum()
        sb += y.sum()
        sabs += np.abs(y).sum()
        sl1 += np.abs(x - y).sum()
        sab += np.dot(x, y)
        saa += np.dot(x, x)
        sbb += np.dot(y, y)
    rel_l1 = sl1 / sabs if sabs else (0.0 if sl1 == 0.0 else float("inf"))
    den = (n * saa - sa * sa) * (n * sbb - sb * sb)
    corr = (n * sab - sa * sb) / np.sqrt(den) if den > 0 else (1.0 if np.array_equal(a, b) else 0.0)
    return float(rel_l1), float(corr)


def read_pack_index(path: pathlib.Path) -> dict[str, list[str]]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        f = line.split()
        rows[f[0]] = f
    return rows


def pack_values(bin_path: pathlib.Path, row: list[str], shape: tuple[int, ...]) -> tuple[np.ndarray, str]:
    """One index.txt row -> (float32 view of dense.bin, index kind).  Fields: name shard kind len offset dst ne0..."""
    kind, size, offset = row[2], int(row[4]), int(row[5])
    with open(bin_path, "rb") as f:
        f.seek(offset)
        raw = f.read(size)
    if len(raw) != size:
        raise ValueError("dense.bin: short read")
    if kind == "2":                                            # F32
        return np.frombuffer(raw, dtype="<f4").reshape(shape), kind
    if kind == "4":                                            # BF16
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return u.view(np.float32).reshape(shape), kind
    if kind == "5":                                            # F16
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape), kind
    raise ValueError(f"index kind {kind} is not a float form; the norm is served natively")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default=str(OURS))
    ap.add_argument("--ref", default=str(REF))
    ap.add_argument("--pack", default=None, help="pack dir (default: beside --ours)")
    ap.add_argument("--ember-dir", default=str(conv.EMBER))
    a = ap.parse_args()
    ours_path, ref_path = pathlib.Path(a.ours), pathlib.Path(a.ref)
    pack = pathlib.Path(a.pack) if a.pack else ours_path.parent / "pack"

    fails: list[str] = []
    ours = load_tensors(ours_path)
    ref = load_tensors(ref_path)
    only_ours = sorted(set(ours) - set(ref))
    only_ref = sorted(set(ref) - set(ours))
    common = sorted(set(ours) & set(ref))
    print("tensors: ours %d, reference %d, common %d (only ours %d, only reference %d)"
          % (len(ours), len(ref), len(common), len(only_ours), len(only_ref)))
    print("only in ember4-dense.gguf: " + (", ".join(only_ours) if only_ours else "(none)"))
    print("only in reference: " + (", ".join(only_ref) if only_ref else "(none)"))

    print("\n%-44s %-7s %10s %8s" % ("tensor", "ref", "rel L1", "corr"))
    results = []
    for name in common:
        ta, tb = ours[name], ref[name]
        shape_a, shape_b = tuple(ta.shape), tuple(tb.shape)
        try:
            va, vb = f32(ta), f32(tb)
        except Exception as e:                                 # noqa: BLE001 - report, do not abort the gate
            fails.append(f"{name}: dequantise failed: {e}")
            continue
        note = ""
        if shape_a != shape_b:
            # The reference stores shared_expert_gate as (n_embd, 1); the engine's file keeps it 1-D.  Same data,
            # so compare the flattened values; only a different element count is a failure.
            if va.size != vb.size:
                fails.append(f"{name}: shape {shape_a} != reference {shape_b}")
                print("%-44s %-7s %10s %8s   SHAPE %s != %s"
                      % (name, tb.tensor_type.name, "-", "-", shape_a, shape_b))
                continue
            note = "  [shape %s vs %s, compared flat]" % (shape_a, shape_b)
        rel_l1, corr = metrics(va, vb)
        print("%-44s %-7s %10.3g %8.4f%s" % (name, tb.tensor_type.name, rel_l1, corr, note))
        results.append((rel_l1, name, tb.tensor_type.name, corr))
        if rel_l1 > REL_L1_MAX:
            fails.append(f"{name}: rel L1 {rel_l1:.4g} > {REL_L1_MAX} (ref {tb.tensor_type.name}, corr {corr:.4f})")

    print("\n10 worst tensors by rel L1:")
    for rel_l1, name, ty, corr in sorted(results, reverse=True)[:10]:
        print("  %-44s %-7s rel L1 %10.4g  corr %8.4f" % (name, ty, rel_l1, corr))

    # ---- the pack: the llama.cpp +1 must have reached the norms (dense.bin is built from the GGUF)
    print("\npack norm checks (pack/dense.bin vs GGUF and vs the HF safetensor):")
    idx_path, bin_path = pack / "index.txt", pack / "dense.bin"
    norms = [("blk.0.hc_attn_norm.weight", True, conv.LM + "layers.0.attn_hyper_connection.hc_norm.weight"),
             ("blk.1.ple_norm_key.weight", True, conv.LM + "layers.1.ple.norm_key.weight"),
             ("blk.3.indexer.q_norm.weight", True, conv.LM + "layers.3.self_attn.indexer.q_layernorm.weight"),
             ("output_hc_norm.weight", True, conv.LM + "hyper_connection_mixer.hc_norm.weight"),
             ("blk.0.ssm_norm.weight", False, conv.LM + "layers.0.linear_attn.norm.weight")]
    if not idx_path.exists() or not bin_path.exists():
        fails.append("pack: index.txt/dense.bin missing")
        print("  pack index/dense.bin missing")
    else:
        rows = read_pack_index(idx_path)
        sh = RawShards(pathlib.Path(a.ember_dir))
        for name, plus_one, src in norms:
            if name not in rows:
                fails.append(f"pack: {name} missing from index.txt")
                print("  %-32s MISSING from index.txt" % name)
                continue
            row = rows[name]
            try:
                pv, kind = pack_values(bin_path, row, tuple(ours[name].shape))
            except Exception as e:                             # noqa: BLE001 - a gate failure, not a crash
                fails.append(f"pack: {name}: {e}")
                print("  %-32s FAIL %s" % (name, e))
                continue
            gv = f32(ours[name]).reshape(-1)
            hv = sh.f32(src).reshape(-1)
            want = hv + 1.0 if plus_one else hv
            rel_gguf, _ = metrics(pv.reshape(-1), gv)
            rel_hf, _ = metrics(pv.reshape(-1), want)
            rel_hf_noplus, _ = metrics(pv.reshape(-1), hv)
            ok = rel_gguf <= REL_L1_MAX and rel_hf <= 1e-6 and (not plus_one or rel_hf_noplus > 1e-3)
            print("  %-32s kind %s  vs GGUF %.3g  vs HF%s %.3g  vs HF %.3g  %s"
                  % (name, kind, rel_gguf, "+1" if plus_one else "", rel_hf, rel_hf_noplus,
                     "PASS" if ok else "FAIL"))
            if not ok:
                fails.append(f"pack: {name}: vs GGUF {rel_gguf:.4g}, vs HF{'+1' if plus_one else ''} {rel_hf:.4g}")

    print("\nfailures: %d" % len(fails))
    for f in fails:
        print("  FAIL " + f)
    print("PASS" if not fails else "FAIL")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
