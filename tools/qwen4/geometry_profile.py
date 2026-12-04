#!/usr/bin/env python3
"""geometry_profile.py CONFIG.json [--out cmake/geometry/NAME.cmake] [--name NAME]

Qwen4 day 0: write the strata build profile (include/strata/core/geometry.hpp, CMake -DSTRATA_GEOMETRY_PROFILE=...)
for a checkpoint's config.json (qwen4 dense, qwen4_moe, or qwen4_exp / Flash-Next). Missing fields take the
transformers class defaults of that model_type (PR #51678), so a config that only overrides a few values still
gets the shape transformers would build. Prints the profile and how it differs from Flash-Next's compiled shape.

Then:  cmake -S . -B build-<name> -G Ninja -DSTRATA_GEOMETRY_PROFILE=$PWD/cmake/geometry/<name>.cmake <usual flags>
A kernel that cannot take a value fails its static_assert at build time (that is the list of what still needs work).
"""
import argparse
import json
import os
import sys

FLASH_NEXT = dict(N_EMBD=2560, N_LAYERS=48, QSA_INTERVAL=4, SSM_STATE=128, SSM_K_HEADS=16, SSM_V_HEADS=48,
                  N_HEAD=24, N_HEAD_KV=2, HEAD_DIM=256, N_ROT=64, IDX_Q_HEADS=4, IDX_KEY_DIM=128, IDX_BLOCK=4,
                  HC=4, HC_LR=320, N_EXPERT=512, N_EXPERT_USED=10, N_FF=640, N_FF_SHEXP=640)

# transformers #51678 class defaults (configuration_qwen4*.py); the indexer of qwen4_exp is None there (the shipping
# Flash-Next config sets it), so it falls back to the compiled Flash-Next values
BASE = dict(hidden_size=2048, num_hidden_layers=40, num_attention_heads=16, num_key_value_heads=2, head_dim=256,
            linear_key_head_dim=128, linear_value_head_dim=128, linear_num_key_heads=16, linear_num_value_heads=32,
            hc_count=4, hc_lowrank=320)
DEFAULTS = {
    "qwen4": dict(BASE, intermediate_size=12288, indexer_n_heads=16, indexer_head_dim=256, indexer_compress_ratio=4),
    "qwen4_moe": dict(BASE, moe_intermediate_size=512, shared_expert_intermediate_size=512, num_experts=512,
                      num_experts_per_tok=10, indexer_n_heads=4, indexer_head_dim=256, indexer_compress_ratio=4),
    "qwen4_exp": dict(BASE, moe_intermediate_size=512, shared_expert_intermediate_size=512, num_experts=512,
                      num_experts_per_tok=10),
}


def text_config(cfg):
    t = cfg.get("text_config") or cfg
    mt = (cfg.get("model_type") or t.get("model_type") or "").replace("_text", "")
    if mt not in DEFAULTS:
        sys.exit(f"geometry_profile: model_type '{mt}' - qwen4, qwen4_moe or qwen4_exp only")
    return mt, t


def profile(cfg):
    mt, t = text_config(cfg)
    d = DEFAULTS[mt]
    g = lambda k: t.get(k) if t.get(k) is not None else d.get(k)
    p = {}
    p["N_EMBD"] = g("hidden_size")
    p["N_LAYERS"] = g("num_hidden_layers")
    lt = t.get("layer_types")
    if lt:
        full = [i for i, x in enumerate(lt) if x in ("full_attention", "indexed_attention")]
        iv = full[0] + 1 if full else 4
        if full != list(range(iv - 1, len(lt), iv)):
            sys.exit(f"geometry_profile: full-attention layers {full} are not every {iv}th - strata's schedule is periodic")
        p["QSA_INTERVAL"] = iv
    else:
        p["QSA_INTERVAL"] = t.get("full_attention_interval", 4)
    if g("linear_key_head_dim") != g("linear_value_head_dim"):
        sys.exit("geometry_profile: GDN key and value head widths differ - strata's GDN kernels use one state size")
    p["SSM_STATE"] = g("linear_key_head_dim")
    p["SSM_K_HEADS"] = g("linear_num_key_heads")
    p["SSM_V_HEADS"] = g("linear_num_value_heads")
    p["N_HEAD"] = g("num_attention_heads")
    p["N_HEAD_KV"] = g("num_key_value_heads")
    p["HEAD_DIM"] = g("head_dim")
    prf = (t.get("rope_parameters") or {}).get("partial_rotary_factor", t.get("partial_rotary_factor", 0.25))
    p["N_ROT"] = int(p["HEAD_DIM"] * prf)
    p["IDX_Q_HEADS"] = g("indexer_n_heads") or FLASH_NEXT["IDX_Q_HEADS"]
    p["IDX_KEY_DIM"] = g("indexer_head_dim") or FLASH_NEXT["IDX_KEY_DIM"]
    p["IDX_BLOCK"] = g("indexer_compress_ratio") or FLASH_NEXT["IDX_BLOCK"]
    p["HC"] = g("hc_count")
    p["HC_LR"] = g("hc_lowrank")
    if mt == "qwen4":   # dense: no experts; the FFN width is a run-time GEMV argument (family_layout Route B)
        p["N_EXPERT"], p["N_EXPERT_USED"] = 0, 0
        p["N_FF"] = p["N_FF_SHEXP"] = FLASH_NEXT["N_FF"]   # normalised out by compiled_geometry_mismatch
        p["_dense_ffn"] = g("intermediate_size")
    else:
        p["N_EXPERT"] = g("num_experts")
        p["N_EXPERT_USED"] = g("num_experts_per_tok")
        p["N_FF"] = g("moe_intermediate_size")
        p["N_FF_SHEXP"] = g("shared_expert_intermediate_size")
    return mt, p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--name")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    mt, p = profile(cfg)
    name = a.name or f"{mt}-{p['N_EMBD']}x{p['N_LAYERS']}"
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "cmake", "geometry", name + ".cmake")
    lines = [f"# strata geometry profile {name}: written by tools/qwen4/geometry_profile.py from {os.path.abspath(a.config)}",
             f"# model_type {mt}" + (f"; dense FFN width {p['_dense_ffn']} (run-time)" if "_dense_ffn" in p else "")]
    diff = []
    for k, v in p.items():
        if k.startswith("_"):
            continue
        lines.append(f"set(STRATA_GEOM_{k} {int(v)})")
        if FLASH_NEXT[k] != v and not (mt == "qwen4" and k in ("N_EXPERT", "N_EXPERT_USED")):
            diff.append(f"{k} {FLASH_NEXT[k]} -> {v}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {os.path.normpath(out)}")
    print("differs from Flash-Next's compiled shape: " + (", ".join(diff) if diff else "nothing (the default build runs it)"))


if __name__ == "__main__":
    main()
