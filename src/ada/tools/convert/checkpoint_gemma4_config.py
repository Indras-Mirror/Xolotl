"""Text-config normalisation for Gemma 4 checkpoints."""
from __future__ import annotations

import model_sections as S


def _as_int(v: object, label: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise S.ConvertError(f"config.json: {label} must be an integer, got {v!r}")
    return v


def normalize_text_config(tc: dict) -> dict:
    """Resolve `global_head_dim` and `num_global_key_value_heads` from `per_layer_config` when absent."""
    out = dict(tc)
    plc = out.get("per_layer_config")
    if plc is not None:
        if not isinstance(plc, dict):
            raise S.ConvertError(f"config.json: per_layer_config must be a dict, got {type(plc).__name__}")
        if plc:
            kinds = list(out["layer_types"])
            n_layers = _as_int(out["num_hidden_layers"], "num_hidden_layers")
            if len(kinds) != n_layers:
                raise S.ConvertError(f"config.json: len(layer_types) ({len(kinds)}) != num_hidden_layers ({n_layers})")
            by_layer: dict[int, dict] = {}
            for raw_k, entry in plc.items():
                if isinstance(raw_k, bool):
                    raise S.ConvertError(f"config.json: per_layer_config key {raw_k!r} is not a layer index")
                try:
                    idx = int(raw_k)
                except (TypeError, ValueError) as e:
                    raise S.ConvertError(f"config.json: per_layer_config key {raw_k!r} is not a layer index") from e
                if idx < 0 or idx >= n_layers:
                    raise S.ConvertError(
                        f"config.json: per_layer_config layer {raw_k!r} out of range (0..{n_layers - 1})")
                if idx in by_layer:
                    raise S.ConvertError(f"config.json: duplicate per_layer_config entry for layer {idx}")
                if not isinstance(entry, dict):
                    raise S.ConvertError(f"config.json: per_layer_config[{raw_k!r}] must be a dict")
                for k, v in entry.items():
                    if k not in ("head_dim", "num_key_value_heads") and (k not in out or out[k] != v):
                        raise S.ConvertError(
                            f"config.json: per_layer_config[{raw_k!r}] overrides unsupported key {k!r}")
                by_layer[idx] = entry
            base_hd = _as_int(out["head_dim"], "head_dim")
            base_nkv = _as_int(out["num_key_value_heads"], "num_key_value_heads")
            kev = bool(out.get("attention_k_eq_v"))
            top_hd = out.get("global_head_dim")
            top_nkv = out.get("num_global_key_value_heads")
            if top_hd is not None:
                top_hd = _as_int(top_hd, "global_head_dim")
            if top_nkv is not None:
                top_nkv = _as_int(top_nkv, "num_global_key_value_heads")
            full_hds: set[int] = set()
            full_nkvs: set[int] = set()
            for idx, kind in enumerate(kinds):
                entry = by_layer.get(idx, {})
                ehd = entry.get("head_dim")
                enkv = entry.get("num_key_value_heads")
                if ehd is not None:
                    ehd = _as_int(ehd, f"per_layer_config[{idx}].head_dim")
                if enkv is not None:
                    enkv = _as_int(enkv, f"per_layer_config[{idx}].num_key_value_heads")
                if kind == "sliding_attention":
                    if ehd is not None and ehd != base_hd:
                        raise S.ConvertError(
                            f"config.json: sliding_attention layer {idx} overrides head_dim to "
                            f"{ehd!r} (expected {base_hd})")
                    if enkv is not None and enkv != base_nkv:
                        raise S.ConvertError(
                            f"config.json: sliding_attention layer {idx} overrides num_key_value_heads to "
                            f"{enkv!r} (expected {base_nkv})")
                elif kind == "full_attention":
                    hd = ehd if ehd is not None else (top_hd if top_hd is not None else base_hd)
                    nkv = enkv if enkv is not None else (top_nkv if top_nkv is not None else base_nkv)
                    full_hds.add(hd)
                    full_nkvs.add(nkv)
                else:
                    raise S.ConvertError(f"config.json: unsupported layer_types[{idx}] = {kind!r}")
            if len(full_hds) > 1:
                raise S.ConvertError(f"config.json: full_attention layers disagree on head_dim: {sorted(full_hds)}")
            if len(full_nkvs) > 1:
                raise S.ConvertError(
                    f"config.json: full_attention layers disagree on num_key_value_heads: {sorted(full_nkvs)}")
            if full_hds:
                full_hd = next(iter(full_hds))
                if top_hd is not None and top_hd != full_hd:
                    raise S.ConvertError(
                        f"config.json: global_head_dim ({top_hd}) disagrees with per_layer_config ({full_hd})")
                out["global_head_dim"] = full_hd
            if full_nkvs:
                full_nkv = next(iter(full_nkvs))
                if not kev and full_nkv != base_nkv:
                    raise S.ConvertError(
                        f"config.json: full_attention num_key_value_heads ({full_nkv}) differs from "
                        f"num_key_value_heads ({base_nkv}) without attention_k_eq_v")
                if top_nkv is not None and top_nkv != full_nkv:
                    raise S.ConvertError(
                        f"config.json: num_global_key_value_heads ({top_nkv}) disagrees with "
                        f"per_layer_config ({full_nkv})")
                if kev or top_nkv is not None:
                    out["num_global_key_value_heads"] = full_nkv
    if out.get("global_head_dim") is None:
        raise S.ConvertError("config.json: missing global_head_dim")
    if out.get("attention_k_eq_v") and out.get("num_global_key_value_heads") is None:
        raise S.ConvertError("config.json: missing num_global_key_value_heads")
    return out
