"""Self-tuning run configs: catalogue model + variant + files dir + live hardware probe -> serve.server config JSON.

Runs at every launch (never baked at install): it reads the CURRENT hardware (free VRAM per card, free RAM) and
picks context, KV type, kv-vram/resident cells, arena, card roles, drafters and vision device so the config always
fits.  User overrides are honoured: opts["ctx"], opts["kv"], opts["card"], opts["port"], opts["extras_off"].

    from xolotl_models import catalog, hw, tune
    model = catalog.model_by_id("inkling-xqt")
    variant = catalog.default_variant(model)
    cfg, summary = tune.run_config(model, variant, "/models/inkling-xqt", hw.probe(), {"engine_dir": "/opt/xolotl/bin"})
    print("\\n".join(summary))       # first line = explain(): "context 512K (NVIDIA GeForce RTX 4090 24 GB card, 23.8 GB free) - KV k8v4 - DSpark on ..."
    json.dump(cfg, open("run.json", "w"))   # python -m serve.server --config run.json --port N

If nothing fits (not enough free VRAM/RAM, unsupported class, or variant needs more RAM than the machine has) the
return is (None, [reason, ...]) - a config that exceeds the fixture's free memory is never emitted.

opts keys:
    engine_dir   dir holding the engine binaries (required; exe names: ds41_generate, strata, xolotl-dense,
                 xolotl-inkling, xolotl-glimmer, xolotl-lfm3, xolotl-hy4, ernie_generate) plus sidecars
                 (strata-vision, xolotl-lfm3-vision/-speech, ds41_vision.py) in the same directory
    data_dir     Xolotl checkout data/ dir for engine data files (default: <engine_dir>/../data).  Used by the
                 QFN layout (expert-profile.bin, mtp/rt) and the dense draft vocabulary.
    cwd, log, log_dir, tokenizer, port, ctx, kv, card (nvidia-smi index), extras_off (list of extra ids, or
    True/"*" to turn every extra off), sparse (Inkling --kv-sparse cells), pack (Qwen4 pack dir), engram
    ((l1, l14) or (l1, l14, hot) absolute paths for DeepSeek external Engram tables), routes (ERNIE routes.bin),
    companion (Hy4 second shard), draft_vocab (dense draft vocab), mmproj (QFN vision projector), python
    (DeepSeek vision sidecar interpreter), min_ctx (floor for a ctx cut; default MIN_CTX = 65536)

Fit order when memory is short (every engine rule): (a) max context with the default KV fully in VRAM; (b) newer /
    cheaper KV from kv_options; (c) KV residency/streaming where the engine supports it (Inkling --kv-vram on any
    card class, strata --kv-resident, dense --kv-resident); (d) only then shrink ctx in steps, never below MIN_CTX
    unless opts["min_ctx"] lowers it.  Below the floor the return is (None, [reason naming what to free]).

Measured KV sizes live in catalog.json `tuning.kv_bytes_per_token` with a `kv_basis` note per model (derived from
docs/INKLING.md, docs/LFM3.md, docs/QWEN4.md, docs/QFN_SPEED.md, setup.py UD_FIT_KV_BYTES and the xol-* wrapper
heads); VRAM/RAM budgets add a per-engine overhead (vram_overhead_gb, ram_base_gb / ram_overhead_gb) and the
extras' own needs.  All figures are GiB unless a catalog field says size_gb (decimal GB from the HF API).
"""
from __future__ import annotations

import os
import socket
from pathlib import Path

from . import catalog as catalog_mod
from . import hw as hwmod

GIB = 1 << 30
ENGINE_EXE = {
    "ds41": "ds41_generate",
    "strata": "strata",
    "dense": "xolotl-dense",
    "inkling": "xolotl-inkling",
    "glimmer": "xolotl-glimmer",
    "lfm3": "xolotl-lfm3",
    "hy4": "xolotl-hy4",
    "ernie": "ernie_generate",
}
MIN_CTX = 65536


class TuneError(RuntimeError):
    """Bad catalog/opts input (unknown engine, unknown kv type, missing engine_dir...)."""


class _NoFit(Exception):
    def __init__(self, reason: str, lines: list[str] | None = None):
        super().__init__(reason)
        self.reason = reason
        self.lines = lines or []


# --- small helpers -----------------------------------------------------------------------------------------------------

def _p(files_dir: str | os.PathLike, rel: str) -> str:
    """Join a repo-relative logical path onto the local files directory (POSIX-style separators in the catalog)."""
    if not rel:
        return str(files_dir)
    if os.path.isabs(rel):
        return rel
    return os.path.join(str(files_dir), *rel.split("/"))


def _free_ram(hw: dict) -> float | None:
    r = hw.get("ram_free_gb")
    if isinstance(r, (int, float)):
        return float(r)
    t = hw.get("ram_total_gb")
    return float(t) if isinstance(t, (int, float)) else None


def _free_port(preferred: int) -> int:
    """The preferred TCP port if it is free on 127.0.0.1, else the next free port up (preferred+1..+32)."""
    for port in range(int(preferred), int(preferred) + 33):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("127.0.0.1", port))
                return port
        except OSError:
            continue
    return int(preferred)


def _fmt_ctx(ctx: int) -> str:
    if ctx % 1024 == 0:
        return f"{ctx // 1024}K"
    return str(ctx)


def _round_ctx(ctx: int, step: int, down: bool = True) -> int:
    if step <= 1:
        return ctx
    q = (ctx // step) * step
    if not down and q < ctx:
        q += step
    return max(step, q)


def _preference(kv: str, tuning: dict, kv_override: bool) -> list[str]:
    """[kv] plus cheaper alternatives from kv_options (never used when the user set kv explicitly)."""
    if kv_override:
        return [kv]
    kv_bytes = tuning["kv_bytes_per_token"]
    cheaper = [k for k in tuning["kv_options"] if kv_bytes[k] < kv_bytes[kv]]
    cheaper.sort(key=lambda k: kv_bytes[k], reverse=True)
    return [kv] + cheaper


def _min_ctx(opts: dict, desired: int) -> int:
    """The context floor: MIN_CTX (65536), or opts["min_ctx"], never above the desired context."""
    if opts.get("min_ctx") is not None:
        floor = int(opts["min_ctx"])
    else:
        floor = MIN_CTX
    return max(1, min(floor, int(desired)))


def _fit_ctx(desired: int, ctx_max: int, step: int, opts: dict, kvs: list[str],
             fits_full, fits_res=None) -> tuple[int, str, str] | None:
    """Pick (ctx, kv, mode) by the shared fit order.

    kvs is in preference order (default KV first, then cheaper options).  At the desired context: (a) the default
    KV fully in VRAM, (b) a cheaper KV fully in VRAM, (c) KV residency/streaming (fits_res).  Only when none fit,
    shrink the context in halving steps (never below the floor) and repeat the same order."""
    target = _round_ctx(min(int(ctx_max), int(desired)), step)
    floor = _min_ctx(opts, target)

    def try_at(ctx: int):
        for kv in kvs:
            if fits_full(ctx, kv):
                return ctx, kv, "full"
        if fits_res is not None:
            for kv in kvs:
                if fits_res(ctx, kv):
                    return ctx, kv, "res"
        return None

    got = try_at(target)
    if got is not None:
        return got
    ctx = target
    while ctx > floor:
        nxt = _round_ctx(max(floor, ctx // 2), step)
        if nxt >= ctx:
            nxt = max(floor, ctx - step)
        if nxt >= ctx:
            break
        ctx = nxt
        got = try_at(ctx)
        if got is not None:
            return got
    return None


def _dense_resident(ctx: int, kb: int, free_vram: float, weights: float, overhead: float,
                    extras_vram: float, ram_room_gb: float | None, cap: int,
                    attn_layers: int, mtp_layers: int) -> int | None:
    """Largest per-head KV cell count <= cap that fits VRAM for xolotl-dense --kv-resident N.

    The MTP block's own cache stays whole in VRAM; only the trunk attention layers spill the cells past N.
    Returns None when not even 8192 (or ctx) cells fit or the spilled host part exceeds RAM."""
    total_layers = attn_layers + mtp_layers
    if total_layers <= 0 or attn_layers <= 0:
        return None
    trunk_frac = attn_layers / total_layers
    mtp_bytes = ctx * kb * (mtp_layers / total_layers)
    room = (free_vram - weights - overhead - extras_vram) * GIB - mtp_bytes
    per_cell = kb * trunk_frac
    if room <= 0 or per_cell <= 0:
        return None
    n_max = min(ctx, cap, int(room // per_cell))
    min_res = min(8192, ctx)
    if n_max < min_res:
        return None
    n = n_max if n_max >= ctx else (n_max // 4096) * 4096
    if ram_room_gb is not None:
        need_n = ctx - int(ram_room_gb * GIB // per_cell)
        if n < need_n:
            n = ctx if need_n >= ctx else ((need_n + 4095) // 4096) * 4096
    if n < min_res or n > n_max:
        return None
    return min(n, ctx)


# --- extra / template resolution ---------------------------------------------------------------------------------------

def _render(value: str, files_dir: str) -> str:
    return value.replace("{dir}", str(files_dir).rstrip("/\\").rstrip(os.sep))


def _render_list(items: list[str], files_dir: str) -> list[str]:
    return [_render(x, files_dir) for x in items]


def _render_env(env: dict, files_dir: str) -> dict:
    return {str(k): _render(str(v), files_dir) for k, v in (env or {}).items()}


# --- explain -----------------------------------------------------------------------------------------------------------

def explain(plan: dict) -> str:
    """The one-line launch summary, e.g. 'context 512K (NVIDIA GeForce RTX 4090 24 GB card, 23.8 GB free) - KV fp4 - DSpark + vision on - uncensor LoRA on'."""
    card = plan.get("card") or {}
    name = card.get("name") or f"GPU {card.get('index', '?')}"
    vram = card.get("vram_total_gb")
    free = card.get("vram_free_gb")
    vram_s = f"{vram:g} GB card, {free:.1f} GB free" if isinstance(vram, (int, float)) and isinstance(free, (int, float)) \
        else f"{vram} GB card"
    s = f"context {_fmt_ctx(int(plan['ctx']))} ({name} {vram_s}) - KV {plan['kv']}"
    kv_vram = plan.get("kv_vram")
    if kv_vram and int(kv_vram) < int(plan["ctx"]):
        s += f", {int(kv_vram) // 1024}K on the card, rest in RAM"
    if plan.get("arena_gib"):
        s += f" - arena {plan['arena_gib']} GiB"
    for e in plan.get("extras") or []:
        s += f" - {e['label']} {'on' if e['on'] else 'off'}"
    return s


# --- engine rules ------------------------------------------------------------------------------------------------------

def _rule_ds41(r, t, per, opts):
    """DeepSeek-V4.1 (ds41_generate): dual-card expert tier with --remote-device 1, --kv-fp4, 80 GiB RAM arena."""
    main, helper = r["main"], r["helper"]
    free_vram = float(main.get("vram_free_gb", 0))
    free_ram = r["free_ram"]
    extras_vram = r["extras_vram"]
    extras_ram = r["extras_ram"]
    ctx_max = t["max_ctx"]
    step = t.get("ctx_step", 256)
    desired = opts.get("ctx") or per.get("ctx") or ctx_max
    kv_explicit = opts.get("kv") is not None
    kv0 = opts.get("kv") or per.get("kv") or t["kv_default"]
    kvs = _preference(kv0, t, kv_explicit)
    kv_bytes = t["kv_bytes_per_token"]
    vram_base = float(t.get("vram_base_gb", 5.0))
    margin = float(t.get("vram_margin_gb", 1.5))
    ram_overhead = float(t.get("ram_overhead_gb", 12.0))
    min_arena = int(t.get("min_arena_gib", 36))
    arena = int(per.get("arena_gib", t.get("arena_gib", 60)))
    lines: list[str] = []
    if free_ram is not None:
        room = free_ram - ram_overhead - extras_ram
        if arena > room:
            new_arena = int(room)
            if new_arena < min_arena:
                raise _NoFit(
                    f"no: needs ~{arena + ram_overhead + extras_ram:.0f} GB RAM free for the arena ({arena} GiB + overhead); "
                    f"this machine has {free_ram:.1f} GB free")
            lines.append(f"arena {new_arena} GiB (reduced from {arena}: {free_ram:.1f} GB RAM free)")
            arena = new_arena

    def need_vram(ctx: int, kv: str | None = None) -> float:
        return vram_base + ctx * kv_bytes[kv or kv0] / GIB + margin + extras_vram

    target = _round_ctx(min(ctx_max, int(desired)), step)
    floor = _min_ctx(opts, target)
    got = _fit_ctx(desired, ctx_max, step, opts, kvs, lambda c, k: need_vram(c, k) <= free_vram)
    if got is None:
        need = need_vram(floor)
        raise _NoFit(
            f"no: {main.get('name', 'GPU')} has {free_vram:.1f} GB VRAM free; DS4.1 needs ~{need:.1f} GB at the "
            f"{_fmt_ctx(floor)} minimum context ({vram_base:g} GB working set + {margin:g} GB margin + KV); "
            f"free ~{max(0.0, need - free_vram):.1f} GB or lower opts['min_ctx']")
    ctx, kv, _ = got
    if ctx < target:
        lines.append(f"context reduced to {_fmt_ctx(ctx)} to fit {free_vram:.1f} GB free VRAM")
    if r["class"] == "12" and arena < 80:
        lines.append("12 GB class: the arena is smaller than 80 GiB, so decode reads missing experts from NVMe "
                     "(expect single-digit tok/s; community: RTX 3060 + 46 GB RAM 8-10 tok/s, RTX 5070 + 64 GB "
                     "4.7 tok/s on upstream builds); untested on 12 GB with ds41_generate")

    engram = opts.get("engram")
    engram_hot = opts.get("engram_hot")
    if engram is None and isinstance(t.get("engram"), dict) and t["engram"].get("l1") and t["engram"].get("l14"):
        engram = (_p(r["files_dir"], t["engram"]["l1"]), _p(r["files_dir"], t["engram"]["l14"]))
        engram_hot = engram_hot or (_p(r["files_dir"], t["engram"]["hot"]) if t["engram"].get("hot") else None)
    if isinstance(engram, (list, tuple)) and len(engram) >= 2:
        e = [str(x) for x in engram]
        args = ["--engram", f"{e[0]}:{e[1]}"]
        if engram_hot or len(e) > 2:
            hot = _p(r["files_dir"], t["engram"]["hot"]) if (engram_hot is None and len(e) < 3) else (engram_hot or e[2])
            args += ["--engram-hot", str(hot)]
    else:
        args = []
        if not r["extras_off_all"]:
            manual = [e for e in r["model_extras"] if e.get("manual") and e.get("default") and e["id"] not in r["extras_disabled"]]
            for e in manual:
                lines.append(f"manual step [{e['id']}]: {e['about']}")

    gguf = _p(r["files_dir"], r["variant"]["model_file"])
    args = ["-m", gguf, "--backend", "cuda", "--experts", "gpu"] + args
    if t.get("rank"):
        args += ["--rank", _p(r["files_dir"], t["rank"])]
    args += ["--ctx", str(ctx), "--stop", "1", "--arena-adapt",
             "--route-bias", "1.0", "--route-bias-file", "1.0",
             "--arena-gib", str(arena), "--prompt-batch", str(per.get("prompt_batch", 32768)),
             "--tier-batch-pcie", "0.25", "--vram-margin", f"{margin:g}"]
    if kv == "fp4":
        args += ["--kv-fp4"]
    if helper is not None:
        args += ["--remote-device", "1"]
    args += r["args_extra"]

    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    env.update(t.get("env") or {})
    if helper is not None:
        env.update(t.get("dual_env") or {})
    env.update(r["env_extra"])
    if r["vision"]:
        env.setdefault("STRATA_SERVE_DSPARK", r["vision_mmproj_path"])

    cfg: dict = {}
    if helper is not None:
        cfg["gpu"] = [main["index"], helper["index"]]
        cfg["gpu_order"] = "as_given"
    else:
        cfg["gpu"] = [main["index"]]
        cfg["gpu_order"] = "as_given"
    if r["vision"] == "sidecar" and r["vision_mmproj_path"]:
        v = {"exe": opts.get("vision_exe") or str(Path(r["engine_dir"]) / "ds41_vision.py"),
             "mmproj": r["vision_mmproj_path"], "model": gguf, "threads": 8, "gpu": False}
        if opts.get("python"):
            v["python"] = str(opts["python"])
        cfg["vision"] = v
    return {
        "args": args, "env": env, "extra_config": cfg,
        "plan": {"ctx": ctx, "kv": kv, "arena_gib": arena},
        "lines": lines,
        "need_vram": need_vram(ctx, kv),
    }


def _rule_ernie(r, t, per, opts):
    """ERNIE-5.5 (ernie_generate): 80 GiB RAM arena, --slots cache, MLA KV, dual-card via --remote-device 1."""
    main, helper = r["main"], r["helper"]
    free_vram = float(main.get("vram_free_gb", 0))
    free_ram = r["free_ram"]
    extras_vram, extras_ram = r["extras_vram"], r["extras_ram"]
    ctx_max = t["max_ctx"]
    step = t.get("ctx_step", 256)
    desired = opts.get("ctx") or per.get("ctx") or ctx_max
    kv_explicit = opts.get("kv") is not None
    kv0 = opts.get("kv") or per.get("kv") or t["kv_default"]
    kvs = _preference(kv0, t, kv_explicit)
    kv_bytes = t["kv_bytes_per_token"]
    vram_base = float(t.get("vram_base_gb", 6.0))
    ram_overhead = float(t.get("ram_overhead_gb", 16.0))
    min_arena = int(t.get("min_arena_gib", 32))
    arena = int(per.get("arena_gib", t.get("arena_gib", 80)))
    lines: list[str] = []
    if free_ram is not None:
        room = free_ram - ram_overhead - extras_ram
        if arena > room:
            new_arena = int(room)
            if new_arena < min_arena:
                raise _NoFit(
                    f"no: needs ~{arena + ram_overhead + extras_ram:.0f} GB RAM free ({arena} GiB arena + overhead); "
                    f"this machine has {free_ram:.1f} GB free")
            lines.append(f"arena {new_arena} GiB (reduced from {arena}: {free_ram:.1f} GB RAM free)")
            arena = new_arena

    def need_vram(ctx: int, kv: str | None = None) -> float:
        return vram_base + ctx * kv_bytes[kv or kv0] / GIB + extras_vram

    target = _round_ctx(min(ctx_max, int(desired)), step)
    floor = _min_ctx(opts, target)
    got = _fit_ctx(desired, ctx_max, step, opts, kvs, lambda c, k: need_vram(c, k) <= free_vram)
    if got is None:
        need = need_vram(floor)
        raise _NoFit(
            f"no: {main.get('name', 'GPU')} has {free_vram:.1f} GB VRAM free; ERNIE needs ~{need:.1f} GB at the "
            f"{_fmt_ctx(floor)} minimum context (slots cache + working set + KV); free ~{max(0.0, need - free_vram):.1f} GB "
            f"or lower opts['min_ctx']")
    ctx, kv, _ = got
    if ctx < target:
        lines.append(f"context reduced to {_fmt_ctx(ctx)} to fit {free_vram:.1f} GB free VRAM")
    if r["class"] == "12":
        lines.append("12 GB class: untested on 12 GB; slow (most experts from RAM/NVMe)")

    gguf = _p(r["files_dir"], r["variant"]["model_file"])
    args = ["-m", gguf, "--experts", "gpu", "--cuda",
            "--slots", str(per.get("slots", t.get("slots", 2300))), "--threads", str(t.get("threads", 7)),
            "--arena-gib", str(arena), "--ds41-decode", "0",
            "--prefill-chunk", str(t.get("prefill_chunk", 256)), "--ctx", str(ctx)]
    if opts.get("routes"):
        args += ["--rank-counts", str(opts["routes"]), "--count-routes", str(opts["routes"])]
    if kv != "f16":
        args += ["--kv-mla", kv]
    if helper is not None:
        args += ["--remote-device", "1", "--pcie", str(t.get("pcie", "0.85")), "--vram-lru"]
    args += r["args_extra"]
    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    env.update(t.get("env") or {})
    env.update(r["env_extra"])
    gpu_cfg: dict = {"arch": "ernie5_5",
                     "gpu": [main["index"], helper["index"]] if helper is not None else [main["index"]],
                     "gpu_order": "as_given"}
    return {"args": args, "env": env, "extra_config": gpu_cfg,
            "plan": {"ctx": ctx, "kv": kv, "arena_gib": arena}, "lines": lines,
            "need_vram": need_vram(ctx, kv)}


def _rule_hy4(r, t, per, opts):
    """Hy4-flash (xolotl-hy4 --serve): two --gguf shards, 64K context, chunk 57600, expert tier on a 12 GB card."""
    main, helper = r["main"], r["helper"]
    free_vram = float(main.get("vram_free_gb", 0))
    extras_vram, extras_ram = r["extras_vram"], r["extras_ram"]
    extras_ram += float(t.get("ram_overhead_gb", 8.0))
    free_ram = r["free_ram"]
    if free_ram is not None and extras_ram > free_ram:
        raise _NoFit(f"no: needs ~{extras_ram:.0f} GB RAM free; this machine has {free_ram:.1f} GB free")
    ctx_max = t["max_ctx"]
    step = t.get("ctx_step", 256)
    desired = opts.get("ctx") or per.get("ctx") or ctx_max
    kv_explicit = opts.get("kv") is not None
    kv0 = opts.get("kv") or per.get("kv") or t["kv_default"]
    kvs = _preference(kv0, t, kv_explicit)
    kv_bytes = t["kv_bytes_per_token"]
    vram_base = float(t.get("vram_base_gb", 6.0))

    def need_vram(ctx: int, kv: str | None = None) -> float:
        return vram_base + ctx * kv_bytes[kv or kv0] / GIB + extras_vram

    target = _round_ctx(min(ctx_max, int(desired)), step)
    floor = _min_ctx(opts, target)
    got = _fit_ctx(desired, ctx_max, step, opts, kvs, lambda c, k: need_vram(c, k) <= free_vram)
    if got is None:
        need = need_vram(floor)
        raise _NoFit(f"no: {main.get('name', 'GPU')} has {free_vram:.1f} GB VRAM free; Hy4 needs ~{need:.1f} GB at the "
                     f"{_fmt_ctx(floor)} minimum context; free ~{max(0.0, need - free_vram):.1f} GB")
    ctx, kv, _ = got
    lines: list[str] = ["manual: Hy4 needs the external companion shard Hy4-flash-Q3_K-00002-of-00002.gguf (alesha-pro/Hy4-flash-Uncensored-GGUF; pass opts['companion'])"]
    if r["class"] == "12":
        lines.append("12 GB class: untested on 12 GB")
    if ctx < target:
        lines.append(f"context reduced to {_fmt_ctx(ctx)} to fit {free_vram:.1f} GB free VRAM")
    gguf = _p(r["files_dir"], r["variant"]["model_file"])
    companion = opts.get("companion") or _p(r["files_dir"], "Hy4-flash-Q3_K-00002-of-00002.gguf")
    args = ["--serve", "--gguf", gguf, "--gguf", str(companion),
            "--max-context", str(ctx), "--chunk", str(t.get("chunk", 57600)),
            "--spec-k", str(t.get("spec_k", 0)), "--gpus", "1"] + r["args_extra"]
    env = dict(t.get("env") or {})
    env.update(r["env_extra"])
    if helper is not None:
        env.setdefault("HY4F_TIER_DEVICE", "1")
        gpu_cfg: dict = {"gpu": [main["index"], helper["index"]], "gpu_order": "as_given"}
        lines.append("expert tier on the second card (HY4F_TIER_DEVICE=1 = ordinal 1)")
    else:
        gpu_cfg = {"gpu": main["index"]}
    return {"args": args, "env": env, "extra_config": gpu_cfg,
            "plan": {"ctx": ctx, "kv": kv}, "lines": lines, "need_vram": need_vram(ctx, kv)}


def _rule_inkling(r, t, per, opts):
    """Inkling-2-Mini (xolotl-inkling): k8v4 KV, DSpark drafter, in-engine vision; --kv-vram on any card class."""
    main = r["main"]
    free_vram = float(main.get("vram_free_gb", 0))
    free_ram = r["free_ram"]
    extras_vram, extras_ram = r["extras_vram"], r["extras_ram"]
    ctx_max = t["max_ctx"]
    step = t.get("ctx_step", 256)
    desired = opts.get("ctx") or per.get("ctx") or ctx_max
    kv_explicit = opts.get("kv") is not None
    kv0 = opts.get("kv") or per.get("kv") or t["kv_default"]
    kvs = _preference(kv0, t, kv_explicit)
    kv_bytes_map = t["kv_bytes_per_token"]
    weights = float(r["variant"]["weights_gb"])
    overhead = float(t.get("vram_overhead_gb", 0.8))
    ram_base = float(t.get("ram_base_gb", 4.0))
    is_low = r["class"] == "12"
    vision_on = r["vision"] == "in_engine"
    vision_vram = 0.6 if (vision_on and not is_low) else 0.0
    kv_vram_cells = int(per.get("kv_vram", t.get("kv_vram", 32768)))
    lines: list[str] = []
    target = _round_ctx(min(ctx_max, int(desired)), step)
    floor = _min_ctx(opts, target)
    if free_ram is not None and ram_base + extras_ram > free_ram:
        raise _NoFit(f"no: needs ~{ram_base + extras_ram:.0f} GB RAM free; this machine has {free_ram:.1f} GB free")

    def need_vram(ctx: int, kv: str, resident: int | None = None) -> float:
        kb = kv_bytes_map[kv]
        res = min(ctx, kv_vram_cells) if resident is None else resident
        return weights + res * kb / GIB + overhead + extras_vram + vision_vram

    def fits_full(ctx: int, kv: str) -> bool:
        return need_vram(ctx, kv, ctx) <= free_vram

    def fits_res(ctx: int, kv: str) -> bool:
        if ctx <= kv_vram_cells:
            return False
        if need_vram(ctx, kv) > free_vram:
            return False
        if free_ram is not None:
            host = ctx - kv_vram_cells
            if ram_base + extras_ram + host * kv_bytes_map[kv] / GIB > free_ram:
                return False
        return True

    got = _fit_ctx(desired, ctx_max, step, opts, kvs, fits_full, fits_res)
    budget_mode = False
    if got is None and is_low:
        # 12 GB class: --vram-budget-mib splits every layer's experts into a hot VRAM arena and a cold pinned-host
        # RAM arena (src/program/inkling_main.cpp:545-742).  The budget is TOTAL VRAM: non-expert weights + K/V
        # (only the --kv-vram resident cells) + a 768 MiB engine reserve + the hot experts; the rest spill to RAM.
        safety = 0.4
        reserve = float(t.get("budget_reserve_gb", 0.75))
        nonexpert = float(t.get("nonexpert_gb", 1.7))
        min_hot = float(t.get("budget_min_hot_gb", 0.1))
        budget_gib = free_vram - extras_vram - safety

        def fits_budget(c: int, kv: str) -> bool:
            if budget_gib <= 0:
                return False
            kb2 = kv_bytes_map[kv]
            res2 = min(c, kv_vram_cells)
            kv_gib = res2 * kb2 / GIB
            if budget_gib - nonexpert - kv_gib - reserve < min_hot:
                return False
            cold = max(0.0, weights - budget_gib + kv_gib + reserve)
            if free_ram is not None:
                host2 = (c - res2) * kb2 / GIB
                if ram_base + extras_ram + host2 + cold > free_ram:
                    return False
            return True

        got_b = _fit_ctx(desired, ctx_max, step, opts, kvs, lambda c, k: False, fits_budget)
        if got_b is not None:
            got = got_b
            budget_mode = True
    if got is None:
        if is_low:
            kb = kv_bytes_map[kv0]
            res = min(floor, kv_vram_cells)
            kv_gib = res * kb / GIB
            nonexpert = float(t.get("nonexpert_gb", 1.7))
            reserve = float(t.get("budget_reserve_gb", 0.75))
            min_hot = float(t.get("budget_min_hot_gb", 0.1))
            budget_gib = free_vram - extras_vram - 0.4
            if budget_gib - nonexpert - kv_gib - reserve < min_hot:
                need = nonexpert + kv_gib + reserve + min_hot
                raise _NoFit(
                    f"no: {main.get('name', 'GPU')} has {free_vram:.1f} GB VRAM free; Inkling on 12 GB needs a VRAM budget "
                    f"for the non-expert weights (~{nonexpert:.1f} GB) + {_fmt_ctx(res)} K/V (~{kv_gib:.1f} GB) + 0.75 GB "
                    f"reserve + hot experts; free ~{max(0.0, need - budget_gib):.1f} GB VRAM or lower opts['min_ctx']")
            host = (floor - res) * kb / GIB
            cold = max(0.0, weights - budget_gib + kv_gib + reserve)
            ram_need = ram_base + extras_ram + host + cold
            raise _NoFit(
                f"no: needs ~{ram_need:.1f} GB RAM free for the {_fmt_ctx(floor)} K/V spill (~{host:.1f} GB) + the cold "
                f"experts (~{cold:.1f} GB) in budget mode (this machine has "
                f"{'?' if free_ram is None else f'{free_ram:.1f} GB'} free); "
                f"free ~{max(0.0, ram_need - (free_ram or 0.0)):.1f} GB RAM or lower opts['min_ctx']")
        kb = kv_bytes_map[kv0]
        res = min(floor, kv_vram_cells)
        vram_need = weights + res * kb / GIB + overhead + extras_vram + vision_vram
        if vram_need > free_vram:
            raise _NoFit(
                f"no: {main.get('name', 'GPU')} has {free_vram:.1f} GB VRAM free; Inkling needs ~{vram_need:.1f} GB at the "
                f"{_fmt_ctx(floor)} minimum context (weights {weights:.1f} GB + {_fmt_ctx(res)} K/V on the card + overhead); "
                f"free ~{max(0.0, vram_need - free_vram):.1f} GB VRAM or lower opts['min_ctx']")
        host = floor - res
        ram_need = ram_base + extras_ram + host * kb / GIB
        raise _NoFit(
            f"no: needs ~{ram_need:.1f} GB RAM free for the pinned K/V spill at the {_fmt_ctx(floor)} minimum context "
            f"(this machine has {'?' if free_ram is None else f'{free_ram:.1f} GB'} free); "
            f"free ~{max(0.0, ram_need - (free_ram or 0.0)):.1f} GB RAM or lower opts['min_ctx']")
    ctx, kv, mode = got
    cold_gibs = 0.0
    budget_gib = 0.0
    if budget_mode:
        use_kv_vram = ctx > kv_vram_cells
        resident = min(ctx, kv_vram_cells)
        budget_gib = free_vram - extras_vram - 0.4
        cold_gibs = max(0.0, weights - budget_gib + resident * kv_bytes_map[kv] / GIB
                        + float(t.get("budget_reserve_gb", 0.75)))
    else:
        use_kv_vram = mode == "res" and ctx > kv_vram_cells
        resident = kv_vram_cells if use_kv_vram else ctx
    host = ctx - resident
    if ctx < target:
        lines.append(f"context reduced to {_fmt_ctx(ctx)} to fit {free_vram:.1f} GB free VRAM / "
                     f"{'?' if free_ram is None else f'{free_ram:.1f} GB'} free RAM")

    gguf = _p(r["files_dir"], r["variant"]["model_file"])
    args = ["--native", gguf, "--context", str(ctx), "--kv-type", kv]
    if use_kv_vram:
        args += ["--kv-vram", str(kv_vram_cells)]
    if opts.get("sparse"):
        args += ["--kv-sparse", str(int(opts["sparse"]))]
    if budget_mode:
        args += ["--vram-budget-mib", str(int(budget_gib * 1024))]
    args += r["args_extra"]
    if vision_on and is_low:
        args += ["--vision-device", "cpu"]
    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    if r["extras_on_ids"] and "dspark-drafter" in r["extras_on_ids"]:
        env["XOLOTL_DSPARK_ADAPT"] = "1"
    if is_low:
        env.setdefault("XOLOTL_TQP_MMQ", "1")
    env.update(r["env_extra"])
    cfg: dict = {"arch": "inkling2_loop", "gpu": main["index"],
                 "image_pad": "<|unused_200054|>", "vision_start": "<|content_image|>",
                 "reasoning_budget_tokens": 65536}
    if vision_on:
        cfg["vision"] = {"in_engine": True, "max_tokens": 4096}
    if host > 0:
        lines.append(f"K/V: {resident // 1024}K cells on the card + {host // 1024}K in pinned RAM (~{host * kv_bytes_map[kv] / GIB:.1f} GiB)")
    if budget_mode:
        lines.append(f"experts split: hot in VRAM, rest in pinned RAM (budget mode, decode slower; "
                     f"~{cold_gibs:.1f} GiB of experts cold) - untested on 12 GB GPU")
    return {"args": args, "env": env, "extra_config": cfg,
            "plan": {"ctx": ctx, "kv": kv, "kv_vram": kv_vram_cells if use_kv_vram else None},
            "lines": lines,
            "need_vram": (budget_gib + extras_vram) if budget_mode else need_vram(ctx, kv, resident)}


def _rule_dense(r, t, per, opts):
    """Qwen3.8-27B dense (xolotl-dense): qwen35 hybrid attention, 256K max, k8v4 default, --kv-resident before a ctx cut."""
    main = r["main"]
    free_vram = float(main.get("vram_free_gb", 0))
    free_ram = r["free_ram"]
    extras_vram, extras_ram = r["extras_vram"], r["extras_ram"]
    ctx_max = t["max_ctx"]
    step = t.get("ctx_step", 1)
    desired = opts.get("ctx") or per.get("ctx") or ctx_max
    kv_explicit = opts.get("kv") is not None
    kv0 = opts.get("kv") or per.get("kv") or t["kv_default"]
    kvs = _preference(kv0, t, kv_explicit)
    kv_bytes_map = t["kv_bytes_per_token"]
    weights = float(r["variant"]["weights_gb"])
    overhead = float(t.get("vram_overhead_gb", 0.9))
    ram_base = float(t.get("ram_base_gb", 6.0))
    attn_layers = int(t.get("full_attn_layers", 16))
    mtp_layers = int(t.get("mtp_layers", 1))
    res_cap = int(per.get("kv_resident", t.get("kv_resident", 32768)))
    vision = r["vision"] == "sidecar"
    vision_vram = float(r["vision_vram"]) if vision else 0.0
    other_vram = extras_vram - vision_vram
    lines: list[str] = []
    ram_room = None if free_ram is None else free_ram - ram_base - extras_ram
    if ram_room is not None and ram_room < 0:
        raise _NoFit(f"no: needs ~{ram_base + extras_ram:.0f} GB RAM free; this machine has {free_ram:.1f} GB free")
    target = _round_ctx(min(ctx_max, int(desired)), step)
    floor = _min_ctx(opts, target)
    total_layers = attn_layers + mtp_layers
    trunk_frac = attn_layers / total_layers if total_layers else 1.0

    def vram_add(vision_gpu: bool) -> float:
        return other_vram + (vision_vram if (vision and vision_gpu) else 0.0)

    def full_ok(ctx: int, kv: str, vision_gpu: bool) -> bool:
        return weights + ctx * kv_bytes_map[kv] / GIB + overhead + vram_add(vision_gpu) <= free_vram

    def full_fits(ctx: int, kv: str) -> bool:
        if vision:
            return full_ok(ctx, kv, True) or full_ok(ctx, kv, False)
        return full_ok(ctx, kv, False)

    def resident_n(ctx: int, kv: str, vision_gpu: bool) -> int | None:
        return _dense_resident(ctx, kv_bytes_map[kv], free_vram, weights, overhead, vram_add(vision_gpu),
                               ram_room, res_cap, attn_layers, mtp_layers)

    def res_fits(ctx: int, kv: str) -> bool:
        if vision:
            return resident_n(ctx, kv, True) is not None or resident_n(ctx, kv, False) is not None
        return resident_n(ctx, kv, False) is not None

    got = _fit_ctx(desired, ctx_max, step, opts, kvs, full_fits, res_fits)
    if got is None:
        kb = kv_bytes_map[kv0]
        vram_need = weights + floor * kb / GIB + overhead + other_vram
        if vram_need > free_vram:
            msg = (f"no: {main.get('name', 'GPU')} has {free_vram:.1f} GB VRAM free; the dense engine needs ~{vram_need:.1f} GB "
                   f"at the {_fmt_ctx(floor)} minimum context (weights {weights:.1f} GB + KV + overhead); "
                   f"free ~{max(0.0, vram_need - free_vram):.1f} GB VRAM or lower opts['min_ctx']")
            if t.get("no_fit_hint"):
                msg += f" - {t['no_fit_hint']}"
            raise _NoFit(msg)
        raise _NoFit(f"no: needs ~{ram_base + extras_ram:.1f} GB RAM free for the spilled K/V; "
                     f"this machine has {'?' if free_ram is None else f'{free_ram:.1f} GB'} free")
    ctx, kv, mode = got
    kb = kv_bytes_map[kv]
    if mode == "full":
        vision_gpu = bool(vision and full_ok(ctx, kv, True))
        resident = ctx
        kv_vram_gib = ctx * kb / GIB
    else:
        vision_gpu = False
        n = None
        if vision:
            n_gpu = resident_n(ctx, kv, True)
            if n_gpu is not None:
                vision_gpu, n = True, n_gpu
        if n is None:
            n = resident_n(ctx, kv, False)
        if n is None:
            raise TuneError("internal: dense residency result vanished after selection")
        resident = n
        mtp_bytes = ctx * kb * (mtp_layers / total_layers)
        kv_vram_gib = (mtp_bytes + resident * kb * trunk_frac) / GIB
    if vision and not vision_gpu:
        lines.append("vision encoder on the CPU (no VRAM left for the tower on the GPU)")
    if ctx < target:
        lines.append(f"context reduced to {_fmt_ctx(ctx)} to fit {free_vram:.1f} GB free VRAM / "
                     f"{'?' if free_ram is None else f'{free_ram:.1f} GB'} free RAM")

    gguf = _p(r["files_dir"], r["variant"]["model_file"])
    args = ["--native", gguf, "--context", str(ctx), "--kv", kv]
    if resident < ctx:
        args += ["--kv-resident", str(resident)]
    args += r["args_extra"]
    if "mtp" in r["extras_on_ids"] and opts.get("draft_vocab"):
        args += ["--draft-vocab", str(opts["draft_vocab"])]
    else:
        dv = os.path.join(r["data_dir"], "packs", "qwen3.8-27b", "draft-vocab-131072.i32")
        if "mtp" in r["extras_on_ids"] and os.path.exists(dv):
            args += ["--draft-vocab", dv]
    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    env.update(r["env_extra"])
    cfg: dict = {"gpu": main["index"], "reasoning_budget_tokens": 65536}
    if vision and r["vision_mmproj_path"]:
        cfg["vision"] = {"exe": opts.get("vision_exe") or str(Path(r["engine_dir"]) / "strata-vision"),
                         "mmproj": r["vision_mmproj_path"], "model": gguf,
                         "gpu": bool(vision_gpu), "max_tokens": 6144}
    need_vram = weights + kv_vram_gib + overhead + vram_add(vision_gpu)
    return {"args": args, "env": env, "extra_config": cfg,
            "plan": {"ctx": ctx, "kv": kv, "kv_vram": resident if resident < ctx else None},
            "lines": lines, "need_vram": need_vram}


def _rule_lfm3(r, t, per, opts):
    """LFM3-Omni-2B (xolotl-lfm3 + vision/speech helpers): 128K max context, k8v4 KV default, tiny."""
    main = r["main"]
    free_vram = float(main.get("vram_free_gb", 0))
    free_ram = r["free_ram"]
    extras_vram, extras_ram = r["extras_vram"], r["extras_ram"]
    ctx_max = t["max_ctx"]
    step = t.get("ctx_step", 256)
    desired = opts.get("ctx") or per.get("ctx") or ctx_max
    kv_explicit = opts.get("kv") is not None
    kv0 = opts.get("kv") or per.get("kv") or t["kv_default"]
    kvs = _preference(kv0, t, kv_explicit)
    kv_bytes_map = t["kv_bytes_per_token"]
    weights = float(r["variant"]["weights_gb"])
    overhead = float(t.get("vram_overhead_gb", 0.5))
    ram_base = float(t.get("ram_base_gb", 2.0))
    if free_ram is not None and ram_base + extras_ram > free_ram:
        raise _NoFit(f"no: needs ~{ram_base + extras_ram:.0f} GB RAM free; this machine has {free_ram:.1f} GB free")
    target = _round_ctx(min(ctx_max, int(desired)), step)
    floor = _min_ctx(opts, target)

    def need_vram(ctx: int, kv: str) -> float:
        return weights + ctx * kv_bytes_map[kv] / GIB + overhead + extras_vram

    got = _fit_ctx(desired, ctx_max, step, opts, kvs, lambda c, k: need_vram(c, k) <= free_vram)
    if got is None:
        need = need_vram(floor, kv0)
        raise _NoFit(
            f"no: {main.get('name', 'GPU')} has {free_vram:.1f} GB VRAM free; LFM3 needs ~{need:.1f} GB at the "
            f"{_fmt_ctx(floor)} minimum context; free ~{max(0.0, need - free_vram):.1f} GB or lower opts['min_ctx']")
    ctx, kv, _ = got
    lines: list[str] = []
    if ctx < target:
        lines.append(f"context reduced to {_fmt_ctx(ctx)} to fit {free_vram:.1f} GB free VRAM")
    gguf = _p(r["files_dir"], r["variant"]["model_file"])
    vision = r["vision"] == "lfm3"
    args = ["--native", gguf, "--context", str(ctx), "--kv-type", kv, "--ubatch", str(t.get("ubatch", 512))]
    if vision:
        args += ["--speech-exe", opts.get("speech_exe") or str(Path(r["engine_dir"]) / "xolotl-lfm3-speech")]
    args += r["args_extra"]
    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    env.update(r["env_extra"])
    cfg: dict = {"gpu": main["index"], "model_name": "lfm3-omni-2b"}
    if vision and r["vision_mmproj_path"]:
        cfg["vision"] = {"exe": opts.get("vision_exe") or str(Path(r["engine_dir"]) / "xolotl-lfm3-vision"),
                         "mmproj": r["vision_mmproj_path"], "model": gguf, "gpu": True, "av": True}
    return {"args": args, "env": env, "extra_config": cfg, "plan": {"ctx": ctx, "kv": kv},
            "lines": lines, "need_vram": need_vram(ctx, kv)}


def _rule_glimmer(r, t, per, opts):
    """Muse Glimmer (xolotl-glimmer): q8 K/V (6.6 KB/token), vision sidecar on the CPU when VRAM is tight."""
    main = r["main"]
    free_vram = float(main.get("vram_free_gb", 0))
    extras_vram = r["extras_vram"]
    ctx_max = t["max_ctx"]
    step = t.get("ctx_step", 256)
    desired = opts.get("ctx") or per.get("ctx") or ctx_max
    kv_explicit = opts.get("kv") is not None
    kv0 = opts.get("kv") or per.get("kv") or t["kv_default"]
    kvs = _preference(kv0, t, kv_explicit)
    kv_bytes_map = t["kv_bytes_per_token"]
    weights = float(r["variant"].get("weights_gb", 16.0))
    overhead = float(t.get("vram_overhead_gb", 0.8))
    target = _round_ctx(min(ctx_max, int(desired)), step)
    floor = _min_ctx(opts, target)

    def need_vram(ctx: int, kv: str) -> float:
        return weights + ctx * kv_bytes_map[kv] / GIB + overhead + extras_vram

    got = _fit_ctx(desired, ctx_max, step, opts, kvs, lambda c, k: need_vram(c, k) <= free_vram)
    if got is None:
        need = need_vram(floor, kv0)
        raise _NoFit(f"no: {main.get('name', 'GPU')} has {free_vram:.1f} GB VRAM free; Glimmer needs "
                     f"~{need:.1f} GB at the {_fmt_ctx(floor)} minimum context; free ~{max(0.0, need - free_vram):.1f} GB "
                     f"or lower opts['min_ctx']")
    ctx, kv, _ = got
    lines: list[str] = []
    if ctx < target:
        lines.append(f"context reduced to {_fmt_ctx(ctx)} to fit {free_vram:.1f} GB free VRAM")
    gguf = _p(r["files_dir"], r["variant"]["model_file"])
    args = ["--native", gguf, "--context", str(ctx), "--kv-type", kv] + r["args_extra"]
    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    env.update(r["env_extra"])
    cfg: dict = {"arch": "muse-glimmer", "gpu": main["index"], "bos_token": "<|begin_of_text|>"}
    if r["vision"] == "sidecar" and r["vision_mmproj_path"]:
        cfg["vision"] = {"exe": opts.get("vision_exe") or str(Path(r["engine_dir"]) / "xolotl-glimmer-vision"),
                         "mmproj": r["vision_mmproj_path"], "model": gguf, "gpu": False,
                         "max_tokens": 4096, "video_mode": "native", "video_max_frames": 600}
        cfg.update(image_pad="<|patch|>", vision_start="<|image_start|>", video_pad="<|video|>")
    return {"args": args, "env": env, "extra_config": cfg, "plan": {"ctx": ctx, "kv": kv},
            "lines": lines, "need_vram": need_vram(ctx, kv)}


def _rule_strata(r, t, per, opts):
    """Xolotl `strata` engine: Qwen4 (qwen4exp, pack built locally) and QFN Flash-Next (pack-qfn45) layouts."""
    layout = t.get("strata_layout", "qwen4")
    main = r["main"]
    free_vram = float(main.get("vram_free_gb", 0))
    free_ram = r["free_ram"]
    extras_vram, extras_ram = r["extras_vram"], r["extras_ram"]
    ctx_max = t["max_ctx"]
    step = t.get("ctx_step", 1)
    desired = opts.get("ctx") or per.get("ctx") or ctx_max
    kv_explicit = opts.get("kv") is not None
    kv0 = opts.get("kv") or per.get("kv") or t["kv_default"]
    kvs = _preference(kv0, t, kv_explicit)
    kv_bytes_map = t["kv_bytes_per_token"]
    variant = r["variant"]
    weights = float(variant["weights_gb"])
    overhead = float(t.get("vram_overhead_gb", 0.7))
    ram_base = float(t.get("ram_base_gb", 12.0))
    resident_cap = int(per.get("kv_resident", t.get("kv_resident", 32768)))
    lines: list[str] = []
    # The engine keeps every routed expert in a RAM arena and caches the hot ones on the GPU (--expert-cache auto), so
    # RAM must hold the arena + the process + the K/V spill; a starved arena reads experts from disk every token
    # (10x slower).  On a card too small for the whole core (12 GB class) only the dense part + a minimum expert cache
    # must fit VRAM: "hybrid" (measured 20 Dec on an RTX 3060 + 31 GB RAM cap, 29 GB file: 33-53 tok/s, PCIe 3.0 x4).
    arena = float(variant.get("arena_gib") or 0.0)
    hybrid = bool(variant.get("dense_vram_gb")) and weights + overhead + extras_vram > free_vram
    if hybrid:
        weights = float(variant["dense_vram_gb"]) + float(t.get("min_expert_cache_gb", 2.0))
    ram_fixed = ram_base + arena
    if free_ram is not None and ram_fixed + extras_ram > free_ram:
        raise _NoFit(f"no: needs ~{ram_fixed + extras_ram:.0f} GB RAM free ({arena:.1f} GiB expert arena + "
                     f"{ram_base:.1f} GiB for the engine); this machine has {free_ram:.1f} GB free - close other programs "
                     f"or pick a smaller variant")
    target = _round_ctx(min(ctx_max, int(desired)), step)
    floor = _min_ctx(opts, target)

    def need_vram_at(ctx: int, kv: str) -> float:
        resident = min(ctx, resident_cap)
        return weights + resident * kv_bytes_map[kv] / GIB + overhead + extras_vram

    def fits(ctx: int, kv: str) -> bool:
        resident = min(ctx, resident_cap)
        if need_vram_at(ctx, kv) > free_vram:
            return False
        if free_ram is not None:
            host = (ctx - resident) * kv_bytes_map[kv] / GIB
            if ram_fixed + extras_ram + host > free_ram:
                return False
        return True

    got = _fit_ctx(desired, ctx_max, step, opts, kvs, fits)
    if got is None:
        kb = kv_bytes_map[kv0]
        res = min(floor, resident_cap)
        vram_need = weights + res * kb / GIB + overhead + extras_vram
        if vram_need > free_vram:
            raise _NoFit(
                f"no: {main.get('name', 'GPU')} has {free_vram:.1f} GB VRAM free; the {layout} engine needs ~{vram_need:.1f} GB "
                f"VRAM at the {_fmt_ctx(floor)} minimum context; free ~{max(0.0, vram_need - free_vram):.1f} GB or lower opts['min_ctx']")
        ram_need = ram_fixed + extras_ram + (floor - res) * kb / GIB
        raise _NoFit(
            f"no: needs ~{ram_need:.1f} GB RAM free for the pinned K/V spill at the {_fmt_ctx(floor)} minimum context "
            f"(this machine has {'?' if free_ram is None else f'{free_ram:.1f} GB'} free); "
            f"free ~{max(0.0, ram_need - (free_ram or 0.0)):.1f} GB RAM or lower opts['min_ctx']")
    ctx, kv, _ = got
    kv_bytes = kv_bytes_map[kv]
    resident = min(ctx, resident_cap)
    host = ctx - resident
    if ctx < target:
        lines.append(f"context reduced to {_fmt_ctx(ctx)} to fit {free_vram:.1f} GB free VRAM / "
                     f"{'?' if free_ram is None else f'{free_ram:.1f} GB'} free RAM")
    elif ctx < int(ctx_max) and int(t.get("native_ctx", ctx_max)) == ctx:
        lines.append(f"context {_fmt_ctx(ctx)}: native limit on this class (no YaRN; {_fmt_ctx(int(ctx_max))} "
                     f"would need YaRN + more K/V)")

    gguf = _p(r["files_dir"], r["variant"]["model_file"])
    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    env.update(r["env_extra"])
    cfg: dict = {"gpu": main["index"], "fit_max_tokens": True}
    if layout == "qfn":
        pack_dir = _p(r["files_dir"], "pack-qfn45")
        profile = opts.get("expert_profile") or os.path.join(r["data_dir"], "expert-profile.bin")
        mtp_dir = opts.get("mtp") or os.path.join(r["data_dir"], "mtp", "rt")
        args = ["--pack", pack_dir, "--native", gguf, "--ple-gguf", gguf, "--ple-io", "direct",
                "--expert-profile", profile, "--expert-cache", "auto", "--prefill", "auto",
                "--spec", str(t.get("spec", 4)), "--spec-min-p", "0.5", "--mtp", mtp_dir,
                "--max-context", str(ctx), "--kv", kv, "--kv-resident", str(resident)]
        if per.get("yarn") and ctx > int(t["native_ctx"]):
            args += ["--rope-scaling", "yarn", "--rope-scale", "2", "--yarn-orig-ctx", str(int(t["native_ctx"]))]
        args += r["args_extra"]
        mmproj = opts.get("mmproj")
        if mmproj:
            args += ["--vision"]
            cfg["vision"] = {"exe": opts.get("vision_exe") or str(Path(r["engine_dir"]) / "strata-vision"),
                             "mmproj": str(mmproj), "model": gguf, "gpu": True, "max_tokens": 6144,
                             "lazy": True, "lazy_reserve_mib": 2400, "lazy_idle_s": 300}
        env.update(t.get("route_resident") or {})
        cfg["vram_elastic"] = True
        cfg["reasoning_budget_tokens"] = int(t.get("reasoning_budget_tokens", 32768))
        cfg["tokenizer"] = _p(r["files_dir"], t["tokenizer"])
        cfg["model_name"] = "Swift15-QFN-XQ-45GB-Xolotl"
    else:
        pack_dir = opts.get("pack") or _p(r["files_dir"], "pack")
        profile = opts.get("expert_profile") or _p(r["files_dir"], "qwen4exp-40x256.bin")
        conv = int(t.get("conversation_cache_mib", 8192))
        args = ["--pack", pack_dir, "--native", gguf, "--ple-gguf", gguf,
                "--expert-profile", profile, "--expert-cache", str(t.get("expert_cache", "auto")),
                "--prefill", "auto", "--spec", str(t.get("spec", 4)), "--spec-min-p", "0.5",
                "--max-context", str(ctx), "--kv", kv, "--kv-resident", str(resident),
                "--conversation-cache-mib", str(conv), "--conversation-cache-min-tokens", "4096"]
        args += r["args_extra"]
        cfg["reasoning_budget_tokens"] = int(t.get("reasoning_budget_tokens", 32000))
        cfg["tokenizer"] = _p(r["files_dir"], t["tokenizer"])
        cfg["model_name"] = "Qwen4-35B-A3B-Xolotl"
    if host > 0:
        lines.append(f"K/V: {resident // 1024}K cells in VRAM + {host // 1024}K streaming from pinned RAM (~{host * kv_bytes / GIB:.1f} GiB)")
    if hybrid:
        if arena:
            arena_txt = f"all experts in a {arena:.1f} GiB RAM arena"
        else:
            arena_txt = f"all experts in RAM (~{ram_base:g} GiB incl. the expert arena)"
        lines.append(f"hybrid: dense layers on the GPU, {arena_txt}, the hot ones cached in the "
                     f"rest of the VRAM (decode depends on PCIe speed; keep other programs' RAM use low)")
    elif arena:
        lines.append(f"expert arena {arena:.1f} GiB of RAM")
    need_vram = weights + resident * kv_bytes / GIB + overhead + extras_vram
    return {"args": args, "env": env, "extra_config": cfg,
            "plan": {"ctx": ctx, "kv": kv, "kv_vram": resident if host > 0 else None},
            "lines": lines, "need_vram": need_vram}


_RULES = {
    "ds41": _rule_ds41,
    "strata": _rule_strata,
    "dense": _rule_dense,
    "inkling": _rule_inkling,
    "glimmer": _rule_glimmer,
    "lfm3": _rule_lfm3,
    "hy4": _rule_hy4,
    "ernie": _rule_ernie,
}


# --- run_config --------------------------------------------------------------------------------------------------------

def engine_exe(engine_id: str, engine_dir: str | os.PathLike) -> str:
    if engine_id not in ENGINE_EXE:
        raise TuneError(f"unknown engine id {engine_id!r} (known: {', '.join(ENGINE_EXE)})")
    return os.path.join(str(engine_dir), ENGINE_EXE[engine_id])


def _choose_card_and_class(model: dict, variant: dict, hw: dict, tuning: dict, opts: dict) -> dict:
    """Resolve the hardware class, main card and helper card for this variant/opts (or raise _NoFit)."""
    cards = sorted([g for g in (hw.get("gpus") or []) if hwmod.card_class(g.get("vram_total_gb")) is not None],
                   key=lambda c: c.get("index", 0))
    tokens = hwmod.class_tokens(hw)
    classes = list(variant.get("classes") or [])
    per_class = tuning.get("per_class") or {}
    if not cards:
        raise _NoFit("no: no NVIDIA card with 10 GB+ VRAM was found (gpus: []); these engines need a CUDA card")
    vclasses = set(classes)
    if not (vclasses & tokens):
        needs = catalog_mod.class_needs(variant, None)
        biggest = max((c.get("vram_total_gb", 0) for c in cards), default=0)
        need = float(needs.get("vram_gb", 0))
        want = "a 24 GB class card" if need >= hwmod.CARD_24_GB else f"a {need:g} GB+ card"
        raise _NoFit(f"no: {model.get('name', model.get('id'))} needs {want} (classes {classes}); "
                     f"this machine is {hwmod.classify(hw)} (largest card {biggest:g} GB)")
    ram_total = hw.get("ram_total_gb")

    def ram_short(cls: str) -> str | None:
        need = float(catalog_mod.class_needs(variant, cls).get("ram_gb", 0))
        if ram_total is not None and ram_total < need:
            return f"no: needs ~{need:g} GB RAM on a {cls} class card (this machine has {ram_total:g} GB)"
        return None

    override = opts.get("card")
    if override is not None:
        match = [c for c in cards if c.get("index") == int(override)]
        if not match:
            raise _NoFit(f"no: card {override} not found (cards: {[c.get('index') for c in cards]})")
        main = match[0]
        card_cls = hwmod.card_class(main.get("vram_total_gb"))
        if card_cls not in vclasses or card_cls not in per_class:
            raise _NoFit(f"no: card {override} ({main.get('vram_total_gb')} GB) is a {card_cls} class card; "
                         f"{model.get('id')} supports {classes}")
        cls = card_cls
        needs = catalog_mod.class_needs(variant, cls)
        if main.get("vram_total_gb", 0) < float(needs.get("vram_gb", 0)):
            raise _NoFit(f"no: card {override} has {main.get('vram_total_gb')} GB; needs {float(needs.get('vram_gb', 0)):g} GB")
        short = ram_short(cls)
        if short:
            raise _NoFit(short)
        rest = [c for c in cards if c is not main]
        helper = None
        if opts.get("dual") and needs.get("helper_vram_gb"):
            hs = [c for c in rest if c.get("vram_total_gb", 0) >= float(needs["helper_vram_gb"])]
            helper = hs[0] if hs else None
            if helper is None:
                raise _NoFit(f"no: no second card with {needs['helper_vram_gb']} GB+ for the expert tier")
        return {"class": cls, "main": main, "helper": helper}

    # enumerate every supported (class, main card, helper card) option, then pick the freest main card
    options: list[tuple[tuple, str, dict, dict | None]] = []
    shorts: list[str] = []
    pref_rank = {"24+12": 0, "24": 1, "12": 2, "24+24": 3}
    n24 = catalog_mod.class_needs(variant, "24+12")
    hneed = n24.get("helper_vram_gb")
    if "24+12" in vclasses and "24+12" in tokens and "24+12" in per_class and hneed:
        short = ram_short("24+12")
        if short:
            shorts.append(short)
        else:
            for main in cards:
                if hwmod.card_class(main.get("vram_total_gb")) != "24" or main.get("vram_total_gb", 0) < float(n24.get("vram_gb", 0)):
                    continue
                hs = [c for c in cards if c is not main and hwmod.card_class(c.get("vram_total_gb")) == "12"
                      and c.get("vram_total_gb", 0) >= float(hneed)]
                if hs:
                    helper = max(hs, key=lambda c: c.get("vram_total_gb", 0))
                    options.append(((float(main.get("vram_free_gb", 0)), -pref_rank["24+12"]), "24+12", main, helper))
    for tok in ("24", "12"):
        if tok not in vclasses or tok not in tokens or tok not in per_class:
            continue
        short = ram_short(tok)
        if short:
            shorts.append(short)
            continue
        need_vram = float(catalog_mod.class_needs(variant, tok).get("vram_gb", 0))
        for main in cards:
            if hwmod.card_class(main.get("vram_total_gb")) != tok or main.get("vram_total_gb", 0) < need_vram:
                continue
            options.append(((float(main.get("vram_free_gb", 0)), -pref_rank[tok]), tok, main, None))
    if not options:
        if shorts:
            raise _NoFit(shorts[0])
        needs = catalog_mod.class_needs(variant, None)
        biggest = max(c.get("vram_total_gb", 0) for c in cards)
        raise _NoFit(f"no: no card can hold {model.get('name', model.get('id'))} (needs {float(needs.get('vram_gb', 0)):g} GB VRAM; "
                     f"classes {classes}; this machine is {hwmod.classify(hw)}, largest card {biggest:g} GB)")
    options.sort(key=lambda o: o[0], reverse=True)
    _, cls, main, helper = options[0]
    return {"class": cls, "main": main, "helper": helper}


def run_config(model: dict, variant: dict | None, files_dir: str | os.PathLike, hw: dict,
               opts: dict | None = None) -> tuple[dict | None, list[str]]:
    """Build (serve.server config dict, human summary lines) for this model/variant/files/hardware.

    Returns (None, [reason, ...]) when nothing fits or the machine lacks the required class/RAM."""
    opts = dict(opts or {})
    try:
        return _run_config(model, variant, files_dir, hw, opts)
    except _NoFit as e:
        return None, [e.reason] + list(e.lines)


def _run_config(model: dict, variant: dict | None, files_dir: str | os.PathLike, hw: dict,
                opts: dict) -> tuple[dict | None, list[str]]:
    if variant is None:
        variant = catalog_mod.default_variant(model)
    if variant is None:
        return None, [f"no: {model.get('name', model.get('id', '?'))} has no downloadable variant yet "
                      f"(status {model.get('status', '?')})"]
    engine = model.get("engine")
    if engine not in _RULES:
        raise TuneError(f"unknown engine id {engine!r} for model {model.get('id')!r}")
    engine_dir = opts.get("engine_dir")
    if not engine_dir:
        raise TuneError("opts['engine_dir'] is required")
    tuning = model.get("tuning") or {}
    kv_options = tuning.get("kv_options") or []
    if opts.get("kv") is not None and opts["kv"] not in kv_options:
        raise TuneError(f"kv {opts['kv']!r} is not one of {kv_options} for {model.get('id')}")

    chosen = _choose_card_and_class(model, variant, hw, tuning, opts)
    cls, main, helper = chosen["class"], chosen["main"], chosen["helper"]
    per_class = tuning.get("per_class") or {}
    per = per_class.get(cls) or per_class.get("24") or {}

    # extras: default-on unless turned off; class-restricted; manual ones become summary notes
    off_spec = opts.get("extras_off")
    off_all = off_spec is True or off_spec == "*" or off_spec == ["*"]
    disabled = set() if off_all or off_spec is None else set(off_spec if isinstance(off_spec, (list, tuple, set)) else [off_spec])
    applied: list[dict] = []
    extras_state: list[dict] = []
    args_extra: list[str] = []
    env_extra: dict[str, str] = {}
    extras_vram = 0.0
    extras_ram = 0.0
    vision = None
    vision_mmproj = None
    vision_vram = 0.0
    lines: list[str] = []
    for e in model.get("extras") or []:
        label = e.get("label") or e["id"]
        eclasses = e.get("classes")
        class_ok = not eclasses or cls in eclasses
        if off_all or e["id"] in disabled:
            if e.get("default") and class_ok:
                extras_state.append({"id": e["id"], "label": label, "on": False})
            continue
        if not e.get("default"):
            continue  # opt-in extras are included only when explicitly requested via opts["extras_on"]
        if opts.get("extras_on") and e["id"] not in opts["extras_on"] and e.get("manual"):
            pass
        if not class_ok:
            extras_state.append({"id": e["id"], "label": label, "on": False})
            continue
        if e.get("manual"):
            extras_state.append({"id": e["id"], "label": label, "on": False})
            lines.append(f"manual step [{e['id']}]: {e['about']}")
            continue
        applied.append(e)
        extras_state.append({"id": e["id"], "label": label, "on": True})
        adds = e.get("adds") or {}
        args_extra += _render_list(list(adds.get("args") or []), str(files_dir))
        env_extra.update(_render_env(adds.get("env") or {}, str(files_dir)))
        if adds.get("vision"):
            vision = adds["vision"]
            if adds.get("vision_mmproj"):
                vision_mmproj = _p(files_dir, adds["vision_mmproj"])
        needs = e.get("needs") or {}
        ev = float(needs.get("vram_gb", 0) or 0)
        if adds.get("vision") == "sidecar":
            vision_vram = ev
        extras_vram += ev
        extras_ram += float(needs.get("ram_gb", 0) or 0)
    # explicitly requested opt-in extras
    for eid in (opts.get("extras_on") or []):
        e = next((x for x in (model.get("extras") or []) if x["id"] == eid), None)
        if e is None:
            raise TuneError(f"unknown extra {eid!r} for model {model.get('id')!r}")
        if e in applied:
            continue
        if e.get("manual"):
            lines.append(f"manual step [{e['id']}]: {e['about']}")
            continue
        eclasses = e.get("classes")
        if eclasses and cls not in eclasses:
            lines.append(f"extra {e['id']} skipped: not supported on the {cls} class")
            continue
        applied.append(e)
        extras_state.append({"id": e["id"], "label": e.get("label") or e["id"], "on": True})
        adds = e.get("adds") or {}
        args_extra += _render_list(list(adds.get("args") or []), str(files_dir))
        env_extra.update(_render_env(adds.get("env") or {}, str(files_dir)))
        if adds.get("vision"):
            vision = adds["vision"]
            if adds.get("vision_mmproj"):
                vision_mmproj = _p(files_dir, adds["vision_mmproj"])
        needs = e.get("needs") or {}
        ev = float(needs.get("vram_gb", 0) or 0)
        if adds.get("vision") == "sidecar":
            vision_vram = ev
        extras_vram += ev
        extras_ram += float(needs.get("ram_gb", 0) or 0)

    # free-RAM shortfall is reported by the engine rule (inside _NoFit)
    free_vram = float(main.get("vram_free_gb", 0))
    data_dir = opts.get("data_dir") or os.path.normpath(os.path.join(str(engine_dir), "..", "data"))
    r = {
        "model": model, "variant": variant, "files_dir": str(files_dir), "hw": hw, "opts": opts,
        "tuning": tuning, "per": per, "class": cls, "main": main, "helper": helper,
        "free_ram": _free_ram(hw), "engine_dir": str(engine_dir), "data_dir": data_dir,
        "extras_vram": extras_vram, "extras_ram": extras_ram,
        "extras_on_ids": {e["id"] for e in applied}, "vision": vision,
        "vision_mmproj_path": vision_mmproj, "vision_vram": vision_vram,
        "args_extra": args_extra, "env_extra": env_extra,
        "model_extras": model.get("extras") or [], "extras_disabled": disabled,
        "extras_off_all": off_all,
    }
    result = _RULES[engine](r, tuning, per, opts)

    # common config keys
    cfg: dict = {}
    exe = engine_exe(engine, engine_dir)
    cwd = opts.get("cwd") or str(Path(engine_dir).parent)
    tokenizer = opts.get("tokenizer") or result["extra_config"].get("tokenizer") or _p(files_dir, tuning.get("tokenizer", "tokenizer"))
    cfg["exe"] = exe
    cfg["args"] = [str(a) for a in result["args"]]
    cfg["cwd"] = str(cwd)
    cfg["tokenizer"] = str(tokenizer)
    cfg["model_name"] = result["extra_config"].get("model_name") or model.get("name", model["id"])
    port = opts.get("port")
    cfg["port"] = int(port) if port is not None else _free_port(int(tuning.get("port", 8100)))
    if "gpu" in result["extra_config"]:
        cfg["gpu"] = result["extra_config"]["gpu"]
    if "gpu_order" in result["extra_config"]:
        cfg["gpu_order"] = result["extra_config"]["gpu_order"]
    if result["env"]:
        cfg["env"] = {str(k): str(v) for k, v in result["env"].items()}
    if opts.get("log"):
        cfg["log"] = str(opts["log"])
    elif opts.get("log_dir"):
        cfg["log"] = os.path.join(str(opts["log_dir"]), f"xol-{model['id']}.log")
    cfg["sampling"] = dict(tuning.get("sampling") or {})
    for k, v in result["extra_config"].items():
        if k in ("tokenizer", "model_name"):
            continue
        cfg[k] = v
    if "reasoning_budget_tokens" in tuning and "reasoning_budget_tokens" not in cfg:
        cfg["reasoning_budget_tokens"] = int(tuning["reasoning_budget_tokens"])
    if "fit_max_tokens" in tuning and "fit_max_tokens" not in cfg:
        cfg["fit_max_tokens"] = bool(tuning["fit_max_tokens"])
    if "engine_silence_s" in tuning and "engine_silence_s" not in cfg:
        cfg["engine_silence_s"] = int(tuning["engine_silence_s"])

    plan = {"ctx": result["plan"]["ctx"], "kv": result["plan"]["kv"], "card": main,
            "kv_vram": result["plan"].get("kv_vram"), "arena_gib": result["plan"].get("arena_gib"),
            "extras": extras_state}
    summary = [explain(plan)]
    summary += list(result.get("lines") or [])
    summary += lines
    if tuning.get("tokenizer_note"):
        summary.append(f"tokenizer: {tuning['tokenizer_note']} (expected at {cfg['tokenizer']})")
    if tuning.get("ctx_note"):
        summary.append(f"context note: {tuning['ctx_note']}")
    if engine == "ds41" and not opts.get("engram") and isinstance(tuning.get("engram"), dict) and tuning["engram"].get("external"):
        summary.append("engram: external tables required - see the repo README / tune opts['engram']=(l1, l14)")
    summary.append(f"fit: ~{result['need_vram']:.1f} GiB VRAM needed of {main.get('vram_free_gb')} GB free on "
                   f"{main.get('name')} (card {main.get('index')})")
    if helper is not None:
        summary.append(f"pair: {main.get('name')} (card {main.get('index')}) + {helper.get('name')} (card {helper.get('index')})")
    return cfg, summary
