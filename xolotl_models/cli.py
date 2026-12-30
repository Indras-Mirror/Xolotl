"""The `xolotl` command: terminal walkthrough (`setup`), catalog (`list`), downloads (`get`), engine builds (`build`),
self-tuning launches (`run`), server status/stop, source updates (`update`) and launcher writing (`wrap`).

    python3 -m xolotl_models setup
    python3 -m xolotl_models list [--markdown]
    python3 -m xolotl_models get lfm3
    python3 -m xolotl_models build lfm3
    python3 -m xolotl_models run lfm3 [--ctx N --kv T --card N --port P --no-<extra> --dry-run]
    python3 -m xolotl_models status
    python3 -m xolotl_models stop lfm3
    python3 -m xolotl_models update
    python3 -m xolotl_models wrap lfm3 [--systemd]

State lives in ~/.config/xolotl/state.json (Windows: %APPDATA%\\Xolotl\\state.json): installed models with their
variant, extras (off/on) and user overrides (ctx, kv, card, port).  Launchers (`xol-<id>`) call `xolotl run <id>`,
which self-tunes on the CURRENT hardware at every start.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from . import cards, hub
from . import catalog, engines, fetch, hw, prepare, scan, tune, wrap

APP = "Xolotl"


# --- paths / state -----------------------------------------------------------------------------------------------------

def _osn() -> str:
    return "windows" if os.name == "nt" else "linux"


def state_dir(env: dict | None = None) -> Path:
    env = os.environ if env is None else env
    if env.get("XOLOTL_STATE_DIR"):
        return Path(env["XOLOTL_STATE_DIR"]).expanduser()
    if os.name == "nt":
        base = env.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "Xolotl"
    base = env.get("XDG_CONFIG_HOME") or str(Path(env.get("HOME") or str(Path.home())).expanduser() / ".config")
    return Path(base) / "xolotl"


def state_path() -> Path:
    return state_dir() / "state.json"


def _catalog(p=None, online: bool = False) -> dict:
    """The built-in catalogue plus the models our Hugging Face account offers by itself (hub.py); online = look now."""
    cat, cache = catalog.load(), state_dir() / "hub.json"
    if online:
        why = hub.refresh(cat, cache)
        if why and p is not None:
            p.say(f"(could not look for new models on Hugging Face: {why})")
    return hub.merged(cat, cache)


def default_models_dir(env: dict | None = None) -> Path:
    env = os.environ if env is None else env
    if env.get("XOLOTL_MODELS_DIR"):
        return Path(env["XOLOTL_MODELS_DIR"]).expanduser()
    if os.name == "nt":
        base = env.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "Xolotl" / "models"
    base = env.get("XDG_DATA_HOME") or str(Path(env.get("HOME") or str(Path.home())).expanduser() / ".local" / "share")
    return Path(base) / "xolotl" / "models"


def _auto_models_dir(variant: dict | None, p=None) -> str:
    """XOLOTL_MODELS_DIR, else the fastest local drive (NVMe > SSD > HDD) with room for the variant, else the
    per-user default.  Models that stream weights from disk every token (Qwen4's PLE table, DeepSeek's experts)
    run several times slower from a SATA SSD or a hard disk, so the drive matters more than the folder."""
    if os.environ.get("XOLOTL_MODELS_DIR"):
        return str(Path(os.environ["XOLOTL_MODELS_DIR"]).expanduser())
    need = float((variant or {}).get("size_gb") or 60.0) + 2.0
    pick = hw.pick_models_dir(need)
    if pick is None:
        return str(default_models_dir())
    if p is not None:
        p.say(f"Fastest drive with room ({need:.0f} GB): {pick['root']} ({pick['kind'].upper()}, {pick['free_gb']:.0f} GB free)")
    return pick["dir"]


_LAST_TUNED: dict | None = None


def _run_dir() -> Path:
    return state_dir() / "run"


def _pid_file(model_id: str) -> Path:
    return _run_dir() / f"{model_id}.pid"


def _run_config_path(model_id: str) -> Path:
    return _run_dir() / f"{model_id}.json"


def load_state() -> dict:
    p = state_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": 1, "models": {}}
    if not isinstance(data, dict):
        return {"version": 1, "models": {}}
    if not isinstance(data.get("models"), dict):
        data["models"] = {}
    data.setdefault("version", 1)
    return data


def save_state(state: dict) -> None:
    p = state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def _entry(state: dict, model_id: str) -> dict:
    models = state.setdefault("models", {})
    e = models.get(model_id)
    if not isinstance(e, dict):
        e = {}
        models[model_id] = e
    return e


# --- small UI helpers ---------------------------------------------------------------------------------------------------

class _Prompt:
    """Line prompts with an injectable input (tests: io.StringIO), /dev/tty fallback and --yes defaults."""

    def __init__(self, inp=None, out=None, yes: bool = False):
        self._inp = inp
        self._tty = None
        self.out = out if out is not None else sys.stdout
        self.yes = yes

    def _reader(self):
        if self._inp is not None:
            return self._inp
        if sys.stdin is not None and sys.stdin.isatty():
            return sys.stdin
        # curl | sh: stdin is the script/pipeline, answers come from the terminal
        for name in ("/dev/tty", "CON"):
            try:
                self._tty = open(name, "r", encoding="utf-8", errors="replace")
                return self._tty
            except OSError:
                continue
        return sys.stdin

    def say(self, text: str = "") -> None:
        print(text, file=self.out)

    def ask(self, question: str, default: str | None = None) -> str:
        if self.yes:
            return default if default is not None else ""
        self.out.write(question)
        if default is not None:
            # question already carries its [default] hint when wanted
            pass
        self.out.flush()
        r = self._reader()
        line = r.readline() if r is not None else ""
        ans = line.strip()
        if not ans and default is not None:
            return default
        return ans


def _human(n: float | int | None) -> str:
    if n is None:
        return "?"
    v = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(v) < 1024.0 or unit == "TB":
            return f"{v:.1f} {unit}" if unit != "B" else f"{int(v)} B"
        v /= 1024.0
    return f"{v:.1f} TB"


def _all_extra_ids(cat: dict | None = None) -> set[str]:
    cat = cat if cat is not None else _catalog()
    ids: set[str] = set()
    for m in cat.get("models") or []:
        for e in m.get("extras") or []:
            if isinstance(e, dict) and isinstance(e.get("id"), str):
                ids.add(e["id"])
    return ids


def _extras_for_download(model: dict, extras_off, extras_on) -> list[dict]:
    """Extras whose files should be downloaded (default-on unless off; plus explicitly on ones)."""
    off = set(extras_off or ())
    on = set(extras_on or ())
    out = []
    for e in model.get("extras") or []:
        if e["id"] in off:
            continue
        if e.get("manual"):
            continue
        if e.get("default") or e["id"] in on:
            out.append(e)
    return out


def _wanted_groups(model: dict, variant: dict, extras: list[dict]) -> dict[tuple[str, str], list[str]]:
    """{(repo, subdir): [paths]}.  An extra may carry "downloads": [{"repo", "subdir", "files"}] (files from another repo,
    into <dest>/<subdir>), besides the plain "files" (+ optional "repo") that land in <dest>."""
    repo = model["repo"]
    groups: dict[tuple[str, str], list[str]] = {}

    def add(r: str, sub: str, paths) -> None:
        lst = groups.setdefault((r, sub or ""), [])
        for p in paths or []:
            if p not in lst:
                lst.append(p)

    add(repo, "", variant.get("files") or [])
    for e in extras:
        add(e.get("repo") or repo, "", e.get("files") or [])
        for d in e.get("downloads") or []:
            add(d.get("repo") or repo, d.get("subdir") or "", d.get("files") or [])
    return {k: f for k, f in groups.items() if f}


def _missing_groups(model: dict, variant: dict, extras: list[dict], dest: Path) -> dict[tuple[str, str], list[str]]:
    """The wanted files not on disk yet (a part-file target counts as present when the joined file is there)."""
    out: dict[tuple[str, str], list[str]] = {}
    for (repo, sub), files in _wanted_groups(model, variant, extras).items():
        base = dest / sub if sub else dest
        miss = [f for f in files if not (base / f).exists()]
        if miss:
            out[(repo, sub)] = miss
    return out


class _ProgressPrinter:
    """Progress callback for fetch.fetch: one line per event, with an overall percentage when a Plan is given."""

    def __init__(self, out, plan=None):
        self.out = out
        self.plan = plan
        self.done: dict[str, int] = {}

    def __call__(self, ev: dict) -> None:
        if ev.get("event") in ("bytes", "verified", "done", "joined"):
            self.done[ev.get("path", "")] = max(self.done.get(ev.get("path", ""), 0), int(ev.get("done") or 0))
        total = ev.get("total") or 0
        done = ev.get("done") or 0
        line = f"  {ev.get('path', '')} {_human(done)}/{_human(total)}"
        if self.plan is not None and self.plan.total_bytes:
            pct = 100.0 * sum(self.done.values()) / self.plan.total_bytes
            line = f"[{min(pct, 100.0):5.1f}%] " + line.strip()
        if ev.get("event") != "bytes":
            line += f" [{ev.get('event')}]"
        if ev.get("error"):
            line += f" {ev.get('error')}"
        print(line, file=self.out, flush=True)


def _plan_downloads(model: dict, variant: dict, extras: list[dict], dest: Path):
    """fetch.plan for each repo the model's files live in.  Returns (plans, error_or_None)."""
    plans = []
    for (repo, sub), files in _wanted_groups(model, variant, extras).items():
        try:
            plans.append(fetch.plan(repo, files, str(dest / sub if sub else dest)))
        except fetch.FetchError as e:
            return None, str(e)
    return plans, None


def _fetch_missing(model: dict, variant: dict, extras: list[dict], dest: Path, out) -> str | None:
    """Download only what is missing (an install that predates an extra, or an extra switched on later)."""
    errors = []
    for (repo, sub), files in _missing_groups(model, variant, extras, dest).items():
        try:
            pl = fetch.plan(repo, files, str(dest / sub if sub else dest))
            pl.check_disk()
            print(f"fetching {len(files)} missing file(s) from {repo}: {', '.join(files)}", file=out, flush=True)
            fetch.fetch(pl, progress=_ProgressPrinter(out, pl))
        except (fetch.FetchError, fetch.DiskError) as e:
            # Other optional groups may still fit or come from a different repo.
            errors.append(f"{repo}: {e}")
    return "; ".join(errors) or None


def _prepare(model: dict, variant: dict, dest, extras: list[dict], p) -> bool:
    """Run the model's / extras' one-time prepare steps (pack build, drafter pack).  False (and a message) on failure."""
    try:
        n = prepare.ensure(model, variant, str(dest), [e["id"] for e in extras], say=p.say)
    except prepare.PrepareError as e:
        p.say(f"error: preparing {model['id']} failed: {e}")
        return False
    if n:
        p.say(f"prepared {n} step(s) for {model['id']}")
    return True


def _download(model: dict, variant: dict, extras: list[dict], dest: Path, out, dry_run: bool = False):
    """Plan, disk-check and download.  Returns (plans, error_or_None)."""
    plans, err = _plan_downloads(model, variant, extras, dest)
    if err is not None:
        return None, err
    try:
        fetch.check_disk_for_plans(plans)
    except fetch.DiskError as e:
        return None, str(e)
    if dry_run:
        for pl in plans:
            print(f"  {pl.repo}: {len(pl.downloads)} file(s), {_human(pl.total_bytes)} into {pl.dest}", file=out)
        return plans, None
    for pl in plans:
        try:
            fetch.fetch(pl, progress=_ProgressPrinter(out, pl))
        except fetch.FetchError as e:
            return None, str(e)
    return plans, None


# --- setup (the terminal walkthrough) -----------------------------------------------------------------------------------

def _print_hw(p: _Prompt, hw_data: dict) -> None:
    cpu = hw_data.get("cpu") or {}
    p.say(f"Hardware: {hw_data.get('os', '?')}, {cpu.get('cores', '?')} CPU cores, "
          f"{hw_data.get('ram_total_gb', '?')} GB RAM ({hw_data.get('ram_free_gb', '?')} GB free)")
    gpus = hw_data.get("gpus") or []
    if gpus:
        for g in gpus:
            p.say(f"  GPU {g.get('index')}: {g.get('name')} - {g.get('vram_total_gb')} GB "
                  f"({g.get('vram_free_gb')} GB free)")
    else:
        p.say("  GPU: none detected (nvidia-smi found no NVIDIA card)")
        for g in hw_data.get("other_gpus") or []:
            p.say(f"  Found {g['name']}. {hw.OTHER_SETUP[g['vendor']]}")


def _entry_variant(model: dict, entry: dict) -> dict | None:
    vid = entry.get("variant") if isinstance(entry, dict) else None
    if vid:
        found = catalog.variant_by_id(model, vid)
        if found is not None:
            return found
    return catalog.default_variant(model)


def _entry_card(entry: dict) -> int | None:
    ov = entry.get("overrides") if isinstance(entry, dict) else None
    card = ov.get("card") if isinstance(ov, dict) else None
    if card is None or isinstance(card, bool):
        return None
    try:
        return int(card)
    except (TypeError, ValueError):
        return None


def _picked_arch(model: dict, hw_data: dict, variant: dict | None = None, card: int | None = None) -> str | None:
    """CUDA arch (e.g. '89', '120') of the main card cards.pick chooses for this model, or None if none fits."""
    if model.get("engine") not in cards.ENGINE_CARDS:
        return None
    v = variant or catalog.default_variant(model)
    if v is None:
        return None
    try:
        main = cards.pick(model, v, hw_data, card=card)["main"]
    except cards.NoCards:
        return None
    return (hw.compute_cap(main) or "").replace(".", "") or None


def _archs(args, model: dict, hw_data: dict, variant: dict | None = None, card: int | None = None) -> str | None:
    """--archs, or for an engine built for one kind of main card the card the tuner will pick (None = every card in the PC)."""
    if args.archs or model.get("engine") not in cards.ENGINE_CARDS:
        return args.archs
    return _picked_arch(model, hw_data, variant=variant, card=card)


def _update_archs(eid: str, models: dict, cat: dict, hw_data: dict) -> str | None:
    """For an engine built for one kind of main card, the CUDA arch of the main card its installed model(s) will use."""
    if eid not in cards.ENGINE_CARDS:
        return None
    picked: list[str] = []
    for mid, entry in models.items():
        if not isinstance(entry, dict) or entry.get("engine") != eid:
            continue
        model = catalog.model_by_id(entry.get("id") or mid, cat)
        if model is None:
            continue
        arch = _picked_arch(model, hw_data, variant=_entry_variant(model, entry), card=_entry_card(entry))
        if arch and arch not in picked:
            picked.append(arch)
    return cards.main_arch(eid, picked) if picked else None


def _ask_choice(p: _Prompt, question: str, count: int, default: int) -> int:
    """1-based numbered choice; Enter takes the default.  Re-asks on bad input."""
    if p.yes:
        return default
    while True:
        raw = p.ask(f"{question} [1-{count}, default {default}]: ")
        if raw == "":
            return default
        if raw.isdigit() and 1 <= int(raw) <= count:
            return int(raw)
        p.say(f"  Please type a number from 1 to {count}.")


def _show_models(p: _Prompt, rows: list[dict], recommended: str | None) -> int:
    default = 1
    for i, r in enumerate(rows, 1):
        star = " [recommended]" if r["id"] == recommended else ""
        if r["id"] == recommended:
            default = i
        p.say(f"  {i}){star} {r['name']} ({r['id']})")
        p.say(f"     {r['verdict']} - {r.get('size_gb', '?')} GB - {r['reason']}")
    return default


def _show_variants(p: _Prompt, model: dict) -> int:
    variants = model.get("variants") or []
    default = 1
    for i, v in enumerate(variants, 1):
        mark = " (default)" if v.get("default") else ""
        if v.get("default"):
            default = i
        p.say(f"  {i}) {v['id']}{mark} - {v.get('size_gb', '?')} GB - {v.get('notes', '')}")
    return default


def _checklist(p: _Prompt, extras: list[dict], ticked: set[str]) -> set[str]:
    """Extras checklist: every default-on extra starts ticked; type numbers to toggle; Enter accepts."""
    if not extras:
        return ticked
    p.say("")
    p.say("Extras - All extras are on by default - untick any you don't want")

    def show() -> None:
        for i, e in enumerate(extras, 1):
            mark = "x" if e["id"] in ticked else " "
            label = e.get("label") or e["id"]
            manual = " (manual step)" if e.get("manual") else ""
            p.say(f"  {i}) [{mark}] {label}{manual} - {e.get('about', '')}")

    show()
    if p.yes:
        return ticked
    while True:
        raw = p.ask("Type numbers to toggle (e.g. 2 or 1,3), Enter to accept: ")
        if raw == "":
            return ticked
        changed = False
        for tok in re.split(r"[\s,]+", raw.strip()):
            if not tok:
                continue
            if tok.isdigit() and 1 <= int(tok) <= len(extras):
                eid = extras[int(tok) - 1]["id"]
                if eid in ticked:
                    ticked.discard(eid)
                else:
                    ticked.add(eid)
                changed = True
            else:
                p.say(f"  ignored {tok!r}")
        if changed:
            show()


def _window_path_line(bin_dir: Path) -> str | None:
    """None when `bin_dir` is already on PATH, else the shell line to add."""
    path = os.environ.get("PATH") or ""
    parts = [os.path.normpath(x) for x in path.split(os.pathsep) if x]
    if os.path.normpath(str(bin_dir)) in parts:
        return None
    if _osn() == "windows":
        # the user's PATH as install.ps1 extends it. Not setx: it cuts the value at 1,024 characters, and %PATH% also holds the
        # system's folders (cmd) or stays as it is written (PowerShell)
        folder = str(bin_dir).replace("'", "''")
        return ("powershell -NoProfile -Command \"[Environment]::SetEnvironmentVariable('Path', "
                f"[Environment]::GetEnvironmentVariable('Path', 'User') + ';{folder}', 'User')\"")
    return f'export PATH="{bin_dir}:$PATH"'


def cmd_setup(args, p: _Prompt) -> int:
    p.say(f"{APP} setup")
    p.say("=" * 60)
    p.say("")
    p.say("Welcome to Xolotl. Pick a model: it downloads, builds the engine if needed, and writes a launcher")
    p.say("that self-tunes to your hardware on every start.")
    p.say("")

    cat = _catalog(p, online=not args.no_download)
    probe_dir = os.path.expanduser(args.models_dir) if args.models_dir else None
    hw_data = hw.probe(probe_dir)
    _print_hw(p, hw_data)
    p.say("")

    rows = catalog.models_for(hw_data, cat, include_hidden=bool(getattr(args, "all", False)))
    if not rows:
        p.say("No downloadable models in the catalog.")
        return 1
    rec = catalog.default_pick(hw_data, cat)
    rec_id = rec["id"] if rec else None

    if args.model:
        model = catalog.model_by_id(args.model, cat)
        if model is None:
            p.say(f"error: unknown model id {args.model!r} (try: xolotl list)")
            return 1
        if not model.get("variants"):
            p.say(f"error: {model.get('name', args.model)} has nothing downloadable yet "
                  f"(status {model.get('status', '?')})")
            return 1
    else:
        p.say("Choose a model for this PC:")
        default_idx = _show_models(p, rows, rec_id)
        idx = _ask_choice(p, "Model", len(rows), default_idx)
        model = catalog.model_by_id(rows[idx - 1]["id"], cat)

    if args.variant:
        variant = catalog.variant_by_id(model, args.variant)
        if variant is None:
            ids = ", ".join(v["id"] for v in model.get("variants") or [])
            p.say(f"error: unknown variant {args.variant!r} for {model['id']} (have: {ids})")
            return 1
    else:
        variant = catalog.default_variant(model)
        if len(model.get("variants") or []) > 1 and not args.yes:
            p.say("")
            p.say(f"Variants of {model.get('name', model['id'])}:")
            vdef = _show_variants(p, model)
            vidx = _ask_choice(p, "Variant", len(model["variants"]), vdef)
            variant = model["variants"][vidx - 1]

    if model is None or variant is None:
        p.say(f"error: {args.model or 'model'} has no downloadable variant yet")
        return 1

    old = hub.too_old(model, engines.default_src_dir())
    if old:
        p.say(f"error: {old}")
        return 1

    extras = model.get("extras") or []
    ticked = {e["id"] for e in extras if e.get("default")}
    ticked = _checklist(p, extras, ticked)
    ticked -= set(args.no_extras or [])
    extras_off = sorted(e["id"] for e in extras if e.get("default") and e["id"] not in ticked)
    extras_on = sorted(e["id"] for e in extras if e["id"] in ticked and not e.get("default"))

    p.say("")
    # a copy already on this PC (downloaded by hand, an older wrapper, the HF cache ...): reuse it, fetch only extras
    existing = None
    if not args.models_dir and not args.no_download and not getattr(args, "no_scan", False) \
            and not os.environ.get("XOLOTL_NO_SCAN"):
        p.say("Looking for a copy of this model already on this PC (up to ~20 s) ...")
        hits = scan.find_existing({"models": [model]}, budget_s=20.0)
        hit = scan.find_for(model, variant, hits)
        # An unattended setup must not replace an explicit --variant with another local copy.
        if not hit and hits and not (args.variant and p.yes):
            hit = hits[0]
        if hit and os.access(hit["dir"], os.W_OK):
            ans = "y" if p.yes else p.ask(f"Found {hit['variant']} ({hit['size_gb']} GB) in {hit['dir']}. Use it instead of "
                                           f"downloading? [Y/n]: ", "y")
            if ans.strip().lower() in ("", "y", "yes"):
                existing = hit
                if hit["variant"] != variant["id"]:
                    variant = catalog.variant_by_id(model, hit["variant"]) or variant
        elif hit:
            p.say(f"Found {hit['path']}, but its folder is not writable (the engine pack is built next to it); downloading.")
    if existing:
        folder = existing["dir"]
        dest = Path(folder)
    else:
        default_folder = str(Path(args.models_dir).expanduser()) if args.models_dir else _auto_models_dir(variant, p)
        if p.yes:
            folder = default_folder
        else:
            raw = p.ask(f"Models folder [{default_folder}]: ")
            folder = os.path.expanduser(raw) if raw else default_folder
        folder = os.path.abspath(folder)
        dest = Path(folder) / model["id"]
    disk = hw.disk_for(folder)
    if disk:
        nvme = {True: ", NVMe", False: ", not NVMe"}.get(disk.get("is_nvme"), "")
        p.say(f"Disk at {folder}: {disk.get('free_gb')} GB free of {disk.get('total_gb')} GB{nvme}")
        hw_data["disk"] = disk
    needs = variant.get("needs") or {}
    if disk and disk.get("is_nvme") is False and needs.get("nvme"):
        p.say(f"Warning: {folder} is not on an NVMe SSD, and {model.get('name', model['id'])} wants NVMe for its "
              f"streaming table; it will run slower.")

    selected_extras = _extras_for_download(model, extras_off, extras_on)
    eid = model["engine"]
    info = engines.engine_info(eid, _osn())
    binary_name = info["primary_binary"]

    plans = None
    disk_peak = None
    if args.no_download:
        download_str = "skipped (--no-download)"
    else:
        if existing:      # only what the found copy lacks (extras, sidecars)
            plans, err = [], None
            for (repo, sub), files in _missing_groups(model, variant, selected_extras, dest).items():
                try:
                    plans.append(fetch.plan(repo, files, str(dest / sub if sub else dest)))
                except fetch.FetchError as e:
                    err = str(e)
                    break
        else:
            plans, err = _plan_downloads(model, variant, selected_extras, dest)
        if err is not None:
            p.say(f"error: cannot plan the download: {err}")
            return 1
        total_bytes = sum(pl.total_bytes for pl in plans)
        download_str = f"~{total_bytes / 1e9:.2f} GB ({len(plans)} repo(s))"
        try:
            disk_peak = fetch.check_disk_for_plans(plans)
        except fetch.DiskError as e:
            p.say(f"error: {e}")
            return 1

    located = engines.locate(eid, [args.src_dir] if args.src_dir else None, os_name=_osn())
    if located is not None:
        engine_str = f"{eid} ({binary_name}) - already built at {located}"
    elif args.skip_build:
        engine_str = f"{eid} ({binary_name}) - build skipped (--skip-build)"
    else:
        if not info.get("buildable", True):
            p.say(f"error: engine {eid} ({binary_name}) is {info.get('status')} on {info.get('os')}: {model.get('name')} "
                  f"cannot be built here.")
            return 1
        tc = engines.check_toolchain(_osn(), engine_id=eid)
        if not tc.get("ok"):
            p.say("")
            p.say("The build toolchain is missing what this engine needs:")
            for m in tc.get("missing") or []:
                p.say(f"  - {m.get('name')}: {m.get('why')}")
                p.say(f"    install: {m.get('hint')}")
            p.say("")
            p.say("Stop: install the missing tools above and re-run `xolotl setup` (nothing was downloaded or built).")
            return 1
        engine_str = f"{eid} ({binary_name}) - will build with CMake + CUDA ({tc.get('cmake', {}).get('version') or 'cmake'}, nvcc {tc.get('nvcc', {}).get('version') or '?'})"

    peak_str = "?"
    if disk_peak is not None:
        peak_str = f"~{disk_peak / 1e9:.2f} GB"
    elif needs.get("disk_gb"):
        peak_str = f"~{needs.get('disk_gb'):g} GB (catalog estimate)"

    p.say("")
    p.say("Plan")
    p.say(f"  model:     {model.get('name', model['id'])} ({model['id']}), variant {variant['id']}")
    if extras:
        off_names = [e.get("label") or e["id"] for e in extras if e["id"] in extras_off]
        on_names = [e.get("label") or e["id"] for e in extras if e["id"] in ticked]
        p.say(f"  extras:    {len(on_names)} on" + (f", off: {', '.join(off_names)}" if off_names else ""))
    p.say(f"  download:  {download_str} into {dest}")
    p.say(f"  disk peak: {peak_str}")
    p.say(f"  engine:    {engine_str}")
    if not args.yes:
        ans = p.ask("Proceed? [Y/n]: ", "y").strip().lower()
        if ans not in ("", "y", "yes"):
            p.say("Cancelled.")
            return 1

    if plans is not None:
        p.say("")
        p.say(f"Downloading into {dest} ...")
        for pl in plans:
            try:
                fetch.fetch(pl, progress=_ProgressPrinter(p.out, pl))
            except fetch.FetchError as e:
                p.say(f"error: download failed: {e}")
                return 1
        p.say(f"Downloaded into {dest}")
    else:
        p.say("Download skipped.")

    binary = located
    if binary is None and not args.skip_build:
        p.say("")
        p.say(f"Building engine {eid} ({binary_name}) ...")
        try:
            card = None
            if eid in cards.ENGINE_CARDS and not args.archs:
                saved = (load_state().get("models") or {}).get(model["id"]) or {}
                card = _entry_card(saved)
            binary = engines.build(eid, archs=_archs(args, model, hw_data, variant=variant, card=card),
                                   src_dir=args.src_dir, build_dir=args.build_dir,
                                   jobs=args.jobs, os_name=_osn(), progress=lambda line: p.say(line))
        except (engines.EngineError, ValueError) as e:
            p.say(f"error: build failed: {e}")
            return 1
        p.say(f"Built: {binary}")
    elif binary is None:
        p.say("Build skipped (--skip-build).")
    engine_dir = str(Path(binary).parent) if binary is not None else str(engines.default_build_dir(eid, _osn()))

    # one-time prepare steps (engine pack, drafter pack): after the build, which fetches llama.cpp's gguf-py the
    # packers read.  A failure here is not fatal: the launcher retries them at every start.
    if not args.no_download and binary is not None:
        _prepare(model, variant, dest, selected_extras, p)

    try:
        launcher = wrap.write_launcher(
            model["id"], force=args.force,
            ask=lambda path: p.ask(f"{path} exists and was not written by xolotl. Overwrite? [y/N]: ", "n").strip().lower()
            in ("y", "yes"))
    except wrap.LauncherError as e:
        p.say(f"error: {e}")
        return 1

    # record state
    state = load_state()
    e = _entry(state, model["id"])
    overrides = dict(e.get("overrides") or {})
    if args.port is not None:
        overrides["port"] = args.port
    e.update({
        "id": model["id"],
        "name": model.get("name", ""),
        "engine": eid,
        "variant": variant["id"],
        "extras_off": extras_off,
        "extras_on": extras_on,
        "overrides": overrides,
        "files_dir": str(dest),
        "engine_dir": engine_dir,
        "launcher": str(launcher),
        "installed": True,
        "downloaded": not args.no_download,
        "built": bool(binary),
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    save_state(state)

    port = overrides.get("port") or (model.get("tuning") or {}).get("port")
    p.say("")
    p.say(f"Done. Start it with: xol-{model['id']}")
    p.say("")
    p.say(f"  OpenAI base URL:    http://127.0.0.1:{port}/v1")
    p.say(f"  Anthropic base URL: http://127.0.0.1:{port}  (POST /v1/messages)")
    p.say(f"  It self-tunes on every start (max context for your hardware); overrides: xol-{model['id']} "
          f"--ctx N --kv T --card N --port P --no-<extra>")
    path_line = _window_path_line(launcher.parent)
    if path_line:
        p.say(f"  {launcher.parent} is not on your PATH; add: {path_line}")
    # coding agents: OpenCode reads ~/.config/opencode/opencode.json; offer to add this model as a provider
    oc = opencode_config_path()
    # only a real interactive terminal is asked (--yes and scripted/test input never edit another app's config)
    if (oc.exists() or shutil.which("opencode")) and not p.yes and p._inp is None \
            and sys.stdin is not None and sys.stdin.isatty():
        p.say("")
        ans = p.ask(f"Add {model['id']} to OpenCode as provider 'xolotl' (with the tuned context)? [Y/n]: ", "y")
        if ans.strip().lower() in ("", "y", "yes"):
            ns = argparse.Namespace(id=model["id"], config=None, ctx=None, default=False, retune=True)
            cmd_opencode(ns, p)
    else:
        p.say(f"  Coding agents: `xolotl opencode {model['id']}` adds it to OpenCode; any OpenAI-compatible tool can use "
              f"the base URL above.")
    return 0


# --- list -------------------------------------------------------------------------------------------------------------

def _hardware_label(m: dict) -> str:
    """'10 GB+ card, 48 GB RAM': the least any variant of this model runs on."""
    least = []
    for v in m.get("variants") or []:
        for cls in (None, "12"):
            n = cards.class_needs(v, cls)
            small = n.get("small_card") or {}
            gb = max(n.get("vram_gb") or 0, n.get("min_card_gb") or 0)
            least.append((small.get("vram_gb") or gb, (small if small else n).get("ram_gb") or 0))
    if not least:
        return "-"
    gb, ram = min(least)
    size = next((c for c in (4, 6, 8, 10, 12, 16, 20, 24, 32) if c * cards.SIZE_SLACK >= gb), gb)
    who = f", main card {cards.main_label(m['engine']).removeprefix('an ').removesuffix(' card')}" if m.get("engine") in cards.ENGINE_CARDS else ""
    return f"{size:g} GB+ card, {ram:g} GB RAM{who}"


def _list_markdown(p: _Prompt, cat: dict, include_hidden: bool = False) -> None:
    p.say("| Model | ID | Engine | Download | Hardware | Status | About |")
    p.say("| --- | --- | --- | --- | --- | --- | --- |")
    for m in cat.get("models") or []:
        if m.get("hidden") and not include_hidden:
            continue
        mid = m.get("id", "")
        variants = m.get("variants") or []
        sizes = [v.get("size_gb") for v in variants if isinstance(v.get("size_gb"), (int, float))]
        if sizes:
            lo, hi = min(sizes), max(sizes)
            size = f"{lo:g} GB" if lo == hi else f"{lo:g}-{hi:g} GB"
        else:
            size = "-"
        about = (m.get("about") or "").replace("|", "\\|").replace("\n", " ")
        status = m.get("status") or ""
        p.say(f"| {m.get('name', mid)} | `{mid}` | {m.get('engine', '')} | {size} | "
              f"{_hardware_label(m)} | {status} | {about} |")


def cmd_list(args, p: _Prompt) -> int:
    if getattr(args, "markdown", False):
        _list_markdown(p, catalog.load(), include_hidden=bool(getattr(args, "all", False)))
        return 0
    cat = _catalog(p, online=bool(getattr(args, "online", False)))
    show_hidden = bool(getattr(args, "all", False))
    state = load_state()
    installed = set((state.get("models") or {}).keys())
    hw_data = hw.probe(os.path.expanduser(args.models_dir) if args.models_dir else None)
    p.say(f"Hardware: {hw.describe(hw_data)}, {hw_data.get('ram_total_gb', '?')} GB RAM")
    rows = catalog.models_for(hw_data, cat, include_hidden=show_hidden)
    p.say(f"{'ID':<22} {'Fit':<6} {'Status':<13} {'Size':>7}  {'Installed':<9} Name")
    for r in rows:
        mark = "yes" if r["id"] in installed else ""
        new = "  (new on Hugging Face)" if (catalog.model_by_id(r["id"], cat) or {}).get("from_hub") else ""
        p.say(f"{r['id']:<22} {r['verdict']:<6} {str(r['status']):<13} {r['size_gb']:>5} GB  {mark:<9} {r['name']}{new}")
        p.say(f"    {r['reason']}")
    return 0


# --- get --------------------------------------------------------------------------------------------------------------

def _resolve_model_variant(args, p: _Prompt, cat: dict):
    model = catalog.model_by_id(args.id, cat)
    if model is None:
        p.say(f"error: unknown model id {args.id!r} (try: xolotl list)")
        return None, None
    if not model.get("variants"):
        p.say(f"error: {model.get('name', args.id)} has nothing downloadable yet (status {model.get('status')})")
        return None, None
    variant = catalog.variant_by_id(model, args.variant) if args.variant else catalog.default_variant(model)
    if variant is None:
        ids = ", ".join(v["id"] for v in model["variants"])
        p.say(f"error: unknown variant {args.variant!r} for {model['id']} (have: {ids})")
        return None, None
    return model, variant


def cmd_get(args, p: _Prompt) -> int:
    cat = _catalog()
    model, variant = _resolve_model_variant(args, p, cat)
    if model is None:
        return 1
    base = Path(args.models_dir).expanduser() if args.models_dir else Path(_auto_models_dir(variant, p))
    dest = base.absolute() / model["id"]
    no_extras = list(args.no_extras or [])
    extras_off = sorted(e["id"] for e in model.get("extras") or [] if e["id"] in set(no_extras))
    selected = _extras_for_download(model, extras_off, [])
    extras_on = []
    plans, err = _download(model, variant, selected, dest, p.out, dry_run=args.dry_run)
    if err is not None:
        p.say(f"error: {err}")
        return 1
    if args.dry_run:
        return 0
    state = load_state()
    e = _entry(state, model["id"])
    e.update({"id": model["id"], "engine": model["engine"], "variant": variant["id"],
              "files_dir": str(dest), "extras_off": extras_off, "extras_on": extras_on, "downloaded": True,
              "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
    save_state(state)
    p.say(f"downloaded {model['id']} ({variant['id']}) into {dest}")
    return 0


# --- build ------------------------------------------------------------------------------------------------------------

def cmd_build(args, p: _Prompt) -> int:
    cat = _catalog()
    model = catalog.model_by_id(args.id, cat)
    if model is None:
        p.say(f"error: unknown model id {args.id!r} (try: xolotl list)")
        return 1
    eid = model["engine"]
    osn = _osn()
    if eid in cards.ENGINE_CARDS and not args.archs:
        saved = (load_state().get("models") or {}).get(model["id"]) or {}
        archs = _archs(args, model, hw.probe(), variant=_entry_variant(model, saved), card=_entry_card(saved))
    else:
        archs = args.archs
    if args.dry_run:
        try:
            steps = engines.plan_build(eid, archs, args.src_dir, args.build_dir, os_name=osn, jobs=args.jobs)
        except (engines.EngineError, ValueError) as e:
            p.say(f"error: {e}")
            return 1
        for i, cmd in enumerate(steps, 1):
            p.say(f"[{i}/{len(steps)}] {engines._fmt(cmd, osn)}")
        return 0
    try:
        binary = engines.build(eid, archs=archs, src_dir=args.src_dir, build_dir=args.build_dir,
                               jobs=args.jobs, os_name=osn, progress=lambda line: p.say(line))
    except (engines.EngineError, ValueError) as e:
        p.say(f"error: build failed: {e}")
        return 1
    state = load_state()
    e = _entry(state, model["id"])
    e.update({"id": model["id"], "engine": eid, "engine_dir": str(Path(binary).parent), "built": True})
    save_state(state)
    p.say(f"built: {binary}")
    return 0


# --- run --------------------------------------------------------------------------------------------------------------

def _exec_serve(argv: list[str], env: dict) -> None:
    """Replace this process with the server (patched in tests)."""
    if os.name == "nt":
        sys.exit(_run_and_wait(argv, env))
    os.execvpe(argv[0], argv, env)


def _run_and_wait(argv: list[str], env: dict) -> int:
    """Run the server as a child and return its exit code. For Windows, which has no exec: the C runtime's imitation cuts
    arguments at their spaces, gives the server a pid nobody recorded and can crash (python/cpython#137934). This process
    stays until the server ends, so the pid `run` recorded is the one `stop` can use."""
    print(end="", flush=True)          # in a log, the lines so far come before the server's
    proc = subprocess.Popen(argv, env=env)
    while True:
        try:
            return proc.wait()
        except KeyboardInterrupt:      # Ctrl+C reaches the server too: wait until it has closed its engine
            pass


def cmd_run(args, p: _Prompt) -> int:
    cat = _catalog()
    model = catalog.model_by_id(args.id, cat)
    if model is None:
        p.say(f"error: unknown model id {args.id!r} (try: xolotl list)")
        return 1
    state = load_state()
    entry = (state.get("models") or {}).get(args.id) or {}
    vid = args.variant or entry.get("variant")
    if vid:
        variant = catalog.variant_by_id(model, vid)
        if variant is None:
            p.say(f"error: unknown variant {vid!r} for {args.id}")
            return 1
    else:
        variant = catalog.default_variant(model)
    if variant is None:
        p.say(f"error: {model.get('name', args.id)} has no downloadable variant yet (status {model.get('status')})")
        return 1

    overrides = dict(entry.get("overrides") or {})
    cli_ov: dict = {}
    if args.ctx is not None:
        cli_ov["ctx"] = args.ctx
    if args.kv is not None:
        cli_ov["kv"] = args.kv
    if args.card is not None:
        cli_ov["card"] = args.card
    if args.port is not None:
        cli_ov["port"] = args.port
    overrides.update(cli_ov)

    extras_off = set(entry.get("extras_off") or [])
    extras_on = set(entry.get("extras_on") or [])
    if args.no_extras:
        extras_off |= set(args.no_extras)
        extras_on -= set(args.no_extras)

    if args.files_dir:
        files_dir = os.path.abspath(os.path.expanduser(args.files_dir))
    elif entry.get("files_dir"):
        files_dir = entry["files_dir"]
    else:
        base = Path(args.models_dir).expanduser() if args.models_dir else default_models_dir()
        files_dir = str(base.absolute() / args.id)

    eid = model["engine"]
    engine_dir = entry.get("engine_dir")
    if args.engine_dir:
        engine_dir = str(Path(os.path.expanduser(args.engine_dir)).absolute())
    if not engine_dir:
        found = engines.locate(eid, os_name=_osn())
        engine_dir = str(found.parent) if found else str(engines.default_build_dir(eid, _osn()))

    run_extras = _extras_for_download(model, extras_off, extras_on)
    unavailable = set()
    dry_notes: list[str] = []
    if args.dry_run:
        for st in prepare.pending(model, variant, files_dir, [e["id"] for e in run_extras]):
            dry_notes.append(f"would prepare {st['id']}: {st.get('why', '')}")
        for (repo, sub), miss in _missing_groups(model, variant, run_extras, Path(files_dir)).items():
            dry_notes.append(f"would fetch from {repo}: {', '.join(miss)}")
    else:
        miss = _missing_groups(model, variant, [e for e in run_extras], Path(files_dir))
        main_missing = any(f in (variant.get("files") or []) for (r, sub), fs in miss.items() if not sub for f in fs)
        if miss and not main_missing:          # extras added since the install (e.g. the DFlash2 drafter): fetch them
            err = _fetch_missing(model, variant, run_extras, Path(files_dir), p.out)
            if err:
                p.say(f"warning: could not fetch extras ({err})")
        if not main_missing:
            if not _prepare(model, variant, files_dir, [], p):
                return 1
            for ex in run_extras:
                if ex.get("prepare") and not prepare.pending(model, variant, files_dir, [ex["id"]]):
                    continue  # an already built extra can run without its source files
                if (miss and _missing_groups(model, variant, [ex], Path(files_dir))) or (
                        ex.get("prepare") and not _prepare({**model, "prepare": []}, variant, files_dir, [ex], p)):
                    p.say(f"warning: extra {ex['id']} is not ready; starting without it")
                    unavailable.add(ex["id"])

    hw_data = hw.probe(files_dir)
    opts: dict = {"engine_dir": engine_dir, "extras_off": sorted(extras_off | unavailable),
                  "extras_on": sorted(extras_on - unavailable)}
    for k in ("ctx", "kv", "card", "port"):
        if overrides.get(k) is not None:
            opts[k] = overrides[k]
    if args.engram:
        opts["engram"] = tuple(args.engram)

    try:
        cfg, summary = tune.run_config(model, variant, files_dir, hw_data, opts)
    except tune.TuneError as e:
        p.say(f"error: {e}")
        return 1
    if cfg is None:
        p.say(f"cannot tune a run config for {args.id}:")
        for line in summary:
            p.say(f"  {line}")
        return 1
    for line in summary:
        p.say(line)
    port = cfg["port"]
    p.say(f"OpenAI base URL: http://127.0.0.1:{port}/v1   Anthropic base URL: http://127.0.0.1:{port}")

    global _LAST_TUNED
    _LAST_TUNED = cfg
    if args.dry_run:
        for note in dry_notes:
            p.say(note)
        p.say("")
        p.say(json.dumps(cfg, indent=2))
        return 0

    # persist user overrides given on the command line (and the model's files/engine dirs once known)
    state = load_state()
    e = _entry(state, args.id)
    if cli_ov or args.no_extras:
        e["overrides"] = overrides
        e["extras_off"] = sorted(extras_off)
        e["extras_on"] = sorted(extras_on)
    e.setdefault("files_dir", files_dir)
    e["engine_dir"] = engine_dir
    e["variant"] = variant["id"]
    e["engine"] = eid
    e["last_run"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_state(state)

    cfg_path = _run_config_path(args.id)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    _pid_file(args.id).write_text(f"{os.getpid()}\n", encoding="utf-8")

    p.say(f"Starting {APP} server for {args.id} on port {port} (config {cfg_path}) ...")
    env = dict(os.environ)
    if cfg.get("direct"):          # the engine is its own server (xolotl-ada)
        env.update(cfg.get("env") or {})
        _exec_serve([cfg["exe"], *cfg["args"], "--port", str(port)], env)
        return 0
    argv = [sys.executable, "-m", "serve.server", "--engine", "xolotl", "--config", str(cfg_path), "--port", str(port)]
    src = str(engines.default_src_dir())
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    _exec_serve(argv, env)
    return 0


# --- opencode -----------------------------------------------------------------------------------------------------------

def opencode_config_path(env: dict | None = None) -> Path:
    """OpenCode's global config: $OPENCODE_CONFIG, else ~/.config/opencode/opencode.json (same place on Windows:
    %USERPROFILE%\\.config\\opencode)."""
    env = os.environ if env is None else env
    if env.get("OPENCODE_CONFIG"):
        return Path(env["OPENCODE_CONFIG"]).expanduser()
    base = env.get("XDG_CONFIG_HOME") if os.name != "nt" else None
    return Path(base or (Path.home() / ".config")) / "opencode" / "opencode.json"


def _strip_jsonc(text: str) -> str:
    """Drop // and /* */ comments and trailing commas outside strings (opencode.json may be JSONC)."""
    out, i, n, in_str = [], 0, len(text), False
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1]); i += 2; continue
            if ch == '"':
                in_str = False
            i += 1; continue
        if ch == '"':
            in_str = True; out.append(ch); i += 1; continue
        if text.startswith("//", i):
            j = text.find("\n", i); i = n if j < 0 else j; continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2); i = n if j < 0 else j + 2; continue
        if ch in "]}":
            # Comments are already gone and quoted brackets never reach here.
            j = len(out) - 1
            while j >= 0 and out[j].isspace():
                j -= 1
            if j >= 0 and out[j] == ",":
                out.pop(j)
        out.append(ch); i += 1
    return "".join(out)


def opencode_entry(model_name: str, port: int, ctx: int, output: int = 32768) -> dict:
    return {"npm": "@ai-sdk/openai-compatible", "name": "Xolotl (local)",
            "options": {"baseURL": f"http://127.0.0.1:{port}/v1", "apiKey": "xolotl"},
            "models": {model_name: {"name": f"{model_name} (Xolotl, {ctx // 1024}K)",
                                    "limit": {"context": int(ctx), "output": int(min(output, ctx // 2))}}}}


def _update_opencode(settings: dict, generated: dict) -> None:
    """Only overwrite fields supplied by the launcher, down to individual model limits."""
    for key, value in generated.items():
        if isinstance(value, dict) and isinstance(settings.get(key), dict):
            _update_opencode(settings[key], value)
        else:
            settings[key] = value


def write_opencode(path: Path, model_name: str, port: int, ctx: int, make_default: bool = False) -> Path | None:
    """Merge the Xolotl provider into OpenCode's config (other providers/settings kept; a .bak-xolotl copy first).
    Returns the backup path (None when the file did not exist)."""
    data: dict = {}
    bak = None
    if path.exists():
        raw = path.read_text(encoding="utf-8")
        data = json.loads(_strip_jsonc(raw)) if raw.strip() else {}
        bak = path.with_name(path.name + ".bak-xolotl")
        bak.write_text(raw, encoding="utf-8")
    data.setdefault("$schema", "https://opencode.ai/config.json")
    prov = data.setdefault("provider", {})
    entry = opencode_entry(model_name, port, ctx)
    _update_opencode(prov, {"xolotl": entry})
    if make_default:
        data["model"] = f"xolotl/{model_name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return bak


def cmd_opencode(args, p: _Prompt) -> int:
    """Add this model's local server to OpenCode as provider "xolotl" with the context the tuner picks right now."""
    cfg_path = _run_config_path(args.id)
    cfg = None
    if not args.retune and cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except ValueError:
            cfg = None
    if cfg is None:      # tune now (same path as `xolotl run --dry-run`), quietly
        buf = _Prompt(inp=None, out=open(os.devnull, "w"), yes=True)
        ns = argparse.Namespace(id=args.id, ctx=None, kv=None, card=None, port=None, variant=None, models_dir=None,
                                files_dir=None, engine_dir=None, engram=None, dry_run=True, no_extras=[])
        global _LAST_TUNED
        _LAST_TUNED = None
        if cmd_run(ns, buf) != 0 or _LAST_TUNED is None:
            p.say(f"error: could not tune {args.id} on this PC (try: xolotl run {args.id} --dry-run)")
            return 1
        cfg = _LAST_TUNED
    a = cfg.get("args") or []
    ctx = args.ctx
    for flag in ("--max-context", "--ctx", "--context", "-c"):
        if ctx is None and flag in a:
            try:
                ctx = int(a[a.index(flag) + 1])
            except (ValueError, IndexError):
                pass
    ctx = int(ctx or 131072)
    name = cfg.get("model_name") or args.id
    port = int(cfg.get("port") or 8080)
    path = Path(args.config).expanduser() if args.config else opencode_config_path()
    try:
        bak = write_opencode(path, name, port, ctx, make_default=args.default)
    except (OSError, ValueError) as e:
        p.say(f"error: cannot update {path}: {e}")
        return 1
    try:     # tell the user about other local servers already wired into OpenCode (LM Studio, Ollama, llama.cpp ...)
        prov = json.loads(_strip_jsonc(path.read_text(encoding="utf-8"))).get("provider") or {}
        local = [k for k, v in prov.items() if k != "xolotl" and isinstance(v, dict)
                 and re.search(r"//(127\.0\.0\.1|localhost|0\.0\.0\.0)[:/]", str((v.get("options") or {}).get("baseURL", "")))]
        if local:
            p.say(f"OpenCode already has local provider(s): {', '.join(local)} (kept as they are)")
    except (OSError, ValueError, AttributeError):
        pass
    p.say(f"OpenCode: provider 'xolotl' -> http://127.0.0.1:{port}/v1, model {name}, context {ctx:,} tokens ({path})")
    if bak:
        p.say(f"  previous config saved as {bak}")
    p.say(f"  start the server first (xol-{args.id}), then pick 'xolotl/{name}' in OpenCode (/models)"
          + ("; set as the default model" if args.default else ""))
    return 0


# --- status / stop ----------------------------------------------------------------------------------------------------

def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        if os.name == "nt":
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not h:
                return False
            code = ctypes.c_ulong()
            ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
            k32.CloseHandle(h)
            return bool(ok) and code.value == 259  # STILL_ACTIVE
        os.kill(pid, 0)
        if sys.platform.startswith("linux"):
            try:
                stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
                state = stat.rpartition(")")[2].split()[0]
                if state == "Z":          # zombie: exited, not yet reaped by its parent
                    return False
            except (OSError, IndexError):
                return False
        return True
    except OSError:
        return False


def _command_line(pid: int) -> list[str]:
    """The words `pid` was started with, [] when they cannot be read."""
    if os.name != "nt":
        try:
            return Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", errors="replace").split("\x00")
        except OSError:
            return []
    ps = f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, errors="replace",
                             timeout=30).stdout
        return [word.strip('"') for word in shlex.split(out, posix=False)]
    except (OSError, subprocess.SubprocessError, ValueError):      # ValueError: a quote that is never closed
        return []


def _is_our_server(pid: int) -> bool:
    """Best-effort: is `pid` a serve.server / xolotl process (never kill an unrelated one)?"""
    argv = _command_line(pid)
    # the program or the script itself: a folder called Xolotl in some path says nothing about what runs
    names = [os.path.basename(x).lower() for x in argv[:4]]
    return "serve.server" in argv or any(n.startswith(("xolotl", "serve_")) for n in names)


def _port_open(port: int | None) -> bool:
    if not port:
        return False
    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout=0.3):
            return True
    except OSError:
        return False


def _read_pid(model_id: str) -> int | None:
    p = _pid_file(model_id)
    try:
        return int(p.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _run_port(model_id: str) -> int | None:
    """The port passed to the server. A busy default can make the tuner pick a different one."""
    try:
        cfg = json.loads(_run_config_path(model_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    port = cfg.get("port") if isinstance(cfg, dict) else None
    return port if type(port) is int and 1 <= port <= 65535 else None


def cmd_status(args, p: _Prompt) -> int:
    cat = _catalog()
    state = load_state()
    hw_data = hw.probe()
    p.say(f"{APP}: {hw.describe(hw_data)}, {hw_data.get('ram_total_gb', '?')} GB RAM")
    p.say(f"State: {state_path()}")
    entries = state.get("models") or {}
    if not entries:
        p.say("No models installed yet. Run: xolotl setup")
        return 0
    for mid in sorted(entries):
        e = entries[mid] or {}
        model = catalog.model_by_id(mid, cat) or {}
        port = (e.get("overrides") or {}).get("port") or (model.get("tuning") or {}).get("port")
        pid = _read_pid(mid)
        if pid and _pid_alive(pid):
            port = _run_port(mid) or port
            how = f"running (pid {pid}, http://127.0.0.1:{port})"
        elif _port_open(port):
            how = f"running (port {port} is listening)"
        else:
            how = "stopped"
        p.say(f"{mid:<22} variant {str(e.get('variant', '?')):<16} port {port:<5} {how}")
        if e.get("launcher"):
            p.say(f"    launcher: {e['launcher']}")
        if e.get("files_dir"):
            p.say(f"    files:    {e['files_dir']}")
    return 0


def cmd_stop(args, p: _Prompt) -> int:
    mid = args.id
    pid_path = _pid_file(mid)
    pid = _read_pid(mid)
    if pid is None:
        if pid_path.exists():
            pid_path.unlink(missing_ok=True)
        p.say(f"{mid}: not running (no recorded process)")
        return 0
    if not _pid_alive(pid):
        pid_path.unlink(missing_ok=True)
        p.say(f"{mid}: not running (stale pid {pid})")
        return 0
    if not _is_our_server(pid):
        p.say(f"{mid}: pid {pid} is not a Xolotl serve.server process; refusing to stop it")
        return 1
    try:
        if os.name == "nt":
            # /F: without it taskkill only asks windows to close, and a console program does not hear it. /T: its engine too
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=15)
        else:
            os.kill(pid, signal.SIGTERM)
    except (OSError, subprocess.SubprocessError) as e:
        p.say(f"{mid}: could not signal pid {pid}: {e}")
        return 1
    deadline = time.monotonic() + float(args.timeout or 10)
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            pid_path.unlink(missing_ok=True)
            p.say(f"{mid}: stopped (pid {pid})")
            return 0
        time.sleep(0.1)
    p.say(f"{mid}: pid {pid} did not exit within {args.timeout:g}s after SIGTERM")
    return 1


# --- update -----------------------------------------------------------------------------------------------------------

_ENGINE_PATHS = {
    "ds41": ("tools/v41/", "src/dsv41/", "include/", "CMakeLists.txt"),
    "strata": ("src/", "include/", "CMakeLists.txt", "tools/xolotl/"),
    "dense": ("src/", "include/", "CMakeLists.txt"),
    "inkling": ("src/", "include/", "CMakeLists.txt"),
    "glimmer": ("src/", "include/", "CMakeLists.txt", "tools/glimmer/"),
    "lfm3": ("src/", "include/", "CMakeLists.txt", "tools/lfm3/"),
    "hy4": ("src/", "include/", "CMakeLists.txt", "src/hy4f/"),
    "ernie": ("src/", "include/", "CMakeLists.txt"),
    # its own project, but Glimmer's EXL3 matrices run on the main engine's kernel file (src/ada/src/models/museglimmer)
    "ada": ("src/ada/", "src/kernels/cuda/exl3_gemv.cu", "include/strata/kernels/exl3"),
}


def _engine_changed(engine_id: str, changed: list[str]) -> bool:
    prefixes = _ENGINE_PATHS.get(engine_id, ("src/", "include/", "CMakeLists.txt"))
    for f in changed:
        # Ada is a standalone CMake project nested under the shared src/ prefix.
        if engine_id != "ada" and f.startswith("src/ada/"):
            continue
        for pre in prefixes:
            if f == pre or f.startswith(pre):
                return True
    return False


def _git(src: Path, argv: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(src), *argv], capture_output=True, text=True, timeout=600)


def cmd_update(args, p: _Prompt) -> int:
    src = Path(args.src).expanduser() if args.src else engines.default_src_dir()
    if not (src / ".git").exists():
        p.say(f"error: {src} is not a git checkout; cannot update it")
        return 1
    before = _git(src, ["rev-parse", "HEAD"])
    if before.returncode != 0:
        p.say(f"error: git rev-parse failed in {src}: {before.stderr.strip()}")
        return 1
    commit_before = before.stdout.strip()
    if args.dry_run:
        p.say(f"would run: git -C {src} pull --ff-only")
        return 0
    pull = _git(src, ["pull", "--ff-only"])
    if pull.returncode != 0:
        p.say(f"error: git pull --ff-only failed in {src}:")
        p.say((pull.stderr or pull.stdout).strip())
        return 1
    p.say((pull.stdout or "").strip())
    commit_after = _git(src, ["rev-parse", "HEAD"]).stdout.strip()
    if commit_after == commit_before:
        p.say("Already up to date.")
        return 0
    diff = _git(src, ["diff", "--name-only", commit_before, commit_after])
    changed = [x.strip() for x in diff.stdout.splitlines() if x.strip()]
    p.say(f"Updated {commit_before[:8]}..{commit_after[:8]} ({len(changed)} files changed)")

    state = load_state()
    models = state.get("models") or {}
    engines_used = sorted({e.get("engine") for e in models.values() if isinstance(e, dict) and e.get("engine")})
    cat: dict | None = None
    hw_data: dict | None = None
    rebuilt: list[str] = []
    for eid in engines_used:
        if not _engine_changed(eid, changed):
            continue
        if args.dry_run:
            p.say(f"would rebuild engine {eid}")
            continue
        archs: str | None = None
        if eid in cards.ENGINE_CARDS:
            if cat is None:
                cat = _catalog()
            if hw_data is None:
                hw_data = hw.probe()
            archs = _update_archs(eid, models, cat, hw_data)
        p.say(f"Rebuilding engine {eid} ...")
        try:
            binary = engines.build(eid, archs=archs, src_dir=src, progress=lambda line: p.say(line))
        except (engines.EngineError, ValueError) as e:
            p.say(f"error: rebuild of {eid} failed: {e}")
            return 1
        rebuilt.append(eid)
        for e in models.values():
            if isinstance(e, dict) and e.get("engine") == eid:
                e["engine_dir"] = str(Path(binary).parent)
                e["built"] = True
    if rebuilt:
        save_state(state)
        p.say(f"Rebuilt engine(s): {', '.join(rebuilt)}")
    else:
        p.say("No engine rebuild needed.")
    return 0


# --- wrap -------------------------------------------------------------------------------------------------------------

def cmd_wrap(args, p: _Prompt) -> int:
    cat = _catalog()
    model = catalog.model_by_id(args.id, cat)
    if model is None:
        p.say(f"error: unknown model id {args.id!r} (try: xolotl list)")
        return 1

    def ask_overwrite(path) -> bool:
        return p.ask(f"{path} exists and was not written by xolotl. Overwrite? [y/N]: ", "n").strip().lower() \
            in ("y", "yes")

    bin_dir = Path(args.bin_dir).expanduser() if args.bin_dir else None
    try:
        launcher = wrap.write_launcher(args.id, bin_dir=bin_dir, force=args.force, ask=ask_overwrite, os_name_=args.os)
    except wrap.LauncherError as e:
        p.say(f"error: {e}")
        return 1
    p.say(f"Wrote launcher: {launcher}")
    path_line = _window_path_line(launcher.parent)
    if path_line:
        p.say(f"Add {launcher.parent} to your PATH: {path_line}")

    unit = None
    if args.systemd:
        if (args.os or _osn()) == "windows":
            p.say("error: --systemd is Linux-only")
            return 1
        unit_dir = Path(args.systemd_dir).expanduser() if args.systemd_dir else None
        try:
            unit = wrap.write_systemd_unit(args.id, unit_dir=unit_dir, description=f"{APP} model server: {model.get('name', args.id)}",
                                           force=args.force, ask=ask_overwrite)
        except wrap.LauncherError as e:
            p.say(f"error: {e}")
            return 1
        p.say(f"Wrote unit: {unit}")
        p.say("Enable and start it with:")
        for line in wrap.systemd_commands(args.id).splitlines():
            p.say(f"  {line}")
        p.say("(not enabled by xolotl - run the commands above)")

    state = load_state()
    if args.id in (state.get("models") or {}):
        e = _entry(state, args.id)
        e["launcher"] = str(launcher)
        if unit is not None:
            e["systemd_unit"] = str(unit)
        save_state(state)
    return 0


# --- CLI --------------------------------------------------------------------------------------------------------------

def _add_extra_note(ap: argparse.ArgumentParser) -> None:
    ap.epilog = ("Extras are on by default; turn one off with --no-<extra-id> "
                 "(ids are listed by `xolotl setup` and in xolotl_models/catalog.json, e.g. --no-vision-mmproj).")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="xolotl",
                                 description=f"{APP}: pick, download, build and run IndrasMirror models on your PC.")
    ap.add_argument("--version", action="version", version="xolotl 1.0")
    sub = ap.add_subparsers(dest="cmd", metavar="command")

    ps = sub.add_parser("setup", help="interactive walkthrough: pick a model, download, build, write launcher")
    ps.add_argument("--model", help="model id from `xolotl list` (skips the model menu)")
    ps.add_argument("--variant", help="variant id (default: the model's default variant)")
    ps.add_argument("--models-dir", help="models folder (default: ~/.local/share/xolotl/models)")
    ps.add_argument("--yes", action="store_true", help="accept all defaults, no prompts (non-interactive)")
    ps.add_argument("--no-scan", action="store_true", help="do not look for a copy of the model already on this PC")
    ps.add_argument("--no-download", action="store_true", help="skip downloading model files")
    ps.add_argument("--skip-build", action="store_true", help="skip building the engine")
    ps.add_argument("--force", action="store_true", help="overwrite a launcher xolotl did not write")
    ps.add_argument("--port", type=int, help="server port (saved as this model's override)")
    ps.add_argument("--archs", help="CUDA archs for the engine build, e.g. 86;89 (default: detected cards)")
    ps.add_argument("--src", dest="src_dir", help="Xolotl source checkout to build from")
    ps.add_argument("--build-dir", help="engine build directory")
    ps.add_argument("--jobs", type=int, default=6, help="parallel build jobs (default 6)")
    ps.add_argument("--all", action="store_true", help="also offer hidden models (e.g. experimental files)")
    _add_extra_note(ps)

    pl = sub.add_parser("list", help="models in the catalog with fit on this PC and installed marks")
    pl.add_argument("--markdown", action="store_true", help="print the catalog as a markdown table (for docs)")
    pl.add_argument("--online", action="store_true", help="look for new models on our Hugging Face account first")
    pl.add_argument("--models-dir", help="disk/space probe path")
    pl.add_argument("--all", action="store_true", help="also list hidden models (still reachable by id with get/run)")

    pg = sub.add_parser("get", help="download a model's files (no build, no launcher)")
    pg.add_argument("id", help="model id")
    pg.add_argument("--variant", help="variant id")
    pg.add_argument("--models-dir", help="models folder")
    pg.add_argument("--dry-run", action="store_true", help="print the download plan and check disk only")
    _add_extra_note(pg)

    pb = sub.add_parser("build", help="build a model's engine")
    pb.add_argument("id", help="model id")
    pb.add_argument("--archs", help="CUDA archs, e.g. 86;89")
    pb.add_argument("--src", dest="src_dir", help="Xolotl source checkout")
    pb.add_argument("--build-dir", help="engine build directory")
    pb.add_argument("--jobs", type=int, default=6, help="parallel build jobs (default 6)")
    pb.add_argument("--dry-run", action="store_true", help="print the build steps only")

    pr = sub.add_parser("run", help="self-tune for the current hardware and start the server")
    pr.add_argument("id", help="model id")
    pr.add_argument("--ctx", type=int, help="context tokens override (saved for this model)")
    pr.add_argument("--kv", help="KV type override (saved for this model)")
    pr.add_argument("--card", type=int, help="main GPU index override (nvidia-smi numbering, saved)")
    pr.add_argument("--port", type=int, help="server port override (saved for this model)")
    pr.add_argument("--variant", help="variant id override")
    pr.add_argument("--models-dir", help="models folder (when the model is not in state)")
    pr.add_argument("--files-dir", help="model files folder override")
    pr.add_argument("--engine-dir", help="folder holding the engine binaries override")
    pr.add_argument("--engram", nargs="+", help="DeepSeek Engram table paths (l1 l14 [hot])")
    pr.add_argument("--dry-run", action="store_true", help="print the tuned config and explain(), do not start")
    _add_extra_note(pr)

    sub.add_parser("status", help="installed models, ports and whether they are running")

    pt = sub.add_parser("stop", help="stop a server started by xolotl run")
    pt.add_argument("id", help="model id")
    pt.add_argument("--timeout", type=float, default=10.0, help="seconds to wait for exit (default 10)")

    pu = sub.add_parser("update", help="git pull the source checkout and rebuild changed engines")
    pu.add_argument("--src", help="Xolotl source checkout (default: the installed checkout)")
    pu.add_argument("--dry-run", action="store_true", help="show what would happen only")

    po = sub.add_parser("opencode", help="add the model's local server to OpenCode (provider 'xolotl', tuned context)")
    po.add_argument("id", help="model id")
    po.add_argument("--config", help="opencode.json path (default ~/.config/opencode/opencode.json or $OPENCODE_CONFIG)")
    po.add_argument("--ctx", type=int, help="context to declare (default: what the tuner picks on this PC)")
    po.add_argument("--default", action="store_true", help="also make it OpenCode's default model")
    po.add_argument("--retune", action="store_true", help="tune now instead of reading the last run config")

    pw = sub.add_parser("wrap", help="write the xol-<id> launcher (and optional systemd user unit)")
    pw.add_argument("id", help="model id")
    pw.add_argument("--systemd", action="store_true", help="also write xolotl-<id>.service (not enabled)")
    pw.add_argument("--force", action="store_true", help="overwrite files xolotl did not write")
    pw.add_argument("--bin-dir", help="launcher folder override (default ~/.local/bin)")
    pw.add_argument("--systemd-dir", help="systemd user unit folder override")
    pw.add_argument("--os", dest="os", choices=("linux", "windows"), default=None, help=argparse.SUPPRESS)
    return ap


def _split_no_extras(argv: list[str]) -> tuple[list[str], list[str]]:
    """Pull `--no-<extra-id>` flags out of argv (argparse cannot declare every catalog extra)."""
    known = _all_extra_ids()
    out: list[str] = []
    no_extras: list[str] = []
    for tok in argv:
        if tok.startswith("--no-") and tok[5:] in known:
            no_extras.append(tok[5:])
        else:
            out.append(tok)
    return out, no_extras


def main(argv: list[str] | None = None, *, inp=None, out=None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    filtered, no_extras = _split_no_extras(raw)
    ap = build_parser()
    args = ap.parse_args(filtered)
    args.no_extras = no_extras
    if not args.cmd:
        ap.print_help(file=out or sys.stdout)
        return 0
    yes = bool(getattr(args, "yes", False))
    p = _Prompt(inp=inp, out=out, yes=yes)
    handlers = {
        "setup": cmd_setup, "list": cmd_list, "get": cmd_get, "build": cmd_build, "run": cmd_run,
        "status": cmd_status, "stop": cmd_stop, "update": cmd_update, "wrap": cmd_wrap, "opencode": cmd_opencode,
    }
    try:
        return handlers[args.cmd](args, p)
    except KeyboardInterrupt:
        p.say("")
        p.say("cancelled.")
        return 130
    except EOFError:
        p.say("")
        p.say("cancelled (no input).")
        return 1
