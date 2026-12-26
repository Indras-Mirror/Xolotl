"""The Xolotl (IndrasMirror) model catalog: loader, validator and hardware fit verdicts.

    from xolotl_models import catalog, hw
    cat = catalog.load()
    errors = catalog.validate(cat)                 # [] when the catalog is well formed
    errors = catalog.validate(cat, online=True)    # also checks every listed file exists on Hugging Face
    for row in catalog.models_for(hw.probe()):     # ranked: fits, tight, no (+ reason)
        print(row["id"], row["verdict"], row["reason"])
    pick = catalog.default_pick(hw.probe())        # best ready model for this machine, or None

Verdict words follow strata_cli/launch/catalog.py (`fits`, `tight`, `no`) and never block: `no` still lets the
person try in the installer, it just says why it is not expected to work.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import cards as cardsmod
from . import hw as hwmod
from .cards import class_needs

DEFAULT_PATH = Path(__file__).with_name("catalog.json")
SCHEMA = 1
ENGINES = ("ds41", "strata", "dense", "inkling", "glimmer", "lfm3", "hy4", "ernie", "ada")
STATUSES = ("ready", "experimental", "manual", "in_progress")
CLASS_TOKENS = ("24", "12", "24+12", "24+24")
ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")

FITS, TIGHT, NO = "fits", "tight", "no"
_VERDICT_ORDER = {FITS: 0, TIGHT: 1, NO: 2}
_STATUS_ORDER = {"ready": 0, "experimental": 1, "manual": 2, "in_progress": 3}


# --- load --------------------------------------------------------------------------------------------------------------

def load(path: str | Path | None = None) -> dict:
    """Load the catalog JSON (default: the catalog.json next to this module)."""
    p = Path(path) if path is not None else DEFAULT_PATH
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def model_by_id(model_id: str, cat: dict | None = None) -> dict | None:
    cat = cat if cat is not None else load()
    for m in cat.get("models") or []:
        if m.get("id") == model_id:
            return m
    return None


def variant_by_id(model: dict, variant_id: str | None = None) -> dict | None:
    """The named variant, or the model's default variant when `variant_id` is None."""
    variants = model.get("variants") or []
    if variant_id is not None:
        for v in variants:
            if v.get("id") == variant_id:
                return v
        return None
    for v in variants:
        if v.get("default"):
            return v
    return variants[0] if variants else None


def default_variant(model: dict) -> dict | None:
    return variant_by_id(model, None)


# --- validate ----------------------------------------------------------------------------------------------------------

def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate(cat: dict | None = None, online: bool = False, token: str | None = None) -> list[str]:
    """Schema-check the catalog.  Returns a list of error strings (empty = valid).

    With online=True, checks that every variant/extra file (or its .part-NN-of-MM parts) exists in its repo's
    current Hugging Face listing through xolotl_models.fetch (metadata only; no downloads)."""
    cat = cat if cat is not None else load()
    errors: list[str] = []
    if not isinstance(cat, dict):
        return ["catalog is not a JSON object"]
    if cat.get("schema") != SCHEMA:
        errors.append(f"schema: expected {SCHEMA}, got {cat.get('schema')!r}")
    models = cat.get("models")
    if not isinstance(models, list):
        errors.append("models: missing or not a list")
        models = []
    not_runnable = cat.get("not_runnable")
    if not isinstance(not_runnable, list):
        errors.append("not_runnable: missing or not a list")
        not_runnable = []

    seen_ids: set[str] = set()
    seen_repos: set[str] = set()
    repo_engines: set[tuple] = set()
    for i, m in enumerate(models):
        where = f"models[{i}]"
        if not isinstance(m, dict):
            errors.append(f"{where}: not an object")
            continue
        mid = m.get("id")
        if not isinstance(mid, str) or not ID_RE.match(mid):
            errors.append(f"{where}: bad id {mid!r} (want {ID_RE.pattern})")
        elif mid in seen_ids:
            errors.append(f"{where}: duplicate model id {mid!r}")
        else:
            seen_ids.add(mid)
            where = f"model {mid!r}"
        for key in ("name", "repo", "license", "about"):
            if not isinstance(m.get(key), str) or not m.get(key):
                errors.append(f"{where}: missing {key}")
        repo = m.get("repo")
        if isinstance(repo, str):
            if "/" not in repo:
                errors.append(f"{where}: repo {repo!r} is not owner/name")
            if (repo, m.get("engine")) in repo_engines:      # one repo may hold a file for each of two engines
                errors.append(f"{where}: duplicate repo {repo!r}")
            seen_repos.add(repo)
            repo_engines.add((repo, m.get("engine")))
        status = m.get("status")
        if status not in STATUSES:
            errors.append(f"{where}: bad status {status!r} (want one of {STATUSES})")
        if m.get("engine") not in ENGINES:
            errors.append(f"{where}: unknown engine {m.get('engine')!r} (want one of {ENGINES})")
        if "hidden" in m and not isinstance(m.get("hidden"), bool):
            errors.append(f"{where}: hidden must be true/false")

        variants = m.get("variants")
        if not isinstance(variants, list):
            errors.append(f"{where}: variants missing or not a list")
            variants = []
        if status in ("ready", "experimental", "manual") and not variants:
            errors.append(f"{where}: status {status} needs at least one variant")
        v_ids: set[str] = set()
        defaults = 0
        all_classes: set[str] = set()
        for j, v in enumerate(variants):
            vw = f"{where} variant[{j}]"
            if not isinstance(v, dict):
                errors.append(f"{vw}: not an object")
                continue
            vid = v.get("id")
            if not isinstance(vid, str) or not vid:
                errors.append(f"{vw}: missing id")
            elif vid in v_ids:
                errors.append(f"{where}: duplicate variant id {vid!r}")
            else:
                v_ids.add(vid)
                vw = f"{where} variant {vid!r}"
            if not isinstance(v.get("default"), bool):
                errors.append(f"{vw}: default must be true/false")
            elif v["default"]:
                defaults += 1
            files = v.get("files")
            if not isinstance(files, list) or not files or not all(isinstance(x, str) and x for x in files):
                errors.append(f"{vw}: files must be a non-empty list of paths")
                files = []
            if len(set(files)) != len(files):
                errors.append(f"{vw}: duplicate files")
            mf = v.get("model_file")
            if mf is not None and mf not in files:
                errors.append(f"{vw}: model_file {mf!r} is not in files")
            if status != "in_progress" and not mf:
                errors.append(f"{vw}: model_file is required")
            if "model_file_bytes" in v and (type(v["model_file_bytes"]) is not int or v["model_file_bytes"] <= 0):
                errors.append(f"{vw}: model_file_bytes must be a positive integer")
            if not _is_num(v.get("size_gb")) or v["size_gb"] <= 0:
                errors.append(f"{vw}: size_gb must be a positive number")
            if not _is_num(v.get("weights_gb")) or v["weights_gb"] <= 0:
                errors.append(f"{vw}: weights_gb must be a positive number")
            needs = v.get("needs")
            if not isinstance(needs, dict):
                errors.append(f"{vw}: needs must be an object")
            else:
                for k in ("vram_gb", "ram_gb", "disk_gb"):
                    if not _is_num(needs.get(k)) or needs[k] < 0:
                        errors.append(f"{vw}: needs.{k} must be a non-negative number")
                if not isinstance(needs.get("nvme"), bool):
                    errors.append(f"{vw}: needs.nvme must be true/false")
                small = needs.get("small_card")
                if small is not None and (not isinstance(small, dict) or not _is_num(small.get("vram_gb")) or not isinstance(small.get("offload_note"), str)):
                    errors.append(f"{vw}: needs.small_card needs vram_gb and offload_note")
                if "helper_vram_gb" in needs and (not _is_num(needs["helper_vram_gb"]) or needs["helper_vram_gb"] < 0):
                    errors.append(f"{vw}: needs.helper_vram_gb must be a non-negative number")
            needs_by_class = v.get("needs_by_class")
            if needs_by_class is not None:
                if not isinstance(needs_by_class, dict):
                    errors.append(f"{vw}: needs_by_class must be an object")
                else:
                    for cls, nc in needs_by_class.items():
                        if cls not in CLASS_TOKENS:
                            errors.append(f"{vw}: needs_by_class key {cls!r} is not a class")
                        if not isinstance(nc, dict):
                            errors.append(f"{vw}: needs_by_class[{cls!r}] must be an object")
                            continue
                        for k in ("vram_gb", "ram_gb", "disk_gb", "helper_vram_gb", "min_card_gb"):
                            if k in nc and (not _is_num(nc[k]) or nc[k] < 0):
                                errors.append(f"{vw}: needs_by_class[{cls!r}].{k} must be a non-negative number")
                        if "offload" in nc and not isinstance(nc["offload"], bool):
                            errors.append(f"{vw}: needs_by_class[{cls!r}].offload must be true/false")
                        if "offload_note" in nc and not isinstance(nc["offload_note"], str):
                            errors.append(f"{vw}: needs_by_class[{cls!r}].offload_note must be a string")
            if "dense_vram_gb" in v and (not _is_num(v["dense_vram_gb"]) or v["dense_vram_gb"] <= 0):
                errors.append(f"{vw}: dense_vram_gb must be a positive number")
            classes = v.get("classes")
            if not isinstance(classes, list) or not classes:
                errors.append(f"{vw}: classes must be a non-empty list")
            else:
                for c in classes:
                    if c not in CLASS_TOKENS:
                        errors.append(f"{vw}: unknown class {c!r} (want one of {CLASS_TOKENS})")
                all_classes.update(classes)
            if not isinstance(v.get("notes"), str) or not v.get("notes"):
                errors.append(f"{vw}: notes missing")
        if status != "in_progress" and variants and defaults != 1:
            errors.append(f"{where}: exactly one variant must be default (found {defaults})")

        extras = m.get("extras")
        if not isinstance(extras, list):
            errors.append(f"{where}: extras missing or not a list")
            extras = []
        e_ids: set[str] = set()
        for j, e in enumerate(extras):
            ew = f"{where} extra[{j}]"
            if not isinstance(e, dict):
                errors.append(f"{ew}: not an object")
                continue
            eid = e.get("id")
            if not isinstance(eid, str) or not eid:
                errors.append(f"{ew}: missing id")
            elif eid in e_ids:
                errors.append(f"{where}: duplicate extra id {eid!r}")
            else:
                e_ids.add(eid)
                ew = f"{where} extra {eid!r}"
            if not isinstance(e.get("about"), str) or not e.get("about"):
                errors.append(f"{ew}: about is required (one-line description for the checkbox)")
            if not isinstance(e.get("default"), bool):
                errors.append(f"{ew}: default must be true/false")
            files = e.get("files", [] if e.get("downloads") else None)
            if not isinstance(files, list) or not all(isinstance(x, str) and x for x in files):
                errors.append(f"{ew}: files must be a list of paths")
                files = []
            for d in e.get("downloads") or []:      # files from another repo into a subfolder: {repo, subdir, files}
                if not isinstance(d, dict) or not isinstance(d.get("repo"), str) or not d.get("files") or \
                        not all(isinstance(x, str) and x for x in d["files"]):
                    errors.append(f"{ew}: downloads entries need repo + files")
                else:
                    files = files + list(d["files"])
            for st in (e.get("prepare") or []) + ([] if e is not None else []):
                if not isinstance(st, dict) or not st.get("creates") or not isinstance(st.get("cmd"), list):
                    errors.append(f"{ew}: prepare steps need creates + cmd")
            adds = e.get("adds")
            if not isinstance(adds, dict):
                errors.append(f"{ew}: adds must be an object")
                adds = {}
            if not files and not adds and not e.get("manual"):
                errors.append(f"{ew}: has no files and adds nothing")
            if "args" in adds and (not isinstance(adds["args"], list) or not all(isinstance(a, str) for a in adds["args"])):
                errors.append(f"{ew}: adds.args must be a list of strings")
            if "env" in adds and (not isinstance(adds["env"], dict) or not all(isinstance(k, str) and isinstance(x, str) for k, x in adds["env"].items())):
                errors.append(f"{ew}: adds.env must be a string map")
            ec = e.get("classes")
            if ec is not None:
                if not isinstance(ec, list) or not all(c in CLASS_TOKENS for c in ec):
                    errors.append(f"{ew}: classes must be a list of {CLASS_TOKENS}")
                elif ec and not (set(ec) & all_classes):
                    errors.append(f"{ew}: classes {ec} match no variant class")
            if "repo" in e and (not isinstance(e["repo"], str) or "/" not in e["repo"]):
                errors.append(f"{ew}: repo must be owner/name")

        tuning = m.get("tuning")
        if not isinstance(tuning, dict):
            errors.append(f"{where}: tuning must be an object")
            tuning = {}
        else:
            for k in ("native_ctx", "max_ctx", "port"):
                if not isinstance(tuning.get(k), int) or isinstance(tuning.get(k), bool) or tuning[k] <= 0:
                    errors.append(f"{where}: tuning.{k} must be a positive integer")
            if isinstance(tuning.get("native_ctx"), int) and isinstance(tuning.get("max_ctx"), int) \
                    and tuning["native_ctx"] > tuning["max_ctx"] and not tuning.get("yarn"):
                # native > max is allowed (ERNIE: 1M trained, capped for v1); the field is advisory
                pass
            kv_options = tuning.get("kv_options")
            if not isinstance(kv_options, list) or not kv_options or not all(isinstance(x, str) for x in kv_options):
                errors.append(f"{where}: tuning.kv_options must be a non-empty list")
                kv_options = []
            kv_default = tuning.get("kv_default")
            if kv_options and kv_default not in kv_options:
                errors.append(f"{where}: tuning.kv_default {kv_default!r} is not in kv_options")
            if "no_fit_hint" in tuning and not isinstance(tuning["no_fit_hint"], str):
                errors.append(f"{where}: tuning.no_fit_hint must be a string")
            kv_bytes = tuning.get("kv_bytes_per_token")
            if not isinstance(kv_bytes, dict) or not kv_bytes:
                errors.append(f"{where}: tuning.kv_bytes_per_token must be a non-empty map")
                kv_bytes = {}
            for k, val in kv_bytes.items():
                if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                    errors.append(f"{where}: tuning.kv_bytes_per_token[{k!r}] must be a positive integer")
            if status != "in_progress" or variants:
                for k in kv_options:
                    if k not in kv_bytes:
                        errors.append(f"{where}: kv option {k!r} has no kv_bytes_per_token entry")
            sampling = tuning.get("sampling")
            if not isinstance(sampling, dict) or not sampling:
                errors.append(f"{where}: tuning.sampling must be a non-empty object")
            per_class = tuning.get("per_class")
            if not isinstance(per_class, dict) or not per_class:
                errors.append(f"{where}: tuning.per_class must be a non-empty object")
                per_class = {}
            for cls, pc in per_class.items():
                if cls not in CLASS_TOKENS:
                    errors.append(f"{where}: tuning.per_class key {cls!r} is not a class")
                if variants and all_classes and cls not in all_classes:
                    errors.append(f"{where}: tuning.per_class[{cls!r}] is not in any variant's classes")
                if not isinstance(pc, dict):
                    errors.append(f"{where}: tuning.per_class[{cls!r}] must be an object")
                    continue
                pctx = pc.get("ctx")
                if pctx is not None:
                    if not isinstance(pctx, int) or pctx <= 0:
                        errors.append(f"{where}: tuning.per_class[{cls!r}].ctx must be a positive integer")
                    elif isinstance(tuning.get("max_ctx"), int) and pctx > tuning["max_ctx"]:
                        errors.append(f"{where}: tuning.per_class[{cls!r}].ctx {pctx} > max_ctx {tuning['max_ctx']}")
                pkv = pc.get("kv")
                if pkv is not None and pkv not in kv_options:
                    errors.append(f"{where}: tuning.per_class[{cls!r}].kv {pkv!r} is not in kv_options")

    seen_nr: set[str] = set()
    for i, nr in enumerate(not_runnable):
        where = f"not_runnable[{i}]"
        if not isinstance(nr, dict) or not isinstance(nr.get("repo"), str) or not isinstance(nr.get("reason"), str) \
                or not nr.get("reason"):
            errors.append(f"{where}: needs repo and reason")
            continue
        if nr["repo"] in seen_nr:
            errors.append(f"{where}: duplicate repo {nr['repo']!r}")
        seen_nr.add(nr["repo"])
        if nr["repo"] in seen_repos:
            errors.append(f"{where}: repo {nr['repo']!r} is both runnable and not_runnable")

    if online and not errors:
        errors.extend(_validate_online(models, token=token))
    return errors


def _validate_online(models: list[dict], token: str | None = None) -> list[str]:
    """Every variant/extra file (or its parts) exists in its repo listing.  Metadata only."""
    from . import fetch
    errors: list[str] = []
    listings: dict[str, dict] = {}

    def listing(repo: str) -> dict | None:
        if repo not in listings:
            try:
                _, files = fetch.repo_files(repo, "main", token)
            except fetch.FetchError as e:
                errors.append(f"online: cannot list {repo}: {e}")
                return None
            listings[repo] = files
        return listings[repo]

    def check(repo: str, where: str, logical: str) -> None:
        files = listing(repo)
        if files is None:
            return
        if logical in files:
            return
        try:
            parts = fetch._find_parts(files, logical)
        except fetch.FetchError as e:
            errors.append(f"online: {where}: {logical}: {e}")
            return
        if not parts:
            errors.append(f"online: {where}: {logical} is not in {repo}")

    for m in models:
        if m.get("status") == "in_progress" and not m.get("variants"):
            continue
        repo = m["repo"]
        for v in m.get("variants") or []:
            for f in v.get("files") or []:
                check(repo, f"model {m['id']!r} variant {v['id']!r}", f)
        for e in m.get("extras") or []:
            erepo = e.get("repo") or repo
            for f in e.get("files") or []:
                check(erepo, f"model {m['id']!r} extra {e['id']!r}", f)
    return errors


# --- fit verdicts ------------------------------------------------------------------------------------------------------

def _fmt_num(x: float | None) -> str:
    return "?" if x is None else f"{x:g}"


def evaluate(model: dict, hw: dict, variant: dict | None = None) -> tuple[str, str]:
    """(verdict, reason) for one catalog model (its default variant unless given) on this hardware."""
    v = variant or default_variant(model)
    if v is None:
        return NO, "no: no downloadable variant yet"
    try:
        got = cardsmod.pick(model, v, hw)
    except cardsmod.NoCards as e:
        return NO, str(e)
    needs, main, helper = got["needs"], got["main"], got["helper"]
    ram_total, ram_free = hw.get("ram_total_gb"), hw.get("ram_free_gb")
    disk = hw.get("disk") if isinstance(hw.get("disk"), dict) else None
    room = next((d for d in hw.get("drives") or [] if (d.get("free_gb") or 0) >= needs.get("disk_gb", 0) and d.get("kind") != "usb"), None)
    if room is not None:       # drives are listed fastest first: where setup would put this model
        disk = {"path": room["root"], "free_gb": room["free_gb"], "is_nvme": {"nvme": True, "unknown": None}.get(room["kind"], False)}

    tight: list[str] = []
    if disk is not None and isinstance(disk.get("free_gb"), (int, float)):
        if disk["free_gb"] < needs.get("disk_gb", 0):
            tight.append(f"needs {_fmt_num(needs.get('disk_gb'))} GB free disk ({_fmt_num(disk['free_gb'])} GB free at {disk.get('path', '?')})")
    if needs.get("nvme") and disk is not None and disk.get("is_nvme") is False:
        tight.append("needs an NVMe SSD (this disk is not NVMe)")
    if ram_free is not None and ram_free < needs.get("ram_gb", 0):
        tight.append(f"needs ~{_fmt_num(needs.get('ram_gb'))} GB RAM free ({_fmt_num(ram_free)} GB free)")
    main_free = main.get("vram_free_gb")
    if isinstance(main_free, (int, float)) and main_free * cardsmod.SIZE_SLACK < needs.get("vram_gb", 0):
        tight.append(f"{main.get('name', 'GPU ' + str(main.get('index')))} has {_fmt_num(main_free)} GB VRAM free (needs {_fmt_num(needs.get('vram_gb'))} GB)")
    offload_note = needs.get("offload_note") or ("this class offloads to RAM/NVMe (slower)" if needs.get("offload") else None)
    if offload_note:
        tight.append(offload_note)
    untested = "" if cardsmod.tested(str(model.get("engine")), main) else f"; not tested on {main.get('name', 'this card')} yet"
    if tight:
        return TIGHT, "tight: " + "; ".join(tight) + untested

    parts = [f"{_fmt_num(main.get('vram_total_gb'))} GB card" + (f" + {_fmt_num(helper.get('vram_total_gb'))} GB card" if helper else "")]
    if ram_total is not None:
        parts.append(f"{_fmt_num(ram_total)} GB RAM")
    if needs.get("nvme"):
        parts.append("NVMe")
    return FITS, "fits: " + ", ".join(parts) + f" (needs {_fmt_num(needs.get('vram_gb'))} GB VRAM, ~{_fmt_num(needs.get('ram_gb'))} GB RAM)" + untested


def models_for(hw: dict, cat: dict | None = None, include_hidden: bool = False) -> list[dict]:
    """Models ranked for this hardware: fits first, then tight, then no (ready before experimental/manual).

    Models marked "hidden" (e.g. an experimental file the maintainer will not use) are left out unless
    include_hidden=True; they stay reachable by id through model_by_id / `xolotl get|run <id>`."""
    cat = cat if cat is not None else load()
    rows: list[dict] = []
    for idx, m in enumerate(cat.get("models") or []):
        if m.get("hidden") and not include_hidden:
            continue
        if m.get("status") == "in_progress" and not (m.get("variants") or []):
            continue
        v = default_variant(m)
        if v is None:
            continue
        verdict, reason = evaluate(m, hw, v)
        rows.append({
            "id": m["id"],
            "name": m.get("name", m["id"]),
            "engine": m.get("engine"),
            "status": m.get("status"),
            "variant": v["id"],
            "verdict": verdict,
            "reason": reason,
            "classes": list(v.get("classes") or []),
            "size_gb": v.get("size_gb"),
            "_order": ("not tested on" in reason, idx),
        })
    rows.sort(key=lambda r: (_VERDICT_ORDER.get(r["verdict"], 9), _STATUS_ORDER.get(r["status"], 9), r["_order"]))
    for r in rows:
        r.pop("_order", None)
    return rows


def default_pick(hw: dict, cat: dict | None = None, include_hidden: bool = False) -> dict | None:
    """The best model that fits this machine: first ready 'fits' (else any 'fits'), or None.  Hidden models are skipped."""
    rows = models_for(hw, cat, include_hidden=include_hidden)
    for r in rows:
        if r["verdict"] == FITS and r["status"] == "ready":
            return r
    for r in rows:
        if r["verdict"] == FITS:
            return r
    return None
