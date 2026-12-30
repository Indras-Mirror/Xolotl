"""New models from our Hugging Face account, without waiting for a new catalog.json.

A model repo that wants to be offered holds a small file `xolotl.json`: its catalogue entry (the same fields as in catalog.json),
one or several.  `xolotl setup` and `xolotl list --online` ask Hugging Face for the account's repos, read those files, check them
and offer what passed beside the built-in models.  The answer is kept in the state folder, so `list`, `run` and `status` work
offline.  A built-in entry always wins over one from the hub.

The file is data from the network and ends up in the command line of an engine on somebody's PC, so it can only say what the
built-in catalogue already says somewhere: known engines, flags and environment names that engine's built-in entries use, plain
values, paths inside the model's own folder.  No commands (prepare steps), no programs, no other accounts' repos.

    python3 -m xolotl_models.hub check                    # maintainer: every repo of the account, listed / offered / refused / missing
    python3 -m xolotl_models.hub draft OWNER/REPO         # a first xolotl.json for a repo, from its files and the closest built-in entry
    python3 -m xolotl_models.hub test FILE OWNER/REPO     # check a xolotl.json before it is uploaded
"""
from __future__ import annotations

import copy
import difflib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

from . import catalog, fetch

ACCOUNT = "IndrasMirror"
MANIFEST = "xolotl.json"
MAX_BYTES = 256 * 1024
TIMEOUT = 8.0

_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.,:+-]*$")
_PATH_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.+-]*(/[A-Za-z0-9_][A-Za-z0-9_.+-]*)*/?$")
_REPO_RE = re.compile(r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")
_PROGRAMS = (".py", ".pyc", ".sh", ".bash", ".exe", ".so", ".dll", ".dylib", ".bat", ".cmd", ".ps1", ".pkl", ".pickle", ".pt", ".pth", ".js", ".jar")
# text for people: never reaches a command line
_NOTES = {"about", "notes", "license", "name", "label", "offload_note", "kv_basis", "nonexpert_basis", "vram_basis", "arena_basis", "dense_vram_basis",
          "tokenizer_note", "ctx_note", "no_fit_hint", "why"}
_MODEL_KEYS = {"id", "name", "repo", "engine", "status", "license", "about", "variants", "extras", "tuning", "hidden", "needs_xolotl"}
_VARIANT_KEYS = {"id", "default", "files", "model_file", "size_gb", "weights_gb", "needs", "needs_by_class", "classes", "notes", "dense_vram_gb",
                 "dense_vram_basis", "arena_gib", "arena_basis", "model_file_bytes"}
_EXTRA_KEYS = {"id", "label", "about", "default", "files", "adds", "needs", "classes", "repo", "downloads"}
_ADDS_KEYS = {"args", "env", "vision", "vision_mmproj"}


# --- what an entry may say ---------------------------------------------------------------------------------------------

def _known(cat: dict, engine: str) -> tuple[set[str], set[str], set[str]]:
    """(flags, environment names, tuning keys) the built-in entries of this engine use."""
    flags: set[str] = set()
    env: set[str] = set()
    keys: set[str] = set()
    for m in cat.get("models") or []:
        if m.get("engine") != engine:
            continue
        t = m.get("tuning") or {}
        keys |= set(t)
        for k in ("env", "dual_env", "route_resident"):
            env |= set(t.get(k) or {})
        for e in m.get("extras") or []:
            adds = e.get("adds") or {}
            flags |= {a for a in adds.get("args") or [] if a.startswith("-")}
            env |= set(adds.get("env") or {})
    return flags, env, keys


def _path_ok(s) -> bool:
    return isinstance(s, str) and len(s) < 300 and bool(_PATH_RE.match(s)) and ".." not in s.split("/") and not s.lower().rstrip("/").endswith(_PROGRAMS)


def _value_ok(s: str) -> bool:
    """A plain word or number, or a file in the model's folder ("{dir}/a/b.gguf", with ":1.0" behind it if need be)."""
    if s.startswith("{dir}/"):
        return _path_ok(re.sub(r":[0-9.]+$", "", s[len("{dir}/"):]))
    return len(s) < 200 and bool(_TOKEN_RE.match(s))


def _strings(x, where: str, errors: list[str], check) -> None:
    """Run `check` over every string in a nested value, notes for people excepted."""
    if isinstance(x, dict):
        for k, v in x.items():
            if not isinstance(k, str) or not re.match(r"^[A-Za-z0-9_+.-]+$", k):
                errors.append(f"{where}: odd name {k!r}")
            elif k not in _NOTES:
                _strings(v, f"{where}.{k}", errors, check)
    elif isinstance(x, list):
        for v in x:
            _strings(v, where, errors, check)
    elif isinstance(x, str) and not check(x):
        errors.append(f"{where}: {x[:80]!r} is not allowed")


def _clean(x):
    """Texts without control characters (they are printed in a terminal) and of a sane length."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return "".join(c for c in x if c.isprintable())[:600] if isinstance(x, str) else x


def check_entry(entry, repo: str, cat: dict) -> list[str]:
    """Why this entry from `repo` cannot be offered; [] = it can.  Any shape of data gives an answer, never an exception."""
    try:
        return _check(entry, repo, cat)
    except (TypeError, ValueError, KeyError, AttributeError, IndexError, RecursionError) as e:
        return [f"malformed entry ({type(e).__name__}: {str(e)[:80]})"]


def _check(entry, repo: str, cat: dict) -> list[str]:
    if not isinstance(entry, dict):
        return ["not an object"]
    errors: list[str] = []
    engine = entry.get("engine")
    if engine not in catalog.ENGINES:
        return [f"engine {str(engine)[:40]!r} is not in this Xolotl (run `xolotl update`)"]
    if entry.get("repo") != repo:
        errors.append(f"repo must be {repo}")
    flags, env, keys = _known(cat, engine)
    ours = {m["repo"] for m in cat["models"]} | {e["repo"] for m in cat["models"] for e in m.get("extras") or [] if e.get("repo")} \
        | {d["repo"] for m in cat["models"] for e in m.get("extras") or [] for d in e.get("downloads") or []}

    def only(d: dict, allowed: set[str], where: str) -> None:
        for k in d:
            if k not in allowed:
                errors.append(f"{where}: {str(k)[:40]!r} is not allowed from the hub")

    def repo_ok(r) -> bool:
        return isinstance(r, str) and bool(_REPO_RE.match(r)) and (r.split("/")[0] == ACCOUNT or r in ours)

    only(entry, _MODEL_KEYS, "model")
    if "needs_xolotl" in entry and not re.match(r"^\d{4}-\d\d-\d\d$", str(entry["needs_xolotl"])):
        errors.append("needs_xolotl must be a date like 2026-12-24")
    for part, allowed in (("variants", _VARIANT_KEYS), ("extras", _EXTRA_KEYS)):
        items = entry.get(part)
        if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
            errors.append(f"{part} must be a list of objects")
            continue
        for i in items:
            where = f"{part} {str(i.get('id'))[:40]!r}"
            only(i, allowed, where)
            if not catalog.ID_RE.match(str(i.get("id"))):
                errors.append(f"{where}: bad id")
            downloads = i.get("downloads") or []
            if not isinstance(downloads, list) or not all(isinstance(d, dict) for d in downloads):
                errors.append(f"{where}: downloads must be a list of objects")
                continue
            for f in list(i.get("files") or []) + ([i["model_file"]] if i.get("model_file") else []) + [f for d in downloads for f in d.get("files") or []] \
                    + [d["subdir"] for d in downloads if d.get("subdir")]:
                if not _path_ok(f):
                    errors.append(f"{where}: file {str(f)[:80]!r} is not allowed")
            for r in ([i["repo"]] if "repo" in i else []) + [d.get("repo") for d in downloads]:
                if not repo_ok(r):
                    errors.append(f"{where}: repo {str(r)[:80]!r} is not one of ours")
            adds = i.get("adds") or {}
            if not isinstance(adds, dict) or not isinstance(adds.get("args") or [], list) or not isinstance(adds.get("env") or {}, dict):
                errors.append(f"{where}: bad adds")
                continue
            only(adds, _ADDS_KEYS, where + " adds")
            for a in adds.get("args") or []:
                if not isinstance(a, str) or not (a in flags if a.startswith("-") else _value_ok(a)):
                    errors.append(f"{where}: argument {str(a)[:80]!r} is not known for {engine}")
            for k, v in (adds.get("env") or {}).items():
                if k not in env or not isinstance(v, str) or not _value_ok(v):
                    errors.append(f"{where}: environment {str(k)[:60]}={str(v)[:60]!r} is not known for {engine}")
            if adds.get("vision") not in (None, "in_engine", "sidecar", "lfm3") or not (adds.get("vision_mmproj") is None or _path_ok(adds["vision_mmproj"])):
                errors.append(f"{where}: bad vision setting")
    t = entry.get("tuning")
    if isinstance(t, dict):
        only(t, keys, "tuning")
        for k in ("env", "dual_env", "route_resident"):
            for n in t.get(k) or {}:
                if n not in env:
                    errors.append(f"tuning.{k}: {str(n)[:60]} is not known for {engine}")
        _strings(t, "tuning", errors, lambda s: _value_ok(s) or _path_ok(s))
    return errors or catalog.validate({"schema": catalog.SCHEMA, "models": [entry], "not_runnable": []})


# --- asking the hub ----------------------------------------------------------------------------------------------------

def _get(url: str, timeout: float):
    try:
        with fetch._open(url, None, timeout=timeout) as r:      # public data: the person's token is not sent
            raw = r.read(8 * 1024 * 1024 + 1)
    except (OSError, urllib.error.URLError) as e:
        raise fetch.FetchError(f"{url.split('?')[0]}: {e}") from e
    if len(raw) > 8 * 1024 * 1024:
        raise fetch.FetchError("answer too long")
    try:
        return json.loads(raw)
    except ValueError as e:
        raise fetch.FetchError(f"{url.split('?')[0]}: not JSON") from e


def repos(account: str = ACCOUNT, timeout: float = TIMEOUT) -> dict[str, list[str]]:
    """{repo: [file, ...]} of every public model repo of the account."""
    data = _get(f"{fetch.HF}/api/models?author={account}&full=true&limit=500", timeout)
    return {m["id"]: [s.get("rfilename") for s in m.get("siblings") or []] for m in data
            if isinstance(m, dict) and str(m.get("id", "")).startswith(account + "/")}


def manifest(repo: str, timeout: float = TIMEOUT) -> list:
    """The entries in the repo's xolotl.json (one entry, a list, or {"models": [...]})."""
    d = _get(f"{fetch.HF}/{repo}/resolve/main/{MANIFEST}", timeout)
    if len(json.dumps(d)) > MAX_BYTES:
        raise fetch.FetchError(f"{repo}: {MANIFEST} is too long")
    entries = d.get("models") if isinstance(d, dict) and "models" in d else d
    entries = entries if isinstance(entries, list) else [entries]
    return [{**e, "repo": e.get("repo", repo)} if isinstance(e, dict) else e for e in entries[:20]]


def scan(cat: dict | None = None, timeout: float = TIMEOUT) -> dict:
    """{"offered": [entry], "refused": [(repo, [reason])], "missing": [repo without an entry anywhere], "listed": [repo]}"""
    cat = cat if cat is not None else catalog.load()
    listed = {m["repo"] for m in cat["models"]} | {n["repo"] for n in cat.get("not_runnable") or []}
    out: dict = {"offered": [], "refused": [], "missing": [], "listed": []}
    ids = {m["id"] for m in cat["models"]}
    for repo, files in repos(timeout=timeout).items():
        if MANIFEST not in files:
            out["listed" if repo in listed else "missing"].append(repo)
            continue
        try:
            entries = manifest(repo, timeout)
        except fetch.FetchError as e:
            out["refused"].append((repo, [str(e)]))
            continue
        for e in entries:
            if isinstance(e, dict) and (e.get("id") in ids or any(m["repo"] == repo and m["engine"] == e.get("engine") for m in cat["models"])):
                out["listed"].append(repo)      # built in already
                continue
            why = check_entry(e, repo, cat)
            if not why:
                gone = [f for v in e["variants"] for f in v["files"] if f not in files and not any(x and x.startswith(f + ".part-") for x in files)]
                why = [f"{f} is not in the repo" for f in gone]
            if why:
                out["refused"].append((repo, why))
            else:
                ids.add(e["id"])
                out["offered"].append(_clean(e))
    return out


# --- the installer's side ----------------------------------------------------------------------------------------------

def merged(cat: dict, cache: Path) -> dict:
    """The built-in catalogue plus what the last look at the hub found (checked again: the file lies on a disk)."""
    try:
        entries = json.loads(cache.read_text(encoding="utf-8")).get("models") or []
    except (OSError, ValueError, AttributeError):
        return cat
    out = copy.copy(cat)
    out["models"] = list(cat["models"])
    for e in entries:
        if isinstance(e, dict) and not any(m["id"] == e.get("id") or (m["repo"], m["engine"]) == (e.get("repo"), e.get("engine")) for m in out["models"]) \
                and not check_entry(e, str(e.get("repo")), cat) and str(e.get("repo")).startswith(ACCOUNT + "/"):
            out["models"].append({**_clean(e), "from_hub": True})
    return out


def refresh(cat: dict, cache: Path, timeout: float = TIMEOUT) -> str | None:
    """Look at the hub and keep the result in `cache`.  None, or why it did not work (the old result stays).  XOLOTL_HUB=0 = off."""
    if os.environ.get("XOLOTL_HUB") == "0":
        return None
    try:
        found = scan(cat, timeout)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".new")
        tmp.write_text(json.dumps({"checked": time.strftime("%Y-%m-%d %H:%M:%S"), "models": found["offered"]}, indent=1), encoding="utf-8")
        os.replace(tmp, cache)
    except (fetch.FetchError, OSError) as e:
        return str(e)
    return None


def too_old(model: dict, src: Path) -> str | None:
    """A model may need an engine newer than this checkout (needs_xolotl = the date of the commit it needs)."""
    want = model.get("needs_xolotl")
    if not want:
        return None
    try:
        have = subprocess.run(["git", "-C", str(src), "log", "-1", "--format=%cs"], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{model.get('name')} needs Xolotl of {want} or newer (this one is from {have}): run `xolotl update` first" if have and have < want else None


# --- the maintainer's side ---------------------------------------------------------------------------------------------

def draft(repo: str, cat: dict | None = None) -> tuple[dict, list[str]]:
    """A first entry for `repo`: the closest built-in one with this repo's files, plus what a person has to check."""
    cat = cat if cat is not None else catalog.load()
    _, files = fetch.repo_files(repo)
    pack = any(f.endswith(".xolotl") for f in files)
    pool = [m for m in cat["models"] if m["repo"].startswith(ACCOUNT + "/") and (m["engine"] == "ada") == pack]
    near = max(pool, key=lambda m: difflib.SequenceMatcher(None, m["repo"].lower(), repo.lower()).ratio())
    weights: dict[str, int] = {}
    for f, d in files.items():
        if re.search(r"\.(gguf|xolotl)(\.part-\d+-of-\d+)?$", f) and not re.search(r"mmproj|draft|dspark|lora|vision|override", f, re.I):
            base = re.sub(r"\.part-\d+-of-\d+$", "", f)
            weights[base] = weights.get(base, 0) + (d["size"] or 0)
    if not weights:
        raise fetch.FetchError(f"{repo} has no .gguf or .xolotl model file")
    main = max(weights, key=lambda f: weights[f])
    e = copy.deepcopy(near)
    v = copy.deepcopy(catalog.default_variant(near))
    size, name = weights[main], repo.split("/")[1]
    keep = [f for f in v["files"] if f in files and f != main and f not in weights]
    if "config.json" in files and "config.json" not in keep:
        keep.append("config.json")
    v.pop("model_file_bytes", None)  # the template's main file belongs to another repo
    v.update(id="main", default=True, files=[main] + keep, model_file=main, size_gb=round(size / 1e9, 1), weights_gb=round(size / catalog.hwmod.GIB, 2),
             notes="TODO: bits per weight and what was measured")
    v["needs"]["disk_gb"] = round(size / 1e9 * 1.1 + 2)
    e.update(id=re.sub(r"[^a-z0-9.]+", "-", name.lower()).strip("-")[:40], name=name.replace("-", " "), repo=repo, status="experimental", variants=[v],
             about="TODO: one sentence for the model list", needs_xolotl=time.strftime("%Y-%m-%d"))
    e.pop("prepare", None)
    e["extras"] = [x for x in e["extras"] if all(f in files for f in x.get("files") or []) and x.get("files") and not x.get("prepare")]
    e["tuning"]["port"] = max(m["tuning"]["port"] for m in cat["models"]) + 1
    todo = [f"copied from {near['id']} (engine {near['engine']}): is it the same architecture?",
            "needs.vram_gb / ram_gb, tuning.kv_bytes_per_token, max_ctx and sampling are that model's: put this one's in",
            "about, notes, license", f"extras kept: {', '.join(x['id'] for x in e['extras']) or 'none'}; other files in the repo: "
            + (", ".join(f for f in files if f not in v["files"] and not f.startswith(".") and not f.endswith((".md", ".png", ".jpg")))[:400] or "none"),
            "status: ready once `xolotl run` worked with it"]
    if "config.json" not in files:
        todo.append("repo has no config.json: add a Xolotl config.json manifest (and list it in files) so Hugging Face counts downloads")
    return e, todo


def main(argv: list[str] | None = None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    try:
        if a[:1] == ["check"]:
            r = scan(timeout=30)
            for repo in sorted(set(r["listed"])):
                print(f"listed    {repo}")
            for e in r["offered"]:
                print(f"offered   {e['repo']} as {e['id']} (its {MANIFEST})")
            for repo, why in r["refused"]:
                print(f"REFUSED   {repo}: {'; '.join(why)}")
            for repo in r["missing"]:
                print(f"MISSING   {repo}: no {MANIFEST} -> python3 -m xolotl_models.hub draft {repo}")
            return 1 if r["refused"] or r["missing"] else 0
        if a[:1] == ["draft"] and len(a) == 2:
            e, todo = draft(a[1])
            print(json.dumps(e, indent=1, ensure_ascii=False))
            print(f"Save it as {MANIFEST}, then check:\n- " + "\n- ".join(todo), file=sys.stderr)
            return 0
        if a[:1] == ["test"] and len(a) == 3:
            d = json.loads(Path(a[1]).read_text(encoding="utf-8"))
            entries = d.get("models") if isinstance(d, dict) and "models" in d else d
            bad = [w for e in (entries if isinstance(entries, list) else [entries]) for w in check_entry(e, a[2], catalog.load())]
            print("\n".join(bad) or "ok")
            return 1 if bad else 0
    except (fetch.FetchError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
