"""Opt-in: give the model files' page cache back when the server stops (STRATA_DROP_CACHE_ON_EXIT=1).

Linux keeps a stopped model's GGUF/pack files in the page cache (MemAvailable counts it, `free` shows it as used), which
helps a restart of the SAME model.  On a host that then starts a different, large model (a dual-socket server whose second
NUMA node holds the old model's cache) some owners prefer the pages back at once.  Off by default.  Only this server's own
model files are advised, and only after the engine process has ended (its mappings are gone, so the pages can go).
"""
from __future__ import annotations

import inspect
import os
import re
import stat
from pathlib import Path

MODEL_PATH_FLAGS = frozenset({
    "--native",
    "--pack",
    "--mmproj",
    "--model",
    "--gguf",
    "--ple-gguf",
    "--native-head-gguf",
    "--embd-gguf",
    "--native-dense-gguf",
    "--exl3",
    "--draft-model",
    "--dflash",
    "--dflash2",
    "--dfly",
    "--speech-mmproj",
    "--lora",
    "--lora-scaled",
    "--shared-expert-arena",
})

_SPLIT_GGUF_RE = re.compile(r"^(.+-)([0-9]{5})-of-([0-9]{5})\.gguf$")
_MAX_SPLIT_SHARDS = 4096
_MISSING = object()


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return os.name != "nt" and str(env.get("STRATA_DROP_CACHE_ON_EXIT") or "").strip().lower() in ("1", "true", "yes", "on")


def _expand_split_gguf(q: Path) -> list[Path]:
    """Expand llama.cpp split GGUF names (<base>-00001-of-0000N.gguf) keeping the caller's directory/stem spelling."""
    m = _SPLIT_GGUF_RE.match(q.name)
    if not m:
        return [q]
    prefix, idx_s, total_s = m.group(1), m.group(2), m.group(3)
    idx, total = int(idx_s), int(total_s)
    if total < 1 or idx < 1 or idx > total or total > _MAX_SPLIT_SHARDS:
        return [q]
    parent = q.parent
    return [parent / f"{prefix}{i:05d}-of-{total_s}.gguf" for i in range(1, total + 1)]


def model_files(paths) -> list[str]:
    """The unique regular files named by `paths` (a file, split GGUF shard set, or directory walked recursively); missing ones are skipped."""
    out: list[str] = []
    seen: set[object] = set()

    def add_file(candidate: Path) -> None:
        try:
            st = candidate.stat()
        except OSError:
            return
        if not stat.S_ISREG(st.st_mode):
            return
        key: object = (st.st_dev, st.st_ino) if st.st_ino else os.path.realpath(candidate)
        if key in seen:
            return
        seen.add(key)
        out.append(str(candidate))

    for p in paths:
        if not p:
            continue
        q = Path(p)
        try:
            st = q.stat()
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode):
            for shard in _expand_split_gguf(q):
                add_file(shard)
        elif stat.S_ISDIR(st.st_mode):
            try:
                entries = sorted(q.rglob("*"))
            except OSError:
                continue
            for f in entries:
                add_file(f)
    return out


def drop(paths, advise=None) -> int:
    """posix_fadvise(DONTNEED) on every file of `paths`; returns how many files were advised.  Never raises."""
    advise = advise or getattr(os, "posix_fadvise", None)
    if advise is None:
        return 0
    n = 0
    for f in model_files(paths):
        try:
            fd = os.open(f, os.O_RDONLY)
        except OSError:
            continue
        try:
            advise(fd, 0, 0, getattr(os, "POSIX_FADV_DONTNEED", 4))
            n += 1
        except OSError:
            pass
        finally:
            os.close(fd)
    return n


def _static_attr(obj, name: str):
    if inspect.getattr_static(obj, name, _MISSING) is _MISSING:
        return _MISSING
    try:
        return getattr(obj, name, _MISSING)
    except Exception:  # noqa: BLE001
        return _MISSING


def _leaf_engines(*targets) -> list:
    """Expand ReplicaEngine / SplitEngine wrappers into their underlying leaf engines without invoking __getattr__."""
    leaves: list = []
    seen: set[int] = set()

    def walk(obj) -> None:
        if obj is None or id(obj) in seen:
            return
        seen.add(id(obj))
        composite = False
        children: list = []
        engines = _static_attr(obj, "engines")
        if isinstance(engines, (list, tuple)):
            composite = True
            children.extend(e for e in engines if e is not None)
        for attr in ("prefill", "decode"):
            child = _static_attr(obj, attr)
            if child is not _MISSING and child is not None:
                composite = True
                children.append(child)
        if composite:
            for child in children:
                walk(child)
        else:
            leaves.append(obj)

    for target in targets:
        walk(target)
    return leaves


def engine_processes(*targets) -> list:
    """Distinct subprocess handles held by `targets` (including ReplicaEngine / SplitEngine sub-engines)."""
    procs: list = []
    seen: set[int] = set()
    for leaf in _leaf_engines(*targets):
        proc = _static_attr(leaf, "proc")
        if proc is _MISSING or proc is None or id(proc) in seen:
            continue
        seen.add(id(proc))
        procs.append(proc)
    return procs


def _resolve_path(path: str, cwd: str | None) -> str:
    if cwd and not os.path.isabs(path):
        return str(Path(cwd) / path)
    return path


def _args_from_spawn(spawn) -> tuple[list[str], str | None]:
    if not isinstance(spawn, (list, tuple)) or not spawn:
        return [], None
    if len(spawn) >= 2 and isinstance(spawn[1], (list, tuple)):
        args = [str(x) for x in spawn[1] if x is not None]
        cwd = os.fspath(spawn[2]) if len(spawn) >= 3 and isinstance(spawn[2], (str, os.PathLike)) and os.fspath(spawn[2]) else None
        return args, cwd
    if isinstance(spawn[0], (list, tuple)):
        return [str(x) for x in spawn[0] if x is not None], None
    return [], None


def _paths_from_args(args: list[str], cwd: str | None) -> list[str]:
    paths: list[str] = []
    i = 0
    n = len(args)
    while i < n:
        a = args[i]
        if a in MODEL_PATH_FLAGS:
            if i + 1 < n:
                val = args[i + 1]
                if val and (not val.startswith("--") or os.path.exists(_resolve_path(val, cwd))):
                    paths.append(_resolve_path(val, cwd))
                    i += 2
                    continue
            i += 1
            continue
        if "=" in a:
            flag, _, val = a.partition("=")
            if flag in MODEL_PATH_FLAGS and val:
                paths.append(_resolve_path(val, cwd))
        i += 1
    return paths


def _engine_paths(leaf) -> list[str]:
    spawn = _static_attr(leaf, "spawn")
    args, cwd = _args_from_spawn(None if spawn is _MISSING else spawn)
    paths = _paths_from_args(args, cwd)
    if paths:
        return paths
    model_path = _static_attr(leaf, "model_path")
    if model_path is not _MISSING and isinstance(model_path, (str, os.PathLike)):
        text = os.fspath(model_path)
        if text:
            return [_resolve_path(text, cwd)]
    return []


def drop_after_exit(engine, env=None, advise=None, extra=()) -> int:
    """Called once the engine has been closed.  0 when not opted in or any engine process still runs."""
    if not enabled(env):
        return 0
    extras = () if extra is None else tuple(extra)
    for proc in engine_processes(engine, *extras):
        poll = getattr(proc, "poll", None)
        if callable(poll):
            try:
                if poll() is None:
                    return 0
            except OSError:
                pass
    paths: list[str] = []
    for leaf in _leaf_engines(engine, *extras):
        paths.extend(_engine_paths(leaf))
    n = drop(paths, advise)
    print(f"[strata] STRATA_DROP_CACHE_ON_EXIT: released the page cache of {n} model files", flush=True)
    return n
