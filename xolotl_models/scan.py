"""Find catalog model files that are already on this PC (Xolotl installer).

People often have a model before they have the installer: downloaded by hand, by an older wrapper, by `hf download`
(Hugging Face cache) or by another app.  `find_existing` looks for each catalog variant's main file by name and size in
the usual places plus the top levels of every local drive, within a time budget, so setup can reuse the copy instead of
downloading tens of GB again.

    find_existing(catalog, budget_s=20) -> [{"model", "variant", "path", "dir", "size_gb"}, ...]
    find_for(model, variant, hits) -> the best hit for one variant (or None)
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from . import hw

_SKIP_DIRS = {"windows", "program files", "program files (x86)", "programdata", "$recycle.bin", "system volume information",
              "proc", "sys", "dev", "run", "snap", "boot", "usr", "lib", "lib64", "bin", "sbin", "etc", "var", "tmp",
              "node_modules", ".git", "__pycache__", "site-packages", "appdata\\local\\temp", "recovery", "msocache"}


def _wanted(catalog: dict) -> dict[str, list[tuple[dict, dict]]]:
    """main-file name (lower case) -> [(model, variant)] for every downloadable variant."""
    out: dict[str, list[tuple[dict, dict]]] = {}
    for m in catalog.get("models") or []:
        for v in m.get("variants") or []:
            f = v.get("model_file")
            if f:
                out.setdefault(os.path.basename(f).lower(), []).append((m, v))
    return out


def _roots() -> list[tuple[Path, int]]:
    """(folder, max depth) to search: the known model folders deep, the drives shallow."""
    home = Path.home()
    deep = [home / "Downloads", home / "models", home / "Models", home / ".cache" / "huggingface" / "hub",
            home / ".cache" / "lm-studio" / "models", home / ".lmstudio" / "models", home / "AI",
            home / ".local" / "share" / "xolotl" / "models", home / "Documents"]
    if os.name == "nt":
        la = Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
        deep += [la / "Xolotl" / "models", la / "Strata", home / "AppData" / "Roaming" / "Strata"]
    roots = [(p, 6) for p in deep if p.is_dir()]
    for d in hw.drives():
        roots.append((Path(d["root"]), 4))
    return roots


def _model_dir(path: str, model_file: str, real_dir: str) -> Path | None:
    folder = Path(path).parent
    levels = len(Path(model_file).parent.parts)
    if not levels:
        return folder
    # Prefer the catalog layout. Keep the current directory for a shortcut beside a linked subfolder.
    roots = [folder]
    if levels <= len(folder.parents):
        roots.insert(0, folder.parents[levels - 1])
        # A search root can be a symlink. seen_dirs will skip its target later.
        physical = Path(real_dir)
        if physical != folder and levels <= len(physical.parents):
            roots.append(physical.parents[levels - 1])
    for root in roots:
        try:
            if (root / model_file).samefile(path):
                return root
        except OSError:
            continue
    return None


def find_existing(catalog: dict, budget_s: float = 20.0, roots=None) -> list[dict]:
    wanted = _wanted(catalog)
    if not wanted:
        return []
    t_end = time.monotonic() + budget_s
    hits: list[dict] = []
    seen_files: set[str] = set()
    seen_dirs: set[str] = set()
    for root, depth in (roots if roots is not None else _roots()):
        stack = [(Path(root), 0)]
        while stack and time.monotonic() < t_end:
            d, lvl = stack.pop()
            try:
                key = os.path.realpath(d)
            except OSError:
                continue
            if key in seen_dirs:
                continue
            seen_dirs.add(key)
            try:
                with os.scandir(d) as it:
                    entries = list(it)
            except OSError:
                continue
            for e in entries:
                name = e.name.lower()
                try:
                    if e.is_dir(follow_symlinks=False):
                        if lvl < depth and name not in _SKIP_DIRS and not name.startswith("."):
                            stack.append((Path(e.path), lvl + 1))
                        elif lvl < depth and name in (".cache", ".lmstudio", ".local"):
                            stack.append((Path(e.path), lvl + 1))
                        continue
                    if name not in wanted:
                        continue
                    real = os.path.realpath(e.path)
                    if real in seen_files:
                        continue
                    size = os.stat(e.path).st_size        # follows HF-cache symlinks to the blob
                except OSError:
                    continue
                for m, v in wanted[name]:
                    # size_gb can include large companion files. Match the joined main file when its size is known.
                    if "model_file_bytes" in v:
                        if size != v["model_file_bytes"]:
                            continue
                    else:
                        want = float(v.get("size_gb") or 0)
                        if want and abs(size / 1e9 - want) > max(0.02 * want, 0.06):   # catalog sizes are rounded
                            continue
                    folder = _model_dir(e.path, v["model_file"], key)
                    if folder is None:
                        continue
                    seen_files.add(real)
                    hits.append({"model": m["id"], "variant": v["id"], "path": e.path, "dir": str(folder),
                                 "size_gb": round(size / 1e9, 2)})
    return hits


def find_for(model: dict, variant: dict, hits: list[dict]) -> dict | None:
    for h in hits:
        if h["model"] == model["id"] and h["variant"] == variant["id"]:
            return h
    return None
