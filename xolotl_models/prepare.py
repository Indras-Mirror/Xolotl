"""One-time preparation steps that turn downloaded files into what an engine reads (Xolotl installer).

A catalog model (or one of its extras) may carry a "prepare" list.  Each step builds one artefact from files already on
disk, once:

    {"id": "pack", "creates": "{dir}/pack/tokenizer", "why": "...", "cmd": ["{python}", "{src}/tools/iq_pack.py", ...]}

Placeholders: {dir} = the model's files folder, {src} = this Xolotl checkout, {python} = the running interpreter,
{model_file} = the variant's main file.  A step whose "creates" path exists is skipped, so `ensure` is cheap to call on
every launch: it is what makes an install that predates a new step (or an extra switched on later) right itself at the
next start instead of handing the engine a missing file.

    pending(model, variant, files_dir, extras_on_ids)            -> [step, ...] still to run
    ensure(model, variant, files_dir, extras_on_ids, say=print)  -> runs them in order; raises PrepareError on failure
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import engines


class PrepareError(RuntimeError):
    pass


def _render(value: str, ctx: dict[str, str]) -> str:
    for k, v in ctx.items():
        value = value.replace("{" + k + "}", v)
    return value


def _ctx(variant: dict, files_dir: str | os.PathLike, src_dir: str | os.PathLike | None = None) -> dict[str, str]:
    return {"dir": str(files_dir).rstrip("/\\"), "src": str(src_dir or engines.default_src_dir()),
            "python": sys.executable, "model_file": str(variant.get("model_file") or "")}


def steps_for(model: dict, extras_on_ids) -> list[dict]:
    """The model's own steps, then those of every extra that is on (in catalog order)."""
    on = set(extras_on_ids or ())
    out = list(model.get("prepare") or [])
    for e in model.get("extras") or []:
        if e["id"] in on:
            out += list(e.get("prepare") or [])
    return out


def pending(model: dict, variant: dict, files_dir, extras_on_ids, src_dir=None) -> list[dict]:
    ctx = _ctx(variant, files_dir, src_dir)
    todo = []
    for st in steps_for(model, extras_on_ids):
        creates = _render(st["creates"], ctx)
        if not os.path.exists(creates):
            todo.append({**st, "creates": creates, "cmd": [_render(c, ctx) for c in st["cmd"]],
                         "env": {k: _render(v, ctx) for k, v in (st.get("env") or {}).items()}})
    return todo


def ensure(model: dict, variant: dict, files_dir, extras_on_ids, say=print, src_dir=None, runner=None) -> int:
    """Run every pending step.  Returns how many ran.  `runner(cmd, env)` is for tests (default: subprocess)."""
    todo = pending(model, variant, files_dir, extras_on_ids, src_dir)
    for i, st in enumerate(todo, 1):
        say(f"preparing [{i}/{len(todo)}] {st['id']}: {st.get('why', '')}".rstrip(": "))
        env = dict(os.environ)
        env.update(st["env"])
        src = str(src_dir or engines.default_src_dir())
        env["PYTHONPATH"] = os.pathsep.join(p for p in (os.path.join(src, "tools"), src, env.get("PYTHONPATH")) if p)
        if runner is not None:
            rc = runner(st["cmd"], env)
        else:
            rc = subprocess.call(st["cmd"], env=env, cwd=src)
        if rc != 0 or not os.path.exists(st["creates"]):
            # a half-written directory/file must not look finished at the next start
            p = Path(st["creates"])
            if rc != 0 and p.exists():
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
            raise PrepareError(f"{st['id']} failed (exit {rc}): {' '.join(st['cmd'])}")
    return len(todo)
