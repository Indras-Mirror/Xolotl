"""Checks a --config file without starting the server: every setting the server would refuse, as its message and the place in
the file it is about.

    python -m serve.config_check FILE [--engine-bin BINARY] [--json]

The file is read by the server's own reader (serve/config.py), so what this accepts is what `xolotl serve --config` accepts,
apart from what only a start finds out (the model files, the port, the GPUs). With --engine-bin the engine flags under
"engine" and in the model entries are checked against the flags that binary lists. Exit code 0 when the file is fine, 1 when
it has errors, 2 when this module was not asked a question it can answer.

--json writes {"file": PATH, "ok": BOOL, "errors": [{"path": "server.port" | null, "message": TEXT}]} to standard output;
without it each error is one line `FILE: PATH: MESSAGE` on standard error.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

from serve.config import (build_parser, check_engine_flags, check_engine_values, engine_flags_of, engine_groups,
                          load_config_file, model_settings)

# a message that starts with the setting it is about: server.port, engine.kv, models[1].gpu, models[0]
# or an option the command-line parser refused: argument --port: invalid int value: 'abc'
WHERE = re.compile(r"((?:server|engine|models\[\d+\])(?:\.[^\s:]+)?): |argument (--[\w-]+): ")


def problems(path: str, engine_bin: str | None = None) -> list[dict]:
    """The errors of the config file at `path`, each {"path", "message"}; empty when it is fine."""
    messages: list[str] = []
    ap = build_parser()

    def error(message: str) -> None:        # argparse's own exit becomes a message
        raise ValueError(message)
    ap.error = error                        # type: ignore[method-assign]
    try:
        cfg = load_config_file(path, ap, messages)
        if not messages:
            try:
                model_settings(ap, ["--config", path])  # the values, as the command-line parser reads them
            except ValueError as e:
                messages.append(str(e))
        known = engine_flags_of(engine_bin) if engine_bin else None
        # the "engine" flags are the same in every entry: say each unknown one once
        shared = list(dict.fromkeys(tuple(g) for entry in cfg.models for g in engine_groups(entry.shared_words)))
        own = [(f"models[{i}]", g) for i, entry in enumerate(cfg.models) for g in engine_groups(entry.own_words)]
        for where, group in [("engine", list(g)) for g in shared] + own:
            try:
                check_engine_flags(group, known, where)
                check_engine_values(group, where)
            except ValueError as e:
                messages.append(str(e))
    except ValueError as e:
        messages.append(str(e))
    out = []
    for text in dict.fromkeys(messages):
        m = WHERE.match(text)
        out.append({"path": (m[1] or m[2]) if m else None, "message": text[m.end():] if m else text})
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m serve.config_check", description=__doc__.split("\n")[0])
    ap.add_argument("file")
    ap.add_argument("--engine-bin")
    ap.add_argument("--json", action="store_true")
    try:
        a = ap.parse_args(argv)
    except SystemExit:
        return 2
    errors = problems(a.file, a.engine_bin)
    if a.json:
        print(json.dumps({"file": a.file, "ok": not errors, "errors": errors}, indent=2))
    else:
        for e in errors:
            print(f"{a.file}: {e['path'] + ': ' if e['path'] else ''}{e['message']}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
