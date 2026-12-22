"""The flag table, data/flags.toml: every flag and config key of `basalt`, `basalt-bench` and the server, declared once.

The engine's parser rows and help, the server's argument parser and config checks, the config file's JSON schema and the
reference tables of the docs are written from it (tools/flags/gen.py) or read from it here at run time.
"""
from __future__ import annotations

import functools
import tomllib
from pathlib import Path

from serve import ROOT

PATH = ROOT / "data" / "flags.toml"
SECTIONS = ("engine", "server", "bench", "launcher")   # the programs, in the table's order


@functools.cache
def load(path: Path = PATH) -> dict:
    """{section: {key: entry}} in the file's order. An entry: `flag` (its facts), `help`, `help_in`, `doc`, `doc_in`."""
    with open(path, "rb") as f:
        return tomllib.load(f)


def spelling(key: str) -> str:
    """The flag as typed: `--max-new` for the key `max-new`; a short option's key is the option itself (`-t`)."""
    return key if key.startswith("-") else "--" + key


def facts(entry: dict) -> dict:
    """An entry's `flag` table; one without it is a switch every model takes."""
    return entry.get("flag", {})


def takes_value(entry: dict) -> bool:
    return "value" in facts(entry)


def help_blocks(key: str, entry: dict) -> list[dict]:
    """The entry's help as blocks {usage, text[, pad]}: a plain string is one block under `--key VALUE`."""
    text = entry.get("help")
    if text is None:
        return []
    if isinstance(text, str):
        value = facts(entry).get("value")
        return [{"usage": spelling(key) + (" " + value if value else ""), "text": text}]
    return text
