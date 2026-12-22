"""What makes data/flags.toml a valid table: `problems()` names every entry that breaks a rule."""
from __future__ import annotations

import re
from pathlib import Path

from serve.flag_table import SECTIONS, facts, help_blocks, spelling

ROOT = Path(__file__).resolve().parents[2]
ENTRY_KEYS = {"flag", "help", "help_in", "doc", "doc_in"}
# the value kinds each program's parser converts; an entry without a value is a switch
TYPES = {
    "engine": {"string", "int", "i64", "f64", "count", "choice", "custom"},
    "bench": {"string", "int", "choice", "custom"},
    "launcher": {"string"},
    "server": {"int", "float", "lower", "sampling", "running-count", "kv-pool", "vision", "image-url-host", "budget",
               "answer-room", "cost", "video-tokens"},
}
FLAG_KEYS = {
    "engine": {"value", "form", "eq", "parts", "type", "choices", "limit", "min", "min_models", "default", "error", "area",
               "models", "except", "label", "short", "command"},
    "bench": {"value", "form", "eq", "type", "choices", "default", "error", "forward", "section"},
    "launcher": {"value", "eq", "type", "path", "forward"},
    "server": {"value", "type", "action", "const", "choices", "max", "default", "default_none", "scope", "path",
               "hidden", "forward"},
}
FORMS = {"optional", "two", "list"}
SCOPES = {"server", "entry", "model-entry", "command-line"}
ACTIONS = {"switch", "append", "on-off", "optional"}
DOC_KEYS = {"where", "binary", "type", "default", "text"}


def built_in_models(root: Path = ROOT) -> list[str]:
    """The models a build can contain, from cmake/models.cmake."""
    m = re.search(r"^set\(BASALT_BUILTIN_MODELS (.*)\)$", (root / "cmake/models.cmake").read_text(), re.M)
    return m.group(1).split() if m else []


def problems(table: dict, models: list[str]) -> list[str]:
    out: list[str] = []
    for section in table:
        if section not in SECTIONS:
            out.append(f"[{section}]: not a program ({', '.join(SECTIONS)})")
    for section in SECTIONS:
        entries = table.get(section, {})
        for key, entry in entries.items():
            where = f"[{section}.{key}]"
            if not re.fullmatch(r"-[a-zA-Z]|[a-z0-9][a-z0-9-]*", key):
                out.append(f"{where}: the key is the flag without its dashes, in lower case")
            for k in sorted(set(entry) - ENTRY_KEYS):
                out.append(f"{where}: unknown key {k}")
            flag = facts(entry)
            for k in sorted(set(flag) - FLAG_KEYS[section]):
                out.append(f"{where}: flag.{k} is not a fact of a {section} flag")
            kind = flag.get("type")
            if "value" in flag:
                if section != "server" and kind is None:
                    out.append(f"{where}: a flag with a value needs a type")
            elif kind is not None and section != "server":   # the server's value is its metavar; argparse needs none
                out.append(f"{where}: a switch has no type")
            if kind is not None and kind not in TYPES[section]:
                out.append(f"{where}: type {kind} is not one of {', '.join(sorted(TYPES[section]))}")
            if kind == "choice":
                if not flag.get("choices") or "error" not in flag:
                    out.append(f"{where}: a choice names its choices and the error text of another value")
                elif "default" in flag and flag["default"] not in flag["choices"] and flag["default"] != "":
                    out.append(f"{where}: the default {flag['default']!r} is not one of its choices")
            if kind == "count" and flag.get("limit") not in ("i32", "mib"):
                out.append(f"{where}: a count names its limit, i32 or mib")
            if "form" in flag and flag["form"] not in FORMS:
                out.append(f"{where}: form is {' or '.join(sorted(FORMS))}")
            if flag.get("form") == "two" and len(flag.get("parts", [])) != 2:
                out.append(f"{where}: a flag of two values names its parts")
            for k in ("models", "except", "min_models"):
                for m in flag.get(k, []):
                    if m not in models:
                        out.append(f"{where}: {k} names {m}, which cmake/models.cmake does not build")
            if "models" in flag and "except" in flag:
                out.append(f"{where}: models and except do not go together")
            if "scope" in flag and flag["scope"] not in SCOPES:
                out.append(f"{where}: scope is one of {', '.join(sorted(SCOPES))}")
            if "action" in flag and flag["action"] not in ACTIONS:
                out.append(f"{where}: action is one of {', '.join(sorted(ACTIONS))}")
            for block in help_blocks(key, entry):
                for name in re.findall(r"\{(\w+)\}", block["text"]):
                    if name in ("default", "min", "max") and name not in flag:
                        out.append(f"{where}: the help says {{{name}}} and the entry has none")
                if not block["usage"].startswith(spelling(key)):
                    out.append(f"{where}: the usage {block['usage']!r} does not start with {spelling(key)}")
            for k, text in (("help_in", "help"), ("doc_in", "doc")):
                if k in entry:
                    target = entries.get(entry[k])
                    if target is None or text not in target:
                        out.append(f"{where}: {k} names {entry[k]}, which has no {text}")
                    if text in entry:
                        out.append(f"{where}: {k} and {text} do not go together")
            doc = entry.get("doc", {})
            for k in sorted(set(doc) - DOC_KEYS):
                out.append(f"{where}: doc.{k} is not a cell of the docs tables")
    # a name two programs take is handed on to the engine's flag or is another option: the entry says which
    engine = table.get("engine", {})
    for section, target in (("server", "engine"), ("bench", "engine"), ("launcher", "server")):
        for key, entry in table.get(section, {}).items():
            if facts(entry).get("forward") and key not in table.get(target, {}):
                out.append(f"[{section}.{key}]: forward, and the {target} has no --{key}")
    return out
