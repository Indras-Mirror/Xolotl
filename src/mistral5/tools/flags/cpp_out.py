"""The C++ files written from the flag table: the engine's flag rows, its defaults and the programs' --help text."""
from __future__ import annotations

import hashlib
import json

from serve.flag_table import facts
from tools.flags.help_text import option_lines

HELP_COLUMN = 23   # where the text of `basalt --help` starts
BENCH_HELP_COLUMN = 21   # and of `basalt-bench --help`
KINDS = {None: "Switch", "string": "String", "int": "Int", "i64": "I64", "f64": "F64", "choice": "Choice",
         "custom": "Custom"}


def c_string(text: str) -> str:
    """`text` as a C string literal (the table is ASCII apart from what JSON escapes the same way)."""
    return json.dumps(text, ensure_ascii=True)


def identifier(key: str) -> str:
    return key.replace("-", "_")


def mask(names: list[str], models: list[str]) -> str:
    return f"0x{sum(1 << models.index(m) for m in names):x}"


def flag_rows(table: dict, models: list[str], stamp: str) -> str:
    """include/basalt/model/flag_table.inc: one BASALT_FLAG row per engine flag, by name."""
    out = [
        "// Written by tools/flags/gen.py from data/flags.toml: edit the table and run it again.",
        f"// table sha256 {stamp}",
        f"// models sha256 {hashlib.sha256(','.join(models).encode()).hexdigest()}",
        "//",
        "// BASALT_FLAG(id, name, kind, common, eq, models, min_models, min, choices, error, area)",
        "//   models      a bit per model, in the order of BASALT_BUILTIN_MODELS (cmake/models.cmake)",
        "//   common      every model takes it (models: the ones that do not); else models: the ones that take it",
        "//   eq          --name=VALUE is read too",
        "//   min_models  the models on which a value under `min` is raised to it",
        "//   choices     the values a Choice takes, `|` between them; error: the text of another value, under `area`",
        "// BASALT_FLAG_SHORT(short, id): a second spelling.  BASALT_FLAG_COMMAND(id, name): read before any model opens.",
    ]
    engine = table["engine"]
    for key in sorted(engine):
        flag = facts(engine[key])
        if flag.get("command"):
            out.append(f'BASALT_FLAG_COMMAND({identifier(key)}, "--{key}")')
            continue
        kind = KINDS[flag.get("type")] if flag.get("type") != "count" else {"i32": "CountI32", "mib": "CountMib"}[flag["limit"]]
        common = "models" not in flag
        accept = mask(flag.get("models", flag.get("except", [])), models)
        every = mask(models, models)
        clamp = every if "min" in flag and "min_models" not in flag else mask(flag.get("min_models", []), models)
        out.append(f'BASALT_FLAG({identifier(key)}, "--{key}", {kind}, {str(common).lower()}, {str(flag.get("eq", False)).lower()}, '
                   f'{accept}, {clamp}, {flag.get("min", 0)}, {c_string("|".join(flag.get("choices", [])))}, '
                   f'{c_string(flag.get("error", ""))}, {c_string(flag.get("area", "basalt"))})')
    for key in sorted(engine):
        if "short" in facts(engine[key]):
            out.append(f'BASALT_FLAG_SHORT({c_string(facts(engine[key])["short"])}, {identifier(key)})')
    return "\n".join(out) + "\n"


def engine_help(table: dict) -> str:
    """src/program/cli/flag_help.inc: the option lines of `basalt --help`, one string literal a line."""
    out = ["// Written by tools/flags/gen.py from data/flags.toml: edit the table and run it again."]
    out += [c_string(line + "\n") for line in option_lines(table["engine"], HELP_COLUMN)]
    return "\n".join(out) + "\n"


def default_type(flag: dict) -> str | None:
    """The C++ type of a flag's default: a number's follows the flag's type; text only for a `string` flag (a choice
    is stored as what it means, which tests/program/flag_table_test.py holds against the table)."""
    value, kind = flag["default"], flag.get("type")
    if isinstance(value, str):
        return "const char*" if kind == "string" else None
    if kind == "count":
        return {"i32": "int", "mib": "int64_t"}[flag["limit"]]
    return {"int": "int", "i64": "int64_t", "f64": "double"}.get(kind, "double" if isinstance(value, float) else "int")


def flag_defaults(table: dict) -> str:
    """include/basalt/model/flag_defaults.hpp: a constant per engine flag whose default the option structs hold."""
    out = [
        "// Written by tools/flags/gen.py from data/flags.toml: edit the table and run it again.",
        "#pragma once",
        "",
        "#include <cstdint>",
        "",
        "/// The default of each engine flag that states one, under the flag's name: what an option struct starts from.",
        "namespace basalt::model::flag_default {",
    ]
    for key, entry in table["engine"].items():
        flag = facts(entry)
        if "default" in flag and default_type(flag):
            value = flag["default"]
            text = c_string(value) if isinstance(value, str) else repr(float(value)) if default_type(flag) == "double" else str(value)
            out.append(f"inline constexpr {default_type(flag)} {identifier(key)} = {text};")
    out.append("}  // namespace basalt::model::flag_default")
    return "\n".join(out) + "\n"


def bench_help(table: dict) -> str:
    """src/program/bench_help.inc: the option lines of each part of `basalt-bench --help` as one string literal, which
    bench_options.cpp sets under the part's heading."""
    out = ["// Written by tools/flags/gen.py from data/flags.toml: edit the table and run it again."]
    bench = table["bench"]
    for part in dict.fromkeys(facts(entry)["section"] for entry in bench.values()):
        lines = option_lines(bench, BENCH_HELP_COLUMN, lambda key, entry: facts(entry)["section"] == part)
        out.append(f"#define BASALT_BENCH_HELP_{part.upper()} \\")
        out += [f"    {c_string(line + chr(10))}{' ' + chr(92) if n + 1 < len(lines) else ''}" for n, line in enumerate(lines)]
    return "\n".join(out) + "\n"
