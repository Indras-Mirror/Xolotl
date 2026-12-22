"""docs/configuration/basalt_config.schema.json: the JSON Schema of a config file, written from the flag table.

It holds what the table knows: which keys each part of the file takes and the JSON type of each value. The server's
own checks of a value (a range, a file that must exist) and the engine's stay theirs. The keys are the documented
spelling: lower case, dashes, no leading dashes.
"""
from __future__ import annotations

import json

from serve.flag_table import facts

PATH = "docs/configuration/basalt_config.schema.json"
VERSION = 2   # the config file's "version" (serve/config.py CONFIG_VERSION)
SCALAR = {"type": ["string", "number"]}
# the server options whose config value has a form of its own (serve/config.py option_words)
OWN_FORMS = {
    "vision": {"type": ["string", "integer", "null"]},
    "vision-exe": {"type": "string"},
    "answer-room": {"type": ["string", "integer"]},
    "gpu": {"anyOf": [SCALAR, {"type": "array", "items": {"type": "number"}}]},
    "gpu-share": {"anyOf": [SCALAR, {"type": "array", "items": {"type": "number"}}]},
    "kv-pool": {"anyOf": [{"const": True}, {"type": ["string", "integer"]}]},
}


def described(schema: dict, entry: dict, entries: dict) -> dict:
    """`schema` with the entry's text: its docs row, else its help (a flag another entry documents has that one's)."""
    for name in ("doc", "help"):
        owner = entries.get(entry.get(name + "_in"), entry)
        text = owner.get(name)
        text = text.get("text") if isinstance(text, dict) else text
        if isinstance(text, str) and text:
            return {**schema, "description": " ".join(text.split())}
    return schema


def server_value(key: str, flag: dict) -> dict:
    if key in OWN_FORMS:
        return OWN_FORMS[key]
    if flag.get("action") in ("switch", "on-off"):
        return {"type": "boolean"}
    value = SCALAR
    if "choices" in flag and flag.get("type") != "lower":   # a choice read in any case is a string here
        value = {"enum": flag["choices"] + [int(c) for c in flag["choices"] if c.isdigit()]}   # 200 is "200"
    return {"anyOf": [value, {"type": "array", "items": value}]} if flag.get("action") == "append" else value


def engine_value(flag: dict) -> dict:
    """A switch is true or false; a value is a string or a number; several values are a list of that many; a list form
    is one value or a list of nonnegative integers."""
    if "value" not in flag:
        return {"type": "boolean"}
    if flag.get("form") == "two":
        return {"type": "array", "items": SCALAR, "minItems": 2, "maxItems": 2}
    if flag.get("form") == "optional":
        return {"type": ["boolean", "string", "number"]}
    if flag.get("form") == "list":   # one value, or a list the server joins with commas (serve/config.py engine_words)
        return {"anyOf": [SCALAR, {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 1}]}
    return {"enum": flag["choices"]} if flag.get("type") == "choice" else SCALAR


def schema(table: dict) -> dict:
    server, engine = table["server"], table["engine"]
    scopes: dict[str, dict] = {"server": {}, "entry": {}, "model-entry": {}}
    for key, entry in server.items():
        flag = facts(entry)
        scope = flag.get("scope", "server")
        if scope in scopes and not flag.get("hidden"):
            scopes[scope][key] = described(server_value(key, flag), entry, server)
    flags = {key: described(engine_value(facts(entry)), entry, engine) for key, entry in engine.items()
             if key not in server and key != "help" and not facts(entry).get("command")}
    parts = {"modelSettings": scopes["entry"], "engineFlags": flags}
    refs = [{"$ref": f"#/$defs/{name}"} for name in parts]
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "basalt_config.json",
        "description": "The config file of basalt serve. Written from data/flags.toml by tools/flags/gen.py: edit the table.",
        "type": "object",
        "required": ["models"],
        "additionalProperties": False,
        "properties": {
            "version": {"const": VERSION},
            "server": {"description": "What the whole server shares.", "type": "object", "additionalProperties": False,
                       "properties": scopes["server"]},
            "engine": {"description": "What applies to every model that takes it.", "type": "object", "allOf": refs,
                       "unevaluatedProperties": False},
            "models": {"description": "One entry per model; its settings win over engine's.", "type": "array", "minItems": 1,
                       "items": {"type": "object", "required": ["model"], "properties": scopes["model-entry"], "allOf": refs,
                                 "unevaluatedProperties": False}},
        },
        "$defs": {name: {"properties": properties} for name, properties in parts.items()},
    }


def has_properties(node) -> bool:
    return isinstance(node, dict) and ("properties" in node or any(has_properties(value) for value in node.values()))


def laid_out(node: dict, depth: int = 0) -> str:
    """The JSON text with a line per key, and a setting's own schema whole on its line."""
    pad = " " * depth
    rows = [f"{pad} {json.dumps(key)}: " + (laid_out(value, depth + 1) if key == "properties" or has_properties(value)
                                            else json.dumps(value, ensure_ascii=False)) for key, value in node.items()]
    return "{\n" + ",\n".join(rows) + "\n" + pad + "}"


def outputs(table: dict) -> dict[str, str]:
    return {PATH: laid_out(schema(table)) + "\n"}
