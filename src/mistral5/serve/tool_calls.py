"""Tool calls in model output: the call tags, tool_choice, parameter decoding and parse_tool_call."""
from __future__ import annotations

import functools
import json
import re
import uuid
from dataclasses import dataclass, field


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None


THINK_END = "</think>"
# How far back the quote of an escaped mention ("`\n</think>\n\n`") can sit from the tag.
THINK_QUOTE_WINDOW = 4
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"


PARAM_END = "</parameter>"
# Match the raw tool grammar when deciding whether a parameter close is literal.
_PARAM_GAP = " \t\r\n\v\f"
FUNC_END = "</function>"
PARAM_START = "<parameter="
FUNC_START = "<function="
_QUOTED_OPEN = re.compile(r"<function=[^<>\s]+>\s*(?:<parameter=|</function>)")
_DQUOTE = re.compile(r'(?<!\\)(?:\\\\)*"')        # a double quote behind an even run of backslashes
_QUOTE_OPENERS = (" ", "\t", "(", "[", "{", ":")      # a quote right after one of these opens a quotation
_APOSTROPHE = re.compile(r"(?<=\w)'(?=\w)")           # the apostrophe INSIDE a word ("it's", "don't")


def _tail(text: str, tag: str) -> str:
    """The end of `text` that may still be the start of `tag`: its last len(tag) - 1 characters."""
    return text[len(text) - len(tag) + 1:] if len(tag) > 1 else ""


def _full_close_end(text: str, at: int, close: str = CALL_END) -> int:
    """For the `</parameter>` at `at`: the index just past the `</function>` and `</tool_call>` (`close`) that follow
    it (whitespace between), or -1 when the three are not all there."""
    s = text[at + len(PARAM_END):].lstrip(_PARAM_GAP)
    if not s.startswith(FUNC_END):
        return -1
    s = s[len(FUNC_END):].lstrip()
    return len(text) - len(s) + len(close) if s.startswith(close) else -1


def _closes_again(rest: str, final: bool, close: str = CALL_END, opener: str = CALL_START) -> bool | None:
    """The output after a whole `</parameter></function></tool_call>`: True when it reaches another whole close
    before any `<tool_call>` opens. The first close was then text inside the value: a string that holds the three
    tags on their own lines, whose real end comes later. False for a real end (output that ends, prose that never
    closes, a next call that opens first); None while the output so far cannot tell."""
    if not rest.strip():
        return False if final else None
    opens = rest.find(opener)
    at = rest.find(PARAM_END)
    while at >= 0 and (opens < 0 or at < opens):
        if _full_close_end(rest, at, close) >= 0:
            return True
        at = rest.find(PARAM_END, at + 1)
    return False if final or opens >= 0 else None


def _param_end_info(text: str, final: bool = False, name: str | None = None, close: str = CALL_END,
                    opener: str = CALL_START) -> tuple[int, bool]:
    """Like param_end, also returning whether a -2 result can only resolve on a future tag (<tool_call>,
    </tool_call>, or </parameter>; `opener` and `close` as the text spells the call's tags) or final=True."""
    at = text.find(PARAM_END)
    fallback = -1
    while at >= 0:
        after = text[at + len(PARAM_END):].lstrip(_PARAM_GAP)
        candidate = -1
        wait_tags = False
        if after.startswith(PARAM_START):
            gt = after.find(">")
            if gt < 0:
                candidate = at if final else -2
            elif name is None or after[len(PARAM_START):gt].strip() != name:
                candidate = at
        elif after.startswith(FUNC_END):
            end = _full_close_end(text, at, close)
            if end >= 0:
                again = _closes_again(text[end:], final, close, opener)
                if again is None:
                    candidate = -2
                    wait_tags = True
                else:
                    candidate = -1 if again else at
            else:
                tail = after[len(FUNC_END):].lstrip()
                # the </tool_call> may still be arriving: what follows it decides
                candidate = -2 if not final and (not tail or close.startswith(tail)) else at
        elif not after or PARAM_START.startswith(after) or FUNC_END.startswith(after):
            candidate = at if final else -2
        if candidate != -1:
            if len(_QUOTED_OPEN.findall(text, 0, at)) <= text.count(FUNC_END, 0, at):
                return candidate, wait_tags
            if fallback < 0:
                fallback = at
        at = text.find(PARAM_END, at + 1)
    # An unclosed quoted function must not hide the enclosing call at end of output.
    if final:
        return fallback, False
    return (-2, True) if fallback >= 0 else (-1, False)


def param_end(text: str, final: bool = False, name: str | None = None) -> int:
    """Find a structural parameter close, keeping quoted calls, a reopened parameter and a quoted whole call close
    inside its value. -1: none yet; -2: candidate awaiting more output. `final` falls back to the plain structural
    close."""
    return _param_end_info(text, final=final, name=name)[0]


def call_end(text: str, final: bool = False) -> int:
    """Where a call body ends: the `</tool_call>` after its own `</function>` (found via param_end); -1: incomplete.
    A body not in the call format ends at the first `</tool_call>`."""
    s = text.lstrip()
    pos = len(text) - len(s)
    if not s.startswith("<function="):
        return text.find(CALL_END) if not "<function=".startswith(s) else -1
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith("<parameter="):
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            end = param_end(text[gt + 1:], final=final, name=text[pos:gt].split("=", 1)[1].strip())
            if end < 0:
                return -1
            pos = gt + 1 + end + len(PARAM_END)
        elif s.startswith(FUNC_END):
            rest = text[pos + len(FUNC_END):]
            s = rest.lstrip()
            if s.startswith(CALL_END):
                return pos + len(FUNC_END) + len(rest) - len(s)
            return -1 if CALL_END.startswith(s) else text.find(CALL_END, pos)
        elif not s or "<parameter=".startswith(s) or FUNC_END.startswith(s):
            return -1
        else:
            return text.find(CALL_END, pos)


def tool_choice_of(tool_choice) -> tuple[str, str | None]:
    """A client's `tool_choice` in any API's shape -> ("auto" | "none" | "required" | "named", name).
    OpenAI: "auto" / "none" / "required", {"type": "function", "function": {"name": N}} or the flat
    {"type": "function", "name": N} (Responses, with an optional "namespace"); Anthropic: {"type": "auto" | "any" |
    "none"} and {"type": "tool", "name": N}.  A value it does not know is a ValueError."""
    if tool_choice is None:
        return "auto", None
    if isinstance(tool_choice, str):
        if tool_choice in ("auto", "none", "required"):
            return tool_choice, None
    elif isinstance(tool_choice, dict):
        kind = tool_choice.get("type")
        if kind in ("auto", "none"):
            return kind, None
        if kind in ("any", "required"):
            return "required", None
        if kind in ("function", "tool", "custom"):
            fn = tool_choice.get("function")
            name = (fn.get("name") if isinstance(fn, dict) else None) or tool_choice.get("name")
            if isinstance(name, str) and name:
                space = tool_choice.get("namespace")
                return "named", f"{space}.{name}" if isinstance(space, str) and space else name
            raise ValueError("tool_choice: a named choice needs the tool's name")
    raise ValueError(f"tool_choice: unsupported value {json.dumps(tool_choice)[:120]}; use auto, none, required "
                     "(Anthropic: any) or a named tool")


def forced_call(tool_choice, tools: list[dict] | None, opening=None) -> tuple[list[dict] | None, str | None]:
    """`tool_choice` -> (the tools to offer, the text that opens the call the reply must make or None).
    "none" offers no tools.  There is no grammar: the server writes the opening itself, so the model can only go on
    with a call.  "required" / Anthropic "any": any tool (the only one is named); a named tool: that one.  A forced
    choice with no tools, or naming a tool the request lacks, is a ValueError."""
    kind, name = tool_choice_of(tool_choice)
    if kind == "none":
        return None, None
    if kind in ("auto", "none"):
        return tools, None
    names = [t.get("name") for t in tools or []]
    if kind == "required":
        if not names:
            raise ValueError("tool_choice: required needs at least one tool in the request")
        if len(names) == 1:
            name = names[0]
    elif name not in names:
        raise ValueError(f"tool_choice: the request has no tool named {name!r}")
    if opening is not None:
        return tools, opening(name)
    return tools, CALL_START + (f"\n<function={name}>\n" if name else "\n")


def _is_string_choice_union(schema: dict) -> bool:
    """Match schema.cpp's finite string choices that can be written as raw tool text."""
    forms = schema.keys() & {"oneOf", "anyOf"}
    if len(forms) != 1 or schema.keys() - {"oneOf", "anyOf", "title", "description"}:
        return False
    form = next(iter(forms))
    branches = schema[form]
    if not isinstance(branches, list) or not branches:
        return False
    seen = set()
    for branch in branches:
        if (not isinstance(branch, dict) or branch.keys() - {"type", "enum", "const", "title", "description"}
                or branch.get("type", "string") != "string" or ("enum" in branch) == ("const" in branch)):
            return False
        values = branch["enum"] if "enum" in branch else [branch["const"]]
        if not isinstance(values, list) or not values:
            return False
        for value in values:
            if (not isinstance(value, str) or not value or any(ord(c) < 32 or c in "\x7f<" for c in value)
                    or (form == "oneOf" and value in seen)):
                return False
            seen.add(value)
    return True


def _is_bare_type_union(schema: dict) -> tuple[bool, bool]:
    """Match schema.cpp's bare_type_union(): a oneOf/anyOf union whose branches carry only type/title/description
    and include "string", returning (True, null) like the type list it spells."""
    forms = schema.keys() & {"oneOf", "anyOf"}
    if len(forms) != 1 or any(k in schema for k in ("type", "enum", "const", "properties", "items", "allOf")):
        return False, False
    branches = schema[next(iter(forms))]
    if not isinstance(branches, list) or not branches:
        return False, False
    text = null = False
    for b in branches:
        if not isinstance(b, dict) or (b.keys() - {"type", "title", "description"}):
            return False, False
        bt = b.get("type")
        if isinstance(bt, str):
            types = [bt]
        elif isinstance(bt, list) and bt and all(isinstance(x, str) for x in bt):
            types = bt
        else:
            return False, False
        text = text or "string" in types
        null = null or "null" in types
    return (True, null) if text else (False, False)


def _text_kinds(schema) -> tuple[bool, bool]:
    """(text, null) for a parameter schema: whether the grammar lets the model write it as raw text (an all-string
    enum, finite string choices, type "string", a type list naming "string", or a union of plain strings and null),
    and whether null is one of its types."""
    if not isinstance(schema, dict):
        return False, False
    enum = schema.get("enum")
    if isinstance(enum, list) and enum:
        return all(isinstance(v, str) for v in enum), False
    t = schema.get("type")
    if isinstance(t, str):
        return t == "string", t == "null"
    if isinstance(t, list):
        return "string" in t, "null" in t
    if t is not None or any(k in schema for k in ("enum", "const", "properties", "items")):
        return False, False
    if _is_string_choice_union(schema):
        return True, False
    bare_text, bare_null = _is_bare_type_union(schema)
    if bare_text:
        return True, bare_null
    union = [schema[k] for k in ("anyOf", "oneOf", "allOf") if isinstance(schema.get(k), list)]
    if len(union) != 1 or not union[0] or ("allOf" in schema and len(union[0]) != 1):
        return False, False
    text = null = False
    for b in union[0]:
        bt = b.get("type") if isinstance(b, dict) else None
        types = bt if isinstance(bt, list) else [bt]
        if (not types or any(x not in ("string", "null") for x in types)
                or any(k in b for k in ("enum", "const", "anyOf", "oneOf", "allOf", "properties", "items", "$ref"))):
            return False, False
        text = text or "string" in types
        null = null or "null" in types
    return text, null


def _decode_param(value: str, schema) -> object:
    """A parameter's raw text as its declared value: kept as text when the schema allows a string (`null` is None only
    where null is a type), else JSON-decoded when it parses (text when it does not)."""
    text, null = _text_kinds(schema)
    if text:
        return None if null and value.strip() == "null" else value
    try:
        decoded = json.loads(value)
    except ValueError:
        return value
    if _string_object_union(schema) and not isinstance(decoded, (dict, str)):
        # Only a JSON object or quoted string has a typed interpretation in this mixed form.
        return value
    return decoded


def _starts_json_object(value: str) -> bool:
    """Whether a parameter value begins a JSON object (`{` followed by `"` or `}`, whitespace aside)."""
    s = value.lstrip(" \t\r\n")
    return s.startswith("{") and s[1:].lstrip(" \t\r\n")[:1] in ('"', "}")


def _may_reopen(schema, value: str) -> bool:
    """Text may contain a repeated parameter tag; a JSON object may not."""
    return (schema is None or _text_kinds(schema)[0]
            or _string_object_union(schema) and not _starts_json_object(value))


def _deref(root: dict, schema):
    """Follows local $ref links ("#/a/b") to the schema they name; None if one does not resolve."""
    for _ in range(32):
        ref = schema.get("$ref") if isinstance(schema, dict) else None
        if not isinstance(ref, str):
            return schema
        if not ref.startswith("#/"):
            return None
        cur = root
        for part in ref[2:].split("/"):
            if isinstance(cur, dict):
                cur = cur.get(part.replace("~1", "/").replace("~0", "~"))
            elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
                cur = cur[int(part)]
            else:
                return None
        schema = cur
    return schema


def _object_text_types(root, schema, depth=0):
    """Resolve refs in a string-or-object union and collect its leaf types; empty for an ambiguous branch."""
    schema = _deref(root, schema)
    if not isinstance(schema, dict) or depth > 16:
        return schema, set()
    t = schema.get("type")
    if t == "object":
        return schema, {"object"}
    structural = ("enum", "const", "anyOf", "oneOf", "allOf", "properties", "items")
    if t == "string" and not any(k in schema for k in structural):
        return schema, {"string"}
    if (isinstance(t, list) and "string" in t and all(v in ("string", "object") for v in t)
            and not any(k in schema for k in ("enum", "const", "anyOf", "oneOf", "allOf"))):
        return schema, set(t)
    if t is not None or any(k in schema for k in ("enum", "const", "properties", "items")):
        return schema, set()
    for k in ("oneOf", "anyOf", "allOf"):
        branches = schema.get(k)
        if not isinstance(branches, list) or not branches or (k == "allOf" and len(branches) != 1):
            continue
        found = [_object_text_types(root, b, depth + 1) for b in branches]
        if all(types for _, types in found):
            return dict(schema, **{k: [b for b, _ in found]}), set().union(*(types for _, types in found))
        return schema, set()
    return schema, set()


def _string_object_union(schema) -> bool:
    _, types = _object_text_types({}, schema)
    return types == {"string", "object"} and not _text_kinds(schema)[0]


def _resolve_mixed_parameter(root, schema):
    """Resolve nested refs for mixed-parameter decoding, retaining the union's structure."""
    mixed, types = _object_text_types(root, schema)
    if types == {"string", "object"} and not _text_kinds(mixed)[0]:
        return mixed
    return schema


def _union_variants(root: dict, schema, out: list, depth: int = 0) -> None:
    """The object variants of a oneOf/anyOf union, nested unions flattened."""
    schema = _deref(root, schema)
    if not isinstance(schema, dict) or depth > 8:
        return
    unions = [schema[k] for k in ("oneOf", "anyOf") if isinstance(schema.get(k), list)]
    for alts in unions:
        for alt in alts:
            _union_variants(root, alt, out, depth + 1)
    if not unions and isinstance(schema.get("properties"), dict):
        out.append(schema)


def _tool_properties(tool: dict | None) -> dict:
    """A tool's parameter schemas by name. Parameters sent as a union ({"properties": {}, "oneOf": [...]}) take the
    properties of every variant, string enums united, as the tool-call grammar does."""
    params = (tool or {}).get("parameters") or {}
    if not isinstance(params, dict):
        return {}
    props = params.get("properties")
    if isinstance(props, dict) and props:
        return {k: _resolve_mixed_parameter(params, v) for k, v in props.items()}
    if props is not None and not isinstance(props, dict):
        return {}
    variants = []
    for k in ("oneOf", "anyOf"):
        for alt in params.get(k) if isinstance(params.get(k), list) else []:
            _union_variants(params, alt, variants)
    merged = {}
    for v in variants:
        for name, prop in v["properties"].items():
            value = _deref(params, prop)
            value = value if value is not None else {}
            cur = merged.get(name)
            if cur is None:
                merged[name] = value
            elif cur == value:
                continue
            elif all(isinstance(s, dict) and isinstance(s.get("enum"), list)
                     and all(isinstance(e, str) for e in s["enum"]) for s in (cur, value)):
                merged[name] = dict(cur, enum=cur["enum"] + [e for e in value["enum"] if e not in cur["enum"]])
            elif isinstance(cur, dict) and list(cur) == ["anyOf"]:
                merged[name] = {"anyOf": cur["anyOf"] + ([value] if value not in cur["anyOf"] else [])}
            else:
                merged[name] = {"anyOf": [cur, value]}
    return {k: _resolve_mixed_parameter(params, v) for k, v in merged.items()}


def parse_tool_call(body: str, schema: dict | None = None) -> ToolCall:
    """`<function=NAME>...</function>` -> ToolCall. Values are JSON-decoded when the schema says non-string
    (without a schema: when they parse as JSON objects, arrays, numbers or booleans)."""
    body = body.strip()
    if not body.startswith("<function=") or ">" not in body:
        raise ValueError("malformed tool call: " + body[:80])
    name = body[len("<function="):body.index(">")]
    rest = body[body.index(">") + 1:]
    props = _tool_properties(schema)
    args = {}
    while "<parameter=" in rest:
        rest = rest[rest.index("<parameter=") + len("<parameter="):]
        pname = rest[:rest.index(">")]
        rest = rest[rest.index(">") + 1:]
        prop = props.get(pname)
        keep_reopen = _may_reopen(prop, rest)
        # the body stops before its </tool_call>: put it back, so a quoted whole close inside a value is told from
        # the real one the same way as in the output; non-string schema types cannot contain a reopened tag, so a
        # repeated <parameter=X> ends the first one instead of merging them into a string (#523)
        end = param_end(rest + "\n" + CALL_END, final=True, name=pname.strip() if keep_reopen else None)
        end = end if end < len(rest) else -1
        value = rest[:end] if end >= 0 else rest
        rest = rest[end + len(PARAM_END):] if end >= 0 else ""
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        args[pname] = _decode_param(value, props.get(pname))
    return ToolCall(name=name, arguments=args)


@functools.lru_cache(maxsize=64)
def _hold_prefixes(tags: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Proper non-empty prefixes of `tags`, grouped by their last character and ordered longest first."""
    buckets: dict[str, set[str]] = {}
    for tag in tags:
        for n in range(1, len(tag)):
            p = tag[:n]
            buckets.setdefault(p[-1], set()).add(p)
    return {ch: tuple(sorted(ps, key=len, reverse=True)) for ch, ps in buckets.items()}


def hold_back(text: str, tags: tuple[str, ...]) -> int:
    """Length of the longest suffix of `text` that is a proper prefix of one of `tags`: what a streaming parser holds
    back until it knows whether a tag follows."""
    if not text or not tags:
        return 0
    if not isinstance(tags, tuple):
        tags = tuple(tags)
    prefixes = _hold_prefixes(tags).get(text[-1])
    if prefixes is None:
        return 0
    for p in prefixes:
        if text.endswith(p):
            return len(p)
    return 0
