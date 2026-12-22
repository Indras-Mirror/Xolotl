"""The `grammar` key of an engine request: what the engine builds its constraint from.

Sent only for a request with tools or a JSON response format, and only when the server option is on or the request
sets strict: true on the schema or on a tool function. A JSON format with tools offered (tool_choice auto) holds the
answer to tool calls or the JSON value; a forced call keeps the tools grammar alone. A request whose thinking is off also
says "think": false (Service.run) for a model that thinks in blocks of its reply or whose dialect bans thinking in the
grammar: it answers at once and never opens a thinking block. Without any grammar a reply of blocks sends
{"kind": "text", "calls": <tools offered>, "think": false}."""
from __future__ import annotations

import json

from serve.frontend import tool_choice_of

REQUEST_KEY = "_grammar"        # in the request dict handed to the engine
GPROMPT_KEY = "_gprompt"        # token count of the original prompt when generated/forced tokens follow it

_MISSING = object()


def _strict(value) -> bool:
    """True when a tool list (any API shape, namespaces included) or a schema spec has strict: true."""
    if isinstance(value, dict):
        if value.get("strict") is True:
            return True
        fn = value.get("function")
        if fn is not None and _strict(fn):
            return True
        nested = value.get("tools")
        return nested is not None and _strict(nested)
    if isinstance(value, list):
        for v in value:
            if _strict(v):
                return True
    return False


def _as_function(tool: dict) -> dict:
    """A tool in the OpenAI function-object shape, opening non-strict parameters without mutating `tool`."""
    wrapped = tool.get("type") == "function" and isinstance((fn := tool.get("function")), dict)
    if not wrapped:
        fn = tool
    if not fn.get("strict"):
        params = fn.get("parameters", _MISSING)
        if params is _MISSING:
            fn = {**fn, "parameters": {"additionalProperties": True}}
            return {**tool, "function": fn} if wrapped else {"type": "function", "function": fn}
        if isinstance(params, dict) and "additionalProperties" not in params:
            fn = {**fn, "parameters": {**params, "additionalProperties": True}}
            return {**tool, "function": fn} if wrapped else {"type": "function", "function": fn}
    return tool if wrapped else {"type": "function", "function": fn}


def grammar_spec(enabled: bool, tools, tool_choice, raw_tools, response_format, parallel: bool = True) -> dict | None:
    """The `grammar` value for a request, or None. `tools`: the tools offered (None when there are none or
    tool_choice is none); `raw_tools`: the request's tools as received, for strict; `response_format`: the chat
    path's shape ({"type": "json_schema", "json_schema": {...}} or {"type": "json_object"}), None for text.
    A JSON format with tools under tool_choice auto: the answer is tool calls or the JSON value. `parallel` false
    (parallel_tool_calls: false) limits a reply to one call: the spec says "parallel": false."""
    answer = None
    kind = response_format.get("type") if isinstance(response_format, dict) else None
    if kind == "json_schema":
        spec = response_format.get("json_schema") or {}
        if enabled or spec.get("strict") is True:
            answer = {"kind": "json_schema", "schema": spec["schema"]}
    elif kind == "json_object" and enabled:
        answer = {"kind": "json_object"}
    if not tools:
        return answer
    kind_tc, forced_name = tool_choice_of(tool_choice)
    use_answer = bool(answer and kind_tc == "auto")
    if not use_answer and not enabled and not _strict(raw_tools):
        return None
    calls = [_as_function(t) for t in tools]
    if use_answer:
        return dict(answer, tools=calls, **({} if parallel else {"parallel": False}))
    tc = "auto" if tool_choice is None else tool_choice
    if kind_tc == "named" and isinstance(tool_choice, dict) and tool_choice.get("namespace"):
        tc = {"type": "function", "function": {"name": forced_name}}
    spec = {"kind": "tools", "tools": calls, "tool_choice": tc}
    return spec if parallel else dict(spec, parallel=False)


GBNF_MAX_GROUP_DEPTH = 100      # nested ( ... ) groups a request's own GBNF may hold; the engine parses them by recursion


def gbnf_group_depth(text: str) -> int:
    """The deepest nesting of ( ... ) groups in a GBNF text, read as the engine's parser reads it: a "string", a [class]
    and a <token> hold no groups (a backslash escapes the next character in the first two), and # starts a comment."""
    depth = deepest = 0
    i, n = 0, len(text)
    close = {'"': '"', "[": "]", "<": ">"}
    while i < n:
        c = text[i]
        if c == "#":
            while i < n and text[i] not in "\r\n":
                i += 1
            continue
        if c in close:
            end = close[c]
            i += 1
            while i < n and text[i] != end:
                i += 2 if text[i] == "\\" and c != "<" else 1
            i += 1
            continue
        if c == "(":
            depth += 1
            deepest = max(deepest, depth)
        elif c == ")" and depth:
            depth -= 1
        i += 1
    return deepest


def unenforced(enabled: bool, response_format) -> bool:
    """True when response_format asks for JSON output but the request would get no grammar key."""
    kind = response_format.get("type") if isinstance(response_format, dict) else None
    return kind in ("json_schema", "json_object") and grammar_spec(enabled, None, None, None, response_format) is None


def engine_key(spec: dict | None) -> str:
    """The engine protocol's ` grammar=<JSON>`: compact, ASCII, no space (the line is split at spaces)."""
    if not spec:
        return ""
    text = json.dumps(spec, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return " grammar=" + text.replace(" ", "\\u0020")


def gprompt_key(gprompt) -> str:
    """The engine protocol's ` gprompt=<N>` when generated or forced tokens already follow the prompt."""
    return f" gprompt={int(gprompt)}" if gprompt is not None and int(gprompt) > 0 else ""

