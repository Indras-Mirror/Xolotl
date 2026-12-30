"""OpenAI's Responses API (POST /v1/responses), stateless, on the chat path.

A request becomes the chat path's template messages and tools; Service.run's events come back as Responses items and
typed SSE events.
  * Stateless: the client resends the whole conversation in `input` (`store: false`). Nothing is kept between
    requests, so a response id cannot be continued: `previous_response_id`, `conversation` and `background` are
    refused (400, `unsupported_parameter`), stored prompt templates too, and `GET /v1/responses/{id}` and the
    `/cancel` route are a 404 (`not_found`) naming the stateless contract. A `store: true` is not refused (OpenAI's
    SDKs send `store: false`; a client that asks is served the answer it wants and just cannot retrieve it later).
  * Leading `instructions`/`developer` messages merge into one system message so the cache prefix is stable.
  * Function, `namespace` and `custom` tools are supported; hosted tools are dropped except `tool_search`, which
    Codex serves itself (its calls leave as dedicated `tool_search_call` items); `additional_tools` items,
    the tool declarations Codex replays from a session's history, are skipped.
  * Replayed agent messages retain explicit input text as assistant history. Encrypted parts are unavailable.
  * Foreign compaction items leave one unavailable-context notice. Visible history is retained.
    If no readable conversation remains, the request is refused.
  * Thinking returns on exactly one channel. A request that asks for a summary (`reasoning.summary` `auto`,
    `concise` or `detailed`, as Codex sends) gets it on the summary channel (the `response.reasoning_summary_*`
    events and the item's `summary`), with no `content`: the raw thinking, not a compression of it (a local model
    has no summarizer). Any other request (no summary, `null` or `"none"`) gets it as `reasoning_text` (the
    `response.reasoning_text.*` events and the item's `content`) with an empty `summary`, as open-weight servers
    send it. An opaque `encrypted_content` (base64, not encrypted) rides along on request; one form of a replayed
    item is restored into the prompt (content, else our encrypted_content, else the summary), never two.
  * Event order: response.created, response.in_progress, output_item.added, deltas, done events,
    output_item.done, then response.completed / incomplete / failed.

Based on a contribution by CC-David-CC (item/event assembler, namespace tools, tool-result ordering).
"""
from __future__ import annotations

import base64
import copy
import json
import time
import uuid

from serve.api.logprobs import MAX_TOP as MAX_TOP_LOGPROBS, REQUEST_KEY as LOGPROBS_KEY
from serve.frontend import (IMAGE_PARTS, VIDEO_PARTS, Event, _parts_of, calls_as_written, effort_kwargs, place_late_system,
                            stable_tool_order)

ENCRYPTED_PREFIX = "xolotl.r1:"                   # our own reasoning replay strings; others' are ignored
COMPACTION_ITEMS = ("compaction", "context_compaction")
SUMMARY_LEVELS = ("auto", "concise", "detailed")  # reasoning.summary values that put the thinking on the summary channel
HOSTED_TOOLS = ("web_search", "web_search_preview", "file_search", "computer_use_preview", "computer_use",
                "code_interpreter", "image_generation", "local_shell", "mcp", "tool_search")


class ResponsesError(ValueError):
    """A request error in the Responses format: {"error": {"message", "type", "param", "code"}}."""

    def __init__(self, message, param=None, code=None, status=400, kind="invalid_request_error"):
        super().__init__(message)
        self.param, self.code, self.status, self.kind = param, code, status, kind

    def body(self):
        return error_body(str(self), self.kind, self.param, self.code)


def error_body(message, kind="invalid_request_error", param=None, code=None) -> dict:
    return {"error": {"message": message, "type": kind, "param": param, "code": code}}


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


# ------------------------------------------------------------------------------------------------ request -> chat
def _content(content, param):
    """A message's (or a tool output's) content -> the template's form: a string, or text and image parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ResponsesError("expected a string or an array of content parts", param)
    parts = []
    for j, part in enumerate(content):
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            raise ResponsesError("expected a content part object", f"{param}[{j}]")
        kind = part.get("type")
        if kind in ("input_text", "output_text", "text", "summary_text", "reasoning_text"):
            text = part.get("text")
            if text is not None and not isinstance(text, str):
                raise ResponsesError("text must be a string", f"{param}[{j}].text")
            parts.append({"type": "text", "text": text or ""})
        elif kind == "refusal":
            refusal = part.get("refusal")
            if refusal is not None and not isinstance(refusal, str):
                raise ResponsesError("refusal must be a string", f"{param}[{j}].refusal")
            parts.append({"type": "text", "text": refusal or ""})
        elif kind == "input_file":
            if not (part.get("file_data") or part.get("file_url")):
                field = "file_id" if part.get("file_id") else "file_data"
                raise ResponsesError("only files given as file_data (a data: URL with the file's bytes) or file_url "
                                     "are read; this server keeps no files", f"{param}[{j}].{field}",
                                     "unsupported_parameter")
            parts.append(part)
        elif kind in IMAGE_PARTS:
            img = part.get("image_url")
            ok = (isinstance(img, str) and bool(img)) or (
                isinstance(img, dict) and isinstance(img.get("url"), str) and bool(img["url"]))
            if not ok:
                print("[server] error: an image part has no image_url", flush=True)
                raise ResponsesError("only images given as image_url (a data: or http(s) URL) are supported; "
                                     "this server keeps no files", f"{param}[{j}]", "unsupported_parameter")
            parts.append({"type": "input_image", "image_url": img})
        elif kind in VIDEO_PARTS:
            if not isinstance(part.get("video_url"), str) or not part["video_url"]:
                raise ResponsesError("only videos given as video_url (a data: or http(s) URL) are supported; "
                                     "this server keeps no files", f"{param}[{j}]", "unsupported_parameter")
            parts.append({**{k: part[k] for k in ("fps", "max_frames") if k in part},
                          "type": "input_video", "video_url": part["video_url"]})
        else:
            raise ResponsesError(f"content parts of type {kind!r} are not supported (text, images, videos and files are)",
                                 f"{param}[{j}].type", "unsupported_parameter")
    return _parts_of(parts)


def _agent_history(item, param) -> str:
    """Keep explicit text in a replayed agent message without interpreting encrypted bytes."""
    content = item.get("content")
    if not isinstance(content, list):
        raise ResponsesError("agent message content must be an array", param + ".content")
    texts = []
    readable = False
    for j, part in enumerate(content):
        path = f"{param}.content[{j}]"
        if not isinstance(part, dict):
            raise ResponsesError("expected a content part object", path)
        kind = part.get("type")
        if kind == "encrypted_content":
            texts.append("[Encrypted part unavailable]")
        elif kind == "input_text":
            text = part.get("text")
            if not isinstance(text, str):
                raise ResponsesError("text must be a string", path + ".text")
            if text.strip():
                readable = True
                texts.append(text)
        else:
            raise ResponsesError(f"agent message content parts of type {kind!r} are not supported",
                                 path + ".type", "unsupported_parameter")
    return "[Inter-agent message]\n" + "\n".join(texts) if readable else ""


def _reasoning_text(item, param) -> str:
    """The thinking of a reasoning item: reasoning_text content, else our own encrypted_content, else a summary part."""
    content = item.get("content")
    if content is not None and not isinstance(content, list):
        raise ResponsesError("reasoning content must be an array", param + ".content")
    texts = []
    for j, p in enumerate(content or []):
        if isinstance(p, dict) and p.get("type") in ("reasoning_text", "text"):
            text = p.get("text")
            if text is not None and not isinstance(text, str):
                raise ResponsesError("reasoning text must be a string", f"{param}.content[{j}].text")
            texts.append(text or "")
    if texts:
        return "".join(texts)
    enc = item.get("encrypted_content")
    if isinstance(enc, str) and enc.startswith(ENCRYPTED_PREFIX):
        try:
            payload = json.loads(base64.b64decode(enc[len(ENCRYPTED_PREFIX):], validate=True).decode("utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
                raise ValueError("not a reasoning payload")
            return payload["text"]
        except (ValueError, KeyError, TypeError, UnicodeError):
            raise ResponsesError("this reasoning item's encrypted_content is damaged", param + ".encrypted_content",
                                 "invalid_encrypted_content") from None
    # A client that replays what it kept: summary parts carry the thinking when no content or encrypted_content does.
    summary = item.get("summary")
    if isinstance(summary, list):
        sums = [p.get("text") for p in summary if isinstance(p, dict) and p.get("type") == "summary_text"
                and isinstance(p.get("text"), str)]
        if sums:
            return "".join(sums)
    return ""


def _arguments(raw, param) -> dict:
    """A function_call's arguments as the mapping the template renders; non-object arguments are kept as text."""
    if isinstance(raw, dict):
        return raw
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if not isinstance(raw, str):
        raise ResponsesError("function_call arguments must be a JSON string", param)
    try:
        value = json.loads(raw)
    except ValueError:
        return {"arguments": raw}
    return value if isinstance(value, dict) else {"arguments": value}


def _search_arguments(raw) -> dict:
    """A tool_search call's arguments as the JSON object the client's router deserializes."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except ValueError:
            return {"query": raw}
        return value if isinstance(value, dict) else {"query": raw}
    return {"query": str(raw)} if raw is not None else {}


def _tool_output(item, param):
    out = item.get("output")
    if isinstance(out, dict):
        if out.get("type") in IMAGE_PARTS or out.get("type") == "input_file":
            return _content([out], param + ".output")
        return json.dumps(out, ensure_ascii=False)   # some clients send a JSON result as an object
    return out if isinstance(out, str) else _content(out, param + ".output")


def input_messages(req: dict, late_system: bool = False) -> list[dict]:
    """`instructions` + `input` -> the chat template's messages. `late_system`: as in frontend.openai_to_messages."""
    messages = []
    instructions = req.get("instructions")
    if instructions not in (None, ""):
        messages.append({"role": "system", "content": _content(instructions, "instructions")
                         if not isinstance(instructions, str) else instructions})
    items = req.get("input")
    if items is None:
        raise ResponsesError("input is required: a string or an array of input items", "input", "missing_required_parameter")
    if isinstance(items, str):
        items = [{"type": "message", "role": "user", "content": items}]
    if not isinstance(items, list):
        raise ResponsesError("input must be a string or an array of input items", "input")
    thinking = []                                    # reasoning waiting for the assistant turn it belongs to
    open_turn = None                                 # the assistant message the next function_call joins
    skipped_compaction = False
    skipped_agent_history = False

    def turn(content=""):
        nonlocal open_turn
        open_turn = {"role": "assistant", "content": content}
        if thinking:
            open_turn["reasoning_content"] = "".join(thinking)
            thinking.clear()
        messages.append(open_turn)
        return open_turn

    for i, item in enumerate(items):
        param = f"input[{i}]"
        if not isinstance(item, dict):
            raise ResponsesError("expected an input item object", param)
        kind = item.get("type") or ("message" if "role" in item else None)
        if kind == "message":
            role = item.get("role")
            if role not in ("user", "assistant", "system", "developer"):
                raise ResponsesError(f"unknown message role {role!r}", param + ".role")
            content = _content(item.get("content"), param + ".content")
            if role == "assistant":
                turn(content)
            else:
                open_turn = None
                thinking.clear()
                messages.append({"role": "system" if role == "developer" else role, "content": content})
        elif kind == "reasoning":
            text = _reasoning_text(item, param)
            if text:
                if open_turn is not None and (open_turn.get("tool_calls") or open_turn["content"]):
                    open_turn = None                 # thinking starts a new model turn
                thinking.append(text)
        elif kind in ("function_call", "custom_tool_call"):
            name = item.get("name")
            if not isinstance(name, str) or not name:
                raise ResponsesError("a function_call needs a name", param + ".name")
            ns = item.get("namespace")
            if ns is not None and not isinstance(ns, str):
                raise ResponsesError("namespace must be a string", param + ".namespace")
            if ns:
                name = f"{ns}.{name}"
            call_id = item.get("call_id")
            if call_id is not None and not isinstance(call_id, str):
                raise ResponsesError("call_id must be a string", param + ".call_id")
            if kind == "function_call":
                args = _arguments(item.get("arguments"), param + ".arguments")
            else:
                args = {"input": item.get("input") if isinstance(item.get("input"), str) else ""}
            target = open_turn if open_turn is not None and not thinking else turn()
            target.setdefault("tool_calls", []).append({"function": {"name": name, "arguments": args},
                                                        "_call_id": call_id})
        elif kind in ("function_call_output", "custom_tool_call_output"):
            call_id = item.get("call_id")
            if call_id is not None and not isinstance(call_id, str):
                raise ResponsesError("call_id must be a string", param + ".call_id")
            messages.append({"role": "tool", "content": _tool_output(item, param), "_call_id": call_id})
            open_turn = None
            thinking.clear()
        elif kind == "tool_search_call":
            # replayed history: the model's own tool_search call, which the client executed itself
            call_id = item.get("call_id")
            if call_id is not None and not isinstance(call_id, str):
                raise ResponsesError("call_id must be a string", param + ".call_id")
            args = item.get("arguments")
            if not isinstance(args, dict):
                args = _search_arguments(args)
            target = open_turn if open_turn is not None and not thinking else turn()
            target.setdefault("tool_calls", []).append({"function": {"name": "tool_search", "arguments": args},
                                                        "_call_id": call_id})
        elif kind == "tool_search_output":
            # the client's search result: the deferred tools it found, as this call's tool result
            call_id = item.get("call_id")
            if call_id is not None and not isinstance(call_id, str):
                raise ResponsesError("call_id must be a string", param + ".call_id")
            tools = item.get("tools")
            if isinstance(tools, list) and tools:
                content = json.dumps(tools, ensure_ascii=False)
            elif isinstance(tools, str):
                content = tools
            else:
                content = "No matching deferred tools were found."
            messages.append({"role": "tool", "content": content, "_call_id": call_id})
            open_turn = None
            thinking.clear()
        elif kind == "item_reference":
            raise ResponsesError("item references need stored responses, and this server keeps none: send the items "
                                 "themselves", param, "unsupported_parameter")
        elif kind == "additional_tools":
            continue                                # replayed tool declarations; the request's tools are the live set
        elif kind == "agent_message":
            content = _agent_history(item, param)
            open_turn = None
            thinking.clear()
            if content:
                messages.append({"role": "assistant", "content": content})
            else:
                skipped_agent_history = True
        elif kind in COMPACTION_ITEMS:
            skipped_compaction = True
            open_turn = None
            thinking.clear()
        else:
            raise ResponsesError(f"input items of type {kind!r} are not supported", param + ".type",
                                 "unsupported_parameter")
    if (skipped_compaction or skipped_agent_history) and not any(m["role"] != "system" and (m["content"] or m.get("tool_calls"))
                                      for m in messages):
        omitted = "compaction history" if skipped_compaction else "inter-agent history"
        raise ResponsesError(f"no conversation remains after skipping unreadable {omitted}; "
                             "resend readable history or send a new message", "input", "unsupported_parameter")
    _order_tool_results(messages)
    # leading system/developer messages merge into one system message; later ones stay in their place
    lead = 0
    while lead < len(messages) and messages[lead]["role"] == "system" and isinstance(messages[lead]["content"], str):
        lead += 1
    if skipped_compaction:
        # A single static notice cannot separate a tool call from its results or count as readable history.
        messages.insert(lead, {"role": "system", "content": "[Compacted context unavailable]"})
        lead += 1
    if lead > 1:
        messages[:lead] = [{"role": "system", "content": "\n\n".join(m["content"] for m in messages[:lead])}]
    return place_late_system(messages, late_system)


def _order_tool_results(messages):
    """Reorder each run of tool messages to match the preceding assistant turn's calls, then drop the private ids."""
    calls_as_written(messages)
    i = 0
    while i < len(messages):
        if messages[i]["role"] != "tool":
            i += 1
            continue
        j = i
        while j < len(messages) and messages[j]["role"] == "tool":
            j += 1
        prev = messages[i - 1] if i else {}
        order = [c.get("_call_id") for c in prev.get("tool_calls") or []]
        rank = {cid: k for k, cid in enumerate(order) if isinstance(cid, str) and cid}
        messages[i:j] = sorted(
            messages[i:j],
            key=lambda m: rank.get(m.get("_call_id"), len(order)) if isinstance(m.get("_call_id"), str) else len(order),
        )
        i = j
    for m in messages:
        m.pop("_call_id", None)
        for c in m.get("tool_calls") or []:
            c.pop("_call_id", None)


def request_tools(req: dict):
    """-> (template tools or None, {template name: (namespace, name, kind)}, names of hosted tools left out)."""
    tools, names, skipped = [], {}, []
    given = req.get("tools") or []
    if not isinstance(given, list):
        raise ResponsesError("tools must be an array", "tools")

    def add(tool, param, namespace=None, ns_description=""):
        kind = tool.get("type")
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            raise ResponsesError("a tool needs a name", param + ".name")
        flat = f"{namespace}.{name}" if namespace else name
        if names.get(flat) == (None, "tool_search", "tool_search"):
            raise ResponsesError("tool_search conflicts with a declared tool", param + ".name")
        description = tool.get("description")
        if description is not None and not isinstance(description, str):
            raise ResponsesError("tool description must be a string", param + ".description")
        description = description or ""
        if ns_description:
            description = ns_description + ("\n\n" + description if description else "")
        if kind == "function":
            params = tool.get("parameters")
            if params is not None and not isinstance(params, dict):
                raise ResponsesError(f'tool "{name}": "parameters" must be an object (its JSON schema)',
                                     param + ".parameters")
            if isinstance(params, dict) and params.get("properties") is not None and not isinstance(params["properties"], dict):
                raise ResponsesError(f'tool "{name}": "parameters.properties" must be an object',
                                     param + ".parameters.properties")
            params = params or {"type": "object", "properties": {}}
        else:                                        # custom: free-form text, maybe in a grammar the model reads
            fmt = tool.get("format") or {}
            if isinstance(fmt, dict) and fmt.get("type") == "grammar" and fmt.get("definition"):
                syntax = fmt.get("syntax", "")
                defn = fmt["definition"]
                if not isinstance(defn, str) or (syntax is not None and not isinstance(syntax, str)):
                    raise ResponsesError("custom tool grammar definition and syntax must be strings", param + ".format")
                description += f"\n\nThe input must follow this {syntax or ''} grammar:\n{defn}"
            params = {"type": "object", "properties": {"input": {"type": "string", "description": "the raw input"}},
                      "required": ["input"]}
        tools.append({"name": flat, "description": description, "parameters": params})
        names[flat] = (namespace, name, kind)

    for i, tool in enumerate(given):
        param = f"tools[{i}]"
        if not isinstance(tool, dict):
            raise ResponsesError("expected a tool object", param)
        kind = tool.get("type")
        if kind in ("function", "custom"):
            add(tool, param)
        elif kind == "namespace":
            ns_name = tool.get("name")
            if not isinstance(ns_name, str) or not ns_name:
                raise ResponsesError("a namespace needs a name", param + ".name")
            ns_desc = tool.get("description")
            if ns_desc is not None and not isinstance(ns_desc, str):
                raise ResponsesError("namespace description must be a string", param + ".description")
            ns_tools = tool.get("tools")
            if ns_tools is not None and not isinstance(ns_tools, list):
                raise ResponsesError("namespace tools must be an array", param + ".tools")
            for j, member in enumerate(ns_tools or []):
                if not isinstance(member, dict) or member.get("type", "function") not in ("function", "custom"):
                    raise ResponsesError("a namespace holds function tools", f"{param}.tools[{j}]")
                add({"type": "function", **member}, f"{param}.tools[{j}]", ns_name, ns_desc or "")
        elif kind == "tool_search":
            # Codex loads its deferred tool namespaces (goals, apps, MCP) through tool_search and
            # serves the call itself. The declaration goes to the model as a plain function tool,
            # but its calls must leave as dedicated tool_search_call items (execution "client"):
            # the client's tool_search handler rejects plain function_call items as an unsupported
            # payload, so a passthrough function_call would kill the turn.
            if tool.get("execution") not in (None, "client"):
                skipped.append(kind)
                continue
            if tool.get("name") not in (None, "tool_search"):
                raise ResponsesError("the hosted tool_search has a fixed name", param + ".name")
            if "tool_search" in names:
                raise ResponsesError("tool_search conflicts with a declared tool", param + ".name")
            params = tool.get("parameters")
            if not isinstance(params, dict):
                params = {"type": "object",
                          "properties": {"query": {"type": "string",
                                                   "description": "Search query for deferred tools."},
                                         "limit": {"type": "number",
                                                   "description": "Maximum number of tools to return."}},
                          "required": ["query"]}
            add({"type": "function", "name": "tool_search",
                 "description": tool.get("description")
                                or "Search the available deferred tools (apps, namespaces) by keyword",
                 "parameters": params}, param)
            names["tool_search"] = (None, "tool_search", "tool_search")
        elif kind in HOSTED_TOOLS or isinstance(kind, str):
            skipped.append(kind)                     # the model cannot run OpenAI's hosted tools: left out
        else:
            raise ResponsesError("a tool needs a type", param + ".type")
    # Codex defers tools until tool_search finds them, but the request's tools array stays the
    # live set: found tools are not re-advertised, and the engine can only call tools the template
    # advertises. Re-advertise what earlier tool_search_output items in the history found. A
    # namespaced tool keeps its namespace (advertised as the flat "ns.tool"): the client resolves a
    # call to ToolName{namespace, name}, so a flattened plain name misses the registration (the goal
    # tools live under the "goals" namespace) and is rejected as an unsupported call.
    input_items = req.get("input")
    if names.get("tool_search") == (None, "tool_search", "tool_search") and isinstance(input_items, list):
        def redeclare(entry, namespace=None, ns_description=""):
            if not isinstance(entry, dict):
                return
            if entry.get("type") == "namespace":
                ns, members = entry.get("name"), entry.get("tools")
                desc = entry.get("description")
                if namespace is None and isinstance(ns, str) and ns and isinstance(members, list):
                    for member in members:
                        redeclare(member, ns, desc if isinstance(desc, str) else "")
                return
            if entry.get("type") not in (None, "function"):
                return
            name = entry.get("name")
            if not isinstance(name, str) or not name:
                return
            flat = f"{namespace}.{name}" if namespace else name
            if flat in names:
                return
            params = entry.get("parameters")
            desc = entry.get("description")
            add({"type": "function", "name": name,
                 "description": desc if isinstance(desc, str) else "",
                 "parameters": params if isinstance(params, dict) else None},
                "input.tool_search_output.tools", namespace, ns_description)

        for item in input_items:
            if isinstance(item, dict) and item.get("type") == "tool_search_output":
                found = item.get("tools")
                if isinstance(found, list):
                    for entry in found:
                        redeclare(entry)
    choice = req.get("tool_choice")
    if choice == "none":
        return None, names, skipped
    return (stable_tool_order(tools, lambda t: t["name"]) if tools else None), names, skipped


def allowed_tool_choice(choice, tools, names):
    """Resolve a Responses allowlist against the tools this server can offer."""
    if not isinstance(choice, dict) or choice.get("type") != "allowed_tools":
        return tools, choice
    mode = choice.get("mode")
    if mode not in ("auto", "required"):
        raise ResponsesError("allowed_tools mode must be auto or required", "tool_choice.mode")
    entries = choice.get("tools")
    if not isinstance(entries, list) or not entries:
        raise ResponsesError("allowed_tools needs a non-empty list of tools", "tool_choice.tools")
    selected = set()
    for i, entry in enumerate(entries):
        param = f"tool_choice.tools[{i}]"
        if not isinstance(entry, dict):
            raise ResponsesError("expected a tool object", param)
        kind, name, namespace = entry.get("type"), entry.get("name"), entry.get("namespace")
        if kind not in ("function", "custom") or not isinstance(name, str) or not name:
            raise ResponsesError("expected a named function or custom tool", param)
        if namespace is not None and (not isinstance(namespace, str) or not namespace):
            raise ResponsesError("namespace must be a non-empty string", param + ".namespace")
        flat = f"{namespace}.{name}" if namespace else name
        if names.get(flat) != (namespace, name, kind):
            raise ResponsesError("the allowed tool must match a tool declared in this request", param)
        selected.add(flat)
    filtered = [tool for tool in tools or [] if tool["name"] in selected]
    if len(filtered) != len(selected):
        raise ResponsesError("allowed tool names must be unambiguous", "tool_choice.tools")
    return filtered, mode


def text_format(req: dict):
    """`text.format` -> the chat path's response_format (None: plain text)."""
    text = req.get("text")
    if text is None:
        return None
    if not isinstance(text, dict):
        raise ResponsesError("text must be an object", "text")
    fmt = text.get("format")
    if fmt is None:
        return None
    if not isinstance(fmt, dict):
        raise ResponsesError("text.format must be an object", "text.format")
    kind = fmt.get("type")
    if kind in (None, "text"):
        return None
    if kind == "json_object":
        return {"type": "json_object"}
    if kind == "json_schema":
        spec = {k: fmt[k] for k in ("name", "schema", "strict", "description") if k in fmt}
        return {"type": "json_schema", "json_schema": spec}
    raise ResponsesError("text.format.type must be text, json_object or json_schema", "text.format.type")


def check_request(req: dict) -> None:
    """What this stateless server cannot do, refused before anything runs."""
    if req.get("previous_response_id"):
        raise ResponsesError("this server keeps no responses (stateless): send the whole conversation in input "
                             "instead of previous_response_id", "previous_response_id", "unsupported_parameter")
    if req.get("conversation"):
        raise ResponsesError("this server keeps no conversations (stateless): send the whole conversation in input",
                             "conversation", "unsupported_parameter")
    if req.get("background"):
        raise ResponsesError("background responses are not supported: use stream or wait for the answer",
                             "background", "unsupported_parameter")
    if req.get("prompt"):
        raise ResponsesError("stored prompt templates are not supported: send instructions and input",
                             "prompt", "unsupported_parameter")
    n = req.get("max_output_tokens")
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < 1):
        raise ResponsesError("max_output_tokens must be a positive whole number", "max_output_tokens")
    reasoning = req.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, dict):
        raise ResponsesError("reasoning must be an object", "reasoning")
    summary = (reasoning or {}).get("summary")
    if summary is not None and summary not in (*SUMMARY_LEVELS, "none"):
        raise ResponsesError("reasoning.summary must be one of auto, concise, detailed or none", "reasoning.summary")


def requested_logprobs(req: dict) -> int | None:
    """The alternatives a response's output text carries (`top_logprobs`, 0..20) when `include` names
    message.output_text.logprobs, else None; a bad top_logprobs is refused."""
    top = req.get("top_logprobs")
    if top is not None and (isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= MAX_TOP_LOGPROBS):
        raise ResponsesError(f"top_logprobs must be a whole number from 0 to {MAX_TOP_LOGPROBS}", "top_logprobs")
    include = req.get("include") if isinstance(req.get("include"), list) else []
    return (top or 0) if "message.output_text.logprobs" in include else None


def template_kwargs(req: dict) -> dict:
    effort = (req.get("reasoning") or {}).get("effort")
    try:
        return effort_kwargs(effort)
    except ValueError as e:
        raise ResponsesError(str(e), "reasoning.effort") from None


# ------------------------------------------------------------------------------------------------ output
class Assembler:
    """Builds one response's output items and typed events from Service.run's events."""

    def __init__(self, req: dict, model: str, prompt_tokens: int, names: dict, encrypted: bool, rid: str | None = None):
        self.names, self.encrypted = names, encrypted
        self.prompt_tokens = prompt_tokens
        self.seq = 0
        self.item = None                             # the open output item
        self._chunks: list[str] = []                 # buffered text deltas for the open item
        self._call_idx: int | None = None            # index of the open call item in self.calls
        self.lps: list[dict] = []                    # the answer tokens' logprobs not yet in a delta
        # Xolotl's: a reasoning item's and each call item's tokens, on the item as `logprobs`
        self.want_lp = req.get(LOGPROBS_KEY) is not None
        self.lps_reasoning: list[dict] = []
        self.lps_tools: dict[int, list[dict]] = {}
        self.calls: list[dict] = []                  # the call items, in order: tool call i is calls[i]
        reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
        # The thinking rides one channel: the summary when the request asks for one (the raw thinking, not a
        # compression of it: a local model has no summarizer), else reasoning_text.
        self.summary_channel = reasoning.get("summary") in SUMMARY_LEVELS
        self.response = {
            "id": rid or new_id("resp"), "object": "response", "created_at": int(time.time()), "status": "in_progress",
            "background": False, "error": None, "incomplete_details": None,
            "instructions": req.get("instructions"), "max_output_tokens": req.get("max_output_tokens"),
            "model": model, "output": [], "parallel_tool_calls": req.get("parallel_tool_calls", True),
            "previous_response_id": None,
            "reasoning": {"effort": reasoning.get("effort"), "summary": reasoning.get("summary")},
            "store": False, "temperature": req.get("temperature"),
            "text": req.get("text") if isinstance(req.get("text"), dict) else {"format": {"type": "text"}},
            "tool_choice": req.get("tool_choice", "auto"), "tools": req.get("tools") or [],
            "top_p": req.get("top_p"), "top_logprobs": req.get("top_logprobs"), "truncation": "disabled", "usage": None, "user": None,
            "metadata": req.get("metadata") or {}}

    # --- events
    def event(self, kind, **data) -> dict:
        e = {"type": kind, "sequence_number": self.seq, **data}
        self.seq += 1
        return e

    def _flush_text(self) -> None:
        """Materialize buffered deltas into the open item before reading or closing it."""
        if not self._chunks or self.item is None:
            return
        chunk = "".join(self._chunks)
        self._chunks.clear()
        kind = self.item["type"]
        if kind in ("message", "reasoning"):
            part = self._thought(self.item) if kind == "reasoning" else self.item["content"][0]
            part["text"] = part["text"] + chunk if part["text"] else chunk
        elif kind == "function_call":
            self.item["arguments"] = self.item["arguments"] + chunk if self.item["arguments"] else chunk

    def _thought(self, item) -> dict:
        """The part of a reasoning item that carries its thinking: the summary part or the reasoning_text part."""
        return item["summary"][0] if self.summary_channel else item["content"][0]

    def _reasoning_delta(self, item_id, delta, **extra) -> dict:
        if self.summary_channel:
            return self.event("response.reasoning_summary_text.delta", item_id=item_id, output_index=self.index,
                              summary_index=0, delta=delta, **extra)
        return self.event("response.reasoning_text.delta", item_id=item_id, output_index=self.index,
                          content_index=0, delta=delta, **extra)

    def snapshot(self) -> dict:
        self._flush_text()
        return copy.deepcopy(self.response)

    def start(self) -> list[dict]:
        return [self.event("response.created", response=self.snapshot()),
                self.event("response.in_progress", response=self.snapshot())]

    def in_progress(self) -> dict:
        """A keep-alive event; SSE comments would not reset a client's idle timer."""
        return self.event("response.in_progress", response=self.snapshot())

    def _open(self, item) -> list[dict]:
        self.response["output"].append(item)
        self.item = item
        self._chunks.clear()
        self._call_idx = None
        if self.want_lp and item["type"] in ("reasoning", "function_call", "custom_tool_call", "tool_search_call"):
            item["logprobs"] = []
            if item["type"] != "reasoning":
                self._call_idx = len(self.calls)
                self.calls.append(item)
        out = [self.event("response.output_item.added", output_index=self.index, item=copy.deepcopy(item))]
        if item["type"] == "message":
            part = {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
            item["content"].append(part)
            out.append(self.event("response.content_part.added", item_id=item["id"], output_index=self.index,
                                  content_index=0, part=copy.deepcopy(part)))
        return out

    @property
    def index(self) -> int:
        return len(self.response["output"]) - 1

    def close(self, status="completed", *, call_done=False) -> list[dict]:
        if self.item is None:
            return []
        self._flush_text()
        item, call_idx = self.item, self._call_idx
        self.item, self._call_idx = None, None
        at, out = self.index, []
        # A parser can abandon a malformed call and resume with text or another call.
        # Only its matching tool_call event confirms the call was complete.
        item["status"] = "incomplete" if "call_id" in item and not call_done else status
        if call_idx is not None:
            item["logprobs"] += self.lps_tools.pop(call_idx, [])
        if item["type"] == "message":
            part = item["content"][0]
            if self.lps:
                part["logprobs"] += self.lps
                out.append(self.event("response.output_text.delta", item_id=item["id"], output_index=at,
                                      content_index=0, delta="", logprobs=self.lps))
                self.lps = []
            out += [self.event("response.output_text.done", item_id=item["id"], output_index=at, content_index=0,
                               text=part["text"], logprobs=copy.deepcopy(part["logprobs"])),
                    self.event("response.content_part.done", item_id=item["id"], output_index=at, content_index=0,
                               part=copy.deepcopy(part))]
        elif item["type"] == "reasoning":
            if self.want_lp and self.lps_reasoning:
                item["logprobs"] += self.lps_reasoning
                out.append(self._reasoning_delta(item["id"], "", logprobs=self.lps_reasoning))
                self.lps_reasoning = []
            text = self._thought(item)["text"]
            if self.summary_channel:
                out += [self.event("response.reasoning_summary_text.done", item_id=item["id"], output_index=at,
                                   summary_index=0, text=text),
                        self.event("response.reasoning_summary_part.done", item_id=item["id"], output_index=at,
                                   summary_index=0, part=copy.deepcopy(item["summary"][0]))]
            else:
                out.append(self.event("response.reasoning_text.done", item_id=item["id"], output_index=at,
                                      content_index=0, text=text))
            if self.encrypted:
                item["encrypted_content"] = ENCRYPTED_PREFIX + base64.b64encode(
                    json.dumps({"text": text}, ensure_ascii=False).encode("utf-8")).decode("ascii")
        elif item["type"] == "function_call":
            out.append(self.event("response.function_call_arguments.done", item_id=item["id"], output_index=at,
                                  name=item["name"], arguments=item["arguments"]))
        elif item["type"] == "custom_tool_call":
            out.append(self.event("response.custom_tool_call_input.done", item_id=item["id"], output_index=at,
                                  input=item["input"]))
        out.append(self.event("response.output_item.done", output_index=at, item=copy.deepcopy(item)))
        return out

    def logprob(self, channel: str, entry: dict, index: int | None = None) -> None:
        """A generated token's logprobs (Service.run's "logprobs" event): the answer's and the thinking's ride their next
        text delta, a call's go on its item when it closes."""
        if channel == "content":
            self.lps.append(entry)
        elif channel == "reasoning":
            self.lps_reasoning.append(entry)
        else:
            self.lps_tools.setdefault(index, []).append(entry)

    def feed(self, ev: Event) -> list[dict]:
        out = []
        kind = ev.kind
        if kind == "reasoning":
            if not ev.text:
                return out
            if self.item is None or self.item["type"] != "reasoning":
                out += self.close()
                item = {"id": new_id("rs"), "type": "reasoning", "status": "in_progress", "summary": []}
                if self.summary_channel:
                    item["summary"].append({"type": "summary_text", "text": ""})
                else:
                    item["content"] = [{"type": "reasoning_text", "text": ""}]
                out += self._open(item)
                if self.summary_channel:
                    out.append(self.event("response.reasoning_summary_part.added", item_id=self.item["id"],
                                          output_index=self.index, summary_index=0,
                                          part=copy.deepcopy(self.item["summary"][0])))
            self._chunks.append(ev.text)
            extra = {}
            if self.want_lp:
                if self.lps_reasoning:
                    self.item["logprobs"] += self.lps_reasoning
                extra, self.lps_reasoning = {"logprobs": self.lps_reasoning}, []
            out.append(self._reasoning_delta(self.item["id"], ev.text, **extra))
        elif kind == "content":
            if not ev.text:
                return out
            if self.item is None or self.item["type"] != "message":
                out += self.close()
                out += self._open({"id": new_id("msg"), "type": "message", "status": "in_progress",
                                   "role": "assistant", "content": []})
            self._chunks.append(ev.text)
            if self.lps:
                self.item["content"][0]["logprobs"] += self.lps
                lps, self.lps = self.lps, []
            else:
                lps = []
            out.append(self.event("response.output_text.delta", item_id=self.item["id"], output_index=self.index,
                                  content_index=0, delta=ev.text, logprobs=lps))
        elif kind == "tool_start":
            out += self.close()
            out += self._open(self._call_item(ev))
        elif kind == "tool_args":
            item = self.item
            if item is None or item.get("call_id") != ev.call.id:
                return out
            if item["type"] == "function_call":         # a custom tool's input is sent whole, at its end
                if ev.text:
                    self._chunks.append(ev.text)
                extra = {}
                if self._call_idx is not None:          # the call's tokens so far ride its delta
                    got = self.lps_tools.pop(self._call_idx, [])
                    if got:
                        item["logprobs"] += got
                    extra = {"logprobs": got}
                out.append(self.event("response.function_call_arguments.delta", item_id=item["id"],
                                      output_index=self.index, delta=ev.text, **extra))
        elif kind == "tool_call":
            item = self.item
            if item is None or item.get("call_id") != ev.call.id:     # a call that was not announced while written
                out += self.close()
                out += self._open(self._call_item(ev))
                item = self.item
                if item["type"] == "function_call":
                    item["arguments"] = json.dumps(ev.call.arguments, ensure_ascii=False)
                    out.append(self.event("response.function_call_arguments.delta", item_id=item["id"],
                                          output_index=self.index, delta=item["arguments"]))
            if item["type"] == "tool_search_call":                  # the arguments travel whole, as an object
                item["arguments"] = _search_arguments(ev.call.arguments)
            if item["type"] == "custom_tool_call":
                value = ev.call.arguments.get("input") if isinstance(ev.call.arguments, dict) else None
                item["input"] = value if isinstance(value, str) else json.dumps(ev.call.arguments, ensure_ascii=False)
                out.append(self.event("response.custom_tool_call_input.delta", item_id=item["id"],
                                      output_index=self.index, delta=item["input"]))
            out += self.close(call_done=True)
        return out

    def _call_item(self, ev: Event) -> dict:
        namespace, name, kind = self.names.get(ev.call.name, (None, ev.call.name, "function"))
        if kind == "custom":
            item = {"id": new_id("ctc"), "type": "custom_tool_call", "status": "in_progress", "call_id": ev.call.id,
                    "name": name, "input": ""}
        elif kind == "tool_search":
            # the hosted envelope the client parses: no name field; arguments travel as a JSON object
            item = {"id": new_id("tsc"), "type": "tool_search_call", "status": "in_progress",
                    "call_id": ev.call.id, "execution": "client", "arguments": {}}
        else:
            item = {"id": new_id("fc"), "type": "function_call", "status": "in_progress", "call_id": ev.call.id,
                    "name": name, "arguments": ""}
        if namespace:
            item["namespace"] = namespace
        return item

    def finish(self, done: dict) -> list[dict]:
        """Close open items, then complete the response or mark a cut-off reply incomplete."""
        length = done.get("finish") == "length"
        out = self.close("incomplete" if length else "completed")
        if self.lps:                                         # held-back answer tokens after the message item closed
            msg = next((o for o in reversed(self.response["output"]) if o["type"] == "message"), None)
            if msg is not None:
                msg["content"][0]["logprobs"] += self.lps
            self.lps = []
        if self.lps_reasoning:                               # held-back reasoning tokens after the reasoning item closed
            if self.want_lp:
                rs = next((o for o in reversed(self.response["output"]) if o["type"] == "reasoning"), None)
                if rs is not None:
                    rs["logprobs"] += self.lps_reasoning
            self.lps_reasoning = []
        for k, entries in sorted(self.lps_tools.items()):    # a call's closing markup, after its item closed
            if k < len(self.calls):
                self.calls[k]["logprobs"] += entries
        self.lps_tools.clear()
        n = done.get("completion_tokens", 0)
        prompt = done.get("prompt_tokens", self.prompt_tokens)
        self.response["usage"] = {
            "input_tokens": prompt, "input_tokens_details": {"cached_tokens": min(done.get("reused") or 0, prompt)},
            "output_tokens": n, "output_tokens_details": {"reasoning_tokens": done.get("reasoning_tokens", 0)},
            "total_tokens": prompt + n}
        if length or any(item["status"] == "incomplete" for item in self.response["output"]):
            self.response["status"] = "incomplete"
            if length:
                self.response["incomplete_details"] = {"reason": "max_output_tokens"}
            return out + [self.event("response.incomplete", response=self.snapshot())]
        self.response["status"] = "completed"
        self.response["completed_at"] = int(time.time())
        return out + [self.event("response.completed", response=self.snapshot())]

    def failed(self, message: str, code: str = "server_error") -> dict:
        """response.failed: an error after the stream started (the HTTP status is already sent)."""
        if self.item is not None:
            self._flush_text()
            self.item["status"] = "incomplete"
            self.item = None
            self._call_idx = None
        self.response["status"] = "failed"
        self.response["error"] = {"code": code, "message": message}
        return self.event("response.failed", response=self.snapshot())


def collect(events) -> dict | None:
    """The non-streaming answer: the latest response object in `events` (None if none was emitted)."""
    last = None
    for e in events:
        if isinstance(e, dict) and "response" in e:
            last = e["response"]
    return last
