"""The Mistral 5 dialect: prompts as the release's v15 instruct tokenizer writes them (mistral_common has no Jinja
template), `[THINK]` reasoning the model opens itself, and calls written `[TOOL_CALLS]NAME[ARGS]{json}`.

A conversation renders as

    <s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS][tools json][/AVAILABLE_TOOLS]
    [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]user[/INST][THINK]T[/THINK]answer</s>
    [INST]user[/INST][TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]result[/TOOL_RESULTS]

the tools and the settings ahead of the first user turn. Consecutive user messages are one turn and consecutive
assistant messages one reply, their texts a blank line apart, as the release's request normalizer aggregates them. Each
piece of text is tokenized on its own, as the instruct tokenizer encodes each, and control-token text inside it is
text. A picture in a user turn is one `[IMG]` the server expands to the engine's rows (the engine hands back the whole
block, its breaks and its end included); a turn of text and then one picture renders the picture first, as the instruct
tokenizer orders them.
"""
from __future__ import annotations

import json

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

BOS, EOS = "<s>", "</s>"
INST, INST_END = "[INST]", "[/INST]"
SYSTEM, SYSTEM_END = "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"
TOOLS, TOOLS_END = "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]"
RESULTS, RESULTS_END = "[TOOL_RESULTS]", "[/TOOL_RESULTS]"
SETTINGS, SETTINGS_END = "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"
THINK, THINK_END = "[THINK]", "[/THINK]"
CALL, ARGS = "[TOOL_CALLS]", "[ARGS]"
IMAGE = "[IMG]"
EFFORTS = ("low", "high", "max")      # the settings' reasoning_effort values; `high` is the release's default
TURN_JOIN = "\n\n"                    # between the texts of consecutive messages of one role
JSON_VALUE = {"anyOf": [{"type": "object"}, {"type": "array"}]}      # the settings' schema for a json_object format
HOLD = (THINK, THINK_END, CALL, ARGS, EOS)
_CALL_HOLD = (CALL, EOS)


def _text(content) -> list:
    """A message's content as its pieces: text strings and None for each picture."""
    if content is None:
        return []
    if isinstance(content, str):
        return [str(content)] if content else []
    out: list = []
    for part in content:
        if part.get("type") == "image":
            out.append(None)
        elif part.get("text"):
            if out and isinstance(out[-1], str):
                out[-1] += part["text"]           # text parts join, as the instruct tokenizer reads them
            else:
                out.append(part["text"])
    return out


def _join(out: list, pieces: list) -> None:
    """Add one message's pieces to its turn's: a blank line between its text and the text right before it; none after a
    picture or a thinking block."""
    for n, p in enumerate(pieces):
        if isinstance(p, str) and out and isinstance(out[-1], str):
            out[-1] += (TURN_JOIN if n == 0 else "") + p
        else:
            out.append(p)


def _tool(t: dict) -> dict:
    return {"type": "function", "function": {"name": t.get("name", ""), "description": t.get("description", ""),
                                             "parameters": t.get("parameters", {})}}


def _arguments(a):
    if isinstance(a, str):
        try:
            return json.loads(a)
        except ValueError:
            return a
    return a


class Mistral5Template:
    """Renders messages as the v15 instruct tokenizer encodes them. `reasoning_effort` is low, high or max; thinking
    off renders as low, the least the release knows (it has no switch)."""

    source = "mistral5 encoder (serve/models/mistral5.py)"

    def render(self, messages, tools=None, **kwargs):
        return self.render_spans(messages, tools, **kwargs)[0]

    def render_spans(self, messages, tools=None, add_generation_prompt=True, enable_thinking=None, reasoning_effort=None,
                     preserve_thinking=True, json_schema=None, **_) -> tuple[str, list, list]:
        effort = "low" if enable_thinking is False else (reasoning_effort or "high")
        if effort not in EFFORTS:
            raise frontend.TemplateRequestError(f"reasoning_effort {effort!r}: use one of {', '.join(EFFORTS)}")
        segs: list[tuple[str, bool]] = [(BOS, True)]       # (text, special): special text is the template's own

        def ctl(t):
            segs.append((t, True))

        def data(t):
            if t:
                segs.append((t, False))
        users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        last_user = users[-1] if users else -1
        head_done = False
        i = 0
        while i < len(messages):
            m = messages[i]
            role = m.get("role")
            end = i + 1
            while role in ("user", "assistant") and end < len(messages) and messages[end].get("role") == role:
                end += 1
            run, first, i = messages[i:end], i, end
            if role == "system":
                ctl(SYSTEM)
                for p in _text(m.get("content")):
                    data(p or "")
                ctl(SYSTEM_END)
            elif role == "user":
                if not head_done:
                    if tools:
                        ctl(TOOLS)
                        data(json.dumps([_tool(t) for t in tools], ensure_ascii=False))
                        ctl(TOOLS_END)
                    ctl(SETTINGS)
                    settings = {"reasoning_effort": effort}
                    if json_schema is not None:          # the settings' names in order, as the instruct tokenizer sorts them
                        settings = {"json_schema": json_schema, **settings}
                    data(json.dumps(settings, ensure_ascii=False))
                    ctl(SETTINGS_END)
                    head_done = True
                pieces: list = []
                for u in run:
                    _join(pieces, _text(u.get("content")))
                if len(pieces) > 1 and pieces[-1] is None and all(isinstance(p, str) for p in pieces[:-1]):
                    pieces = [None, *pieces[:-1]]       # text and then its one picture: the picture leads
                ctl(INST)
                for p in pieces:
                    if p is None:
                        ctl(IMAGE)
                    else:
                        data(p)
                ctl(INST_END)
            elif role == "assistant":
                pieces = []                             # text, and (thinking,) for a block kept in the prompt
                for n, a in enumerate(run, first):
                    rc = a.get("reasoning_content")
                    if rc and (preserve_thinking is not False or n > last_user):
                        pieces.append((rc,))
                    if None in _text(a.get("content")):
                        raise frontend.TemplateRequestError("an assistant message cannot hold an image")
                    text = "".join(p for p in _text(a.get("content")) if p)
                    _join(pieces, [text] if text else [])
                if pieces and isinstance(pieces[-1], str):
                    pieces[-1] = pieces[-1].rstrip(" ")
                for p in pieces:
                    if isinstance(p, tuple):
                        ctl(THINK)
                        data(p[0])
                        ctl(THINK_END)
                    else:
                        data(p)
                for a in run:
                    for c in a.get("tool_calls") or []:
                        f = c.get("function", c)
                        ctl(CALL)
                        data(f.get("name", ""))
                        ctl(ARGS)
                        data(json.dumps(_arguments(f.get("arguments", {})), ensure_ascii=False))
                ctl(EOS)
            elif role == "tool":
                ctl(RESULTS)
                for p in _text(m.get("content")):
                    if p is None:
                        ctl(IMAGE)               # a picture in a result keeps its place
                    else:
                        data(p)
                ctl(RESULTS_END)
            else:
                raise frontend.TemplateRequestError(f"unknown role {role!r}")
        texts, plain, cuts, at = [], [], [], 0
        for text, special in segs:
            if not special:
                plain.append((at, at + len(text)))
            texts.append(text)
            at += len(text)
            cuts.append(at)
        return "".join(texts), plain, cuts[:-1]


class Mistral5Parser:
    """Incremental parser of the model's text. `state` is "reasoning", "content" or "call". The model opens its thinking
    with [THINK] and closes it with [/THINK]; a call is [TOOL_CALLS]NAME[ARGS] then its arguments as one JSON object,
    up to the next call or the reply's end. Text that may still grow into a marker is held back."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "content"
        self.buf = ""
        self.stream_tools = stream_tools
        self.call: ToolCall | None = None
        self.name_done = False
        self._args: list[str] = []
        self._in_str = False              # inside a JSON string of the call's arguments (its text is data, never a marker)
        self._esc = False
        self.lead = True                  # nothing of the answer written yet: leading newlines are format

    def _emit(self, out: list, kind: str, text: str) -> None:
        if not text:
            return
        if kind == "content" and self.lead:
            text = text.lstrip("\n")
            if not text:
                return
            self.lead = False
        out.append(Event(kind, text))

    def _end_call(self, out: list, capped: bool = False) -> None:
        raw = "".join(self._args).strip()
        try:
            args = json.loads(raw) if raw or capped else {}      # none written is a call without arguments, unless cut
        except ValueError:
            args = None
        if isinstance(args, dict):
            out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=args, id=self.call.id)))
        elif not capped:                  # arguments that do not parse: the text as the model wrote it
            self._emit(out, "content", CALL + self.call.name + ARGS + raw)
        self.call, self.name_done, self._args = None, False, []
        self._in_str = self._esc = False

    def _next_call(self, buf: str) -> int:
        """Where the next call starts in a call's arguments: the first [TOOL_CALLS] outside a JSON string (-1: none).
        The same characters inside a string are the arguments' own text, as when a tool is given code that quotes them.
        Keeps the string state across calls of this method for the text it has passed."""
        in_str, esc = self._in_str, self._esc
        for i, c in enumerate(buf):
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "[" and buf.startswith(CALL, i):
                self._in_str, self._esc = False, False
                return i
        self._in_str, self._esc = in_str, esc
        return -1

    def _step(self, out: list) -> bool:
        buf = self.buf
        if not buf:
            return False
        if self.state == "reasoning":
            end = buf.find(THINK_END)
            if end >= 0:
                self._emit(out, "reasoning", buf[:end])
                self.buf, self.state = buf[end + len(THINK_END):], "content"
                return True
            keep = frontend.hold_back(buf, HOLD)
            self._emit(out, "reasoning", buf[:len(buf) - keep])
            self.buf = buf[len(buf) - keep:]
            return False
        if self.state == "content":
            think, call = buf.find(THINK), buf.find(CALL)
            if think >= 0 and (call < 0 or think < call):
                self._emit(out, "content", buf[:think])
                self.buf, self.state = buf[think + len(THINK):], "reasoning"
                return True
            if call >= 0:
                self._emit(out, "content", buf[:call].rstrip("\n") if self.lead else buf[:call])
                self.buf, self.state = buf[call + len(CALL):], "call"
                return True
            keep = frontend.hold_back(buf, HOLD)
            self._emit(out, "content", buf[:len(buf) - keep])
            self.buf = buf[len(buf) - keep:]
            return False
        # a call: its name up to [ARGS], then the arguments up to the next call
        if not self.name_done:
            at = buf.find(ARGS)
            if at < 0:
                return False
            self.call = ToolCall(buf[:at].strip(), {})
            self.name_done = True
            self.buf = buf[at + len(ARGS):]
            if self.stream_tools:
                out.append(Event("tool_start", call=self.call))
            return True
        nxt = self._next_call(buf)
        piece = buf[:nxt] if nxt >= 0 else buf[:len(buf) - frontend.hold_back(buf, _CALL_HOLD)]
        if piece:
            self._args.append(piece)
            if self.stream_tools:
                out.append(Event("tool_args", piece, call=self.call))
        self.buf = buf[len(piece):]
        if nxt >= 0:
            self._end_call(out)
            self.buf = self.buf[len(CALL):]
            return True
        return False

    def feed(self, delta: str) -> list:
        self.buf += delta
        out: list = []
        while self._step(out):
            pass
        return out

    def finish(self, capped: bool = False) -> list:
        """End of generation. `capped`: the token cap ended the output, so a call without whole arguments is cut, not
        text, and is dropped."""
        out: list = []
        while self._step(out):
            pass
        if self.state == "call":
            if self.name_done:
                self._args.append(self.buf)
                self._end_call(out, capped)
            elif not capped:
                self._emit(out, "content", CALL + self.buf)
            self.buf = ""
            self.state = "content"
        if self.buf:
            self._emit(out, self.state if self.state != "call" else "content", self.buf)
            self.buf = ""
        return out


class Mistral5(Dialect):
    name = "mistral5"
    uses_template_source = False
    stop_texts = (EOS,)
    reasoning_close = THINK_END
    reasoning_ban = THINK
    call_newlines = 0
    image_pad = IMAGE
    image_start = ""                  # every [IMG] the template writes is a picture: the server expands it to its rows
    in_engine_vision = True
    vision_layers_key = "mistral5.vision.block_count"
    none_effort = True                # thinking off renders as the lowest level, and the model still opens its block
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        """The frontend's level as the settings name it: low, high (also medium, the release's default) and max."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return {"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}.get(level, level)

    def format_kwargs(self, response_format):
        """The schema the settings state for a JSON response format: the request's own, or any object or array."""
        kind = response_format.get("type") if isinstance(response_format, dict) else None
        if kind == "json_schema":
            return {"json_schema": response_format["json_schema"]["schema"]}
        return {"json_schema": JSON_VALUE} if kind == "json_object" else {}

    def template(self, source):
        return Mistral5Template()

    def parser(self, thinking, tools, stream_tools=True):
        return Mistral5Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        return CALL + (f"{name}{ARGS}" if name else "")
