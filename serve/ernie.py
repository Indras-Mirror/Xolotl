"""serve/ernie.py - ERNIE-5.5-Flash's turn format for the server (GGUF arch `ernie5_5`).

ERNIE writes an assistant turn as (Baidu's encoding_ernie.py / decoding_ernie.py, vendored in serve/ernie_encoding.py):

    <ernie:think>{chain of thought}</ernie:think>{the answer}
    <ernie:tool_call>
    <invoke name="NAME"><parameter name="KEY">VALUE</parameter>...</invoke>
    </ernie:tool_call><|ernie:im_end|>

The generation prompt ends with `<ernie:think>` (thinking on), so the reply starts inside the reasoning; with thinking
off it ends with `<ernie:think></ernie:think>` and the reply is the answer.  A string parameter is written raw, every
other value as JSON, which is the Qwen form's own convention.  `<|ernie:im_end|>` ends the turn.

The server's OutputParser (serve/frontend.py) reads the Qwen form: reasoning, `</think>`, the answer, and calls as
`<tool_call><function=NAME><parameter=P>...`.  ErnieTranslator rewrites ERNIE's markers into that form as they stream
(holding back only a marker still arriving, and a call block until it closes), and ErnieOutputParser is the
OutputParser behind it, as serve/inkling.py and serve/dsml.py do for their families.

render() is Baidu's own renderer (serve/ernie_encoding.py); serve/test_ernie.py checks the prompts it gives.
"""
from __future__ import annotations

import json
import re

from serve import ernie_encoding as enc
from serve.frontend import (CALL_START, FUNC_END, FUNC_START, PARAM_END, PARAM_START, Event, OutputParser, ToolCall,
                            _declared, _tool_properties, coerce_value)

MASK = enc.MASK
START = enc.START
END = enc.END                                   # <|ernie:im_end|>: the end of the turn (a stop token)
THINK = enc.THINK
THINK_END = enc.THINK_END
CALL = enc.CALL
CALL_END = enc.CALL_END

_MARKERS = (THINK_END, CALL, CALL_END, END, MASK, THINK, START)
THINK_CLOSE = "</think>\n\n"                    # the Qwen form's reasoning end, as the other family modules write it

# What the server writes into the engine's input in ERNIE's spelling (the Qwen spellings are in server.py)
REASONING_CLOSE = THINK_END
REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.\n" + THINK_END
ANSWER_OPEN = None                              # thinking off is the template's own empty think block

_INVOKE = re.compile(r'<invoke name="([^"]*)">')
_PARAM = re.compile(r'<parameter name="([^"]*)">')

# ------------------------------------------------------------------------------------------------ render
_EFFORT = {"low": "low", "minimal": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}


def effort_of(kwargs: dict):
    """The request's template kwargs -> (enable_thinking, reasoning_effort) for Baidu's renderer."""
    if kwargs.get("enable_thinking") is False:
        return False, enc.MISSING
    e = kwargs.get("reasoning_effort")
    if e is None or e == "":
        return None, enc.MISSING                # the template's default: high
    key = str(e).strip().lower()
    if key in ("none", "off", "false", "disabled"):
        return False, enc.MISSING
    return None, _EFFORT.get(key, "high")


def _messages(messages):
    """The server's messages -> the renderer's: a tool call's arguments as a parsed object or its JSON string (both
    accepted), the reasoning under `reasoning_content`; anything else is passed as it is."""
    out = []
    for m in messages:
        if not isinstance(m, dict):
            raise ValueError(f"Unknown message: {m!r}")
        m = dict(m)
        if m.get("role") == "developer":
            m["role"] = "system"
        if m.get("content") is None:
            m["content"] = ""
        out.append(m)
    return out


def render(messages, tools=None, kwargs=None) -> str:
    """The prompt text, with the generation prompt (Baidu's render_chat, byte for byte)."""
    kwargs = kwargs or {}
    thinking, effort = effort_of(kwargs)
    tool_list = [t for t in (tools or []) if isinstance(t, dict)] or None
    options = {}
    if kwargs.get("parallel_tool_calls") is False:
        options["parallel_tool_calls"] = False
    return enc.render_chat(_messages(messages), tool_list, add_generation_prompt=True, enable_thinking=thinking,
                           reasoning_effort=effort, options=options or None).text


def thinking_on(kwargs: dict) -> bool:
    return effort_of(kwargs or {})[0] is not False


# ------------------------------------------------------------------------------------------------ output
def _format_call(name: str, params: list[tuple[str, str]], lead: str) -> str:
    call = lead + CALL_START + "\n" + FUNC_START + name + ">\n"
    for key, value in params:
        call += PARAM_START + key + ">\n" + value + "\n" + PARAM_END + "\n"
    return call + FUNC_END + "\n</tool_call>\n"


def _parse_calls(text: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """Closed `<invoke name=...>...</invoke>` elements inside an ERNIE call block -> [(name, [(k, v), ...])].

    Parameters are scanned before `</invoke>` so quoted `</invoke>` or `<invoke ...>` inside a parameter value
    never truncates the call; an unclosed invoke or parameter is dropped."""
    calls: list[tuple[str, list[tuple[str, str]]]] = []
    i = 0
    while True:
        m = _INVOKE.search(text, i)
        if not m:
            break
        name = m.group(1).strip()
        pos = m.end()
        params: list[tuple[str, str]] = []
        closed = False
        while True:
            end = text.find("</invoke>", pos)
            if end < 0:
                return calls
            p = _PARAM.search(text, pos, end)
            nxt = _INVOKE.search(text, pos, end)
            if nxt and (not p or nxt.start() < p.start()):
                i = nxt.start()
                break
            if p:
                pe = text.find("</parameter>", p.end())
                if pe < 0:
                    return calls
                params.append((p.group(1), text[p.end():pe]))
                pos = pe + len("</parameter>")
                continue
            i = end + len("</invoke>")
            closed = True
            break
        if closed and name:
            calls.append((name, params))
    return calls


class ErnieTranslator:
    """ERNIE's markers -> the Qwen form (or structured text/call items for ErnieOutputParser), a delta at a time.

    thinking: the prompt ended inside <ernie:think>, so the reply starts with the reasoning; otherwise the reply is
    the answer from the first token."""

    def __init__(self, thinking: bool = True):
        self.closed = not thinking             # `</think>` written (or never needed)
        self.buf = ""                          # text held back: a marker still arriving
        self.mode = "think" if thinking else "text"   # think | text | tool
        self.call: list[str] = []              # the open call block's text
        self.opened: set[str] = set()          # tool names a call block named
        self.emitted = False

    @property
    def held(self) -> str:
        return self.buf

    @property
    def clean(self) -> bool:
        """No marker and no call block is held: a point the server may write into."""
        return not self.buf and self.mode != "tool"

    def feed_items(self, delta: str) -> list[tuple[str, object]]:
        self.buf += delta
        return self._run(final=False)

    def flush_items(self) -> list[tuple[str, object]]:
        """The end of the output: a call block cut before its close keeps the calls that closed in it."""
        out = self._run(final=True)
        if self.mode == "tool":
            self._emit_calls(out)
            self.mode = "text"
        return out

    @staticmethod
    def _render_items(items: list[tuple[str, object]]) -> str:
        return "".join(payload if kind == "text" else _format_call(*payload) for kind, payload in items)

    def feed(self, delta: str) -> str:
        return self._render_items(self.feed_items(delta))

    def flush(self) -> str:
        """The end of the output: a call block cut before its close keeps the calls that closed in it."""
        return self._render_items(self.flush_items())

    def _run(self, final: bool) -> list[tuple[str, object]]:
        out: list[tuple[str, object]] = []
        while self.buf:
            lt = self.buf.find("<")
            if lt < 0:
                self._text(self.buf, out)
                self.buf = ""
                break
            if lt:
                self._text(self.buf[:lt], out)
                self.buf = self.buf[lt:]
            # Inside a call block only </ernie:tool_call> ends it; other ERNIE markers stay verbatim in parameters
            markers = (CALL_END,) if self.mode == "tool" else _MARKERS
            marker = next((m for m in markers if self.buf.startswith(m)), None)
            if marker is not None:
                self.buf = self.buf[len(marker):]
                self._marker(marker, out)
                continue
            if any(m.startswith(self.buf) for m in markers):
                if final:
                    self._text(self.buf, out)
                    self.buf = ""
                break                          # it may still become a marker
            self._text("<", out)               # an ordinary '<' (inside a call block: part of its text)
            self.buf = self.buf[1:]
        return out

    @staticmethod
    def _append_text(out: list[tuple[str, object]], text: str) -> None:
        if not text:
            return
        if out and out[-1][0] == "text":
            out[-1] = ("text", out[-1][1] + text)
        else:
            out.append(("text", text))

    def _close(self, out: list[tuple[str, object]]) -> None:
        if not self.closed:
            self._append_text(out, THINK_CLOSE)
            self.closed = True

    def _text(self, text: str, out: list[tuple[str, object]]) -> None:
        if not text:
            return
        if self.mode == "tool":
            self.call.append(text)
            return
        if self.mode == "think" and not self.closed:
            self._append_text(out, text)
            self.emitted = True
            return
        self._close(out)
        self._append_text(out, text)
        self.emitted = True

    def _marker(self, marker: str, out: list[tuple[str, object]]) -> None:
        if marker == THINK_END:
            self._close(out)
            self.mode = "text"
        elif marker == CALL:
            if self.mode != "tool":
                self._close(out)
                self.mode, self.call = "tool", []
        elif marker == CALL_END:
            if self.mode == "tool":
                self._emit_calls(out)
                self.mode = "text"
        # END / MASK end the turn (stop tokens: normally never in the text); a stray THINK / START is dropped

    def _emit_calls(self, out: list[tuple[str, object]]) -> None:
        text, self.call = "".join(self.call), []
        for name, params in _parse_calls(text):
            lead = "\n\n" if self.emitted else ""
            self.opened.add(name)
            self.emitted = True
            out.append(("call", (name, params, lead)))


class ErnieOutputParser(OutputParser):
    """OutputParser for ERNIE: its markers are read as the template-form text they are."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ernie = ErnieTranslator(thinking=self.state == "reasoning")

    def _callable(self, name: str) -> bool:
        """A call the model opened with <ernie:tool_call> is a call, declared or not (as serve/inkling.py does)."""
        return super()._callable(name) or name in self.ernie.opened

    def _emit_call(self, name: str, params: list[tuple[str, str]]) -> list[Event]:
        """Emit a parsed ERNIE call directly without round-tripping values through Qwen's tag scanner."""
        out: list[Event] = []
        if self.buf and (self.state == "content" or (self.state in ("call", "json") and self.scall is None)):
            before = self.buf.rstrip("\n")
            if before.strip():
                out.append(Event("content", self._track(before)))
            self.buf = ""
            if self.state != "content":
                self._reset_scan()
        resolved = self.aliases.get(name, name)
        props = _tool_properties(self.schemas.get(resolved))
        args = {key: coerce_value(value, _declared(props.get(key)), self.notes) for key, value in params}
        call = ToolCall(name=resolved, arguments=args)
        if self.stream_tools:
            out.append(Event("tool_start", call=call))
            out.append(Event("tool_args", json.dumps(args, ensure_ascii=False), call=call))
        out.append(Event("tool_call", call=call))
        self.state, self.lead = "content", True
        return out

    def _apply(self, items: list[tuple[str, object]]) -> list[Event]:
        out: list[Event] = []
        for kind, payload in items:
            if kind == "text":
                out += super().feed(payload)
            else:
                name, params, _ = payload
                out += self._emit_call(name, params)
        return out

    def feed(self, delta: str):
        return self._apply(self.ernie.feed_items(delta))

    def finish(self, reason: str | None = None):
        if reason not in (None, "stop") and self.ernie.held:
            self.ernie.buf = ""                # cut inside a marker: not text the model meant
        out = self._apply(self.ernie.flush_items())
        out += super().finish(reason)
        return out

    @property
    def clean(self) -> bool:
        return not self.buf and self.ernie.clean


def to_ernie_force(force: str | None) -> str | None:
    """forced_call's opening of a call in the Qwen form -> the same opening in ERNIE's spelling (the call block and
    the invoke tag; the model writes the parameters and the close)."""
    if not force:
        return force
    at = force.find(FUNC_START)
    name = force[at + len(FUNC_START):] if at >= 0 else ""
    if name.endswith(">\n"):
        return CALL + "\n" + '<invoke name="' + name[:-2] + '">'
    return CALL + "\n"


__all__ = ["ErnieTranslator", "ErnieOutputParser", "render", "effort_of", "thinking_on", "to_ernie_force",
           "REASONING_CLOSE", "REASONING_WRAP_UP", "ANSWER_OPEN", "END"]
