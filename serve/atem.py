"""serve/atem.py - Muse Glimmer's turn format (ATEM tool calls, message channels) for the server.

Muse Glimmer (Meta, `muse-glimmer` GGUF arch) writes an assistant turn as one or more messages after the prompt's
`<|start|>assistant` (llama.cpp common/parsers/muse-glimmer.cpp, the model's chat template):

     to=self<|message|>{chain of thought}<|eom|>
    <|start|>assistant to=user<|message|>{the answer}<|eot|>

and a tool call as a message to the tool, in ATEM markup:

    <|start|>assistant to=get_weather<|message|><atem:function_calls>
    <atem:invoke name="get_weather">
    <atem:parameter name="city">Melbourne</atem:parameter>
    </atem:invoke>
    </atem:function_calls><|eot|>

`<|eom|>` ends a message with more to come (the reasoning, a call followed by another); `<|eot|>` ends the turn (a stop
token, never in the text).  Parameter values are written as they are (strings raw, other types as JSON).

AtemTranslator splits Glimmer's channels and parses ATEM tool calls as it streams (holding back only a marker or tag
that is still arriving).  AtemOutputParser consumes those structured items directly without round-tripping parameter
values or `to=self` reasoning through OutputParser's Qwen tag scanner, while AtemTranslator.feed()/flush() still render
the Qwen form for callers that want text.  So tool_choice, streamed arguments, the reasoning/answer split and the
recovery rules behave for Glimmer as for the other families.
"""
from __future__ import annotations

import json
import re

from serve.frontend import (
    CALL_START,
    FUNC_START,
    Event,
    OutputParser,
    ToolCall,
    _declared,
    _tool_properties,
    coerce_value,
)

START, MESSAGE, EOM, EOT, EOS = "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"
SPECIALS = (START, MESSAGE, EOM, EOT, EOS)
THINK_CLOSE = "</think>\n\n"
_HEADER_MAX = 400               # a header (`<|start|>assistant to=functions.x`) longer than this is text
_TAG_MAX = 600                  # an ATEM tag longer than this is text

_RECIPIENT = re.compile(r"\bto=(?P<to>[^\s<]+)")
_CALLS = re.compile(r"<atem:function_calls\s*>")
_CALLS_END = re.compile(r"</atem:function_calls\s*>")
_INVOKE = re.compile(r'<atem:invoke\s+name\s*=\s*"(?P<name>[^"]*)"\s*>')
_INVOKE_END = re.compile(r"</atem:invoke\s*>")
_PARAM = re.compile(r'<atem:parameter\s+name\s*=\s*"(?P<name>[^"]*)"\s*>')
_PARAM_END = re.compile(r"</atem:parameter\s*>")
_ATEM_WORDS = ("<atem:function_calls", "</atem:function_calls", "<atem:invoke", "</atem:invoke",
               "<atem:parameter", "</atem:parameter")

# what the server writes into the engine's input in Glimmer's spelling (its Qwen spellings are in server.py)
REASONING_CLOSE = EOM + START + "assistant"
REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer." + EOM + START + "assistant"
ANSWER_OPEN = " to=user" + MESSAGE      # thinking off: the prompt ends in the answer's header


def _special_prefix(s: str) -> bool:
    """`s` (starting with '<') may still become one of the special markers."""
    return any(m.startswith(s) for m in SPECIALS)


def _atem_prefix(s: str) -> bool:
    """`s` (starting with '<', no '>' yet) may still become an ATEM tag."""
    if len(s) > _TAG_MAX or "\n" in s:
        return False
    return any(w.startswith(s) or s.startswith(w) for w in _ATEM_WORDS)


def _render_call(name: str, params: list[tuple[str, str]], sep: bool) -> str:
    """Format a parsed ATEM call in Qwen's tag spelling (for AtemTranslator's string API)."""
    lead = "\n\n" if sep else ""
    body = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in params)
    return f"{lead}<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>\n"


def _render_items(items: list[tuple[str, object]]) -> str:
    parts: list[str] = []
    for kind, payload in items:
        if kind in ("reasoning", "text"):
            parts.append(payload)
        elif kind == "close_think":
            parts.append(THINK_CLOSE)
        else:
            name, params, sep = payload
            parts.append(_render_call(name, params, sep))
    return "".join(parts)


class AtemTranslator:
    """Glimmer's turn text -> structured items or the Qwen form, a delta at a time.

    thinking: the parser behind starts in the reasoning (the prompt ended at `<|start|>assistant`); otherwise the
    prompt ended in the answer's header (ANSWER_OPEN) and the text is the answer from the first token."""

    def __init__(self, thinking: bool = True, on_open=None):
        self.buf = ""
        self.closed = not thinking        # `</think>` written (or never needed)
        self.state = "header" if thinking else "user"   # header | self | user | tool (+ calls/invoke/param inside tool)
        self.tool_state = "out"           # out | calls | invoke | param
        self.tool = None
        self.prev = None                  # the channel of the message that just ended
        self.sep = False
        self.on_open = on_open            # called with each tool name an ATEM invoke opened
        self.opened: set[str] = set()
        self._call_name: str | None = None
        self._call_sep: bool = False
        self._call_params: list[tuple[str, str]] = []
        self._param_name: str | None = None
        self._param_buf: list[str] = []

    @property
    def held(self) -> str:
        return self.buf

    def feed_items(self, delta: str) -> list[tuple[str, object]]:
        self.buf += delta
        return self._run(final=False)

    def flush_items(self, *, keep_unclosed: bool = True) -> list[tuple[str, object]]:
        out = self._run(final=True)
        if self.state == "tool" and self.tool_state in ("invoke", "param"):
            # On a natural stop, recover an unclosed call; on truncation (length/cancel/disconnect), drop it.
            self._emit_invoke(out, keep_unclosed=keep_unclosed)
            self.tool_state = "out"
        return out

    def feed(self, delta: str) -> str:
        return _render_items(self.feed_items(delta))

    def flush(self) -> str:
        return _render_items(self.flush_items(keep_unclosed=True))

    # ------------------------------------------------------------------------------------------------
    @staticmethod
    def _append_text(out: list[tuple[str, object]], kind: str, text: str) -> None:
        if not text:
            return
        if out and out[-1][0] == kind:
            out[-1] = (kind, out[-1][1] + text)
        else:
            out.append((kind, text))

    def _close(self, out: list[tuple[str, object]]) -> None:
        if not self.closed:
            out.append(("close_think", None))
            self.closed = True

    def _finish_param(self) -> None:
        if self.tool_state == "param":
            self._call_params.append((self._param_name, "".join(self._param_buf)))
            self._param_name = None
            self._param_buf = []
            self.tool_state = "invoke"

    def _emit_invoke(self, out: list[tuple[str, object]], *, keep_unclosed: bool = True) -> None:
        if keep_unclosed:
            self._finish_param()
            name, params, sep = self._call_name, self._call_params, self._call_sep
            self._call_name, self._call_sep, self._call_params = None, False, []
            self._param_name, self._param_buf = None, []
            if name:
                out.append(("call", (name, params, sep)))
        else:
            self._call_name, self._call_sep, self._call_params = None, False, []
            self._param_name, self._param_buf = None, []

    def _run(self, final: bool) -> list[tuple[str, object]]:
        out: list[tuple[str, object]] = []
        while self.buf:
            if self.state == "header":
                if not self._header(out, final):
                    break
                continue
            lt = self.buf.find("<")
            if lt < 0:
                self._text(self.buf, out)
                self.buf = ""
                break
            if lt:
                self._text(self.buf[:lt], out)
                self.buf = self.buf[lt:]
            got = self._marker(out)
            if got == "wait":
                if final:
                    self._text(self.buf, out)
                    self.buf = ""
                break
            if got is None:                     # an ordinary '<'
                self._text("<", out)
                self.buf = self.buf[1:]
        return out

    def _header(self, out: list[tuple[str, object]], final: bool) -> bool:
        """Read `[<|start|>assistant][ to=R]<|message|>`; False when it is still arriving."""
        at = self.buf.find(MESSAGE)
        if at < 0:
            if not final and len(self.buf) <= _HEADER_MAX and (self.buf.find("<") < 0 or self._header_may_continue()):
                return False
            # `to=NAME` then the markup with no <|message|> (the form of the system prompt's own example)
            m = re.match(r"\s*(?:<\|start\|>)?\s*(?:assistant)?\s*to=(?P<to>[^\s<]+)\s*(?=<atem:)", self.buf)
            if m and m.group("to") not in ("self", "user"):
                self.buf = self.buf[m.end():]
                self._close(out)
                self.sep = self.prev == "user"
                self.state, self.tool_state, self.tool = "tool", "out", m.group("to")
                return True
            if not final and re.match(r"\s*(?:<\|start\|>)?\s*(?:assistant)?\s*to=[^\s<]+\s*(?:<(?:a(?:t(?:e(?:m:?)?)?)?)?)?$", self.buf) and len(self.buf) <= _HEADER_MAX:
                return False                    # `to=NAME\n\n` - the markup may follow
            # no header: the model wrote text where one belongs - it is the current channel's text
            text, self.buf = self.buf, ""
            for m in SPECIALS:
                text = text.replace(m, "")
            self.state = "self" if not self.closed else "user"
            self._text(text, out)
            return True
        head, self.buf = self.buf[:at], self.buf[at + len(MESSAGE):]
        m = _RECIPIENT.search(head)
        to = m.group("to") if m else "user"
        if to == "self":
            if self.closed:                     # more thinking after the answer began: shown as text
                self.state = "user"
            else:
                self.state = "self"
        elif to == "user":
            self._close(out)
            self.state = "user"
        else:
            self._close(out)
            self.sep = self.prev == "user"      # a call after answer text starts on a line of its own
            self.state, self.tool_state, self.tool = "tool", "out", to
        return True

    def _header_may_continue(self) -> bool:
        s = self.buf
        # only specials, `assistant`, ` to=NAME` and spaces belong in a header
        rest = s.replace(START, "").replace(EOM, "")
        last = rest.rfind("<")
        if last >= 0 and not _special_prefix(rest[last:]):
            return False
        if last >= 0:
            rest = rest[:last]
        rest = rest.lstrip()
        if "assistant".startswith(rest):
            return True
        if rest.startswith("assistant"):
            rest = rest[len("assistant"):]
        rest = rest.lstrip()
        return "to=".startswith(rest) or re.fullmatch(r"to=[^\s<]*\s*", rest) is not None

    def _text(self, text: str, out: list[tuple[str, object]]) -> None:
        if not text:
            return
        if self.state == "tool":
            if self.tool_state == "param":
                self._param_buf.append(text)
                return
            if self.tool_state in ("out", "calls", "invoke") and text.strip() == "":
                return                          # the layout between tags
            self._append_text(out, "text", text)
            return
        if self.state == "self" and not self.closed:
            self._append_text(out, "reasoning", text)
        else:
            self._append_text(out, "text", text)

    def _end_message(self, out: list[tuple[str, object]]) -> None:
        if self.state == "tool" and self.tool_state in ("invoke", "param"):
            self._emit_invoke(out, keep_unclosed=True)
        self.tool_state = "out"
        self.prev, self.state = self.state, "header"

    def _marker(self, outl: list[tuple[str, object]]):
        """The marker / tag at the start of self.buf: True (consumed), "wait" (may still become one) or None (text)."""
        s = self.buf
        if self.state == "tool" and self.tool_state == "param":
            # Inside a parameter value, only message boundaries (<|eom|>, <|start|>) and </atem:parameter>
            # act as structure; quoted <|message|>, <|eot|>, <|end_of_text|> and Qwen tags stay verbatim.
            if s.startswith(EOM):
                self.buf = s[len(EOM):]
                self._end_message(outl)
                return True
            if s.startswith(START):
                self.buf = s[len(START):]
                self._end_message(outl)
                self.buf = START + self.buf
                self.state = "header"
                return True
            if any(m.startswith(s) for m in (EOM, START)):
                return "wait"
            gt = s.find(">")
            if gt < 0:
                return "wait" if _atem_prefix(s) else None
            head = s[:gt + 1]
            if _PARAM_END.fullmatch(head):
                self.buf = s[gt + 1:]
                self._finish_param()
                return True
            return None
        for m in (EOM, EOT, EOS, START, MESSAGE):
            if s.startswith(m):
                self.buf = s[len(m):]
                if m == EOM:
                    self._end_message(outl)
                elif m == START:                # a message start without the <|eom|> before it
                    self._end_message(outl)
                    self.buf = START + self.buf
                    self.state = "header"
                # <|eot|> / <|end_of_text|> are stop tokens (never fed); a stray <|message|> is dropped
                return True
        if _special_prefix(s):
            return "wait"
        if self.state != "tool":
            return None
        gt = s.find(">")
        if gt < 0:
            return "wait" if _atem_prefix(s) else None
        head = s[:gt + 1]
        ts = self.tool_state
        if _PARAM_END.fullmatch(head):
            return None
        if _CALLS.fullmatch(head):
            self.buf, self.tool_state = s[gt + 1:], "calls"
            return True
        m = _INVOKE.fullmatch(head)
        if m:
            if ts == "invoke":
                self._emit_invoke(outl, keep_unclosed=True)
            name = m.group("name") or self.tool
            sep = bool(getattr(self, "sep", False))
            self.sep = False
            self.buf, self.tool_state, self.tool = s[gt + 1:], "invoke", name
            self._call_name, self._call_sep, self._call_params = name, sep, []
            self.opened.add(name)
            if self.on_open is not None:
                self.on_open(name)
            return True
        m = _PARAM.fullmatch(head)
        if m and ts == "invoke":
            self.buf, self.tool_state = s[gt + 1:], "param"
            self._param_name, self._param_buf = m.group("name"), []
            return True
        if _INVOKE_END.fullmatch(head):
            if ts == "invoke":
                self._emit_invoke(outl, keep_unclosed=True)
                self.buf, self.tool_state = s[gt + 1:], "calls"
                return True
            return None
        if _CALLS_END.fullmatch(head):
            if ts == "invoke":
                self._emit_invoke(outl, keep_unclosed=True)
            if ts in ("calls", "invoke"):
                self.buf, self.tool_state = s[gt + 1:], "out"
                return True
            return None
        return None


class AtemOutputParser(OutputParser):
    """OutputParser for Muse Glimmer: its channels and ATEM calls are read directly without Qwen tag round-tripping."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.opened: set[str] = set()
        self.atem = AtemTranslator(thinking=self.state == "reasoning", on_open=self.opened.add)
        self._reasoning: list[str] = []
        self._answered = False

    def _watch(self, evs):
        for ev in evs:
            if ev.kind == "reasoning":
                self._reasoning.append(ev.text)
            elif ev.kind in ("tool_start", "tool_call") or (ev.kind == "content" and ev.text.strip()):
                self._answered = True
        return evs

    def _callable(self, name: str) -> bool:
        """A call the model wrote as an ATEM invoke is a call, declared or not (the client can answer it with an error;
        as text it would read as the answer) - as serve/dsml.py does for DSML calls."""
        return super()._callable(name) or name in self.opened

    def _emit_call(self, name: str, params: list[tuple[str, str]]) -> list[Event]:
        """Emit a parsed ATEM call directly without round-tripping values through Qwen's tag scanner."""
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
            if kind == "reasoning":
                # Reasoning is delimited by Glimmer's channels (`to=self` .. `<|eom|>`),
                # so literal `</think>` or `<tool_call>` inside it stays reasoning text.
                out.append(Event("reasoning", payload))
            elif kind == "close_think":
                if self.state == "reasoning":
                    self.state, self.lead, self.after_think = "content", True, False
                    self.fence, self.line, self.ticks = "", "", 0
            elif kind == "text":
                out += super().feed(payload)
            else:
                name, params, _ = payload
                out += self._emit_call(name, params)
        return out

    def feed(self, delta: str):
        return self._watch(self._apply(self.atem.feed_items(delta)))

    def finish(self, reason: str | None = None):
        normal = reason in (None, "stop")
        if not normal and self.atem.held:
            self.atem.buf = ""              # cut inside a marker or tag: no text the model meant
        out = self._watch(self._apply(self.atem.flush_items(keep_unclosed=normal)))
        out += self._watch(super().finish(reason))
        text = "".join(self._reasoning).strip()
        if normal and text and not self._answered:
            # the turn ended with thinking only (no to=user message): the thinking is the answer
            self._answered = True
            out.append(Event("content", text))
        return out

    @property
    def clean(self) -> bool:
        return not self.buf and not self.atem.held and self.atem.tool_state not in ("invoke", "param")


def to_atem_force(force: str | None) -> str | None:
    """forced_call's opening of a call in the Qwen form -> the same opening as a Glimmer tool message (it follows the
    prompt's `<|start|>assistant`, or the wrap-up's)."""
    if not force:
        return force
    at = force.find(FUNC_START)
    name = force[at + len(FUNC_START):] if at >= 0 else ""
    if name.endswith(">\n"):
        name = name[:-2]
        return f' to={name}{MESSAGE}<atem:function_calls>\n<atem:invoke name="{name}">\n'
    return f" to={name}"


__all__ = ["AtemTranslator", "AtemOutputParser", "to_atem_force", "REASONING_CLOSE", "REASONING_WRAP_UP", "ANSWER_OPEN",
           "CALL_START"]
