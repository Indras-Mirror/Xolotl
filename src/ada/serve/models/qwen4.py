"""The Qwen4 dialect: prompts from the model's own chat encoder (serve/models/qwen4_encoding.py), which has no Jinja template,
and a reply of compact thinking (`<think>` reasoning `</think>` answer, nothing between), then `<tool_call>` calls.

The pack says it is Qwen4's by `CHAT_PROTOCOL_KEY` (serve/models) holding `QWEN4_PROTOCOL` in its metadata, or by Qwen4's
pre-tokenizer (`chat_protocol`); a pack that carries the model's compatibility Jinja template is told by what that template
writes (`is_qwen4_template`).
"""
from __future__ import annotations

import json

from serve import frontend
from serve.models.qwen import Qwen
from serve.models.qwen4_encoding import Qwen4ChatEncoder

QWEN4_PROTOCOL = "qwen4"        # the value of the pack's CHAT_PROTOCOL_KEY
# the control tokens the model's reference parser splits a reply on, by id; the parser reads them as their marks
MARKED = ("<think>", "</think>", "<tool_call>", "</tool_call>")
MARK = {tag: frontend.LITERAL_TAGS[tag] for tag in MARKED}
TAG_OF = {mark: tag for tag, mark in MARK.items()}
# Precompute raw and JSON-escaped forms once; every mark is a non-ASCII private-use code point whose JSON escape starts
# with \u, so plain ASCII tokens without \u need no replacement scan.
_MARK_PAIRS = tuple((mark, json.dumps(mark)[1:-1], tag) for mark, tag in TAG_OF.items())
_MARK_RAW = tuple((mark, tag) for mark, _, tag in _MARK_PAIRS)
_MARK_ESCAPED = tuple((escaped, tag) for _, escaped, tag in _MARK_PAIRS)


class Qwen4Template:
    """Renders messages with Qwen4's encoder, taking the keyword arguments of its Jinja template: `enable_thinking`,
    `reasoning_effort` (xhigh, high, low, off) and `preserve_thinking`. A request the encoder refuses is a 400."""

    source = "qwen4 encoder (serve/models/qwen4_encoding.py)"

    def __init__(self):
        self.encoder = Qwen4ChatEncoder()

    def render(self, messages, tools=None, **kwargs):
        return self.render_spans(messages, tools, **kwargs)[0]

    def render_spans(self, messages, tools=None, add_generation_prompt=True, enable_thinking=None,
                     reasoning_effort=None, preserve_thinking=True, **_) -> tuple[str, list, list]:
        """(prompt, plain, cuts): the encoder's segments joined, the character spans of its data segments (control-token
        text there is text) and the offsets between segments. The model's tokenizer reads each segment on its own, so
        tokenizing starts afresh at every cut."""
        # text the client sent in parts is read part by part, as the encoder takes a list of text parts
        messages = [dict(m, content=[{"type": "text", "text": p} for p in m["content"].parts])
                    if isinstance(m.get("content"), frontend.TextParts) else m for m in messages]
        try:
            segments = self.encoder.encode(messages, tools, add_generation_prompt=add_generation_prompt,
                                           enable_thinking=enable_thinking, reasoning_effort=reasoning_effort,
                                           preserve_thinking=preserve_thinking)
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            raise frontend.TemplateRequestError(str(e)) from None
        texts, plain, cuts, at = [], [], [], 0
        for seg in segments:
            if not seg.text:
                continue
            if not seg.allow_special:
                plain.append((at, at + len(seg.text)))
            texts.append(seg.text)
            at += len(seg.text)
            cuts.append(at)
        return "".join(texts), plain, cuts[:-1]


def _as_text(v):
    """`v` (a string, or the JSON of one, or a call's arguments) with each mark back as its tag's text."""
    if isinstance(v, str):
        if v.isascii():
            if "\\u" not in v:
                return v
            for escaped, tag in _MARK_ESCAPED:
                if escaped in v:
                    v = v.replace(escaped, tag)
            return v
        if "\\u" not in v:
            for mark, tag in _MARK_RAW:
                if mark in v:
                    v = v.replace(mark, tag)
            return v
        for mark, escaped, tag in _MARK_PAIRS:
            if mark in v:
                v = v.replace(mark, tag)
            if escaped in v:
                v = v.replace(escaped, tag)
        return v
    if isinstance(v, dict):
        return {_as_text(k): _as_text(x) for k, x in v.items()} if v else {}
    if isinstance(v, list):
        return [_as_text(x) for x in v] if v else []
    return v


def _event_text(e: frontend.Event) -> frontend.Event:
    """The event as the client reads it: a control token the reply holds as text (a `<tool_call>` inside the thinking, a
    call that does not parse) is its tag's text."""
    if e.call is not None:
        e.call.name, e.call.arguments = _as_text(e.call.name), _as_text(e.call.arguments)
    if e.text:
        e.text = _as_text(e.text)
    return e


class Qwen4Parser(frontend.OutputParser):
    """The reply as the model's reference parser reads it, by control token: reasoning ends at the `</think>` token, the
    answer and the text before a call are taken as written, and a call opens at the `<tool_call>` token and ends at the
    next `</tool_call>` token. The same characters written as ordinary text are text (a bare `<function=` too). Fed the
    Detokenizer's marks for those tokens (Qwen4.marked_controls).

    A call token the model writes inside its thinking, at the start of a line and outside code, is a call too when the
    thinking ends on it: its `</think>` token or the end of the turn follows, with only whitespace or more calls
    between (the reference parser keeps it as thinking text, and the client got no call). It is held until that is
    known. A call the thinking goes on after is one the model was considering: thinking text, as the reference reads
    it. In history the encoder writes the call after the answer, where the model's template puts it."""
    trim_newlines = False
    by_id = True
    think_close, call_open, call_close = MARK["</think>"], MARK["<tool_call>"], MARK["</tool_call>"]
    holding = False         # self.buf starts with a call of the thinking whose close has not arrived
    capped = False          # the token cap ended the output: what would have followed a held call is unknown

    # An orphan closing sequence after prose, only when the final tag is an actual control token.
    _orphan = "\n</parameter>\n</function>\n" + call_close

    def _hold(self, text, tags):
        if self.schemas and tags == (self.call_open,):
            if text.rstrip("\r\n").endswith(self._orphan):
                return len(self._orphan) + len(text) - len(text.rstrip("\r\n"))
            tags += (self._orphan,)
        return super()._hold(text, tags)

    def feed(self, delta: str, *, final: bool = False) -> list[frontend.Event]:
        if not self.schemas and self.call_open in delta:
            # No tools are offered: keep native call openers as plain text in the active channel.
            delta = delta.replace(self.call_open, TAG_OF[self.call_open])
        if self.holding and not final and self.call_close not in delta:
            self._call_parts.append(delta)
            return []
        self.holding = False
        out = self._feed_thinking(delta, final) if self.state == "reasoning" else super().feed(delta, final=final)
        return [_event_text(e) for e in out]

    def finish(self, capped: bool = False) -> list[frontend.Event]:
        self.capped = capped
        if self.schemas and not self._in_code() and not self.think_open:
            if self.state == "content" and self.buf.rstrip("\r\n") == self._orphan:
                self.buf = ""
            elif self.state == "call" and not self.buf.strip() and self.scall is None:
                self.state, self.buf = "content", ""
        return [_event_text(e) for e in super().finish(capped)]

    def _feed_thinking(self, delta: str, final: bool) -> list[frontend.Event]:
        """The base parser's thinking, given a call only once what follows it says the thinking ends there."""
        text, self.buf = self.buf + delta, ""
        out: list[frontend.Event] = []
        while True:
            at, end = text.find(self.call_open), text.find(self.think_close)
            if at < 0 or 0 <= end < at:
                return out + super().feed(text, final=final)
            out += super().feed(text[:at])
            text = text[at:]
            if self.line.strip() or self._in_code():        # a mention: the base parser reads the tag as text
                out += super().feed(self.call_open)
                text = text[len(self.call_open):]
                continue
            stop, rest = 0, text
            while rest.startswith(self.call_open):
                close = text.find(self.call_close, stop)
                if close < 0:
                    if final:                               # cut inside a call: the base parser settles it
                        return out + super().feed(text, final=True)
                    self.buf, self.holding = text, True
                    return out
                stop = close + len(self.call_close)
                rest = text[stop:].lstrip()
            if not rest and not final:
                self.buf = text
                return out
            if rest.startswith(self.think_close) or not rest and not self.capped:
                return out + super().feed(text, final=final)
            out.append(self._reasoning(text[:stop]))
            text = text[stop:]


class Qwen4(Qwen):
    """Qwen4 (`Qwen4-35B-A3B`): the same tool calls as Qwen3.5, thinking written compactly, the effort in the system
    turn (xhigh, high, low or off) and the tool results in their own role."""
    name = "qwen4"
    uses_template_source = False
    reasoning_close = "</think>"
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer.</think>"
    effort_turn = ""
    marked_controls = MARKED
    video_max_tokens = 12288    # the video processor's own budget (video_preprocessor_config.json's longest_edge)

    def template(self, source):
        return Qwen4Template()

    def video_text(self, times, rows):
        # Qwen4's processor replaces only the marker's pad, so the template's own start and end stay around the groups
        return "<|vision_start|>" + super().video_text(times, rows) + "<|vision_end|>"

    def parser(self, thinking, tools, stream_tools=True):
        return Qwen4Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def effort_level(self, level):
        """The frontend's level as the encoder takes it: it knows xhigh, high and low, so medium is high, its default."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return {"max": "xhigh", "xhigh": "xhigh", "high": "high", "medium": "high", "low": "low"}.get(level, level)


def is_qwen4_template(source: str) -> bool:
    """A template that writes thinking off as `<think></think>` (Qwen3.5's writes it with newlines): Qwen4's."""
    try:
        prompt = frontend.ChatTemplate(source).render([{"role": "user", "content": "x"}], enable_thinking=False)
    except Exception:       # a template that cannot render this is not Qwen4's
        return False
    return prompt.endswith("<think></think>")
