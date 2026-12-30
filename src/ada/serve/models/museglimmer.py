"""The Muse Glimmer dialect: the model's Jinja chat template, and a reply made of messages to recipients.

The prompt ends with `<|start|>assistant`; the model writes each message's header ` to=RECIPIENT<|message|>`, its body,
then `<|eom|>` (more messages follow, each opened with `<|start|>assistant`) or `<|eot|>` (the turn is over). Recipient
`self` is reasoning, `user` the answer, `commentary` text shown while the model goes on working, and any other name a
tool call whose body is

    <atem:function_calls>
    <atem:invoke name="NAME">
    <atem:parameter name="KEY">VALUE</atem:parameter>
    </atem:invoke>
    </atem:function_calls>

a string value written as it is, any other as JSON. The template takes `reasoning_effort` as low, medium, high or xhigh
(a reasoning strength of 8, 32, 256 or 512) and has no switch that turns the reasoning off.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from json.encoder import encode_basestring

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

BOS = "<|begin_of_text|>"
START = "<|start|>"
MESSAGE = "<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"
END_TEXT = "<|end_of_text|>"
ROLE = "assistant"
CALLS = "<atem:function_calls>"
CALLS_END = "</atem:function_calls>"
INVOKE_END = "</atem:invoke>"
PARAM_END = "</atem:parameter>"
IMAGE_PAD = "<|patch|>"
VIDEO_PAD = "<|video|>"
IMAGE_START, IMAGE_END = "<|image_start|>", "<|image_end|>"
VID_START, VID_END, VID_SEP = "<|vid_start|>", "<|vid_end|>", "<|vid_frame_separator|>"
OWN_TOKENS = (BOS, END_TEXT, START, MESSAGE, EOM, EOT, IMAGE_PAD, VIDEO_PAD)
MARK0 = 0xF2600                         # the marks of the dialect's own tokens while a message is rendered
EFFORTS = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
_INVOKE = re.compile(r'<atem:invoke\b[^>]*?\bname="([^"]+)">')
_PARAM = re.compile(r'<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>')
_HEADER_STOPS = (MESSAGE, EOM, EOT, START)


def _unattr(s: str) -> str:
    """A name as the template's esc_attr wrote it, back to its text."""
    return (s.replace("&quot;", '"').replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">")
            .replace("&amp;", "&"))


class GlimmerParser:
    """The reply's messages. `state` is "header" (a message's header is arriving), "reasoning" or "content" (a text
    message's body) or "call" (an Atem invocation); text is held back while it may still be
    the start of a marker."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "header"
        self.buf = ""
        self.stream_tools = stream_tools
        self.tools = {t.get("name"): t for t in tools or [] if isinstance(t, dict) and t.get("name")}
        self.recipient = ""
        self.call: ToolCall | None = None
        self.called = False
        self.key = None
        self.parts: list[str] = []

    def _header(self, out: list) -> bool:
        b = self.buf
        if b.startswith(START):
            self.buf = b[len(START):]
            return True
        at = b.find(MESSAGE)
        if at < 0:
            # a header that cannot be one (an end, or too long): the text is the answer's
            stray = min((i for i in (b.find(EOM), b.find(EOT)) if i >= 0), default=-1)
            if stray >= 0 or len(b) > 512:
                self.state, self.recipient = "content", "user"
                return True
            return False
        head = b[:at].strip()
        if head.startswith(ROLE):
            head = head[len(ROLE):].strip()
        recipient = head[3:].strip() if head.startswith("to=") else head
        self.buf = b[at + len(MESSAGE):]
        self.recipient = recipient
        if recipient == "self":
            self.state = "reasoning"
        elif recipient in ("user", "commentary", "") or not self.tools:
            self.state = "content"
        else:
            self.state = "call"
            self.called = False
        return True

    def _end(self) -> tuple[int, int]:
        """Where the current message ends: (index, marker length), or (-1, 0) while it goes on."""
        ends = [(i, len(m)) for m in (EOM, EOT, START) if (i := self.buf.find(m)) >= 0]
        if not ends:
            return -1, 0
        i, n = min(ends)
        return i, (0 if self.buf.startswith(START, i) else n)

    def _text(self, out: list) -> bool:
        i, n = self._end()
        kind = self.state
        if i >= 0:
            if i:
                out.append(Event(kind, self.buf[:i]))
            self.buf, self.state = self.buf[i + n:], "header"
            return True
        keep = frontend.hold_back(self.buf, (EOM, EOT, START))
        if len(self.buf) > keep:
            out.append(Event(kind, self.buf[:len(self.buf) - keep]))
            self.buf = self.buf[len(self.buf) - keep:]
        return False

    def _args(self, out: list, piece: str) -> None:
        if self.stream_tools and piece:
            out.append(Event("tool_args", piece, call=self.call))

    def _call(self, out: list) -> bool:
        i, n = self._end()
        body = self.buf[:i] if i >= 0 else self.buf
        if self.call is None:
            m = _INVOKE.search(body)
            if m:
                name = _unattr(m.group(1))
                self.call = ToolCall(name=name, arguments={})
                self.props = frontend._tool_properties(self.tools.get(name))
                if self.stream_tools:
                    out.append(Event("tool_start", call=self.call))
                    self._args(out, "{")
                self.buf = self.buf[m.end():]
                return True
        elif self.key is None:
            end = body.find(INVOKE_END)
            m = _PARAM.search(body, 0, end if end >= 0 else len(body))
            if m:
                self.key = _unattr(m.group(1))
                self.schema = self.props.get(self.key)
                # Nullable strings and typed values need the entire value before encoding.
                self.string = frontend._text_kinds(self.schema) == (True, False)
                prefix = "," if self.call.arguments else ""
                self._args(out, prefix + encode_basestring(self.key) + (':"' if self.string else ':'))
                self.buf = self.buf[m.end():]
                return True
            if end >= 0:
                self._args(out, "}")
                out.append(Event("tool_call", call=self.call))
                self.call, self.called = None, True
                self.buf = self.buf[end + len(INVOKE_END):]
                return True
        else:
            end = body.find(PARAM_END)
            cut = end if end >= 0 else len(body) - frontend.hold_back(body, (PARAM_END, EOM, EOT, START))
            if cut:
                piece = body[:cut]
                self.parts.append(piece)
                if self.string and self.stream_tools:
                    self._args(out, encode_basestring(piece)[1:-1])
                self.buf = self.buf[cut:]
            if end >= 0:
                value = frontend._decode_param("".join(self.parts), self.schema)
                self.call.arguments[self.key] = value
                self._args(out, '"' if self.string else json.dumps(value, ensure_ascii=False, separators=(",", ":")))
                self.key, self.parts = None, []
                self.buf = self.buf[len(PARAM_END):]
                return True
            i -= cut
        if i < 0:
            return False
        if not self.called and self.call is None and body:
            out.append(Event("content", body))
        self.call, self.key, self.parts = None, None, []
        self.buf, self.state = self.buf[i + n:], "header"
        return True

    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "header":
                more = self._header(out)
            elif self.state == "call":
                more = self._call(out)
            else:
                more = self._text(out)
            if not more:
                return out

    def finish(self, capped: bool = False) -> list[Event]:
        """End of generation: the message in flight ends here. A tool message whose invoke is whole is still a call; one
        cut before that is dropped, not sent as text, whether the token cap ended the output (`capped`) or not."""
        out: list[Event] = []
        if self.state in ("reasoning", "content"):
            if self.buf:
                out.append(Event(self.state, self.buf))
        elif self.state == "header" and self.buf.strip() and MESSAGE not in self.buf:
            text = self.buf
            if text.startswith(START):
                text = text[len(START):]
            if text.strip() and not text.strip().startswith(("to=", ROLE)):
                out.append(Event("content", text))
        self.buf = ""
        return out


def image_ids(tok, pad: int, rows: int) -> list[int]:
    """One picture as MuseGlimmerProcessor writes it in place of the template's <|patch|>: <|image_start|>, a <|patch|>
    per row, <|image_end|>. Two pictures back to back stay two runs."""
    start, end = (tok.encode(t, parse_special=True)[0] for t in (IMAGE_START, IMAGE_END))
    return [start] + [pad] * rows + [end]


def video_text(times: list[float], rows: int) -> str:
    """One video in place of the template's <|video|>: <|vid_start|>, per two-frame group "Time: {t:.1f}s" and a
    <|video|> per row, the groups joined by <|vid_frame_separator|>, then <|vid_end|>. `times`: each group's first
    frame's time in seconds."""
    return VID_START + VID_SEP.join(f"Time: {t:.1f}s" + VIDEO_PAD * rows for t in times) + VID_END


class _Renderer:
    """The pack's template, with the template's own `bos_token`, transformers' `strftime_now` (the template writes the day's
    date with it unless the render names `current_date`), each tool result named after its call (the server
    orders a turn's results by their calls and drops the ids, so the n-th result of a run answers the turn's n-th call),
    and each call's arguments as an object (the template has no JSON parser)."""

    def __init__(self, source: str):
        self.inner = frontend.ChatTemplate(source)
        self.source = source

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        out, calls, n = [], [], 0
        for m in messages:
            if m.get("role") == "tool":
                if not m.get("name") and n < len(calls):
                    name = (calls[n].get("function") or {}).get("name")
                    if name:
                        m = dict(m, name=name)
                if not m.get("name"):
                    m = dict(m, name="tool")
                n += 1
            elif m.get("role") == "assistant" and m.get("tool_calls"):
                calls, n = [], 0
                for c in m["tool_calls"]:
                    fn = dict(c.get("function") or {})
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"] or "{}")
                        except ValueError:
                            pass
                    calls.append(dict(c, function=fn))
                m = dict(m, tool_calls=calls)
            else:
                calls, n = [], 0
            out.append(m)
        kwargs.setdefault("strftime_now", lambda fmt: datetime.now().strftime(fmt))
        return self.inner.render(out, tools=tools, add_generation_prompt=add_generation_prompt, bos_token=BOS, **kwargs)


class MuseGlimmer(Dialect):
    name = "museglimmer"
    stop_texts = (EOT, END_TEXT)
    # reasoning that reached its budget ends its message; the next message opens and the model names its recipient
    reasoning_close = EOM + START + ROLE
    closes_message_for_call = True      # a call is a message of its own: the open one (commentary) ends first
    late_system = True                  # the template writes a system turn wherever the conversation holds one
    answer_lead = ""
    call_newlines = 0
    image_pad = IMAGE_PAD
    image_start = ""
    video_pad = VIDEO_PAD
    video_marker = VIDEO_PAD
    in_engine_vision = True
    vision_layers_key = "museglimmer.vision.block_count"   # the tower is stored with the text tensors (v.*)
    # chat_template.jinja: tools and several calls per turn, four effort levels, system messages, and every assistant
    # message's reasoning_content kept in the prompt
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        """The frontend's level as the template takes it: low, medium and high are its own, max is its xhigh; a number
        is the level of the nearest reasoning strength (8, 32, 256, 512)."""
        if isinstance(level, int):
            return min(EFFORTS, key=lambda k: abs(EFFORTS[k] - level))
        if level in ("max", "xhigh"):
            return "xhigh"
        if level in ("none", "minimal"):
            return "low"
        return level

    def template_kwargs(self, kwargs):
        """The template has no switch that turns the reasoning off: off is its lowest strength."""
        out = dict(kwargs)
        if out.pop("enable_thinking", True) is False:
            out["reasoning_effort"] = "low"
        out.pop("preserve_reasoning", None)    # the template keeps every message's reasoning_content
        return out

    def format_kwargs(self, response_format):
        """A json_schema format goes to the template, which states its schema in the system message."""
        kind = response_format.get("type") if isinstance(response_format, dict) else None
        return {"response_format": response_format} if kind == "json_schema" else {}

    def template(self, source):
        return _Renderer(source)

    def image_ids(self, tok, pad, rows):
        return image_ids(tok, pad, rows)

    def video_text(self, times, rows):
        return video_text(times, rows)

    def parser(self, thinking, tools, stream_tools=True):
        return GlimmerParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        # the template breaks "<|", "<image>" and "<video>" in every text ("< |", "< video>") to keep it from reading as
        # a marker; marked, they are encoded as text anyway, and code and HTML arrive as they were written
        own = {tok: chr(MARK0 + k) for k, tok in enumerate(OWN_TOKENS + ("<|", "<image>", "<video>"))}
        tags = {**frontend.literal_tags(controls), **own}
        return dict(sorted(tags.items(), key=lambda kv: -len(kv[0])))

    def forced_opening(self, name):
        """After the prompt's (or a closed reasoning's) `<|start|>assistant`: the header of a message to the tool."""
        if name is None:
            return " to="
        return " to=" + name + MESSAGE + CALLS + '\n<atem:invoke name="' + name + '">\n'
