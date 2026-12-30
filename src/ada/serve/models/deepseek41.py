"""The DeepSeek-V4.1 dialect: prompts from DeepSeek's own encoder, `<think>` reasoning and DSML tool calls.

The call format follows the encoder (serve/models/deepseek41_encoding.py) and llama.cpp's parser
(common/parsers/deepseek.cpp, MIT): a reply is optional reasoning ending in `</think>` (or in the start of a call
block), the answer, then `<｜DSML｜ calls>` holding `<｜DSML｜ invoke name="N">` elements whose
`<｜DSML｜ parameter name="P" string="true|false">` values are text or JSON.
"""
from __future__ import annotations

import json
import re
from json.encoder import encode_basestring as _encode_str

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect
from serve.models import deepseek41_encoding as enc
from serve.output_parser import CodeTracker

EOS = enc.eos_token
THINK_END = enc.thinking_end_token
CALLS_START = f"<{enc.dsml_token}{enc.tool_calls_block_name}>"
CALLS_END = f"</{enc.dsml_token}{enc.tool_calls_block_name}>"
INVOKE_START = f"<{enc.dsml_token}{enc.tool_call_tag_name}"
INVOKE_END = f"</{enc.dsml_token}{enc.tool_call_tag_name}>"
PARAM_START = f"<{enc.dsml_token}{enc.tool_parameter_tag_name}"
PARAM_END = f"</{enc.dsml_token}{enc.tool_parameter_tag_name}>"
CALLS_GAP = "\n\n"                      # between the answer and the call block
INVOKE_HEAD = re.compile(r'^' + re.escape(INVOKE_START) + r' name="([^"]*)">')
PARAM_HEAD = re.compile(r'^' + re.escape(PARAM_START) + r' name="([^"]*)" string="(true|false)">')
INVOKE_PREFIX = INVOKE_START + ' name="'
PARAM_PREFIX = PARAM_START + ' name="'
DSML_MARK = "\U000F2000"                # stands for the DSML marker while a message is rendered
_REASONING_HOLD = (THINK_END, CALLS_GAP + CALLS_START, CALLS_START)
_CONTENT_HOLD = (CALLS_GAP + CALLS_START, CALLS_START)
_CONTENT_HOLD_THINK = (THINK_END, *_CONTENT_HOLD)
_VALUE_HOLD = (PARAM_END,)
_JSON_ENCODE = json.JSONEncoder(ensure_ascii=False).encode

# the frontend's levels -> the encoder's scale (low 50, high 75, max 100, or 1-100); medium is the model's default (high)
EFFORTS = {"low": "low", "medium": None, "high": "high", "max": "max"}


class DeepseekTemplate:
    """Renders messages with DeepSeek's encoder, taking the same keyword arguments as the Jinja template."""

    source = "deepseek41 encoder (serve/models/deepseek41_encoding.py)"

    def render(self, messages, tools=None, add_generation_prompt=True, enable_thinking=True, reasoning_effort=None,
               drop_thinking=True, **_):
        msgs = [dict(m) for m in messages]
        if tools:
            wrapped = [{"type": "function", "function": t} for t in tools]
            if msgs and msgs[0].get("role") == "system":
                msgs[0]["tools"] = wrapped
            else:
                msgs.insert(0, {"role": "system", "content": "", "tools": wrapped})
        mode = "thinking" if enable_thinking is not False else "chat"
        effort = EFFORTS.get(reasoning_effort, reasoning_effort)
        text = enc.encode_messages(msgs, thinking_mode=mode, reasoning_effort=effort, drop_thinking=drop_thinking)
        if not add_generation_prompt and msgs and msgs[-1].get("role") in ("user", "tool", "system"):
            head = enc.ASSISTANT_SP_TOKEN
            cut = text.rfind(head)
            if cut >= 0 and text[cut + len(head):] in (enc.thinking_start_token, THINK_END):
                text = text[:cut]
        return text


def _value(text: str, is_string: bool):
    if is_string:
        return text
    try:
        return json.loads(text)
    except ValueError:
        return text


class DeepseekParser:
    """Incremental parser of the model's text. `state` is "reasoning", "content" or "call"; text is held back
    while it may still be the start of a marker."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.tools_offered = bool(tools)
        self.stream_tools = stream_tools
        self.sub = "between"            # inside a call block: between | invoke | value
        self.call: ToolCall | None = None
        self.args: dict = {}
        self.first = True               # no argument written yet
        self.pname, self.pstring = "", True
        self._pvalue_parts: list[str] = []
        self.block_called = False
        self.stray = bool(thinking)     # a second `</think>` in the answer is still to be dropped (see _stray_close)
        self.code = CodeTracker()       # what the answer leaves open: a tag quoted in code is text

    @property
    def pvalue(self) -> str:
        return "".join(self._pvalue_parts)

    # ------------------------------------------------------------------ helpers
    def _args(self, out: list, piece: str) -> None:
        if piece and self.stream_tools:
            out.append(Event("tool_args", piece, call=self.call))

    def _end_call(self, out: list) -> None:
        self._args(out, "}")
        out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=self.args, id=self.call.id)))
        self.call = None

    # ------------------------------------------------------------------ text outside the call block
    def _reasoning(self, out: list) -> bool:
        """Advance reasoning; True when the state changed."""
        buf = self.buf
        if not buf:
            return False
        if "<" not in buf and not buf.endswith("\n"):
            out.append(Event("reasoning", buf))
            self.buf = ""
            return False
        end, calls = buf.find(THINK_END), buf.find(CALLS_START)
        if end >= 0 and (calls < 0 or end < calls):
            if end:
                out.append(Event("reasoning", buf[:end]))
            self.buf, self.state = buf[end + len(THINK_END):], "content"
            return True
        if calls >= 0:                  # the thinking ran straight into the calls
            text = buf[:calls].rstrip()
            if text:
                out.append(Event("reasoning", text))
            self.buf, self.state, self.sub, self.block_called = buf[calls + len(CALLS_START):], "call", "between", False
            return True
        keep = frontend.hold_back(buf, _REASONING_HOLD)
        if len(buf) > keep:
            out.append(Event("reasoning", buf[:len(buf) - keep]))
            self.buf = buf[len(buf) - keep:]
        return False

    def _say(self, text: str) -> Event:
        """An answer event; its text is followed while a stray close may still come."""
        if self.stray:
            self.code._track(text)
        return Event("content", text)

    def _stray_close(self, out: list, end: int) -> None:
        """A thinking that closed too early goes on in the answer and is closed there a second time. That tag is markup,
        not text: it is dropped, once a reply. One inside code or after a quote character is the model's subject."""
        before = self.buf[:end]
        if before:
            out.append(self._say(before))
        self.buf = self.buf[end + len(THINK_END):]
        line = self.code.line
        if self.code._in_code() or line.endswith(('"', "'", "`", "\u201c", "\u2018")):
            out.append(self._say(THINK_END))
        else:
            self.stray = False

    def _content(self, out: list) -> bool:
        buf = self.buf
        if not buf:
            return False
        if "<" not in buf and not buf.endswith("\n"):
            out.append(self._say(buf))
            self.buf = ""
            return False
        calls = buf.find(CALLS_START)
        end = buf.find(THINK_END) if self.stray else -1
        if end >= 0 and (calls < 0 or end < calls):
            self._stray_close(out, end)
            return True
        if calls >= 0:
            text = buf[:calls].rstrip("\n")
            if text:
                out.append(self._say(text))
            self.buf, self.state, self.sub, self.block_called = buf[calls + len(CALLS_START):], "call", "between", False
            return True
        keep = frontend.hold_back(buf, _CONTENT_HOLD_THINK if self.stray else _CONTENT_HOLD)
        if len(buf) > keep:
            out.append(self._say(buf[:len(buf) - keep]))
            self.buf = buf[len(buf) - keep:]
        return False

    # ------------------------------------------------------------------ the call block
    def _call(self, out: list) -> bool:
        """Advance inside the call block; True when more may follow in the buffer."""
        if self.sub == "value":
            buf = self.buf
            if "<" not in buf:
                if buf:
                    self._pvalue_parts.append(buf)
                    if self.pstring and self.stream_tools:
                        out.append(Event("tool_args", _encode_str(buf)[1:-1], self.call))
                    self.buf = ""
                return False
            end = buf.find(PARAM_END)
            if end >= 0:
                text = buf[:end]
                if text:
                    self._pvalue_parts.append(text)
                pvalue = "".join(self._pvalue_parts)
                self._pvalue_parts = []
                self.args[self.pname] = _value(pvalue, self.pstring)
                if self.stream_tools:
                    if self.pstring:
                        self._args(out, _encode_str(text)[1:-1] + '"')
                    else:
                        self._args(out, _JSON_ENCODE(self.args[self.pname]))
                self.buf, self.sub = buf[end + len(PARAM_END):], "invoke"
                return True
            keep = frontend.hold_back(buf, _VALUE_HOLD)
            cut = len(buf) - keep
            if cut:
                text = buf[:cut]
                self.buf = buf[cut:]
                self._pvalue_parts.append(text)
                if self.pstring and self.stream_tools:
                    out.append(Event("tool_args", _encode_str(text)[1:-1], self.call))
            return False
        if self.sub == "orphan":
            end = self.buf.find(CALLS_END)
            if end < 0:
                keep = frontend.hold_back(self.buf, (CALLS_END,))
                self.buf = self.buf[-keep:] if keep else ""
                return False
            self.buf, self.state = self.buf[end + len(CALLS_END):], "content"
            return True
        if self.sub == "between":
            s = self.buf.lstrip()
            if s.startswith(CALLS_END):
                self.buf, self.state = s[len(CALLS_END):], "content"
                return True
            # A parameter outside an invoke has no recipient. Never infer a tool from its arguments.
            if self.tools_offered and s:
                if s.startswith(PARAM_PREFIX):
                    self.sub = "orphan"
                    return True
                if PARAM_PREFIX.startswith(s):
                    return False
            m = INVOKE_HEAD.match(s)
            if m:
                self.call = ToolCall(name=m.group(1), arguments={})
                self.args, self.first, self.sub, self.block_called = {}, True, "invoke", True
                self.buf = s[m.end():]
                if self.stream_tools:
                    out.append(Event("tool_start", call=self.call))
                self._args(out, "{")
                return True
            if s and not (CALLS_END.startswith(s) or INVOKE_PREFIX.startswith(s) or
                          (s.startswith(INVOKE_PREFIX) and ">" not in s and "\n" not in s)):
                if not self.block_called:
                    out.append(Event("content", CALLS_START))    # not a call block: the opener is text
                else:
                    self.buf = s
                self.state, self.sub = "content", "between"
                return True
            return False
        s = self.buf.lstrip()           # invoke
        if s.startswith(INVOKE_END):
            self.buf, self.sub = s[len(INVOKE_END):], "between"
            self._end_call(out)
            return True
        m = PARAM_HEAD.match(s)
        if m:
            self.pname, self.pstring = m.group(1), m.group(2) == "true"
            self._pvalue_parts = []
            if self.stream_tools:
                self._args(out, ("" if self.first else ",") + _encode_str(m.group(1)) + ":")
            self.first = False
            if self.pstring:
                self._args(out, '"')
            self.buf, self.sub = s[m.end():], "value"
            return True
        if not s or INVOKE_END.startswith(s) or PARAM_PREFIX.startswith(s) or (
                s.startswith(PARAM_PREFIX) and ">" not in s and "\n" not in s):
            return False                # a tag still arriving
        # malformed tag or unexpected text inside an invoke: close streamed JSON (no tool_call) and recover
        self._args(out, "}")
        self.call = None
        if s.startswith(CALLS_END) or CALLS_END.startswith(s) or s.startswith(INVOKE_START) or INVOKE_START.startswith(s):
            self.buf, self.sub = s, "between"
            return True
        self.state, self.sub = "content", "between"
        return True

    # ------------------------------------------------------------------ interface
    def feed(self, delta: str) -> list[Event]:
        if not self.buf and delta and "<" not in delta:
            if self.state == "call":
                if self.sub == "value":
                    self._pvalue_parts.append(delta)
                    if self.pstring and self.stream_tools:
                        return [Event("tool_args", _encode_str(delta)[1:-1], self.call)]
                    return []
            elif not delta.endswith("\n"):
                return [Event(self.state, delta) if self.state == "reasoning" else self._say(delta)]
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "reasoning":
                more = self._reasoning(out)
            elif self.state == "content":
                more = self._content(out)
            else:
                more = self._call(out)
            if not more:
                return out

    def finish(self, capped: bool = False) -> list[Event]:
        """End of generation: flush what is held. A call cut off mid-way is closed without a "tool_call"; text
        that was only the start of a marker is text. `capped`: the token cap ended the output, so what is held is the
        start of a marker and is dropped, as is a call block cut before its first call."""
        out: list[Event] = []
        if capped and "<" in self.buf:
            self.buf = ""
        if self.state == "call":
            if self.call is not None:
                if self.sub == "value":
                    if self.buf:
                        self._pvalue_parts.append(self.buf)
                    if self.stream_tools:
                        if self.pstring:
                            self._args(out, _encode_str(self.buf)[1:-1] + '"')
                        else:
                            self._args(out, json.dumps("".join(self._pvalue_parts)))
                    self._pvalue_parts = []
                self._args(out, "}")
                self.call = None
            elif not capped and not self.block_called and self.sub != "orphan":
                out.append(Event("content", CALLS_START + self.buf))
        elif self.buf:
            out.append(Event("reasoning" if self.state == "reasoning" else "content", self.buf))
        self.buf = ""
        return out


class DeepSeek41(Dialect):
    uses_template_source = False
    name = "deepseek41"
    # the encoder: DSML tools with several invokes per block, effort 1-100 or low/high/max, a system message,
    # and `drop_thinking` (off keeps earlier turns' thinking)
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        return level

    def template_kwargs(self, kwargs):
        if "preserve_reasoning" not in kwargs:
            return kwargs
        out = dict(kwargs)
        out["drop_thinking"] = not out.pop("preserve_reasoning")
        return out
    in_engine_vision = True
    image_pad = enc.IMAGE_PLACEHOLDER
    image_start = ""
    stop_texts = (EOS,)
    reasoning_close = "\n" + THINK_END
    forced_call_ends_reply = True
    nothink_lead = CALLS_GAP

    def template(self, source):
        return DeepseekTemplate()

    def parser(self, thinking, tools, stream_tools=True):
        return DeepseekParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        tags = {**frontend.literal_tags(controls), enc.dsml_token: DSML_MARK}
        return dict(sorted(tags.items(), key=lambda t: -len(t[0])))

    def forced_opening(self, name):
        head = f"{CALLS_START}\n{INVOKE_START} name=\""
        return head + (f'{name}">\n' if name else "")
