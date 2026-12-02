"""serve/hy4.py - Tencent Hy4-flash's turn format for the server (arch `hy4`, engine xolotl-hy4 / Maya's maya-hy4f).

Hy4's chat template (the pack's tokenizer/chat_template.jinja) tags everything with a suffix, HYTK = ":opensource":

    <think:S>{chain of thought}</think:S>{the answer}
    <tool_calls:S><tool_call:S>NAME<arg_key:S>KEY</arg_key:S><arg_value:S>VALUE</arg_value:S>...</tool_call:S>
    ...</tool_calls:S><｜hy_end:S｜>

Every tag is one token.  The call is GLM's form with the suffix: a string value is written raw, any other as JSON (the
Qwen form's own convention).  The generation prompt ends `<｜hy_middle:S｜><think:S>` (thinking on: the reply starts
inside the reasoning) or `<think:S></think:S>` (reasoning_effort no_think).  `<｜hy_end:S｜>` ends the turn.  The
template takes reasoning_effort no_think / high (its default) / max only, and raises on anything else.

Its tokenizer's pre-tokenizer is "deepseek3", so a config without "arch" used to be served as deepseek41: the server
swapped in DeepSeek's V4.1 template and the model, prompted with DSML it was never trained on, wrote a mix of both
(`<DSML｜ invoke name=..><parameter=code>...</arg_value:opensource></DSML｜ invoke>` then `</DSML｜ calls>` on a loop;
Gauntlet v3-small step 1, 2026-12-02: calls=[]).  is_hy4_template() tells the pack apart.

Hy4Translator rewrites the tags into the Qwen form OutputParser reads (holding back only a tag still arriving, and a
call until it closes); Hy4OutputParser is the OutputParser behind it, as serve/ernie.py and serve/dsml.py do.
"""
from __future__ import annotations

import re
from pathlib import Path

from serve.frontend import CALL_START, FUNC_END, FUNC_START, PARAM_END, PARAM_START, OutputParser

S = ":opensource"                               # the template's HYTK (one spelling in every Hy4 pack so far)
THINK = f"<think{S}>"
THINK_END = f"</think{S}>"
CALLS = f"<tool_calls{S}>"
CALLS_END = f"</tool_calls{S}>"
CALL = f"<tool_call{S}>"
CALL_END = f"</tool_call{S}>"
KEY = f"<arg_key{S}>"
KEY_END = f"</arg_key{S}>"
VAL = f"<arg_value{S}>"
VAL_END = f"</arg_value{S}>"
START = f"<｜hy_start{S}｜>"
MIDDLE = f"<｜hy_middle{S}｜>"
END = f"<｜hy_end{S}｜>"                          # the end of the turn (a stop token)

_ARGS = (KEY, KEY_END, VAL, VAL_END)
_MARKERS = (THINK_END, CALLS_END, CALL_END, CALLS, CALL, THINK, END, START, MIDDLE) + _ARGS
THINK_CLOSE = "</think>\n\n"                    # the Qwen form's reasoning end, as the other family modules write it

# What the server writes into the engine's input in Hy4's spelling (the Qwen spellings are in server.py)
REASONING_CLOSE = THINK_END
REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.\n" + THINK_END
ANSWER_OPEN = None                              # thinking off is the template's own empty think block (no_think)


def is_hy4_template(path) -> bool:
    """The pack's chat template is Hy4's: it sets HYTK and writes the hy_start token."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, ValueError, TypeError):
        return False
    return "hy_start" in text and re.search(r"set\s+HYTK\s*=", text) is not None


# ------------------------------------------------------------------------------------------------ render
def template_kwargs(kwargs: dict) -> dict:
    """The server's template kwargs -> the template's: no_think (thinking off), max, or high (its default, also for
    low / medium - it has no lower level).  None named: the template's own default."""
    kwargs = dict(kwargs or {})
    off = kwargs.pop("enable_thinking", None) is False
    level = kwargs.pop("reasoning_effort", None)
    if off:
        kwargs["reasoning_effort"] = "no_think"
    elif level is not None and level != "":
        key = str(level).strip().lower()
        kwargs["reasoning_effort"] = "max" if key in ("max", "xhigh", "maximum") else "high"
    return kwargs


def render(template, messages, tools=None, kwargs=None) -> str:
    """The prompt text (the pack's own template, with the generation prompt)."""
    return template.render(messages, tools=tools, **template_kwargs(kwargs or {}))


# ------------------------------------------------------------------------------------------------ output
def _call_text(body: str, lead: str) -> tuple[str, str]:
    """A call's body (`NAME<arg_key:S>K</arg_key:S><arg_value:S>V</arg_value:S>...`) -> (name, the Qwen call text).
    A key with no value, or a value with no close (a cut reply), ends the arguments there."""
    k = body.find(KEY)
    name = (body if k < 0 else body[:k]).strip()
    if not name:
        return "", ""
    out = lead + CALL_START + "\n" + FUNC_START + name + ">\n"
    i = k
    while i >= 0:
        ke = body.find(KEY_END, i + len(KEY))
        if ke < 0:
            break
        key = body[i + len(KEY):ke].strip()
        v = body.find(VAL, ke + len(KEY_END))
        if v < 0:
            break
        ve = body.find(VAL_END, v + len(VAL))
        if ve < 0:
            break
        if key:
            out += PARAM_START + key + ">\n" + body[v + len(VAL):ve] + "\n" + PARAM_END + "\n"
        i = body.find(KEY, ve + len(VAL_END))
    out += FUNC_END + "\n</tool_call>\n"
    return name, out


class Hy4Translator:
    """Hy4's tags -> the Qwen form, a delta at a time.

    thinking: the prompt ended inside <think:S>, so the reply starts with the reasoning; otherwise the reply is the
    answer from the first token."""

    def __init__(self, thinking: bool = True):
        self.closed = not thinking             # `</think>` written (or never needed)
        self.buf = ""                          # text held back: a tag still arriving
        self.mode = "think" if thinking else "text"   # think | text | block (inside <tool_calls:S>) | call
        self.in_block = False                  # the open call came inside a <tool_calls:S> block
        self.call: list[str] = []              # the open call's text (its name and argument tags)
        self.opened: set[str] = set()          # tool names a call named
        self.emitted = False

    @property
    def held(self) -> str:
        return self.buf

    @property
    def clean(self) -> bool:
        """No tag and no call is held: a point the server may write into."""
        return not self.buf and self.mode not in ("block", "call")

    def feed(self, delta: str) -> str:
        self.buf += delta
        return self._run(final=False)

    def flush(self) -> str:
        """The end of the output: a call cut before its close is kept when its name and some argument closed."""
        out = self._run(final=True)
        if self.mode == "call":
            out += self._emit()
        if self.mode in ("block", "call"):
            self.mode = "text"
        return out

    def _run(self, final: bool) -> str:
        out: list[str] = []
        while self.buf:
            lt = self.buf.find("<")
            if lt < 0:
                self._text(self.buf, out)
                self.buf = ""
                break
            if lt:
                self._text(self.buf[:lt], out)
                self.buf = self.buf[lt:]
            marker = next((m for m in _MARKERS if self.buf.startswith(m)), None)
            if marker is not None:
                self.buf = self.buf[len(marker):]
                self._marker(marker, out)
                continue
            if not final and any(m.startswith(self.buf) for m in _MARKERS):
                break                          # it may still become a tag
            self._text("<", out)               # an ordinary '<'
            self.buf = self.buf[1:]
        return "".join(out)

    def _close(self, out: list[str]) -> None:
        if not self.closed:
            out.append(THINK_CLOSE)
            self.closed = True

    def _text(self, text: str, out: list[str]) -> None:
        if not text:
            return
        if self.mode == "call":
            self.call.append(text)
            return
        if self.mode == "block":
            if text.strip():                   # stray text between calls: shown, the block goes on
                out.append(text)
            return
        if self.mode == "think" and not self.closed:
            out.append(text)
            self.emitted = True
            return
        self._close(out)
        out.append(text)
        self.emitted = True

    def _marker(self, marker: str, out: list[str]) -> None:
        if marker in _ARGS:
            if self.mode == "call":
                self.call.append(marker)
            # outside a call an argument tag means nothing: dropped
        elif marker == THINK_END:
            if self.mode == "think":
                self._close(out)
                self.mode = "text"
            elif not self.closed:
                self._close(out)
        elif marker == CALLS:
            if self.mode == "call":            # the previous call's close was left out
                out.append(self._emit())
            if self.mode in ("think", "text"):
                self._close(out)
            self.mode, self.in_block = "block", True
        elif marker == CALL:
            if self.mode == "call":
                out.append(self._emit())
            elif self.mode in ("think", "text"):
                self._close(out)
                self.in_block = False
            self.mode, self.call = "call", []
        elif marker == CALL_END:
            if self.mode == "call":
                out.append(self._emit())
                self.mode = "block" if self.in_block else "text"
        elif marker == CALLS_END:
            if self.mode == "call":
                out.append(self._emit())
            if self.mode in ("block", "call"):
                self.mode, self.in_block = "text", False
        # END / START / MIDDLE end the turn (stop tokens: normally never in the text); a stray THINK is dropped

    def _emit(self) -> str:
        body, self.call = "".join(self.call), []
        name, text = _call_text(body, "\n\n" if self.emitted else "")
        if not name:
            return ""
        self.opened.add(name)
        self.emitted = True
        return text


class Hy4OutputParser(OutputParser):
    """OutputParser for Hy4: its tags are read as the template-form text they are."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hy4 = Hy4Translator(thinking=self.state == "reasoning")

    def _callable(self, name: str) -> bool:
        """A call the model opened with <tool_call:S> is a call, declared or not (as serve/ernie.py does)."""
        return super()._callable(name) or name in self.hy4.opened

    def feed(self, delta: str):
        return super().feed(self.hy4.feed(delta))

    def finish(self, reason: str | None = None):
        if reason not in (None, "stop") and self.hy4.held:
            self.hy4.buf = ""                  # cut inside a tag: not text the model meant
        rest = self.hy4.flush()
        out = super().feed(rest) if rest else []
        out += super().finish(reason)
        return out

    @property
    def clean(self) -> bool:
        return not self.buf and self.hy4.clean


def to_hy4_force(force: str | None) -> str | None:
    """forced_call's opening of a call in the Qwen form -> the same opening in Hy4's spelling (the block, the call
    tag and the name; the model writes the arguments and the close)."""
    if not force:
        return force
    at = force.find(FUNC_START)
    name = force[at + len(FUNC_START):] if at >= 0 else ""
    if name.endswith(">\n"):
        return CALLS + CALL + name[:-2]
    return CALLS + CALL


__all__ = ["Hy4Translator", "Hy4OutputParser", "render", "template_kwargs", "is_hy4_template", "to_hy4_force",
           "REASONING_CLOSE", "REASONING_WRAP_UP", "ANSWER_OPEN", "END", "START", "S"]
