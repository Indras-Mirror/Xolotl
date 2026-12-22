"""Tool-call markup in the answer that never became a call: detected, reported, and written once more.

A reply can end in `<tool_call>` markup the parser read as text: a name that is no tool, a block cut off, or a block
inside a code fence the reply left open.  The client then gets markup where it expected a call, and an agent loop stops
there.  The hold below keeps the answer's text from such an opener until the reply shows whether it was a call, so the
reply's end can be written again in place of it (`tool_retry_note`), and the tail is named in the request's done line
when it cannot be.
"""
from __future__ import annotations

import re

from serve.frontend import CALL_END, CALL_START, FUNC_END, FUNC_START, Event

TOOL_RETRY_MIN_ROOM = 64        # output tokens the retry needs after its note
_OPENER = re.compile(r"<tool_call>|<function=")
_CLOSE_TAIL = max(len(CALL_END), len(FUNC_END)) - 1


def _line_start(text: str, at: int) -> bool:
    if at > len(text):
        at = len(text)
    if at <= 0:
        return True
    prev = text[at - 1]
    if prev == "\n":
        return True
    if prev != " " and prev != "\t":
        return False
    nl = text.rfind("\n", 0, at)
    start = nl + 1
    if text[start] != " " and text[start] != "\t":
        return False
    return not text[start:at].strip(" \t")


def _last_line_start(text: str, needle: str, start: int, end: int) -> int:
    """Rightmost index in [start, end) where `needle` starts at a line start in `text` (-1: none)."""
    pos = text.rfind(needle, start, end)
    while pos >= 0:
        if _line_start(text, pos):
            return pos
        pos = text.rfind(needle, start, pos)
    return -1


def markup_names(text: str) -> list[str]:
    """The tool names written in `<function=NAME>` openers of a piece of text."""
    return [m.group(1).strip() for m in re.finditer(r"<function=([^<>\n]+?)>", text)]


def dead_markup_tail(text: str) -> tuple[int, str] | None:
    """The tool-call markup a reply's text ends in: (where the run of blocks at the end starts, why it is no call), or
    None when the text does not end in one.  A block opens with `<tool_call>` (or a bare `<function=`) at the start of a
    line; the reason is "cut_off" (no closer), "unreadable" (it closed and the parser read no call), or "fence" (a code
    fence the reply left open around it, so the parser took it for an example).  Text after a block's closer means the
    reply went on: None."""
    s = text.rstrip()
    start, reason, end = None, None, len(s)
    while True:
        if reason is not None and not (s.endswith(CALL_END, 0, end) or s.endswith(FUNC_END, 0, end)):
            break
        iw = _last_line_start(s, CALL_START, 0, end)
        ib = _last_line_start(s, FUNC_START, iw + 1, end)
        bare = ib >= 0 and (iw < 0 or s.find(CALL_END, iw, ib) >= 0)
        i = ib if bare else iw
        if i < 0:
            break
        closer = FUNC_END if bare else CALL_END
        k = s.find(closer, i, end)
        if k >= 0 and k + len(closer) < end:
            break                                   # the block closed and text follows it: not the reply's end
        closed = k >= 0
        if reason is None:
            reason = "unreadable" if closed or s.endswith(FUNC_END, i, end) else "cut_off"
        elif not closed:
            break                                   # an unclosed block before the last one: the run starts after it
        start = i
        end = i
        while end > 0 and s[end - 1].isspace():
            end -= 1
    if start is None:
        return None
    if s.count("```", 0, start) % 2:
        return start, "fence"                       # the reply left a code fence open: the block is inside it
    return start, reason


def tool_retry_note(reason: str, names: list[str], declared: list[str]) -> str:
    """The user turn the one retry reads: why the call was not run, the tools that exist, and the form to write."""
    what = {"rejected": "it names " + ", ".join(f"`{x}`" for x in names) + ", which is not one of the tools you can call",
            "fence": "it was written inside a code fence that was never closed, so it was read as an example",
            "cut_off": "it was cut off before its end",
            "unreadable": "it is not in a form that can be read"}.get(reason, "it is not in a form that can be read")
    listed = ", ".join(declared[:40]) + (f" and {len(declared) - 40} more" if len(declared) > 40 else "")
    example = f"{CALL_START}\n{FUNC_START}TOOL_NAME>\n<parameter=PARAMETER_NAME>\nvalue\n</parameter>\n{FUNC_END}\n{CALL_END}\n"
    return (f"[Xolotl server] Your last reply ended with a tool call that was not run: {what}. The tools you can call "
            f"are: {listed}. Write the call again, on a line of its own and outside any code fence, in this form:\n"
            f"{example}"
            "or answer in plain text if no tool is needed.")


class ToolMarkupHold:
    """The answer's text from a tool-call opener at the start of a line is held back until the reply goes on past the
    block (then it goes out as it is) or ends in it (then the server may write the reply's end again, once, in place of
    it).  Disarmed it holds nothing; it always keeps the text it sent, for the done line's report."""

    def __init__(self, armed: bool):
        self.armed = armed
        self.held: list[Event] = []
        self._text_parts: list[str] = []
        self._close_tail = ""
        self.closed = False                # a closer is in the held text
        self.sent: list[str] = []
        self.prev = ""                     # the last characters sent (a line start at the reply's start)
        self.fences = 0                    # ``` marks sent so far
        self.calls = False                 # a tool call came out: the reply does not end in dead markup

    @property
    def text(self) -> str:
        parts = self._text_parts
        if not parts:
            return ""
        if len(parts) > 1:
            joined = "".join(parts)
            parts[:] = [joined]
            return joined
        return parts[0]

    @text.setter
    def text(self, value: str) -> None:
        if value:
            self._text_parts[:] = [value]
            self._close_tail = value[-_CLOSE_TAIL:]
        else:
            self._text_parts.clear()
            self._close_tail = ""

    def _send(self, ev: Event) -> Event:
        if ev.text:
            self.sent.append(ev.text)
            self.prev = (self.prev + ev.text)[-16:]
            self.fences += ev.text.count("```")
        return ev

    def _opener(self, text: str) -> int:
        """Where a call opener at the start of a line, outside a fence, begins in `text` (-1: none)."""
        if "<" not in text:
            return -1
        for m in _OPENER.finditer(text):
            at = m.start()
            seen = self.prev + text[:at] if at else self.prev
            if _line_start(seen, len(seen)) and (self.fences + text.count("```", 0, at)) % 2 == 0:
                return at
        return -1

    def push(self, evs: list) -> list:
        out = []
        for ev in evs:
            if ev.kind != "content":
                if ev.kind in ("tool_start", "tool_call"):
                    self.calls = True
                out += self.release()
                out.append(ev)
                continue
            text = ev.text or ""
            if not self.held:
                at = self._opener(text) if self.armed and text else -1
                if at < 0:
                    out.append(self._send(ev))
                    continue
                if at:
                    out.append(self._send(Event("content", text[:at])))
                ev, text = Event("content", text[at:]), text[at:]
            self.held.append(ev)
            if text:
                self._text_parts.append(text)
            if not self.closed:                         # until a closer arrives the block is open: held, no scan
                near = self._close_tail + text
                self.closed = CALL_END in near or FUNC_END in near
                self._close_tail = near[-_CLOSE_TAIL:]
            if self.closed and text.strip() and dead_markup_tail(self.text) is None:
                out += self.release()                   # text after the block: the reply goes on
        return out

    def split(self, at: int) -> list:
        """Release the held text up to `at` (the answer's own prose before the markup that is no call) and keep the rest
        held, for the retry that writes the reply's end again."""
        out, taken, rest = [], 0, []
        for i, ev in enumerate(self.held):
            text = ev.text or ""
            if taken + len(text) <= at:
                out.append(self._send(ev))
                taken += len(text)
                continue
            head, tail = text[:at - taken], text[at - taken:]
            if head:
                out.append(self._send(Event("content", head)))
            rest = ([Event("content", tail)] if tail else []) + self.held[i + 1:]
            break
        self.held = rest
        self.text = self.text[at:]
        self.closed = CALL_END in self.text or FUNC_END in self.text
        return out

    def release(self) -> list:
        evs, self.held, self.closed = self.held, [], False
        self._text_parts.clear()
        self._close_tail = ""
        return [self._send(ev) for ev in evs]

    def drop(self) -> str:
        """The held text, dropped: the reply's end is written again in its place."""
        text = self.text
        self.held, self.closed = [], False
        self._text_parts.clear()
        self._close_tail = ""
        return text

    def reply_text(self) -> str:
        return "".join(self.sent)
