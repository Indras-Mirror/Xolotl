"""The streaming output parser: JSON prefixes, code tracking and OutputParser."""
from __future__ import annotations

import json
import re

from serve.tool_calls import (CALL_END, CALL_START, FUNC_START, PARAM_END, THINK_END, THINK_QUOTE_WINDOW, Event,
                              ToolCall, _APOSTROPHE, _DQUOTE, _QUOTE_OPENERS, _decode_param, _may_reopen, _param_end_info,
                              _tail, _text_kinds, _tool_properties, call_end, hold_back, parse_tool_call)


class JsonPrefix:
    """A JSON value read as it streams. `safe` is the length of the longest prefix read so far that text appended after
    it closes into valid JSON without inventing a key or a value, and `closer` is that text: a point inside a string
    (not inside an escape), after a whole value, or right after an opening bracket. A dangling key, colon or comma and a
    number or literal not yet ended are not such points, so a value cut off there loses them (vLLM #53739). The value's
    own end is the last point: what follows it is not the value's."""

    _PLAIN = re.compile(r'[^"\\]*')
    _WORD = re.compile(r"[0-9A-Za-z.+-]*")

    def __init__(self):
        self.stack: list[str] = []      # the open containers, "{" or "["
        self.state = "value"            # value, first_key, first_value, key, colon, after, string, escape, unicode, end, bad
        self.key = False                # the string read is a key
        self.word = ""                  # a number or literal read so far
        self.hex = 0                    # digits of a \u escape read
        self.pos = 0                    # characters read
        self.safe = 0
        self.closer = ""

    def _mark(self, at: int, open_string: bool = False) -> None:
        self.safe = at
        self.closer = ('"' if open_string else "") + "".join("}" if c == "{" else "]" for c in reversed(self.stack))

    def _after_value(self, at: int) -> None:
        self.state = "after" if self.stack else "end"
        self._mark(at)

    def feed(self, text: str) -> None:
        base, i, n = self.pos, 0, len(text)
        self.pos += n
        while i < n and self.state not in ("end", "bad"):
            c, st = text[i], self.state
            if st == "string":
                j = self._PLAIN.match(text, i).end()
                if j > i:
                    i = j
                    if not self.key:
                        self._mark(base + i, True)
                elif c == '"':
                    i += 1
                    if self.key:
                        self.state = "colon"
                    else:
                        self._after_value(base + i)
                else:
                    self.state, i = "escape", i + 1
                continue
            if st == "escape":
                i += 1
                if c == "u":
                    self.state, self.hex = "unicode", 0
                    continue
                if c not in '"\\/bfnrt':
                    self.state = "bad"
                    continue
                self.state = "string"
                if not self.key:
                    self._mark(base + i, True)
                continue
            if st == "unicode":
                if c not in "0123456789abcdefABCDEF":
                    self.state = "bad"
                    continue
                i += 1
                self.hex += 1
                if self.hex == 4:
                    self.state = "string"
                    if not self.key:
                        self._mark(base + i, True)
                continue
            if st == "word":
                j = self._WORD.match(text, i).end()
                self.word += text[i:j]
                i = j
                if i < n:               # the word ended: a whole number or literal is a value
                    try:
                        json.loads(self.word)
                        self._after_value(base + i)
                    except ValueError:
                        self.state = "bad"
                continue
            if c in " \t\r\n":
                i += 1
                continue
            if st in ("value", "first_value"):
                if st == "first_value" and c == "]":
                    self.stack.pop()
                    self._after_value(base + i + 1)
                elif c in "{[":
                    self.stack.append(c)
                    self.state = "first_key" if c == "{" else "first_value"
                    self._mark(base + i + 1)
                elif c == '"':
                    self.state, self.key = "string", False
                    self._mark(base + i + 1, True)
                elif c in "-0123456789tfn":
                    self.state, self.word = "word", ""
                    continue
                else:
                    self.state = "bad"
                i += 1
            elif st in ("first_key", "key"):
                if st == "first_key" and c == "}":
                    self.stack.pop()
                    self._after_value(base + i + 1)
                elif c == '"':
                    self.state, self.key = "string", True
                else:
                    self.state = "bad"
                i += 1
            elif st == "colon":
                self.state = "value" if c == ":" else "bad"
                i += 1
            else:                       # after a value
                top = self.stack[-1]
                if c == ",":
                    self.state = "key" if top == "{" else "value"
                elif c == ("}" if top == "{" else "]"):
                    self.stack.pop()
                    self._after_value(base + i + 1)
                else:
                    self.state = "bad"
                i += 1


_BACKTICK_RUN = re.compile(r"`+")


class CodeTracker:
    """What the answer text that has gone out leaves open: a code fence, the current line, the backtick runs of the
    current paragraph, whether the current line is inside an indented code block, and the double quotes of the finished
    lines. A tag opening inside code is a quoted example, text."""

    fence, par_runs, par_open = "", 0, False
    _line_parts: list[str] | None = None
    _prev_blank, _indented = False, False
    fence_inherited = False       # the fence is the thinking's, still open where the answer began
    block_cont = False            # the answer wrote a line of that block (an indented one) since the thinking ended
    dquotes = 0                   # unescaped double quotes on the lines the text has finished

    @property
    def line(self) -> str:
        parts = self._line_parts
        if not parts:
            return ""
        if len(parts) > 1:
            joined = "".join(parts)
            parts[:] = [joined]
            return joined
        return parts[0]

    @line.setter
    def line(self, value: str) -> None:
        if self._line_parts is None:
            self._line_parts = [value] if value else []
        elif value:
            self._line_parts[:] = [value]
        else:
            self._line_parts.clear()

    def _reset_track(self, keep_fence: bool = False) -> None:
        """Forget the current line and the open spans; `keep_fence`: the fence the text is inside still holds, so the
        answer's fence lines pair up as the model wrote them. Such a fence is the thinking's and never hides a call."""
        self.fence = self.fence if keep_fence else ""
        self.fence_inherited = bool(self.fence)
        self._line_parts = []
        self.par_runs, self.par_open = 0, False
        self._prev_blank, self._indented = False, False
        self.block_cont = False
        self.dquotes = 0

    def _snap(self) -> tuple:
        return (self.fence, self.line, self.par_runs, self.par_open, self._prev_blank, self._indented,
                self.fence_inherited, self.block_cont, self.dquotes)

    def _restore(self, snap: tuple) -> None:
        self.fence, self.line, self.par_runs, self.par_open, self._prev_blank, self._indented, \
            self.fence_inherited, self.block_cont, self.dquotes = snap

    def _track(self, text: str) -> str:
        """Follow the answer text that has gone out: the open code fence (``` or ~~~), the current line, the runs of
        backticks the current paragraph holds, whether the run that opened the last one ended its line, and the
        unescaped double quotes of the finished lines. Returns the text."""
        if "\n" not in text:
            if text:
                buf_parts = self._line_parts
                if buf_parts is None:
                    self._line_parts = [text]
                else:
                    buf_parts.append(text)
            return text
        parts = text.split("\n")
        last = len(parts) - 1
        buf_parts = self._line_parts
        if buf_parts is None:
            buf_parts = self._line_parts = []
        for k in range(last):
            part = parts[k]
            if buf_parts:
                if part:
                    buf_parts.append(part)
                line = buf_parts[0] if len(buf_parts) == 1 else "".join(buf_parts)
                buf_parts.clear()
            else:
                line = part
            if '"' in line:
                self.dquotes += len(_DQUOTE.findall(line))
            s = line.lstrip()
            was_fenced = bool(self.fence)
            if self.fence:
                # CommonMark: a fence closes only against a line of at least as many of the same character as
                # opened it, with no trailing non-whitespace text (so ``` inside ```` or ```python cannot close it).
                run = len(s) - len(s.lstrip(self.fence[0]))
                closes = run >= len(self.fence) and not s[run:].strip()
                if closes and (not self.fence_inherited or self.block_cont):
                    # the thinking's block, picked up by the answer and closed where it wrote it. A bare marker
                    # after a line of the answer's own prose opens a block of its own instead.
                    self.fence, self.fence_inherited = "", False
                elif s[:3] in ("```", "~~~"):
                    # the answer opens a block of its own -- another character, or a marker behind which the
                    # thinking's abandoned fence was: this one is the model's, so a call inside is an example
                    opener = len(s) - len(s.lstrip(s[0]))
                    if (s[0] * 3) not in s[opener:]:
                        self.fence, self.fence_inherited = s[0] * opener, False
            elif s[:3] in ("```", "~~~"):
                run = len(s) - len(s.lstrip(s[0]))
                if (s[0] * 3) not in s[run:]:
                    self.fence, self.fence_inherited = s[0] * run, False
            elif not s:
                self.par_runs, self.par_open = 0, False   # a paragraph ends here
            elif "`" in line:
                # The runs of backticks pair up across the paragraph, and a span stays open only while the run that
                # opened it ENDED its line ("wrapped `example"). A run with text after it is a stray character:
                # counting every backtick of the paragraph read each later line as inline code and hid a real call.
                runs = self._backtick_runs(line)
                self.par_runs += runs
                if runs:                                  # a line without backticks does not move the last run
                    self.par_open = line.endswith("`")
            if self.fence_inherited and s:
                # a line of the block the answer picked up, or a line of the answer's own prose: only the first
                # lets a bare marker behind it close the thinking's block
                self.block_cont = line[:1].isspace()
            # An indented (four spaces or a tab) code block starts after a blank line and runs until a line that is
            # not indented; a call written in one is an example, not a call.
            if was_fenced or self.fence:
                self._prev_blank = self._indented = False
            elif not s:
                self._prev_blank = True
            elif line.startswith(("    ", "\t")):
                self._indented = self._prev_blank or self._indented
                self._prev_blank = False
            else:
                self._prev_blank = self._indented = False
        tail = parts[last]
        if tail:
            buf_parts.append(tail)
        return text

    @staticmethod
    def _backtick_runs(line: str) -> int:
        """How many runs of backticks the line holds: "a `b` c" has two, "``x``" has two, "``x" has one."""
        return len(_BACKTICK_RUN.findall(line)) if "`" in line else 0

    def _in_indented_block(self) -> bool:
        """The current line is part of an indented code block: four spaces or a tab, after a blank line or another such line."""
        return (self._prev_blank or self._indented) and self.line.startswith(("    ", "\t"))

    def _in_code(self, fences: bool = True) -> bool:
        """The text so far leaves the next character inside a code fence, an indented code block, or inline code. A
        fence the thinking left open does not count: that one is for pairing the answer's fence lines, and a call after
        it is the model's own."""
        if (fences and self.fence and not self.fence_inherited) or self._in_indented_block():
            return True
        line_runs = self._backtick_runs(self.line)
        if self.par_runs % 2 == 1 and self.par_open:
            return line_runs % 2 == 0
        return line_runs % 2 == 1

def ends_in_a_quote(parser) -> bool:
    """The answer so far ends just inside a quote the model opened: one quote character whose count on its line is
    odd. A quote that closes one, as at the end of an answer wrapped in quotes, opens nothing: a quote right after `.`,
    `!` or `?`, or a double quote after other text or alone on its line that pairs the answer's unescaped double
    quotes. After a space, a tab, `(`, `[`, `{`, `:`, `=` or `,` the line's own count decides, whatever came before.
    From the parser's `line` and `dquotes` (a parser without a `line` never ends in a quote). A turn-end marker coming
    inside the quote is the text the model writes about, not the end of its turn. An apostrophe inside a word is no
    quote at all: `It's called 'strata'` ends after the pair of quotes, not inside a third one."""
    line = getattr(parser, "line", "")
    if not line or line[-1] not in ('"', "'", "`"):
        return False
    quote = line[-1]
    if len(line) - len(line.rstrip(quote)) != 1:
        return False                                          # ``` or "" is no opening quote
    before = line[-2:-1]
    if quote != "`" and before in (".", "!", "?"):
        return False                                          # it closes the sentence's quote
    if (quote == '"' and before not in (*_QUOTE_OPENERS, "=", ",")
            and (getattr(parser, "dquotes", 0) + len(_DQUOTE.findall(line))) % 2 == 0):
        return False                                          # it closes a quote an earlier line opened
    # an apostrophe inside a word is no quote: "it's called 'strata'" holds ONE pair of quotes and an apostrophe, so
    # the line does not end inside a quote, and a turn-end marker there ends the turn.  Single quotes after a word
    # ("print(f'", "James'") still open one, as the line's own count says.
    counted = _APOSTROPHE.sub("", line) if quote == "'" else line
    return counted.count(quote) % 2 == 1


class OutputParser(CodeTracker):
    """Incremental parser of model text: feed deltas, get events; a split tag is held until complete."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.lead = False
        # A call written inside the thinking ends it (Qwen's own parsers take one). Text the model goes on to write
        # before its `</think>` is still its thinking, and that tag is not the answer's; the reply is past the thinking
        # all the same (the state is "content"), so a turn that ends on its call is not closed and written again.
        self.think_open = False      # a call ended the thinking before its `</think>`
        self.rtail = ""              # the last reasoning characters sent (the mention check's context)
        self.schemas = {t.get("name"): t for t in tools or []}
        # stream_tools: also report a call while it is written ("tool_start", "tool_args" pieces) before "tool_call"
        self.stream_tools = stream_tools
        self._reset_track()          # code fence, current line, backtick runs, indented-block state, double quotes
        self._reset_scan()

    trim_newlines = True        # newlines after </think> and before a call are not the answer's text (those after a call never are)
    think_close, call_open, call_close = THINK_END, CALL_START, CALL_END   # the tags as the fed text spells them
    # by_id: the tags are the Detokenizer's marks of control tokens, so each one is the model's token and text that
    # spells a tag is text: no tag is a mention (quoted or in code), a call opens on its tag and ends on the next close
    by_id = False

    _call_parts: list[str] | None = None
    _call_has_end: bool = False
    _call_check: bool = False
    _call_tail: str = ""
    _call_open_tail: str = ""
    _scan_tail: str | None = None
    _param_has_end: bool = False
    _param_wait_tags: bool = False
    _param_tail: str = ""

    def _reset_scan(self):
        self.sp = 0                  # consumed part of self.buf (the call body)
        self.ss = "name"             # name -> between -> str|raw -> ... -> done
        self.scall = None            # the ToolCall being streamed
        self.sfirst = True
        self.sval_started = False
        self.sdeclared = {}
        self.spname = ""
        self.svstart = 0
        self._call_parts = []
        self._call_has_end = False
        self._call_check = False
        self._call_tail = ""
        self._call_open_tail = ""
        self._scan_tail = None
        self._param_has_end = False
        self._param_wait_tags = False
        self._param_tail = ""

    @property
    def buf(self) -> str:
        if self._call_parts:
            self._buf += "".join(self._call_parts)
            self._call_parts.clear()
        return self._buf

    @buf.setter
    def buf(self, value: str) -> None:
        self._buf = value
        if self._call_parts:
            self._call_parts.clear()
        if self.state == "call":
            self._call_has_end = self.call_close in value
            self._call_check = self._call_has_end
            self._call_tail = _tail(value, self.call_close)
            self._call_open_tail = _tail(value, self.call_open)
            self._scan_tail = None
            rem = value[self.sp:]
            self._param_has_end = PARAM_END in rem
            self._param_wait_tags = False
            self._param_tail = rem[-(len(PARAM_END) - 1):]

    def _scan(self, final: bool = False) -> list[Event]:
        """Advance the streaming view of the call body."""
        if not final and self._param_wait_tags:
            return []
        out = []

        def args(s):
            if s:
                out.append(Event("tool_args", s, call=self.scall))
        while True:
            if self.ss == "done":
                return out
            if self.ss == "name":
                rest = self._scan_tail if self._scan_tail is not None else self.buf[self.sp:]
                a = rest.find("<function=")
                b = rest.find(">", a + 10) if a >= 0 else -1
                if b < 0:
                    return out
                name = rest[a + 10:b]
                self.scall = ToolCall(name=name, arguments={})
                self.sdeclared = _tool_properties(self.schemas.get(name))
                out.append(Event("tool_start", call=self.scall))
                args("{")
                self.sp += b + 1
                self.ss = "between"
                if self._scan_tail is not None:
                    self._scan_tail = rest[b + 1:]
            elif self.ss == "between":
                rest = self._scan_tail if self._scan_tail is not None else self.buf[self.sp:]
                stripped = rest.lstrip()
                self.sp += len(rest) - len(stripped)
                if self._scan_tail is not None:
                    self._scan_tail = stripped
                if stripped.startswith("<parameter="):
                    b = stripped.find(">")
                    if b < 0:
                        return out
                    pname = stripped[11:b]
                    args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                    self.sfirst = False
                    self.sp += b + 1
                    self.spname = pname
                    after_hdr = stripped[b + 1:]
                    text, null = _text_kinds(self.sdeclared.get(pname))
                    if text and not null:
                        args('"')
                        self.ss, self.sval_started = "str", False
                        self._param_has_end = False
                        self._param_wait_tags = False
                        self._scan_tail = after_hdr
                    else:
                        self.ss = "raw"
                        self._scan_tail = None
                        self._param_has_end = PARAM_END in after_hdr
                        self._param_wait_tags = False
                        self._param_tail = after_hdr[-(len(PARAM_END) - 1):]
                elif stripped.startswith("</function>"):
                    args("}")
                    self.sp += len("</function>")
                    self.ss = "done"
                    self._scan_tail = None
                    self._param_has_end = False
                    self._param_wait_tags = False
                    self._param_tail = ""
                else:
                    return out          # a tag still arriving: wait
            elif self.ss == "str":
                if not final and self._scan_tail is not None and not self._param_has_end:
                    rest = self._scan_tail
                    if not self.sval_started:
                        if not rest:
                            return out
                        if rest[0] == "\n":          # the leading newline is not part of the value
                            self.sp += 1
                            rest = rest[1:]
                        self.sval_started = True
                        self.svstart = self.sp
                    if PARAM_END not in rest:
                        safe = len(rest) - self._hold(rest, (PARAM_END,))
                        if safe > 0 and rest[safe - 1] == "\n":   # maybe the newline before </parameter>
                            safe -= 1
                        if safe > 0:
                            args(json.dumps(rest[:safe])[1:-1])
                            self.sp += safe
                            rest = rest[safe:]
                        self._scan_tail = rest
                        return out
                buf = self.buf
                rest = buf[self.sp:]
                if not self.sval_started:
                    if not rest:
                        return out
                    if rest[0] == "\n":          # the leading newline is not part of the value
                        self.sp += 1
                        rest = rest[1:]
                    self.sval_started = True
                    self.svstart = self.sp
                end, wait_tags = (_param_end_info(buf[self.svstart:], final=final, name=self.spname,
                                                  close=self.call_close, opener=self.call_open)
                                  if PARAM_END in rest else (-1, False))
                end = end - (self.sp - self.svstart) if end >= 0 else end
                if end >= 0:
                    value = rest[:end]
                    if value.endswith("\n"):
                        value = value[:-1]
                    args(json.dumps(value)[1:-1] + '"')
                    self.sp += end + len(PARAM_END)
                    self.ss = "between"
                    self._param_has_end = False
                    self._param_wait_tags = False
                    self._scan_tail = buf[self.sp:]
                    continue
                # an undecided </parameter> is held from its start
                safe = rest.find(PARAM_END) if end == -2 else len(rest) - self._hold(rest, (PARAM_END,))
                if safe > 0 and rest[safe - 1] == "\n":   # maybe the newline before </parameter>
                    safe -= 1
                if safe > 0:
                    args(json.dumps(rest[:safe])[1:-1])
                    self.sp += safe
                rem = buf[self.sp:]
                self._param_has_end = PARAM_END in rem
                self._param_wait_tags = bool(not final and end == -2 and wait_tags)
                self._param_tail = rem[-(len(PARAM_END) - 1):]
                self._scan_tail = None if self._param_has_end else rem
                return out
            elif self.ss == "raw":
                if not final and not self._param_has_end:
                    return out
                buf = self.buf
                rest = buf[self.sp:]
                prop = self.sdeclared.get(self.spname)
                keep_reopen = _may_reopen(prop, rest)
                end, wait_tags = (_param_end_info(rest, final=final, name=self.spname if keep_reopen else None,
                                                  close=self.call_close, opener=self.call_open)
                                  if PARAM_END in rest else (-1, False))
                if end < 0:
                    if not final:
                        if end == -1:
                            self._param_has_end = False
                            self._param_wait_tags = False
                            self._param_tail = rest[-(len(PARAM_END) - 1):]
                        elif wait_tags:
                            self._param_wait_tags = True
                            self._param_tail = rest[-(len(PARAM_END) - 1):]
                    return out
                value = rest[:end]
                if value.startswith("\n"):
                    value = value[1:]
                if value.endswith("\n"):
                    value = value[:-1]
                args(json.dumps(_decode_param(value, self.sdeclared.get(self.spname)), ensure_ascii=False))
                self.sp += end + len(PARAM_END)
                self.ss = "between"
                self._param_has_end = False
                self._param_wait_tags = False
                self._scan_tail = buf[self.sp:]
            else:
                return out

    def _close_scan(self) -> list[Event]:
        """Close the JSON of a streamed call that ended without a clean </function>."""
        out = []
        if self.scall is None or self.ss == "done":
            return out
        tail = ""
        if self.ss == "str":
            tail += '"'
        elif self.ss == "raw":
            tail += json.dumps(self.buf[self.sp:].strip("\n"))
        tail += "}"
        out.append(Event("tool_args", tail, call=self.scall))
        self.ss = "done"
        return out

    def _reasoning(self, text: str) -> Event:
        """A reasoning event for text going out; remembers its last characters for the mention check, and tracks its
        fences and inline spans: the thinking's own code decides whether a call opener in it is a quotation."""
        self.rtail = (self.rtail + text)[-THINK_QUOTE_WINDOW:] if text else self.rtail
        if text:
            self._track(text)
        return Event("reasoning", text)

    def _quoted_think_end(self, i: int) -> bool | None:
        """Whether the `</think>` at self.buf[i] is the model mentioning the tag while it thinks: inside a pair of
        quotes, right after a quote that opens a quotation, or after a typed `\\n` with a quote just before it, where
        the model writes about the tag and the real end is elsewhere. A quote that closes a sentence precedes the
        real end. None while the character after it has not arrived."""
        context = self.buf[:i] if i >= 2 else self.rtail + self.buf[:i]
        # A tag inside a quoted string the thinking opened on its line, as in a quoted test string, can sit far from
        # its opening quote. A backtick is no such sign: a real close often follows a stray one.
        line = (self.line + self.buf[:i]).split("\n")[-1]
        if line.strip(" \t") and not self.fence and any(line.count(q) % 2 == 1 for q in ('"', "'")):
            after_here = self.buf[i + len(self.think_close):]
            if not after_here or "\\n".startswith(after_here):
                return None                      # the typed escape, or the character behind it, has not arrived
            if after_here.startswith("\\n"):
                return True                      # a typed escape inside the string: the tag is the model writing about it
        before = context[-1:]
        if before not in ('"', "'", "`"):
            # a real end is followed by a line break, never by a typed escape
            if context[-2:] == "\\n" and any(c in ('"', "'", "`")
                                             for c in context[-THINK_QUOTE_WINDOW:]):
                after = self.buf[i + len(self.think_close):]
                if not after:
                    return None
                return after[0] not in "\r\n"
            return False
        after = self.buf[i + len(self.think_close):]
        if not after:
            return None
        if after[0] == before:                    # the tag inside a pair of quotes
            if before == "`":
                # a fence opening right behind the tag is the answer starting a code block, not a quotation:
                # "`30 2 * * 0 job`" + tag + "```" and "```" + tag + "```\n". While the run behind the tag is
                # shorter than three and nothing else has arrived, it may still be a pair of quotes.
                run = len(after) - len(after.lstrip("`"))
                if run == len(after) and run < 3:
                    return None
                if run >= 3:
                    return False
            return True
        # only a quote that opens a quotation quotes the tag; one that closes a sentence precedes the real end
        opens = context[-2:-1] in ("", "\n", *_QUOTE_OPENERS)
        return opens and after[0] not in "\r\n"

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        return hold_back(text, tags)

    def _call_end(self, final: bool) -> int:
        """Where the open call's body ends in self.buf (at its close tag); -1: not yet."""
        if self.by_id:
            return self.buf.find(self.call_close)
        return call_end(self.buf, final=final)

    def _open_call(self, i: int) -> None:
        """Enter the call whose opening tag is at self.buf[i]."""
        self.buf = self.buf[i + len(self.call_open):]
        self.state = "call"
        self._call_has_end = self.call_close in self._buf
        self._call_check = self._call_has_end
        self._call_tail = _tail(self._buf, self.call_close)
        self._call_open_tail = _tail(self._buf, self.call_open)
        self._scan_tail = self._buf

    def feed(self, delta: str, *, final: bool = False) -> list[Event]:
        if self.state == "call":
            if delta:
                chunk_end = self._call_tail + delta
                got_call_end = self.call_close in chunk_end
                if got_call_end:
                    self._call_has_end = True
                    self._call_check = True
                self._call_tail = _tail(chunk_end, self.call_close)
                chunk_open = self._call_open_tail + delta
                got_call_start = self.call_open in chunk_open
                if self._call_has_end and got_call_start:
                    self._call_check = True
                self._call_open_tail = _tail(chunk_open, self.call_open)
                self._call_parts.append(delta)
                if self.stream_tools:
                    if self._param_wait_tags:
                        pchunk = self._param_tail + delta
                        got_param_end = PARAM_END in pchunk
                        self._param_tail = pchunk[-(len(PARAM_END) - 1):]
                        if got_param_end or got_call_end or got_call_start:
                            self._param_wait_tags = False
                    elif self.ss == "raw":
                        if not self._param_has_end:
                            pchunk = self._param_tail + delta
                            if PARAM_END in pchunk:
                                self._param_has_end = True
                            self._param_tail = pchunk[-(len(PARAM_END) - 1):]
                    elif self._scan_tail is not None:
                        self._scan_tail += delta
                if not self.stream_tools and not final and not self._call_check:
                    return []
            elif not self.stream_tools and not final and not self._call_check:
                return []
        else:
            if self._call_parts:
                self._buf += "".join(self._call_parts)
                self._call_parts.clear()
            self._buf += delta
        out: list[Event] = []
        while True:
            if self.state == "reasoning" or (self.state == "content" and self.think_open):
                if self.lead:                                   # newlines after the call
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                i = self.buf.find(self.think_close)
                c = self.buf.find(self.call_open)
                if 0 <= c and (i < 0 or c < i):
                    # A call the model wrote inside its thinking ends the thinking, as Qwen's own parsers take one:
                    # at the start of a line, outside code, with the `\n<function=` behind it. A tag the thinking
                    # mentions in a sentence, in code, or without a name behind it is text the model writes about.
                    snap = self._snap()
                    self._track(self.buf[:c])
                    opens = not self._in_code() and not self.line.strip()
                    self._restore(snap)
                    rest = self.buf[c + len(self.call_open):].lstrip() if opens else ""
                    if opens and len(rest) < len(FUNC_START) and FUNC_START.startswith(rest):
                        return out                  # the name has not arrived: hold until it does
                    if not (opens and rest.startswith(FUNC_START)):
                        out.append(self._reasoning(self.buf[:c + len(self.call_open)]))
                        self.buf = self.buf[c + len(self.call_open):]
                        continue
                    if c:
                        out.append(self._reasoning(self.buf[:c]))
                    self.state, self.lead, self.think_open = "content", False, True
                    self._reset_track()
                    self._open_call(c)
                    continue
                if i < 0:
                    keep = self._hold(self.buf, (self.think_close, self.call_open))
                    if len(self.buf) > keep:
                        out.append(self._reasoning(self.buf[:len(self.buf) - keep]))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                quoted = False if self.by_id else self._quoted_think_end(i)
                if quoted is None:                   # held like a partial tag until the character after it is here
                    if i:
                        out.append(self._reasoning(self.buf[:i]))
                        self.buf = self.buf[i:]
                    return out
                if quoted:                           # a quoted tag is reasoning text
                    out.append(self._reasoning(self.buf[:i + len(self.think_close)]))
                    self.buf = self.buf[i + len(self.think_close):]
                    continue
                if i:
                    out.append(self._reasoning(self.buf[:i]))
                self.buf = self.buf[i + len(self.think_close):]
                self.state, self.lead, self.think_open = "content", self.trim_newlines, False
                # The answer's own text starts here; a fence the thinking ended inside still holds it, so the
                # answer's fence lines pair up as the model wrote them. `</think>` ends the thinking's last line: a
                # closing fence written right before it ("```</think>") closes.
                self._track("\n")
                self._reset_track(keep_fence=True)
            elif self.state == "content":
                if self.lead:                                   # newlines after </think> or a call
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                i = self.buf.find(self.call_open)
                if i < 0:
                    # hold a partial tag and the newlines before it: a following tool call drops them
                    j = len(self.buf) - self._hold(self.buf, (self.call_open,))
                    while self.trim_newlines and j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                # an opener inside a code fence or inline code is a quoted example: text, decided by the text before it.
                # A fence the thinking left open quotes nothing in the answer: a thinking cut inside a code block (at
                # its budget, or by the model) is followed by a real call far more often than the answer goes on in
                # that block to quote one, and the call went out as text (the agent stopped there). The answer's own
                # block, or a fence it closed after writing a line of the thinking's, counts again.
                if not self.by_id:
                    snap = self._snap()
                    self._track(self.buf[:i])
                    in_code = self._in_code()
                    self._restore(snap)
                    if in_code:
                        out.append(Event("content", self._track(self.buf[:i + len(self.call_open)])))
                        self.buf = self.buf[i + len(self.call_open):]
                        continue
                    rest = self.buf[i + len(self.call_open):].lstrip()
                    if len(rest) < len(FUNC_START) and FUNC_START.startswith(rest):
                        return out                  # the name has not arrived: hold until it does
                    if not rest.startswith(FUNC_START):
                        # a tag the answer names but no call follows: the text it writes, like a quoted one
                        out.append(Event("content", self._track(self.buf[:i + len(self.call_open)])))
                        self.buf = self.buf[i + len(self.call_open):]
                        continue
                if i and (self.buf[:i].strip() or not self.trim_newlines):
                    out.append(Event("content", self._track(self.buf[:i].rstrip("\n") if self.trim_newlines else self.buf[:i])))
                self._open_call(i)
            else:
                i = self._call_end(final) if self._call_has_end and (final or self._call_check) else -1
                if i < 0 and not final:
                    self._call_check = False
                if self.stream_tools:
                    if i >= 0:
                        # scan only the call, closed: its </tool_call> tells a quoted close inside a value
                        whole = self.buf
                        self._buf = whole[:i + len(self.call_close)]
                        self._scan_tail = None
                        self._param_has_end = True
                        self._param_wait_tags = False
                        out += self._scan(final=True)
                        out += self._close_scan()
                        self._buf = whole
                    else:
                        out += self._scan(final=final)
                if i < 0:
                    return out
                body = self.buf[:i]
                self._buf = self._buf[i + len(self.call_close):]
                name = body.strip()[len("<function="):].split(">", 1)[0]
                try:
                    call = parse_tool_call(body, self.schemas.get(name))
                except ValueError:
                    out.append(Event("reasoning" if self.think_open else "content", self.call_open + body + self.call_close))
                    self._reset_scan()
                    self.state, self.lead = "content", True
                    continue
                if self.scall is not None:
                    call.id = self.scall.id
                out.append(Event("tool_call", call=call))
                self._reset_scan()
                self.state, self.lead = "content", True

    def finish(self, capped: bool = False) -> list[Event]:
        """End of generation: flush what is held (an unterminated call becomes content; an announced one is left
        unfinished with no "tool_call").  `capped`: the token cap ended the output, so an unterminated call is cut,
        not text, and is dropped as the other dialects' parsers drop one."""
        out = self.feed("", final=True)
        if self.state == "call" and self.stream_tools and self.scall is not None:
            if self.ss == "done":               # only </tool_call> is missing
                try:
                    call = parse_tool_call(self.buf, self.schemas.get(self.scall.name))
                    call.id = self.scall.id
                except ValueError:
                    call = self.scall
                out.append(Event("tool_call", call=call))
            self.buf = ""
            self._reset_scan()
            return out
        if self.state == "call" and capped:
            self.buf, self.state = "", "content"
            self._reset_scan()
            return out
        thinks = self.state == "reasoning" or (self.state == "content" and self.think_open)
        if thinks and self.buf == self.think_close:     # the output ends on a held tag: the thinking's end
            self.buf, self.state, self.think_open = "", "content", False
        if self.buf:
            kind = "reasoning" if thinks else "content"
            text = self.buf if self.state != "call" else self.call_open + self.buf
            out.append(Event(kind, text))
            self.buf = ""
        return out
