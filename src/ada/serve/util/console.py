"""The server's console lines in the compact key=value style: `[server] <label>  <key=value ...>`."""
from __future__ import annotations

import os
import re
import sys

LABEL_WIDTH = 8

LEGEND = ("pp=prompt read  tg=generation  c=cached  acc=drafts accepted  dl=tokens per window  "
          "hit=expert cache  pcie=routed experts over PCIe  time=what the reply waited for")

RESET = "\x1b[0m"
ANSI = {"secondary": "\x1b[90m", "value": "\x1b[39m", "accent": "\x1b[1;96m", "ok": "\x1b[1;92m", "warn": "\x1b[1;93m",
        "err": "\x1b[1;91m", "dim": "\x1b[90m", "label": "\x1b[1m"}

# Semantic colors from web/app.css. Keep ordinary values on the terminal's foreground.
TRUECOLOR = {
    "accent": "\x1b[1;38;2;255;122;61m",
    "ok": "\x1b[1;38;2;163;184;75m",
    "warn": "\x1b[1;38;2;233;195;65m",
    "err": "\x1b[1;38;2;217;58;91m",
    "dim": "\x1b[38;2;126;137;147m",
    "secondary": "\x1b[38;2;167;176;184m",
    "value": "\x1b[38;2;233;236;238m",
    "label": "\x1b[1;38;2;233;236;238m",
}

_SERVER = "[server]"
_SERVER_PREFIX = _SERVER + " "
_LOAD_HEAD = "loading model weights"
_OUTCOME = {"stop": "ok", "length": "warn", "error": "err"}

# Restrict field styling to generated keys. Only request lines emphasize slot ids and rates.
_KEY = re.compile(r"(?<!\S)[a-zA-Z][\w-]*=")
_REQUEST_FIELD = re.compile(_KEY.pattern + r"|(?<!\S)(?:s(?:\d+|\?)|\d+(?:\.\d+)?t/s)(?!\S)")
_LOADED_KEY = re.compile(r"(?:^|(?<=GiB ))([^=]+?=)(?=\d+\.\d+GiB\b)")
_DONE = re.compile(r"^(s(?:\d+|\?)) (done)(  .*)$")
_END = re.compile(r"(?<!\S)end=(\S+)")
_READ = re.compile(r"^(s(?:\d+|\?)) (read)(  .*)$")
_TAGGED = re.compile(r"^([a-z]{2,8})( +)(.*)$")
_MODEL = re.compile(r"^(\S(?:.*?\S)?)( {2,})(.+)$")
_LOAD_TARGET_BAR = re.compile(r"^(\S+)( +)(\[[=> ]*.*)$")
_LOAD_BAR_TAIL = re.compile(r"^(\[)([=> ]*)(])?(.*)$")
_LOAD_COUNT_RATE = re.compile(r"^( +\d+\.\d+(?:/\d+\.\d+)? GiB)(  \d+ MB/s)?$")
_LOAD_NO_BAR = re.compile(r"^(.*?)(  +\d+\.\d+ GiB)(  \d+ MB/s)?$")
_LOAD_SHARE = re.compile(r"^(.*?)( +)(\d+\.\d+/\d+\.\d+)( *)$")


def tagged(label: str, text: str) -> str:
    """A startup line: the label padded to a column, then the text."""
    return f"[server] {label:<{LABEL_WIDTH}} {text}"


def palette() -> dict[str, str]:
    return TRUECOLOR if os.environ.get("COLORTERM", "").lower() in ("truecolor", "24bit") else ANSI


def color_on(stream=None) -> bool:
    """Check the destination so redirected output and TERM=dumb stay plain."""
    if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
        return False
    try:
        return (sys.stdout if stream is None else stream).isatty()
    except (AttributeError, ValueError):
        return False


def _wrap(text: str, role: str, colors: dict[str, str]) -> str:
    return colors[role] + text + RESET if text else ""


def _paint_fields(text: str, colors: dict[str, str], *, request: bool = False) -> str:
    def highlight(match: re.Match) -> str:
        return _wrap(match[0], "dim" if match[0].endswith("=") else "label", colors)

    return (_REQUEST_FIELD if request else _KEY).sub(highlight, text)


def _style_load_stage(text: str, colors: dict[str, str]) -> str:
    if not text:
        return ""
    m = _LOAD_SHARE.match(text)
    if m:
        return _wrap(m[1], "label", colors) + m[2] + _wrap(m[3], "value", colors) + m[4]
    stripped = text.rstrip(" ")
    return _wrap(stripped, "label", colors) + text[len(stripped):]


def _style_bar_tail(text: str, colors: dict[str, str]) -> str:
    m = _LOAD_BAR_TAIL.match(text)
    if not m:
        return text
    parts = [_wrap(m[1], "dim", colors), _wrap(m[2], "accent", colors)]
    if m[3]:
        parts.append(_wrap(m[3], "dim", colors))
    rest = m[4]
    if rest:
        cm = _LOAD_COUNT_RATE.match(rest)
        if cm:
            parts.append(_wrap(cm[1], "label", colors))
            if cm[2]:
                parts.append(_wrap(cm[2], "secondary", colors))
        else:
            parts.append(_wrap(rest, "label", colors))
    return "".join(parts)


def _style_load_line(body: str, colors: dict[str, str]) -> str:
    if _LOAD_HEAD.startswith(body):
        head = body[:7]
        rest = body[7:]
        return _wrap(head, "accent", colors) + _wrap(rest, "secondary", colors)
    if body.startswith(_LOAD_HEAD):
        out = [_wrap("loading", "accent", colors), _wrap(" model weights", "secondary", colors)]
        rest = body[len(_LOAD_HEAD):]
        if rest.startswith(": "):
            out.append(_wrap(": ", "secondary", colors))
            rest = rest[2:]
        elif rest == ":":
            out.append(_wrap(":", "secondary", colors))
            return "".join(out)
        if "[" in rest:
            idx = rest.index("[")
            out.append(_style_load_stage(rest[:idx], colors))
            out.append(_style_bar_tail(rest[idx:], colors))
            return "".join(out)
        nb = _LOAD_NO_BAR.match(rest)
        if nb:
            out.append(_style_load_stage(nb[1], colors))
            out.append(_wrap(nb[2], "label", colors))
            if nb[3]:
                out.append(_wrap(nb[3], "secondary", colors))
            return "".join(out)
        out.append(_style_load_stage(rest, colors))
        return "".join(out)
    tm = _LOAD_TARGET_BAR.match(body)
    if tm:
        return _wrap(tm[1], "label", colors) + tm[2] + _style_bar_tail(tm[3], colors)
    return body


def style_line(line: str, colors: dict[str, str], *, has_erase: bool = False) -> str:
    """Style one plain `[server] ` line by its shape. Non-server lines are returned unchanged."""
    if not line.startswith(_SERVER_PREFIX):
        return line
    prefix = _wrap(_SERVER, "dim", colors) + " "
    body = line[len(_SERVER_PREFIX):]
    if not body:
        return prefix

    # Request completion: `[server] s1 done  pp=... end=stop ...`
    m = _DONE.match(body)
    if m:
        slot, _, tail = m.groups()
        end_m = _END.search(tail)
        family = _OUTCOME.get(end_m[1], "label") if end_m else "label"
        if end_m:
            styled_tail = (
                _paint_fields(tail[:end_m.start()], colors, request=True)
                + _wrap("end=", "dim", colors)
                + _wrap(end_m[1], family, colors)
                + _paint_fields(tail[end_m.end():], colors, request=True)
            )
        else:
            styled_tail = _paint_fields(tail, colors, request=True)
        return prefix + _wrap(slot, "label", colors) + " " + _wrap("done", family, colors) + styled_tail

    # Prompt read progress: `[server] s1 read  pp=...`
    m = _READ.match(body)
    if m:
        slot, _, tail = m.groups()
        return prefix + _wrap(slot, "label", colors) + " " + _wrap("read", "accent", colors) + _paint_fields(tail, colors, request=True)

    # Live generation status: `[server] live | s1 tg=... | total ...`
    if body.startswith("live | "):
        return prefix + _wrap("live", "accent", colors) + _paint_fields(body[4:], colors, request=True)

    # Load progress bar (full or clipped to terminal width)
    if body.startswith(_LOAD_HEAD) or (has_erase and _LOAD_HEAD.startswith(body)) or _LOAD_TARGET_BAR.match(body):
        return prefix + _style_load_line(body, colors)

    # Engine log path: keep the path plain even if it contains `=`
    if body.startswith("engine log: "):
        return prefix + _wrap("engine log:", "label", colors) + body[len("engine log:"):]

    # Startup tagged lines: `[server] <label><pad><text>` (padded to LABEL_WIDTH + 1)
    m = _TAGGED.match(body)
    if m:
        label, pad, text = m.groups()
        if (len(label) < LABEL_WIDTH and len(label) + len(pad) == LABEL_WIDTH + 1) or (
            label in ("planning", "starting") and pad == " "
        ):
            role = "ok" if label in ("ready", "loaded") else "label"
            if label == "loaded" and "  " in text:
                head, sep, split = text.partition("  ")
                styled_text = head + sep + _LOADED_KEY.sub(lambda x: _wrap(x[1], "dim", colors), split)
            else:
                styled_text = _paint_fields(text, colors)
            return prefix + _wrap(label, role, colors) + pad + styled_text

    # Model startup line: `[server] <Model Name>  <key=val ...>`
    m = _MODEL.match(body)
    if m and _KEY.search(m[3]):
        name, pad, items = m.groups()
        return prefix + _wrap(name, "accent", colors) + pad + _paint_fields(items, colors)

    # Any other `[server]` line: dim the prefix and any `key=` fields
    return prefix + _paint_fields(body, colors)
