"""Text-only layer between API clients and the engine (no model, no GPU).

  * Normalizes OpenAI and Anthropic requests into the chat template's message form.
  * Renders the model's Jinja chat template as Hugging Face does.
  * Parses streamed output into reasoning, content and `<tool_call><function=NAME><parameter=P>...` tool calls,
    never emitting a partial tag.
"""
from __future__ import annotations

import functools
import json
import re
import threading
from collections import OrderedDict
from pathlib import Path

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

from serve.api.documents import expand_documents, has_document
from serve.output_parser import CodeTracker, JsonPrefix, OutputParser, ends_in_a_quote  # noqa: F401
from serve.tool_calls import (CALL_END, CALL_START, FUNC_END, FUNC_START, PARAM_END, PARAM_START,  # noqa: F401
                              THINK_END, THINK_QUOTE_WINDOW, Event, ToolCall, _APOSTROPHE, _DQUOTE, _QUOTE_OPENERS,
                              _QUOTED_OPEN, _closes_again, _decode_param, _deref, _full_close_end, _hold_prefixes,
                              _is_string_choice_union, _param_end_info, _string_object_union, _tail, _text_kinds, _tool_properties,
                              _union_variants, call_end, forced_call, hold_back, param_end, parse_tool_call,
                              tool_choice_of)


# ------------------------------------------------------------------------------------------------ template
class TemplateRequestError(jinja2.exceptions.TemplateError, ValueError):
    """The template refused the messages; a ValueError so the client gets a 400 with its message."""


class _Generation(Extension):
    """transformers' `{% generation %}` block (it marks the assistant's tokens for training masks): its body renders as
    it is."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

    def _body(self, caller):
        return caller()


class ChatTemplate:
    """The model's chat template, rendered with the Jinja settings of transformers' apply_chat_template."""

    @classmethod
    def from_file(cls, path: str | Path) -> "ChatTemplate":
        return cls(Path(path).read_text(encoding="utf-8"))

    def __init__(self, source: str):
        def raise_exception(message):
            raise TemplateRequestError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=["jinja2.ext.loopcontrols", _Generation])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.source = source
        self.template = env.from_string(self.source)

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                    **kwargs)


# ------------------------------------------------------------------------------------------------ requests
class TextParts(str):
    """Message text joined from several text parts, as every template reads it; `parts` keeps them for an encoder that
    tokenizes each part on its own (Qwen4's)."""
    parts: tuple[str, ...] = ()

    def __new__(cls, parts: list[str]):
        text = super().__new__(cls, "".join(parts))
        text.parts = tuple(parts)
        return text


def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    elif not isinstance(content, list):
        raise ValueError("content must be a string, list, or object")
    out = []
    for part in content:
        if isinstance(part, dict) and part.get("type") in ("text", "input_text", None):
            text = part.get("text")
            if text is not None and not isinstance(text, str):
                raise ValueError("content text must be a string")
            out.append(text or "")
    return TextParts(out) if len(out) > 1 else "".join(out)


IMAGE_PARTS = ("image_url", "input_image", "image")
VIDEO_PARTS = ("video_url", "input_video", "video")
AUDIO_PARTS = ("input_audio", "audio_url", "audio")
VIDEO_OPTIONS = ("fps", "max_frames")         # a video part's own sampling, as vLLM takes them

# client spellings of a thinking level -> minimal, low, medium, high, max or none; a dialect says what its template takes
# for each (minimal is thinking off for a template with no such level: Service.thinking_kwargs)
EFFORT = {"none": None, "off": None, "minimal": "minimal", "disabled": None, "false": None, "no_think": None,
          "low": "low", "medium": "medium", "high": "high", "xhigh": "max", "max": "max", "maximum": "max"}
EFFORT_TIERS = ("max", "xhigh", "high", "medium", "low", "minimal")   # the tiers a client names, highest first


def effort_kwargs(value) -> dict:
    """A client's reasoning effort as template kwargs; unknown values are a 400."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key.isdigit() and 1 <= int(key) <= 100:   # the dialect takes a number or refuses it
        return {"reasoning_effort": int(key)}
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium, high or max")
    level = EFFORT[key]
    return {"enable_thinking": False} if level is None else {"reasoning_effort": level}


def budget_effort(tokens) -> dict:
    """A thinking budget in tokens (Anthropic's budget_tokens, llama.cpp's reasoning_budget) -> a level: up to 2048
    low, up to 8192 medium, else high."""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    return {"reasoning_effort": "low" if n <= 2048 else "medium" if n <= 8192 else "high"}


def llama_budget(value) -> dict:
    """llama.cpp's reasoning_budget as template kwargs: 0 is thinking off, -1 (any negative) is unbounded, which
    asks for the model's highest effort, N > 0 is a token budget, and names a level as Anthropic's budget does.
    The token cap itself is the service's (Service.reasoning_budget)."""
    if value is None:
        return {}
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"reasoning_budget: expected a whole number (0 = off, -1 = unbounded), not {value!r}")
    if value == 0:
        return {"enable_thinking": False}
    return {"reasoning_effort": "max"} if value < 0 else budget_effort(value)


def preserve_kwargs(value) -> dict:
    """llama.cpp's chat_template_kwargs.preserve_reasoning: keep earlier turns' thinking in the prompt."""
    if value is None:
        return {}
    if not isinstance(value, bool):
        raise ValueError(f"preserve_reasoning: expected true or false, not {value!r}")
    return {"preserve_reasoning": value}


def _has_image(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS + VIDEO_PARTS + AUDIO_PARTS
                                             for p in content)


def _image_source(part: dict) -> str:
    """An image part's source as a data: URL, http(s) URL or local path (OpenAI, Responses and Anthropic shapes)."""
    if part.get("type") == "image":
        src = part.get("source") if isinstance(part.get("source"), dict) else {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _video_source(part: dict) -> str:
    """A video part's source as a data: URL, http(s) URL or local path: OpenAI's video_url (a string or {"url"}),
    llama.cpp's input_video ({"url"} or {"data", "format"}), the Responses API's input_video with a video_url string,
    and the Anthropic-style video block (a "source" of type base64 or url, as an image block's)."""
    if part.get("type") == "video" and part.get("source") is not None:
        src = part.get("source")
        if isinstance(src, str):
            return src
        src = src if isinstance(src, dict) else {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'video/mp4')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("video_url")
    if url is None and isinstance(part.get("input_video"), dict):
        iv = part["input_video"]
        if iv.get("data"):
            return f"data:video/{iv.get('format') or 'mp4'};base64,{iv['data']}"
        url = iv.get("url")
    if isinstance(url, dict):
        url = url.get("url")
    return url if isinstance(url, str) else ""


def _audio_source(part: dict) -> str:
    """A sound part's source as a data: URL, http(s) URL or local path: OpenAI's input_audio ({"data", "format"} or
    {"url"}), an audio_url (a string or {"url"}), and the Anthropic-style audio block (a "source" of type base64 or url)."""
    src = part.get("source")
    if part.get("type") == "audio" and src is not None:
        if isinstance(src, str):
            return src
        src = src if isinstance(src, dict) else {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'audio/wav')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("audio_url")
    if url is None and isinstance(part.get("input_audio"), dict):
        ia = part["input_audio"]
        if ia.get("data"):
            return f"data:audio/{ia.get('format') or 'wav'};base64,{ia['data']}"
        url = ia.get("url")
    if isinstance(url, dict):
        url = url.get("url")
    return url if isinstance(url, str) else ""


def _audio_item(part: dict) -> dict:
    """The template's sound item."""
    return {"type": "audio", "source": _audio_source(part)}


def _video_item(part: dict) -> dict:
    """The template's video item: its source and the sampling the part asks for (on the part or in video_url)."""
    item = {"type": "video", "source": _video_source(part)}
    holders = [part] + [part[k] for k in ("video_url", "input_video") if isinstance(part.get(k), dict)]
    for key in VIDEO_OPTIONS:
        for h in holders:
            if h.get(key) is not None:
                item[key] = h[key]
                break
    return item


def _parts_of(content):
    """The one form of message and tool result content in every API: a string without images or videos, else its list
    of text, image and video items. Documents become their text and page images first."""
    if isinstance(content, dict):
        content = [content]
    elif content is not None and not isinstance(content, (str, list)):
        raise ValueError("content must be a string, list, or object")
    if has_document(content):
        content = expand_documents(content)
    if not _has_image(content):
        return _text_of(content)
    items = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in IMAGE_PARTS:
            items.append({"type": "image", "source": _image_source(part)})
        elif part.get("type") in VIDEO_PARTS:
            items.append(_video_item(part))
        elif part.get("type") in AUDIO_PARTS:
            items.append(_audio_item(part))
        elif part.get("type") in ("text", "input_text", None) and "text" in part:
            text = part.get("text")
            if text is not None and not isinstance(text, str):
                raise ValueError("content text must be a string")
            items.append({"type": "text", "text": text or ""})
    return items


def images_of(messages: list[dict]) -> list[str]:
    """The image sources of the conversation in prompt order."""
    return [item["source"] for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") == "image"]


def media_of(messages) -> list[dict]:
    """The image, video and sound items of the conversation in prompt order, each with the role of its message."""
    return [dict(item, role=m.get("role")) for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") in ("image", "video", "audio")]


# Literal think and vision tags in message text must stay plain text, but the tokenizer would turn them into
# special tokens. Before rendering they are swapped for these private-use marks and encoded as ordinary text.
THINK_TAGS = {"<think>": "\U000F0E01", "</think>": "\U000F0E02"}
# vision markers are special only where the template writes them for an image item
VISION_TAGS = {"<|vision_start|>": "\U000F0E03", "<|image_pad|>": "\U000F0E04", "<|vision_end|>": "\U000F0E05",
               "<|video_pad|>": "\U000F0E06"}
# The tool-call tags are special tokens the tokenizer matches in any text; a quoted one would hand the model the real
# marker. An assistant message keeps its own, since a client replaying raw call text sends the tokens the model wrote.
TOOL_LITERAL_TAGS = {"</tool_call>": "\U000F0E07", "<tool_call>": "\U000F0E08", "<tool_response>": "\U000F0E09",
                     "</tool_response>": "\U000F0E0A"}
LITERAL_TAGS = {**THINK_TAGS, **VISION_TAGS, **TOOL_LITERAL_TAGS}
THINK_MARKS = {v: k for k, v in LITERAL_TAGS.items()}
CONTROL_MARK0 = 0xF0E10      # control-token marks start here


def literal_tags(controls) -> dict[str, str]:
    """LITERAL_TAGS plus a mark for each control token's text in `controls`, longest first like the tokenizer."""
    tags = {**LITERAL_TAGS, **{c: chr(CONTROL_MARK0 + k) for k, c in enumerate(c for c in controls
                                                                                if c not in LITERAL_TAGS)}}
    return dict(sorted(tags.items(), key=lambda t: -len(t[0])))


def _common_prefix(words: list[str]) -> str:
    prefix = words[0]
    for w in words[1:]:
        while prefix and not w.startswith(prefix):
            prefix = prefix[:-1]
        if not prefix:
            break
    return prefix


def _trie_regex(words: list[str]) -> re.Pattern[str]:
    """Compile a prefix-factored regex matching any non-empty literal in `words`."""
    trie: dict = {}
    for w in words:
        cur = trie
        for ch in w:
            cur = cur.setdefault(ch, {})
        cur[""] = None

    def emit(node: dict) -> str:
        if "" in node and len(node) == 1:
            return ""
        alts = []
        for ch, sub in node.items():
            if ch == "":
                continue
            s = ch
            while len(sub) == 1 and "" not in sub:
                c2, sub = next(iter(sub.items()))
                s += c2
            alts.append(re.escape(s) + emit(sub))
        if "" in node:
            return "(?:" + "|".join(alts) + ")?"
        return alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"

    return re.compile(emit(trie))


def _can_single_pass(items: tuple[tuple[str, str], ...]) -> bool:
    """True when single-pass regex substitution is guaranteed identical to sequential str.replace for `items`."""
    tags = [t for t, _ in items]
    marks = [m for _, m in items]
    if any(not t for t in tags) or any(not m for m in marks):
        return False
    tag_chars = set("".join(tags))
    if any(ch in tag_chars for m in marks for ch in m):
        return False
    # Check whether any tag is a proper substring of another tag.
    tag_set = set(tags)
    lens = sorted({len(t) for t in tags})
    for t in tags:
        lt = len(t)
        for l in lens:
            if l >= lt:
                break
            for p in range(lt - l + 1):
                if t[p:p + l] in tag_set:
                    return False
    # Check whether a non-empty proper suffix of one tag equals a proper prefix of a different tag.
    prefixes: dict[str, int] = {}
    for idx, t in enumerate(tags):
        for k in range(1, len(t)):
            p = t[:k]
            prefixes[p] = idx if p not in prefixes else -1
    for idx, t in enumerate(tags):
        lt = len(t)
        for k in range(1, lt):
            owner = prefixes.get(t[k:])
            if owner is not None and owner != idx:
                return False
    return True


def _chars_regex(chars: list[str]) -> re.Pattern[str]:
    """Build a compact character-class regex with contiguous codepoint ranges for single-char marks."""
    ords = sorted(ord(c) for c in chars)
    parts: list[str] = []
    i = 0
    n = len(ords)
    while i < n:
        lo = hi = ords[i]
        while i + 1 < n and ords[i + 1] == hi + 1:
            i += 1
            hi = ords[i]
        if hi >= lo + 2:
            parts.append(f"{re.escape(chr(lo))}-{re.escape(chr(hi))}")
        elif hi == lo + 1:
            parts.append(re.escape(chr(lo)) + re.escape(chr(hi)))
        else:
            parts.append(re.escape(chr(lo)))
        i += 1
    return re.compile("[" + "".join(parts) + "]")


@functools.lru_cache(maxsize=64)
def _tag_matcher(items: tuple[tuple[str, str], ...]):
    if not items:
        return None, "", True
    tags = [t for t, _ in items]
    if any(not t for t in tags):
        return re.compile("|".join(re.escape(t) for t in tags)), "", False
    return _trie_regex(tags), _common_prefix(tags), _can_single_pass(items)


@functools.lru_cache(maxsize=64)
def _unmark_matcher(items: tuple[tuple[str, str], ...]):
    marks = {v: k for k, v in items}
    if not marks:
        return marks, None, False
    keys = list(marks)
    if all(len(m) == 1 for m in keys):
        return marks, _chars_regex(keys), all(ord(m) > 127 for m in keys)
    return marks, re.compile("|".join(map(re.escape, keys))), all(not m.isascii() for m in keys)


_LITERAL_MATCHER = _tag_matcher(tuple(LITERAL_TAGS.items()))
_LITERAL_UNMARK = _unmark_matcher(tuple(LITERAL_TAGS.items()))


def _matcher_for(tags: dict[str, str]):
    return _LITERAL_MATCHER if tags is LITERAL_TAGS else _tag_matcher(tuple(tags.items()))


def _mark_with(text: str, tags: dict[str, str], pat, prefix: str, single_pass: bool) -> str:
    if pat is None or (prefix and prefix not in text):
        return text
    if single_pass:
        return pat.sub(lambda m: tags[m.group(0)], text)
    if pat.search(text) is None:
        return text
    for tag, mark in tags.items():
        if tag in text:
            text = text.replace(tag, mark)
    return text


def _mark(text: str, tags: dict[str, str] = LITERAL_TAGS) -> str:
    pat, prefix, single_pass = _matcher_for(tags)
    return _mark_with(text, tags, pat, prefix, single_pass)


def _mark_deep_with(v, tags: dict[str, str], pat, prefix: str, single_pass: bool):
    if isinstance(v, str):
        return _mark_with(v, tags, pat, prefix, single_pass)
    if isinstance(v, dict):
        return {k: x if _is_source(v, k) else _mark_deep_with(x, tags, pat, prefix, single_pass) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_deep_with(x, tags, pat, prefix, single_pass) for x in v]
    return v


def _mark_deep(v, tags: dict[str, str] = LITERAL_TAGS):
    pat, prefix, single_pass = _matcher_for(tags)
    return _mark_deep_with(v, tags, pat, prefix, single_pass)


def _is_source(item: dict, key: str) -> bool:
    """An image or video item's source (a path, URL or base64 data URL) never reaches the prompt as text, so it is
    neither scanned nor marked."""
    return key == "source" and item.get("type") in ("image", "video")


def _has_tag_with(v, pat, prefix: str) -> bool:
    if isinstance(v, str):
        return (not prefix or prefix in v) and pat.search(v) is not None
    if isinstance(v, dict):
        return any(_has_tag_with(x, pat, prefix) for k, x in v.items() if not _is_source(v, k))
    if isinstance(v, list):
        return any(_has_tag_with(x, pat, prefix) for x in v)
    return False


def _has_tag(v, tags: dict[str, str] = LITERAL_TAGS) -> bool:
    pat, prefix, _ = _matcher_for(tags)
    if pat is None:
        return False
    return _has_tag_with(v, pat, prefix)


_TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE = "<tool_response>", "</tool_response>"


def _keep_tool_result_wrap(content, tags: dict[str, str], matcher=None):
    """A user message whose whole text is <tool_response>...</tool_response> (a client that formats a tool result the way
    the template does) keeps that outer pair as the markers, since the template tells such a turn from a question by
    exactly that pair; only the text inside is marked. None: not such a message."""
    o, c = _TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE
    pat, prefix, single_pass = matcher if matcher is not None else _matcher_for(tags)

    def wrapped(text: str) -> bool:
        body = text.strip()
        return len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c)

    def wrap(text: str, first: bool, last: bool) -> str:
        i = text.index(o) + len(o) if first else 0
        j = text.rindex(c) if last else len(text)
        head = _mark_with(text[:i - len(o)], tags, pat, prefix, single_pass) + o if first else ""
        tail = c + _mark_with(text[j + len(c):], tags, pat, prefix, single_pass) if last else ""
        return head + _mark_with(text[i:j], tags, pat, prefix, single_pass) + tail

    if isinstance(content, str):
        return wrap(content, True, True) if wrapped(content) else None
    if not (isinstance(content, list) and content and all(
            isinstance(x, dict) and (isinstance(x.get("text"), str) or x.get("type") == "image") for x in content)):
        return None
    texts = [x.get("text", "") for x in content]
    if not wrapped("".join(texts)) or not (texts[0].lstrip().startswith(o) and texts[-1].rstrip().endswith(c)):
        return None          # the pair is split inside a part: mark it all
    if len(content) == 1:
        return [{**content[0], "text": wrap(texts[0], True, True)}]
    return ([{**content[0], "text": wrap(texts[0], True, False)}] +
            [_mark_deep_with(x, tags, pat, prefix, single_pass) for x in content[1:-1]] +
            [{**content[-1], "text": wrap(texts[-1], False, True)}])


def mark_think_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str] = LITERAL_TAGS):
    """(messages, tools, changed) with literal tags in their text swapped for `tags`' marks; unchanged objects come
    back when there are none. An assistant message opening with a whole <think>...</think> block keeps it, and its
    answer keeps the tool tags of a call a client replays; its thinking keeps every tag as text."""
    tags_m = _matcher_for(tags)
    pat, prefix, single_pass = tags_m
    if pat is None or (not _has_tag_with(messages, pat, prefix) and not _has_tag_with(tools, pat, prefix)):
        return messages, tools, False
    out = []
    own = {t: v for t, v in tags.items() if t not in TOOL_LITERAL_TAGS}     # what an assistant message keeps as written
    own_m = None
    for m in messages:
        m = dict(m)
        content = m.get("content")
        assistant = m.get("role") == "assistant"
        if assistant:
            if own_m is None:
                own_m = _matcher_for(own)
            mine, m_pat, m_pref, m_sp = own, *own_m
        else:
            mine, m_pat, m_pref, m_sp = tags, pat, prefix, single_pass
        for k, v in m.items():
            if k == "role":
                continue
            if assistant and k == "reasoning_content":      # its thinking is private text, never markup
                m[k] = _mark_deep_with(v, tags, pat, prefix, single_pass)
            else:
                m[k] = _mark_deep_with(v, mine, m_pat, m_pref, m_sp)
        if m.get("role") == "user":
            kept = _keep_tool_result_wrap(content, tags, tags_m)
            if kept is not None:
                m["content"] = kept
        if assistant and isinstance(content, str) and content.lstrip().startswith("<think>") \
                and "</think>" in content:
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            m["content"] = (content[:i] + _mark_with(content[i:j], own, m_pat, m_pref, m_sp) + "</think>" +
                            _mark_with(content[j + len("</think>"):], own, m_pat, m_pref, m_sp))
        out.append(m)
    return out, _mark_deep_with(tools, tags, pat, prefix, single_pass), True


_THINK_MARK_RE = _LITERAL_UNMARK[1]


def unmark_think_literals(prompt: str, tags: dict[str, str] = LITERAL_TAGS) -> tuple[str, list[tuple[int, int]]]:
    """The prompt with marks restored to tag text, and those tags' (start, end) spans to encode as plain text."""
    marks, mark_re, all_non_ascii = _LITERAL_UNMARK if tags is LITERAL_TAGS else _unmark_matcher(tuple(tags.items()))
    if mark_re is None or (all_non_ascii and prompt.isascii()):
        return prompt, []
    out, spans, pos, n = [], [], 0, 0
    for m in mark_re.finditer(prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = marks[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    if not spans:
        return prompt, []
    out.append(prompt[pos:])
    return "".join(out), spans


def place_late_system(messages: list[dict], keep: bool) -> list[dict]:
    """System messages after the first keep their role where the model's template takes a system turn anywhere (`keep`,
    Dialect.late_system). Else, and for one that holds pictures, they become user messages in place: merging them into
    the first would change the prompt start and lose the cache."""
    return [dict(m, role="user") if m.get("role") == "system" and i > 0 and not (keep and isinstance(m.get("content"), str))
            else m for i, m in enumerate(messages)]


def _object_list(value, name: str) -> list[dict]:
    """A list of objects from `value` (a double-encoded JSON string is decoded); None is empty, anything else a
    ValueError naming `name`."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError(f"{name} must be a list of objects (a string was sent that is not JSON)") from None
    if not isinstance(value, list) or not all(isinstance(m, dict) for m in value):
        raise ValueError(f"{name} must be a list of objects")
    return value


_TOOL_ORDERS: "OrderedDict[tuple, None]" = OrderedDict()   # orders of tool names seen, least recently used first
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64


def stable_tool_order(tools: list[dict], name_of) -> list[dict]:
    """Put `tools` in the order their names were first seen, so a client that lists the same tools in another order
    keeps the prompt prefix (the template renders tools before the system prompt, so one swap re-reads the whole
    conversation). The closest remembered order that shares at least half the names decides: its tools keep its
    order and tools it lacks follow in the order sent, which moves the prefix back the least. A tool set with no such
    relative, a single tool, or duplicate names is left as sent. Based on Strata 1a62f6d."""
    if len(tools) < 2:
        return tools
    names = [name_of(t) for t in tools]
    have = set(names)
    if len(have) != len(names):
        return tools
    with _TOOL_ORDERS_LOCK:
        best, shared = None, 0
        for order in reversed(_TOOL_ORDERS):         # most recent first, so ties go to the newest
            n = len(have.intersection(order))
            if n > shared:
                best, shared = order, n
        if best is None or shared * 2 < len(names):
            result = tuple(names)
        else:
            known = set(best)
            result = tuple([n for n in best if n in have] + [n for n in names if n not in known])
        _TOOL_ORDERS.pop(result, None)
        _TOOL_ORDERS[result] = None
        while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
            _TOOL_ORDERS.popitem(last=False)
    if list(result) == names:
        return tools
    pos = {n: k for k, n in enumerate(result)}
    return sorted(tools, key=lambda t: pos[name_of(t)])


def _tool_list(value, wrapper: str | None) -> list[dict]:
    """A request's tools as named objects, in the OpenAI shape (`wrapper` "function") or Anthropic's (None);
    anything else is a ValueError, no value is no tools. A tool's schema ("parameters" / "input_schema") is an object
    when it is there: a string or a list would otherwise fail on the model's first call of that tool."""
    if not value:
        return []
    shape = ('{"type": "function", "function": {"name": ..., "parameters": {...}}}' if wrapper else
             '{"name": ..., "input_schema": {...}}')
    try:
        tools = _object_list(value, "tools").copy()
    except ValueError:
        raise ValueError(f"tools must be a list of tool objects, each {shape}") from None
    key = "parameters" if wrapper else "input_schema"
    for i, t in enumerate(tools):
        fn = t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ValueError(f"tools[{i}] has no name: each tool must be {shape}")
        # MCP tools/list entries can arrive alongside native function definitions.
        # Normalize before validation so the template and the grammar see the same schema.
        if "inputSchema" in fn and key not in fn:
            normalized = fn.copy()
            normalized[key] = normalized.pop("inputSchema")
            tools[i] = normalized if fn is t else {**t, wrapper: normalized}
            fn = normalized
        schema = fn.get(key)
        if schema is not None and not isinstance(schema, dict):
            raise ValueError(f'tools[{i}] ({fn["name"]}): "{key}" must be an object (the JSON schema of its '
                             f"parameters), not {type(schema).__name__}")
        if isinstance(schema, dict) and schema.get("properties") is not None and not isinstance(schema["properties"], dict):
            raise ValueError(f'tools[{i}] ({fn["name"]}): "{key}.properties" must be an object, '
                             f'not {type(schema["properties"]).__name__}')
    return stable_tool_order(tools, lambda t: (t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t)["name"])


_WRITTEN_CALLS: "OrderedDict[str, tuple]" = OrderedDict()   # call id -> (order of its names, blank thinking), oldest use first
_WRITTEN_CALLS_LOCK = threading.Lock()
_WRITTEN_CALLS_MAX = 4096


def _name_order(value):
    """The order of the names in a JSON value's objects, without the values; None where it has no object."""
    if isinstance(value, dict):
        return {k: _name_order(v) for k, v in value.items()}
    if isinstance(value, list):
        order = [_name_order(v) for v in value]
        return order if any(o is not None for o in order) else None
    return None


def _in_order(value, order):
    """`value` with the names of its objects in `order`. An object that has other names stays as it came."""
    if isinstance(value, dict) and isinstance(order, dict) and value.keys() == order.keys():
        return {k: _in_order(value[k], o) for k, o in order.items()}
    if isinstance(value, list) and isinstance(order, list) and len(value) == len(order):
        return [_in_order(v, o) for v, o in zip(value, order)]
    return value


def remember_call(call: ToolCall, blank_thinking: str | None) -> None:
    """Note how the model wrote a call, for calls_as_written. `blank_thinking`: the reply's thinking so far when it says
    nothing ("" for none at all), else None."""
    with _WRITTEN_CALLS_LOCK:
        _WRITTEN_CALLS[call.id] = (_name_order(call.arguments), blank_thinking)
        while len(_WRITTEN_CALLS) > _WRITTEN_CALLS_MAX:
            _WRITTEN_CALLS.popitem(last=False)


def calls_as_written(messages: list[dict]) -> None:
    """Write the calls a client sends back the way the model wrote them, so the reply the engine holds keeps its text and
    is not read again. Some clients sort the names of the arguments, or fill the thinking of a reply that had none with a
    space. Values never change, and a call this server did not write stays as it came."""
    for m in messages:
        blank = None
        for n, call in enumerate(m.get("tool_calls") or []):
            cid = call.get("_call_id")
            with _WRITTEN_CALLS_LOCK:
                written = _WRITTEN_CALLS.get(cid) if isinstance(cid, str) else None
                if written is None:
                    continue
                _WRITTEN_CALLS.move_to_end(cid)
            order, thinking = written
            call["function"]["arguments"] = _in_order(call["function"]["arguments"], order)
            if n == 0:
                blank = thinking
        came = m.get("reasoning_content")
        if blank is not None and isinstance(came, str) and not came.strip():
            m.pop("reasoning_content")
            if blank:
                m["reasoning_content"] = blank


def _order_chat_tool_results(messages: list[dict]) -> None:
    """Restore a complete, unambiguous run of tool results to its assistant's call order."""
    calls_as_written(messages)
    i = 0
    while i < len(messages):
        if messages[i]["role"] != "tool":
            i += 1
            continue
        j = i + 1
        while j < len(messages) and messages[j]["role"] == "tool":
            j += 1
        prev = messages[i - 1] if i else {}
        calls = [c.get("_call_id") for c in prev.get("tool_calls") or []] if prev.get("role") == "assistant" else []
        results = [m.get("_call_id") for m in messages[i:j]]
        if len(calls) == len(results) and all(isinstance(cid, str) and cid for cid in calls + results):
            if len(set(calls)) == len(calls) and len(set(results)) == len(results) and set(calls) == set(results):
                rank = {cid: n for n, cid in enumerate(calls)}
                messages[i:j] = sorted(messages[i:j], key=lambda m: rank[m["_call_id"]])
        i = j
    for message in messages:
        message.pop("_call_id", None)
        for call in message.get("tool_calls") or []:
            call.pop("_call_id", None)


def _checked_tool_call(call: dict, label: str = "each tool call") -> dict:
    """Validate a tool call's function name and normalize non-dict arguments for Jinja templates."""
    fn = call["function"]
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"{label} must have a string name")
    args = fn.get("arguments")
    if args is None:
        args = {}
    elif not isinstance(args, dict):
        args = {"arguments": args}
    return {**call, "function": {"name": name, "arguments": args}}


def openai_to_messages(req: dict, late_system: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions -> (template messages, template tools, template kwargs). `late_system`: the template takes
    a system turn after the first message (place_late_system)."""
    messages = []
    for m in _object_list(req.get("messages"), "messages"):
        role = m.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError("each message must have a string role")
        if role == "developer":
            role = "system"
        out = {"role": role, "content": _parts_of(m.get("content"))}
        if role == "tool":
            out["_call_id"] = m.get("tool_call_id")
        rc = m.get("reasoning_content")
        if rc is not None:
            if not isinstance(rc, str):
                raise ValueError("reasoning_content must be a string")
            if rc:
                out["reasoning_content"] = rc
        if m.get("tool_calls"):
            calls = []
            for c in _object_list(m["tool_calls"], "tool_calls"):
                fn = c.get("function", c)
                if not isinstance(fn, dict):
                    raise ValueError("tool_calls must be a list of objects (each with a \"function\" object)")
                args = fn.get("arguments")
                if isinstance(args, str):               # the template needs a mapping
                    # a call the model left unparsable (cut off, unescaped) is history like any other: it goes to
                    # the template as written, beside the client's error result, so the model sees what it sent
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        pass
                calls.append(_checked_tool_call(
                    {"function": {"name": fn.get("name"), "arguments": args}, "_call_id": c.get("id")},
                    "each tool call"))
            out["tool_calls"] = calls
        messages.append(out)
    _order_chat_tool_results(messages)
    tools = [t.get("function", t) if t.get("type") == "function" else t
             for t in _tool_list(req.get("tools"), "function")] or None
    # Thinking, strongest first: off from any field (enable_thinking false, an effort of none, reasoning_budget 0,
    # a "reasoning": {"enabled": false}), then chat_template_kwargs.reasoning_effort, "reasoning_effort" or
    # Responses-style "reasoning": {"effort": ...}, and last the level a reasoning_budget implies
    # (-1: the highest, N: as Anthropic's budget_tokens)
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    template_kw = req.get("chat_template_kwargs")
    if template_kw is None:
        template_kw = {}
    elif not isinstance(template_kw, dict):
        raise ValueError("chat_template_kwargs must be an object")
    effort = req.get("reasoning_effort")
    if effort is None or effort == "":
        effort = reasoning.get("effort")
    kwargs = {**llama_budget(req.get("reasoning_budget")), **effort_kwargs(effort)}
    if reasoning.get("enabled") is False:                 # the generic off switch; true is the route's default
        kwargs["enable_thinking"] = False
    if req.get("enable_thinking") is False:               # the top-level switch (vLLM, DashScope); true is the default
        kwargs["enable_thinking"] = False
    if "reasoning_effort" in template_kw:
        kwargs.update(effort_kwargs(template_kw["reasoning_effort"]))
    # chat_template_kwargs.thinking is Qwen4's own name for enable_thinking and wins over it
    if "enable_thinking" in template_kw and "thinking" not in template_kw and not template_kw["enable_thinking"]:
        kwargs["enable_thinking"] = False
    elif "thinking" in template_kw and not template_kw["thinking"]:
        kwargs["enable_thinking"] = False
    if kwargs.get("enable_thinking") is False:
        kwargs = {"enable_thinking": False}
    kwargs.update(preserve_kwargs(template_kw.get("preserve_reasoning")))
    return place_late_system(messages, late_system), tools, kwargs


BILLING_HEADER = "x-anthropic-billing-header:"


def pin_billing_stamp(system: str) -> str:
    """Pin Claude Code's per-request billing stamp to f's. The header at the start of its system prompt carries a
    `cch=` value that changes on every request and a `cc_version` 4th part that changes on every session; left alone
    they change the prompt ahead of the cached prefix. Only a header at the very start of the system text is
    touched, and only inside its first 160 characters."""
    if not system.startswith(BILLING_HEADER):
        return system
    s = list(system)
    cch = system.find("cch=", len(BILLING_HEADER))
    if 0 <= cch <= 160:
        v, end = cch + 4, system.find(";", cch + 4)
        if end > v and end - v <= 16:
            s[v:end] = "f" * (end - v)
    cv = system.find("cc_version=")
    if 0 <= cv <= 160:
        v, end = cv + len("cc_version="), system.find(";", cv)
        if v < end and end - v <= 64:
            parts = system[v:end].split(".")
            if len(parts) > 3:
                tail = v + len(".".join(parts[:3])) + 1
                s[tail:end] = "f" * (end - tail)
    return "".join(s)


def anthropic_to_messages(req: dict, think_unasked: bool = True,
                          late_system: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """Anthropic Messages -> (template messages, tools, kwargs). `think_unasked`: a request that asks nothing about
    thinking gets the template default; False renders it without thinking. `late_system`: as in openai_to_messages."""
    messages = []
    system = req.get("system")
    if system:
        system = _parts_of(system)
        messages.append({"role": "system", "content": pin_billing_stamp(system) if isinstance(system, str) else system})
    for m in _object_list(req.get("messages"), "messages"):
        role = m.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError("each message must have a string role")
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if content is None:
            content = []
        elif isinstance(content, dict):
            content = [content]
        elif not isinstance(content, list):
            raise ValueError("message content must be a string, list, or object")
        parts, reasoning, calls = [], [], []
        for block in content:
            if not isinstance(block, dict):
                raise ValueError("message content blocks must be objects")
            kind = block.get("type")
            if kind in ("text", "input_text", None) or kind in IMAGE_PARTS or kind in VIDEO_PARTS or kind in AUDIO_PARTS or kind == "document":
                parts.append(block)
            elif kind == "thinking":
                thought = block.get("thinking")
                if thought is not None and not isinstance(thought, str):
                    raise ValueError("thinking block must have a string thinking field")
                reasoning.append(thought or "")
            elif kind == "tool_use":
                calls.append({"function": {"name": block.get("name"), "arguments": block.get("input") or {}},
                              "_call_id": block.get("id")})
            elif kind == "tool_result":
                messages.append({"role": "tool", "content": _parts_of(block.get("content")),
                                 "_call_id": block.get("tool_use_id")})
        if parts or calls or reasoning:
            out = {"role": role, "content": _parts_of(parts)}
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = [_checked_tool_call(c, "tool_use block") for c in calls]
            messages.append(out)
    tools = [{"name": t["name"], "description": t.get("description") or "", "parameters": t.get("input_schema") or {}}
             for t in _tool_list(req.get("tools"), None)] or None
    kwargs = {}
    # "thinking": {"type": "disabled" | "enabled", "budget_tokens"} and "output_config": {"effort"}
    thinking = req.get("thinking")
    effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
    # llama.cpp's per-request override works on this route too, and an explicit "off" wins: Quetza's spoken turns ask
    # for thinking (the session's setting) and switch it off for the first reply this way
    template_kw = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
    off = template_kw.get("thinking", template_kw.get("enable_thinking")) is False
    if off or isinstance(thinking, dict) and thinking.get("type") == "disabled":
        kwargs["enable_thinking"] = False
    elif effort:
        kwargs.update(effort_kwargs(effort))
    elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
        kwargs.update(budget_effort(thinking["budget_tokens"]))
    elif thinking is None and not (req.get("reasoning_budget_tokens") or req.get("thinking_budget_tokens")) and not think_unasked:
        # opt-in thinking: short helper calls that ask for none would otherwise spend their tokens thinking
        kwargs["enable_thinking"] = False
    _order_chat_tool_results(messages)
    return place_late_system(messages, late_system), tools, kwargs
