"""Tokenizer helpers: the byte tokenizer used without a model, streaming detokenizing and stop strings."""
from __future__ import annotations

import codecs
import re


IM_END = "<|im_end|>"


THINK_CLOSE_MAX = (1 << 31) - 1   # the engine stores the closing token IDs as int32_t


def valid_think_close(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool) and
            -1 <= value <= THINK_CLOSE_MAX and value == int(value))


def valid_think_close_seq(value) -> bool:
    return (isinstance(value, str) and re.fullmatch(r"[0-9]{1,10}(,[0-9]{1,10}){0,3}", value) is not None and
            all(int(token) <= THINK_CLOSE_MAX for token in value.split(",")))


class ByteTokenizer:
    """Tiny stand-in tokenizer for tests without the pack: one id per UTF-8 byte, specials as ids >= 256."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
                "<|video_pad|>"]

    ALWAYS = ()                                     # specials matched without parse_special

    @property
    def control_tokens(self):
        return [s for s in self.SPECIALS if s not in self.ALWAYS]

    def encode(self, text, parse_special=False, plain=(), cuts=()):
        # one id per byte: a cut changes nothing
        out, i = [], 0
        while i < len(text):
            for k, s in enumerate(self.SPECIALS):
                if (parse_special or s in self.ALWAYS) and text.startswith(s, i) and not any(
                        a <= i < b for a, b in plain):
                    out.append(256 + k)
                    i += len(s)
                    break
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            raw += self.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        return raw.decode("utf-8", errors=errors)


def control_literals(tok) -> list[str]:
    """The tokenizer's control tokens: the special literals it reads as tokens only when asked to parse them."""
    named = getattr(tok, "control_tokens", None)
    if named is not None:
        return list(named)
    return [s for s in getattr(tok, "special_tokens", ()) if s and
            tok.encode(s, parse_special=False) != tok.encode(s, parse_special=True)]


class Detokenizer:
    """Constant-time incremental decode: token bytes go through an incremental UTF-8 decoder that holds a split
    multi-byte character. A tokenizer without `token_bytes` re-decodes instead. `marks` ({id: text}): control tokens
    written as a mark of their own, so a parser tells the token from ordinary text that spells it."""

    def __init__(self, tok, marks=None):
        self.tok, self.ids, self.sent = tok, [], 0
        self.marks = marks or {}
        self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace") if hasattr(tok, "token_bytes") else None

    def pending(self) -> bool:
        """A character is split across the tokens so far: its first bytes are held."""
        if self.inc is not None:
            return bool(self.inc.getstate()[0])
        return self.tok.decode(self.ids).endswith("\ufffd")

    def push(self, t: int) -> str:
        mark = self.marks.get(t)
        if mark is not None:                # a split character before it is cut there
            if self.inc is not None:
                return self.inc.decode(b"", final=True) + mark
            held = self.tok.decode(self.ids)[self.sent:]
            self.ids, self.sent = [], 0
            return held + mark
        if self.inc is not None:
            return self.inc.decode(self.tok.token_bytes(t))
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta, self.sent = text[self.sent:], len(text)
        return delta


OPENAI_MAX_STOP = 4                                  # OpenAI's `stop` limit


def stop_strings(req: dict) -> list[str]:
    """The request's stop strings (OpenAI `stop` or Anthropic `stop_sequences`), empties dropped; ValueError if bad."""
    req = req or {}
    if req.get("stop") is not None:
        stop = req["stop"]
        stop = [stop] if isinstance(stop, str) else stop
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise ValueError("stop must be a string or a list of strings")
        if len(stop) > OPENAI_MAX_STOP:
            raise ValueError(f"stop takes at most {OPENAI_MAX_STOP} strings")
    elif req.get("stop_sequences") is not None:
        stop = req["stop_sequences"]
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise ValueError("stop_sequences must be a list of strings")
    else:
        return []
    return [x for x in stop if x]


class StopMatcher:
    """Cuts text at the first stop string, holding back only a tail that could start one."""

    def __init__(self, stops: list[str]):
        self.stops, self.held, self.hit = stops, "", None
        unique = list(dict.fromkeys(stops))
        self._search = re.compile("|".join(map(re.escape, unique))).search if unique else None
        buckets: dict[str, set[str]] = {}
        for s in unique:
            for k in range(1, len(s)):
                p = s[:k]
                buckets.setdefault(p[-1], set()).add(p)
        self._prefixes = {ch: tuple(sorted(ps, key=len, reverse=True)) for ch, ps in buckets.items()}

    def push(self, text: str) -> str:
        """Return the text safe to send; after a match self.hit is the stop string and nothing more comes."""
        if self.hit is not None:
            return ""
        buf = self.held + text if self.held else text
        if self._search is None:
            self.held = ""
            return buf
        m = self._search(buf)
        if m is not None:
            self.held, self.hit = "", m.group(0)
            return buf[:m.start()]
        if self._prefixes and buf:
            bucket = self._prefixes.get(buf[-1])
            if bucket is not None:
                for p in bucket:
                    if buf.endswith(p):
                        cut = len(buf) - len(p)
                        self.held = buf[cut:]
                        return buf[:cut]
        self.held = ""
        return buf

    def flush(self) -> str:
        held, self.held = self.held, ""
        return held
