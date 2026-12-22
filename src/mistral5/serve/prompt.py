"""A prompt sent to the engine as text: the engine tokenizes it (GENT) instead of the server.

`PromptText` stands where the id list used to: `len()` is the token count once the engine has said `PT` (before that
an estimate, good for a status line only), `ids()` tokenizes in Python for the paths that need the ids (a second
reply segment, engines that take ids), and `+` gives the id list those paths extend.
"""
from __future__ import annotations

from serve.engine.errors import KvRoomRefused, split_err


CTX_SLACK = 8               # the engine rejects prompt + max_new + 8 > context
REPLY_KEY = "_reply"        # sampling key: the prompt's token count where the reply this request continues begins
CLIP_KEY = "_clip"          # an id continuation keeps the text prompt's permission to clip to the remaining room


class ContextOverflow(ValueError):
    """A context refusal with the counts needed by API-specific error messages."""

    def __init__(self, text: str, *, prompt: int, context: int, max_new: int | None = None):
        super().__init__(text)
        self.prompt, self.context, self.max_new = prompt, context, max_new

    def anthropic_text(self) -> str:
        maximum = self.context - CTX_SLACK - 1
        if self.max_new is None or self.prompt > maximum:
            return f"prompt is too long: {self.prompt} tokens > {maximum} maximum; {self}"
        return (f"input length and `max_tokens` exceed context limit: {self.prompt} + {self.max_new} "
                f"> {self.context - CTX_SLACK}; {self}")


def log_shortening(asked: int, cap: int, n: int, ctx: int) -> None:
    print(f"[server] max_tokens {asked} shortened to {cap}: the prompt ({n} tokens) leaves that much of the "
          f"context ({ctx})", flush=True)


def room_error(n: int, ctx: int) -> ContextOverflow:
    return ContextOverflow("request exceeds the context window: "
                      f"prompt ({n} tokens) leaves no room to answer in the context "
                      f"({ctx}); requests are never truncated", prompt=n, context=ctx)


def overflow_error(n: int, max_new: int, ctx: int) -> ContextOverflow:
    room = ctx - CTX_SLACK - n
    return ContextOverflow("request exceeds the context window: "
                      f"prompt ({n} tokens) + max tokens ({max_new}) exceeds the context "
                      f"({ctx}); requests are never truncated. Send a smaller "
                      f"max_tokens (at most {max(0, room)} here), or start the server with "
                      "--fit-max-tokens (or set \"fit-max-tokens\": true in the \"engine\" section or a "
                      "model entry of the --config file) to shorten it to the room left",
                      prompt=n, context=ctx, max_new=max_new)


def kv_room_error(message: str) -> KvRoomRefused:
    """`message` is the engine's: the prompt's tokens and the KV pool's reason."""
    return KvRoomRefused(f"request exceeds the context window: {message}; requests are never truncated")


class PromptText:
    def __init__(self, tokenizer, text: str, plain=(), tail: str = "", clip: bool = False, cuts=()):
        self.tok = tokenizer
        self.text = text            # what the engine tokenizes: the rendered prompt, then `tail`
        self.body = text[:len(text) - len(tail)] if tail else text
        self.tail = tail            # the forced opening of a call, encoded on its own like the engine does
        self.plain = list(plain)    # character spans of `body` where special-token text stays text
        self.cuts = list(cuts)      # character offsets of `body` where tokenizing starts afresh (an encoder's segments)
        self.clip = clip            # max_new is a cap: cut to the room the context leaves
        self.n: int | None = None   # prompt tokens, from the engine's PT line
        self.max_new: int | None = None   # the answer cap the engine settled on
        self.asked_max_new: int | None = None   # an explicit cap eligible for fitting, for the shortening log
        self._ids: list[int] | None = None

    def ids(self) -> list[int]:
        if self._ids is None:
            ids = self.tok.encode(self.body, parse_special=True, plain=self.plain, cuts=self.cuts) \
                if self.plain or self.cuts else self.tok.encode(self.body, parse_special=True)
            if self.tail:
                ids = ids + self.tok.encode(self.tail, parse_special=True)
            self._ids = ids
            self.n = len(ids)
        return self._ids

    def __len__(self) -> int:
        if self.n is not None:
            return self.n
        return max(1, len(self.text) // 4)     # not yet counted: a display estimate

    def __add__(self, other):
        return self.ids() + list(other)

    def _byte_offsets(self, points) -> dict[int, int]:
        """Character offsets of the body (normalized like slice bounds) -> their byte offsets in the UTF-8 text."""
        body = self.body
        n = len(body)
        norm = {p: p if 0 <= p <= n else (n if p > n else max(n + p, 0)) for p in points}
        if body.isascii():
            return norm
        offsets: dict[int, int] = {}
        pos = byte_off = 0
        for p in sorted(set(norm.values())):
            if p > pos:
                byte_off += len(body[pos:p].encode("utf-8"))
                pos = p
            offsets[p] = byte_off
        return {p: offsets[c] for p, c in norm.items()}

    def byte_spans(self) -> list[tuple[int, int]]:
        """The plain spans as byte offsets into the UTF-8 text."""
        if not self.plain:
            return []
        at = self._byte_offsets(i for pair in self.plain for i in pair)
        return [(at[a], at[b]) for a, b in self.plain]

    def byte_cuts(self) -> list[int]:
        """The cuts as ascending byte offsets into the UTF-8 text."""
        at = self._byte_offsets(self.cuts)
        return sorted(set(at.values()))

    def header_words(self) -> str:
        """The ` plain=a:b,...` and ` cut=c,...` words of the engine's PROMPT and GENT lines (empty when none)."""
        spans, cuts = self.byte_spans(), self.byte_cuts()
        return ((" plain=" + ",".join(f"{a}:{b}" for a, b in spans) if spans else "") +
                (" cut=" + ",".join(map(str, cuts)) if cuts else ""))

    def set_counted(self, n: int, max_new: int, ctx: int | None = None) -> None:
        self.n, self.max_new = n, max_new
        if self.asked_max_new is not None and ctx is not None:
            room = ctx - CTX_SLACK - n
            if 0 < max_new == room < self.asked_max_new:
                log_shortening(self.asked_max_new, max_new, n, ctx)
            self.asked_max_new = None

    def settle(self, n: int, max_new: int, ctx: int) -> int:
        """The answer cap for a prompt of `n` tokens counted by the engine, as the engine itself settles a text prompt:
        cut to the room the context leaves when clipping, else a ValueError when it does not fit."""
        room = ctx - CTX_SLACK - n
        if self.clip:
            if room < 1:
                raise room_error(n, ctx)
            max_new = min(max_new, room)
        elif max_new > room:
            raise overflow_error(n, max_new, ctx)
        self.set_counted(n, max_new, ctx)
        return max_new

    def resolve(self, max_new: int, ctx: int) -> tuple[list[int], int]:
        """(ids, max_new) for an engine that takes ids: the answer cap the engine would have settled on."""
        ids = self.ids()
        return ids, self.settle(len(ids), max_new, ctx)

    def explain(self, err: str) -> str:
        """The engine's ERR text in the server's words, as the id path would have raised it: a coded context error
        (the engine's own fields) becomes the API's message, any other error is shown as the engine worded it."""
        code, f, message = split_err(err)
        if code == "context_overflow" and "slot" not in f and {"prompt", "max_new", "context"} <= f.keys():
            self.n = f["prompt"]
            return str(overflow_error(f["prompt"], f["max_new"], f["context"]))
        if code == "context_no_room" and {"prompt", "context"} <= f.keys():
            self.n = f["prompt"]
            return str(room_error(f["prompt"], f["context"]))
        if code == "context_kv_room" and "prompt" in f:
            self.n = f["prompt"]
            return str(kv_room_error(message))
        return message


def tokens_known(prompt) -> bool:
    """False for a text prompt the engine has not counted yet."""
    return not isinstance(prompt, PromptText) or prompt.n is not None


def primed(events, prompt):
    """`events` (a generator) advanced until the engine has counted a text prompt, so an error the count finds (a prompt
    over the context) is raised before a stream's headers go out, as it was when the server counted the tokens. The
    items read on the way are replayed first. A prompt that is not text needs no wait."""
    if not isinstance(prompt, PromptText) or tokens_known(prompt):
        return events
    held, later = [], None
    try:
        while not tokens_known(prompt):
            held.append(next(events))
    except StopIteration:
        pass
    except ValueError:
        events.close()
        raise
    except BaseException as e:      # a dead engine and the like reach the stream as they always did
        later = e

    def replay():
        try:
            yield from held
            if later is not None:
                raise later
            yield from events
        finally:
            events.close()
    return replay()
