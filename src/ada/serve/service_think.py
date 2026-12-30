"""The thinking of a reply: the loop watch, a pass's sampling, the cap a text prompt settles and the close that ends it."""
from __future__ import annotations

import os

from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY
from serve.prompt import CTX_SLACK, overflow_error


def phase_sampling(sampling, thinking: bool, in_thinking: bool):
    """A pass's sampling and whether it runs at the thinking temperature. A request may run its thinking block at
    `thinking_temperature` and its answer at `temperature`. A pass that starts inside the block samples at the
    thinking temperature and keeps the closing tag with it (an engine that reads the reply's picks switches inside
    the window); the tag also ends the pass, so the next one starts in the answer phase and takes the answer
    temperature even on a model that cannot switch."""
    pass_sampling = sampling
    think_t = sampling.get("thinking_temperature") if sampling else None
    numeric = isinstance(think_t, (int, float)) and not isinstance(think_t, bool)
    phase_thinking = numeric and float(think_t) >= 0 and thinking and in_thinking
    if phase_thinking:
        pass_sampling = {**(sampling or {}), "temperature": float(think_t)}
    elif sampling and ("thinking_temperature" in sampling or "think_close" in sampling):
        pass_sampling = {k: v for k, v in sampling.items()
                         if k not in ("thinking_temperature", "think_close", "think_close_seq")}
    return pass_sampling, phase_thinking


class ThinkWatch:
    """Reads a reply's thinking for a loop: one token or a longer passage repeated exactly, or code blocks piling up."""

    GRAM = 6                                    # tokens that must match an earlier place before a distance is tried
    COPIES = 2                                  # whole further copies before a repeated passage counts as a loop

    def __init__(self):
        self.run_id, self.run_n = None, 0       # the token the thinking is repeating, and how often in a row
        self.ids: list[int] = []                # the thinking's tokens so far
        self.seen: dict[int, int] = {}          # hash of GRAM tokens -> where they last ended
        self.period, self.same = 0, 0           # the distance the text repeats itself at, and for how many tokens
        self.fences, self.carry = 0, ""         # ``` fences counted across token boundaries in reasoning

    def token(self, t, reasoning: bool) -> None:
        """One generated token, read while the parser is (or is not) inside the thinking."""
        if reasoning:
            self.run_n = self.run_n + 1 if t == self.run_id else 1
            self.run_id = t
            self._repeat(int(t))
        elif self.ids:
            self.run_n = 0
            self.ids, self.seen, self.period, self.same = [], {}, 0, 0
        else:
            self.run_n = 0

    def _repeat(self, t: int) -> None:
        """Follow the text against itself `period` tokens earlier. At a mismatch the distance is looked up again, from
        the last place the same GRAM tokens stood; a hash that meets by chance only gives a distance that fails next."""
        ids, i = self.ids, len(self.ids)
        ids.append(t)
        key = hash(tuple(ids[-self.GRAM:])) if i + 1 >= self.GRAM else None
        if self.period and t == ids[i - self.period]:
            self.same += 1
        else:
            at = self.seen.get(key) if key is not None else None
            self.period, self.same = (i - at if at is not None else 0), 0
        if key is not None:
            self.seen[key] = i

    def looped(self, limit: int) -> str:
        """Why the thinking counts as a loop ("" when it does not; `limit` 0: never): one token `limit` times in a
        row, or a passage repeated word for word for at least `limit` tokens and COPIES whole copies."""
        if not limit:
            return ""
        if self.run_n >= limit:
            return f"repeated one token {self.run_n} times"
        if self.period and self.same >= max(limit, self.COPIES * self.period):
            return f"repeated the same {self.period} tokens for {self.same} tokens"
        return ""

    def stagnated(self, piece: str, reasoning: bool, max_codeblocks: int) -> str:
        """Why the thinking has stalled on code blocks ("" when it has not) after this piece of text."""
        if not reasoning:
            self.reset_fences()
        elif max_codeblocks and piece:
            scan = self.carry + piece
            pos = 0
            while True:
                idx = scan.find("```", pos)
                if idx < 0:
                    break
                self.fences += 1
                pos = idx + 3
            rem = scan[pos:]
            self.carry = rem[-2:] if rem.endswith("`") else ""
            if (self.fences // 2) >= max_codeblocks and (self.fences % 2) == 0:
                return f"completed {self.fences // 2} code blocks"
        return ""

    def reset_fences(self) -> None:
        self.fences, self.carry = 0, ""


class ServiceThink:
    """Service's thinking control inside a run: what a pass settles and how the thinking is closed."""

    @staticmethod
    def focus_by_job(sampling, tools):
        """XOLOTL_FOCUS_TOOLS=1 (off by default), with a steering file loaded: Focus for requests that carry tools only. A plain
        question runs without the push, which ends the thinking before an exact length or a sum is settled. A request's own
        `focus` always holds."""
        if tools or os.environ.get("XOLOTL_FOCUS_TOOLS", "0") in ("", "0") or not os.environ.get("XOLOTL_STEER"):
            return sampling
        return sampling if (sampling or {}).get("focus") is not None else {**(sampling or {}), "focus": 0}

    def second_close_id(self, sampling):
        """XOLOTL_FOCUS_CHECK=1 (off by default), with a steering file loaded: the token that ends the thinking, for a
        request that runs under Focus; else None. Focus also ends the thinking where the job is still open ("Total 106?
        Need 150-170. Let's write"). At its first try to stop, the model without the push decides again."""
        if os.environ.get("XOLOTL_FOCUS_CHECK", "0") in ("", "0") or not os.environ.get("XOLOTL_STEER"):
            return None
        focus = (sampling or {}).get("focus")
        if focus is not None and not focus:
            return None
        # only a tag that is one token of its own: a spelled one is partly out before it is known
        ids = self.tok.encode(self._think_close_tag(), parse_special=True)
        return int(ids[0]) if len(ids) == 1 else None

    def _settle_text_cap(self, ids, thinking, max_new, cap, n_pass0, budget, budget_ready, budget_asked):
        """The engine settles a text prompt's output cap before its first token. It answers with the cap of this pass:
        only a number below what the pass asked for is a clip (the context's room), and it lowers the total. A pass
        capped by the thinking budget comes back as the budget and must not replace the client's cap. Returns
        (max_new, cap, budget, budget_ready)."""
        # the engine checked this pass's cap, which a thinking budget may have lowered:
        # the whole cap must fit before a token goes out, as an id prompt's does
        ctx = self.engine.max_context or getattr(self.engine, "known_ctx", 0)
        if not ids.clip and ctx > 0 and ids.n + CTX_SLACK + max_new > ctx:
            raise overflow_error(ids.n, max_new, ctx)
        if ids.max_new and ids.max_new < cap:
            max_new = min(max_new, n_pass0 + ids.max_new)
            cap = ids.max_new
            if thinking and budget_ready:   # a budget set from the cap the engine cut
                budget, budget_ready = budget_asked, False
        # When pass 1 was capped by the thinking budget (cap < room), ids.max_new came back
        # unclipped and max_new stayed at ctx - CTX_SLACK; lower it to the actual room left
        # after ids.n so a wrap-up continuation pass does not overflow the context (#595).
        if ids.clip:
            ctx_now = self.engine.max_context or getattr(self.engine, "known_ctx", 0)
            room = ctx_now - CTX_SLACK - ids.n
            if room >= 1:
                max_new = min(max_new, n_pass0 + room)
        return max_new, cap, budget, budget_ready

    def _continuation(self, *, ended_thinking, wrap, resumed, quoted, force, room_left, parser, tail, n, thought,
                      thinking_n, looped, asked, reopened, loop_reason, run_n, marker):
        """The token ids a pass that stopped early goes on with: the thinking closed (the turn ended in it, the budget
        or a loop or answer now wrapped it up), nothing (the pass stopped at a split tag or character), a quoted
        marker, or the forced call's opening. The next prompt extends this one, so the engine keeps its prefix.
        Returns (extra, close_n, force, stop): `close_n` the ids that close the thinking, `force` what is left to
        force, `stop` "stop" or "room" when the continuation leaves no room to answer, else None."""
        close_n = 0
        if ended_thinking:
            if self.dialect.thinks_in_blocks and force:
                close_ids = self.tok.encode(self.dialect.reasoning_close, parse_special=True)
                close_n = len(close_ids)
                extra = close_ids + self.tok.encode(force, parse_special=True)
            else:
                extra = self.tok.encode(self.dialect.reasoning_close + (force or self.dialect.answer_lead),
                                        parse_special=True)
            force = None
            if room_left - len(extra) < 1:
                return extra, close_n, force, "stop"
            print("[server] the model ended while thinking, closing it for an answer", flush=True)
        elif wrap:
            close = self.dialect.reasoning_close if looped or asked else \
                (self.wrap_up_text() or self.dialect.reasoning_close)

            def closing(text):
                if self.dialect.thinks_in_blocks and force:
                    ids = self.tok.encode(text, parse_special=True)
                    return ids, len(ids), ids + self.tok.encode(force, parse_special=True)
                return [], 0, self.tok.encode(text + (force or self.dialect.answer_lead), parse_special=True)
            close_ids, close_n, extra = closing(close)
            if close != self.dialect.reasoning_close and (
                    room_left - len(extra) < 1 or not self.wrap_up_fits(n + room_left)):
                # the wrap-up must not cost the answer its room: a small cap closes the thinking plainly
                close_ids, close_n, extra = closing(self.dialect.reasoning_close)
            force = None
            if room_left - len(extra) < 1:
                return extra, close_n, force, "room"        # no room to answer: "length"
            if asked:
                print(f"[server] answer now: closing the thinking after {thinking_n} tokens", flush=True)
            elif looped:
                print(f"[server] thinking {loop_reason or f'repeated one token {run_n} times'}, ending it", flush=True)
            elif reopened:
                print(f"[server] thinking reopened after {thinking_n} tokens with no answer or call, closing it and forcing a call", flush=True)
            else:
                print(f"[server] thinking budget reached ({thought} tokens), wrapping up", flush=True)
        elif resumed:
            extra = []
        elif quoted:
            # the marker as text, so the prompt does not hand the model its own turn-end token
            extra = self.tok.encode(marker, parse_special=False)
            if room_left - len(extra) < 1:
                return extra, close_n, force, "stop"
            print(f"[server] the answer ended inside a quote, continuing after {marker}", flush=True)
        else:
            # the thinking closed itself: the call opens after the blank line the template puts
            # before a call (or after closing an open block on a block-structured dialect)
            if (self.dialect.thinks_in_blocks or self.dialect.closes_message_for_call) and parser.state == "content":
                close_ids = self.tok.encode(self.dialect.reasoning_close, parse_special=True)
                close_n = len(close_ids)
                extra = close_ids + self.tok.encode(force, parse_special=True)
            else:
                text = "\n" * max(0, self.dialect.call_newlines - (len(tail) - len(tail.rstrip("\n")))) + force
                extra = self.tok.encode(text, parse_special=True)
            force = None
            if room_left - len(extra) < 1:
                return extra, close_n, force, "room"        # no room for the call: "length"
        return extra, close_n, force, None

    def _ban_reasoning(self, sampling):
        """Keep the answer phase after a forced close by banning the thinking header for this turn."""
        if self.dialect.reasoning_ban:
            info = getattr(self.engine, "info", None)
            if getattr(self.engine, "batch", 0):
                allowed = isinstance(info, dict) and info.get("slot_bias") and info.get("logit_bias")
            else:
                allowed = not (isinstance(info, dict) and "context" in info and not info.get("logit_bias"))
            if allowed:
                ban_ids = self.tok.encode(self.dialect.reasoning_ban, parse_special=True)
                if ban_ids:
                    bias = dict(sampling.get(BIAS_KEY) or {})
                    for token_id in ban_ids:
                        bias[token_id] = -100.0
                    sampling = {**sampling, BIAS_KEY: bias}
        return sampling
