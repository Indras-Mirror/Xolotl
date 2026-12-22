"""The Engine protocol and MockEngine, a scripted engine that needs no GPU."""
from __future__ import annotations

import threading
import time
from typing import Iterator, Protocol

from serve.engine.errors import KvRoomRefused
from serve.engine.process_lines import PreemptClock
from serve.engine.slots import AdmissionQueue
from serve.prompt import PromptText
from serve.util.text import IM_END


class Engine(Protocol):
    max_context: int
    def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event, embeddings=None,
                 session: str | None = None, stamps: dict | None = None) -> Iterator[int]: ...


class MockEngine:
    """Replays scripted completions as token ids plus the end-of-turn token; a list gives one script per request, the last repeating.
    `kv_room(ids)`, when given, plays the KV pool for a request: "admit" refuses its prompt (as ERR context_kv_room),
    "grow" ends it after its first token with finish `room` (no room for the conversation to grow), None runs it.
    `preempt(n)` plays the engine's INFO line for `n` slots preempted."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0,
                 batch: int = 0, route=None, kv_room=None):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        # batch >= 2: that many requests generate at once, the rest wait their turn (first come, first served)
        self.batch = batch if batch >= 2 else 0
        self.cv, self.admission, self.busy = threading.Condition(), AdmissionQueue(), 0
        self.route = route                              # prompt ids -> index of the script to answer with
        self.kv_room = kv_room
        self.preempts = PreemptClock()
        self.peak = 0                                   # most requests generating at once
        self.requests: list[tuple[list[int], dict]] = []    # (prompt, sampling) of each request, in arrival order
        end = tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns = self.scripts[0], 0
        self.last_prompt: list[int] = []

    def queue_depth(self) -> int:
        with self.cv:
            return len(self.admission)

    def preempt(self, n: int) -> None:
        """`n` slots preempted from now on (an INFO running=... preempted=n line); each rise counts preemptions."""
        info = getattr(self, "info", {})               # the engine's INFO facts: none until it says one
        rise = max(0, n - int(info.get("preempted") or 0))
        self.info = {**info, "preempted": n, "preemptions": int(info.get("preemptions") or 0) + rise}
        self.preempts.note(n)

    # one script: a session picks no slot
    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
        if not self.batch:
            if stamps is not None:
                stamps.setdefault("admitted", time.time())
            yield from self._run(ids, max_new, sampling, cancel, embeddings)
            return
        with self.cv:
            ticket = self.admission.join()
            try:
                while not (self.busy < self.batch and self.admission.may_go(ticket)):
                    self.cv.wait(timeout=0.05)
                    if cancel.is_set():
                        return
                self.busy += 1
                self.peak = max(self.peak, self.busy)
                if stamps is not None:
                    stamps.setdefault("admitted", time.time())
            finally:
                self.admission.leave(ticket)
                self.cv.notify_all()
        try:
            yield from self._run(ids, max_new, sampling, cancel, embeddings)
        finally:
            with self.cv:
                self.busy -= 1
                self.cv.notify_all()

    def _run(self, ids, max_new, sampling, cancel, embeddings=None):
        if isinstance(ids, PromptText):
            ids = ids.ids()          # the raw APIs' prompt: the engine tokenizes
        self.requests.append((list(ids), dict(sampling or {})))
        self.last_prompt = list(ids)
        self.last_embeddings = embeddings
        script = self.script
        if self.route:
            script = self.scripts[self.route(list(ids))]
        elif len(self.scripts) > 1:
            script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        self.script = script
        room = self.kv_room(list(ids)) if self.kv_room else None
        if room == "admit":
            raise KvRoomRefused(f"request exceeds the context window: prompt ({len(ids)} tokens) exceeds the context "
                                "the KV pool has room for (mock); requests are never truncated")
        if room == "grow":
            if max_new > 0 and not cancel.is_set():
                yield script[0]
            self.last = {"generated": 1, "prompt_tokens": len(ids), "prompt_ms": 0.0, "decode_ms": 0.0,
                         "finish": "room"}
            return
        for t in script[:max_new]:
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            yield t
