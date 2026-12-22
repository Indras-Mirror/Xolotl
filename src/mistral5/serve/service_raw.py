"""Raw completions: a prompt run as given, without the chat template or the output parser."""
from __future__ import annotations

import collections
import contextlib
import inspect
import threading
import time
from pathlib import Path
from typing import Iterator

from serve.engine.errors import EngineDied, EngineError, EngineSilent, KvRoomRefused
from serve.prompt import PromptText
from serve.util.text import Detokenizer, StopMatcher, stop_strings
from serve.service_core import (KEEPALIVE_S, KV_GROW_ERR, QUEUE_BEAT_S, RATE_SAMPLES, done_line, pass_effective,
                                prompt_tokens_seen, request_timings)


class ServiceRaw:
    """Service's raw run: the request loop of /v1/completions and the KoboldAI routes."""


    def run_raw(self, text, max_new, sampling, cancel, session=None, live=None,
                pin_session=False) -> Iterator[tuple[str, object]]:
        """The raw-completion path (/v1/completions, /api/v1/generate): `text` is the model's prompt as sent -
        no template, no thinking, no tool parsing; what the model writes is what the client gets.  Yields
        ("piece", str) per decoded piece, ("ping", None) as heartbeat, ("done", {...}) last (finish,
        completion_tokens, prompt_tokens, reused, timings).  `text` may be a PromptText (the engine tokenizes)
        or a list of ids.  The server's sampling defaults fill the fields the request leaves out, as on the chat path."""
        sampling = self.with_defaults(sampling)
        par = bool(getattr(self.engine, "batch", 0))
        st = {} if par else self.status
        rate = collections.deque(maxlen=RATE_SAMPLES) if par else self.rate
        wait_key = object()
        ids = text
        detok, n, finish = Detokenizer(self.tok), 0, "length"
        stop_list = stop_strings(sampling)
        stops = StopMatcher(stop_list) if stop_list else None
        timings, before, reused0, prompt_ms0 = None, None, None, None
        engine_last0 = getattr(self.engine, "last", None)
        counted_last = engine_last0
        path = getattr(self.request_ctx, "path", None) or "/v1/completions"
        arrived = getattr(self.request_ctx, "arrived", None) or time.time()
        params = inspect.signature(self.engine.generate).parameters
        stamps, takes_stamps = {}, "stamps" in params
        kv_refused = None
        emb = getattr(self.embeddings, "path", None)
        with self.status_lock:
            self.status["queued"] += 1
            if not par:
                self.waiting[id(wait_key)] = {"api": "completions", "model": self.model,
                                              "prompt_tokens": len(ids), "started": time.time()}
        try:
            try:
                open_gate = yield from self._vram_gate(cancel)
            except BaseException:
                with self.status_lock:
                    self.status["queued"] -= 1
                    self.waiting.pop(id(wait_key), None)
                raise
            if not open_gate:
                with self.status_lock:
                    self.status["queued"] -= 1
                    self.waiting.pop(id(wait_key), None)
                yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None,
                               "prompt_tokens": len(ids)}
                return
            turn = contextlib.ExitStack()
            if not par:
                got = False
                try:
                    while not got and not cancel.is_set():
                        got = self.fifo.acquire(timeout=QUEUE_BEAT_S)
                        if got:
                            turn.callback(self.fifo.release)
                        elif cancel.is_set():
                            break
                        else:
                            yield "ping", None
                except BaseException:
                    with self.status_lock:
                        self.status["queued"] -= 1
                        self.waiting.pop(id(wait_key), None)
                    raise
                if not got or cancel.is_set():
                    turn.close()                        # cancellation may win while the FIFO is acquired
                    with self.status_lock:
                        self.status["queued"] -= 1
                        self.waiting.pop(id(wait_key), None)
                    yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None,
                                   "prompt_tokens": len(ids)}
                    return
            with turn:
                try:
                    with self.status_lock:
                        self.status["queued"] -= 1
                        self.waiting.pop(id(wait_key), None)
                    with (self.fifo if par else contextlib.nullcontext()):
                        self.ensure_loaded()
                    with self.status_lock:
                        st.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids), generated=0,
                                  started=time.time(), first_token=None, tool=None, tail="", max_tokens=max_new,
                                  slot=None, reused=None, thread=threading.get_ident(), api="completions",
                                  model=self.model)
                        if par:
                            self.live_reqs[id(st)] = (st, rate)
                            self.status.update(st)
                        self.last_request_at = time.time()
                        rate.clear()
                    if not takes_stamps:
                        stamps["admitted"] = st["started"]
                    more = {"stamps": stamps} if takes_stamps else {}
                    if pin_session and "pin_session" in params:
                        more["pin_session"] = True
                    before = getattr(self.engine, "last", None)
                    if live is not None:
                        live.state = "prompt"
                    prompt = ids
                    while True:
                        if isinstance(ids, PromptText) and ids.max_new:
                            max_new = ids.max_new
                        cap = max_new - n
                        pass_last0 = getattr(self.engine, "last", None)
                        gen = self.engine.generate(prompt, cap, sampling, cancel, embeddings=emb,
                                                   session=session, **more) if emb \
                            else self.engine.generate(prompt, cap, sampling, cancel, session=session, **more)
                        seg = []
                        drained = False
                        try:
                            last_out = time.monotonic()
                            for t in gen:
                                if isinstance(ids, PromptText) and ids.max_new:
                                    max_new = ids.max_new
                                if t is None:
                                    if isinstance(ids, PromptText) and ids.n is not None \
                                            and st.get("prompt_tokens") != ids.n:
                                        with self.status_lock:
                                            st.update(prompt_tokens=ids.n, max_tokens=ids.max_new or max_new)
                                    last_out = time.monotonic()
                                    yield "ping", None
                                    continue
                                if t in self.stop_ids:                 # the end token is not part of the reply
                                    finish = "stop"
                                    break
                                n += 1
                                seg.append(t)
                                piece = detok.push(t)
                                if stops is not None:
                                    piece = stops.push(piece)
                                    if stops.hit is not None:
                                        piece = piece or ""
                                if piece:
                                    self._note_text(n, piece, st, rate, par)
                                    yield "piece", piece
                                    last_out = time.monotonic()
                                elif time.monotonic() - last_out >= KEEPALIVE_S:
                                    last_out = time.monotonic()
                                    yield "ping", None
                                if st.get("reused") is None:
                                    run_last = getattr(self.engine, "last", None)
                                    if isinstance(run_last, dict) and run_last is not engine_last0 \
                                            and run_last.get("reused") is not None:
                                        with self.status_lock:
                                            st["reused"] = min(int(run_last["reused"]), len(ids))
                                if stops is not None and stops.hit is not None:
                                    finish = "stop"         # gen.close() below STOPs the engine
                                    break
                            else:
                                drained = True
                        except EngineDied as e:
                            finish = "error"
                            self._say_died(e)
                            raise
                        except ValueError as e:
                            finish = "error"
                            if isinstance(e, KvRoomRefused):
                                kv_refused = "admit"
                            print(f"[server] error: engine reported {e}", flush=True)
                            raise
                        except GeneratorExit:
                            finish = "disconnect"
                            raise
                        finally:
                            try:
                                gen.close()
                            except EngineSilent as e:
                                finish = "error"
                                self._say_died(e)
                                if not cancel.is_set():
                                    raise
                        run_last = getattr(self.engine, "last", None)
                        _, _, hit_cap = pass_effective(
                            self.engine, pass_last0, cap, max_new, n, len(seg), drained=drained,
                        )
                        with self.status_lock:
                            st["run_windows"] = st["run_tokens"] = 0
                            if isinstance(run_last, dict) and run_last is not counted_last and run_last.get("windows"):
                                st["windows"] = (st.get("windows") or 0) + run_last["windows"]
                                st["window_tokens"] = (st.get("window_tokens") or 0) + n
                                counted_last = run_last
                        if isinstance(run_last, dict) and run_last is not engine_last0 \
                                and run_last.get("finish") in ("error", "room"):
                            finish = "error"
                            if run_last.get("finish") == "room":
                                kv_refused = "grow"
                                print(f"[server] error: engine reported {KV_GROW_ERR}", flush=True)
                                raise EngineError(KV_GROW_ERR)
                            raise EngineError("the engine ended the request itself (the grammar allowed no token?)")
                        if reused0 is None and isinstance(run_last, dict) and run_last is not engine_last0 \
                                and run_last.get("reused") is not None:
                            reused0 = min(int(run_last["reused"]), len(ids))
                            prompt_ms0 = run_last.get("prompt_ms")
                        if cancel.is_set():
                            finish = "cancel"
                        elif finish == "length" and not hit_cap and self.stopping.is_set():
                            finish = "error"
                            raise EngineDied("the server is stopping")
                        break
                except GeneratorExit:
                    finish = "disconnect"
                    raise
                finally:
                    if live is not None:            # generation is over: answer now hears "finished" from here on
                        live.state = "finished"
                    with self.status_lock:
                        if st.get("busy"):
                            last = dict(getattr(self.engine, "last", {}) or {}) \
                                if getattr(self.engine, "last", None) is not engine_last0 else {}
                            timings = self._finish_request(
                                st, path, ids=ids, n=n, finish=finish, cancel=cancel, last=last, before=before,
                                reused0=reused0, prompt_ms0=prompt_ms0, arrived=arrived,
                                admitted=stamps.get("admitted"), kv_refused=kv_refused,
                            )
                        st["busy"] = False
                        st.pop("tail", None)
                        if par:
                            self.live_reqs.pop(id(st), None)
                            if self.live_reqs:
                                self.status.update(list(self.live_reqs.values())[-1][0])
                            else:
                                self.status.update(busy=False)
                                self.status.pop("tail", None)
        finally:
            if emb:
                Path(emb).unlink(missing_ok=True)
        if stops is not None and stops.hit is None and stops.held:
            yield "piece", stops.flush()                # the held tail was not a stop string
        done = {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                "timings": timings, "prompt_tokens": len(ids)}
        if stops is not None and stops.hit is not None:
            done["stop_sequence"] = stops.hit
        yield "done", done

    def _note_text(self, n, piece, st, rate, par) -> None:
        """The raw path's per-piece status note (run() notes parsed events; there are none here)."""
        now = time.time()
        with self.status_lock:
            st.update(generated=n, phase="answering", tail=(st.get("tail", "") + piece)[-40:])
            if st.get("first_token") is None:
                st["first_token"] = now
            if par:
                rate.append((now, n))
