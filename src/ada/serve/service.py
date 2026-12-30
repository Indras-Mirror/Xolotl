"""Service: the engine behind a lock, with request bookkeeping and the metrics the stats page reads."""
from __future__ import annotations

import collections
import contextlib
import inspect
import threading
import time
from pathlib import Path
from typing import Iterator

from serve.engine.errors import EngineDied, EngineError, EngineSilent, KvRoomRefused
from serve.api.grammar import GPROMPT_KEY, REQUEST_KEY as GRAMMAR_KEY
from serve.frontend import Event, OutputParser, ends_in_a_quote, forced_call, remember_call
from serve.prompt import CLIP_KEY, CTX_SLACK, REPLY_KEY, PromptText
from serve.markup import TOOL_RETRY_MIN_ROOM, ToolMarkupHold, dead_markup_tail, markup_names, tool_retry_note
from serve.util.text import IM_END, Detokenizer, StopMatcher, stop_strings
from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, Channels as LogprobChannels, entry as logprob_entry
from serve.service_core import (KEEPALIVE_S, KV_GROW_ERR, QUOTE_CONTINUE_MAX, RATE_SAMPLES, ServiceCore, WRAP_SOFT_MAX,
                                pass_effective)
from serve.service_load import ServiceLoad
from serve.service_status import ServiceStatus
from serve.service_prompt import ServicePrompt, continued_reply
from serve.service_raw import ServiceRaw
from serve.service_sleep import ServiceSleep
from serve.service_think import ServiceThink, ThinkWatch, phase_sampling
from serve.service_turn import ServiceTurn
from serve.service_finish import ServiceFinish


# the parser's states while no block, or message, of the reply is open yet: thinking may still come first
UNOPENED = ("between", "header")

# diagnostics, off unless the server flag sets them
DEBUG = False            # --debug: one line per request plus the raw model text


class Service(ServiceLoad, ServiceStatus, ServicePrompt, ServiceRaw, ServiceTurn, ServiceFinish, ServiceThink,
              ServiceSleep, ServiceCore):
    def share_model_state(self, primary: Service) -> None:
        """Share request bookkeeping across replicas of one model."""
        self.pool_gpu = self.gpu_index
        primary.pool_gpu = primary.gpu_index
        self.accounting = primary
        self.status_lock = primary.status_lock
        self.history = primary.history
        self.monitor = primary.monitor
        self.request_ctx = primary.request_ctx

    def run(self, ids, thinking, tools, max_new, sampling, cancel, force=None, session=None,
            live=None, stream_tools: bool = True, pin_session: bool = False) -> Iterator[tuple[str, object]]:
        """Yield ("event", Event) as text arrives, ("ping", None) as heartbeat, then ("done", {...}).
        `force`: the opening of the call the reply must make (see prepare). `live` (serve.live.LiveRequest): the state
        this updates, and the answer-now signal that closes the thinking at its next clean point. A request with
        logprobs also gets ("logprobs", (channel, entry, index)) for each generated token ahead of the events of its
        text: channel "reasoning", "content" or "tool" (call `index`'s tokens), entry in OpenAI's shape
        (serve/api/logprobs.py)."""
        if live is not None:
            live.thinking = bool(thinking)
        sampling = self.focus_by_job(sampling, tools)
        spec = (sampling or {}).get(GRAMMAR_KEY)
        if not thinking and self.grammar_engine and (self.dialect.thinks_in_blocks or (
                self.dialect.grammar_bans_thinking and isinstance(spec, dict))):
            # the grammar guard lets a reply think only when the request does: it holds the reply from its first token
            # and never opens a thinking block. A reply of blocks without a grammar gets the one that only forbids
            # thinking
            sampling = {**(sampling or {}), GRAMMAR_KEY: dict(
                spec if isinstance(spec, dict) else {"kind": "text", "calls": bool(tools)}, think=False)}
        budget = self.reasoning_budget(sampling) if thinking else None
        budget_asked = budget           # the request's own budget, before the answer room
        budget_req = sampling
        budget_ready = False
        sampling = self.with_defaults(sampling)
        # A request that runs its thinking at its own temperature needs the tag that ends it: the engine reads the
        # reply's picks, so the serve sends the token id, or the ordinary tokens that spell it. Apply the model and
        # launch defaults first so they get the same IDs as an explicit request.
        if thinking and sampling is not None and sampling.get("thinking_temperature") is not None:
            sampling = dict(sampling)
            if sampling.get("think_close") is None:
                sampling["think_close"] = self.think_close_id()
            if sampling.get("think_close_seq") is None:
                seq = self.think_close_seq()
                if 1 < len(seq) <= 4:
                    sampling["think_close_seq"] = ",".join(str(i) for i in seq)
        parser = self.dialect.parser_for_prompt(ids, self.tok, thinking, tools, stream_tools=stream_tools, grammar=spec)
        declared = [t.get("name") for t in tools or [] if t.get("name")]
        # The answer's text from a call opener at the start of a line is held until the reply shows whether it was a
        # call, so a reply that ends in call markup the parser did not read can be written again (once) in its place.
        hold = ToolMarkupHold(armed=bool(declared) and isinstance(parser, OutputParser) and not force)
        markup_retried = None                          # the retry's report for the done line
        parser_done = False                            # the retry finished the parser early
        deferred_evs = []                              # final parser events held until logprobs flush
        detok, n, finish = Detokenizer(self.tok, self.marks), 0, "length"
        lp_channels = LogprobChannels(thinking) if (sampling or {}).get(LOGPROBS_KEY) is not None else None
        thinking_n = 0                                 # tokens written while thinking
        answered = False                               # any content or tool event emitted (for block-structured dialects)
        stop_list = stop_strings(sampling)
        stops = StopMatcher(stop_list) if stop_list else None
        # Without a tools grammar the engine cannot enforce the client's one-call limit.
        limit_calls = bool(tools) and spec is None and (sampling or {}).get("parallel_tool_calls") is False
        call_limit_hit = False
        pending_call = []
        blank = ""                                     # the reply's thinking while it says nothing, then None

        def visible(evs):
            nonlocal blank
            for ev in evs or ():
                if ev.kind == "reasoning" and blank is not None:
                    blank = None if ev.text.strip() else blank + ev.text
                elif ev.kind == "tool_call":
                    remember_call(ev.call, blank)      # the client may send it back changed (calls_as_written)
            # A parser can abandon a call and start another. Wait for confirmation before
            # announcing it, keeping a final unfinished call for the usual truncation report.
            if not limit_calls or not evs:
                return evs
            out = []
            for ev in evs:
                if ev.kind == "tool_start":
                    out.extend(e for e in pending_call if e.kind not in ("tool_start", "tool_args"))
                    pending_call.clear()
                    pending_call.append(ev)
                elif ev.kind == "tool_call":
                    out.extend(pending_call)
                    pending_call.clear()
                    out.append(ev)
                elif pending_call:
                    pending_call.append(ev)
                else:
                    out.append(ev)
            return out

        def cut(evs):
            """The events with the answer text cut at a stop string, and the answer's own call markup held back."""
            nonlocal call_limit_hit
            if limit_calls:
                if call_limit_hit:
                    return []
                for i, ev in enumerate(evs):
                    if ev.kind == "tool_call":
                        evs, call_limit_hit = evs[:i + 1], True
                        break  # the same token can open a second call
            if stops is None:
                return hold.push(evs)
            out = []
            for ev in evs:
                if stops.hit is not None:
                    break                               # nothing after the stop string
                if ev.kind == "content":
                    text = stops.push(ev.text or "")
                    if text:
                        out.append(Event("content", text))
                    continue
                held = stops.flush()                    # a stop string does not span a tool call or thinking
                if held:
                    out.append(Event("content", held))
                out.append(ev)
            return hold.push(out)
        has_grammar = isinstance((sampling or {}).get(GRAMMAR_KEY), dict)
        one_call = self.dialect.forced_call_ends_reply and bool(force) and force.rstrip().endswith(">")     # a named choice: the reply is that one call
        opening = []                                    # without thinking the prompt ends with the forced opening:
        forced_now = bool(force and not thinking)
        opening_text = (self.dialect.nothink_lead + force) if forced_now else ""
        if forced_now:                                  # the parser reads it as if the model had written it
            opening, force = parser.feed(self.as_written(opening_text)), None
        reopen_force = None                             # the opening that forces a call when thinking reopens (force_call_on_reopen)
        left_thinking = False                           # a thinking block closed with no answer or call after it
        was_thinking = False                            # the model has thought in this reply
        if self.force_call_on_reopen and thinking and tools and force is None and self.dialect.thinks_in_blocks:
            try:
                reopen_force = forced_call("required", tools, self.dialect.forced_opening)[1]
            except ValueError:
                reopen_force = None
        tail = ""                                       # the last characters written (the newlines before a call)
        reused0 = None                                  # reused prefix of the request's first engine run
        prompt_ms0 = None                               # the first engine run's prompt read time
        timings, before = None, None                    # this request's timings; the engine's `last` before it
        raw_ids = []                                    # every generated id (--debug)
        emb = getattr(self.embeddings, "path", None)
        # identity token: only a DONE line replaces engine.last, so a request without one records no stale figures
        engine_last0 = getattr(self.engine, "last", None)
        counted_last = engine_last0                     # the `last` whose windows are in st: a pass without a DONE adds none
        timed_last = engine_last0                       # the `last` whose decode time is in st
        path = getattr(self.request_ctx, "path", None)   # the API path serving this request
        # parallel requests keep their own status and rate window; otherwise self.status / self.rate
        par = bool(getattr(self.engine, "batch", 0))
        st = {} if par else self.status
        rate = collections.deque(maxlen=RATE_SAMPLES) if par else self.rate
        wait_key = object()                             # this request's entry in self.waiting
        arrived = getattr(self.request_ctx, "arrived", None) or time.time()
        # when the engine starts reading the prompt; an engine that does not say has no queue of its own, so the
        # request is admitted when the server hands it over
        stamps, takes_stamps = {}, "stamps" in inspect.signature(self.engine.generate).parameters
        kv_refused = None                               # "admit" or "grow": the KV pool had no room for it
        with self.status_lock:
            self.status["queued"] += 1
            if not par:
                self.waiting[id(wait_key)] = {"api": "anthropic" if path == "/v1/messages" else "openai",
                                              "model": getattr(self.request_ctx, "model", None) or self.model,
                                              "prompt_tokens": len(ids), "started": time.time()}
        try:
            turn = contextlib.ExitStack()
            if not (yield from self._wait_turn(cancel, wait_key, turn)):    # cancelled while queued
                yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None,
                               "reasoning_tokens": 0}
                return
            with turn:
                try:
                    self._start_request(st, rate, par, wait_key, path, ids, max_new)
                    # restart a dead or unloaded engine; parallel requests serialize this start on the fifo
                    try:
                        with (self.fifo if par else contextlib.nullcontext()):
                            self.ensure_loaded()
                        gprompt0 = None
                        if forced_now and has_grammar:
                            if isinstance(ids, PromptText) and ids.tail:
                                tail_n = len(self.tok.encode(ids.tail, parse_special=True))
                                ids, max_new = ids.resolve(max_new, self.engine.max_context)
                                gprompt0 = len(ids) - tail_n
                            elif not isinstance(ids, PromptText):
                                tail_n = len(self.tok.encode(opening_text, parse_special=True))
                                gprompt0 = len(ids) - tail_n
                            if gprompt0 is not None and 0 < gprompt0 < len(ids):
                                sampling = {**(sampling or {}), GPROMPT_KEY: gprompt0}
                            else:
                                gprompt0 = None
                    except BaseException:
                        with self.status_lock:
                            st["busy"] = False
                        raise
                    with self.status_lock:
                        started = time.time()
                        st.update(prompt_tokens=len(ids), max_tokens=max_new, started=started)
                        if par and self.live_reqs and list(self.live_reqs.values())[-1][0] is st:
                            self.status.update(prompt_tokens=len(ids), max_tokens=max_new, started=started)
                        self.last_request_at = started
                    if not takes_stamps:
                        stamps["admitted"] = started
                    before = getattr(self.engine, "last", None)
                    last_print = time.time()
                    if live is not None:
                        live.state = "prompt"
                    prompt, thought = ids, 0            # reasoning tokens so far
                    # answer now stops an engine that takes `stop_soon` at its own pace (see the pass below)
                    soft_stops = "stop_soon" in inspect.signature(self.engine.generate).parameters
                    closed_early = False                # the thinking was already closed once
                    quoted, quoted_n, marker = False, 0, ""   # the answer ended inside a quote: its marker is text
                    pt_settled = False                  # the engine's PT line was applied to the total cap
                    watch = ThinkWatch()
                    answer_watch = ThinkWatch() if self.answer_loop_tokens else None    # the same rule for the answer and its calls
                    answer_looped = ""                  # why the answer counts as a loop: the reply ends there
                    second_close = self.second_close_id(sampling) if thinking else None   # Focus asks once more before it stops thinking
                    reply_at = None                     # the prompt's token count where this reply's own tokens begin (once a pass continues it)
                    room_exhausted = False
                    pass_hit_cap = False
                    for ev in visible(opening):
                        yield "event", ev
                    while True:
                        # answer now stops the engine at its own pace: the tokens it still writes are kept, so the
                        # next pass extends exactly what it holds and reads only the close
                        soft = threading.Event() if soft_stops else None
                        more = {"stop_soon": soft} if soft is not None else {}
                        # A thinking budget caps the pass itself, so the engine stops on the budget's token and holds
                        # exactly what was kept: the next pass extends its live state instead of reading the overshoot
                        # again through the prompt path (which rounds differently from decoding). A text prompt the
                        # engine may clip learns its cap, and so its budget, from the engine's count (below).
                        # If the explicit reserve already leaves only one token, clipping cannot lower that
                        # budget further. Cap the first window before the engine can draft past the boundary.
                        fixed = max_new > 1 and self.answer_room != "auto" and self.answer_room >= max_new - 1
                        if thinking and not budget_ready and (fixed or not (isinstance(ids, PromptText) and ids.clip)):
                            budget = self.answer_budget(budget_req, max_new, budget)
                            budget_ready = True
                        cap = max_new - n
                        may_think = parser.state == "reasoning" or (
                            thinking and parser.state in UNOPENED and not thinking_n and not answered)
                        capped = bool(budget) and may_think and budget - thought < cap
                        if capped:
                            cap = max(1, budget - thought)
                        if pin_session:
                            more = {**more, "pin_session": True}
                        if takes_stamps:
                            more = {**more, "stamps": stamps}
                        pass_sampling, phase_thinking = phase_sampling(sampling, thinking, may_think)
                        phase_stopped = False
                        if isinstance(ids, PromptText) and ids.clip and not isinstance(prompt, PromptText):
                            pass_sampling = {**(pass_sampling or {}), CLIP_KEY: True}
                        pass_last0 = getattr(self.engine, "last", None)
                        gen = self.engine.generate(prompt, cap, pass_sampling, cancel, embeddings=emb,

                                                   session=session, **more) if emb \
                            else self.engine.generate(prompt, cap, pass_sampling, cancel, session=session, **more)
                        n_pass0 = n
                        seg, wrap, leaving = [], False, False   # this pass's tokens; budget reached; consumer left

                        def is_rest_of_ctx() -> bool:
                            ctx_now = self.engine.max_context or getattr(self.engine, "known_ctx", 0)
                            if not (isinstance(ids, PromptText) and ids.clip and ctx_now > 0):
                                return False
                            if isinstance(prompt, PromptText):
                                if prompt.n is None:
                                    return False
                                prompt_n = prompt.n
                            else:
                                prompt_n = len(prompt)
                            return max_new - n_pass0 == ctx_now - CTX_SLACK - prompt_n
                        over = False                    # the budget was reached in a pass it does not cap: stopping soon
                        looped = False                  # the wrap is for a repeated token or code-block limit, not the budget
                        loop_reason = ""                # human-readable reason for the loop/stagnation wrap log line
                        reopened = False                # the wrap is for a second thinking block: write a forced call
                        asked = False                   # the wrap is the client's answer now
                        drained = False                 # the pass ran to the engine's DONE
                        resumed = False                 # stopped for answer now, but not at a point to close: go on
                        ended_thinking = False          # the turn ended inside the thinking
                        opens = False                   # the thinking is over: write the forced call's opening
                        try:
                            # a held-back tool argument can leave the stream silent for long: ping after a quiet spell
                            last_out = time.monotonic()
                            for t in gen:
                                if isinstance(ids, PromptText) and ids.n is not None and not pt_settled:
                                    pt_settled = True
                                    max_new, cap, budget, budget_ready = self._settle_text_cap(
                                        ids, thinking, max_new, cap, n_pass0, budget, budget_ready, budget_asked)
                                if thinking and not budget_ready and (not isinstance(ids, PromptText) or ids.n is not None):
                                    budget = self.answer_budget(budget_req, max_new, budget)
                                    budget_ready = True
                                    # the pass the engine settled ends on the budget only if the budget is past its cap;
                                    # a block dialect is still "between" before its thinking block opens (same rule as may_think)
                                    capped = bool(budget) and may_think and budget - thought >= cap
                                if t is None:               # heartbeat
                                    if isinstance(ids, PromptText) and ids.n is not None and st.get("prompt_tokens") != ids.n:
                                        with self.status_lock:  # the engine has counted the prompt
                                            st.update(prompt_tokens=ids.n, max_tokens=max_new)
                                    last_print = self._progress(last_print, st=st)
                                    last_out = time.monotonic()
                                    yield "ping", None
                                    continue
                                n += 1
                                if (second_close is not None and t == second_close and parser.state == "reasoning"
                                        and not parser.buf and not detok.pending()):
                                    # The model wants to stop thinking under Focus: it decides again from this very place
                                    # without the push, and goes on without it either way (serve/service_think.py).
                                    n -= 1                  # the tag is not part of the reply yet
                                    second_close = None
                                    sampling = {**(sampling or {}), "focus": 0}
                                    resumed = True
                                    break
                                if t in self.stop_ids:
                                    if (parser.state == "reasoning" and not closed_early and not parser.buf
                                            and not detok.pending()):
                                        n -= 1              # the end token is not part of the reply
                                        ended_thinking = True
                                        break
                                    if (force and self.dialect.thinks_in_blocks and not parser.buf
                                            and not detok.pending() and parser.state in ("between", "content")):
                                        n -= 1              # the end token is not part of the reply
                                        opens = True
                                        break
                                    if (parser.state == "content" and quoted_n < QUOTE_CONTINUE_MAX and not detok.pending()
                                            and not parser.buf.strip("\n") and ends_in_a_quote(parser)):
                                        # The marker is the text the model writes about, not the end of its turn: the
                                        # engine ends the turn on the marker wherever it stands, so the reply goes on
                                        # with it as text.
                                        n -= 1              # the end token is not part of the reply
                                        quoted, marker = True, self.tok.decode([t])
                                        quoted_n += 1
                                        break
                                    finish = "stop"
                                    raw_ids.append(t)
                                    break
                                raw_ids.append(t)
                                seg.append(t)
                                watch.token(t, parser.state == "reasoning")
                                if answer_watch is not None:
                                    answer_watch.token(t, parser.state != "reasoning")
                                thinking_n += parser.state == "reasoning"
                                piece = detok.push(t)
                                tail = (tail + piece)[-2:]
                                state0 = parser.state
                                evs = cut(parser.feed(piece))
                                if not answered and any(ev.kind in ("content", "tool_start", "tool_call") for ev in evs):
                                    answered = True
                                if lp_channels is not None:
                                    lp = logprob_entry(self.tok, t) if getattr(t, "lp", None) is not None else None
                                    for item in lp_channels.token(lp, state0, parser.state, evs, held_chars=len(hold.text)):
                                        yield "logprobs", item
                                self._note(n, evs, st, rate)
                                if st.get("reused") is None:    # the prefix reuse, once the engine reports it
                                    run_last = getattr(self.engine, "last", None)
                                    if isinstance(run_last, dict) and run_last is not engine_last0 \
                                            and run_last.get("reused") is not None:
                                        with self.status_lock:
                                            st["reused"] = min(int(run_last["reused"]), len(ids))
                                last_print = self._progress(last_print, st=st)
                                sent = visible(evs)
                                for ev in sent:
                                    yield "event", ev
                                if sent:
                                    last_out = time.monotonic()
                                elif time.monotonic() - last_out >= KEEPALIVE_S:
                                    last_out = time.monotonic()
                                    yield "ping", None
                                if stops is not None and stops.hit is not None:
                                    finish = "stop"         # gen.close() below STOPs the engine
                                    break
                                think_stagnated = watch.stagnated(piece, parser.state == "reasoning",
                                                                  self.thinking_max_codeblocks)
                                think_looped = think_stagnated or watch.looped(self.thinking_loop_tokens)
                                if (think_looped
                                        and parser.state == "reasoning" and not parser.buf and not detok.pending()):
                                    wrap = looped = True
                                    loop_reason = think_looped
                                    watch.reset_fences()
                                    break
                                if answer_watch is not None:
                                    answer_looped = answer_watch.looped(self.answer_loop_tokens)
                                    if answer_looped:       # the reply stays "length": it is cut, as its cap would have cut it
                                        print(f"[server] the answer {answer_looped}, ending the reply", flush=True)
                                        break
                                if reopen_force:
                                    if any(ev.kind in ("tool_start", "tool_call")
                                           or (ev.kind == "content" and (ev.text or "").strip()) for ev in evs):
                                        reopen_force = None  # the model answered or called on its own: leave it
                                    elif parser.state != "reasoning":
                                        left_thinking = left_thinking or was_thinking   # a block that thought, then closed
                                    else:
                                        if left_thinking and not parser.buf and not detok.pending():
                                            force, reopen_force = reopen_force, None
                                            wrap = reopened = True   # a second thinking block with nothing said: close it, write the call
                                            break
                                        was_thinking = True
                                if call_limit_hit or (one_call and any(ev.kind == "tool_call" for ev in evs)):
                                    finish = "stop"
                                    break
                                if (phase_thinking and not phase_stopped and parser.state != "reasoning"
                                        and not (parser.state in UNOPENED and not thinking_n and not answered)
                                        and not parser.buf and not detok.pending()):
                                    if soft is not None:
                                        soft.set()      # the tag closed the thinking: the next pass answers
                                        phase_stopped = True
                                    elif n < max_new and not force:
                                        resumed = True  # no soft stop, end this pass at the phase boundary
                                        break
                                if budget and parser.state == "reasoning":
                                    thought += 1
                                    # only at a clean point: no held tag or split character; a pass the budget caps
                                    # drains to its own DONE/BDONE and wraps after it (below)
                                    if thought >= budget and not over and not parser.buf and not detok.pending() \
                                            and not (capped and n - n_pass0 >= cap):
                                        _, live_room, _ = pass_effective(
                                            self.engine, pass_last0, cap, max_new, n, len(seg),
                                            rest_of_ctx=is_rest_of_ctx(), live=True,
                                        )
                                        if capped or soft is None or live_room - self.wrap_up_cost() < 2 * WRAP_SOFT_MAX:
                                            wrap = True
                                            break
                                        # the pass goes on past the budget: the engine stops at its own pace and the
                                        # tokens it still writes are kept, so the next pass extends what it holds
                                        soft.set()
                                        over = True
                                    elif over and thought >= budget + WRAP_SOFT_MAX and not parser.buf and not detok.pending():
                                        wrap = True     # the engine did not stop soon enough: the answer keeps its room
                                        break
                                if live is not None:
                                    live.state = "thinking" if (
                                        parser.state == "reasoning"
                                        or (thinking and parser.state in UNOPENED and not answered)) else "answering"
                                    if live.answer_now.is_set() and parser.state == "reasoning":
                                        if soft is not None:
                                            soft.set()      # the close follows the engine's last token
                                        elif not parser.buf and not detok.pending():
                                            wrap = asked = True
                                            break
                                if force:
                                    if any(ev.kind in ("tool_start", "tool_call") for ev in evs):
                                        force = None    # the model is writing a call of its own
                                    elif ((parser.state == "content"
                                           or (self.dialect.thinks_in_blocks and state0 == "reasoning"
                                               and parser.state == "between"))
                                          and not parser.buf and not detok.pending()):
                                        opens = True    # at a clean point right after the thinking
                                        break
                            else:
                                drained = True
                        except EngineDied as e:
                            finish = "error"
                            self._say_died(e)
                            raise
                        except ValueError as e:             # the engine's ERR line
                            finish = "error"
                            if isinstance(e, KvRoomRefused):
                                kv_refused = "admit"
                            print(f"[server] error: engine reported {e}", flush=True)
                            raise
                        except GeneratorExit:               # the client went away
                            leaving = True                  # an unacknowledged STOP below must not replace this
                            raise
                        finally:
                            try:
                                gen.close()             # STOP and drain to this request's DONE under the fifo
                            except EngineSilent as e:   # the STOP was never acknowledged
                                finish = "error"
                                self._say_died(e)
                                if not leaving and not cancel.is_set():
                                    raise
                        run_last = getattr(self.engine, "last", None)
                        rest_of_ctx = is_rest_of_ctx()
                        pass_cap, room_left, pass_hit_cap = pass_effective(
                            self.engine, pass_last0, cap, max_new, n, len(seg),
                            rest_of_ctx=rest_of_ctx, drained=drained,
                        )
                        counted_last, timed_last = self._count_pass(st, run_last, counted_last, timed_last, n - n_pass0)
                        if isinstance(run_last, dict) and run_last is not engine_last0 and run_last.get("finish") in ("error", "room"):
                            finish = "error"          # the engine ended the request itself
                            if run_last.get("finish") == "room":
                                kv_refused = "grow"
                            err = (KV_GROW_ERR if run_last.get("finish") == "room" else
                                   "the grammar allowed no token to continue the reply; the engine log has the state")
                            print(f"[server] error: engine reported {err}", flush=True)
                            raise EngineError(err)
                        if reused0 is None and isinstance(run_last, dict) and run_last is not engine_last0 \
                                and run_last.get("reused") is not None:
                            reused0 = min(int(run_last["reused"]), len(ids))    # later passes extend this reply
                            prompt_ms0 = run_last.get("prompt_ms")    # the prompt is read in that run only
                            if prompt_ms0 is not None:
                                with self.status_lock:
                                    st["prompt_ms"] = prompt_ms0
                        if drained and capped and not wrap and n - n_pass0 >= pass_cap and room_left >= 1 and not cancel.is_set():
                            if parser.state == "reasoning" and thought >= budget and not parser.buf and not detok.pending():
                                wrap = True             # the budget's last token: close the thinking
                            else:                       # a split tag or character, or the thinking ended on it
                                resumed = True
                        if drained and soft is not None and soft.is_set() and room_left >= 1 and not cancel.is_set():
                            if parser.state == "reasoning" and not parser.buf and not detok.pending():
                                wrap = True
                                asked = not over
                            else:                       # a split tag or character, or the thinking ended meanwhile
                                resumed = True
                        if (hold.armed and not cancel.is_set() and not (wrap or opens or ended_thinking or resumed
                                                                     or quoted or answer_looped) and parser.state == "content"
                                and (stops is None or stops.hit is None) and not cancel.is_set()):
                            # The reply may end in tool-call markup the parser read as no call (a name that is no tool,
                            # a block cut off, a block inside a code fence the reply left open).  Read the rest of the
                            # output here, as the end would: a whole call there goes out as one; a reply that ends in
                            # markup that is no call is written again, once, in place of it.
                            deferred_evs = cut(parser.finish())
                            parser_done = True
                            dead = dead_markup_tail(hold.text) if hold.held and not hold.calls else None
                            if dead is not None:
                                names = [x for x in markup_names(hold.text) if x not in declared]
                                kind = "rejected" if names else dead[1]
                                note = tool_retry_note(kind, names[:3], declared)
                                extra = self.tok.encode(IM_END + "\n<|im_start|>user\n" + note + IM_END
                                                        + "\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                                                        parse_special=True)
                                if room_left - len(extra) >= TOOL_RETRY_MIN_ROOM:
                                    retry_evs = deferred_evs + hold.split(dead[0])
                                    dropped = hold.drop()
                                    if lp_channels is not None:
                                        if retry_evs:
                                            lp_channels.drop_tail(len(dropped))
                                            for item in lp_channels.finish(retry_evs):
                                                yield "logprobs", item
                                        lp_channels.pending.clear()
                                        lp_channels.frame.clear()
                                    for ev in retry_evs:
                                        yield "event", ev
                                    deferred_evs = []
                                    hold.armed = False          # one retry: its own reply goes out as it is written
                                    markup_retried = {"reason": kind, "chars": len(dropped), "names": names[:3]}
                                    print(f"[server] the reply ended in tool-call markup that is no call ({kind}"
                                          + (f": {', '.join(names[:3])}" if names else "")
                                          + f"; {len(dropped)} characters held back): writing the reply's end again"
                                          " once", flush=True)
                                    eos_dropped = max(0, (n - n_pass0) - len(seg))
                                    # the note replaces any uncounted EOS with its leading turn marker
                                    max_new -= len(extra) - (eos_dropped if rest_of_ctx else 0)
                                    prompt = prompt + seg + extra
                                    parser = self.dialect.parser(False, tools, stream_tools=stream_tools)
                                    detok, tail = Detokenizer(self.tok, self.marks), ""
                                    closed_early, force, budget = True, None, None
                                    parser_done, finish = False, "length"
                                    continue
                            break
                        if not (wrap or opens or ended_thinking or resumed or quoted) or cancel.is_set():
                            break
                        # budget reached or turn ended in thinking: close it and continue; the next prompt extends this
                        # one, so the engine keeps its prefix
                        forced_here = bool(force) and (ended_thinking or wrap)
                        if ended_thinking:
                            closed_early = True
                        elif wrap:
                            budget = None
                        extra, close_n, force, stop = self._continuation(
                            ended_thinking=ended_thinking, wrap=wrap, resumed=resumed, quoted=quoted, force=force,
                            room_left=room_left, parser=parser, tail=tail, n=n, thought=thought, thinking_n=thinking_n,
                            looped=looped, asked=asked, reopened=reopened, loop_reason=loop_reason, run_n=watch.run_n,
                            marker=marker)
                        if stop == "stop":
                            finish = "stop"
                            break
                        if stop == "room":
                            room_exhausted = True
                            break                       # no room to answer: "length"
                        for t in extra:
                            n += 1
                            raw_ids.append(t)
                            thinking_n += parser.state == "reasoning"
                            state0 = parser.state
                            evs = cut(parser.feed(detok.push(t)))
                            if not answered and any(ev.kind in ("content", "tool_start", "tool_call") for ev in evs):
                                answered = True
                            if lp_channels is not None:       # written by the server: no entry of its own
                                for item in lp_channels.token(None, state0, parser.state, evs, held_chars=len(hold.text)):
                                    yield "logprobs", item
                            self._note(n, evs, st, rate)
                            for ev in visible(evs):
                                yield "event", ev
                        if ended_thinking or wrap:
                            sampling = self._ban_reasoning(sampling)
                        if live is not None:
                            live.state = "thinking" if (
                                parser.state == "reasoning"
                                or (thinking and parser.state in UNOPENED and not answered)) else "answering"
                        if stops is not None and stops.hit is not None:
                            finish = "stop"
                            break
                        base_len = len(prompt.ids()) if isinstance(prompt, PromptText) else len(prompt)
                        prompt = prompt + seg + extra
                        # the engine takes no turn checkpoint inside the reply this prompt now carries
                        reply_at = base_len if reply_at is None else reply_at
                        sampling = {**(sampling or {}), REPLY_KEY: reply_at}
                        if has_grammar:
                            if resumed or quoted:
                                gprompt0 = gprompt0 if gprompt0 is not None else base_len
                            elif opens or forced_here:
                                gprompt0 = base_len + len(seg) + close_n
                            else:
                                gprompt0 = None
                            if gprompt0 is not None and 0 < gprompt0 < len(prompt):
                                sampling = {**(sampling or {}), GPROMPT_KEY: gprompt0}
                            elif sampling and GPROMPT_KEY in sampling:
                                sampling = {k: v for k, v in sampling.items() if k != GPROMPT_KEY}
                        quoted = False                  # one continuation per marker, not one per pass
                    if cancel.is_set():
                        finish = "cancel"
                    elif finish == "length" and not (pass_hit_cap or room_exhausted) and self.stopping.is_set():
                        finish = "error"                # the engine's QUIT ended the reply short of its cap
                        raise EngineDied("the server is stopping")
                except GeneratorExit:                  # client disconnected
                    finish = "disconnect"
                    raise
                finally:
                    if live is not None:            # generation is over: answer now hears "finished" from here on
                        live.state = "finished"
                    timings = self._settle_request(
                        st, par, path, ids=ids, n=n, finish=finish, cancel=cancel, engine_last0=engine_last0,
                        before=before, reused0=reused0, prompt_ms0=prompt_ms0, arrived=arrived,
                        admitted=stamps.get("admitted"), kv_refused=kv_refused,
                        cut_thinking=finish == "length" and parser.state == "reasoning",
                        raw_ids=raw_ids if DEBUG else None)
        finally:
            if emb:
                Path(emb).unlink(missing_ok=True)
        if parser_done:
            last_evs = deferred_evs
        else:
            last_evs = cut(parser.finish(capped=finish == "length"))   # a call the cap cut is dropped, not sent as text
        last_evs = last_evs + hold.release()
        if stops is not None and stops.hit is not None and finish == "length":
            finish = "stop"
        if lp_channels is not None:
            if stops is not None and stops.hit is not None:
                lp_channels.pending.clear()             # the stop string's tokens: not in the answer
            for item in lp_channels.finish(last_evs):
                yield "logprobs", item
        for ev in visible(last_evs) + pending_call:
            yield "event", ev
        if stops is not None and stops.hit is None and stops.held:
            yield "event", Event("content", stops.flush())     # the held tail was not a stop string
        # prompt_tokens: the engine's count, now known; a text prompt's length before the engine reads it is an estimate
        done = {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                "timings": timings, "reasoning_tokens": thinking_n, "prompt_tokens": len(ids)}
        if stops is not None and stops.hit is not None:
            done["stop_sequence"] = stops.hit
        if markup_retried is not None:
            done["tool_markup_retry"] = markup_retried
        if hold.armed and declared:                        # the reply the client got ends in markup that is no call
            tail_markup = dead_markup_tail(hold.reply_text())
            if tail_markup is not None:
                done["unread_tool_markup"] = {"reason": tail_markup[1],
                                              "chars": len(hold.reply_text()) - tail_markup[0],
                                              "names": markup_names(hold.reply_text()[tail_markup[0]:])[:3]}
        yield "done", done


def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    """--debug: one compact line per request."""
    if not DEBUG:
        return
    last = messages[-1] if messages else {}
    body = last.get("content")
    if isinstance(body, list):
        body = " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    preview = (str(body or "")[:80]).replace("\n", " ")
    print(f"[server] req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={req.get('max_tokens')!r}/{req.get('max_completion_tokens')!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last={last.get('role')!r}:{preview!r}", flush=True)
